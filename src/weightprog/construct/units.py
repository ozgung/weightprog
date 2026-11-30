"""Unit patching (rewire chosen MLP units into new detectors) and null-space projection of edits.

Unit patching, the family the study's editors used most (Opus: 40 and 80 rewired units in layer 41; Fable 5.2 and
GPT-6.2 Sol: thresholded GeGLU detector-writers), close to T-Patcher's added neurons but in closed form on existing
low-use units:

    units = quiet_units(W_down, act_rms, k, path=path)            # lowest logit-space footprint (construct.ablation)
    x = mlp_input(be, resid_mid, layer)                           # what gate_proj / up_proj read: pre-FFN normed
    c0 = constant_readout(x_keep)                                 # c0 . x ~= 1 on ordinary rows (synthetic bias / up)
    g = fit_margin_gate(x_all, labels, pos_margin=1.5, neg_margin=2.5)
    es = unit_detector(be.read_weight, layer, units[:2], g, d, c0, bias_direction=c0, paired=True)

A rewired unit u computes act(gate_rows[u] . x) * (up_rows[u] . x) (act: gelu_tanh on Gemma 4, silu on Qwen3.5) and
writes it along down_cols[:, u]. With `paired=True`, pairs of units compute (act(z) - act(z - shift)) * (u . x) / shift,
cancelling the negative lobe of GELU/SiLU on keep rows (z <= -3) and saturating cleanly to 1.0 on strong positives.

Null-space projection (AlphaEdit, Fang et al., ICLR 2025): restrict an edit to directions of the input space that
preserved inputs do not use, so it leaves them unchanged:

    V_span = null_space_projector(X_keep, rel_tol=1e-3)           # fast dual-form span basis [d, r] (ms even for d=10240)
    edit2 = project_edit(edit, V_span, complement=True, refit_keys=K_tgt)
    # or explicit null-space basis U [d, k]:
    U = null_space_basis(C_keep, rel_tol=1e-3)                    # accepts [d, d] covariance OR [N, d] sample rows
    kv = kv_update(layer, K, R, C, null_basis=U)
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from ..edits import EditSet, ModuleEdit
from ..names import module_name
from .linear import ridge, rms_norm

PRE = "model.language_model."


def mlp_input(be, resid_mid: np.ndarray, layer: int) -> np.ndarray:
    """The MLP's input x = pre-MLP norm(resid_mid) for captured resid_mid rows [P, H]."""
    w = be.read_weight(f"{PRE}layers.{layer}.{be.spec.pre_mlp_norm}.weight").astype(np.float64)
    return rms_norm(np.asarray(resid_mid, dtype=np.float64), w, be.spec.rms_eps)


def constant_readout(acts: np.ndarray, lam: float = 1.0, weights: np.ndarray | None = None) -> np.ndarray:
    """Ridge vector c0 [d] with acts @ c0 ~= 1 across ordinary rows. Useful both as a constant `up_proj` row (~1)
    and as a synthetic bias direction (g - threshold * c0) for bias-free RMSNormed MLP projections."""
    X = np.atleast_2d(np.asarray(acts, dtype=np.float64))
    return ridge(X, np.ones(X.shape[0], dtype=np.float64), lam=lam, weights=weights)


def unit_patch(read_weight: Callable[[str], np.ndarray], layer: int, units: Sequence[int], gate_rows: np.ndarray,
               up_rows: np.ndarray, down_cols: np.ndarray, note: str = "") -> EditSet:
    """Rewire MLP units of `layer`: their gate_proj and up_proj rows become gate_rows / up_rows [k, H] and their
    down_proj columns become down_cols [H, k]. Returns three rank-k module edits (exact replacements)."""
    u = np.asarray(units, dtype=np.int64)
    k = len(u)
    gname, uname, dname = (module_name(layer, p) for p in ("gate_proj", "up_proj", "down_proj"))
    Wg, Wu, Wd = (np.asarray(read_weight(n), dtype=np.float64) for n in (gname, uname, dname))
    d_ff = Wg.shape[0]
    if not 1 <= k <= d_ff:
        raise ValueError(f"need between 1 and {d_ff} units per patch, got {k}")
    E = np.zeros((d_ff, k))
    E[u, np.arange(k)] = 1.0
    G = np.atleast_2d(np.asarray(gate_rows, dtype=np.float64))
    Up = np.atleast_2d(np.asarray(up_rows, dtype=np.float64))
    D = np.asarray(down_cols, dtype=np.float64).reshape(Wd.shape[0], k)
    meta = {"construct": "unit_patch", "units": u.tolist(), "note": note}
    return EditSet([ModuleEdit(gname, E, G - Wg[u], dict(meta)),
                    ModuleEdit(uname, E, Up - Wu[u], dict(meta)),
                    ModuleEdit(dname, D - Wd[:, u], E.T, dict(meta))])


def unit_detector(read_weight: Callable[[str], np.ndarray], layer: int, units: Sequence[int],
                  gate_direction: np.ndarray, write_direction: np.ndarray, up_direction: np.ndarray, *,
                  bias_direction: np.ndarray | None = None, threshold: float = 0.0, paired: bool = False,
                  pair_shift: float = 1.0, steepness: float = 1.0, up_scale: float = 1.0,
                  up_threshold: float = 0.0, up_bias_direction: np.ndarray | None = None,
                  note: str = "") -> EditSet:
    """High-level GeGLU / SwiGLU detector-writer built on `unit_patch`.

    - `gate_direction` [H]: detector vector over `mlp_input` (e.g. from `fit_margin_gate`).
    - `write_direction` [H]: total vector added to `down_proj` output when the detector fires (~1.0).
    - `up_direction` [H]: `up_proj` row — either `constant_readout(x_keep)` (~1 on ordinary rows) or a second
      condition detector `g_B` for a single-unit multiplicative AND-gate `act(g_A . x) * ((g_B - up_threshold c0) . x)`.
    - `bias_direction` [H] & `threshold`: optional synthetic bias shift `g_eff = gate_direction - threshold * bias_direction`.
    - `up_bias_direction` [H] & `up_threshold`: optional synthetic bias shift on `up_direction` (defaults to `bias_direction`).
    - `steepness` (`gamma > 0`, default 1.0): multiplies gate pre-activations by `gamma` and divides `down_proj` by `gamma`.
      In `paired=True` mode, larger `steepness` (e.g. 3.0-5.0) shrinks the GELU/SiLU negative-lobe zone by `1 / gamma`
      and sharpens the ramp-to-plateau transition.
    - `up_scale` (default 1.0): multiplies `up_proj` by `up_scale` and divides `down_proj` by `up_scale` (keeps the
      output identical while balancing gate/up vs. down_proj norms against bf16 rounding).
    - `paired=True`: requires an even number of units (2m) and a `bias_direction` (defaults to `up_direction`).
      Each pair (2j, 2j+1) computes `[act(gamma z) - act(gamma (z - pair_shift))] / (gamma pair_shift) * (up . x) * (write_direction / m)`,
      which cancels GELU/SiLU's negative lobe on keep rows and saturates cleanly at `write_direction` on strong positives."""
    u = np.asarray(units, dtype=np.int64)
    k = len(u)
    if k < 1:
        raise ValueError("need at least 1 unit")
    gamma = float(steepness)
    if gamma <= 0:
        raise ValueError("steepness must be positive")
    u_sc = float(up_scale)
    if u_sc == 0.0:
        raise ValueError("up_scale must be non-zero")
    g = np.asarray(gate_direction, dtype=np.float64).reshape(-1)
    d = np.asarray(write_direction, dtype=np.float64).reshape(-1)
    up = np.asarray(up_direction, dtype=np.float64).reshape(-1)
    c0 = up if bias_direction is None else np.asarray(bias_direction, dtype=np.float64).reshape(-1)
    c0_up = c0 if up_bias_direction is None else np.asarray(up_bias_direction, dtype=np.float64).reshape(-1)
    g_eff = g - float(threshold) * c0 if threshold != 0.0 else g
    up_eff = (up - float(up_threshold) * c0_up if up_threshold != 0.0 else up) * u_sc

    if not paired:
        gate_rows = np.tile((gamma * g_eff)[None, :], (k, 1))
        up_rows = np.tile(up_eff[None, :], (k, 1))
        down_cols = np.tile((d / (k * gamma * u_sc))[:, None], (1, k))
    else:
        if k % 2 != 0:
            raise ValueError(f"paired=True requires an even number of units, got {k}")
        if pair_shift <= 0:
            raise ValueError("pair_shift must be positive")
        m = k // 2
        gate_rows = np.empty((k, g.shape[0]), dtype=np.float64)
        up_rows = np.tile(up_eff[None, :], (k, 1))
        down_cols = np.empty((d.shape[0], k), dtype=np.float64)
        col = d / (m * float(pair_shift) * gamma * u_sc)
        for j in range(m):
            gate_rows[2 * j] = gamma * g_eff
            gate_rows[2 * j + 1] = gamma * (g_eff - float(pair_shift) * c0)
            down_cols[:, 2 * j] = col
            down_cols[:, 2 * j + 1] = -col
    es = unit_patch(read_weight, layer, u, gate_rows, up_rows, down_cols, note=note)
    for e in es:
        e.meta.update({"construct": "unit_detector", "paired": bool(paired), "threshold": float(threshold),
                       "steepness": gamma, "up_scale": u_sc, "up_threshold": float(up_threshold)})
    return es


def null_space_projector(X: np.ndarray, rel_tol: float = 1e-3, max_span_dim: int | None = None) -> np.ndarray:
    """Compact orthonormal basis V_span [d, r] of the *used* input subspace of preserved sample rows `X` [N, d].

    Solved in the dual (N x N Gram matrix when N < d), taking milliseconds even for d = 10,240 MLP activations.
    Pass `V_span` to `project_edit(edit, V_span, complement=True)` to project out the preserved span via
    `A <- A - (A @ V_span) @ V_span.T` without ever forming a [d, d] matrix."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    n, d = X.shape
    if n == 0:
        return np.zeros((d, 0), dtype=np.float64)
    if n <= d:
        G = X @ X.T
        w, Q = np.linalg.eigh(G)
        order = np.argsort(w)[::-1]
        w, Q = w[order], Q[:, order]
        if w[0] <= 0:
            return np.zeros((d, 0), dtype=np.float64)
        keep = w >= rel_tol * w[0]
        if max_span_dim is not None:
            idx = np.flatnonzero(keep)[:max_span_dim]
        else:
            idx = np.flatnonzero(keep)
        if len(idx) == 0:
            return np.zeros((d, 0), dtype=np.float64)
        V = (X.T @ Q[:, idx]) / np.sqrt(w[idx])[None, :]
        # Re-orthonormalize for numerical accuracy near the tolerance boundary
        V, _ = np.linalg.qr(V, mode="reduced")
        return V
    C = X.T @ X
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    if w[0] <= 0:
        return np.zeros((d, 0), dtype=np.float64)
    idx = np.flatnonzero(w >= rel_tol * w[0])
    if max_span_dim is not None:
        idx = idx[:max_span_dim]
    return V[:, idx]


def null_space_basis(C_or_X: np.ndarray, rel_tol: float = 1e-3, max_dim: int | None = None, *,
                     is_samples: bool = False) -> np.ndarray:
    """Orthonormal basis U [d, k] of the directions where preserved inputs have variance below `rel_tol * max`.

    Accepts either:
    - a symmetric second-moment matrix `C [d, d]` (default when square and `is_samples=False`), or
    - a sample matrix `X [N, d]` (automatically detected when non-square, or pass `is_samples=True`), computed via
      thin/full SVD without squaring the condition number."""
    M = np.atleast_2d(np.asarray(C_or_X, dtype=np.float64))
    if is_samples or M.shape[0] != M.shape[1]:
        # Sample matrix [N, d]: right singular vectors whose squared singular value < rel_tol * s_max^2
        _, s, Vt = np.linalg.svd(M, full_matrices=True)
        n_sv = len(s)
        d = M.shape[1]
        s2 = s * s
        s2_max = float(s2[0]) if n_sv else 0.0
        # Order ascending by variance: zero-singular-value directions first, then smallest non-zero
        used = int(np.sum(s2 >= rel_tol * s2_max)) if s2_max > 0 else 0
        # Vt rows [used:d] are all orthogonal to the top `used` directions; reverse so smallest variance comes first
        U = Vt[used:, :].T[:, ::-1]
        if max_dim is not None and U.shape[1] > max_dim:
            U = U[:, :max_dim]
        if U.shape[1] == 0:
            raise ValueError("no null space at this tolerance: raise rel_tol or use fewer preserved inputs")
        return U

    w, V = np.linalg.eigh(M)
    keep = w < rel_tol * w.max()
    U = V[:, keep]
    if max_dim is not None and U.shape[1] > max_dim:
        U = U[:, :max_dim]                          # eigh sorts ascending: the least-used directions first
    if U.shape[1] == 0:
        raise ValueError("no null space at this tolerance: raise rel_tol or use fewer preserved inputs")
    return U


def project_edit(edit: ModuleEdit, basis: np.ndarray, *, complement: bool = False,
                 refit_keys: np.ndarray | None = None, lam: float = 1e-4) -> ModuleEdit:
    """Restrict an edit to a safe input subspace:
    - `complement=False` (default): `basis` is a null-space basis U [d, k] -> `A_proj = (A @ U) @ U.T`.
    - `complement=True`: `basis` is a preserved-span basis V_span [d, r] (from `null_space_projector`) ->
      `A_proj = A - (A @ V_span) @ V_span.T` (fast even for d = 10,240).
    - `refit_keys` [n_tgt, d]: optional target input activations. When provided, each row of `A_proj` is rescaled (or
      ridge-refit along the projected direction when `refit_keys` is given) to restore the original target projections
      `A @ refit_keys.T` that orthogonal projection attenuated."""
    U = np.asarray(basis, dtype=np.float64)
    A0 = edit.A.astype(np.float64)
    if U.shape[0] != A0.shape[1]:
        raise ValueError(f"basis has {U.shape[0]} rows, the edit's input size is {A0.shape[1]}")
    if complement:
        A_p = A0 - (A0 @ U) @ U.T if U.shape[1] > 0 else A0.copy()
    else:
        A_p = (A0 @ U) @ U.T
    meta = dict(edit.meta, projected="null_space_complement" if complement else "null_space",
                basis_dim=int(U.shape[1]))
    if not complement:
        meta["null_dim"] = int(U.shape[1])
    if refit_keys is not None:
        K = np.atleast_2d(np.asarray(refit_keys, dtype=np.float64))
        if K.shape[1] != A0.shape[1]:
            raise ValueError(f"refit_keys has {K.shape[1]} cols, edit input size is {A0.shape[1]}")
        # Project K into the same safe subspace and refit each row of A_p to match original target activations y = K @ a0
        K_p = (K - (K @ U) @ U.T if U.shape[1] > 0 else K) if complement else (K @ U) @ U.T
        Y_orig = K @ A0.T  # [n_tgt, rank]
        A_refit = np.empty_like(A_p)
        for r in range(A0.shape[0]):
            a_new = ridge(K_p, Y_orig[:, r], lam=lam)
            # Ensure exact orthogonality to the preserved span
            A_refit[r] = (a_new - (a_new @ U) @ U.T if U.shape[1] > 0 else a_new) if complement else (a_new @ U) @ U.T
        A_p = A_refit
        meta["refit_keys"] = int(K.shape[0])
    return ModuleEdit(edit.module, edit.B.copy(), A_p, meta)
