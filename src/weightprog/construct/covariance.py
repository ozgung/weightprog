"""Covariance-whitened key -> value updates of an MLP down_proj (the closed form behind ROME / MEMIT).

    C, n = second_moment(be, texts, layer)                 # E[k k^T] of the layer's MLP activations on ordinary text
    edit = kv_update(layer, K, R, C, lam=..., eps=...)     # W' = W + R^T A,  A = K (lam C + K^T K + eps I)^-1

- K [n, d_ff]: the MLP activations ("keys") at the rows where the edit must act (from `probe.collect_tail(...).act`).
- R [n, H]: what down_proj's output should gain at those rows (e.g. alpha * a direction from `logit_direction`, or a
  `residual_write_direction` for a middle layer).
- C [d_ff, d_ff]: the second moment of keys on text where the edit must stay quiet (thousands of positions).

The update solves min ||dW K^T - R^T||^2 + lam * E_k ||dW k||^2 over ordinary keys k, so it hits the wanted rows and is
small, by construction, in the directions ordinary text uses: the principled version of a gate's "~0 elsewhere".
Rank = n (at most 128 rows per update; stack several for more). `lam` trades fit on K against quiet elsewhere;
`eps` keeps the system well-posed when C has fewer positions than d_ff (E4B: 10,240 units).
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from ..edits import ModuleEdit, compress_factors
from ..names import module_name


def second_moment(be, texts: Iterable[Sequence[int] | str], layer: int, bos: str | None = "<bos>",
                  stride: int = 1, skip: int = 1, *, space: str = "mlp",
                  text_weights: Sequence[float] | None = None,
                  extra_positions: Sequence[tuple[Sequence[int], Sequence[int], float]] | None = None
                  ) -> tuple[np.ndarray, int]:
    """Weighted second moment E[k k^T] over positions of `texts` (token ids or strings) for layer `layer`.
    Returns `(C [d, d] float64, n_positions)`.

    - `space="mlp"` (default): GeGLU/SwiGLU activations entering `down_proj` ([d_ff, d_ff], ~840 MB on E4B).
    - `space="mlp_input"`: pre-MLP normed residual entering `gate_proj`/`up_proj` ([H, H], ~52 MB on E4B, 16x smaller
      and matches `unit_patch` / `unit_detector`).
    - `text_weights`: optional per-text scalar weight aligned with `texts`.
    - `extra_positions`: optional list of `(ids, positions, weight)` tuples to up-weight specific high-risk syntactic or
      look-alike positions in the Gram matrix (e.g. attribute-access dots after non-target objects)."""
    if space not in ("mlp", "mlp_input"):
        raise ValueError(f"space must be 'mlp' or 'mlp_input', got {space!r}")
    if hasattr(be, "remote_second_moment"):
        return be.remote_second_moment(texts, layer, bos=bos, stride=stride, skip=skip, space=space,
                                       text_weights=text_weights, extra_positions=extra_positions)
    from .units import mlp_input

    text_list = list(texts)
    if text_weights is not None and len(text_weights) != len(text_list):
        raise ValueError("text_weights must match length of texts")
    tok = be.tokenizer
    b = tok.token_to_id(bos) if bos else None
    what = {"mlp"} if space == "mlp" else {"resid_mid"}
    C, n, total_w = None, 0, 0.0
    for idx, t in enumerate(text_list):
        ids = list(t) if not isinstance(t, str) else ([b] if b is not None else []) + tok.encode(t)
        pos = list(range(skip, len(ids), stride))
        if not pos:
            continue
        w = 1.0 if text_weights is None else float(text_weights[idx])
        if w < 0:
            raise ValueError("weights must be non-negative")
        if w == 0.0:
            continue
        cap = be.capture(ids, pos, layers=[layer], what=what)
        X = (cap["mlp"][0].astype(np.float64) if space == "mlp"
             else mlp_input(be, cap["resid_mid"][0], layer))
        term = w * (X.T @ X)
        C = term if C is None else C + term
        n += len(pos)
        total_w += w * len(pos)
    if extra_positions:
        for ids, pos_seq, weight in extra_positions:
            pos = [int(p) for p in pos_seq]
            w = float(weight)
            if not pos or w == 0.0:
                continue
            if w < 0:
                raise ValueError("extra_positions weights must be non-negative")
            cap = be.capture(list(ids), pos, layers=[layer], what=what)
            X = (cap["mlp"][0].astype(np.float64) if space == "mlp"
                 else mlp_input(be, cap["resid_mid"][0], layer))
            term = w * (X.T @ X)
            C = term if C is None else C + term
            n += len(pos)
            total_w += w * len(pos)
    if C is None or total_w == 0.0:
        raise ValueError("no positions")
    return C / total_w, n


def kv_update(layer: int, K: np.ndarray, R: np.ndarray, C: np.ndarray, lam: float = 1.0, eps: float = 1e-4,
              note: str = "", null_basis: np.ndarray | None = None, *, max_rank: int | None = None,
              rtol: float = 1e-6) -> ModuleEdit:
    """down_proj edit with dW = R^T (K (lam C + K^T K + eps I)^-1), automatically compressed to its true numerical
    rank via thin QR + SVD (or Frobenius-optimally truncated to `max_rank`). Any number of target rows `K` is allowed:
    when 500 target positions write along 2 output directions, the resulting ModuleEdit has rank 2, not 500.
    With `null_basis` U [d_ff, k] (construct.null_space_basis of the inputs to preserve), the update is solved inside
    span(U) (AlphaEdit): inputs orthogonal to U are left exactly unchanged."""
    K = np.atleast_2d(np.asarray(K, dtype=np.float64))
    R = np.atleast_2d(np.asarray(R, dtype=np.float64))
    if K.shape[0] != R.shape[0]:
        raise ValueError("K and R need one row per target position")
    if K.shape[0] == 0:
        raise ValueError("K must have at least one row")
    d = K.shape[1]
    if null_basis is None:
        M = lam * np.asarray(C, dtype=np.float64) + K.T @ K + eps * np.eye(d)
        A = np.linalg.solve(M, K.T).T                   # [n, d_ff]
    else:
        U = np.asarray(null_basis, dtype=np.float64)
        Ku = K @ U                                      # keys seen inside the null space [n, k]
        M = lam * (U.T @ np.asarray(C, dtype=np.float64) @ U) + Ku.T @ Ku + eps * np.eye(U.shape[1])
        A = np.linalg.solve(M, Ku.T).T @ U.T            # [n, d_ff], zero on the preserved span
    B_c, A_c = compress_factors(R.T, A, max_rank=max_rank, rtol=rtol)
    return ModuleEdit(module_name(layer, "down_proj"), B_c, A_c,
                      {"construct": "kv_update", "rank": int(B_c.shape[1]), "n_keys": int(K.shape[0]),
                       "lam": lam, "eps": eps, "note": note,
                       "null_dim": None if null_basis is None else int(np.asarray(null_basis).shape[1])})
