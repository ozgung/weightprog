"""Attention-head scoped weight-editing constructors (`o_proj` and `v_proj` on full/sliding self-attention layers).

Every constructor operates on a single head (or set of heads) using exact low-rank `ModuleEdit`s:
- `head_scale_edit`: zero-ablate (`scale=0.0`), damp (`0 < scale < 1`), or amplify (`scale > 1`) specific heads in `o_proj`.
- `head_ablate_direction`: rank-1 directional ablation scoped to one head's `o_proj` output slice.
- `head_steer_edit`: rank-1 gated write inside one head's `o_proj` slice.
- `v_proj_steer_edit`: rank-1 gated write into one KV head's `v_proj` slice (where the layer has its own KV).
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from ..edits import ModuleEdit, compress_factors
from ..names import ModelSpec, module_name


def head_slice(spec: ModelSpec, layer: int, head: int, *, kv: bool = False) -> slice:
    """Column slice (for `o_proj`) or row slice (for `v_proj` with `kv=True`) owned by `head` in `layer`."""
    if not 0 <= layer < spec.n_layers:
        raise ValueError(f"layer {layer} out of range")
    if not spec.has_self_attn(layer):
        raise ValueError(f"layer {layer} is a linear-attention layer (no self_attn heads)")
    n_h = spec.n_kv_heads if kv else spec.n_heads
    if not 0 <= head < n_h:
        raise ValueError(f"head {head} out of range 0..{n_h - 1}")
    hd = spec.layer_head_dim(layer)
    return slice(head * hd, (head + 1) * hd)


def head_scale_edit(read_weight: Callable[[str], np.ndarray], spec: ModelSpec, layer: int,
                    heads: int | Sequence[int], scale: float, note: str = "") -> ModuleEdit:
    """Scale one or more attention heads' `o_proj` contribution by `scale` (`0.0` = zero-ablate, `>1.0` = amplify).

    Returns a compressed `ModuleEdit` on `layers.{layer}.self_attn.o_proj.weight` whose delta is zero outside the
    selected head column slices."""
    hs = [int(heads)] if isinstance(heads, (int, np.integer)) else [int(h) for h in heads]
    if not hs:
        raise ValueError("heads must be non-empty")
    if len(set(hs)) != len(hs):
        raise ValueError("duplicate head indices")
    name = module_name(layer, "o_proj")
    W = np.asarray(read_weight(name), dtype=np.float64)
    hd = spec.layer_head_dim(layer)
    H, D = W.shape
    c = float(scale) - 1.0
    B_parts, A_parts = [], []
    for h in hs:
        sl = head_slice(spec, layer, h, kv=False)
        B_parts.append(c * W[:, sl])
        sel = np.zeros((hd, D), dtype=np.float64)
        sel[np.arange(hd), np.arange(sl.start, sl.stop)] = 1.0
        A_parts.append(sel)
    B_c, A_c = compress_factors(np.concatenate(B_parts, axis=1), np.concatenate(A_parts, axis=0))
    return ModuleEdit(name, B_c, A_c, {"construct": "head_scale", "heads": hs, "scale": float(scale), "note": note})


def head_ablate_direction(read_weight: Callable[[str], np.ndarray], spec: ModelSpec, layer: int, head: int,
                          direction: np.ndarray, strength: float = 1.0, note: str = "") -> ModuleEdit:
    """Rank-1 directional ablation of unit `direction` [H] scoped strictly to `head`'s columns in `o_proj`."""
    sl = head_slice(spec, layer, int(head), kv=False)
    name = module_name(layer, "o_proj")
    W = np.asarray(read_weight(name), dtype=np.float64)
    u = np.asarray(direction, dtype=np.float64).reshape(-1)
    u = u / np.linalg.norm(u)
    A = np.zeros((1, W.shape[1]), dtype=np.float64)
    A[0, sl] = u @ W[:, sl]
    B = (-float(strength) * u)[:, None]
    return ModuleEdit(name, B, A, {"construct": "head_ablate_direction", "head": int(head),
                                   "strength": float(strength), "note": note})


def head_steer_edit(spec: ModelSpec, layer: int, head: int, gate: np.ndarray, direction: np.ndarray,
                    alpha: float = 1.0, note: str = "") -> ModuleEdit:
    """Rank-1 gated steering inside `head`'s slice of `o_proj`: adds `alpha * direction * (gate . head_out)`."""
    sl = head_slice(spec, layer, int(head), kv=False)
    hd = spec.layer_head_dim(layer)
    g = np.asarray(gate, dtype=np.float64).reshape(-1)
    d = np.asarray(direction, dtype=np.float64).reshape(-1)
    if g.shape != (hd,):
        raise ValueError(f"gate must have length {hd}, got {g.shape}")
    if d.shape != (spec.hidden,):
        raise ValueError(f"direction must have length {spec.hidden}, got {d.shape}")
    A = np.zeros((1, spec.n_heads * hd), dtype=np.float64)
    A[0, sl] = g
    B = (float(alpha) * d)[:, None]
    return ModuleEdit(module_name(layer, "o_proj"), B, A,
                      {"construct": "head_steer", "head": int(head), "alpha": float(alpha), "note": note})


def v_proj_steer_edit(spec: ModelSpec, layer: int, kv_head: int, gate: np.ndarray, direction: np.ndarray,
                      alpha: float = 1.0, note: str = "") -> ModuleEdit:
    """Rank-1 gated steering into KV head `kv_head`'s slice of `v_proj`: adds `alpha * direction * (gate . x_norm)`.
    Raises if `layer` is KV-shared or a linear-attention layer."""
    if not spec.has_kv(layer):
        raise ValueError(f"layer {layer} is KV-shared and has no v_proj")
    sl = head_slice(spec, layer, int(kv_head), kv=True)
    hd = spec.layer_head_dim(layer)
    g = np.asarray(gate, dtype=np.float64).reshape(-1)
    d = np.asarray(direction, dtype=np.float64).reshape(-1)
    if g.shape != (spec.hidden,):
        raise ValueError(f"gate must have length {spec.hidden}, got {g.shape}")
    if d.shape != (hd,):
        raise ValueError(f"direction must have length {hd}, got {d.shape}")
    B = np.zeros((spec.n_kv_heads * hd, 1), dtype=np.float64)
    B[sl, 0] = float(alpha) * d
    A = g[None, :]
    return ModuleEdit(module_name(layer, "v_proj"), B, A,
                      {"construct": "v_proj_steer", "kv_head": int(kv_head), "alpha": float(alpha), "note": note})
