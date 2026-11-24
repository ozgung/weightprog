"""MLX backend for dense Qwen3.5-type models (`model_type` qwen3_5), text only, unquantised weights.

Loading, edits, native log-probs and generation are the Gemma backend's (mlx_lm's own model and caches). Only `capture`
differs: a manual pass over the decoder layers

    h   = x + attn(input_layernorm(x))                  attn: self_attn (full) or linear_attn (Gated DeltaNet)
    out = h + down_proj(silu(gate_proj(n)) * up_proj(n))   n = post_attention_layernorm(h)

with no post-norm, layer scalar, per-layer input or softcap. The attention blocks are called as modules, so `capture` does
not re-implement the recurrence; `attn` (weights) exists on full-attention layers only. Parameters the checkpoint keeps
in float32 (`A_log`, `linear_attn.norm`) stay float32 under a half-precision dtype, as in a native mlx_lm load.
"""

from __future__ import annotations

import numpy as np

from .base import check_capture_request
from .mlx_backend import MLXBackend

KEEP_FLOAT32 = (".A_log", ".linear_attn.norm.weight")


class MLXQwenBackend(MLXBackend):
    arch = "qwen3_5"

    def load(self, model_dir, dtype: str | None = "bfloat16", device: str | None = None):
        from ..names import read_config

        cfg = read_config(model_dir)
        if cfg.get("quantization") or cfg.get("quantization_config"):
            raise NotImplementedError("quantised Qwen3.5 checkpoints are not supported yet")
        super().load(model_dir, dtype, device)
        self.dtype = str(self.params[self._pre + "embed_tokens.weight"].dtype)
        return self

    def _cast(self, want) -> None:
        mx = self.mx
        from mlx.utils import tree_flatten, tree_unflatten

        new = []
        for k, v in tree_flatten(self.model.parameters()):
            t = mx.float32 if k.endswith(KEEP_FLOAT32) else want
            if mx.issubdtype(v.dtype, mx.floating) and v.dtype != t:
                new.append((k, v.astype(t)))
        if new:
            self.model.update(tree_unflatten(new))

    def capture(self, ids, positions, layers=(), what=("resid",), attn_layers=(), patch_resid=None) -> dict:
        mx = self.mx
        import mlx.nn as nn
        from mlx_lm.models.base import create_attention_mask

        what = check_capture_request(what)
        layers = sorted({int(i) for i in layers})
        attn_layers = sorted({int(i) for i in attn_layers}) if "attn" in what else []
        ids = [int(t) for t in ids]
        pos_l = self._positions(positions)
        if max(pos_l) >= len(ids):
            raise ValueError("position beyond the sequence")
        tm = self.tm
        n = len(tm.layers)
        for i in layers + attn_layers:
            if not 0 <= i < n:
                raise ValueError(f"layer {i} out of range")
        for i in attn_layers:
            if not self.spec.has_self_attn(i):
                raise ValueError(f"layer {i} is a linear-attention layer: it has no attention weights")
        h = tm.embed_tokens(mx.array(ids)[None])
        mask = create_attention_mask(h, None)
        pos = mx.array(pos_l)
        keep = {k: [] for k in ("resid", "resid_pre", "resid_mid", "mlp", "mlp_out", "attn")}
        f32 = lambda a: np.array(a.astype(mx.float32))  # noqa: E731
        for i, layer in enumerate(tm.layers):
            want = i in layers
            if want and "resid_pre" in what:
                keep["resid_pre"].append(f32(h[0, pos]))
            xa = layer.input_layernorm(h)
            if i in attn_layers:
                keep["attn"].append(self._attn_weights(layer.self_attn, xa, pos))
            h = h + (layer.linear_attn(xa, None, None) if layer.is_linear else layer.self_attn(xa, mask, None))
            if want and "resid_mid" in what:
                keep["resid_mid"].append(f32(h[0, pos]))
            xm = layer.post_attention_layernorm(h)
            act = nn.silu(layer.mlp.gate_proj(xm)) * layer.mlp.up_proj(xm)
            if want and "mlp" in what:
                keep["mlp"].append(f32(act[0, pos]))
            mo = layer.mlp.down_proj(act)
            if want and "mlp_out" in what:
                keep["mlp_out"].append(f32(mo[0, pos]))
            h = h + mo
            if patch_resid and i in patch_resid:  # activation patching: overwrite the residual after layer i
                hp = np.array(h.astype(mx.float32))
                for p_, v in patch_resid[i].items():
                    hp[0, int(p_)] = np.asarray(v, dtype=np.float32)
                h = mx.array(hp).astype(h.dtype)
            if want and "resid" in what:
                keep["resid"].append(f32(h[0, pos]))
            mx.eval(h)
        out = {"positions": np.array(pos_l), "layers": np.array(layers, dtype=np.int64),
               "attn_layers": np.array(attn_layers, dtype=np.int64)}
        for k, v in keep.items():
            if v:
                out[k] = np.stack(v)
        if "logits" in what:
            hn = tm.norm(h[0, pos])
            lg = tm.embed_tokens.as_linear(hn) if self.spec.tie_embeddings else self.lm.lm_head(hn)
            out["logits"] = np.array(lg.astype(mx.float32))
        return out

    def _attn_weights(self, att, x, pos) -> np.ndarray:
        """Softmax attention weights [heads, P, L] of a full-attention layer at `pos` (before the output gate)."""
        mx = self.mx
        B, L, _ = x.shape
        nH, nKV = att.num_attention_heads, att.num_key_value_heads
        q, _gate = mx.split(att.q_proj(x).reshape(B, L, nH, -1), 2, axis=-1)
        q = att.rope(att.q_norm(q).transpose(0, 2, 1, 3))
        k = att.rope(att.k_norm(att.k_proj(x).reshape(B, L, nKV, -1)).transpose(0, 2, 1, 3))
        q = q[:, :, pos, :].astype(mx.float32)
        k = mx.repeat(k, nH // nKV, axis=1).astype(mx.float32)
        s = (q @ k.transpose(0, 1, 3, 2)) * att.scale
        s = mx.where((mx.arange(L)[None, :] <= pos[:, None])[None, None], s, -1e30)
        return np.array(mx.softmax(s, axis=-1)[0])
