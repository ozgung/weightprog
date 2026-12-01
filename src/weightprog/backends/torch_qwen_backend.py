"""PyTorch backend (CUDA, CPU) for dense Qwen3.5-type models (`model_type` qwen3_5, including Qwen3.8-27B).

Loads `Qwen3_5ForCausalLM` directly (mapping `model.language_model.*` automatically and skipping the vision tower).
Important RMSNorm convention: Hugging Face Qwen3.5 stores zero-centered RMSNorm weights (`w - 1`) and multiplies by
`(1 + w)` in `Qwen3_5RMSNorm`, whereas `mlx_lm` adds `+1` on load. `TorchQwenBackend.read_weight` adds `+1` on those
zero-centered norms (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, final `norm` — NOT
`linear_attn.norm`, which is standard multiplicative `Qwen3_5RMSNormGated`) so `mlp_input`, `LogitPath`,
`predict_logit_shift`, and `embedding_readout` match `MLXQwenBackend` identically.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..names import ModelSpec, canonical, read_config
from .base import check_capture_request
from .torch_backend import _DT, TorchBackend

_ZERO_CENTERED_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    ".norm.weight",
)


def _is_zero_centered_norm(name: str) -> bool:
    c = canonical(name)
    if ".linear_attn." in c:
        return False
    return c.endswith(_ZERO_CENTERED_SUFFIXES)


def _exec_device(torch, mod, fallback):
    """Return the non-meta execution device for a (possibly Accelerate-offloaded) module."""
    hk = getattr(mod, "_hf_hook", None)
    ed = getattr(hk, "execution_device", None) if hk is not None else None
    if ed is not None and str(ed) != "meta":
        return torch.device(ed)
    for p in mod.parameters(recurse=True):
        if p.device.type != "meta":
            return p.device
    return fallback


class TorchQwenBackend(TorchBackend):
    arch = "qwen3_5"

    def load(self, model_dir, dtype: str | None = "bfloat16", device: str | None = None):
        import torch
        import transformers

        self.torch = torch
        self.model_dir = Path(model_dir)
        cfg = read_config(self.model_dir)
        if cfg.get("quantization") or cfg.get("quantization_config"):
            raise NotImplementedError("quantised Qwen3.5 checkpoints are not supported yet")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.spec = ModelSpec.from_config(cfg)
        self.tokenizer = self._load_tokenizer(self.model_dir)
        tcfg = cfg.get("text_config") or cfg
        dt_name = dtype or tcfg.get("dtype") or cfg.get("dtype") or cfg.get("torch_dtype") or "bfloat16"
        tdt = getattr(torch, _DT[dt_name])
        if not hasattr(transformers, "Qwen3_5ForCausalLM"):
            raise RuntimeError("installed transformers lacks Qwen3_5ForCausalLM")
        if self.device == "auto":
            load_kw = {"dtype": tdt, "attn_implementation": self.attn_impl, "device_map": "auto"}
            if torch.cuda.is_available():
                n_gpu = torch.cuda.device_count()
                reserve = 4 if n_gpu > 1 else 6
                max_mem = {
                    i: f"{max(8, int(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)) - reserve)}GiB"
                    for i in range(n_gpu)
                }
                max_mem["cpu"] = "72GiB"
                load_kw["max_memory"] = max_mem
            self.model = transformers.Qwen3_5ForCausalLM.from_pretrained(self.model_dir, **load_kw).eval()
            self.lm = self.model.model
            self.device = str(_exec_device(
                torch, self.lm.embed_tokens, torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            ))
        else:
            self.model = transformers.Qwen3_5ForCausalLM.from_pretrained(
                self.model_dir, dtype=tdt, attn_implementation=self.attn_impl
            ).to(self.device).eval()
            self.lm = self.model.model
        self.text_config = self.lm.config
        self.params = dict(self.model.named_parameters())
        self.params.update(dict(self.model.named_buffers()))
        self._bind_offloaded_params()
        self._pre = "model."
        self.dtype = str(tdt).removeprefix("torch.")
        return self

    @staticmethod
    def _load_tokenizer(model_dir: Path):
        from .base import Tokenizer
        return Tokenizer(model_dir)

    def _key(self, name: str) -> str:
        c = canonical(name)
        if c == "lm_head.weight":
            return "lm_head.weight" if "lm_head.weight" in self.params else self._pre + "embed_tokens.weight"
        return self._pre + c.removeprefix("model.language_model.")

    def read_weight(self, name: str) -> np.ndarray:
        arr = super().read_weight(name)
        if _is_zero_centered_norm(name):
            arr = arr + np.float32(1.0)
        return arr

    def _replace(self, weights: dict[str, np.ndarray]) -> dict:
        adj = {
            name: (np.asarray(arr, dtype=np.float32) - np.float32(1.0) if _is_zero_centered_norm(name) else arr)
            for name, arr in weights.items()
        }
        return super()._replace(adj)

    def weight_names(self) -> list[str]:
        out = []
        for k in self.params:
            if k == "lm_head.weight":
                out.append("lm_head.weight")
            elif k.startswith(self._pre) and not k.endswith("_inv_freq") and ".rotary_emb." not in k:
                out.append("model.language_model." + k.removeprefix(self._pre))
        return sorted(set(out))

    def _forward(self, ids, cache, start: int, logits_to_keep=0):
        torch = self.torch
        x = torch.tensor([list(ids)], device=self.device)
        out = self.model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=logits_to_keep)
        return out.logits, out.past_key_values

    def capture(self, ids, positions, layers=(), what=("resid",), attn_layers=(), patch_resid=None) -> dict:
        torch = self.torch
        import torch.nn.functional as F
        from transformers.masking_utils import create_causal_mask
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            apply_rotary_pos_emb,
            create_recurrent_attention_mask,
        )

        what = check_capture_request(what)
        layers = sorted({int(i) for i in layers})
        attn_layers = sorted({int(i) for i in attn_layers}) if "attn" in what else []
        ids = [int(t) for t in ids]
        pos_l = self._positions(positions)
        if max(pos_l) >= len(ids):
            raise ValueError("position beyond the sequence")
        lm, cfg = self.lm, self.text_config
        n = len(lm.layers)
        for i in layers + attn_layers:
            if not 0 <= i < n:
                raise ValueError(f"layer {i} out of range")
        for i in attn_layers:
            if not self.spec.has_self_attn(i):
                raise ValueError(f"layer {i} is a linear-attention layer: it has no attention weights")
        L = len(ids)
        keep = {k: [] for k in ("resid", "resid_pre", "resid_mid", "mlp", "mlp_out", "attn")}
        f32 = lambda a: a.float().cpu().numpy()  # noqa: E731
        with torch.no_grad():
            x = torch.tensor([ids], device=self.device)
            h = lm.embed_tokens(x)
            pos_3d = torch.arange(L, device=self.device).view(1, 1, -1).expand(4, 1, -1)
            text_pos = pos_3d[0]
            rope_pos = pos_3d[1:]
            mask_kwargs = {"config": cfg, "inputs_embeds": h, "attention_mask": None,
                           "past_key_values": None, "position_ids": text_pos}
            masks = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
            pe = lm.rotary_emb(h, rope_pos)
            pos = torch.tensor(pos_l, device=self.device)
            def_dev = torch.device(self.device)
            for i, layer in enumerate(lm.layers):
                ldev = _exec_device(torch, layer, def_dev)
                if h.device != ldev:
                    h = h.to(ldev)
                pos_i = pos if pos.device == ldev else pos.to(ldev)
                pe_i = pe if pe[0].device == ldev else (pe[0].to(ldev), pe[1].to(ldev))
                tpos_i = text_pos if text_pos.device == ldev else text_pos.to(ldev)
                want = i in layers
                if want and "resid_pre" in what:
                    keep["resid_pre"].append(f32(h[0, pos_i]))
                xa = layer.input_layernorm(h)
                if i in attn_layers:
                    keep["attn"].append(self._attn_weights_qwen(layer.self_attn, xa, pe_i, pos_i, L))
                if layer.block_type == "linear_attention":
                    m_lin = masks["linear_attention"]
                    if m_lin is not None and m_lin.device != ldev:
                        m_lin = m_lin.to(ldev)
                    a_out = layer.linear_attn(hidden_states=xa, cache_params=None,
                                              attention_mask=m_lin)
                else:
                    m_full = masks["full_attention"]
                    if m_full is not None and m_full.device != ldev:
                        m_full = m_full.to(ldev)
                    a_out, _ = layer.self_attn(hidden_states=xa, attention_mask=m_full,
                                               position_ids=tpos_i, past_key_values=None, position_embeddings=pe_i)
                h = h + a_out
                if want and "resid_mid" in what:
                    keep["resid_mid"].append(f32(h[0, pos_i]))
                xm = layer.post_attention_layernorm(h)
                mlp = layer.mlp
                act = mlp.act_fn(mlp.gate_proj(xm)) * mlp.up_proj(xm)
                if want and "mlp" in what:
                    keep["mlp"].append(f32(act[0, pos_i]))
                mo = mlp.down_proj(act)
                if want and "mlp_out" in what:
                    keep["mlp_out"].append(f32(mo[0, pos_i]))
                h = h + mo
                if patch_resid and i in patch_resid:
                    hp = h.clone()
                    for p_, v in patch_resid[i].items():
                        hp[0, int(p_)] = torch.from_numpy(np.asarray(v, dtype=np.float32)).to(device=h.device, dtype=h.dtype)
                    h = hp
                if want and "resid" in what:
                    keep["resid"].append(f32(h[0, pos_i]))
            out = {"positions": np.array(pos_l), "layers": np.array(layers, dtype=np.int64),
                   "attn_layers": np.array(attn_layers, dtype=np.int64)}
            for k, v in keep.items():
                if v:
                    out[k] = np.stack(v)
            if "logits" in what:
                ndev = _exec_device(torch, lm.norm, h.device)
                h_pos = h[0, pos.to(h.device)].to(ndev)
                hn = lm.norm(h_pos)
                if self.spec.tie_embeddings:
                    w_head = self._param("lm_head.weight")
                    lg = F.linear(hn, w_head.to(device=hn.device, dtype=hn.dtype))
                else:
                    hdev = _exec_device(torch, self.model.lm_head, hn.device)
                    lg = self.model.lm_head(hn.to(hdev))
                out["logits"] = f32(lg)
            return out

    def _attn_weights_qwen(self, att, x, pe, pos, L: int) -> np.ndarray:
        """Softmax attention weights [heads, P, L] of a full-attention layer at `pos` (before the output gate)."""
        torch = self.torch
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

        B, _, _ = x.shape
        hd = att.head_dim
        q, _gate = torch.chunk(att.q_proj(x).view(B, L, -1, hd * 2), 2, dim=-1)
        q = att.q_norm(q.view(B, L, -1, hd)).transpose(1, 2)
        k = att.k_norm(att.k_proj(x).view(B, L, -1, hd)).transpose(1, 2)
        cos, sin = pe
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        rep = q.shape[1] // k.shape[1]
        kk = k.repeat_interleave(rep, dim=1).float()
        s = (q[:, :, pos].float() @ kk.transpose(-1, -2)) * att.scaling
        j = torch.arange(L, device=x.device)[None, :]
        allowed = j <= pos[:, None]
        s = torch.where(allowed[None, None], s, torch.full_like(s, -1e30))
        return torch.softmax(s, dim=-1)[0].cpu().numpy()
