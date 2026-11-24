"""A tiny, randomly initialised Qwen3.5 checkpoint (dense, text only) in the Hugging Face layout, for tests.

    d = write_tiny_qwen("/tmp/tiny_q", seed=0)     # config.json, model.safetensors, tokenizer.json

Two full-attention and six Gated DeltaNet layers, untied lm_head, partial RoPE and the gate split off q_proj. As in the
real files, the RMSNorms around attention and MLP are stored as weight - 1 and conv1d as [C, 1, K], so loading runs mlx_lm's
`sanitize`. Tokenizer: the tiny Gemma one plus `<|im_start|>`, `<|im_end|>` and `<|endoftext|>`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..io.safetensors_np import save_file
from .tiny import build_tokenizer


def tiny_qwen_text_config(vocab_size: int, **over) -> dict:
    n = int(over.get("num_hidden_layers", 8))
    t = {"attention_bias": False, "attention_dropout": 0.0, "dtype": "float32", "eos_token_id": 1,
         "full_attention_interval": 4, "head_dim": 32, "hidden_act": "silu", "hidden_size": 64, "initializer_range": 0.02,
         "intermediate_size": 96, "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(n)],
         "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
         "linear_value_head_dim": 16, "max_position_embeddings": 4096, "model_type": "qwen3_5_text",
         "num_attention_heads": 4, "num_hidden_layers": n, "num_key_value_heads": 2, "pad_token_id": 0, "rms_norm_eps": 1e-6,
         "rope_parameters": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default",
                             "rope_theta": 10000000, "partial_rotary_factor": 0.25},
         "tie_word_embeddings": False, "use_cache": True, "vocab_size": vocab_size}
    t.update(over)
    return t


def tiny_qwen_weights(t: dict, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    H, I, V = t["hidden_size"], t["intermediate_size"], t["vocab_size"]
    nH, nKV, hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    kd = t["linear_key_head_dim"] * t["linear_num_key_heads"]
    nv, vd = t["linear_num_value_heads"], t["linear_value_head_dim"] * t["linear_num_value_heads"]
    lin = lambda o, i: (rng.standard_normal((o, i)) / np.sqrt(i)).astype(np.float32)  # noqa: E731
    norm = lambda d: (0.15 * rng.standard_normal(d)).astype(np.float32)  # noqa: E731  (stored as weight - 1)
    pre = "model.language_model."
    w = {pre + "embed_tokens.weight": (rng.standard_normal((V, H)) * 0.5).astype(np.float32), pre + "norm.weight": norm(H),
         "lm_head.weight": lin(V, H) * 4}
    for i, typ in enumerate(t["layer_types"]):
        L = f"{pre}layers.{i}."
        if typ == "full_attention":
            w[L + "self_attn.q_proj.weight"] = lin(2 * nH * hd, H)
            w[L + "self_attn.k_proj.weight"] = lin(nKV * hd, H)
            w[L + "self_attn.v_proj.weight"] = lin(nKV * hd, H)
            w[L + "self_attn.o_proj.weight"] = lin(H, nH * hd)
            w[L + "self_attn.q_norm.weight"], w[L + "self_attn.k_norm.weight"] = norm(hd), norm(hd)
        else:
            A = L + "linear_attn."
            w[A + "in_proj_qkv.weight"] = lin(2 * kd + vd, H)
            w[A + "in_proj_z.weight"] = lin(vd, H)
            w[A + "in_proj_b.weight"], w[A + "in_proj_a.weight"] = lin(nv, H), lin(nv, H)
            w[A + "conv1d.weight"] = (rng.standard_normal((2 * kd + vd, 1, t["linear_conv_kernel_dim"])) * 0.5).astype(np.float32)
            w[A + "dt_bias"] = rng.standard_normal(nv).astype(np.float32)
            w[A + "A_log"] = np.log(rng.uniform(0.1, 4, nv)).astype(np.float32)
            w[A + "norm.weight"] = (1 + 0.15 * rng.standard_normal(t["linear_value_head_dim"])).astype(np.float32)
            w[A + "out_proj.weight"] = lin(H, vd)
        w[L + "mlp.gate_proj.weight"], w[L + "mlp.up_proj.weight"] = lin(I, H), lin(I, H)
        w[L + "mlp.down_proj.weight"] = lin(H, I)
        w[L + "input_layernorm.weight"], w[L + "post_attention_layernorm.weight"] = norm(H), norm(H)
    return w


def write_tiny_qwen(out_dir: str | Path, seed: int = 0, dtype: str = "F32", **config_over) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = build_tokenizer()
    tok.add_special_tokens(["<|im_start|>", "<|im_end|>", "<|endoftext|>"])
    t = tiny_qwen_text_config(tok.get_vocab_size(), **config_over)
    cfg = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "text_config": t,
           "tie_word_embeddings": False}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    tok.save(str(out / "tokenizer.json"))
    save_file(tiny_qwen_weights(t, seed), out / "model.safetensors", default_dtype=dtype, metadata={"format": "pt"})
    return out
