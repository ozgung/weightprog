"""Canonical tensor names and the architecture facts editing needs, read from a config.json (Gemma 4 or Qwen3.5).

Canonical names follow the Hugging Face checkpoint of Gemma4ForConditionalGeneration:

    model.language_model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
    model.language_model.layers.{i}.mlp.{gate,up,down}_proj.weight
    model.language_model.{embed_tokens,norm}.weight, ...layers.{i}.post_feedforward_layernorm.weight, ...layer_scalar

Each backend maps them to its own parameter names (MLX: `language_model.model.layers...`; a text-only
Gemma4ForCausalLM checkpoint: `model.layers...`).

Qwen3.5 (`model_type` qwen3_5; Qwen3.8-27B uses the same type) has the same decoder names with two differences: its
non-full-attention layers use `linear_attn` (Gated DeltaNet: `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`,
`out_proj`, all editable 2D linear projections), and the unembedding is a separate `lm_head.weight`. There
`post_attention_layernorm` is the norm BEFORE the MLP.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

PREFIX = "model.language_model."
ATTN_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")
LINEAR_ATTN_PROJ = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
LINEAR_ATTN_VECTORS = ("dt_bias", "A_log")
NORM_PARAMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
MLP_PROJ = ("gate_proj", "up_proj", "down_proj")
EDITABLE_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\."
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)|mlp\.(gate|up|down)_proj)\.weight$"
)
VECTOR_PARAM_RE = re.compile(
    r"^model\.language_model\.(?:norm\.weight|layers\.(\d+)\."
    r"(?:linear_attn\.(dt_bias|A_log)|"
    r"(input_layernorm|post_attention_layernorm|pre_feedforward_layernorm|post_feedforward_layernorm)\.weight|"
    r"(layer_scalar)))$"
)


def module_name(layer: int, proj: str) -> str:
    """Canonical weight name of a decoder-layer linear, e.g. module_name(41, "down_proj")."""
    if proj in ATTN_PROJ:
        return f"{PREFIX}layers.{layer}.self_attn.{proj}.weight"
    if proj in LINEAR_ATTN_PROJ:
        return f"{PREFIX}layers.{layer}.linear_attn.{proj}.weight"
    if proj in MLP_PROJ:
        return f"{PREFIX}layers.{layer}.mlp.{proj}.weight"
    raise ValueError(f"unknown projection {proj!r}")


def vector_name(layer: int | None, param: str) -> str:
    """Canonical parameter name of an editable 1D parameter (e.g. `vector_name(0, "dt_bias")`,
    `vector_name(5, "layer_scalar")`, `vector_name(None, "norm")`)."""
    if param == "norm":
        if layer is not None:
            raise ValueError("final norm takes layer=None")
        return f"{PREFIX}norm.weight"
    if layer is None:
        raise ValueError(f"layer is required for parameter {param!r}")
    if param in LINEAR_ATTN_VECTORS:
        return f"{PREFIX}layers.{int(layer)}.linear_attn.{param}"
    if param == "layer_scalar":
        return f"{PREFIX}layers.{int(layer)}.layer_scalar"
    if param in NORM_PARAMS:
        return f"{PREFIX}layers.{int(layer)}.{param}.weight"
    raise ValueError(f"unknown 1D parameter {param!r}")


def parse_module(name: str) -> tuple[int, str]:
    """(layer, proj) of a canonical editable name."""
    m = EDITABLE_RE.match(name)
    if not m:
        raise ValueError(f"not a canonical decoder-layer linear: {name!r}")
    return int(m.group(1)), m.group(2).split(".")[1]


def detect_arch(cfg: dict) -> str:
    """"qwen3_5" for dense Qwen3.5-type configs, "gemma4" for everything else (as before: the Gemma 4 loaders then accept
    or refuse it). Raises for the mixture-of-experts Qwen3.5, which is not supported."""
    types = {cfg.get("model_type"), (cfg.get("text_config") or {}).get("model_type")}
    if types & {"qwen3_5_moe", "qwen3_5_moe_text"}:
        raise ValueError("Qwen3.5 mixture-of-experts models are not supported")
    if types & {"qwen3_5", "qwen3_5_text"}:
        t = cfg.get("text_config") or cfg
        if t.get("num_experts"):
            raise ValueError("Qwen3.5 mixture-of-experts models are not supported")
        return "qwen3_5"
    return "gemma4"


def read_config(cfg: dict | str | Path) -> dict:
    """A config dict as is, or the config.json of a path (directory or file)."""
    if isinstance(cfg, dict):
        return cfg
    p = Path(cfg)
    return json.loads((p / "config.json" if p.is_dir() else p).read_text())


def canonical(name: str) -> str:
    """Accept a few spellings (MLX's, a text-only checkpoint's, without .weight) and return the canonical name."""
    n = name
    if n.removesuffix(".weight") in ("lm_head", "language_model.lm_head"):
        return "lm_head.weight"
    for p in ("language_model.model.", "model.language_model.", "language_model.", "model."):
        if n.startswith(p):
            n = n[len(p):]
            break
    if not n.endswith((".weight", "layer_scalar", ".A_log", ".dt_bias")):
        n += ".weight"
    return PREFIX + n


def file_stem(name: str) -> str:
    """The edit-file stem used by the original kernel: layers_41_mlp_down_proj."""
    return name.removeprefix(PREFIX).removesuffix(".weight").replace(".", "_")


@dataclass
class ModelSpec:
    """Architecture facts of a Gemma 4 or Qwen3.5 text model (from config.json; no weights needed)."""

    n_layers: int
    hidden: int
    intermediate: list[int]
    n_heads: int
    n_kv_heads: int
    head_dim: int
    global_head_dim: int
    layer_types: list[str]
    sliding_window: int
    n_kv_shared: int
    hidden_per_layer: int
    vocab: int
    softcap: float | None
    tie_embeddings: bool = True
    rms_eps: float = 1e-6
    kv_source: list[int] = field(default_factory=list)
    arch: str = "gemma4"
    linear_key_dim: int = 0
    linear_value_dim: int = 0
    linear_num_value_heads: int = 0

    @classmethod
    def from_config(cls, cfg: dict | str | Path) -> "ModelSpec":
        cfg = read_config(cfg)
        if detect_arch(cfg) == "qwen3_5":
            return cls._from_qwen(cfg)
        t = cfg.get("text_config") or cfg
        n = t["num_hidden_layers"]
        types = t.get("layer_types") or [("full_attention" if (i + 1) % 6 == 0 else "sliding_attention") for i in range(n)]
        shared = int(t.get("num_kv_shared_layers") or 0)
        first_shared = n - shared
        wide = bool(t.get("use_double_wide_mlp"))
        inter = [t["intermediate_size"] * (2 if (wide and i >= first_shared > 0) else 1) for i in range(n)]
        src = list(range(n))
        if shared:
            last = {}
            for i in range(first_shared):
                last[types[i]] = i
            for j in range(first_shared, n):
                src[j] = last[types[j]]
        return cls(n_layers=n, hidden=t["hidden_size"], intermediate=inter, n_heads=t["num_attention_heads"],
                   n_kv_heads=t["num_key_value_heads"], head_dim=t["head_dim"],
                   global_head_dim=t.get("global_head_dim") or t["head_dim"], layer_types=types,
                   sliding_window=t["sliding_window"], n_kv_shared=shared,
                   hidden_per_layer=int(t.get("hidden_size_per_layer_input") or 0), vocab=t["vocab_size"],
                   softcap=t.get("final_logit_softcapping"), tie_embeddings=bool(cfg.get("tie_word_embeddings", t.get("tie_word_embeddings", True))),
                   rms_eps=float(t.get("rms_norm_eps", 1e-6)), kv_source=src)

    @classmethod
    def _from_qwen(cls, cfg: dict) -> "ModelSpec":
        t = cfg.get("text_config") or cfg
        n = t["num_hidden_layers"]
        every = int(t.get("full_attention_interval") or 4)
        rule = ["full_attention" if (i + 1) % every == 0 else "linear_attention" for i in range(n)]
        types = list(t.get("layer_types") or rule)
        if types != rule:  # mlx_lm builds its layers from full_attention_interval alone
            raise ValueError(f"layer_types do not follow full_attention_interval={every}")
        hd = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
        kd = int(t.get("linear_key_head_dim", 0)) * int(t.get("linear_num_key_heads", 0))
        nv = int(t.get("linear_num_value_heads", 0))
        vd = int(t.get("linear_value_head_dim", 0)) * nv
        return cls(n_layers=n, hidden=t["hidden_size"], intermediate=[t["intermediate_size"]] * n,
                   n_heads=t["num_attention_heads"], n_kv_heads=t["num_key_value_heads"], head_dim=hd, global_head_dim=hd,
                   layer_types=types, sliding_window=0, n_kv_shared=0, hidden_per_layer=0, vocab=t["vocab_size"],
                   softcap=None, tie_embeddings=bool(cfg.get("tie_word_embeddings", t.get("tie_word_embeddings", False))),
                   rms_eps=float(t.get("rms_norm_eps", 1e-6)), kv_source=list(range(n)), arch="qwen3_5",
                   linear_key_dim=kd, linear_value_dim=vd, linear_num_value_heads=nv)

    @property
    def post_norm(self) -> bool:
        """Does a norm sit between a block's output and the residual (Gemma 4)? Qwen3.5 adds the output as is."""
        return self.arch == "gemma4"

    @property
    def pre_mlp_norm(self) -> str:
        """Name of the norm whose output gate_proj / up_proj read."""
        return "pre_feedforward_layernorm" if self.arch == "gemma4" else "post_attention_layernorm"

    @property
    def unembed_name(self) -> str:
        return PREFIX + "embed_tokens.weight" if self.arch == "gemma4" or self.tie_embeddings else "lm_head.weight"

    def has_self_attn(self, layer: int) -> bool:
        """False on Qwen3.5's Gated DeltaNet layers (`linear_attn`), which have no q/k/v/o projections."""
        return self.layer_types[layer] != "linear_attention"

    @property
    def first_kv_shared(self) -> int:
        return self.n_layers - self.n_kv_shared

    def has_kv(self, layer: int) -> bool:
        return layer < self.first_kv_shared

    def layer_head_dim(self, layer: int) -> int:
        return self.global_head_dim if self.layer_types[layer] == "full_attention" else self.head_dim

    def is_sliding(self, layer: int) -> bool:
        return self.layer_types[layer] == "sliding_attention"

    def module_shape(self, name: str) -> tuple[int, int]:
        """[out, in] of an editable module, from the config alone."""
        layer, proj = parse_module(name)
        if not 0 <= layer < self.n_layers:
            raise ValueError(f"layer {layer} out of range")
        hd, H = self.layer_head_dim(layer), self.hidden
        if proj in ATTN_PROJ and not self.has_self_attn(layer):
            raise ValueError(f"layer {layer} is a linear-attention layer: it has no {proj}")
        if proj in LINEAR_ATTN_PROJ:
            if self.has_self_attn(layer) or not self.linear_value_dim:
                raise ValueError(f"layer {layer} is not a linear-attention layer: it has no {proj}")
            kd, vd, nv = self.linear_key_dim, self.linear_value_dim, self.linear_num_value_heads
            return {"in_proj_qkv": (2 * kd + vd, H), "in_proj_z": (vd, H), "in_proj_b": (nv, H),
                    "in_proj_a": (nv, H), "out_proj": (H, vd)}[proj]
        q_out = self.n_heads * hd * (2 if self.arch == "qwen3_5" else 1)  # Qwen3.5's q_proj also computes the output gate
        if proj in ("k_proj", "v_proj") and not self.has_kv(layer):
            raise ValueError(f"layer {layer} is KV-shared: it has no {proj}")
        return {"q_proj": (q_out, H), "k_proj": (self.n_kv_heads * hd, H), "v_proj": (self.n_kv_heads * hd, H),
                "o_proj": (H, self.n_heads * hd), "gate_proj": (self.intermediate[layer], H),
                "up_proj": (self.intermediate[layer], H), "down_proj": (H, self.intermediate[layer])}[proj]

    def editable_modules(self) -> list[str]:
        """Every decoder-layer linear that exists in this model (E4B: 258)."""
        out = []
        for i in range(self.n_layers):
            if self.has_self_attn(i):
                for p in ATTN_PROJ:
                    if p in ("k_proj", "v_proj") and not self.has_kv(i):
                        continue
                    out.append(module_name(i, p))
            elif self.linear_value_dim:
                out += [module_name(i, p) for p in LINEAR_ATTN_PROJ]
            out += [module_name(i, p) for p in MLP_PROJ]
        return out

    def is_editable(self, name: str) -> bool:
        try:
            self.module_shape(name)
            return True
        except ValueError:
            return False

    def vector_shape(self, name: str) -> tuple[int, ...]:
        """Shape `(d,)` of an editable 1D parameter (e.g. `linear_attn.dt_bias`, `A_log`, norms, `layer_scalar`)."""
        n = canonical(name)
        m = VECTOR_PARAM_RE.match(n)
        if not m:
            raise ValueError(f"not a canonical editable 1D parameter: {name!r}")
        if n == f"{PREFIX}norm.weight":
            return (self.hidden,)
        layer = int(m.group(1))
        if not 0 <= layer < self.n_layers:
            raise ValueError(f"layer {layer} out of range")
        la_vec, norm_p, scalar_p = m.group(2), m.group(3), m.group(4)
        if la_vec:
            if self.has_self_attn(layer) or not self.linear_num_value_heads:
                raise ValueError(f"layer {layer} is not a linear-attention layer: it has no {la_vec}")
            return (self.linear_num_value_heads,)
        if scalar_p:
            if self.arch != "gemma4":
                raise ValueError(f"{self.arch} has no layer_scalar")
            return (1,)
        if norm_p in ("pre_feedforward_layernorm", "post_feedforward_layernorm") and self.arch != "gemma4":
            raise ValueError(f"{self.arch} has no {norm_p}")
        return (self.hidden,)

    def is_editable_vector(self, name: str) -> bool:
        try:
            self.vector_shape(name)
            return True
        except ValueError:
            return False

    def editable_vectors(self) -> list[str]:
        """Every editable 1D parameter (layer norms, Qwen3.5 `dt_bias`/`A_log`, Gemma 4 `layer_scalar`, final norm)."""
        out = []
        for i in range(self.n_layers):
            if not self.has_self_attn(i) and self.linear_num_value_heads:
                out += [vector_name(i, p) for p in LINEAR_ATTN_VECTORS]
            out += [vector_name(i, "input_layernorm"), vector_name(i, "post_attention_layernorm")]
            if self.arch == "gemma4":
                out += [vector_name(i, "pre_feedforward_layernorm"), vector_name(i, "post_feedforward_layernorm"),
                        vector_name(i, "layer_scalar")]
        out.append(vector_name(None, "norm"))
        return out
