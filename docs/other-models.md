# Other models

weightprog is written for Gemma 4, with a first Qwen3.5 backend (below). Some parts depend on the model and some do not:

- **Model-independent** (NumPy on arrays): the edit format (`EditSet`, `W + B A` in `.npz` files), matched random
  controls, cases, `evaluate.compare` and `Criteria`, and the linear-algebra constructors (`ridge`, `second_moment`,
  `kv_update`, `null_space_basis`, `project_edit`, ablation).
- **Gemma 4-specific:**
  - The backends load Gemma 4 classes, and `capture` recomputes Gemma 4's layer: post-norms, per-layer inputs,
    `layer_scalar`, KV sharing and the softcap.
  - `names.py` hard-codes the tensor names (`model.language_model.layers...`) and reads `ModelSpec` from a Gemma 4
    config.
  - These constructors encode the architecture: `TailState` / `predict_logit_shift`, `logit_direction` (tied
    embeddings, final norm), `unit_patch` (GeGLU), and `residual_write_value` / `residual_write_direction`
    (post-norm).

What to do:

- **Another dense Gemma 4 model (E2B, 31B):** it will probably load and run as is. Only E4B has been checked on the
  real model, so first run the checks in [real-model-validation.md](real-model-validation.md) on yours,
  above all that `capture` matches the native log-probabilities. Mixture-of-experts models (Gemma 4 26B A4B) are not
  supported.
- **Another architecture (Llama, Mistral, ...):**
  - Write a backend that implements `backends.base.Backend` (the existing ones are about 340 lines each).
  - Map its tensor names. `names.py` is not yet parameterised by backend, so this also needs a change there.
  - Evaluation, controls, `kv_update` and the null-space tools then work unchanged.
  - Adapt the Gemma-specific constructors. Most models make them simpler: no post-norm, so a residual write is the
    value itself; no softcap; a separate `lm_head`.
  - Before trusting any measurement, check that `capture` matches the native forward pass.

## Qwen3.5 / Qwen3.8 (MLX and PyTorch)

`get_backend` / `open_model` pick `backends/mlx_qwen_backend.py` (MLX) or `backends/torch_qwen_backend.py` (PyTorch
CUDA/CPU) when `config.json` says `qwen3_5` (dense Qwen3.5 `0.8B`–`27B` and `Qwen3.8-27B` share this architecture).
Results on the real Qwen3.5-9B: [real-model-validation.md](real-model-validation.md).

- **Layer:** `h = x + attn(input_layernorm(x))`, `out = h + mlp(post_attention_layernorm(h))`. No post-norm, layer scalar,
  per-layer input or softcap; the MLP is SwiGLU and `lm_head` is separate. `capture` has no `pli`.
- **Editable:** `mlp.{gate,up,down}_proj` in every layer; `self_attn.{q,k,v,o}_proj` in full-attention layers (every
  fourth); all five 2D Gated DeltaNet projections (`linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj}`)
  in linear-attention layers; plus 1D parameters (`linear_attn.{dt_bias,A_log}`, layer norms, final `norm`) via
  `vector_edit` / `ModuleEdit.vector`. `q_proj` is twice as wide because it also computes the output gate. `attn`
  capture exists on full-attention layers only.
- **RMSNorm convention:** Hugging Face Qwen3.5 checkpoints store zero-centered RMSNorm weights (`w - 1`) for
  `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, and final `norm` (not `linear_attn.norm`). Both
  `MLXQwenBackend` and `TorchQwenBackend` return effective multiplicative weights (`w`) from `read_weight`, so
  `mlp_input`, `LogitPath`, `predict_logit_shift`, and `embedding_readout` match identically across backends.
- **Where an edit acts:** there is no KV-sharing tail. Only the last layer's MLP is output-local; an edit in an earlier layer
  also changes what later positions read.
- **Constructors:** `residual_write_value` returns `delta` itself, `unit_gain` is `1 / rms(h)`. `second_moment` on the
  9B (12,288 units) holds 1.2 GB (`space="mlp_input"` is `9×` smaller at `[4096, 4096]`).
- **Not supported:** quantised checkpoints, mixture-of-experts, `LogitPath.from_reader` (use `LogitPath.from_backend`).
  `export_peft` exports 2D linear projections only (untested on Qwen) and rejects 1D vector edits.
- **Cases:** Qwen writes pieces such as `.model` as one token, so a prefill ending in a bare `.` is an unnatural cut.
