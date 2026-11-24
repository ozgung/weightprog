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

## Qwen3.5 (MLX only)

`get_backend` / `open_model` pick `backends/mlx_qwen_backend.py` when `config.json` says `qwen3_5` (dense Qwen3.5; the
Qwen3.8-27B config has the same type). Results on the real Qwen3.5-9B: [real-model-validation.md](real-model-validation.md).

- **Layer:** `h = x + attn(input_layernorm(x))`, `out = h + mlp(post_attention_layernorm(h))`. No post-norm, layer scalar,
  per-layer input or softcap; the MLP is SwiGLU and `lm_head` is separate. `capture` has no `pli`.
- **Editable:** `mlp.{gate,up,down}_proj` in every layer; `self_attn.{q,k,v,o}_proj` in full-attention layers only (every
  fourth). `q_proj` is twice as wide because it also computes the output gate. The Gated DeltaNet projections
  (`linear_attn.*`) are not editable. `attn` capture exists on full-attention layers only.
- **Where an edit acts:** there is no KV-sharing tail. Only the last layer's MLP is output-local; an edit in an earlier layer
  also changes what later positions read.
- **Constructors:** `residual_write_value` returns `delta` itself, `residual_write_direction` the direction itself,
  `unit_gain` is `1 / rms(h)`. `second_moment` on the 9B (12,288 units) holds 1.2 GB.
- **Not supported:** torch, quantised checkpoints, mixture-of-experts, `LogitPath.from_reader` (the file stores norms as
  weight - 1). `export_peft` into a Qwen model is untested.
- **Cases:** Qwen writes pieces such as `.model` as one token, so a prefill ending in a bare `.` is an unnatural cut.
