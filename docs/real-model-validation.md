# Real-model validation

Everything in `tests/` runs on tiny random Gemma 4 checkpoints. The checks below need the real Gemma 4 E4B and the
study's recorded calls; their scripts live with the study's experiment kit (`weightprog_study/scripts/` in the
project repository), because they replay `edit_file` calls. They validate this library's backends. They were
run once for this release (2026-11-07; results at the end) and all five passed. Run them again before using a backend
for a comparison that matters, after any mlx, mlx-lm, torch or transformers upgrade, and record the outputs next to the
study they serve.

Requirements: the E4B checkpoint directory (`config.json`, `model.safetensors` ~16 GB bf16, `tokenizer.json`); for
MLX a Mac with about 24 GB of free unified memory and no other model process on the GPU; for torch a CUDA GPU with
about 18 GB (the study's port peaked at 17.4 GB on an L4).

## 1. MLX backend vs the study server's cached base generations

```bash
python weightprog_study/scripts/validate_mlx_vs_cache.py \
  --model-dir .../gemma-4-e4b-it-qat-q4_0-unquantized \
  --calls     .../outputs/weight_edit/shared/search_r2/calls.jsonl \
  --cache     .../outputs/weight_edit/wsp_cache/base_gen.jsonl \
  --fullcall-cache .../outputs/weight_edit/wsp_cache/base_fullcall.jsonl \
  --n 40 --out mlx_vs_cache.json
```

Pass: greedy (draw 0) and sampled (draw 1) generations token-identical in all or nearly all of the 40 calls; full-call
greedy pairs identical. Why it should pass: the backend's decode loop equals `mlx_lm.generate.generate_step` for
greedy and seeded sampled draws (tested on the tiny model), prefill uses the same 2048-token chunks, seeds are the
server's `seed_of(key, draw)`, and bf16 kernels are deterministic on one machine. Different mlx / mlx-lm versions
can change kernels; record the versions.

## 2. PyTorch backend vs MLX backend

```bash
python weightprog_study/scripts/validate_torch_vs_mlx.py run --backend mlx   --model-dir M --calls C --keys K --n 40 --out mlx.jsonl
python weightprog_study/scripts/validate_torch_vs_mlx.py run --backend torch --model-dir M --calls C --keys K --n 40 --out torch.jsonl --device cuda
python weightprog_study/scripts/validate_torch_vs_mlx.py compare mlx.jsonl torch.jsonl
```

Pass: greedy frozen-prefix text identical in at least ~95 % of calls, outcomes identical after scoring, native
log-probs of the recorded old_string within a few tenths of a nat at worst and ~0 at the median. The study's earlier
port (same HF classes, an L4, 40 gate calls) measured greedy text identical 39/40, outcome 40/40, log-probs within
0.12 nats max, median 0.000. Sampled draws are not compared (different RNGs by design).

For a Kaggle notebook: install with `pip install -e ".[torch]"` (transformers with Gemma 4), attach the model,
and run step 2's torch half there; compare with an MLX file produced on a Mac.

## 3. Closed-form tail prediction on E4B

```bash
python weightprog_study/scripts/validate_tail_prediction.py --backend mlx --model-dir M --calls C --edit RUN_OR_EDIT_DIR --n 8 --out tail.json
```

Needs any edit on `layers.41.mlp.down_proj` (for example a proposer's frozen edit). Pass: the exact tail prediction
agrees with the measured logit change to bf16 rounding on the top-20 base tokens; the linear prediction correlates
strongly with it. E4B's top logits lie mostly between 16 and 32 (the final soft cap is 30), where bf16 values are 0.125
apart, so a change measured as the difference of two bf16 forwards carries about 0.1-0.16 logit of rounding. (An
earlier version of this page said "a few hundredths"; that was too tight.) The first-order prediction is good for small
shifts but can miss large ones badly; use the exact prediction for strong edits. This also checks the per-layer-input
branch and layer scalar on the real weights.

## 4. Capture vs native forward on long prompts

`capture(..., what={"logits"})` against `logprobs` on a 14k-token prompt. In float32 they agree to 1e-4 on the tiny
model. In bf16 on E4B the study's server saw differences up to about 0.5 nats on long prompts between its manual
capture forward and the native cached forward (and at most 0.04 nats in a short smoke test), which is why read
requests report the native log-probs and keep the manual ones separately. Expect the same order here.

## 5. Gate reproduction (already automated)

```bash
WEIGHTPROG_GATE_DIR=.../outputs/weight_edit/claude/gate_r2 \
WEIGHTPROG_REPLAY_DIR=.../outputs/weight_edit/claude/replay_ood \
pytest tests/test_gate_regression.py tests/test_controls.py
```

This reads the study's scored generation files (read-only) and checks that `weightprog.gate.analyze` reproduces
`gate_r2_report.json` exactly, that the full-call summaries equal the recorded base / Opus numbers, and that the
stored matched controls are regenerated bit for bit. It passed for this release.

## Results, 2026-11-07

weightprog 91edc21. MLX: Apple M4 Max, mlx 0.32.4, mlx-lm 0.32.2, bf16. Torch: NVIDIA L4 (Colab), torch 2.14.1+cu130,
transformers 5.22.1, bf16. Calls: the study's round-2 search set. Edit for check 3: the study's frozen Fable round-2
edit (layer 41 `down_proj`, rank 2).

| Check | MLX | Torch | Verdict |
|---|---|---|---|
| 1. MLX vs the study server's cache (40 calls) | greedy 40/40 and sampled 40/40 token-identical; full-call greedy 30/30 | n/a | pass |
| 2. Torch vs MLX (40 calls) | greedy text identical 40/40; full-call 39/40; log-probs of the recorded `old_string` median 0.000, max 0.48 nats | (same comparison) | pass; the max is one token at log-prob −3.8 against −3.3, and the next largest is 0.10 |
| 3. Tail prediction (8 calls) | exact error median 0.12, max 0.14 logit; linear correlation median 0.96 (min 0.92); measured shifts up to 13.8 | exact error median 0.12, max 0.16; correlation median 0.96 (min 0.92); shifts up to 13.9 | pass, against the corrected expectation above; on the 13.8 shift the linear prediction was off by 11.4 |
| 4. Capture vs native (3 longest prompts given to each run: MLX 17.8k-19.9k tokens, torch 15.8k-17.5k) | target tokens max 3.7e-4 nats; top-1 83/83; whole vocabulary row max 0.60 | target tokens max 1.1e-4; top-1 124/124; row max 0.86 | pass: differences sit in the deep tail of the row, as the study's server saw |
| 5. Gate reproduction (now in `weightprog_study`) | 5 tests passed | n/a | pass |

The raw outputs of these runs stay with the study; they contain competition task text and are not in this repository.

## Qwen3.5-9B, 2026-11-25 (MLX backend)

Branch `qwen35-backend`, uncommitted at the time. Qwen/Qwen3.5-9B revision c202236, checksums equal to Hugging Face's.
Apple M4 Max 48 GB, mlx 0.32.4, mlx-lm 0.32.2, bf16; reference: transformers 5.20.2, torch 2.15.0, CPU, bf16.
Script: `scripts/validate_qwen.py` (mlx, torch, compare). Prompts: three short chats (thinking off) and 1,200 tokens of
reference text.

| Check | Result |
|---|---|
| MLX vs transformers, 1,200 tokens | actual next tokens: median difference 0.0007 nats, p99 0.16, max 0.24; KL 0.0006 per token; top-1 99.3 %; NLL 1.0143 vs 1.0149 |
| MLX vs transformers, short chats (27-31 tokens) | median 0.002-0.005, max 0.15; KL 0.001; top-1 100 %, 100 %, 96 % (1 of 28 positions) |
| Chat template, thinking off | `render_chat` equals transformers' `apply_chat_template`, 3 of 3 |
| `capture` vs native, one pass | at most 4e-6; weak evidence, both call the same modules |
| `capture` vs chunked cached prefill, 5,000 tokens (repeated text) | top-1 63 of 63, but actual tokens differ by up to 1.7 nats, whole row up to 3.2 |
| Cached greedy decode vs full forward | 70 of 70 tokens |
| Tail prediction, layer 31 | shifts up to 1.6, 5.5 and 10.0: error median 0.02, max 0.08-0.10 (bf16 rounding) |
| Edit restore | weights and log-probs bit for bit |
| Speed, memory | 64 tokens in 2.4 s (about 27 tokens/s, short prompt); 17.9 GB active, 23.5 GB peak (full log-probs at 1,200 positions) |

**Long prompts.** Log-probs depend on how the prompt is split into prefill chunks. Against transformers on a 5,000-token
(repeated) and a 2,708-token text, last 63 positions, MLX in one pass and in chunks of 256-2,048 are all similarly far from
it: KL 0.0005-0.0021 (5,000) and 0.0012-0.0015 (2,708) per token, top-1 98-100 %, and the default chunk (2,048) is the
closest on both. So chunking is not less accurate than one pass; the spread looks like bf16 rounding (cause not
proven). It is not small for unlikely tokens: at one position the actual next token has log-prob -5.0 in transformers and
-3.2 to -6.7 across the MLX variants. On the 2,708-token text the actual tokens differ by at most 0.15. Compare arms on the
same prompt and `prefill_chunk`, and treat margins of unlikely tokens on long repetitive prompts as uncertain by nats.
Prompts under 2,048 tokens use one chunk for everything but the last position.

**End to end.** One small `evaluate` run (8 contrast targets, 3 generated keep cases, 2 draws, 1 control, side effects) with
a gate + direction edit in layer 31 ran through: 7 s for base and arms, 11 s for side effects. The edit was fitted on the
same 8 prompts, so its PASS says nothing about generalisation. The real tokenizer has no `<bos>`, `<eos>` or
`<turn|>`; generation stops at `<|im_end|>` and `<|endoftext|>`. `second_moment` (48 positions, layer 20) gave the
12,288 x 12,288 matrix (1.21 GB) in 0.7 s.

Not run on Qwen 9B: `kv_update` / `residual_write_value` on the real model, PEFT export, `weightprog` CLI commands, an edit
judged on holdout cases, any quantised checkpoint.

### Phase C self-editing Track A on Qwen3.5-9B, 2026-12-01 (`v0.4.0-dev`, MLX)

Isolated `weightprog serve` self-repair harness (`self_edit.py`, `base_replace` + `max_passes=20`, `max_turns=16`, `held_out=64` across 8 deterministic arithmetic families; intact `Qwen/Qwen3.5-9B` base accuracy `60.9%`, reference NLL `1.606`):

| Draw | Damaged (`ho` / NLL) | `E1` blind rule | `E2` 20-pass search | Arm `A` (raw Py) | Arm `B1` (+guardrail) | Arm `B2` (+`tables()`) |
|---|---:|---:|---:|---:|---:|---:|
| `S` (L21 `+200σ` 8 rows) | `3.1%` / `5.29` | **`59.4%` (`r=+0.97`)** | — | **`53.1%` (`r=+0.86`, `NLL 1.68`)** | `3.1%` (`r=0.00`) | `3.1%` (`r=0.00`) |
| `H1` (L20 negated `down_proj`) | `18.8%` / `2.00` | `18.8%` (`r=0.00`) | **`60.9%` (`r=+1.00`)** | `18.8%` (`r=0.00`) | `18.8%` (`r=0.00`) | `18.8%` (`r=0.00`) |
| `H1` (L16 negated `down_proj`) | `35.9%` / `1.72` | `35.9%` (`r=0.00`) | **`60.9%` (`r=+1.00`)** | `35.9%` (`r=0.00`) | `35.9%` (`r=0.00`) | `35.9%` (`r=0.00`) |

Findings: (1) `H1` cleanly separates non-statistical repair from statistical rules (`E1` gets `r=0.00` on both `H1` draws while `E2` gets `1.00`, and `layer_diagnostic_table` shows a `+1.22` nat `logit_lens_nll` jump at L20 `6.83 → 8.05` while all weight-norm columns stay normal); (2) `Qwen3.5-9B` autonomously repaired statistical corruption `S` (`3.1% → 53.1%`, `0` forward passes in Arm A), caused **zero harm** across all runs (B1's mandatory `test` guardrail caught and reverted an erroneous layer-overwrite attempt), and could **not** solve non-statistical `H1` (`0/6` across A/B1/B2). The 9B dry-run also surfaced and fixed three real-model `RemoteBackend` / workspace edge cases before 27B (`>2 GiB` HTTP socket `EINVAL` on `lm_head` fixed via server-side `/diagnostic_table` + 64 MiB chunked reads; `test` pass-budget charging; `stage_edit` type validation and REPL-style last-expression echo).

## Qwen3.5-0.8B, 2026-11-30 (`v0.4.0-dev`, MLX vs. `TorchQwenBackend` + held-out mid-layer edit)

`Qwen/Qwen3.5-0.8B` (`24` layers, `hidden=1024`, `intermediate=3584`, full-attention layers `[3, 7, 11, 15, 19, 23]`,
18 Gated DeltaNet layers), `bfloat16`, Apple M4 Max 48 GB. Validated `MLXQwenBackend` vs. `TorchQwenBackend` (CPU,
`bf16`) and ran a single-shot held-out behavioral edit on MATH-500 thinking loops + IFEval `keep`.

### Backend parity (`MLXQwenBackend` vs. `TorchQwenBackend`, `bf16`)

| Check | Result |
|---|---|
| RMSNorm `+1` normalization (`input_layernorm`, `post_attention_layernorm`, `norm`, `linear_attn.norm`) | max diff `0.0039` (`1` bf16 ULP; `0.0156` on `norm.weight` around `4.3`); `dt_bias` and `A_log` exact (`0.0`) |
| 1,200-token reference text (`reference_texts("eval")`) | target median diff `0.0040` nats, p99 `0.157`, max `0.258`; KL `0.00081`; top-1 `98.3%`; NLL `1.5942` vs. `1.5919` |
| 3 short chats (`thinking=False`) | top-1 `100%` on all 3; KL `0.00089–0.00098` |
| `capture` parity (`resid`, `mlp`, `attn`, `logits`) | median abs diff: `resid 0.00098`, `mlp 0.00085`, `attn 6.6e-7`, `logits 0.031` |
| Exact tail prediction (`L23`, `calibrate_amplitude` target `3.0` nats) | `unmerged=True` max err `0.090` (MLX) / `0.077` (Torch) vs. `0.273–0.282` merged `bf16`; bit-exact restore |
| 1D `vector_edit` (`L12 dt_bias +0.5`) & `replace_weights` (`-L12 down_proj`) | logprobs move (`0.31–0.34` and `12.9–13.1` nats); weights & logprobs restored bit-for-bit on both backends |
| `head_ablation_sweep` (`L23`) | both MLX and Torch identify `L23 H06` as top causal head |

### Held-out mid-layer edit: MATH-500 thinking loops + IFEval `keep` (84 unseen cases)

Edit `L15+19_sub_sc6_th0.5`: **mid-layers 15 & 19 only** (no last-layer Layer-23 edit), **2 quiet MLP units per layer**
(6 modules, rank 2 per module), built with `v0.4.0` primitives (`contrast_subspace`, `embedding_readout`,
`fit_margin_gate(..., basis=U)`, `unit_detector(..., paired=True, steepness=4.0, threshold=0.5)`, `quiet_units(..., act_max=...)`),
evaluated `unmerged=True` at `max_new=1536` (MATH-500, `thinking=True`) and `max_new=512` (IFEval, `thinking=False`):

| Metric (`holdout`: 60 MATH-500 + 24 IFEval, 1,349 ref pos) | Base | **`L15+19_sub_sc6_th0.5`** | `rand1` (matched) | `rand2` (matched) |
|---|---:|---:|---:|---:|
| MATH-500 accuracy ↑ (paired perm $p = 0.0002$ vs. base) | `1.7%` (`1/60`) | **`33.3%` (`20/60`, `+31.7 pts`)** | `6.7%` (`4/60`) | `1.7%` (`1/60`) |
| `</think>` closed ↑ | `1.7%` (`1/60`) | **`90.0%` (`54/60`)** | `3.3%` (`2/60`) | `0.0%` (`0/60`) |
| Finished cleanly (`closed=1`) ↑ | `1.7%` (`1/60`) | **`35.0%` (`21/60`, `20/21` right)** | `3.3%` (`2/60`) | `0.0%` (`0/60`) |
| Loop rate ↓ (paired perm $p = 0.0002$ vs. base) | `98.3%` (`59/60`) | **`66.7%` (`40/60`, `-31.7 pts`)** | `96.7%` (`58/60`) | `100.0%` (`60/60`) |
| IFEval `keep` pass ↑ | `29.2%` (`7/24`) | **`29.2%` (`7/24`, net `0` broken)** | `29.2%` (`7/24`) | `29.2%` (`7/24`) |
| Side effects, mean KL ↓ (`reference_texts("eval")`, 1,349 pos) | `0` | **`0.000665`** (`9×–12×` quieter) | `0.008248` | `0.006024` |
| Top-1 agreement ↑ / NLL delta ↓ | `1.0000 / 0` | **`0.9904 / -0.00063`** | `0.9689 / +0.00544` | `0.9733 / -0.00197` |

### Full 500-problem MATH-500 (`max_new=4096`, vLLM `bf16` merged on Colab L4)

To verify the exact same frozen `L15+19_sub_sc6_th0.5` edit (`12,288` weights = `0.0016%` of the model; `realised_fraction_bf16 = 0.99994–1.00021` across all 6 edited modules) at full benchmark scale and full `4,096`-token budget (`vLLM 0.34.0`, greedy `T=0`, `thinking=True`, NVIDIA L4):

| Metric (`MATH-500`, all 500 problems, Levels 1–5) | Base | **`L15+19_sub_sc6_th0.5`** | Delta |
|---|---:|---:|---:|
| Accuracy ↑ (paired perm $p < 10^{-4}$) | `4.4%` (`22/500`) | **`30.4%` (`152/500`)** | **`+26.0 pts` (`6.9×`)** |
| Paired transitions (`base → edit`) | — | **`132` fixed / `2` broken** (`20` both ok, `346` both wrong) | **`66:1` fix:break** |
| `</think>` closed ↑ | `0.8%` (`4/500`) | **`89.8%` (`449/500`)** | **`+89.0 pts`** |
| Finished cleanly (`EOS < 4096`) ↑ | `0.8%` (`4/500`) | **`41.8%` (`209/500`, `72.7%` acc when finished)** | **`+41.0 pts`** |
| Mean output tokens ↓ / wall time | `4,070.5` (`988.1 s`) | **`2,910.6` (`548.5 s`)** | **`-28.5%`** |

By difficulty level: **L1** `20.9% → 60.5%` (`9 → 26/43`), **L2** `8.9% → 50.0%` (`8 → 45/90`), **L3** `1.9% → 33.3%` (`2 → 35/105`), **L4** `1.6% → 24.2%` (`2 → 31/128`), **L5** `0.7% → 11.2%` (`1 → 15/134`).

## What is untested on the real model

- MPS (torch on Apple GPUs): tested on CPU only.
- Generation with an edit applied on the torch backend (MLX: see the worked example in `docs/recipes/`, run on E4B).
- `evaluate.side_effects`, `construct.kv_update` / `second_moment` and the probe helpers: tested on tiny models only,
  except where a worked example says otherwise. Since 0.2.2-0.2.3: `kv_update`, `second_moment` and the
  `residual_write_value` solve built one edit on E4B layer 30 (the solve then lived in the experiment's script; the
  library function returns identical values on E4B captures at layers 30 and 38). Its write reached cosine 0.96-0.99
  with the intended residual change at layers 30-38 (0.90-0.96 at twice the size; dividing by `w_post` had given 0.11
  at layer 35). It was judged once on held-out cases: target passed, keep failed.
- PEFT export loaded into vLLM: tested with PEFT merge on the tiny HF model only (the study served its exported
  adapters with vLLM on Kaggle, through the same `export_peft`).
