# `weightprog` v0.4.0 Plan: Literature Review, Experiment Audit & Qwen/Self-Editing Roadmap

*Created: 2026-11-30. Durable working plan for `v0.4.0`, the fresh Qwen3.5/Qwen3.8 evaluation suite, and the revived self-editing track.*

---

## 1. Focused Literature Review Update (2025–Late 2026)

### 1.1 Weight-Space Programming (WSP) & Agentic Editing
- **Takehi, Teoh, Zhang & Khattab (MIT CSAIL, Nov 2026) — *"Sparks of Weight-Space Programming"***
  - Frontier LLMs inspect raw weight tensors as code and patch them directly without gradient descent.
  - **Canonical LLM result:** On **`Qwen3.5-0.8B`**, editing just **64 output columns of `mlp.down_proj` in Layers 15 and 19** (`131,072` params, ~`0.016%` of weights) removed the model's repetitive thinking-loop failure mode, lifting **MATH-500 from 7.9% to ~48–51%** with out-of-the-box transfer to **IFEval**.
  - *Implication for `weightprog`:* Provides a fast, standardized, literature-comparable Qwen target (`Qwen3.5-0.8B` thinking loops) that tests **mid-layer MLP editing** rather than last-layer token nudging.
- **Hu et al. (Nov 2026, `arXiv:2611.09382`) — *"Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations"***
  - Systematic evaluation across **16 editing trajectories, 7 benchmarks, and 2 Qwen scales (`Qwen3.5-0.8B` and `Qwen3.5-9B`)**.
  - Found large localized gains (+29.5 pts MATH-500, +36.7 pts IFEval, +17.1 pts SciBench, +4.4 pts GPQA Diamond) and partial cross-task transfer, **but high trajectory fragility**: **6 of 16 trajectories had to revert** to base weights, and edits became harder to localize cleanly at **9B** than **0.8B**.
  - *Implication for `weightprog`:* Directly validates `weightprog`'s core thesis — agents need reliable closed-form constructors, fast causal localization, and calibrated validation/rollback to tame trajectory variance at 9B–27B scale.
- **Fan et al. (Nov 2026, `arXiv:2611.21885`) — *"Language Models Can Rewrite Their Own Weights"* / *Self-WSP* & *Bootstrap-RSI***
  - A model edits a copy of its own weights using Python + 20 forward passes (no gradients). `Qwen3.5-27B` repairs corruption and improves reasoning; `Qwen3.5-9B` breaks itself under raw Python (`47.5% -> 0%`).
  - **Key mechanistic finding on Qwen3.5:** Shifting the 1D Gated DeltaNet recurrence gate **`linear_attn.dt_bias`** produced **~6× larger benchmark gains (`+6.6%` vs `+1.1%`)** than hidden-state projection ablation.
  - *Implication for `weightprog`:* Editing only 2D linear matrices (`W + B @ A`) leaves one of Qwen3.5/3.8's strongest, cleanest control knobs (`dt_bias`, `A_log`, norms, `layer_scalar`) locked out.

### 1.2 Closed-Form Null-Space, Multi-Layer & Long-Form Weight Editing
- **AlphaEdit (Fang et al., ICLR 2025 Oral, `arXiv:2410.02355`) & 2026 Reproducibility Stress Tests**
  - Null-space projection guarantees invariance on preserved keys in linear layers, **but 2026 stress tests showed bounded protection on architectures with nonlinear post-MLP norms (like Gemma)** and under deep sequential edits.
  - *Implication:* Pairs directly with what we measured on Gemma 4 E4B — nonlinear post-norms require exact post-norm compensation (`residual_write_value` / 1D bisection) and half-space nonlinear dead-zone gating (`unit_detector`), whereas Qwen3.5/3.8 has *no* post-MLP norm (so mid-layer residual writes are exact!).
- **AnyEdit (`arXiv:2502.05628`) & UnKE / UnKEBench**
  - Single-token last-layer edits hit an "efficacy barrier" on multi-token / long-form code and reasoning behaviors. Decomposing edits across mid-layer conceptual states (or autoregressive key segments) breaks that barrier.
- **Gated DeltaNet & Hybrid Linear Attention Mechanistic Analysis (2025–2026)**
  - Qwen3.5 and Qwen3.8 use **3:1 Gated DeltaNet (`linear_attn`) + Full Attention (`self_attn`)** (`full_attention_interval = 4`).
  - Mechanistically, Gated DeltaNet behaves as **test-time fast-weight regression** (erase-then-write recurrent state controlled by decay `A_log`, step-size `dt_bias`, write gate `in_proj_b`, decay input `in_proj_a`, and output gate `in_proj_z`), while **every 4th full-attention layer** handles crisp long-range symbolic copying/retrieval.
  - *Implication for `weightprog`:* Mid-layer localization on Qwen needs **layer-type-aware attribution** — head-level direct-logit & patching attribution on full-attention layers, plus recurrence/gate (`dt_bias`, `in_proj_a/b/z`, `out_proj`) sensitivity on Gated DeltaNet layers.

### 1.3 Synthesis: What Gaps `v0.4.0` Should Fill
Combining the lit review with the 4 `v2` usability runs (`libneon_v2`, `nolibneon_v2`, `libopus_v2`, `nolibopus_v2`), the real library gaps are:
1. **Tighter, lower-leakage general MLP constructors** (from `v2` runs — all architecture- and task-agnostic).
2. **1D parameter editing** (`dt_bias`, `A_log`, norms, `layer_scalar`) alongside 2D low-rank `W + B @ A`.
3. **Mid-layer & attention/DeltaNet localization + steering primitives** (breaking the Layer-41 tunnel vision).
4. **Full PyTorch Qwen3.5/3.8 backend + remote-server completeness** (unlocking Colab A100-80GB / H100 for unquantised 27B).

---

## 2. Audit of Existing Plans, Experiments & Code (Before Reviving Qwen / Self-Editing)

### 2.1 Audit of `docs/self-rewriting-design.md` (Nov 25 Draft)

| # | Issue / Self-Imposed Rule | Where | Why It Hurts & Recommended Fix |
|---|---|---|---|
| **S1** | **Editor restricted to `mlp.down_proj` only** | §5 (L100–101), Appendix | Locks out `linear_attn` (75% of Qwen layers), `dt_bias` (Fan et al.'s +6.6% lever), and `gate_proj`/`up_proj`. **Fix:** Expose all editable layer modules + 1D gate biases (keep a named subset only for controlled damage-repair baselines). |
| **S2** | **9B-only + stop if 0/12 on S; 27B blocked on 8-bit quantization** | §7 (L128–130) | Written for a 48 GB Mac. With **1,078 Colab compute units**, **unquantised bf16 27B (~54 GB)** fits natively on an A100-80GB / H100 — no quantization needed. **Fix:** Run both 9B (rescue test) and **27B (`Qwen3.5-27B` / `Qwen3.8-27B`)** on Colab. |
| **S3** | **Exact McNemar `alpha = 0.05` over 12 binary sessions** | §6 (L113–116) | Same low-N clinical-trial trap audited out of `weightprog` (`docs/audit-self-imposed-rules.md`). Needs a `5-to-0` split to pass and discards continuous recovery `r`, harmed rate, and pass efficiency. **Fix:** Primary metrics = paired mean recovery `r` (paired permutation / bootstrap CI), repair rate, and harmed rate. |
| **S4** | **Massive GPU spend (15–21 h) on trivial calibration level `S`** | §2 (L29–32), §3, §7 | The doc itself proves a 1-line blind heuristic solves `S` 100%, and `B2`'s `tables` immediately singles out `S`'s layer — so `B2` vs `A` on `S` mostly tests *"did the model run `tables`?"*. **Fix:** Keep `S` as a **2–3-seed smoke calibration only**; spend real budget on **`H1` (negated layer), `H2` (swapped layers)**, and **behavioral self-editing**. |
| **S5** | **Toy 60-problem arithmetic (`thinking off`)** | §2 (L17), §8 (L143) | High SE (`0.055`), not comparable to Fan et al. or MATH-500, and turning `thinking off` hides the exact reasoning-loop / `dt_bias` dynamics where Qwen WSP shines. **Fix:** Keep a clean fast synthetic set *only* for rapid damage verification (`H1`/`H2`), and evaluate behavioral self-editing on real math/code tasks (e.g. MATH-500 subset + keep/IFEval) with thinking enabled where appropriate. |
| **S6** | **Demoting behavioral editing (the library's core constructors!) to optional "Stage 4"** | §7 (L135), §9 (L154) | In Stages 1–3, `unit_detector`, `fit_margin_gate`, `kv_update`, and `null_space_projector` are never even used — only `ablate_output`. **Fix:** Make **Track A (Damage Repair `H1`/`H2`)** and **Track B (Behavioral Self-Editing with `weightprog` constructors)** co-equal tracks. |
| **S7** | **Custom one-off server instead of `weightprog serve`** | §5 (L95–98), §7 (L124) | Written before `v0.3.0` added `weightprog serve`. **Fix:** Reuse `weightprog serve` with a server-held persistent damage overlay + pass-budget wrapper + `replace_weights` endpoint so the editor never holds a `Backend` object and cannot read undamaged base weights. |
| **S8** | **Stale `refuse_rescale` conflict note** | §3 (L56–57) | Already fixed in `v0.3.0` (`refuse_rescale=False` by default). Remove workaround boilerplate. |

### 2.2 Audit of Existing Qwen Code, Mid-Layer Experiment & Examples

| # | Bug / Gap Found | Where | Impact & Fix |
|---|---|---|---|
| **Q1** | **CRITICAL `TorchQwenBackend` trap: HF Qwen3.5 stores RMSNorm weights as `weight - 1`** | `src/weightprog/construct/logit_steer.py:85`, `src/weightprog/construct/units.py:42`, `docs/other-models.md:45` | `mlx_lm` adds `+1` on load so `MLXQwenBackend` works, **but Hugging Face `Qwen3_5ForConditionalGeneration` stores raw `weight - 1` and multiplies by `(1 + w)`**. Without adding `+1` inside `TorchQwenBackend.read_weight` (and `LogitPath.from_reader`), `mlp_input`, `LogitPath`, `predict_logit_shift`, and `embedding_readout` will silently produce garbage on PyTorch Qwen! **Fix:** Normalize Qwen3.5 RMSNorm weights consistently in `TorchQwenBackend` and `SafetensorsReader` / `LogitPath.from_reader`, verified against `MLXQwenBackend` in `test_qwen.py`. |
| **Q2** | **No PyTorch Qwen backend (`TorchQwenBackend`)** | `src/weightprog/backends/__init__.py:16` | Blocks all Colab CUDA GPU runs for Qwen3.5 and Qwen3.8. **Fix:** Implement `TorchQwenBackend` supporting both merged and `unmerged=True` edits + `capture` + `replace_weights`. |
| **Q3** | **1D parameter edits blocked in `EDITABLE_RE` / `EditSet`** | `src/weightprog/names.py:29-32`, `src/weightprog/edits.py` | `dt_bias`, `A_log`, norms, and `layer_scalar` can be *read* but not *edited* via `EditSet`. Blocks Fan et al.'s strongest Qwen lever. **Fix:** Add clean `VectorEdit` (or 1D `ModuleEdit` support with additive delta vector `d`) with matched-norm random controls and bit-exact restore. |
| **Q4** | **Stale doc claim in `docs/other-models.md`** | `docs/other-models.md:40` | Still claims *"The Gated DeltaNet projections (`linear_attn.*`) are not editable"*, even though `v0.3.0` unlocked all 5 2D `linear_attn` projections. **Fix:** Update alongside `TorchQwenBackend`. |
| **Q5** | **Mid-layer selection self-sabotage (`midlayer/plan_frozen.md`)** | `outputs/weight_edit/midlayer/selected.json`, `tune_eval.log` | Rigid pre-registered rule (*largest bad-rate gain first, break ties by KL*) picked **`L30_c1_lam1`** (`+0.500`, **2/2 keep breaks**, **KL `0.0033`**) over **`L38_c1_lam1`** (`+0.479`, **0/0 keep breaks**, **KL `0.0004`**, `8×` quieter) and **`L35_c1_lam1`** (`+0.479`, **0/1 keep**, **KL `0.0008`**). **Fix:** Never rank edit candidates by raw target gain without a Pareto/safety preference (0 keep breaks + low KL first, or composite score). |
| **Q6** | **Broken flagship example (`examples/spelling/`)** | `examples/spelling/README.md` | Still 100% `other` on Gemma 4 E4B. **Fix:** Replace or supplement with a working real-model example (e.g., Qwen3.5-0.8B loop-stop or verified context-choice target). |

---

## 3. Concrete `v0.4.0` Engineering Scope (Generalizable Only)

Every addition must be **model-agnostic and task-agnostic** (tested on both tiny Gemma 4 and tiny Qwen3.5, across MLX and PyTorch where supported):

### Track 1: Generalizable Constructor & Diagnostic Upgrades (from `v2` runs)
1. **Steep ramp-to-plateau `unit_detector` + 1D post-norm amplitude calibration** (`construct/units.py`, `construct/logit_steer.py`)
   - Add `steepness: float = 1.0` ($\gamma$) and `up_scale: float = 1.0` to `unit_detector(..., paired=True)` so pairs compute a crisp plateau with negative-lobe width shrunk by $1/\gamma$.
   - Add `calibrate_unit_amplitude(tail_state, edit_builder, target_shift)` (1D bisection through exact `TailState` / post-norm).
2. **Optional two-axis multiplicative AND-gate in `unit_detector`** (`construct/units.py`)
   - Allow `up_direction` to be a second condition detector $g_B$ (with optional `up_threshold` & `up_bias_direction`), so one GeGLU/SwiGLU unit computes $\text{act}(g_A \cdot x) \cdot (g_B \cdot x)$ cleanly.
3. **Subspace-constrained `fit_margin_gate(..., basis=U)` + `contrast_subspace(...)`** (`construct/logit_steer.py`)
   - Restrict convex margin fitting to an explicit orthonormal basis $U \in \mathbb{R}^{d \times m}$ ($m \ll d$) to eliminate small-N high-dimensional overfitting.
4. **Zero-shot `embedding_readout(be, layer, token_weights)`** (`construct/logit_steer.py`)
   - Exact dual of `logit_direction`: maps a logit-space token contrast backwards through `w_final` and the layer's pre-MLP norm into `mlp_input` space.
5. **Position-weighted `second_moment(..., pos_weights=...)`** (`construct/covariance.py`)
   - Allows up-weighting high-risk syntactic / look-alike positions in the covariance matrix $C$ used by `kv_update`.
6. **Side-effect KL decomposition (`probe.ablation_kl_floor` / `side_effects` breakdown)** (`probe.py`, `evaluate.py`)
   - Separates pure unit-ablation floor KL from detector gate-leakage KL.

### Track 2: Mid-Layer, Attention-Head & Hybrid DeltaNet Primitives (from Lit Review)
7. **Full-attention head attribution & `o_proj`/`v_proj` head-level editing** (`probe.py`, `construct/attention.py`)
   - Direct logit attribution and activation patching *per attention head* (`head_patch_sweep`, `head_logit_attribution`) on full-attention layers (works on Gemma 4 sliding/full layers and Qwen3.5/3.8 every-4th full-attention layers).
   - Head-scoped `o_proj` / `v_proj` steering & ablation helpers.
8. **1D parameter edits (`VectorEdit` / 1D support in `EditSet`)** (`edits.py`, `names.py`, `controls.py`, backends)
   - Support additive edits to `linear_attn.dt_bias`, `linear_attn.A_log`, norm weights, and `layer_scalar`, with matched-norm random controls and bit-exact restore.
9. **Mid-layer "flag / relay" helper & recipe** (`docs/recipes/midlayer-steering.md`)
   - Document and test the 2-layer pattern (`L_mid` writes a clean conceptual flag via `unit_detector` or `kv_update` + `residual_write_value`; `L_last` or downstream layers act on it).

### Track 3: Qwen PyTorch Backend & Colab Remote Server
10. **`TorchQwenBackend`** (`src/weightprog/backends/torch_qwen_backend.py`)
    - Supports `Qwen3.5` (`0.8B`–`27B`) and `Qwen3.8-27B` (`model_type: "qwen3_5"`), merged & `unmerged=True` edits, `capture`, `replace_weights`, and consistent `+1` RMSNorm normalization (`Q1`).
    - Cross-checked against `MLXQwenBackend` on tiny Qwen (`tests/test_qwen.py`) and real `Qwen3.5-0.8B` / `Qwen3.5-9B`.
11. **`weightprog serve` upgrades for Colab tunneling & self-editing** (`src/weightprog/serve.py`)
    - Add server-side `second_moment` (avoid streaming multi-GB activations over SSH tunnels), `replace_weights`, optional persistent base-damage overlay + forward-pass budget counter (for self-editing sandboxes).

---

## 4. Fresh Qwen Experimental Program (Run on `v0.4.0`)

### Architecture Compatibility
Both **`Qwen3.5` (`0.8B`, `2B`, `4B`, `9B`, `27B`)** and **`Qwen3.8-27B`** share `model_type: "qwen3_5"` (`Qwen3_5ForConditionalGeneration`). One backend covers both.

### Phase A — Local Mac Fast Validation & Canonical WSP Benchmark (`Qwen3.5-0.8B`, MLX)
- **Model:** `Qwen/Qwen3.5-0.8B` (~1.6 GB bf16, runs locally in seconds).
- **Check 1 (Backend parity):** Run `scripts/validate_qwen.py` comparing `MLXQwenBackend` vs `TorchQwenBackend` (exact `capture`, `mlp_input`, `LogitPath`, `unmerged=True`, 1D `dt_bias` edit & bit-exact restore).
- **Check 2 (Canonical WSP task — thinking loops):** Build a clean `tune`/`holdout` case suite for Qwen3.5-0.8B math thinking-loop failure (target = MATH-500-style loop prompts, keep = non-looping math + IFEval-style instruction prompts) and test both **manual `weightprog` v0.4.0** (mid-layer `down_proj` + `dt_bias` + head attribution) and **agent usability** (`lib` vs `nolib`).

### Phase B — Colab A100-80GB / H100 Frontier Dense Benchmark (`Qwen3.8-27B`, PyTorch + SSH Tunnel)
- **Infra:** Start Colab A100-80GB/H100 (ask user before provisioning!), launch `weightprog serve --backend torch --model Qwen/Qwen3.8-27B`, SSH-tunnel port `8765` to Mac during awake clamshell window.
- **Check 1 (Real 27B backend check):** Fast `validate_qwen.py` smoke check on `Qwen3.8-27B` bf16 (~54 GB VRAM).
- **Check 2 (Agentic behavioral editing — candidate 27B targets, pick after census):**
  - *Primary suggestion:* **Sycophancy vs. Valid Correction** (Big-Big-SycoBench / SuperSycophantic / Anthropic Sycophancy style: resist invalid user pushback on `target`, accept genuine corrections on `keep` — built-in hard negatives, deterministic grading, requires mid-layer steering).
  - *Secondary suggestion:* **Multi-hop Knowledge / Hallucination Editing** (**MQuAKE** / **HalluEditBench** — directly tests mid-layer `kv_update` + `null_space_projector` + ripple propagation where last-layer token patches fail).
  - Run a quick census on `Qwen3.8-27B` first to verify a clean 30–70% base defect rate before freezing `tune`/`holdout` splits.

### Phase C — Revived Self-Editing Track (Audited Design, `Qwen3.5-9B` + `Qwen3.8-27B`)
- Update `docs/self-rewriting-design.md` per Section 2.1 (`S1`–`S8`) before running any counted session:
  - **Smoke calibration:** 2–3 seeds of `S` (`x200` row noise) just to verify harness & server isolation.
  - **Track A (Non-statistical self-repair):** `H1` (negated layer) & `H2` (swapped layers) comparing Raw Python (`A`) vs `weightprog` process (`B1`) vs `weightprog` instruments (`B2`) on **`Qwen3.5-9B`** (rescue test) and **`Qwen3.8-27B`** (frontier self-repair on Colab).
  - **Track B (Behavioral self-editing):** Editor fixes a real behavioral defect on its own copy using `weightprog`'s full constructor suite (2D + 1D `dt_bias`), judged on held-out target + keep + KL.

---

## 5. Execution Order & Checkpoints
1. **Finish `noise_floor_v2` run** — **Done (2026-11-30):** `libneon_v2` **1/48** (controls median 10), `libopus_v2` **2/48** (controls median 11), `nolibneon_v2` 6/48 (controls median 22), `nolibopus_v2` 19/48 (controls median 15); recorded in `docs/usability-tests.md` and `README.md` (`502330f`).
2. **Sign-off & implement `v0.4.0` offline** — **Done (2026-11-30):** All Tracks 1–3 implemented (`e59864f`, `137 passed, 1 skipped`); `docs/self-rewriting-design.md` revised to v2 (`fdcf719`).
3. **Run Phase A locally on `Qwen3.5-0.8B`** — **Done (2026-11-30):**
   - `MLXQwenBackend` vs. `TorchQwenBackend` real-model parity passed (`KL = 0.00081`, `98.3%` top-1 on 1,200 tokens, exact RMSNorm `+1` & 1D `dt_bias` / `replace_weights` restore).
   - Frozen mid-layer `v0.4.0` edit (`L15+19_sub_sc6_th0.5`, 2 quiet units per layer on L15 & L19, zero L23 edits) judged once on 84 unseen holdout cases (60 MATH-500 + 24 IFEval): MATH-500 accuracy **`1.7% → 33.3%` (`1/60 → 20/60`, `20×`, $p = 0.0002$)** vs. controls `6.7%` and `1.7%`; `</think>` closure **`1.7% → 90.0%` (`54/60`)**; IFEval keep **net `0` broken (`7/24`)**; mean KL **`0.000665`** (`9×–12×` quieter than matched controls `0.0060–0.0082`).
   - Full 500-problem MATH-500 apples-to-apples check (`max_new=4096`, greedy `T=0`, vLLM `bf16` merged on Colab L4): accuracy **`4.4% → 30.4%` (`22/500 → 152/500`, `+26.0 pts`, `6.9×`, $p < 10^{-4}$)**, **`132` fixed vs. `2` broken**, `</think>` closure `0.8% → 89.8%`, mean tokens `4,070.5 → 2,910.6` (`-28.5%`). Recorded in `docs/real-model-validation.md`.
4. **Run Phase C (`Qwen3.5-9B` locally on MLX)** — **Done (2026-12-01):** `S` (L21 noise): `E1` `r=+0.97`, Arm `A` `3.1% → 53.1%` (`r=+0.86`, `0` passes), zero harm across all runs; `H1` (L20 & L16 negated): `E1` `0.00`, `E2` `1.00`, `9B` `0/6` across `A`/`B1`/`B2` (diagnostic table isolates L20 via `+1.22` nat `logit_lens_nll` spike). Recorded in `docs/real-model-validation.md`.
5. **Provision Colab H100/G4/A100-80GB for Phase B & C (`Qwen3.8-27B`)** — waiting on Colab high-tier GPU capacity (`503 Service Unavailable` since 2026-11-30 19:45 UTC).
6. **Tag & push `v0.4.0`** once Phase B/C 27B results are recorded.
