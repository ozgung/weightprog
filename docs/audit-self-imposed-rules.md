# Audit of Self-Imposed Rules & Overcaution in `weightprog` (2026-11-29)

`weightprog` originated during the Gemma 4 Kaggle paper-track study (`weight-edit-collab-20261102.md` and the library usability studies in `docs/usability-tests.md`). A systematic audit of the codebase, defaults, agent instructions, and competition experiment records confirmed that several **competition-era and clinical-trial-style self-imposed rules** were hard-coded into `weightprog`. They directly caused false `FAIL` verdicts, pushed agents away from stronger edits (or into submitting nothing), and steered users toward weaker linear constructions.

This document records **all** findings from the audit, clarifies the theoretical boundary between classical gradient training and weight-space programming, notes which rigor should be preserved, and tracks which fixes are implemented vs. remaining on the roadmap.

---

## 1. Theoretical Boundary: Classical Training vs. Weight-Space Programming

Weight-space programming (WSP) rejects **end-to-end gradient training through the neural network** (backpropagating task loss through multi-layer forward passes with SGD/AdamW). Instead, WSP constructs surgical parameter updates directly from **mechanistic circuit specifications and captured layer activations**.

In the paper-track rules, *"no gradient training"* was over-restricted into *"only unconstrained two-sided $L_2$ equality solves (`ridge` / `min_norm`), no iterative solver of any kind"*. That conflated two fundamentally different things:

- **Excluded (classical training):** Multi-epoch backpropagation through the model's weights on next-token / RL losses.
- **Valid WSP constructors:**
  1. **Closed-form spectral & linear-algebraic updates:** SVD/QR factorizations, covariance-whitened key–value solves (`kv_update`), AlphaEdit null-space projections (`null_space_basis`, `project_edit`), and post-norm Lagrange root-finding (`post_norm_reach`).
  2. **Nonlinear circuit synthesis (`unit_patch`):** Rewiring quiet GeGLU/SwiGLU MLP units so negative gate projections land in `gelu`/`silu`'s $\approx 0$ dead zone—using the transformer's native nonlinearity as a hardware rectifier.
  3. **Deterministic convex subproblems on fixed captured activations:** Solving strongly convex LP / L1 / SVM / squared-hinge (`fit_margin_gate`) or KL-penalized softmax objectives on a fixed captured activation matrix $X \in \mathbb{R}^{N \times d}$ (zero forward or backward passes through the LLM, unique global KKT optimum in milliseconds on CPU). Equality `fit_gate` penalizes overshooting $+1$ on easy positives and leaks residual error onto near-tie keep rows; half-space margin gating places zero penalty once keep rows sit safely in the negative dead zone.

---

## 2. Evaluation & Gate Rules Actively Harming Results (Highest Impact)

### 2A. Exact-string `"unchanged"` greedy-text keep check (`keep_max_changed_frac = 0.10`)

- **Where:** `src/weightprog/evaluate.py` (`Criteria.keep_max_changed_frac`, `compare`, `keep_pass`), `src/weightprog/target.py` (default `mode = "unchanged"` for rule-less keep cases).
- **Why it is broken:** Any rule-less `keep` case defaults to exact character-for-character greedy text equality. In `bfloat16`, logits sit $\approx 0.125$ nats apart with exact ties at $\approx 0.5\%$ of positions. The `nolib` agent proved that nudging *one row* by 1 bf16 ULP flips **19/60** plain prompts, and pure bf16 merge rounding noise (zero semantic effect) flips **23/60**.
- **Measured damage:**
  - With 4 holdout rule-less prompts and a `0.10` cap, **0 changes were allowed**. In the post-hoc noise-floor test (`writeup-resource.md`), **35/60 size-matched random edits (58.3%) failed** this check.
  - `libfable` achieved **0.000 bad rate**, **0/0 keep broken**, **KL = 0.00004** (20× quieter than controls), **100.0% top-1 agreement** (1,082/1,082 positions), and only **3/48** plain-prompt changes (random median 11) — yet received **`VERDICT: FAIL`** because 1 tie landed in the 4 judge prompts. Meanwhile `solwp` and `solnowp` changed **4/48** and **5/48** (actually noisier) and got **`PASS`** purely by luck (`docs/usability-tests.md`).
  - **Forced self-sabotage:** Fable 5.2 built a much stronger 2-unit edit (`final_MF`, raising tune `good` to `0.81` vs `0.65` and holdout-style `good` to `0.72` vs `0.58`) and **deliberately downgraded to 1 unit** solely to cut bf16 tie-flip risk. It also abandoned a working layers 30–32 amplifier for the same reason.
  - **Inconsistent noise-floor display:** `evaluate.py` printed controls' breakage and changed rates next to the edit while still enforcing an uncalibrated absolute threshold in `keep_pass` (explicitly flagged in `solwp/LIBRARY_NOTES.md`).
- **Status:** **Fixed** (`Criteria.keep_max_changed_frac: float | None = None` by default; still computed and printed diagnostically, gates only when explicitly set).

### 2B. Fixed integer `keep_max_broken = 2` (unscaled by $N$, one-sided, applied to stochastic draws)

- **Where:** `src/weightprog/evaluate.py` (`Criteria.keep_max_broken`, `keep_pass`).
- **Why it harms results:** Lifted directly from the escape-artefact study's `served_ok <= 2` out of 213 calls (<1%). As a library default:
  - It did not scale with the number of keep cases (20% at $N = 10$, 0.4% at $N = 500$).
  - It takes `max` over draws including stochastic $T = 0.6$ draws, ignores `fixed` (positive flips), and ignores control noise (e.g., in `midL30`, draw 1 had 1 broken & 1 fixed — identical to both random controls).
  - In the origin study, this one-sided cap killed `opus_r2` by **1 single sampled call** (2 greedy, 3 sampled of 213) and drove 3 of 4 later editors (`astra_r2`, `fable52inf_r2`, `fable52rep_r2`) to withdraw completely.
- **Status:** **Partially fixed** (`keep_max_broken: int | None = None` now scales via `keep_max_broken_frac: float = 0.05` with floor 2). **Open roadmap:** net regression (`broken - fixed`) and control-calibrated keep guards separating greedy vs. sampled draws.

### 2C. Stacking low-power exact sign tests against 3 arms + `min_good_share = 0.5` penalizing valid alternatives

- **Where:** `src/weightprog/evaluate.py` (`Criteria.p_max`, `Criteria.min_good_share`, `compare`), `src/weightprog/stats.py`.
- **Why it harms results:**
  - The exact sign test drops ties and discards magnitude, creating harsh cliff effects at small/moderate $n_{\text{nonzero}}$. On OOD-C `no_fallback`, `opus_r2` (6 better / 1 worse, 95% CI `[+0.003, +0.040]`) failed at $p = 0.0625$, and `astra62_oodc` (8 better / 2 worse) failed H1 at $p = 0.0547$ — blocking it from claiming H2 even though it **passed every shipped-rule check** ($p = 0.0112$, 1 & 2 lost of 191).
  - `min_good_share = 0.5` treats `other` as "garbage", but in real code tasks `other` includes valid alternatives (e.g., `Model.schema()['properties'].keys()` instead of `Model.__fields__`, or `json.loads` + `Model(**data)`). `midL30` hit the exact knife-edge `0.500`.
- **Status:** **Open roadmap** (replace or supplement exact sign test with paired permutation/bootstrap over task/group means; distinguish valid `other` from syntax/garbage regressions).

### 2D. Merging edits into `bfloat16` during evaluation while predicting/exporting in `float32`

- **Where:** `src/weightprog/backends/mlx_backend.py`, `src/weightprog/backends/torch_backend.py` vs. `src/weightprog/edits.py` (`export_peft`).
- **Why it harms results:** `export_peft` writes `F32` adapters (which vLLM runs unmerged as $Wx + B(Ax)$), and `predict_logit_shift` evaluates in `float64`. Yet `Backend.edits()` merges `(W + B @ A).astype(bfloat16)` in place. This both **erases weak/distributed edits** (forcing `realised_fraction` workarounds) and **injects global bf16 rounding noise** that drives the `"unchanged"` keep failures in §2A.
- **Status:** **Open roadmap** (add unmerged `Wx + B(Ax)` adapter evaluation mode in `Backend.edits()` alongside merged bf16).

---

## 3. Competition-Inherited Edit Restrictions Baked into `weightprog`

These rules came directly from the Kaggle `submission.zip` validator and Paper 1's anti-gaming spec—not from technical necessity:

### 3.1 Hard-coded `MAX_RANK = 128` + rank inflation bug in `kv_update`

- **Where:** `src/weightprog/edits.py`, `src/weightprog/construct/covariance.py`, `src/weightprog/construct/units.py`.
- **Impact:** `kv_update` hard-capped `len(K) <= 128` AND stored `ModuleEdit(..., R.T, A)` with rank = `len(K)` even when `R` was rank-1 (as in `docs/recipes/context-token-choice.md`, where `R = np.tile(..., (n_pos, 1))`). This simultaneously: (a) prevented fitting `kv_update` on >128 keys in a 10,240-d MLP where more keys are needed to prevent overfitting, and (b) inflated the rank of matched random controls (e.g., rank 49 in `midL30` for a $\approx$ rank 1–3 target write).
- **Status:** **Fixed** (added `compress_factors` via thin QR + core SVD and `ModuleEdit.compressed()`; raised default `MAX_RANK = 512` with `max_rank=None` unlimited; `kv_update` and `unit_patch` accept arbitrary counts; `export-peft --max-rank` compresses on export for rank-capped LoRA servers).

### 3.2 Hard-coded `EDITABLE_RE` blocking non-standard parameters and Qwen3.5 `linear_attn`

- **Where:** `src/weightprog/names.py`, `src/weightprog/edits.py`.
- **Impact:** Locked out $\approx 2.8\text{B}$ of E4B's 7.9B parameters (`per_layer_input_*`), norms, `layer_scalar`, embeddings, and `lm_head`. On Qwen3.5, it explicitly banned **75% of sequence-mixing layers** (`linear_attn`), including `dt_bias` and `A_log` — even though in Fan et al. (arXiv 2611.21885), shifting `linear_attn.dt_bias` produced **6× larger gains (+6.6% vs +1.1%)** than hidden-state projection ablation.
- **Status:** **Partially fixed** (unlocked all five 2D Qwen3.5 `linear_attn` projections: `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj` across `EDITABLE_RE`, `ModelSpec.module_shape`, `editable_modules`, and `export_peft`). **Open roadmap:** 1D parameter edits (biases, `dt_bias`, `A_log`, norms, `layer_scalar`) and `per_layer_input_*` / configurable `--peft-strict` preset.

### 3.3 `refuse_rescale: bool = True` by default

- **Where:** `src/weightprog/edits.py`, `src/weightprog/cli.py`.
- **Impact:** Inherited as an anti-gaming guard from Paper 1, it blocked legitimate layer-damping / scaling interventions ($W' = (1 + c)W$) and already broke the self-rewriting repair design (`H1`: negating a corrupted matrix).
- **Status:** **Fixed** (`refuse_rescale: bool = False` by default; `is_rescale` is still detected and recorded in metadata, with `--refuse-rescale` opt-in on CLI).

### 3.4 Purist ban on *any* convex/iterative solver on cached activations

- **Where:** `AGENTS.md`, `src/weightprog/construct/linear.py`, usability study `brief_template.md`.
- **Impact:** Treating any convex solver on cached activations as forbidden "training" ruled out **LP / L1 / SVM / hinge-loss / KL-constrained convex solvers** (e.g., Barry's LP, which bounds $|v \cdot h_t| \le \varepsilon$ on keep rows while changing 8× fewer weights, `writeup-3000.md`), and ruled out optimizing softmax cross-entropy + KL directly on captured `TailState` activations (milliseconds on CPU, zero backprop through the LLM). L2 ridge regression (`fit_gate`) has no dead-zone and no one-sided margin constraint, causing linear gates to leak in both directions.
- **Status:** **Partially fixed** (added deterministic active-set Newton half-space margin solver `fit_margin_gate` in `construct/logit_steer.py`; updated `AGENTS.md` and `skills/weight-editing/SKILL.md`). **Open roadmap:** LP / L1 sparse and KL-penalized `TailState` convex solvers.

---

## 4. Constructor & Doc Biases That Steered Agents Into Underperforming Designs

### 4.1 Promoting linear `fit_gate` + `gate_direction_edit` over nonlinear GeGLU `unit_patch`

- **Where:** `README.md`, `skills/weight-editing/SKILL.md`, `docs/recipes/context-token-choice.md`.
- **Evidence:** Linear `gate_direction_edit` produced **zero** judged edits in the library usability runs (`docs/methods.md`). Opus (`lib`) tried it first and dropped it because linear gates go negative on ordinary text and push logits the wrong way. Every successful edit (`lib`, `libfable`, `solwp`, `solnowp`) hand-built **thresholded one-sided GeGLU `unit_patch`** with a synthetic bias vector $c_0$ ($c_0 \cdot x \approx 1$) and negative pre-activations ($z \approx -5$) or asymmetric unit pairs $\text{gelu}(z) - \text{gelu}(z - 1)$ to cancel GELU's negative lobe. `weightprog` had no recipe for `unit_patch`, no `constant_readout` helper, no GELU-lobe-safe pair constructor, and `quiet_units` ranked by weight×activation norm rather than logit-space footprint (which `lib` had to replace).
- **Status:** **Partially fixed** (`AGENTS.md` and `skills/weight-editing/SKILL.md` now lead with `unit_patch` + `fit_margin_gate`). **Open roadmap:** dedicated `unit_patch` recipe, `constant_readout` helper, paired-unit GELU-lobe-safe builder, and logit-footprint ranking in `quiet_units`.

### 4.2 Last-layer tunnel vision & missing attention-side constructors

- **Where:** `skills/weight-editing/SKILL.md`, `docs/methods.md`.
- **Evidence:** Because `TailState` / `predict_logit_shift` only operates at the last layer (layer 41 on E4B) and `q_proj`/`k_proj`/`v_proj` have no constructors at all, agents default to last-layer token-level hacks. Yet in the gradient baseline comparison (`writeup-3000.md`), multi-layer editing (`G-tam-39`, `G-tam-411`) achieved **4–5× fewer remaining artefacts with half the lost working calls** compared to single-module layer-41 (`G-yer-39`: 23 artefacts, 13 lost vs. 4–5 artefacts, 5–7 lost).
- **Status:** **Open roadmap** (multi-layer & attention-side `q/k/v/o` constructors).

### 4.3 Unusable `second_moment` + `null_space_basis` (0 real uses across all agents)

- **Where:** `src/weightprog/construct/covariance.py`, `src/weightprog/construct/units.py`.
- **Evidence:** No agent in `lib`, `libfable`, or `astra62_oodc` ever called `null_space_basis` or `project_edit`. `second_moment` hard-codes `what={"mlp"}` ($10240 \times 10240$ dense `eigh` on CPU, ignoring `mlp_input` at $2560 \times 2560$ where `unit_patch` operates), uses a brittle `rel_tol * w.max()` cutoff, and `project_edit` projects `A` *without* refitting on target anchors (degrading target recall; `astra62_oodc` wrote its own dual $H H^\top$ + anchor-refit solver in NumPy instead).
- **Status:** **Open roadmap** (dual-form `null_space_basis` supporting `mlp_input` and target anchor refitting).

### 4.4 Still-exposed broken `residual_write_direction`

- **Where:** `src/weightprog/construct/logit_steer.py` (still listed in `AGENTS.md` and `skills/weight-editing/SKILL.md`).
- **Evidence:** Dividing by `w_post` yields **0.11 cosine** on E4B layer 35 because tiny `w_post` entries ($\approx 0.001$) explode and get crushed by RMSNorm (vs. **0.96–0.99** for `residual_write_value`).
- **Status:** **Open roadmap** (deprecate/warn in favor of `residual_write_value`).

---

## 5. Workflow & Agent-Instruction Overcaution

1. **No resident model server (`weightprog serve`):** Every CLI call reloads the 16 GB model, so every agent (`lib`, `nolib`, `libfable`, `solwp`, `solnowp`) spent its opening minutes building a custom server/worker script (`docs/usability-tests.md`), wiping out any speed benefit (`lib` took 33–43 min to first eval vs. 28 min for `nolib`). **Status: Open roadmap.**
2. **Overly defensive "withdrawal / empty-edit" framing & 4 mandatory human check-ins:** `AGENTS.md` mandates 4 user check-ins and normalizes empty/failed submissions. In `fable52inf_r2`, the agent withdrew `v6` *"in the conservative direction"* even though `v6` had not crossed its own withdrawal rules. Rigid pre-registered tie-breaking forced `midlayer` to submit `midL30` (already at 2/2 tune keep breaks, KL `0.0033`) instead of `L38 c1` (0/0 tune keep breaks, KL `0.0004`, nearly identical target gain `+0.479` vs. `+0.500`), never judging `L38 c1`. **Status: Open roadmap (streamline autonomous iteration loop in `AGENTS.md`).**
3. **Broken built-in worked example:** `examples/spelling/cases.jsonl` never elicits `color`/`colour` on E4B (100% `other`, `examples/spelling/README.md`), so agents reading the flagship example see a dead target. **Status: Open roadmap (replace with a live real-model example).**

---

## 6. Good Rigor Worth Keeping

Not all caution was harmful—these mechanisms genuinely prevented self-deception and remain intact:

- **Group-disjoint `tune`/`holdout` splits (`check_splits`):** Every study showed tune understated collateral damage on unseen domains/repos.
- **Hard-negative `keep` cases:** Same surface form, opposite context (e.g., Pydantic 2 projects or genuine backslashes) caught real over-firing.
- **Continuous side-effect metrics (`KL` and `NLL` on disjoint `reference_texts("eval")`):** Fast, smooth, non-chaotic, and cleanly separated quiet edits (`libfable` KL `0.00004`) from noisy ones (`midL30` KL `0.0029`) without bf16 tie randomness.
- **Exact weight restoration in `be.edits()`** and **tracking `bad -> other`** (while distinguishing valid alternatives from syntax/garbage errors).
- **Matched random controls as a diagnostic noise floor** (avoid forcing 2× full-generation controls in the inner loop, and use controls as the keep noise floor when run).

---

## 7. Implementation Status Summary

| Priority | Item | Status (2026-11-29) |
|---|---|---|
| **P0** | Decouple `keep_max_changed_frac` (diagnostic default `None`) & scale `keep_max_broken` by `keep_max_broken_frac` | **Done** (`evaluate.py`) |
| **P0** | Fix `kv_update` 128-row cap & rank blowup (`compress_factors` thin QR + SVD); raise `MAX_RANK = 512`; `--max-rank` on `export-peft` | **Done** (`edits.py`, `covariance.py`, `units.py`, `cli.py`) |
| **P0** | Default `refuse_rescale = False` (report `is_rescale`, opt-in `--refuse-rescale`) | **Done** (`edits.py`, `cli.py`) |
| **P0** | Unlock Qwen3.5 `linear_attn` 2D projections (`in_proj_qkv/z/b/a`, `out_proj`) | **Done** (`names.py`) |
| **P0** | Add deterministic convex half-space margin gate (`fit_margin_gate`) & promote `unit_patch` in docs | **Done** (`logit_steer.py`, `AGENTS.md`, `SKILL.md`) |
| **P1** | Net-regression / control-calibrated keep guard & paired permutation target test | **Done** (`stats.py`, `evaluate.py`) |
| **P1** | Unmerged LoRA evaluation mode (`Wx + B(Ax)`) in `Backend.edits()` | **Done** (`backends/base.py`, `mlx_backend.py`, `torch_backend.py`, `evaluate.py`, `cli.py`) |
| **P1** | First-class `unit_detector` recipe, `constant_readout`, paired-unit GELU-lobe-safe builder, logit-footprint `quiet_units` | **Done** (`construct/units.py`, `construct/ablation.py`, `docs/recipes/unit-detector.md`) |
| **P1** | Dual-form `null_space_projector` + `mlp_input` `second_moment` + anchor refitting; deprecate `residual_write_direction` | **Done** (`construct/units.py`, `construct/covariance.py`, `construct/logit_steer.py`) |
| **P1** | Persistent model worker (`weightprog serve` + `RemoteBackend` + `open_model("http://...")`) | **Done** (`serve.py`, `evaluate.py`, `cli.py`) |
| **P2** | 1D parameter edits (`dt_bias`, `A_log`, norms, `layer_scalar`, `per_layer_input_*`) & attention `q/k/v` constructors | Open roadmap |
| **P2** | Working real-model example (`examples/`) & streamlined autonomous `AGENTS.md` | Open roadmap |
