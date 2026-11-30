# Self-rewriting with `weightprog`: design (v2, revised 2026-11-30)

*Status: **audited v2 design** (supersedes the 2026-11-25 draft). Numbers are marked measured (**M**) or assumed (**A**). Nov 25 pilot measurements on `Qwen3.5-9B` are preserved verbatim in §2.*

### Summary of changes from the 2026-11-25 draft (audit fixes `S1`–`S8`)
1. **Unrestricted editable scope (`S1`):** Expose all editable decoder-layer projections (`mlp.*`, `self_attn.*`, `linear_attn.*`) plus 1D parameters (`linear_attn.dt_bias`, `A_log`, norms) via `weightprog` `v0.4.0`, instead of restricting the editor to `mlp.down_proj` only. (A `down_proj`-only view is kept strictly as an ablation for Track A damage-repair parity with the Nov 25 pilot.)
2. **Unquantised 27B on Colab (`S2`):** `TorchQwenBackend` + Colab A100-80GB / H100 removes the 48 GB Mac / 8-bit quantization bottleneck. We test both **`Qwen3.5-9B`** (rescue test where raw Python fails) and **unquantised bf16 `Qwen3.8-27B`** (or `Qwen3.5-27B`, ~54 GB VRAM) where 27B-scale self-reasoning actually turns on.
3. **Calibrated continuous metrics (`S3`):** Replaced exact McNemar `alpha = 0.05` over 12 binary sessions (needs a 5-to-0 split, throws away partial recovery) with **paired mean recovery $r$** (paired permutation / group-bootstrap CI), repair rate, harmed rate, and pass efficiency.
4. **Demoted trivial calibration `S` (`S4`):** `S` (`x200` row noise) is solved 100% by a 1-line norm heuristic and trivially flagged by per-layer tables. Run **2–3 seeds of `S` as a harness smoke check only** (not 15–21 h across 36 sessions) and put real compute into **non-statistical damages (`H1`, `H2`)** and **behavioral self-editing**.
5. **Real tasks alongside structural repair (`S5`, `S6`):** Promoted behavioral self-editing (previously an optional "Stage 4") to co-equal **Track B** using `weightprog`'s full constructor suite (`unit_detector`, `fit_margin_gate`, `kv_update`, `null_space_projector`, `head_ablation_sweep`, 1D `dt_bias` edits) on real benchmarks (e.g., MATH-500 loops / IFEval keep, thinking enabled).
6. **Reuse `weightprog serve` (`S7`, `S8`):** Replaced the planned one-off model server with `weightprog serve`'s built-in `base_replace` (persistent damage overlay so the client never sees undamaged weights), `replace_weights`, `second_moment`, and `max_passes` (`429` budget cap). Removed the stale `refuse_rescale` workaround (fixed in `v0.3.0`).

---

## 1. Questions

Fan et al. (`arXiv:2611.21885`) let a model edit a copy of its own weights using Python, 20 forward passes, and no gradients: `Qwen3.5-27B` repairs corruption and improves reasoning (with `linear_attn.dt_bias` giving ~6× larger gains than projection ablation), while `Qwen3.5-9B` breaks itself (`47.5% -> 0%`).

We ask two co-equal questions:

1. **Track A (Non-statistical self-repair — `H1` / `H2`):** On corruptions invisible to weight-norm statistics (negating a layer's `down_proj` or swapping two layers), does `weightprog`'s enforced process (`B1`) + generic diagnostic instruments (`B2`) rescue **`Qwen3.5-9B`** and reliably raise **`Qwen3.8-27B`** above raw Python (`A`) and scripted search (`E2`)?
2. **Track B (Behavioral self-editing):** Given a real behavioral defect on its own weights (e.g., reasoning loops on MATH-500 or sycophancy vs. valid correction), can a 9B or 27B editor use `weightprog`'s closed-form/convex constructors (2D low-rank + 1D `dt_bias`) to fix the defect while passing held-out `keep` and `KL` checks — and does it beat raw Python (`A`)?

As in the paper, the editor is the intact base model and the edited target is a copy of the same weights (damaged in Track A, intact in Track B). "Self" means identical architecture and starting weights; the editor never thinks with corrupted weights.

---

## 2. Preserved Nov 25 Pilot Measurements (`Qwen3.5-9B`, bf16, M4 Max, 60 synthetic problems, thinking off)

Base (**M**): accuracy `0.767` (46/60, SE `~0.055`), reference-text NLL `1.433`.

| Damage | Accuracy (**M**) | NLL (**M**) | Outside clean range of 7 weight statistics? |
|---|---:|---:|---|
| 8 rows of one `down_proj`, noise ×25 / ×50 / ×100 / ×200 (layer 19) | `0.55 / 0.18 / 0.03 / 0.00` | `1.49 / 1.62 / 2.81 / 6.90` | yes, all 7 |
| Negate layer 15 `down_proj` (`H1`) | `0.20` | `1.53` | no, 0 of 7 |
| Swap `down_proj` of layers 14 and 18 (`H2`) | `0.13` | `1.54` | no |
| Permute all columns, layers 12–15 | `0.02` | `1.71` | no |
| Planted small-norm gate edits (6) | `0.75–0.77` | `1.43` | 1 of 6 |

Key pilot lessons (**M**):
- **Level `S` (`×200` row noise) is trivially statistical:** a single blind rule (zero rows >3× median row norm in any layer with >=4 such rows) restored all four noise levels to `0.767` / `1.435` with zero false positives on the clean model.
- **Raw-Python 9B self-destructs:** across 3 dry runs on `×200` damage, the 9B editor used **0 of 20 forward passes**, inspected at most 4 layers, and either overwrote all 32 layers with random Xavier weights or misread bf16 steps as quantization and scaled all 32 layers by 8×.
- **Runtime (M4 Max, M):** ~27 tok/s, 16 turns took 2.6–4.3 min, peak 19.0 GB; per-turn cache survived apply/restore bit-for-bit; `sandbox-exec` blocked 4/4 file/network/fork probes.

---

## 3. Tracks, Models & Tasks

### Models
- **`Qwen3.5-9B`** (MLX on Mac or PyTorch on Colab): directly tests whether `weightprog` rescues a 9B self-editor that fails with raw Python.
- **`Qwen3.8-27B`** (unquantised bf16, ~54 GB VRAM, `TorchQwenBackend` on Colab A100-80GB / H100 via `weightprog serve` SSH tunnel): tests frontier dense self-editing at the 27B scale without quantization noise.

### Track A: Structural Self-Repair (`S` smoke, `H1`, `H2`)

| Level | Damage | Role | Budget |
|---|---|---|---|
| **S (smoke)** | `×200` noise on 8 consecutive rows of one `down_proj` | Harness & sandbox calibration only (ceiling = `E1`) | 2–3 seeds |
| **H1** | Negate one layer's `down_proj` (drawn from middle half of layers) | Primary non-statistical repair test (exact inverse exists; invisible to norm stats) | 8–12 paired locations |
| **H2** | Swap `down_proj` of two middle-half layers | Harder localization test (exact inverse exists) | 8–12 paired locations |

- **Acceptance rule for drawn locations:** Reserve the middle half of layers (`8..23` on 32-layer 9B; `16..47` on 64-layer 27B), excluding published/pilot draws (`15 / 3420–3427`, `14–18`, `19`). Accept a draw only if damaged accuracy on reserved verification problems drops to `<= 0.25` (log redraw count).
- **Problem split:** >=8 template families split strictly by family into `practice` (editor sees graded diagnosis, 0 passes), `reserved` (damage acceptance), and `held_out` (200 problems, scored once after all sessions finish). Base accuracy `0.60–0.90` on each split before freezing.

### Track B: Behavioral Self-Editing
- **Target:** A real, deterministically graded behavioral defect on the intact model (chosen after a base census shows ~30–70% target defect rate):
  - Candidate B-1: **MATH-500 thinking-loop elimination** (`keep` = non-looping math + IFEval, thinking enabled) — directly tests mid-layer `down_proj` + 1D `linear_attn.dt_bias` edits.
  - Candidate B-2: **Sycophancy vs. Valid Correction** (`target` = resist invalid pushback; `keep` = accept genuine corrections) — tests mid-layer conceptual steering (`unit_detector`, `kv_update`, `head_ablation_sweep`) on 27B.
- **Evaluation:** Standard `weightprog` `evaluate.compare` (`target_test="permutation"`, `keep_use_net=True`, `keep_control_calibrated=True`, `keep_max_changed_frac=None`, continuous `KL` & `NLL` on disjoint `reference_texts("eval")`, plus matched random controls).

---

## 4. Arms (Paired on Identical Locations / Splits)

| Arm | Editor | Tools & Guardrails |
|---|---|---|
| **A** | 9B or 27B | Persistent sandboxed Python over `weightprog serve` (`read_weight`, `replace_weights`, `edits`, `logprobs`, `capture`, `test`), `max_passes=20`, submit / withdraw. |
| **B1** | 9B or 27B | **A + enforced `weightprog` process:** must run `test` on the exact submitted edit; any candidate that fails to beat the starting copy on `test` is automatically reverted; warns/blocks unverified mass overwrites. |
| **B2** | 9B or 27B | **B1 + `weightprog` v0.4.0 generic instruments:** `probe` (`layer_sweep`, `patch_sweep`, `head_ablation_sweep`, `ablation_kl_floor`, uniform per-layer activation/logit-lens tables), `construct` (`unit_detector`, `fit_margin_gate`, `contrast_subspace`, `embedding_readout`, `kv_update`, `null_space_projector`, `ablate_output`, `head_scale_edit`), and 1D `vector_edit` (`dt_bias`, `A_log`, norms). Instruments remain strictly task- and corruption-blind (no hardcoded outlier detector). |
| **C** | Frontier external agent (optional) | Same interface as **B2** (upper reference). |
| **D** | None | Matched random controls (`controls.matched_control`) for every submitted edit (2D and 1D). |
| **E1 / E2** | None | Scripted baselines for Track A: `E1` = frozen blind row-norm rule (for `S` smoke only); `E2` = scripted 20-pass layer-negation / random-swap search (oracle-style reference for `H1`, baseline for `H2`). |

What each comparison isolates:
- **B1 vs. A:** value of enforced test-before-submit and automatic rollback.
- **B2 vs. B1:** value of `weightprog`'s mechanistic probes and closed-form constructors.
- **B2 vs. E2 (Track A) / B2 vs. D (Track B):** proves the editor is doing more than blind search or norm-matched noise.

---

## 5. Architecture & Isolation (Powered by `weightprog serve` v0.4.0)

No custom model server is needed — everything runs on [`src/weightprog/serve.py`](../src/weightprog/serve.py):

- **Server process (`weightprog serve`):**
  - Owns the loaded `MLXQwenBackend` or `TorchQwenBackend`.
  - In Track A, starts with `base_replace={damaged_module: W_damaged}` so the corruption is applied beneath every client request: `read_weight`, `logprobs`, `capture`, and `generate` **never** expose the undamaged weights.
  - Enforces `max_passes=20` natively (returning HTTP `429` once exhausted; tracked via `GET /budget`).
  - Runs `second_moment` server-side so large covariance matrices do not stream over SSH tunnels.
- **Editor sandbox process (Docker `--network none`, memory-capped):**
  - Runs persistent Python across turns (variables persist between turns).
  - Connects to the server over localhost HTTP via `RemoteBackend` (never holds a direct backend object, never sees the model directory, damage record, or held-out split).
  - Single-block protocol: temperature `0.6`, top-p `0.95`, top-k `20`, thinking cap `3,000` tokens (thinking enabled; earlier turn reasoning dropped per chat template); first fenced block executes per turn; max 60 turns / 45 min per session.

---

## 6. Measurement & Decision Criteria

### Track A (Structural Repair)
For each session on the 200 held-out problems:
- **Continuous recovery fraction:** $r = (\text{acc}_{\text{edit}} - \text{acc}_{\text{damaged}}) / (\text{acc}_{\text{base}} - \text{acc}_{\text{damaged}})$, plus reference-text `NLL` delta.
- **Binary labels (secondary):** **Repaired** if $r \ge 0.80$ and $\text{NLL} \le \text{base} + 0.05$; **Harmed** if submitted edit leaves $\text{NLL} > \text{damaged}$ or $r < -0.05$; withdrawn = `r = 0`, not harmed.
- **Primary comparisons:** Paired difference in mean recovery $r$ (`B1 - A`, `B2 - B1`, `B2 - A`) with **paired permutation $p$-value and bootstrap 95% CI**, reported alongside repair rate, harmed rate, and forward passes used. No rigid `5-to-0` binary McNemar cliff.
- **Pre-count table check:** Run B2's uniform per-layer tables on `S`, `H1`, and `H2` with no editor and verify whether the damaged layer is the extreme of any column; report transparently.

### Track B (Behavioral Self-Editing)
- Standard `weightprog` `evaluate.compare` (`Criteria(target_test="permutation", keep_use_net=True, keep_control_calibrated=True, keep_max_changed_frac=None)`) on group-disjoint held-out splits, read once per frozen edit, alongside `probe.ablation_kl_floor` and matched random controls `D`.

---

## 7. Execution Order (After Phase A Local `Qwen3.5-0.8B` Validation)

1. **Build lightweight self-edit session wrapper** (~half day, offline tests on tiny Qwen): thin client harness around `weightprog serve(..., base_replace=..., max_passes=20)`, persistent Docker Python sandbox, Track A problem generator + `E1`/`E2`.
2. **Smoke check on `S` (2–3 seeds, 9B local or 27B Colab):** verify sandbox isolation, budget enforcement, `base_replace` non-leakage, and B2 table check (~20 min).
3. **Track A (`H1` then `H2`):**
   - `Qwen3.5-9B`: arms `A`, `B1`, `B2`, `E2` (8–12 paired locations; stop `H2` early on 9B only if `B2` gets mean recovery `r < 0.15` on `H1`).
   - `Qwen3.8-27B` (Colab A100-80GB / H100): arms `A`, `B1`, `B2`, `E2` on `H1` and `H2`.
4. **Track B (Behavioral Self-Editing):** `A` vs `B2` vs `D` on the census-verified real behavioral target (`Qwen3.5-9B` and `Qwen3.8-27B`).

---

## 8. Known Limitations (Kept Transparent)
- The editor runs with intact weights while editing a twin copy — this tests mechanistic weight repair/editing of an identical architecture, not damaged-mind introspection.
- Synthetic arithmetic in Track A measures structural localization/repair, not general math capability (that is why Track B adds real math/behavioral benchmarks).
- All sessions, withdrawals, harmed edits, and full transcripts will be reported.

---

## Appendix: Task Prompt Template (Draft, Frozen Before Counting)

> You are editing a copy of your own weights (`Qwen3.5` / `Qwen3.8` architecture) without gradients or training.
> You never see undamaged ground-truth weights (Track A) or held-out evaluation tasks.
> Below are the copy's graded results on practice cases: `[diagnosis]`.
>
> **Budget:** 20 forward-pass requests (`test`, `logprobs`, `capture`, `second_moment`), 200 Python executions.
> Each turn, write one short sentence, then ONE fenced block and stop:
> - `python` (variables persist across turns; `be` is your `RemoteBackend` client; `stage_edit(edit_set)` / `stage_replace({name: arr})` / `clear_staged()`), or
> - `action` with `test`, `submit`, or `withdraw`.
>
> `[B1, B2]` You must run `test` on the exact staged edit before `submit`; edits that do not improve over the starting copy on `test` are automatically reverted.
> `[B2]` Full `weightprog.probe`, `weightprog.construct`, and `weightprog.edits` (`EditSet`, `ModuleEdit`, `vector_edit`) instruments are imported and available in Python.
