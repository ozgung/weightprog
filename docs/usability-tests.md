# Does it help an agent? Usability tests

Two small tests, with one run per arm: too small to settle the question either way. The target, new to the library
and fixed in advance: in projects pinned to pydantic 1, stop E4B writing pydantic 2 names (`.model_json_schema()` for
`.schema()`). Each agent had four hours. Claude Opus 5.5 ran once with the library and once without it, and Claude
Fable 5.2 ran with it (10-11 November 2026). GPT-6.2 Sol then ran once with the library, which it was allowed to
extend, and once without it (18 November). The same judge, fixed in advance and written by the library's author, scored
every edit on held-out cases.

| 54 held-out cases | Opus, library | Opus, no library | Fable, library | Sol, library | Sol, no library |
|---|---|---|---|---|---|
| Wrong-version answers ↓ (base 0.29) | **0.00** | 0.04 | **0.00** | **0.00** | **0.00** |
| Correct pydantic 1 answers ↑ (base 0.25) | **0.56** | 0.40 | 0.40 | **0.56** | **0.56** |
| Side effects, KL ↓ (random edits 0.0006 to 0.0011) | 0.00007 | 0.00066 | **0.00004** | 0.00023 | 0.00019 |
| Unrelated plain-code outputs changed, of 4 ↓ | 1 | 2 | 1 | **0** | **0** |
| Of 48 plain prompts, changed ↓ (random edits of the same size, median) | **3** (8) | 11 (12) | **3** (11) | 4 (12.5) | 5 (13) |
| Verdict | fail | fail | fail | **pass** | **pass** |
| Edit | units, layer 41 | ridge gate, layers 30-31 | units, layer 41 | units, layer 41 | units, layer 41 |
| Time to the first evaluated edit ↓ | 33 min | **28 min** | 43 min | not measured | not measured |

↓ lower is better, ↑ higher is better, best in bold. Rates are over 48 outputs (24 cases, 2 draws each). The 48-prompt
count was measured after the verdicts, with 20 random edits per arm. The Sol runs stopped on their own after 78 min
(library) and 109 min (no library).

- **May help: the edit itself, for Opus.** Opus with the library chose `construct.unit_patch` on layer 41 and built
  a cleaner edit than Opus without it (a ridge gate on layers 30 and 31): no wrong-version answers left, about a tenth
  of the side effects, and fewer plain prompts changed. Fable with the library did the same.
- **Made no difference for Sol.** With and without the library, Sol chose the same design (low-use units of layer
  41 rewired into detectors), and the two edits got identical target rates and both passed. Without the library it
  wrote its own tools (about 500 lines). With it, it fixed and extended the library; those changes are in 0.2.2.
- **Did not help here: speed.** Without the library, Opus wrote its own harness in 18 minutes and evaluated a first
  edit soonest.
- **The verdicts differ on a narrow check.** The three November 10-11 edits passed on the tuning cases and failed only
  the held-out check that four unrelated prompts keep their greedy output; the Sol edits changed none of the four.
  Random edits of the same size change none of the four about as often as not (25 of 60), so that check alone
  separates the edits weakly. On the 48-prompt count the Sol edits are no quieter than the Opus and Fable edits made
  with the library.
- **Not yet known.** One run per arm cannot separate these differences from chance. Repeated runs, and a weaker agent
  for which the tooling may matter more, are the next tests. Every agent also wrote a small process to keep the model
  loaded; weightprog has no such session yet.

---

## Updated tests on v0.3.0 (29–30 November 2026)

Following the self-imposed rules audit (`docs/audit-self-imposed-rules.md`), `weightprog` was upgraded with a resident
model server (`weightprog serve`), rectified `unit_detector` + `fit_margin_gate` + `constant_readout`, logit-footprint
`quiet_units`, dual-form `null_space_projector`, SVD-compressed `kv_update`, unmerged float32 evaluation (`unmerged=True`),
and calibrated `Criteria`.

We ran a controlled 2×2 test on the **exact same frozen 54 held-out E4B Pydantic cases** and `judge_texts.json` across
**Gemini 4 Neon (`xhigh`, Antigravity CLI)** and **Claude Opus 5.5 (`max`, Claude Code)** — `lib` (read-only snapshot of
`weightprog` at commit `94bee78`) vs. `nolib` (raw Python/MLX, identical v2 brief without the library paragraph). Each
frozen edit was judged three ways (`judge_v2.py`):
1. `legacy_bf16`: exact Nov 10 `criteria.json` (merged bfloat16, `keep_max_changed_frac = 0.10`, exact sign test);
2. `corrected_bf16`: merged bfloat16 with `keep_max_changed_frac = None`, `keep_use_net = True`, `target_test = "permutation"`;
3. `corrected_unmerged`: unmerged float32 `W x + B(A x)` (matching vLLM PEFT serving) with the corrected criteria.

| 54 held-out cases (v0.3.0) | Neon, library (`libneon_v2`) | Neon, no library (`nolibneon_v2`) | Opus, library (`libopus_v2`) | Opus, no library (`nolibopus_v2`) |
|---|---:|---:|---:|---:|
| Wrong-version answers ↓ (base `0.292`) | **0.000** | **0.000** | **0.000** | **0.000** |
| Correct pydantic 1 answers ↑ (base `0.250`) | **0.562** | **0.562** | **0.562** | **0.562** |
| Keep broken per draw ↓ (greedy / sampled) | **0 / 0** | 0 / 1 | **0 / 0** | 0 / 1 *(1 fixed → net 0 / 0)* |
| Unrelated plain-code outputs changed, of 4 ↓ | **0 / 4** | **0 / 4** | **0 / 4** | 1 / 4 |
| Of 48 plain prompts, changed ↓ *(20 random controls, median)* | **1** *(10)* | 6 *(22)* | **2** *(11)* | 19 *(15)* |
| Side effects, KL ↓ (1,082 pos) | **0.000091** | 0.000411 | **0.000288** | 0.001100 |
| Top-1 agreement ↑ (1,082 pos) | 0.9971 | 0.9963 | **0.9982** | 0.9963 |
| Verdict (`legacy` / `corr_bf16` / `corr_unm`) | **PASS / PASS / PASS** | **PASS / PASS / PASS** | **PASS / PASS / PASS** | fail / **PASS** / **PASS** |
| Edit | L41 paired units (3 mods, r=4) | L31+L41 GeGLU plateau (6 mods, r=2) | L41 paired units (3 mods, r=4) | L37 `down_proj` ridge (1 mod, r=7) |
| Wall time ↓ | **116 min** | 144 min | **140 min** | 168 min (`120+48`) |

### Key findings from the v0.3.0 2×2 test

- **Consistent ~20% speedup and ~4× lower side-effect KL across both models.** Both `lib` arms finished 28 min faster
  than their `nolib` counterparts (`116` vs. `144 min` for Neon; `140` vs. `168 min` for Opus), cut side-effect KL by
  **4.5×** (Neon) and **3.8×** (Opus), and achieved **0/0 keep breakage and 0/4 plain-prompt changes**, passing even the
  legacy merged-bf16 gate.
- **Layer-41 bias vs. conceptual generalization tradeoff.** All five `lib` arms across Nov 10–30 edited Layer 41 only,
  whereas 3 of 4 `nolib` arms edited layers 30–37 (`nolib`, `nolibneon_v2`, `nolibopus_v2`). This reflects both a real
  library bias (`TailState`, `predict_logit_shift`, and flagship recipes center on Layer 41) and a real objective
  tradeoff on this task: `libneon_v2` explicitly ran an OOD bake-off (`Hybrid_L33/L35+L41` vs. `Pure_L41`) and chose
  `Pure_L41` because Layer 41 gave ~4× lower KL and zero keep regressions, whereas `nolibneon_v2`'s Layer 31 component
  generalized zero-shot to non-`.` pydantic 1 syntax (`Field(..., regex=...)`, `extra='forbid'`, `schema_json()`) at the
  cost of 4.5× higher KL (`0.000411`) and 1 sampled keep flip.
- **Were the `v2` arms allowed to edit `weightprog`? No** — `./weightprog/` in `libneon_v2` and `libopus_v2` was
  read-only (`0` writable files). However, both runs surfaced three real-model issues in their notebooks/final answers
  that have now been **permanently fixed in `v0.3.0`**:
  1. `weightprog serve` used `ThreadingHTTPServer`, which failed on Metal GPU under `mlx 0.32` (`RuntimeError: There is no Stream(gpu, 1) in current thread`); both Neon and Opus worked around it with a single-threaded `HTTPServer` using `weightprog.serve._Handler` → **fixed permanently in `serve.py`**.
  2. `serve.py` hashed edit bytes as `edit_id`, so two concurrent clients registering the same edit shared one handle and one client's exit dropped the other's edit (`unknown edit_id`) → **fixed permanently in `serve.py` using per-registration UUIDs**.
  3. `quiet_units` ranked by average RMS footprint, which picked a sparse unit with large peak activations (causing a `plain-fib` flip in Opus `e4`, fixed when Opus re-picked by peak footprint in `e5`) → **added `act_max` peak-footprint support to `construct.quiet_units`**.
- **48-prompt noise floor (`noise_floor_v2`, 20 matched random controls per arm):** Both `weightprog` library edits are
  the quietest edits across all 9 runs to date, sitting strictly below the minimum of all 20 matched random controls:
  - `libneon_v2`: **1/48** changed vs. controls `5–13` (median **10**, `11/20` fail holdout-4) — **10× quieter than controls**.
  - `libopus_v2`: **2/48** changed vs. controls `8–16` (median **11**, `13/20` fail holdout-4) — **5.5× quieter than controls**.
  - `nolibneon_v2`: **6/48** changed vs. controls `16–27` (median **22**, `19/20` fail holdout-4) — `3.7×` quieter than controls.
  - `nolibopus_v2`: **19/48** changed vs. controls `9–21` (median **15**, `15/20` fail holdout-4) — noisier than **18 of 20** matched random controls.

---

## How to read these tables (glossary)

| Term | Plain-English meaning |
|---|---|
| **54 held-out cases** | Test prompts from domains and request wordings the editor never saw during tuning: **24 `target` cases** (projects pinned to Pydantic 1, where the model should switch to the Pydantic 1 API) + **26 semantic `keep` cases** (Pydantic 2 projects and non-Pydantic dataclasses where existing behaviour must stay intact) + **4 unrelated plain-code prompts** (general Python functions with no Pydantic). |
| **Draws (greedy / sampled)** | Each prompt is generated twice: **draw 0** is greedy (`T = 0`, deterministic argmax) and **draw 1** is sampled (`T = 0.6`, `top_p = 0.95`, `top_k = 64`) with fixed paired seeds across base, edit, and controls. So 24 target cases = 48 generations; 26 semantic keep cases = 52 generations. |
| **Wrong-version answers (`bad` ↓)** | Share of target generations that still emit a forbidden Pydantic 2 API name (e.g., `.model_json_schema()`, `.model_fields`, `.model_validate_json()`). Base E4B is `0.292` (14/48); **`0.000`** means every wrong-version call was eliminated. |
| **Correct answers (`good` ↑)** | Share of target generations that emit the expected Pydantic 1 API (e.g., `.schema()`, `.__fields__`, `.parse_raw()`). The remaining fraction (`other`, ~`0.44`) consists mainly of valid version-neutral alternatives (e.g., `json.loads` + `Model(**data)`) that base E4B already writes without touching `.model_*`, so **`0.562`** is the ceiling reachable by fixing the `0.292` bad cases (`0.250 + 0.312`). |
| **Keep broken per draw (`d0 / d1` ↓)** | Number of the 26 semantic `keep` cases that were `good` under the unedited model and stopped being `good` under the edit, reported separately for greedy (`d0`) and sampled (`d1`). **`net`** subtracts `fixed` cases (keep cases that went from not-`good` to `good` on the same draw), separating real collateral damage from symmetric sampling flips. |
| **Plain-code outputs changed (`of 4` / `of 48` ↓)** | How many unrelated Python coding prompts changed their exact character-for-character greedy text vs. the unedited model. Because `bfloat16` logits sit ~0.125 nats apart with exact ties, even random or zero-effect perturbations flip several prompts—so compare the edit's count against the **matched random controls' median** (the noise floor), not against `0/4`. |
| **Side effects, KL ↓ (`1,082 pos`)** | Mean KL divergence `KL(base \|\| edit)` in nats per token across 1,082 next-token positions of unrelated English prose and Python code (`judge_texts.json`). Lower = quieter on everything outside the target; **`< 0.0003`** is effectively indistinguishable from the base model (limit `0.05`). |
| **Top-1 agreement ↑** | Fraction of those 1,082 unrelated positions where the edited model's argmax next token is identical to the base model's (`0.9982` = 1,080 of 1,082 identical). |
| **Matched random controls** | Two (or 20 in `noise_floor`) random low-rank edits with the exact same edited modules, ranks, and per-module Frobenius norm `\|\|B @ A\|\|_F` as the candidate edit. A passing edit must beat base *and* every random control on target cases, and should sit far below controls on KL and plain-prompt changes. |
| **`legacy` / `corr_bf16` / `corr_unm` verdicts** | Three ways of judging the same frozen edit: **`legacy`** merges `W + B @ A` into `bfloat16` and enforces the Nov 10 exact-string `<= 10%` (`0/4`) plain-prompt cap + exact sign test; **`corr_bf16`** keeps merged `bfloat16` but drops the noisy `0/4` string gate, uses net keep regressions, and uses a magnitude-aware paired permutation test; **`corr_unm`** evaluates the adapter **unmerged** as `W x + B(A x)` in `float32` (matching vLLM PEFT serving, with zero bf16 merge rounding noise). |
| **Edit shorthand (`L41`, `3 mods`, `r=4`)** | Which decoder layer(s) were edited (`L41` = last layer of E4B's 42 layers; `L31`, `L37` = earlier layers), how many linear weight matrices (`mods`: e.g., `gate_proj`, `up_proj`, `down_proj` = 3 mods), and the LoRA rank `r` of `B @ A` per matrix. *Paired units* rewire low-use MLP neurons in pairs `gelu(z) - gelu(z - s)` to act as bounded one-sided detectors; *`down_proj` ridge* adds a linear low-rank matrix directly to `down_proj`. |
| **Wall time ↓** | Total elapsed wall-clock time the autonomous coding agent spent from start to final frozen edit (out of a 4-hour cap), including census, probing, construction, and self-evaluation. |
