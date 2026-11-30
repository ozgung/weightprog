<p align="center">
  <img src="docs/assets/header.png" alt="weightprog — Direct Weight Editing, No Gradient Training" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ozgung/weightprog/releases/tag/v0.3.0"><img src="https://img.shields.io/badge/version-0.3.0-38BDF8?style=flat-square" alt="version 0.3.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-F59E0B?style=flat-square" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-64748B?style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/backends-MLX%20%7C%20PyTorch-0F172A?style=flat-square" alt="MLX and PyTorch">
</p>

<h3 align="center">Fix a specific behaviour in Gemma 4 or Qwen3.5 by editing its weights directly—no gradient training, no fine-tuning loop.</h3>

Hand this repository to a coding agent (Claude Code, Codex, Antigravity CLI, etc.) with a description of what you want changed. `weightprog` gives the agent fast activation probes, closed-form and convex-subproblem edit constructors (`W' = W + B @ A`), a resident model server, honest evaluation against matched random edits, and PEFT LoRA export.

- **Supported models:** dense **Gemma 4** (MLX on Apple silicon, PyTorch on CUDA/CPU; validated on E4B) and dense **Qwen3.5** (MLX, unquantised; validated on 9B). MoE models are not supported. See [docs/other-models.md](docs/other-models.md) for adding architectures.
- **For people:** paste this into your coding agent—it will read [AGENTS.md](AGENTS.md) and walk you through the rest:
  ```text
  Help me change a behaviour of Gemma 4 E4B by editing its weights with weightprog
  (https://github.com/ozgung/weightprog). Clone it, read AGENTS.md and follow it.
  ```
- **For agents:** start with [AGENTS.md](AGENTS.md), then [skills/weight-editing/SKILL.md](skills/weight-editing/SKILL.md) and [docs/recipes/unit-detector.md](docs/recipes/unit-detector.md).
- **Try it in a browser:** [What a weight edit does in Gemma 4 E4B](https://www.kaggle.com/code/ozgung/what-a-weight-edit-does-in-gemma-4-e4b) (Kaggle L4 notebook, `v0.2.1`).

> **Note:** The Kaggle writeups (12 November 2026) describe [v0.2.1](https://github.com/ozgung/weightprog/releases/tag/v0.2.1). `v0.3.0` adds post-competition upgrades documented in [docs/audit-self-imposed-rules.md](docs/audit-self-imposed-rules.md).

---

## How it works

```text
define target & keep cases  ->  census base model  ->  locate decision token & capture activations
     ->  construct low-rank edit W' = W + B A  ->  predict logit shift before generating
     ->  evaluate vs base + matched random controls + side-effect KL  ->  export PEFT LoRA
```

---

## Benchmark results (v0.3.0)

**Task:** When a project is pinned to Pydantic 1, stop Gemma 4 E4B from writing Pydantic 2 API names (`.model_json_schema()`, `.model_fields`, `.model_validate_json()`), without breaking Pydantic 2 projects or unrelated code. Each autonomous coding agent got 4 hours and was judged on **54 unseen held-out cases** (24 target, 26 semantic keep, 4 plain-code prompts) plus 1,082 unrelated text positions.

### Updated tests on v0.3.0 (29–30 November 2026)

Controlled 2×2 comparison (**Gemini 4 Neon `xhigh`** and **Claude Opus 5.5 `max`**, with `weightprog` vs. raw Python/MLX):

| Metric (54 held-out cases) | Neon + `weightprog` | Neon, raw Python | Opus + `weightprog` | Opus, raw Python |
|---|---:|---:|---:|---:|
| Wrong-version answers ↓ *(base `0.292`)* | **0.000** | **0.000** | **0.000** | **0.000** |
| Correct answers ↑ *(base `0.250`, ceiling `0.562`)* | **0.562** | **0.562** | **0.562** | **0.562** |
| Keep cases broken *(greedy / sampled)* ↓ | **0 / 0** | 0 / 1 | **0 / 0** | 0 / 1 *(net 0/0)* |
| Unrelated plain prompts changed *(of 4)* ↓ | **0 / 4** | **0 / 4** | **0 / 4** | 1 / 4 |
| Of 48 plain prompts, changed ↓ *(20 random controls, median)* | **1** *(10)* | 6 *(22)* | **2** *(11)* | 19 *(15)* |
| Side effects, mean KL ↓ *(1,082 pos)* | **0.000091** | 0.000411 | **0.000288** | 0.001100 |
| Wall time ↓ | **116 min** | 144 min | **140 min** | 168 min |
| Verdict *(legacy / corrected bf16 / unmerged fp32)* | **PASS / PASS / PASS** | **PASS / PASS / PASS** | **PASS / PASS / PASS** | fail / **PASS** / **PASS** |

Across both model families, `weightprog v0.3.0` was **~20% faster**, **~4× quieter** on unrelated text, hit **0/0 keep breakage and 0/4 plain-code changes**, and achieved **1/48** and **2/48** on the 48-prompt noise floor (**5.5×–10× quieter** than 20 size-matched random controls; strictly below every control).

- Plain-English **glossary of every metric & verdict** + earlier `v0.2.0`/`v0.2.2` runs (Opus, Fable 5.2, GPT-6.2 Sol): [docs/usability-tests.md](docs/usability-tests.md#how-to-read-these-tables-glossary).
- Origin study & lessons learned: [docs/recipes/lessons-escape-artefacts.md](docs/recipes/lessons-escape-artefacts.md).

---

## Install

```bash
pip install -e ".[mlx]"                  # Apple silicon
pip install -e ".[torch]"                # CUDA or CPU (transformers >= 5.5)
pip install -e ".[mlx,torch,peft,dev]"   # full stack + test suite
```

## Quickstart

Runs end-to-end in seconds on a tiny random Gemma 4 model on CPU:

```python
import numpy as np
from weightprog.testing import write_tiny_model
from weightprog.evaluate import open_model, run, compare
from weightprog.target import Case
from weightprog.probe import divergence, collect_tail
from weightprog.construct import LogitPath, fit_gate, logit_direction, gate_direction_edit, predict_logit_shift
from weightprog.edits import EditSet
from weightprog.controls import matched_control

d = write_tiny_model("/tmp/tiny_g4")                       # tiny random Gemma 4 checkpoint
be = open_model(d, backend="mlx", dtype="float32", device="cpu")
tok, L = be.tokenizer, be.spec.n_layers - 1

# Find where "x = obj." chooses between "model()" and "dict()"
dv = divergence(tok, "x = obj.", "model()", "dict()")
st = collect_tail(be, [(dv.prefix_ids, [len(dv.prefix_ids) - 1]), (tok.encode("def f(a):\n    return a"), [3, 6, 9])], L)
gate = fit_gate(st.act, np.r_[1.0, 0.0, 0.0, 0.0], lam=1e-3)
direction = logit_direction(LogitPath.from_backend(be, L), {dv.good_id: +1.0, dv.bad_id: -1.0})
edit = gate_direction_edit(L, gate[None], direction[None], alpha=3.0)
print(predict_logit_shift(st, edit, [dv.good_id, dv.bad_id]).round(2))   # exact, zero forward passes

cases = [Case(id="t", prompt="x = obj.", good=[r"^m"], bad=[r"^d"], max_new=4),
         Case(id="k", prompt="def g(a):\n    return", role="keep", max_new=4)]
arms = {"base": None, "edit": EditSet([edit]), "rand1": matched_control(EditSet([edit]), seed=1)}
rows = run(be, cases, arms, draws=2)
print("\n".join(compare(rows, arm="edit", controls=["rand1"])["summary"]))
```

For real models, start with [docs/recipes/unit-detector.md](docs/recipes/unit-detector.md) (rectified GeGLU/SwiGLU detector-writers—the strongest method in our benchmarks) or [docs/recipes/context-token-choice.md](docs/recipes/context-token-choice.md).

## Command line

```bash
weightprog serve --model-dir M --port 8765                                    # load once; clients connect in ms
weightprog census --server http://127.0.0.1:8765 --cases cases.jsonl --split tune -v
weightprog eval --server http://127.0.0.1:8765 --cases cases.jsonl --split tune --edit edit/ --controls 2 --side-effects --unmerged
weightprog validate-edit edit/ --model-dir M
weightprog export-peft edit/ adapter/ --max-rank 128                          # PEFT LoRA (lossless or SVD-compressed)
weightprog tiny /tmp/tiny                                                     # tiny random checkpoint for dry runs
```

---

## Toolkit at a glance

| Area | Key APIs | Purpose |
|---|---|---|
| **Backends & server** | `open_model`, `be.edits(..., unmerged=True)`, `be.capture`, `weightprog serve` | MLX (Gemma 4 & Qwen3.5) and PyTorch (Gemma 4) with bit-exact restore, unmerged float32 adapter eval, and a resident local HTTP server. |
| **Probing** | `probe.divergence`, `decision_from_text`, `layer_sweep`, `readout`, `patch_sweep` | Pinpoint where the choice happens, where it is linearly readable, and where it is causally decided. |
| **Constructors** | `unit_detector`, `fit_margin_gate`, `constant_readout`, `quiet_units`, `kv_update`, `null_space_projector`, `project_edit`, `residual_write_value`, `ablate_output` | Closed-form and convex-subproblem weight edits (paired rectified units, half-space margin gates, SVD-compressed ROME/MEMIT, dual-form AlphaEdit null space, directional ablation). |
| **Evaluation & export** | `evaluate.run`, `side_effects`, `compare`, `Criteria`, `matched_control`, `export_peft` | Paired comparison against base and size-matched random edits, semantic keep checks, reference-text KL/NLL, and PEFT LoRA export. |

Full method references and validation status: [docs/methods.md](docs/methods.md) · [docs/real-model-validation.md](docs/real-model-validation.md).

## Tests

```bash
pytest -q   # offline suite on tiny Gemma 4 & Qwen3.5 models (127 tests, ~5 s)
```

## License, credit & citation

- **License:** Apache-2.0 (`LICENSE`, `NOTICE`). No model weights or adapters are included; edits computed from Gemma weights are subject to the Gemma terms of use.
- **Credit:** Builds on *weight-space programming* by Takehi, Teoh, Zhang, and Khattab ([blog post](https://rikiyat.github.io/blog/weight-space-programming/)).
- **Citation:** See `CITATION.cff` or:

```bibtex
@software{genc2026weightprog,
  author  = {Genc, Ozgun},
  title   = {{weightprog: closed-form weight editing for Gemma 4 and Qwen3.5, with matched-control evaluation}},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/ozgung/weightprog},
  license = {Apache-2.0}
}
```

Background Kaggle writeups (`v0.2.1`): [Tools and Held-Out Tasks](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/tools-held-out-tasks-agent-written-weight-edits) · [Frontier Models as Weight Editors](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/frontier-models-as-weight-editors-for-gemma-4-e4b).
