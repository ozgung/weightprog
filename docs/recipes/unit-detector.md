# Recipe: Rectified GeGLU / SwiGLU Detector-Writer (`unit_detector`)

Use this when you want an edit that fires strongly on a specific context (e.g., an API version pin, a file format, or a
code pattern) while staying **completely quiet on near-tie keep prompts**. Unlike a linear `gate_direction_edit` on
`down_proj` (which goes negative on ordinary text and leaks logits in the opposite direction), rewiring quiet MLP units
uses the transformer's native `gelu` / `silu` activation as a hardware rectifier.

## Why this beat linear gates in practice

In the library usability studies (`docs/usability-tests.md`), linear `gate_direction_edit` produced zero judged edits
while thresholded GeGLU unit patches achieved `0.00` bad rate with `KL = 0.00004–0.00023`. Combining three pieces makes
it clean and repeatable:

1. **Logit-footprint `quiet_units`:** rank units by `||(w_final * w_post) * W_down[:, j]||_2 * act_rms[j]` so you never
   overwrite a unit sitting on high-gain logit dimensions.
2. **Half-space margin gate (`fit_margin_gate`) on `mlp_input`:** enforces `x_pos @ g >= +1.5` and `x_keep @ g <= -2.5`
   with zero penalty once keep rows sit safely in the negative dead zone.
3. **Paired unit cancellation (`paired=True`):** pairs of units compute `(act(z) - act(z - shift)) / shift * (c0 . x)`,
   cancelling GELU/SiLU's negative lobe on keep rows and saturating cleanly to `+write_direction` on strong positives.

## End-to-end sketch (last layer)

```python
import numpy as np
from weightprog.evaluate import open_model, reference_texts
from weightprog.construct import (LogitPath, TailState, constant_readout, fit_margin_gate,
                                  logit_direction, mlp_input, quiet_units, unit_detector, unit_gain)

# Connect to a resident server (`weightprog serve --model-dir MODEL`) or load directly:
be = open_model("http://127.0.0.1:8765")
layer = be.spec.n_layers - 1
path = LogitPath.from_backend(be, layer)

# 1. Capture pre-MLP inputs x_pos [N_pos, H], x_keep [N_keep, H] via `be.capture(..., what={"resid_mid", "mlp"})`
#    and compute `x = mlp_input(be, resid_mid, layer)` plus `act_rms = np.sqrt((mlp_acts ** 2).mean(0))`.
W_down = be.read_weight(f"model.language_model.layers.{layer}.mlp.down_proj.weight")
units = quiet_units(W_down, act_rms, k=2, path=path)

# 2. Fit synthetic bias / up direction (~1 on ordinary rows) and half-space margin gate
c0 = constant_readout(x_keep, lam=1.0)
X_all = np.vstack([x_pos, x_keep])
labels = np.array([1] * len(x_pos) + [0] * len(x_keep))
g = fit_margin_gate(X_all, labels, lam=10.0, pos_margin=1.5, neg_margin=2.5)

# 3. Solve write direction scaled by typical unit_gain, then build the paired detector-writer
d_unit = logit_direction(path, {good_id: +6.0, bad_id: -6.0})
d_write = d_unit / float(np.median(unit_gain(pos_tail_state)))
es = unit_detector(be.read_weight, layer, units, g, d_write, c0, bias_direction=c0, paired=True, pair_shift=1.0)

# 4. Evaluate unmerged (matches vLLM F32 PEFT serving, zero bf16 merge rounding noise)
with be.edits(es, unmerged=True):
    lp = be.logprobs(prompt_ids, [decision_pos])
```
