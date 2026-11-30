# Recipe: mid-layer steering, attention heads & 1D gate parameters

Use this recipe when a last-layer token patch is too narrow — e.g. multi-token reasoning loops (Qwen3.5),
context-dependent style/truthfulness shifts (sycophancy vs. valid correction), or multi-hop knowledge updates.

## 1. Localize where the behavior is decided

```python
from weightprog import probe

# Layer-wise linear readability & mean-difference direction
sweep = probe.layer_sweep(be, pos_ids, neg_ids, what="resid")

# Causal activation patching between matched clean/corrupt prompts of equal token length
causal = probe.patch_sweep(be, clean_ids, corrupt_ids, good_id, bad_id)

# Causal attention-head attribution (automatically skips Qwen linear_attn layers)
heads = probe.head_ablation_sweep(be, [(ids, good_id, bad_id), ...], scale=0.0)
top_head = heads[0]  # highest |delta_margin|
```

## 2. Choose the right mid-layer lever

### A. Mid-layer conceptual write (MLP `unit_detector` or `kv_update`)
On Gemma 4 (which has `post_feedforward_layernorm` + `layer_scalar`), always solve the write value through
`residual_write_value` rather than dividing by `w_post`. On Qwen3.5/3.8 (no post-norm), the MLP writes directly into
the residual stream.

```python
from weightprog.construct import (
    constant_readout, contrast_subspace, fit_margin_gate, mlp_input,
    quiet_units, residual_write_value, unit_detector,
)

cap_pos = be.capture(pos_ids, [pos], layers=[L], what={"resid_mid", "mlp", "mlp_out"})
x_pos = mlp_input(be, cap_pos["resid_mid"][0], L)
U = contrast_subspace(x_pos, x_neg, x_bg)                          # low-dim orthonormal basis (prevents small-N overfit)
g = fit_margin_gate(X_all, labels, lam=1.0, pos_margin=1.5, neg_margin=2.5, basis=U)
c0 = constant_readout(x_bg)
R = residual_write_value(be, L, cap_pos["mlp_out"][0], delta_dir)  # exact post-norm compensation

es = unit_detector(
    be.read_weight, L, units[:2], g, R.mean(0), c0,
    bias_direction=c0, paired=True, steepness=4.0,                 # crisp plateau, 1/4x negative-lobe width
)
```

### B. Attention-head scaling, directional ablation, or steering
When `head_ablation_sweep` isolates 1–2 heads driving the behavior:

```python
from weightprog.construct import head_ablate_direction, head_scale_edit, head_steer_edit, v_proj_steer_edit

# Damp or amplify a specific head in o_proj
e_scale = head_scale_edit(be.read_weight, be.spec, L, head=top_head["head"], scale=1.5)
# Or ablate one residual direction strictly from that head
e_ablate = head_ablate_direction(be.read_weight, be.spec, L, head=top_head["head"], direction=bad_dir)
```

### C. 1D recurrence-gate / norm edits (Qwen3.5/3.8 `linear_attn.dt_bias`, `A_log`, Gemma 4 `layer_scalar`)
```python
import numpy as np
from weightprog.edits import EditSet, vector_edit
from weightprog.names import vector_name

es_dt = EditSet([vector_edit(vector_name(L, "dt_bias"), np.full(be.spec.linear_num_value_heads, 0.25))])
```

## 3. Verify side effects & rank candidates safely

- Decompose unit-edit side effects with `probe.ablation_kl_floor(be, L, units[:2], edit_set=es)` to verify
  `gate_leakage_kl_mean ≈ 0`.
- When comparing mid-layer candidates on tune, prefer **Pareto-safe candidates** (0 keep breaks, lowest KL) rather than
  maximizing raw target gain at the expense of collateral damage (see `docs/roadmap-v04.md` §2.2).
