"""Closed-form and convex-subproblem edit constructors (no model backprop): rectified unit patching (`unit_detector`,
`unit_patch`, `constant_readout`), half-space margin gating (`fit_margin_gate`), gate + direction edits, covariance-
whitened key -> value updates (`kv_update`, `second_moment` in `mlp` or `mlp_input` space), direction ablation
(`ablate_output`, `quiet_units`), post-norm-aware residual writes (`residual_write_value`), dual-form AlphaEdit
null-space projection (`null_space_projector`, `null_space_basis`, `project_edit`), and exact last-layer logit
prediction (`TailState`, `predict_logit_shift`)."""

from .ablation import ablate_input, ablate_output, quiet_units
from .attention import head_ablate_direction, head_scale_edit, head_slice, head_steer_edit, v_proj_steer_edit
from .linear import gelu_tanh, min_norm, orthonormal, ridge, rms_norm
from .covariance import kv_update, second_moment
from .units import constant_readout, mlp_input, null_space_basis, null_space_projector, project_edit, unit_detector, unit_patch
from .logit_steer import (LogitPath, TailState, calibrate_amplitude, contrast_subspace, cv_gate, edit_delta,
                          embedding_readout, fit_gate, fit_margin_gate, gate_direction_edit, gate_values,
                          logit_direction, post_norm_reach, predict_logit_shift, residual_write_direction,
                          residual_write_value, unit_gain)

__all__ = ["LogitPath", "TailState", "ablate_input", "ablate_output", "calibrate_amplitude", "constant_readout",
           "contrast_subspace", "cv_gate", "edit_delta", "embedding_readout", "fit_gate", "fit_margin_gate",
           "gate_direction_edit", "gate_values", "gelu_tanh", "head_ablate_direction", "head_scale_edit",
           "head_slice", "head_steer_edit", "kv_update", "logit_direction", "min_norm", "mlp_input",
           "null_space_basis", "null_space_projector", "orthonormal", "post_norm_reach", "predict_logit_shift",
           "project_edit", "quiet_units", "residual_write_direction", "residual_write_value", "ridge", "rms_norm",
           "second_moment", "unit_detector", "unit_gain", "unit_patch", "v_proj_steer_edit"]
