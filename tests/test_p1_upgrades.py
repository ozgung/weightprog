"""Tests for P1 weightprog upgrades:
- constant_readout, unit_detector (single & paired GELU-lobe-safe), logit-footprint quiet_units
- dual null_space_projector, sample-matrix null_space_basis, anchor-refit project_edit
- second_moment(space="mlp_input")
- residual_write_direction DeprecationWarning on post-norm models
- unmerged adapter evaluation (MLX Gemma 4, MLX Qwen3.5, PyTorch Gemma 4)
- paired_permutation_p & calibrated Criteria (target_test="permutation", keep_use_net, keep_control_calibrated)
- resident model server (`weightprog serve` / `RemoteBackend` / `open_model("http://...")`)
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from weightprog.backends import available, get_backend
from weightprog.construct import (LogitPath, constant_readout, gelu_tanh, mlp_input, null_space_basis,
                                  null_space_projector, project_edit, quiet_units, residual_write_direction,
                                  second_moment, unit_detector)
from weightprog.edits import EditSet, ModuleEdit
from weightprog.evaluate import Criteria, compare, open_model, run, side_effects
from weightprog.names import module_name
from weightprog.serve import RemoteBackend, start_server
from weightprog.stats import paired_permutation_p, sign_test
from weightprog.target import Case
from weightprog.testing import write_tiny_model
from weightprog.testing.tiny_qwen import write_tiny_qwen


def test_constant_readout_and_paired_unit_detector(tmp_path):
    rng = np.random.default_rng(7)
    H, d_ff = 24, 64
    # Simulate RMSNormed inputs (constant L2 norm ~ sqrt(H)) with a clean positive/negative direction
    base_dir = rng.normal(size=H); base_dir /= np.linalg.norm(base_dir)
    sig_dir = rng.normal(size=H); sig_dir -= (sig_dir @ base_dir) * base_dir; sig_dir /= np.linalg.norm(sig_dir)
    X_keep = 3.0 * base_dir[None, :] - 4.0 * sig_dir[None, :] + 0.1 * rng.normal(size=(30, H))
    X_pos = 3.0 * base_dir[None, :] + 4.0 * sig_dir[None, :] + 0.1 * rng.normal(size=(15, H))

    c0 = constant_readout(np.vstack([X_keep, X_pos]), lam=1e-2)
    assert np.allclose(X_keep @ c0, 1.0, atol=0.15)
    assert np.allclose(X_pos @ c0, 1.0, atol=0.15)

    # Mock weights
    Wg = rng.normal(scale=0.1, size=(d_ff, H))
    Wu = rng.normal(scale=0.1, size=(d_ff, H))
    Wd = rng.normal(scale=0.1, size=(H, d_ff))
    weights = {module_name(0, "gate_proj"): Wg, module_name(0, "up_proj"): Wu, module_name(0, "down_proj"): Wd}
    d_write = rng.normal(size=H)
    es = unit_detector(weights.__getitem__, 0, [2, 5], gate_direction=sig_dir, write_direction=d_write,
                       up_direction=c0, bias_direction=c0, threshold=0.0, paired=True, pair_shift=1.0)
    assert len(es) == 3
    assert all(e.meta["construct"] == "unit_detector" and e.meta["paired"] for e in es)

    # Apply the 2-unit edit manually and verify saturation + near-zero keep output
    eg = es[module_name(0, "gate_proj")]
    eu = es[module_name(0, "up_proj")]
    ed = es[module_name(0, "down_proj")]
    Wg2 = Wg + eg.B @ eg.A
    Wu2 = Wu + eu.B @ eu.A
    Wd2 = Wd + ed.B @ ed.A

    def units_out(X):
        g = gelu_tanh(X @ Wg2[[2, 5]].T)
        u = X @ Wu2[[2, 5]].T
        return (g * u) @ Wd2[:, [2, 5]].T

    keep_out = units_out(X_keep)
    pos_out = units_out(X_pos)
    strong_pos_out = units_out(3.0 * base_dir[None, :] + 12.0 * sig_dir[None, :])

    # Keep rows stay near zero (cancelled negative lobe), positive rows saturate cleanly to d_write
    assert np.max(np.linalg.norm(keep_out, axis=-1)) < 0.05 * np.linalg.norm(d_write)
    assert np.allclose(pos_out.mean(axis=0), d_write, rtol=0.15, atol=0.15)
    assert np.allclose(strong_pos_out[0], d_write, rtol=0.1, atol=0.1)


def test_quiet_units_logit_footprint():
    H, d_ff = 6, 4
    W_down = np.zeros((H, d_ff))
    # Unit 0: norm 2.0 concentrated on dim 0 (where scale is tiny 0.01) -> logit footprint 0.02
    W_down[0, 0] = 2.0
    # Unit 1: norm 1.0 concentrated on dim 1 (where scale is huge 10.0) -> logit footprint 10.0
    W_down[1, 1] = 1.0
    W_down[2, 2] = 3.0
    W_down[3, 3] = 4.0
    act_rms = np.ones(d_ff)
    scale = np.array([0.01, 10.0, 1.0, 1.0, 1.0, 1.0])

    raw_best = quiet_units(W_down, act_rms, 1)
    scaled_best = quiet_units(W_down, act_rms, 1, output_scale=scale)
    assert raw_best[0] == 1       # raw norm picks unit 1
    assert scaled_best[0] == 0    # logit-footprint weighting picks unit 0

    # Peak-activation guard avoids sparse units with small RMS but huge peak activations
    W_eq = np.eye(4)
    rms_sparse = np.array([0.05, 0.20, 1.0, 1.0])
    max_sparse = np.array([20.0, 0.25, 1.0, 1.0])
    assert quiet_units(W_eq, rms_sparse, 1)[0] == 0
    assert quiet_units(W_eq, rms_sparse, 1, act_max=max_sparse)[0] == 1
    assert quiet_units(W_eq, None, 1, act_max=max_sparse)[0] == 1


def test_dual_null_space_and_anchor_refit():
    rng = np.random.default_rng(13)
    d, n_keep, n_tgt = 64, 10, 4
    X_keep = rng.normal(size=(n_keep, d))
    K_tgt = rng.normal(size=(n_tgt, d))

    # Dual span basis V_span [d, r] vs explicit sample null_space_basis U [d, d - r]
    V_span = null_space_projector(X_keep, rel_tol=1e-6)
    U_null = null_space_basis(X_keep, rel_tol=1e-6)
    assert V_span.shape == (d, n_keep)
    assert U_null.shape == (d, d - n_keep)
    assert np.allclose(V_span.T @ U_null, 0.0, atol=1e-10)

    B = rng.normal(size=(8, 2))
    A = rng.normal(size=(2, d))
    e = ModuleEdit(module_name(0, "down_proj"), B, A)

    e_comp = project_edit(e, V_span, complement=True)
    e_null = project_edit(e, U_null, complement=False)
    assert np.allclose(e_comp.A, e_null.A, atol=1e-5)
    assert np.max(np.abs(e_comp.A @ X_keep.T)) < 1e-5

    # Anchor refit restores target projections K_tgt @ A^T while remaining strictly zero on X_keep
    e_refit = project_edit(e, V_span, complement=True, refit_keys=K_tgt, lam=1e-8)
    assert np.max(np.abs(e_refit.A @ X_keep.T)) < 1e-5
    assert np.allclose(K_tgt @ e_refit.A.T, K_tgt @ A.T, atol=1e-4)


def test_paired_permutation_and_calibrated_criteria():
    # 6 strong positives + 1 tiny negative: sign test gives p=0.0625 (misses 0.05), permutation keeps magnitude!
    diffs = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -0.05]
    p_sign, _, _ = sign_test(diffs)
    p_perm = paired_permutation_p(diffs)
    assert p_sign == pytest.approx(0.0625)
    assert p_perm < 0.02

    # Build synthetic compare() rows: 7 target cases (6 better +1.0, 1 worse -0.1) + 10 keep cases (3 broken, 2 fixed on draw 1,
    # matching a control that also breaks 3 on draw 1)
    rows = []
    for i in range(7):
        g = f"g{i}"
        b_m = 0.0
        e_m = 1.0 if i < 6 else -0.1
        rows.append({"arm": "base", "id": f"t{i}", "role": "target", "split": "tune", "group": g, "mode": "contrast", "draw": 0, "margin": b_m})
        rows.append({"arm": "edit", "id": f"t{i}", "role": "target", "split": "tune", "group": g, "mode": "contrast", "draw": 0, "margin": e_m})
        rows.append({"arm": "rand1", "id": f"t{i}", "role": "target", "split": "tune", "group": g, "mode": "contrast", "draw": 0, "margin": 0.0})
    for i in range(10):
        for d in (0, 1):
            base_lab = "good" if i < 7 else "bad"
            if d == 0:
                edit_lab, ctrl_lab = base_lab, base_lab
            else:
                # 3 broken (i=0,1,2) and 2 fixed (i=7,8) -> net broken = 1, raw broken = 3; control also breaks 3
                edit_lab = "bad" if i in (0, 1, 2) else ("good" if i in (7, 8) else base_lab)
                ctrl_lab = "bad" if i in (0, 1, 2) else base_lab
            for arm, lab in (("base", base_lab), ("edit", edit_lab), ("rand1", ctrl_lab)):
                rows.append({"arm": arm, "id": f"k{i}", "role": "keep", "split": "tune", "group": f"kg{i}",
                             "mode": "judged", "draw": d, "text": lab, "label": lab})
    side = {"edit": {"kl_mean": 0.001, "kl_p95": 0.002, "top1_agree": 0.99, "nll_delta": 0.001, "n_positions": 100, "n_texts": 2}}

    # Strict default fails both sign test (0.0625) and raw keep broken (3 > 2)
    r_strict = compare(rows, side, arm="edit", controls=["rand1"], criteria=Criteria())
    assert r_strict["verdict"] == "FAIL"
    assert r_strict["keep"]["net_broken_per_draw"] == {"0": 0, "1": 1}

    # Permutation + net keep passes cleanly
    r_cal = compare(rows, side, arm="edit", controls=["rand1"],
                    criteria=Criteria(target_test="permutation", keep_use_net=True))
    assert r_cal["verdict"] == "PASS"

    # Permutation + control-calibrated raw keep also passes cleanly
    r_ctrl = compare(rows, side, arm="edit", controls=["rand1"],
                     criteria=Criteria(target_test="permutation", keep_control_calibrated=True))
    assert r_ctrl["verdict"] == "PASS"


@pytest.mark.parametrize("backend_name", [b for b in ("mlx", "torch") if b in available()])
def test_unmerged_edits_second_moment_and_deprecation(tmp_path, backend_name):
    m = write_tiny_model(tmp_path / "tiny", seed=0, dtype="F32")
    be = get_backend(backend_name, m, dtype="float32", device="cpu")
    ids = be.tokenizer.encode("<bos>hello world!")
    pos = [1, 3, 5]
    layer = be.spec.n_layers - 1

    # second_moment in mlp_input space returns [H, H]
    C_in, n_pos = second_moment(be, ["hello world", "abc def"], layer, space="mlp_input")
    assert C_in.shape == (be.spec.hidden, be.spec.hidden)
    assert n_pos > 0

    # residual_write_direction emits DeprecationWarning on Gemma 4
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        u = residual_write_direction(be, layer, np.ones(be.spec.hidden))
        assert np.isclose(np.linalg.norm(u), 1.0)
        assert any(issubclass(w.category, DeprecationWarning) for w in rec)

    # Unmerged edits agree with merged edits in fp32 across logprobs, capture, generate, and restore bit-for-bit
    rng = np.random.default_rng(42)
    mod = module_name(layer, "down_proj")
    H, d_ff = be.spec.module_shape(mod)
    e1 = ModuleEdit(mod, rng.normal(scale=0.05, size=(H, 2)), rng.normal(scale=0.05, size=(2, d_ff)))
    e2 = ModuleEdit(mod, rng.normal(scale=0.03, size=(H, 1)), rng.normal(scale=0.03, size=(1, d_ff)))
    es = EditSet([e1])
    es.merge(e2)

    lp_base = be.logprobs(ids, pos)
    with be.edits(es, unmerged=False):
        lp_m = be.logprobs(ids, pos)
        cap_m = be.capture(ids, pos, layers=[layer], what={"resid", "logits"})
    with be.edits(es, unmerged=True):
        lp_u = be.logprobs(ids, pos)
        cap_u = be.capture(ids, pos, layers=[layer], what={"resid", "logits"})
    lp_after = be.logprobs(ids, pos)

    assert not np.allclose(lp_base, lp_m, atol=1e-4)
    assert np.allclose(lp_m, lp_u, atol=1e-4)
    assert np.allclose(cap_m["resid"], cap_u["resid"], atol=1e-4)
    assert np.allclose(cap_m["logits"], cap_u["logits"], atol=1e-4)
    assert np.array_equal(lp_base, lp_after)


@pytest.mark.skipif("mlx" not in available(), reason="MLX backend not installed")
def test_unmerged_bf16_zero_rounding_noise_and_qwen(tmp_path):
    # 1. On bf16 Gemma 4, an edit with A orthogonal to x produces EXACTLY zero shift when unmerged=True
    m = write_tiny_model(tmp_path / "tiny_bf16", seed=1, dtype="BF16")
    be = get_backend("mlx", m, dtype="bfloat16")
    ids = be.tokenizer.encode("<bos>hello world!")
    layer = be.spec.n_layers - 1
    cap = be.capture(ids, list(range(len(ids))), layers=[layer], what={"mlp"})
    X_act = cap["mlp"][0].astype(np.float64)  # [L, d_ff]
    V_span = null_space_projector(X_act, rel_tol=1e-12)
    rng = np.random.default_rng(9)
    mod = module_name(layer, "down_proj")
    H, d_ff = be.spec.module_shape(mod)
    a = rng.normal(size=d_ff)
    a = a - V_span @ (V_span.T @ a)
    a /= np.linalg.norm(a)
    b = rng.normal(scale=0.5, size=(H, 1))
    es = EditSet([ModuleEdit(mod, b, a[None, :])])

    lp0 = be.logprobs(ids, [len(ids) - 1])
    with be.edits(es, unmerged=True):
        lp_u = be.logprobs(ids, [len(ids) - 1])
    assert np.allclose(lp0, lp_u, atol=1e-5)

    # 2. On tiny Qwen3.5 (linear_attn + mlp), unmerged=True matches unmerged=False in fp32
    mq = write_tiny_qwen(tmp_path / "tiny_qwen", seed=2, dtype="F32")
    beq = get_backend("mlx", mq, dtype="float32")
    qids = beq.tokenizer.encode("<bos>hello world!")
    qpos = [1, 3]
    lin_mod = module_name(0, "out_proj")
    out_d, in_d = beq.spec.module_shape(lin_mod)
    esq = EditSet([ModuleEdit(lin_mod, rng.normal(scale=0.05, size=(out_d, 2)), rng.normal(scale=0.05, size=(2, in_d)))])
    qlp0 = beq.logprobs(qids, qpos)
    with beq.edits(esq, unmerged=False):
        qlp_m = beq.logprobs(qids, qpos)
    with beq.edits(esq, unmerged=True):
        qlp_u = beq.logprobs(qids, qpos)
    assert not np.allclose(qlp0, qlp_m, atol=1e-4)
    assert np.allclose(qlp_m, qlp_u, atol=1e-4)
    assert np.array_equal(qlp0, beq.logprobs(qids, qpos))


def test_resident_server_and_remote_backend(tmp_path):
    bname = "torch" if "torch" in available() else "mlx"
    m = write_tiny_model(tmp_path / "tiny_srv", seed=3, dtype="F32")
    local = get_backend(bname, m, dtype="float32", device="cpu")
    srv, th, url = start_server(local, host="127.0.0.1", port=0)
    try:
        rem = open_model(url)
        assert isinstance(rem, RemoteBackend)
        assert rem.health()["ok"] is True
        assert rem.weight_names() == local.weight_names()
        mod = module_name(local.spec.n_layers - 1, "down_proj")
        assert np.array_equal(rem.read_weight(mod), local.read_weight(mod))
        assert np.array_equal(rem.read_rows("model.language_model.embed_tokens.weight", [0, 2, 5]),
                              local.read_rows("model.language_model.embed_tokens.weight", [0, 2, 5]))

        ids = rem.tokenizer.encode("<bos>abc def!")
        pos = [1, 3]
        assert np.allclose(rem.logprobs(ids, pos), local.logprobs(ids, pos), atol=1e-6)
        c_loc = local.capture(ids, pos, layers=[0, local.spec.n_layers - 1], what={"resid", "mlp", "logits"})
        c_rem = rem.capture(ids, pos, layers=[0, local.spec.n_layers - 1], what={"resid", "mlp", "logits"})
        for k in ("resid", "mlp", "logits"):
            assert np.allclose(c_loc[k], c_rem[k], atol=1e-6)

        rng = np.random.default_rng(5)
        H, d_ff = local.spec.module_shape(mod)
        es = EditSet([ModuleEdit(mod, rng.normal(scale=0.05, size=(H, 2)), rng.normal(scale=0.05, size=(2, d_ff)))])
        for unm in (False, True):
            with local.edits(es, unmerged=unm):
                lp_l = local.logprobs(ids, pos)
                g_l = local.generate(ids, max_new=6, draws=1, seeds=[0])[0].tokens
            with rem.edits(es, unmerged=unm):
                lp_r = rem.logprobs(ids, pos)
                g_r = rem.generate(ids, max_new=6, draws=1, seeds=[0])[0].tokens
            assert np.allclose(lp_l, lp_r, atol=1e-5)
            assert g_l == g_r

        # Two concurrent clients registering the same EditSet must get independent handles
        rem2 = open_model(url)
        with rem.edits(es, unmerged=True):
            with rem2.edits(es, unmerged=True):
                lp_both = rem2.logprobs(ids, pos)
            # Exiting rem2 must NOT drop rem's active edit_id
            lp_still = rem.logprobs(ids, pos)
        assert np.allclose(lp_both, lp_still, atol=1e-6)

        # End-to-end evaluate.run and side_effects work transparently over RemoteBackend
        cases = [Case(id="c1", prompt="abc", role="target", split="tune", group="g1", max_new=4, good="a", bad="z")]
        rows = run(rem, cases, {"base": None, "edit": es}, draws=1, unmerged=True)
        assert len(rows) == 2
        se = side_effects(rem, {"edit": es}, texts=["abc def ghi"], unmerged=True)
        assert se["edit"]["kl_mean"] > 0
    finally:
        rem.shutdown()
        th.join(timeout=5.0)
        srv.server_close()
