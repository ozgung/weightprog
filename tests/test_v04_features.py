"""Offline tests for v0.4.0 features across tiny Gemma 4 and tiny Qwen3.5 (PyTorch CPU + MLX where available)."""

from __future__ import annotations

import json
import numpy as np
import pytest
from conftest import BACKENDS

from weightprog import probe
from weightprog.backends import Force, Generate, get_backend
from weightprog.construct import (
    LogitPath,
    calibrate_amplitude,
    constant_readout,
    contrast_subspace,
    embedding_readout,
    fit_margin_gate,
    head_ablate_direction,
    head_scale_edit,
    head_steer_edit,
    kv_update,
    logit_direction,
    mlp_input,
    predict_logit_shift,
    second_moment,
    unit_detector,
    v_proj_steer_edit,
)
from weightprog.controls import matched_control
from weightprog.edits import EditError, EditSet, ModuleEdit, export_peft, realised_fraction, vector_edit
from weightprog.names import module_name, vector_name
from weightprog.serve import RemoteBackend, start_server
from weightprog.testing.tiny_qwen import write_tiny_qwen

HAS_TORCH = "torch" in BACKENDS
HAS_MLX = "mlx" in BACKENDS


@pytest.fixture(scope="module")
def qdir(tmp_path_factory):
    return write_tiny_qwen(tmp_path_factory.mktemp("tiny_qwen_v04"), seed=7)


@pytest.fixture(scope="module")
def tq(qdir):
    if not HAS_TORCH:
        pytest.skip("torch not installed")
    return get_backend("torch", qdir, dtype="float32", device="cpu")


@pytest.fixture(scope="module")
def tg(tiny_dir):
    if not HAS_TORCH:
        pytest.skip("torch not installed")
    return get_backend("torch", tiny_dir, dtype="float32", device="cpu")


# ---- 1. TorchQwenBackend parity & RMSNorm +1 fix ------------------------------------------------------------

@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_torch_qwen_core_and_rmsnorm(tq, qdir):
    ids = tq.tokenizer.encode("def f(x):\n    return x.model_dump()  # short prompt\n")
    L = len(ids)
    pos = [0, 5, L - 2, L - 1]

    # RMSNorm +1 check: zero-centered norms centered around 1.0, linear_attn.norm also around 1.0 (not 2.0)
    w_in = tq.read_weight(vector_name(0, "input_layernorm"))
    w_post = tq.read_weight(vector_name(0, "post_attention_layernorm"))
    w_fin = tq.read_weight(vector_name(None, "norm"))
    w_la = tq.read_weight("model.language_model.layers.0.linear_attn.norm.weight")
    assert 0.5 < float(w_in.mean()) < 1.5
    assert 0.5 < float(w_post.mean()) < 1.5
    assert 0.5 < float(w_fin.mean()) < 1.5
    assert 0.5 < float(w_la.mean()) < 1.5

    # Capture matches native logprobs and mlp_input matches exact SiLU MLP forward
    cap = tq.capture(ids, pos, layers=range(8), what={"resid", "resid_pre", "resid_mid", "mlp", "mlp_out", "attn", "logits"},
                     attn_layers=[3, 7])
    lg = cap["logits"].astype(np.float64)
    lg = lg - lg.max(-1, keepdims=True)
    lp_cap = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
    np.testing.assert_allclose(lp_cap, tq.logprobs(ids, pos), atol=2e-4)
    for i in range(8):
        x = mlp_input(tq, cap["resid_mid"][i], i)
        g = x @ tq.read_weight(module_name(i, "gate_proj")).T
        u = x @ tq.read_weight(module_name(i, "up_proj")).T
        np.testing.assert_allclose(cap["mlp"][i], g / (1.0 + np.exp(-g)) * u, atol=1e-4)

    # Exact tail prediction on last layer
    st = probe.collect_tail(tq, [(ids, [5, L - 1])], 7)
    rng = np.random.default_rng(1)
    e = ModuleEdit(module_name(7, "down_proj"), rng.standard_normal((64, 2)) * 0.25, rng.standard_normal((2, 96)))
    toks = [5, 15, 30]
    pred = predict_logit_shift(st, e, toks)
    c0 = tq.capture(ids, [5, L - 1], what={"logits"})["logits"][:, toks]
    with tq.edits(EditSet([e]), unmerged=True):
        c1 = tq.capture(ids, [5, L - 1], what={"logits"})["logits"][:, toks]
    np.testing.assert_allclose(pred, c1 - c0, atol=1e-3)

    # Unmerged vs merged equality + bit-exact restore
    base_lp = tq.logprobs(ids, [L - 1])
    with tq.edits(EditSet([e]), unmerged=False):
        lp_m = tq.logprobs(ids, [L - 1])
    with tq.edits(EditSet([e]), unmerged=True):
        lp_u = tq.logprobs(ids, [L - 1])
    np.testing.assert_allclose(lp_m, lp_u, atol=2e-4)
    np.testing.assert_array_equal(tq.logprobs(ids, [L - 1]), base_lp)

    # Generation & decode_segments match full-forward greedy
    g = tq.generate(ids, 10, draws=2, seeds=[1, 2])
    full = ids + g[0].tokens
    greedy = tq.logprobs(full, list(range(L - 1, L + 9))).argmax(-1).tolist()
    assert greedy == g[0].tokens

    # replace_weights (including zero-centered norm round-trip) restores bit for bit
    W_orig = tq.read_weight(module_name(2, "down_proj"))
    N_orig = tq.read_weight(vector_name(2, "post_attention_layernorm"))
    with tq.replace_weights({module_name(2, "down_proj"): -W_orig, vector_name(2, "post_attention_layernorm"): N_orig}):
        np.testing.assert_allclose(tq.read_weight(module_name(2, "down_proj")), -W_orig, atol=1e-6)
        np.testing.assert_allclose(tq.read_weight(vector_name(2, "post_attention_layernorm")), N_orig, atol=1e-6)
        assert np.abs(tq.logprobs(ids, [L - 1]) - base_lp).max() > 1e-3
    np.testing.assert_array_equal(tq.read_weight(module_name(2, "down_proj")), W_orig)
    np.testing.assert_array_equal(tq.logprobs(ids, [L - 1]), base_lp)


@pytest.mark.skipif(not (HAS_TORCH and HAS_MLX), reason="requires both torch and mlx")
def test_torch_vs_mlx_qwen_parity(tq, qdir):
    mq = get_backend("mlx", qdir, dtype="float32", device="cpu")
    ids = tq.tokenizer.encode("def add(a, b): return a + b")
    pos = [0, 3, len(ids) - 1]
    np.testing.assert_allclose(tq.logprobs(ids, pos), mq.logprobs(ids, pos), atol=1e-3)
    for n in (vector_name(0, "input_layernorm"), vector_name(0, "post_attention_layernorm"),
              vector_name(None, "norm"), "model.language_model.layers.0.linear_attn.norm.weight",
              vector_name(0, "dt_bias")):
        np.testing.assert_allclose(tq.read_weight(n), mq.read_weight(n), atol=1e-5, err_msg=n)
    ct = tq.capture(ids, pos, layers=[3, 7], what={"resid", "mlp", "attn", "logits"}, attn_layers=[3, 7])
    cm = mq.capture(ids, pos, layers=[3, 7], what={"resid", "mlp", "attn", "logits"}, attn_layers=[3, 7])
    for k in ("resid", "mlp", "attn", "logits"):
        np.testing.assert_allclose(ct[k], cm[k], atol=2e-3, err_msg=k)


# ---- 2. v2 Generalizable Constructors & KL Decomposition ---------------------------------------------------

@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_steep_and_two_axis_unit_detector(tq):
    from weightprog.construct.linear import gelu_tanh

    rng = np.random.default_rng(4)
    H = tq.spec.hidden
    X_pos = rng.standard_normal((12, H)) + 0.8
    X_neg = rng.standard_normal((12, H)) - 0.8
    c0 = constant_readout(np.vstack([X_pos, X_neg]))
    g_a = fit_margin_gate(np.vstack([X_pos, X_neg]), np.r_[np.ones(12), np.zeros(12)], pos_margin=1.5, neg_margin=2.5)
    d = rng.standard_normal(H) * 0.2

    # up_scale invariance: scaling up_proj by 2 and dividing down_proj by 2 gives the exact same model logits
    ids = tq.tokenizer.encode("def f(x): return x")
    es_s1 = unit_detector(tq.read_weight, 7, [0, 1], g_a, d, c0, bias_direction=c0, paired=True, steepness=4.0, up_scale=1.0)
    es_s2 = unit_detector(tq.read_weight, 7, [0, 1], g_a, d, c0, bias_direction=c0, paired=True, steepness=4.0, up_scale=2.0)
    es_s2.validate(tq.spec)
    with tq.edits(es_s1, unmerged=True):
        lp1 = tq.logprobs(ids, [len(ids) - 1])
    with tq.edits(es_s2, unmerged=True):
        lp2 = tq.logprobs(ids, [len(ids) - 1])
    np.testing.assert_allclose(lp1, lp2, atol=1e-4)

    # Steepness=4 shrinks negative-lobe response under both GELU and SiLU while saturating cleanly at 1.0
    silu = lambda z: z / (1.0 + np.exp(-z))  # noqa: E731
    assert abs((gelu_tanh(-4.0) - gelu_tanh(-8.0)) / 4.0) < 0.01 * abs(gelu_tanh(-1.0) - gelu_tanh(-2.0))
    assert abs((silu(-6.0) - silu(-10.0)) / 4.0) < 0.1 * abs(silu(-1.5) - silu(-2.5))
    assert abs((silu(8.0) - silu(4.0)) / 4.0 - 1.0) < 0.03

    # 2-axis AND-gate with up_threshold
    g_b = rng.standard_normal(H)
    es_and = unit_detector(tq.read_weight, 7, [2, 3], g_a, d, g_b, bias_direction=c0,
                           up_threshold=0.5, up_bias_direction=c0, paired=True, steepness=3.0)
    es_and.validate(tq.spec)
    assert es_and[module_name(7, "gate_proj")].meta["steepness"] == 3.0
    assert es_and[module_name(7, "up_proj")].meta["up_threshold"] == 0.5


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_subspace_margin_gate_embedding_readout_and_calibrate(tg, tq):
    for be, last in ((tg, tg.spec.n_layers - 1), (tq, tq.spec.n_layers - 1)):
        ids = be.tokenizer.encode("def foo(x): return x + 1")
        st = probe.collect_tail(be, [(ids, [len(ids) - 1])], last)
        r = embedding_readout(be, last, {5: 1.0, 12: -1.0})
        assert r.shape == (be.spec.hidden,) and abs(np.linalg.norm(r) - 1.0) < 1e-6

        rng = np.random.default_rng(11)
        H = be.spec.hidden
        pos = rng.standard_normal((8, H)) + 0.5 * r
        neg = rng.standard_normal((8, H)) - 0.5 * r
        bg = rng.standard_normal((16, H))
        U = contrast_subspace(pos, neg, bg, extra_dirs=[r])
        assert U.shape[0] == H and 2 <= U.shape[1] <= 4
        np.testing.assert_allclose(U.T @ U, np.eye(U.shape[1]), atol=1e-10)

        X = np.vstack([pos, neg, bg])
        y = np.r_[np.ones(8), np.zeros(24)]
        g = fit_margin_gate(X, y, lam=0.5, pos_margin=1.0, neg_margin=1.5, basis=U)
        # g must lie strictly inside span(U)
        np.testing.assert_allclose(g, U @ (U.T @ g), atol=1e-9)
        assert float((pos @ g).mean()) > float((neg @ g).mean())

        # calibrate_amplitude hits exact target margin shift
        d = logit_direction(st.path, {5: 1.0, 12: -1.0})
        alpha, achieved = calibrate_amplitude(st, d, good_id=5, bad_id=12, target_margin_shift=1.5)
        assert alpha > 0 and abs(achieved - 1.5) < 5e-3


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_weighted_second_moment_and_ablation_kl_floor(tq):
    ids1 = tq.tokenizer.encode("alpha beta gamma delta")
    ids2 = tq.tokenizer.encode("self.value = other.item")
    C_base, n_base = second_moment(tq, [ids1, ids2], layer=4, space="mlp_input")
    C_hi, n_hi = second_moment(tq, [ids1, ids2], layer=4, space="mlp_input",
                               extra_positions=[(ids2, [len(ids2) - 2], 50.0)])
    assert n_hi == n_base + 1
    assert not np.allclose(C_base, C_hi)

    # ablation_kl_floor decomposes edit KL vs pure unit-zeroing KL
    H = tq.spec.hidden
    rng = np.random.default_rng(3)
    es = unit_detector(tq.read_weight, 7, [0, 1], rng.standard_normal(H), rng.standard_normal(H) * 0.2,
                       rng.standard_normal(H), paired=True)
    res = probe.ablation_kl_floor(tq, 7, [0, 1], edit_set=es, texts=["alpha beta gamma delta"])
    assert res["ablation_kl_mean"] >= 0.0 and res["edit_kl_mean"] >= 0.0
    assert abs(res["gate_leakage_kl_mean"] - (res["edit_kl_mean"] - res["ablation_kl_mean"])) < 1e-12


# ---- 3. 1D Parameter Edits (dt_bias, A_log, norms, layer_scalar) --------------------------------------------

@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_1d_vector_edits_qwen_and_gemma(tq, tg, tmp_path):
    # Qwen3.5 dt_bias & A_log
    nv = tq.spec.linear_num_value_heads
    dt_name = vector_name(0, "dt_bias")
    alog_name = vector_name(0, "A_log")
    assert tq.spec.is_editable_vector(dt_name) and tq.spec.is_editable_vector(alog_name)
    assert not tq.spec.is_editable_vector(vector_name(3, "dt_bias"))  # layer 3 is full_attention

    e1 = vector_edit(dt_name, np.full(nv, 0.5, dtype=np.float32), note="shift dt_bias")
    e2 = vector_edit(alog_name, np.full(nv, -0.1, dtype=np.float32))
    es = EditSet([e1, e2])
    recs = es.validate(tq.spec)
    assert len(recs) == 2 and all(r["is_vector"] for r in recs)

    # Save / reload round-trip & merge
    es.save_dir(tmp_path / "vec_edit")
    es_re = EditSet.load_dir(tmp_path / "vec_edit")
    np.testing.assert_allclose(es_re[dt_name].delta(), e1.delta())
    es_re.merge(vector_edit(dt_name, np.full(nv, 0.25, dtype=np.float32)))
    np.testing.assert_allclose(es_re[dt_name].delta(), np.full(nv, 0.75, dtype=np.float32))

    # Matched control preserves L2 norm
    ctrl = matched_control(es, seed=42)
    assert abs(np.linalg.norm(ctrl[dt_name].delta()) - np.linalg.norm(e1.delta())) < 1e-5

    # Export PEFT cleanly rejects 1D edits
    with pytest.raises(EditError):
        export_peft(es, tmp_path / "peft_fail")

    # Apply merged and unmerged, verify effect + bit-exact restore
    ids = tq.tokenizer.encode("def solve(n): return n * n")
    base_lp = tq.logprobs(ids, [len(ids) - 1])
    w0 = tq.read_weight(dt_name)
    with tq.edits(es, unmerged=False):
        lp_m = tq.logprobs(ids, [len(ids) - 1])
        np.testing.assert_allclose(tq.read_weight(dt_name), w0 + 0.5, atol=1e-5)
    with tq.edits(es, unmerged=True):
        lp_u = tq.logprobs(ids, [len(ids) - 1])
    np.testing.assert_allclose(lp_m, lp_u, atol=1e-5)
    assert np.abs(lp_m - base_lp).max() > 1e-4
    np.testing.assert_array_equal(tq.read_weight(dt_name), w0)
    np.testing.assert_array_equal(tq.logprobs(ids, [len(ids) - 1]), base_lp)

    # Gemma 4 layer_scalar edit
    sc_name = vector_name(0, "layer_scalar")
    e_sc = vector_edit(sc_name, np.array([0.2], dtype=np.float32))
    EditSet([e_sc]).validate(tg.spec)
    rf = realised_fraction(EditSet([e_sc]), tg.read_weight, dtype="float32")
    assert abs(rf[sc_name] - 1.0) < 1e-5
    sc0 = tg.read_weight(sc_name)
    with tg.edits(EditSet([e_sc])):
        np.testing.assert_allclose(tg.read_weight(sc_name), sc0 + 0.2, atol=1e-5)
    np.testing.assert_array_equal(tg.read_weight(sc_name), sc0)


# ---- 4. Attention-Head Attribution & Constructors -----------------------------------------------------------

@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_attention_head_constructors_and_sweep(tq, tg):
    ids = tq.tokenizer.encode("if v == 1: return x.dict()")
    # Sweep skips Qwen linear_attn layers automatically (only layers 3 and 7)
    rows = probe.head_ablation_sweep(tq, [(ids, 5, 10)], layers=[2, 3, 7], scale=0.0)
    assert {r["layer"] for r in rows} == {3, 7}
    assert len(rows) == 2 * tq.spec.n_heads
    assert rows[0]["abs_effect"] >= rows[-1]["abs_effect"]

    # Attention summary
    summ = probe.head_attention_summary(tq, ids, position=len(ids) - 1, layers=[2, 3], top_k=3)
    assert len(summ) == tq.spec.n_heads and all(r["layer"] == 3 and len(r["top_sources"]) == 3 for r in summ)

    # Head constructors validate and affect only their own head slice
    e_sc = head_scale_edit(tq.read_weight, tq.spec, 3, 1, scale=0.0)
    EditSet([e_sc]).validate(tq.spec)
    D = e_sc.delta()
    hd = tq.spec.layer_head_dim(3)
    assert np.allclose(D[:, :hd], 0.0) and np.allclose(D[:, 2 * hd:], 0.0)
    assert np.linalg.norm(D[:, hd:2 * hd]) > 0

    rng = np.random.default_rng(5)
    e_ab = head_ablate_direction(tq.read_weight, tq.spec, 3, 0, rng.standard_normal(tq.spec.hidden))
    e_st = head_steer_edit(tq.spec, 3, 2, rng.standard_normal(hd), rng.standard_normal(tq.spec.hidden))
    e_vp = v_proj_steer_edit(tq.spec, 3, 0, rng.standard_normal(tq.spec.hidden), rng.standard_normal(hd))
    EditSet([e_ab, e_vp]).validate(tq.spec)
    EditSet([e_st]).validate(tq.spec)

    # Gemma 4 KV-shared layer rejects v_proj_steer_edit
    if tg.spec.n_kv_shared > 0:
        with pytest.raises(ValueError):
            v_proj_steer_edit(tg.spec, tg.spec.n_layers - 1, 0, np.ones(tg.spec.hidden), np.ones(tg.spec.layer_head_dim(tg.spec.n_layers - 1)))


# ---- 5. Remote Server Upgrades (remote tokenizer, second_moment, replace_weights, base_replace, budget) -----

@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_remote_server_v04_features(tq, monkeypatch):
    ids = tq.tokenizer.encode("def check(x): return x")
    mod = module_name(4, "down_proj")
    W_clean = tq.read_weight(mod)
    W_dmg = -W_clean

    srv, _th, url = start_server(tq, base_replace={mod: W_dmg}, max_passes=4)
    try:
        # Force RemoteBackend to fetch tokenizer over HTTP even if model_dir exists locally
        orig_is_file = type(tq.model_dir).is_file
        monkeypatch.setattr(type(tq.model_dir), "is_file", lambda self: False if self.name == "tokenizer.json" else orig_is_file(self))
        rb = RemoteBackend(url)
        monkeypatch.setattr(type(tq.model_dir), "is_file", orig_is_file)

        # Client sees damaged weights, NEVER clean base weights
        np.testing.assert_allclose(rb.read_weight(mod), W_dmg, atol=1e-6)
        assert rb.budget() == {"passes_used": 0, "max_passes": 4}

        # Server-side second_moment matches local damaged model (consumes 1 pass)
        C_rem, n_rem = second_moment(rb, [ids], layer=4, space="mlp_input")
        assert n_rem == len(ids) - 1 and C_rem.shape == (tq.spec.hidden, tq.spec.hidden)
        assert rb.budget()["passes_used"] == 1

        # replace_weights over HTTP can repair damaged weight back to W_clean (consumes 2 more passes)
        lp_dmg = rb.logprobs(ids, [len(ids) - 1])
        with rb.replace_weights({mod: W_clean}):
            np.testing.assert_allclose(rb.read_weight(mod), W_clean, atol=1e-6)
            lp_rep = rb.logprobs(ids, [len(ids) - 1])
        assert np.abs(lp_rep - lp_dmg).max() > 1e-4
        assert rb.budget()["passes_used"] == 3

        # 4th pass succeeds; 5th pass hits 429 budget cap
        rb.logprobs(ids, [len(ids) - 1])
        with pytest.raises(RuntimeError, match="429"):
            rb.logprobs(ids, [len(ids) - 1])
    finally:
        srv.shutdown()
        srv.server_close()

    # Original backend restored bit-for-bit after server_close()
    np.testing.assert_array_equal(tq.read_weight(mod), W_clean)


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_torch_qwen_meta_cpu_offload_parity(tq, qdir):
    import torch
    from accelerate import dispatch_model

    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available to test Accelerate meta-device CPU offload")

    off = get_backend("torch", qdir, dtype="float32", device="mps")
    n = off.spec.n_layers
    dmap = {"model.embed_tokens": "mps", "model.rotary_emb": "mps", "model.norm": "cpu", "lm_head": "cpu"}
    for i in range(n):
        dmap[f"model.layers.{i}"] = "mps" if i < n // 2 else "cpu"
    dispatch_model(off.model, device_map=dmap, main_device=torch.device("mps"))
    off._bind_offloaded_params()

    last = n - 1
    lin_mid = max(n // 2, last - 1) if not off.spec.has_self_attn(last - 1) else max(n // 2, 0)
    assert off.lm.layers[last].mlp.down_proj.weight.device.type == "meta"
    assert off.model.lm_head.weight.device.type == "meta"

    ids = tq.tokenizer.encode("def f(x):\n    return x * 2 + 1\n")
    pos = [0, 3, len(ids) - 1]

    # 1. logprobs parity
    lp_ref = tq.logprobs(ids, pos)
    lp_off = off.logprobs(ids, pos)
    np.testing.assert_allclose(lp_off, lp_ref, atol=5e-4)

    # 2. capture parity across both resident (L2) and meta-offloaded layers (lin_mid, last) + logits
    cap_ref = tq.capture(ids, pos, layers=[2, lin_mid, last], what={"resid_mid", "mlp", "attn", "logits"}, attn_layers=[last])
    cap_off = off.capture(ids, pos, layers=[2, lin_mid, last], what={"resid_mid", "mlp", "attn", "logits"}, attn_layers=[last])
    for k in ("resid_mid", "mlp", "attn", "logits"):
        np.testing.assert_allclose(cap_off[k], cap_ref[k], atol=5e-4, err_msg=k)

    # 3. read_weight & read_rows on meta-offloaded parameters
    mod_last = module_name(last, "down_proj")
    for wname in (mod_last, vector_name(None, "norm"), "lm_head.weight"):
        np.testing.assert_allclose(off.read_weight(wname), tq.read_weight(wname), atol=1e-6)
    np.testing.assert_allclose(off.read_rows("lm_head.weight", [1, 5, 9]), tq.read_rows("lm_head.weight", [1, 5, 9]), atol=1e-6)

    # 4. unmerged=True, unmerged=False, 1D vector_edit, and replace_weights on meta-offloaded modules + bit-exact restore
    rng = np.random.default_rng(17)
    H, I = off.spec.hidden, off.spec.intermediate[last]
    e_down = ModuleEdit(mod_last, rng.standard_normal((H, 2)) * 0.05, rng.standard_normal((2, I)) * 0.05)
    es_2d = EditSet([e_down])
    for unm in (True, False):
        with tq.edits(es_2d, unmerged=unm):
            ref_e = tq.logprobs(ids, [len(ids) - 1])
        with off.edits(es_2d, unmerged=unm):
            off_e = off.logprobs(ids, [len(ids) - 1])
        np.testing.assert_allclose(off_e, ref_e, atol=5e-4)
        np.testing.assert_array_equal(off.logprobs(ids, pos), lp_off)

    dt_name = vector_name(lin_mid, "dt_bias")
    es_1d = EditSet([vector_edit(dt_name, np.full(off.spec.linear_num_value_heads, 0.5, dtype=np.float32))])
    with tq.edits(es_1d, unmerged=True):
        ref_1d = tq.logprobs(ids, [len(ids) - 1])
    with off.edits(es_1d, unmerged=True):
        off_1d = off.logprobs(ids, [len(ids) - 1])
    np.testing.assert_allclose(off_1d, ref_1d, atol=5e-4)
    np.testing.assert_array_equal(off.logprobs(ids, pos), lp_off)

    w_clean = tq.read_weight(mod_last)
    with tq.replace_weights({mod_last: -w_clean}):
        ref_rep = tq.logprobs(ids, [len(ids) - 1])
    with off.replace_weights({mod_last: -w_clean}):
        off_rep = off.logprobs(ids, [len(ids) - 1])
    np.testing.assert_allclose(off_rep, ref_rep, atol=5e-4)
    np.testing.assert_array_equal(off.read_weight(mod_last), w_clean)
    np.testing.assert_array_equal(off.logprobs(ids, pos), lp_off)
