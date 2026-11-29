"""Qwen3.5 (mlx backend) on a tiny random checkpoint: names, edits, captures, constructors, and the mlx_lm port against
transformers' own implementation."""

import json

import numpy as np
import pytest
from conftest import BACKENDS

from weightprog import probe
from weightprog.backends import Force, Generate, get_backend
from weightprog.construct import (LogitPath, ablate_output, gate_direction_edit, kv_update, predict_logit_shift,
                                  residual_write_direction, residual_write_value, second_moment, unit_gain)
from weightprog.construct.units import mlp_input, unit_patch
from weightprog.edits import EditError, EditSet, ModuleEdit
from weightprog.names import ModelSpec, canonical, module_name
from weightprog.testing.tiny_qwen import write_tiny_qwen

pytestmark = pytest.mark.skipif("mlx" not in BACKENDS, reason="mlx not installed")
LAST = 7


@pytest.fixture(scope="module")
def qdir(tmp_path_factory):
    return write_tiny_qwen(tmp_path_factory.mktemp("tiny_qwen"), seed=1)


@pytest.fixture(scope="module")
def q(qdir):
    return get_backend("mlx", qdir, dtype="float32", device="cpu")


@pytest.fixture(scope="module")
def ids(q):
    return q.tokenizer.encode("def f(x):\n    return x.model_dump()  # a short prompt\n")


def logsoftmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def down(layer, seed=0, r=2, scale=0.3):
    rng = np.random.default_rng(seed)
    return ModuleEdit(module_name(layer, "down_proj"), rng.standard_normal((64, r)) * scale, rng.standard_normal((r, 96)))


def test_spec_and_names(q, qdir):
    s = q.spec
    assert s.arch == "qwen3_5" and not s.post_norm and s.unembed_name == "lm_head.weight" and not s.tie_embeddings
    assert [i for i in range(8) if s.has_self_attn(i)] == [3, 7]
    assert s.module_shape(module_name(3, "q_proj")) == (256, 64)
    assert s.module_shape(module_name(2, "out_proj")) == (64, 64)
    assert not s.is_editable(module_name(2, "q_proj"))
    assert not s.is_editable(module_name(3, "out_proj"))
    assert len(s.editable_modules()) == 8 * 3 + 2 * 4 + 6 * 5
    for m in s.editable_modules():
        assert q.read_weight(m).shape == s.module_shape(m), m
    names = q.weight_names()
    assert "lm_head.weight" in names and canonical("language_model.lm_head.weight") == "lm_head.weight"
    for n in names:  # every listed name reads back, A_log and dt_bias included
        assert q.read_weight(n).size
    np.testing.assert_array_equal(q.read_rows("lm_head.weight", [3, 1]), q.read_weight("lm_head.weight")[[3, 1]])
    with pytest.raises(EditError):
        EditSet([ModuleEdit(module_name(2, "o_proj"), np.ones((64, 1)), np.ones((1, 128)))]).validate(s)


def test_refusals(qdir, tmp_path):
    with pytest.raises(NotImplementedError):
        get_backend("torch", qdir)
    cfg = json.loads((qdir / "config.json").read_text())
    for change, err in [({"model_type": "qwen3_5_moe"}, ValueError), ({"quantization": {"bits": 8}}, NotImplementedError)]:
        (tmp_path / "config.json").write_text(json.dumps({**cfg, **change}))
        with pytest.raises(err):
            get_backend("mlx", tmp_path)
    from weightprog.backends.mlx_backend import MLXBackend
    with pytest.raises(ValueError):
        MLXBackend(qdir)
    with pytest.raises(ValueError):
        ModelSpec.from_config({"model_type": "qwen3_5", "text_config": {**cfg["text_config"], "layer_types": ["full_attention"] * 8}})


def test_port_matches_transformers(q, qdir, ids):
    """Independent reference: transformers' Qwen3.5 on the same file (log-probs at every position)."""
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    if not hasattr(tr, "Qwen3_5ForCausalLM"):
        pytest.skip("transformers without Qwen3.5")
    from weightprog.io.safetensors_np import SafetensorsReader

    t = json.loads((qdir / "config.json").read_text())["text_config"]
    model = tr.Qwen3_5ForCausalLM(tr.Qwen3_5TextConfig(**{k: v for k, v in t.items() if k not in ("dtype", "model_type")})).eval()
    r = SafetensorsReader(qdir / "model.safetensors")
    names = list(r.names()) if callable(getattr(r, "names", None)) else list(r.keys())
    sd = {n.replace("model.language_model.", "model."): torch.tensor(np.array(r.get(n))) for n in names}
    miss = model.load_state_dict(sd, strict=False)
    assert not miss.unexpected_keys and not [k for k in miss.missing_keys if "inv_freq" not in k]
    with torch.no_grad():
        ref = torch.log_softmax(model.float()(torch.tensor([ids])).logits[0], -1).numpy()
    np.testing.assert_allclose(q.logprobs(ids, list(range(len(ids)))), ref, atol=1e-3)


def test_edit_apply_restore(q, ids):
    es = EditSet([down(5), ModuleEdit(module_name(3, "q_proj"), np.ones((256, 1)) * 0.1, np.ones((1, 64))),
                  ModuleEdit(module_name(2, "out_proj"), np.ones((64, 1)) * 0.1, np.ones((1, 64)))])
    W0 = {m: q.read_weight(m) for m in es.modules()}
    base = q.logprobs(ids, [len(ids) - 1])
    with q.edits(es):
        for e in es:
            np.testing.assert_allclose(q.read_weight(e.module), W0[e.module] + e.delta(), atol=1e-5)
        assert np.abs(q.logprobs(ids, [len(ids) - 1]) - base).max() > 1e-3
    for m, w in W0.items():
        np.testing.assert_array_equal(q.read_weight(m), w)
    np.testing.assert_array_equal(q.logprobs(ids, [len(ids) - 1]), base)


def test_capture(q, ids):
    L = len(ids)
    pos = [0, 4, L - 2, L - 1]
    c = q.capture(ids, pos, layers=range(8), what={"resid", "resid_pre", "resid_mid", "mlp", "mlp_out", "attn", "logits"},
                  attn_layers=[3, 7])
    np.testing.assert_allclose(logsoftmax(c["logits"].astype(np.float64)), q.logprobs(ids, pos), atol=2e-4)
    np.testing.assert_allclose(c["resid"], c["resid_mid"] + c["mlp_out"], atol=1e-5)  # no post-norm, no scalar
    np.testing.assert_allclose(c["resid_pre"][1:], c["resid"][:-1], atol=1e-6)
    for i in range(8):
        np.testing.assert_allclose(c["mlp_out"][i], c["mlp"][i] @ q.read_weight(module_name(i, "down_proj")).T, atol=1e-4)
        x = mlp_input(q, c["resid_mid"][i], i)
        g, u = (x @ q.read_weight(module_name(i, p)).T for p in ("gate_proj", "up_proj"))
        np.testing.assert_allclose(c["mlp"][i], g / (1 + np.exp(-g)) * u, atol=1e-4)
    assert c["attn"].shape == (2, 4, 4, L)
    np.testing.assert_allclose(c["attn"].sum(-1), 1, atol=1e-5)
    assert all((c["attn"][:, :, j, p + 1:] == 0).all() for j, p in enumerate(pos))
    with pytest.raises(ValueError):
        q.capture(ids, [0], what={"attn"}, attn_layers=[2])
    res = {5: {p: c["resid"][5][j] for j, p in enumerate(pos)}}  # patching with the run's own residual changes nothing
    np.testing.assert_allclose(q.capture(ids, pos, what={"logits"}, patch_resid=res)["logits"], c["logits"], atol=1e-4)


def test_attention_weights_reproduce_the_block(q, ids):
    """The captured weights give the module's own output when applied to its values and output gate."""
    import mlx.core as mx
    L = len(ids)
    c = q.capture(ids, list(range(L)), layers=[3], what={"resid_pre", "resid_mid", "attn"}, attn_layers=[3])
    att, layer = q.tm.layers[3].self_attn, q.tm.layers[3]
    x = layer.input_layernorm(mx.array(c["resid_pre"]))
    v = np.repeat(np.array(att.v_proj(x)).reshape(L, 2, 32).transpose(1, 0, 2), 2, axis=0)
    gate = np.array(att.q_proj(x)).reshape(L, 4, 64)[..., 32:].reshape(L, -1)
    o = (c["attn"][0] @ v).transpose(1, 0, 2).reshape(L, -1) / (1 + np.exp(-gate))
    np.testing.assert_allclose(o @ q.read_weight(module_name(3, "o_proj")).T, (c["resid_mid"] - c["resid_pre"])[0], atol=1e-4)


def test_generation_and_segments(q, ids):
    n = len(ids)
    g = q.generate(ids, 20, draws=3, seeds=[1, 2, 2])
    assert g[1].tokens == g[2].tokens  # deepcopy of the recurrent cache: draws do not leak into each other
    assert g[0].tokens == q.generate(ids, 20)[0].tokens
    lp = q.logprobs(ids + g[0].tokens, list(range(n - 1, n + 19)))
    assert list(lp.argmax(-1)) == g[0].tokens
    f = q.tokenizer.encode(", y")
    a, _, b = q.decode_segments(ids, [Generate(6), Force(f), Generate(6)], abort_on_unclosed=False)[0]
    full = ids + a.tokens + f + b.tokens
    assert list(q.logprobs(full, list(range(n + 5 + len(f), n + 11 + len(f)))).argmax(-1)) == b.tokens
    np.testing.assert_allclose(q.logprobs(ids, [n - 1, 12]), q.logprobs(ids, list(range(n)))[[n - 1, 12]], atol=5e-4)


def test_chunked_prefill(q, ids, monkeypatch):
    base = q.logprobs(ids, [len(ids) - 1])
    monkeypatch.setattr(q, "prefill_chunk", 7)
    np.testing.assert_allclose(q.logprobs(ids, [len(ids) - 1]), base, atol=5e-4)


def test_exact_prediction_last_layer(q, ids):
    pos = [5, len(ids) - 1]
    st = probe.collect_tail(q, [(ids, pos)], LAST)
    e, toks = down(LAST), [5, 20, 40]
    pred = predict_logit_shift(st, e, toks)
    c0 = q.capture(ids, pos, what={"logits"})["logits"][:, toks]
    with q.edits(EditSet([e])):
        c1 = q.capture(ids, pos, what={"logits"})["logits"][:, toks]
    assert np.abs(c1 - c0).max() > 0.05
    np.testing.assert_allclose(pred, c1 - c0, atol=1e-3)
    small = e.scaled(1e-3)
    d = (st.act @ small.A.astype(np.float64).T) @ small.B.astype(np.float64).T
    E = st.path.E_rows(toks)
    np.testing.assert_allclose(predict_logit_shift(st, small, toks, mode="linear"),
                               (d * st.path.w_final) @ E.T * unit_gain(st)[:, None], rtol=1e-9)


def test_constructors(q, ids):
    n = len(ids)
    v = np.random.default_rng(2).standard_normal(64)
    u = residual_write_direction(q, 4, v)
    np.testing.assert_allclose(u, v / np.linalg.norm(v))
    cap = q.capture(ids, [n - 1], layers=[4], what={"mlp", "mlp_out", "resid"})
    C, _ = second_moment(q, [ids], 4)
    R = residual_write_value(q, 4, cap["mlp_out"][0], v)
    e = kv_update(4, cap["mlp"][0], R, C, lam=1e-9, eps=1e-9)
    with q.edits(EditSet([e])):
        c1 = q.capture(ids, [n - 1], layers=[4], what={"resid"})
    np.testing.assert_allclose(c1["resid"][0, 0] - cap["resid"][0, 0], v, atol=2e-2)  # the residual moves by delta itself
    W = q.read_weight(module_name(4, "down_proj"))
    ab = ablate_output(module_name(4, "down_proj"), W, v, strength=0.05)
    np.testing.assert_allclose(W + ab.delta(), W - 0.05 * np.outer(u, u @ W), atol=1e-5)
    rng = np.random.default_rng(0)
    G, U, D = rng.standard_normal((2, 64)), rng.standard_normal((2, 64)), rng.standard_normal((64, 2))
    with q.edits(unit_patch(q.read_weight, 5, [3, 9], G, U, D)):
        c = q.capture(ids, [n - 1], layers=[5], what={"resid_mid", "mlp"})
        x = mlp_input(q, c["resid_mid"][0], 5)
        g = x @ G.T
        np.testing.assert_allclose(c["mlp"][0][:, [3, 9]], g / (1 + np.exp(-g)) * (x @ U.T), atol=1e-4)
    assert gate_direction_edit(4, np.ones((1, 96)), np.ones((1, 64))).module == module_name(4, "down_proj")
    with pytest.raises(NotImplementedError):
        LogitPath.from_reader(None, q.spec, 4)


def test_bf16_keeps_float32_parameters(tmp_path):
    d = write_tiny_qwen(tmp_path / "b", seed=1, dtype="BF16")
    be = get_backend("mlx", d, dtype="bfloat16", device="cpu")
    assert "bfloat16" in be.dtype
    k = be._pre + "layers.0.linear_attn."
    assert "float32" in str(be.params[k + "A_log"].dtype) and "float32" in str(be.params[k + "norm.weight"].dtype)
    assert "bfloat16" in str(be.params[k + "dt_bias"].dtype)
    e = down(5)
    with be.edits(EditSet([e])):
        assert "bfloat16" in str(be.params[be._pre + "layers.5.mlp.down_proj.weight"].dtype)
