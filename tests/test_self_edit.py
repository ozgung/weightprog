"""Offline unit tests for Phase C self-editing harness (`weightprog.self_edit`) on tiny Qwen3.5."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import BACKENDS

from weightprog.backends import get_backend
from weightprog.names import module_name
from weightprog.self_edit import (
    generate_track_a_problems,
    layer_diagnostic_table,
    make_damage,
    parse_int_answer,
    recovery_metrics,
    run_e1_blind_rule,
    run_e2_scripted_search,
    run_self_edit_session,
)
from weightprog.testing.tiny_qwen import write_tiny_qwen

HAS_TORCH = "torch" in BACKENDS


@pytest.fixture(scope="module")
def tq(tmp_path_factory):
    if not HAS_TORCH:
        pytest.skip("torch not installed")
    d = write_tiny_qwen(tmp_path_factory.mktemp("tiny_qwen_se"), seed=19)
    return get_backend("torch", d, dtype="float32", device="cpu")


def test_problems_and_parser():
    splits = generate_track_a_problems(seed=1, n_practice=16, n_reserved=8, n_held_out=24)
    assert len(splits["practice"]) == 16 and len(splits["reserved"]) == 8 and len(splits["held_out"]) == 24
    assert len({p.family for p in splits["held_out"]}) == 8
    assert parse_int_answer("<think>Wait 2+2=4</think>\nThe answer is 42.") == 42
    assert parse_int_answer("no numbers here") is None


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_damage_e1_e2_and_diagnostic_table(tq):
    # Level S: E1 blind rule repairs it and diagnostic table sees outlier row_max_over_med
    dmg_s, meta_s = make_damage(tq, "S", seed=0)
    mod_s = module_name(meta_s["layer"], "down_proj")
    W_clean = tq.read_weight(mod_s)
    with tq.replace_weights(dmg_s):
        tbl = layer_diagnostic_table(tq)
        assert len(tbl) == tq.spec.n_layers
        assert tbl[meta_s["layer"]]["rows_gt_3x_med"] >= 4
        rep_e1 = run_e1_blind_rule(tq)
        assert mod_s in rep_e1
        assert np.allclose(rep_e1[mod_s][meta_s["row0"]:meta_s["row0"] + meta_s["n_rows"]], 0.0)
    np.testing.assert_array_equal(tq.read_weight(mod_s), W_clean)

    # Level H1: negated layer invisible to row-norm rule; E2 scripted search finds exact inverse
    dmg_h1, meta_h1 = make_damage(tq, "H1", seed=1)
    ids = tq.tokenizer.encode("def f(x): return x + 1")
    clean_lp = tq.logprobs(ids, [len(ids) - 1])

    def neg_l2_score():
        return -float(np.linalg.norm(tq.logprobs(ids, [len(ids) - 1]) - clean_lp))

    with tq.replace_weights(dmg_h1):
        assert run_e1_blind_rule(tq) == {}  # invisible to statistical rule!
        rep_e2 = run_e2_scripted_search(tq, "H1", neg_l2_score, max_passes=10, seed=0)
        assert module_name(meta_h1["layer"], "down_proj") in rep_e2
        with tq.replace_weights(rep_e2):
            assert neg_l2_score() > -1e-5


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_self_edit_session_enforces_isolation_b1_rollback_and_b2_repair(tq):
    dmg_h1, meta_h1 = make_damage(tq, "H1", seed=2)
    L_bad = meta_h1["layer"]
    mod_bad = module_name(L_bad, "down_proj")
    W_clean = tq.read_weight(mod_bad)
    ids = tq.tokenizer.encode("def g(x): return x * 3")
    clean_lp = tq.logprobs(ids, [len(ids) - 1])

    def practice_score(rb):
        # Multiple forward calls inside one practice evaluation should charge exactly 1 pass per `test` (0 for baseline)
        s = 0.0
        for _ in range(3):
            s -= float(np.linalg.norm(rb.logprobs(ids, [len(ids) - 1]) - clean_lp))
        return s / 3.0

    # 1. B1 refuses submit without test, reverts bad edit, accepts verified H1 repair
    script_b1 = [
        # Try a bad edit -> test should REVERT it
        ("python", f"stage_replace({{{mod_bad!r}: be.read_weight({mod_bad!r}) * 5.0}})"),
        ("action", "test"),
        # Stage exact H1 inverse -> try submit BEFORE test (must be refused!) -> test -> submit!
        ("python", f"stage_replace({{{mod_bad!r}: -be.read_weight({mod_bad!r})}})"),
        ("action", "submit"),
        ("action", "test"),
        ("action", "submit"),
    ]
    idx = {"i": 0}

    def turn_fn(_tr):
        item = script_b1[idx["i"]]
        idx["i"] += 1
        return item

    out = run_self_edit_session(tq, dmg_h1, "B1", practice_score, turn_fn, max_passes=10, max_turns=10)
    assert out.submitted and not out.withdrawn
    assert out.passes_used == 2
    assert "REVERTED" in out.transcript[2]["output"]
    assert "SUBMIT REFUSED" in out.transcript[4]["output"]
    assert mod_bad in out.staged_replace
    np.testing.assert_allclose(out.staged_replace[mod_bad], W_clean, atol=1e-5)
    # Original backend untouched!
    np.testing.assert_array_equal(tq.read_weight(mod_bad), W_clean)

    # 2. B2 `tables()` dispatches server-side via /diagnostic_table (1 pass, no unembed transfer)
    #    and stage_edit rejects non-EditSet dicts with a clear TypeError instead of crashing evaluation
    b2_iter = iter([
        ("python", "t = tables(); print(len(t), round(t[0]['logit_lens_nll'], 3))"),
        ("python", f"stage_edit({{{mod_bad!r}: be.read_weight({mod_bad!r})}})"),
        ("action", "withdraw"),
    ])
    out_b2 = run_self_edit_session(tq, dmg_h1, "B2", practice_score, lambda _tr: next(b2_iter), max_passes=5, max_turns=5)
    assert out_b2.withdrawn and out_b2.passes_used == 1
    assert str(tq.spec.n_layers) in out_b2.transcript[1]["output"]
    assert "TypeError" in out_b2.transcript[2]["output"] and "EditSet" in out_b2.transcript[2]["output"]

    # 3. Recovery metrics
    m = recovery_metrics(0.80, 0.20, 0.75, 1.40, 1.60, 1.41, submitted=True)
    assert m["repaired"] and not m["harmed"] and abs(m["r"] - (0.55 / 0.60)) < 1e-6
    assert recovery_metrics(0.80, 0.20, 0.10, 1.40, 1.60, 1.70, submitted=True)["harmed"]
