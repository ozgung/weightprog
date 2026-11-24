"""Real-model checks of the Qwen3.5 backend (see docs/real-model-validation.md). One process holds the model at a time:

    python scripts/validate_qwen.py mlx   --model-dir M --out mlx.npz       # capture, prediction, restore, speed, memory
    python scripts/validate_qwen.py torch --model-dir M --out torch.npz     # transformers reference on CPU, bf16
    python scripts/validate_qwen.py compare mlx.npz torch.npz
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

CHATS = [
    "What is 17 * 23? Answer with the number only.",
    "Write a Python function that returns the n-th Fibonacci number. Code only.",
    "Türkiye'nin başkenti neresidir? Tek kelimeyle cevap ver.",
]


def prompts(model_dir, long_tokens: int = 1200):
    from weightprog.backends.base import Tokenizer
    from weightprog.evaluate import reference_texts
    from weightprog.prompts import render_chat

    tok = Tokenizer(model_dir)
    out = [tok.encode(render_chat([{"role": "user", "content": c}], model_dir)) for c in CHATS]
    text = "\n\n".join(reference_texts("eval"))
    out.append(tok.encode(text)[:long_tokens])
    return tok, out


def run_mlx(a):
    import mlx.core as mx

    from weightprog import probe
    from weightprog.backends import get_backend
    from weightprog.construct import gate_direction_edit, predict_logit_shift
    from weightprog.edits import EditSet, realised_fraction
    from weightprog.names import module_name

    t0 = time.time()
    be = get_backend("mlx", a.model_dir)
    tok, ps = prompts(a.model_dir)
    rep = {"load_s": time.time() - t0, "dtype": be.dtype, "active_gb": mx.get_active_memory() / 1e9, "n_tokens": [len(p) for p in ps]}
    save = {}
    last = be.spec.n_layers - 1
    rep["capture_vs_native"] = []
    for j, ids in enumerate(ps):
        pos = list(range(len(ids)))
        lp = be.logprobs(ids, pos)
        save[f"ids{j}"], save[f"lp{j}"] = np.array(ids), lp.astype(np.float32)
        cl = be.capture(ids, pos, what={"logits"})["logits"].astype(np.float64)
        cl -= cl.max(-1, keepdims=True)
        cl -= np.log(np.exp(cl).sum(-1, keepdims=True))
        tgt = np.array(ids[1:])
        r = np.arange(len(tgt))
        d = np.abs(cl[r, tgt] - lp[r, tgt])
        rep["capture_vs_native"].append({"target_max": float(d.max()), "target_median": float(np.median(d)),
                                         "top1_agree": float((cl.argmax(-1) == lp.argmax(-1)).mean()), "row_max": float(np.abs(cl - lp).max())})
    # chunked cached prefill (the generation path) against the one-pass capture, on a prompt longer than two chunks
    from weightprog.evaluate import reference_texts
    long = (tok.encode("\n\n".join(reference_texts("fit") + reference_texts("eval"))) * 8)[:5000]
    pos = list(range(len(long) - 64, len(long) - 1))
    nat = be.logprobs(long, pos)
    cl = be.capture(long, pos, what={"logits"})["logits"].astype(np.float64)
    cl -= cl.max(-1, keepdims=True)
    cl -= np.log(np.exp(cl).sum(-1, keepdims=True))
    tgt = np.array(long)[np.array(pos) + 1]
    d = np.abs(cl - nat)
    rep["long_prompt"] = {"tokens": len(long), "target_max": float(d[np.arange(len(pos)), tgt].max()), "row_max": float(d.max()),
                          "top1_agree": float((cl.argmax(-1) == nat.argmax(-1)).mean())}
    # exact tail prediction of a last-layer down_proj edit against the measured raw logits
    ids = ps[1]
    pos = [len(ids) - 1, len(ids) - 2, len(ids) - 3]
    st = probe.collect_tail(be, [(ids, pos)], last)
    rng = np.random.default_rng(0)
    gate = st.act[0] / (st.act[0] @ st.act[0])
    dirn = rng.standard_normal(be.spec.hidden)
    h = st.final_hidden()[0]
    e = gate_direction_edit(last, gate[None], dirn[None], alpha=0.1 * np.linalg.norm(h) / np.linalg.norm(dirn))
    c0 = be.capture(ids, pos, what={"logits"})["logits"]
    top = np.argsort(-c0[0])[:20].tolist()
    pred = predict_logit_shift(st, e, top)
    W0 = be.read_weight(module_name(last, "down_proj"))
    base = be.logprobs(ids, [len(ids) - 1])
    with be.edits(EditSet([e])):
        c1 = be.capture(ids, pos, what={"logits"})["logits"]
        native = be.logprobs(ids, [len(ids) - 1])
    meas = (c1 - c0)[:, top]
    rep["tail_prediction"] = {"shift_max": float(np.abs(meas).max()), "err_max": float(np.abs(pred - meas).max()),
                              "err_median": float(np.median(np.abs(pred - meas)))}
    rep["edit_moves_native"] = float(np.abs(native - base).max())
    rep["realised_fraction"] = realised_fraction(EditSet([e]), be.read_weight)
    rep["restored_weight_bitwise"] = bool(np.array_equal(W0, be.read_weight(module_name(last, "down_proj"))))
    rep["restored_logprobs_bitwise"] = bool(np.array_equal(base, be.logprobs(ids, [len(ids) - 1])))
    from weightprog.evaluate import stop_ids

    rep["generation"] = []
    for ids in ps[:3]:
        t = time.time()
        g = be.generate(ids, 64, stop_ids=stop_ids(tok))[0]
        dt = time.time() - t
        full = list(ids) + g.tokens
        greedy = be.logprobs(full, list(range(len(ids) - 1, len(full) - 1))).argmax(-1).tolist()
        rep["generation"].append({"text": tok.decode(g.tokens), "tokens": len(g.tokens), "closed": g.closed, "seconds": dt,
                                  "cached_equals_full": int(sum(x == y for x, y in zip(greedy, g.tokens)))})
    rep["peak_gb"] = mx.get_peak_memory() / 1e9
    np.savez(a.out, **save)
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, indent=1, ensure_ascii=False))


def run_torch(a):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    from weightprog.prompts import render_chat

    tok, ps = prompts(a.model_dir)
    hf = AutoTokenizer.from_pretrained(a.model_dir)
    same = [hf.apply_chat_template([{"role": "user", "content": c}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            == render_chat([{"role": "user", "content": c}], a.model_dir) for c in CHATS]
    print("chat template equals transformers:", same, flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model_dir, dtype=torch.bfloat16).eval()
    save = {"template_same": np.array(same)}
    for j, ids in enumerate(ps):
        t = time.time()
        with torch.no_grad():
            lg = model(input_ids=torch.tensor([ids])).logits[0].float()
        save[f"ids{j}"], save[f"lp{j}"] = np.array(ids), torch.log_softmax(lg, -1).numpy().astype(np.float32)
        print(j, len(ids), round(time.time() - t, 1), "s", flush=True)
    np.savez(a.out, **save)


def run_compare(a):
    m, t = np.load(a.files[0]), np.load(a.files[1])
    for j in range(len(CHATS) + 1):
        ids = m[f"ids{j}"]
        assert np.array_equal(ids, t[f"ids{j}"])
        x, y = m[f"lp{j}"], t[f"lp{j}"]
        r = np.arange(len(ids) - 1)
        d = np.abs(x[r, ids[1:]] - y[r, ids[1:]])
        kl = (np.exp(y) * (y - x)).sum(-1)
        print(json.dumps({"prompt": j, "tokens": len(ids), "target_absdiff_median": float(np.median(d)), "p99": float(np.percentile(d, 99)),
                          "max": float(d.max()), "top1_agree": float((x.argmax(-1) == y.argmax(-1)).mean()), "kl_mean": float(kl.mean()),
                          "nll_mlx": float(-x[r, ids[1:]].mean()), "nll_torch": float(-y[r, ids[1:]].mean())}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(required=True)
    for n, f in (("mlx", run_mlx), ("torch", run_torch)):
        s = sp.add_parser(n)
        s.add_argument("--model-dir", required=True)
        s.add_argument("--out", required=True)
        s.set_defaults(fn=f)
    s = sp.add_parser("compare")
    s.add_argument("files", nargs=2)
    s.set_defaults(fn=run_compare)
    a = p.parse_args()
    a.fn(a)
