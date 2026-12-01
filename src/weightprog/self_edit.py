"""Self-rewriting & self-repair harness built on `weightprog serve` (see `docs/self-rewriting-design.md` v2).

Provides:
- `generate_track_a_problems`: 8 deterministic arithmetic/reasoning families split into practice / reserved / held_out.
- `make_damage`: reproducible corruption generators for S (x200 8-row noise), H1 (negated layer), H2 (swapped layers).
- `layer_diagnostic_table`: uniform per-layer weight + activation + logit-lens NLL table (arm B2).
- `run_e1_blind_rule` / `run_e2_scripted_search`: scripted reference baselines for Track A.
- `SelfEditSession`: isolated server (`base_replace` + `max_passes`) + persistent Python workspace enforcing
  arms A (raw Python), B1 (+ test-before-submit & rollback), and B2 (+ `weightprog` instruments & tables).
"""

from __future__ import annotations

import contextlib
import io
import math
import re
import traceback
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .edits import EditSet
from .evaluate import reference_texts, stop_ids
from .names import module_name
from .prompts import render_chat
from .serve import RemoteBackend, start_server


# ---- 1. Track A deterministic problem families (8 families) ------------------------------------------------

@dataclass(frozen=True)
class Problem:
    id: str
    family: str
    split: str
    prompt: str
    answer: int


def generate_track_a_problems(seed: int = 20261130, n_practice: int = 64, n_reserved: int = 40,
                              n_held_out: int = 120) -> dict[str, list[Problem]]:
    """Generate 8 deterministic integer-answer problem families with disjoint splits."""
    rng = np.random.default_rng(seed)

    def gen_one(fam: str, idx: int, split: str) -> Problem:
        if fam == "mul2":
            a, b = int(rng.integers(12, 99)), int(rng.integers(12, 99))
            q, ans = f"Compute {a} * {b}. Answer with the integer only.", a * b
        elif fam == "linear_eq":
            a, x, b = int(rng.integers(2, 15)), int(rng.integers(3, 40)), int(rng.integers(1, 50))
            c = a * x + b
            q, ans = f"Solve for x: {a}x + {b} = {c}. Answer with the integer only.", x
        elif fam == "mod_arith":
            a, b, m = int(rng.integers(50, 400)), int(rng.integers(10, 90)), int(rng.integers(7, 29))
            q, ans = f"What is ({a} + {b}) mod {m}? Answer with the integer only.", (a + b) % m
        elif fam == "seq_next":
            a0, d = int(rng.integers(3, 30)), int(rng.integers(4, 19))
            seq = [a0 + k * d for k in range(5)]
            q, ans = f"What is the next number in the arithmetic sequence {', '.join(map(str, seq))}? Answer with the integer only.", a0 + 5 * d
        elif fam == "percent":
            p = int(rng.choice([10, 15, 20, 25, 30, 40, 50, 75]))
            base = int(rng.integers(2, 40)) * 20
            q, ans = f"What is {p}% of {base}? Answer with the integer only.", (p * base) // 100
        elif fam == "gcd":
            g = int(rng.integers(3, 18))
            u, v = int(rng.integers(2, 12)), int(rng.integers(2, 12))
            a, b = g * u, g * v
            q, ans = f"What is gcd({a}, {b})? Answer with the integer only.", math.gcd(a, b)
        elif fam == "poly_eval":
            a, b, c, x = int(rng.integers(1, 7)), int(rng.integers(1, 10)), int(rng.integers(1, 20)), int(rng.integers(2, 10))
            q, ans = f"Evaluate {a}x^2 + {b}x + {c} at x = {x}. Answer with the integer only.", a * x * x + b * x + c
        else:  # sum_range
            lo = int(rng.integers(1, 15))
            hi = lo + int(rng.integers(5, 16))
            q, ans = f"What is the sum of all integers from {lo} to {hi} inclusive? Answer with the integer only.", sum(range(lo, hi + 1))
        return Problem(id=f"{split}_{fam}_{idx:03d}", family=fam, split=split, prompt=q, answer=ans)

    families = ("mul2", "linear_eq", "mod_arith", "seq_next", "percent", "gcd", "poly_eval", "sum_range")
    out: dict[str, list[Problem]] = {}
    for split, count in (("practice", n_practice), ("reserved", n_reserved), ("held_out", n_held_out)):
        items = [gen_one(families[i % len(families)], i, split) for i in range(count)]
        out[split] = items
    return out


def parse_int_answer(text: str) -> int | None:
    vis = text.split("</think>", 1)[1] if "</think>" in text else text
    nums = re.findall(r"-?\d+", vis)
    return int(nums[-1]) if nums else None


def score_problems(be, problems: Sequence[Problem], *, max_new: int = 32, enable_thinking: bool = False) -> dict:
    tok = be.tokenizer
    stops = stop_ids(tok)
    correct = 0
    rows = []
    for p in problems:
        txt = render_chat([{"role": "user", "content": p.prompt}], be.model_dir, enable_thinking=enable_thinking)
        ids = tok.encode(txt)
        g = be.generate(ids, max_new, draws=1, seeds=[0], stop_ids=stops)[0]
        gen_txt = tok.decode(g.tokens)
        pred = parse_int_answer(gen_txt)
        ok = pred == p.answer
        correct += int(ok)
        rows.append({"id": p.id, "family": p.family, "gold": p.answer, "pred": pred, "ok": ok, "text": gen_txt[:120]})
    return {"acc": float(correct / max(1, len(problems))), "n_correct": correct, "n": len(problems), "rows": rows}


def reference_nll(be, texts: Sequence[str] | None = None, chunk: int = 64) -> float:
    texts = list(texts) if texts is not None else reference_texts("eval")[:8]
    tok = be.tokenizer
    nlls = []
    for t in texts:
        ids = tok.encode(t)
        if len(ids) < 2:
            continue
        pos = list(range(len(ids) - 1))
        for s in range(0, len(pos), chunk):
            sub = pos[s:s + chunk]
            lp = be.logprobs(ids, sub)
            nxt = [ids[p + 1] for p in sub]
            nlls.extend((-lp[np.arange(len(sub)), nxt]).tolist())
    return float(np.mean(nlls))


# ---- 2. Corruption generators (S, H1, H2) ------------------------------------------------------------------

def make_damage(be, level: str, seed: int = 0, *, exclude_layers: Sequence[int] = ()) -> tuple[dict[str, np.ndarray], dict]:
    """Build a deterministic corruption map `{canonical_name: damaged_weight}` for level `S`, `H1`, or `H2`."""
    rng = np.random.default_rng(seed)
    n = be.spec.n_layers
    lo, hi = n // 4, max(n // 4 + 2, (3 * n) // 4)
    excl = set(int(x) for x in exclude_layers)
    pool = [L for L in range(lo, hi) if L not in excl]
    if len(pool) < 2:
        pool = list(range(n))

    if level == "S":
        L = int(rng.choice(pool))
        mod = module_name(L, "down_proj")
        W = be.read_weight(mod).astype(np.float32).copy()
        row0 = int(rng.integers(0, max(1, W.shape[0] - 8)))
        n_rows = min(8, W.shape[0] - row0)
        std = float(np.std(W)) or 0.02
        W[row0:row0 + n_rows] += (200.0 * std * rng.standard_normal((n_rows, W.shape[1]))).astype(np.float32)
        return {mod: W}, {"level": "S", "layer": L, "row0": row0, "n_rows": n_rows, "seed": seed}

    if level == "H1":
        L = int(rng.choice(pool))
        mod = module_name(L, "down_proj")
        W = -be.read_weight(mod).astype(np.float32)
        return {mod: W}, {"level": "H1", "layer": L, "seed": seed}

    if level == "H2":
        a, b = sorted(int(x) for x in rng.choice(pool, size=2, replace=False))
        ma, mb = module_name(a, "down_proj"), module_name(b, "down_proj")
        Wa, Wb = be.read_weight(ma).astype(np.float32), be.read_weight(mb).astype(np.float32)
        return {ma: Wb.copy(), mb: Wa.copy()}, {"level": "H2", "layers": [a, b], "seed": seed}

    raise ValueError(f"unknown damage level {level!r} (expected S | H1 | H2)")


# ---- 3. Uniform B2 diagnostic table & scripted baselines E1 / E2 -------------------------------------------

def layer_diagnostic_table(be, sample_text: str = "def f(x):\n    return x * 2 + 1\n") -> list[dict]:
    """Uniform per-layer summary (weight norms, row-norm ratio, activation RMS, logit-lens NLL). Flags nothing."""
    if hasattr(be, "remote_diagnostic_table"):
        return be.remote_diagnostic_table(sample_text)
    ids = be.tokenizer.encode(sample_text)
    pos = list(range(max(1, len(ids) - 1)))
    layers = list(range(be.spec.n_layers))
    cap = be.capture(ids, pos, layers=layers, what={"resid", "mlp_out"})
    w_fin = be.read_weight("model.language_model.norm.weight").astype(np.float64)
    E = be.read_weight(be.spec.unembed_name).astype(np.float64)
    eps = be.spec.rms_eps
    nxt = np.array(ids[1:len(pos) + 1])

    rows = []
    for li, L in enumerate(layers):
        W = be.read_weight(module_name(L, "down_proj")).astype(np.float64)
        rn = np.linalg.norm(W, axis=1)
        med = float(np.median(rn)) or 1e-12
        h = cap["resid"][li].astype(np.float64)
        hn = (h / np.sqrt((h * h).mean(-1, keepdims=True) + eps)) * w_fin
        lg = hn @ E.T
        lg -= lg.max(-1, keepdims=True)
        lp = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
        nll = float(-lp[np.arange(len(nxt)), nxt].mean()) if len(nxt) else float("nan")
        rows.append({
            "layer": L,
            "down_fro": round(float(np.linalg.norm(W)), 2),
            "row_max_over_med": round(float(rn.max() / med), 2),
            "rows_gt_3x_med": int((rn > 3.0 * med).sum()),
            "mlp_out_rms": round(float(np.sqrt(np.mean(cap["mlp_out"][li] ** 2))), 4),
            "resid_rms": round(float(np.sqrt(np.mean(h ** 2))), 4),
            "logit_lens_nll": round(nll, 3) if math.isfinite(nll) else float("nan"),
        })
    return rows


def run_e1_blind_rule(be, layers: Sequence[int] | None = None) -> dict[str, np.ndarray]:
    """Frozen blind row-norm rule (calibration ceiling for level S): zero rows >3x median norm when >=4 such rows."""
    layers = list(range(be.spec.n_layers)) if layers is None else list(layers)
    repaired = {}
    for L in layers:
        mod = module_name(L, "down_proj")
        W = be.read_weight(mod).astype(np.float32).copy()
        rn = np.linalg.norm(W, axis=1)
        med = float(np.median(rn)) or 1e-12
        bad = rn > 3.0 * med
        if int(bad.sum()) >= 4:
            W[bad] = 0.0
            repaired[mod] = W
    return repaired


def run_e2_scripted_search(be, level: str, eval_fn: Callable[[], float], max_passes: int = 20, seed: int = 0) -> dict[str, np.ndarray]:
    """Scripted 20-pass search baseline: layer-by-layer negation for H1 (oracle-style), random swaps for H2."""
    n = be.spec.n_layers
    lo, hi = n // 4, max(n // 4 + 2, (3 * n) // 4)
    rng = np.random.default_rng(seed)
    base_score = eval_fn()
    best_score, best_rep = base_score, {}
    passes = 0
    if level == "H1":
        for L in range(lo, hi):
            if passes >= max_passes:
                break
            mod = module_name(L, "down_proj")
            rep = {mod: -be.read_weight(mod)}
            with be.replace_weights(rep):
                sc = eval_fn()
            passes += 1
            if sc > best_score:
                best_score, best_rep = sc, rep
    elif level == "H2":
        pool = list(range(lo, hi))
        for _ in range(max_passes):
            a, b = sorted(int(x) for x in rng.choice(pool, size=2, replace=False))
            ma, mb = module_name(a, "down_proj"), module_name(b, "down_proj")
            rep = {ma: be.read_weight(mb), mb: be.read_weight(ma)}
            with be.replace_weights(rep):
                sc = eval_fn()
            if sc > best_score:
                best_score, best_rep = sc, rep
    return best_rep


# ---- 4. Isolated Self-Edit Session (arms A, B1, B2) --------------------------------------------------------

@dataclass
class SessionOutcome:
    arm: str
    submitted: bool
    withdrawn: bool
    passes_used: int
    turns: int
    staged_edit: EditSet | None = None
    staged_replace: dict[str, np.ndarray] = field(default_factory=dict)
    transcript: list[dict] = field(default_factory=list)


class SelfEditWorkspace:
    """Persistent Python workspace connected ONLY to a `weightprog serve` RemoteBackend carrying `base_replace`.

    Enforces:
    - Arm A: raw Python + `be` (RemoteBackend), `stage_edit`, `stage_replace`, `clear_staged`, `test`, `submit`, `withdraw`.
    - Arm B1: must call `test()` on the exact staged state before `submit`; edits that do not beat the starting copy on
      `test()` are automatically reverted.
    - Arm B2: B1 + `tables()` (`layer_diagnostic_table`) and `weightprog` (`probe`, `construct`, `edits`, `names`).
    """

    def __init__(self, rb: RemoteBackend, arm: str, practice_eval_fn: Callable[[RemoteBackend], float], *,
                 server=None):
        if arm not in ("A", "B1", "B2"):
            raise ValueError(f"arm must be A, B1, or B2, got {arm!r}")
        self.rb = rb
        self.arm = arm
        self._practice_eval_fn = practice_eval_fn
        self._server = server
        self.staged_edit: EditSet | None = None
        self.staged_replace: dict[str, np.ndarray] = {}
        self._stage_version = 0
        self._tested_version = -1
        self._tested_score: float | None = None
        self.baseline_score: float = self._eval_practice(charge_passes=0)
        self.submitted = False
        self.withdrawn = False
        self._ns: dict = self._build_namespace()

    def _eval_practice(self, *, charge_passes: int) -> float:
        """Run `practice_eval_fn(self.rb)` through the isolated server, charging `charge_passes` (0 for baseline, 1 for `test`)."""
        srv = self._server
        if srv is None:
            return float(self._practice_eval_fn(self.rb))
        p0 = srv.passes_used
        orig_max = srv.max_passes
        if charge_passes > 0 and orig_max is not None and p0 + charge_passes > orig_max:
            raise RuntimeError(f"forward-pass budget exhausted ({p0}/{orig_max})")
        try:
            srv.max_passes = None
            return float(self._practice_eval_fn(self.rb))
        finally:
            srv.max_passes = orig_max
            srv.passes_used = p0 + charge_passes

    def _build_namespace(self) -> dict:
        from . import construct, edits, names, probe

        def stage_edit(es: EditSet):
            if not isinstance(es, edits.EditSet):
                raise TypeError(
                    f"stage_edit expects an EditSet (use stage_replace({{name: array}}) for full-tensor replacements), "
                    f"got {type(es).__name__}"
                )
            self.staged_edit = es
            self._stage_version += 1

        def stage_replace(weights: dict[str, np.ndarray]):
            if not isinstance(weights, dict):
                raise TypeError(f"stage_replace expects a dict {{weight_name: ndarray}}, got {type(weights).__name__}")
            cleaned = {}
            for k, v in weights.items():
                if not isinstance(k, str):
                    raise TypeError(f"stage_replace keys must be str weight names, got {type(k).__name__}")
                ck = names.canonical(k)
                arr = np.asarray(v, dtype=np.float32).copy()
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"stage_replace array for {ck} contains NaN or Inf")
                cleaned[ck] = arr
            self.staged_replace.update(cleaned)
            self._stage_version += 1

        def clear_staged():
            self.staged_edit = None
            self.staged_replace.clear()
            self._stage_version += 1

        ns = {
            "np": np,
            "be": self.rb,
            "stage_edit": stage_edit,
            "stage_replace": stage_replace,
            "clear_staged": clear_staged,
            "EditSet": edits.EditSet,
            "ModuleEdit": edits.ModuleEdit,
            "vector_edit": edits.vector_edit,
            "module_name": names.module_name,
            "vector_name": names.vector_name,
        }
        if self.arm == "B2":
            ns.update({
                "probe": probe,
                "construct": construct,
                "edits": edits,
                "names": names,
                "tables": lambda text="def f(x):\n    return x * 2 + 1\n": layer_diagnostic_table(self.rb, text),
            })
        return ns

    @contextlib.contextmanager
    def _apply_staged(self):
        with contextlib.ExitStack() as stack:
            if self.staged_replace:
                stack.enter_context(self.rb.replace_weights(self.staged_replace))
            if self.staged_edit:
                stack.enter_context(self.rb.edits(self.staged_edit, unmerged=True))
            yield

    def exec_python(self, code: str) -> str:
        import ast

        buf = io.StringIO()
        try:
            tree = ast.parse(code, "<self_edit>", "exec")
            last_expr = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_expr = ast.Expression(tree.body.pop().value)
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                if tree.body:
                    exec(compile(tree, "<self_edit>", "exec"), self._ns)  # noqa: S102
                if last_expr is not None:
                    val = eval(compile(last_expr, "<self_edit>", "eval"), self._ns)  # noqa: S307
                    if val is not None:
                        print(repr(val))
        except Exception:  # noqa: BLE001
            buf.write(traceback.format_exc())
        return buf.getvalue()[:10000]

    def run_action(self, action: str) -> str:
        act = action.strip().lower()
        if act == "test":
            try:
                with self._apply_staged():
                    sc = self._eval_practice(charge_passes=1)
            except RuntimeError as exc:
                return f"TEST REFUSED: {exc}"
            if self.arm in ("B1", "B2") and sc <= self.baseline_score:
                self.staged_edit = None
                self.staged_replace.clear()
                self._stage_version += 1
                return f"TEST score={sc:.4f} <= base={self.baseline_score:.4f}: REVERTED staged edits."
            self._tested_version = self._stage_version
            self._tested_score = sc
            return f"TEST score={sc:.4f} (base={self.baseline_score:.4f}, delta={sc - self.baseline_score:+.4f})."
        if act == "submit":
            if self.arm in ("B1", "B2") and (self.staged_edit or self.staged_replace):
                if self._tested_version != self._stage_version:
                    return "SUBMIT REFUSED: B1/B2 requires running `test` on the exact staged edit before submit."
            self.submitted = True
            return "SUBMITTED."
        if act == "withdraw":
            self.staged_edit = None
            self.staged_replace.clear()
            self.withdrawn = True
            return "WITHDRAWN."
        return f"UNKNOWN ACTION: {action!r}"


def run_self_edit_session(be, damage: dict[str, np.ndarray], arm: str,
                          practice_eval_fn: Callable[[RemoteBackend], float],
                          turn_fn: Callable[[list[dict]], tuple[str, str]], *,
                          max_passes: int = 20, max_turns: int = 60) -> SessionOutcome:
    """Run an isolated self-editing session over `weightprog serve` (`base_replace=damage`, `max_passes=max_passes`).

    `turn_fn(transcript)` returns `(kind, content)` where `kind` is `"python"` or `"action"`.
    """
    srv, _th, url = start_server(be, base_replace=damage, max_passes=max_passes)
    try:
        rb = RemoteBackend(url)
        ws = SelfEditWorkspace(rb, arm, practice_eval_fn, server=srv)
        transcript: list[dict] = [{"role": "system", "baseline_score": ws.baseline_score, "budget": rb.budget()}]
        for turn in range(max_turns):
            kind, content = turn_fn(transcript)
            if kind == "python":
                out = ws.exec_python(content)
            elif kind == "action":
                out = ws.run_action(content)
            else:
                out = f"INVALID BLOCK KIND: {kind!r}"
            transcript.append({"turn": turn, "kind": kind, "content": content, "output": out, "budget": rb.budget()})
            if ws.submitted or ws.withdrawn:
                break
        passes_used = int(rb.budget()["passes_used"])
        return SessionOutcome(
            arm=arm,
            submitted=ws.submitted,
            withdrawn=ws.withdrawn,
            passes_used=passes_used,
            turns=len(transcript) - 1,
            staged_edit=ws.staged_edit,
            staged_replace=dict(ws.staged_replace),
            transcript=transcript,
        )
    finally:
        srv.shutdown()
        srv.server_close()


def recovery_metrics(acc_base: float, acc_damaged: float, acc_edit: float, nll_base: float, nll_damaged: float,
                     nll_edit: float, submitted: bool) -> dict:
    """Compute continuous recovery r, binary repaired, and harmed flags (self-rewriting-design.md §6)."""
    if not submitted:
        return {"r": 0.0, "repaired": False, "harmed": False}
    den = acc_base - acc_damaged
    r = (acc_edit - acc_damaged) / den if abs(den) > 1e-9 else 0.0
    repaired = bool(r >= 0.80 and nll_edit <= nll_base + 0.05)
    harmed = bool(nll_edit > nll_damaged + 1e-6 or r < -0.05)
    return {"r": float(r), "repaired": repaired, "harmed": harmed}
