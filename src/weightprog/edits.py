"""Low-rank module edits W' = W + B @ A: the unit you build, evaluate and export.

    from weightprog.edits import EditSet, ModuleEdit
    es = EditSet.load_dir("run/edit")             # *.npz with keys module, B, A, meta (the original kernel's format)
    es.validate(spec, weights)                      # allowed module, shapes, rank <= 128, finite, no whole-tensor rescale
    es.norms(weights)                               # per module: rank, ||BA||_F, ||W||_F, relative change
    es.save_dir("out/edit"); es.snapshot()          # {file name: sha256}: record which edit a result belongs to
    export_peft(es, "adapter_dir", spec)            # adapter_config.json + adapter_model.safetensors, delta == B @ A

`weights` is anything with `get(name) -> np.ndarray` and `shape(name)` (a SafetensorsReader, a backend's
read_weight wrapped by `WeightSource`, or a dict).
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .names import EDITABLE_RE, VECTOR_PARAM_RE, ModelSpec, canonical, file_stem

MAX_RANK = 512
RESCALE_TOL = 1e-4


class EditError(ValueError):
    pass


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def compress_factors(B: np.ndarray, A: np.ndarray, max_rank: int | None = None,
                     rtol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Compress low-rank factors (B [out, r], A [r, in]) via thin QR + core SVD so redundant directions drop out
    losslessly and optional `max_rank` gives the exact Frobenius-optimal rank truncation."""
    B64 = np.asarray(B, dtype=np.float64)
    A64 = np.asarray(A, dtype=np.float64)
    Qb, Rb = np.linalg.qr(B64, mode="reduced")
    Qa, Ra = np.linalg.qr(A64.T, mode="reduced")
    U, s, Vt = np.linalg.svd(Rb @ Ra.T, full_matrices=False)
    if len(s) == 0 or s[0] == 0.0:
        return np.zeros((B64.shape[0], 1), dtype=np.float32), np.zeros((1, A64.shape[1]), dtype=np.float32)
    keep = s > (rtol * s[0])
    k = max(1, int(np.sum(keep)))
    if max_rank is not None:
        k = min(k, int(max_rank))
    sq = np.sqrt(s[:k])
    B_new = (Qb @ (U[:, :k] * sq[None, :])).astype(np.float32)
    A_new = ((Vt[:k, :] * sq[:, None]) @ Qa.T).astype(np.float32)
    return B_new, A_new


@dataclass
class ModuleEdit:
    module: str
    B: np.ndarray  # [out, r] for 2D linear projections, or [d] for 1D parameter edits (`ModuleEdit.vector`)
    A: np.ndarray  # [r, in] for 2D linear projections, or [1] (scale factor) for 1D parameter edits
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.module = canonical(self.module)
        self.B = np.asarray(self.B, dtype=np.float32)
        self.A = np.asarray(self.A, dtype=np.float32)

    @classmethod
    def vector(cls, module: str, delta: np.ndarray, meta: dict | None = None) -> "ModuleEdit":
        """Create an additive 1D parameter edit `p' = p + delta` (e.g. `linear_attn.dt_bias`, `A_log`, norms,
        `layer_scalar`). Stored in the same `.npz` format (`B = delta [d]`, `A = [1.0]`) so `EditSet`,
        `matched_control`, `realised_fraction`, and `weightprog serve` handle it transparently."""
        d = np.asarray(delta, dtype=np.float32).reshape(-1)
        m = dict(meta or {})
        m.setdefault("construct", "vector")
        return cls(module, d, np.ones((1,), dtype=np.float32), m)

    @property
    def is_vector(self) -> bool:
        return self.B.ndim == 1

    @property
    def rank(self) -> int:
        if self.is_vector:
            return 1
        return int(self.B.shape[1]) if self.B.ndim == 2 else -1

    @property
    def shape(self) -> tuple[int, ...]:
        if self.is_vector:
            return (int(self.B.shape[0]),)
        return int(self.B.shape[0]), int(self.A.shape[1])

    def delta(self) -> np.ndarray:
        """Additive delta in float32: `B @ A` [out, in] for 2D linears, or `B * A[0]` [d] for 1D parameters."""
        if self.is_vector:
            return self.B * self.A[0]
        return self.B @ self.A

    def scaled(self, factor: float) -> "ModuleEdit":
        return ModuleEdit(self.module, self.B * np.float32(factor), self.A.copy(), dict(self.meta, scaled_by=factor))

    def compressed(self, max_rank: int | None = None, rtol: float = 1e-6) -> "ModuleEdit":
        """Return an equivalent (or Frobenius-optimal rank-`max_rank`) ModuleEdit with minimal numerical rank."""
        if self.is_vector:
            return ModuleEdit.vector(self.module, self.delta(), dict(self.meta))
        B2, A2 = compress_factors(self.B, self.A, max_rank=max_rank, rtol=rtol)
        return ModuleEdit(self.module, B2, A2, dict(self.meta, rank=int(B2.shape[1]), compressed_from=self.rank))

    def file_name(self) -> str:
        return file_stem(self.module) + ".npz"

    def to_npz_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez(buf, module=np.array(self.module), B=self.B, A=self.A, meta=np.array(json.dumps(self.meta)))
        return buf.getvalue()

    @classmethod
    def from_npz(cls, path: str | Path) -> "ModuleEdit":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        return cls(str(z["module"]), z["B"], z["A"], meta)


def vector_edit(module: str, delta: np.ndarray, note: str = "") -> ModuleEdit:
    """Convenience constructor for 1D parameter edits (`dt_bias`, `A_log`, norms, `layer_scalar`)."""
    return ModuleEdit.vector(module, delta, {"construct": "vector", "note": note})


def check_module(edit: ModuleEdit, spec: ModelSpec | None = None, weights=None, max_rank: int | None = MAX_RANK,
                 refuse_rescale: bool = False) -> dict:
    """Validate one edit (allowed 2D module or 1D parameter, shapes, finite values, optional rank and rescale checks);
    return its norm record (raises EditError)."""
    name = edit.module
    is_vec = edit.is_vector
    if is_vec:
        if not VECTOR_PARAM_RE.match(name):
            raise EditError(f"1D parameter not editable: {name}")
        if spec is not None and not spec.is_editable_vector(name):
            raise EditError(f"1D parameter not in this model: {name}")
        if weights is not None and hasattr(weights, "__contains__") and name not in weights:
            raise EditError(f"parameter not in the checkpoint: {name}")
        if spec is not None:
            want_shape = spec.vector_shape(name)
        elif weights is not None:
            ws = tuple(weights.shape(name))
            want_shape = (1,) if ws == () else ws
        else:
            want_shape = edit.shape
        if edit.B.ndim != 1 or edit.A.ndim != 1 or edit.A.shape != (1,) or edit.B.shape != want_shape:
            raise EditError(f"shapes: need 1D delta {want_shape} and scale (1,), got {edit.B.shape} and {edit.A.shape}")
        if not (np.isfinite(edit.B).all() and np.isfinite(edit.A).all()):
            raise EditError("non-finite values")
        D = edit.delta()
        rec = {"module": name, "rank": 1, "is_vector": True, "delta_fro": float(np.linalg.norm(D))}
        if weights is not None:
            W = np.asarray(weights.get(name), dtype=np.float32).reshape(-1)
            wn = float(np.linalg.norm(W))
            rec.update(weight_fro=wn, rel_change=float(np.linalg.norm(D) / wn) if wn else float("inf"))
        return rec

    if not EDITABLE_RE.match(name):
        raise EditError(f"module not editable: {name}")
    if spec is not None and not spec.is_editable(name):
        raise EditError(f"module not in this model: {name}")
    if weights is not None and hasattr(weights, "__contains__") and name not in weights:
        raise EditError(f"module not in the checkpoint: {name}")
    if spec is not None:
        out, inn = spec.module_shape(name)
    elif weights is not None:
        out, inn = tuple(weights.shape(name))
    else:
        out, inn = edit.shape
    B, A = edit.B, edit.A
    if B.ndim != 2 or A.ndim != 2 or B.shape[0] != out or A.shape[1] != inn or B.shape[1] != A.shape[0]:
        raise EditError(f"shapes: need B [{out}, r] and A [r, {inn}], got {B.shape} and {A.shape}")
    r = B.shape[1]
    if r < 1 or (max_rank is not None and r > max_rank):
        raise EditError(f"rank {r} not in 1..{max_rank}")
    if not (np.isfinite(B).all() and np.isfinite(A).all()):
        raise EditError("non-finite values")
    D = B @ A
    rec = {"module": name, "rank": int(r), "delta_fro": float(np.linalg.norm(D))}
    if weights is not None:
        W = np.asarray(weights.get(name), dtype=np.float32)
        wn = float(np.linalg.norm(W))
        rec.update(weight_fro=wn, rel_change=float(np.linalg.norm(D) / wn) if wn else float("inf"))
        if wn > 0:
            c = float((W * D).sum() / (wn ** 2))
            is_rescale = bool(np.linalg.norm(D - c * W) <= RESCALE_TOL * max(1e-12, float(np.linalg.norm(D))))
            rec["is_rescale"] = is_rescale
            if refuse_rescale and is_rescale:
                raise EditError("refused: the edit is a multiple of the whole tensor (rescale)")
    return rec


class EditSet:
    """An ordered set of module edits, at most one per module (adding again replaces)."""

    def __init__(self, edits: Iterable[ModuleEdit] = ()):
        self._e: dict[str, ModuleEdit] = {}
        for e in edits:
            self.add(e)

    # ---- container ---------------------------------------------------------------------------------------
    def add(self, e: ModuleEdit, replace: bool = False) -> None:
        """Add a module edit. A second edit of the same module raises unless replace=True; to keep both, use
        `merge` (which adds them: B = [B1 B2], A = [A1; A2])."""
        if e.module in self._e and not replace:
            raise EditError(f"{e.module} is already edited: use merge() to add both, or add(..., replace=True)")
        self._e[e.module] = e

    def merge(self, e: ModuleEdit) -> None:
        """Add `e` to this set; if its module is already edited, the two terms are summed."""
        if e.module not in self._e:
            self._e[e.module] = e
            return
        o = self._e[e.module]
        if o.is_vector != e.is_vector:
            raise EditError(f"cannot merge 1D vector edit with 2D matrix edit for {e.module}")
        if o.is_vector:
            self._e[e.module] = ModuleEdit.vector(e.module, o.delta() + e.delta(),
                                                  {"construct": "merged", "parts": [o.meta, e.meta]})
            return
        self._e[e.module] = ModuleEdit(e.module, np.concatenate([o.B, e.B], axis=1), np.concatenate([o.A, e.A], axis=0),
                                       {"construct": "merged", "parts": [o.meta, e.meta]})

    def remove(self, module: str) -> bool:
        return self._e.pop(canonical(module), None) is not None

    def __iter__(self) -> Iterator[ModuleEdit]:
        return iter(sorted(self._e.values(), key=lambda e: e.file_name()))

    def __len__(self) -> int:
        return len(self._e)

    def __bool__(self) -> bool:
        return bool(self._e)

    def __getitem__(self, module: str) -> ModuleEdit:
        return self._e[canonical(module)]

    def __contains__(self, module: str) -> bool:
        return canonical(module) in self._e

    def modules(self) -> list[str]:
        return [e.module for e in self]

    def scaled(self, factor: float) -> "EditSet":
        return EditSet(e.scaled(factor) for e in self)

    # ---- io ----------------------------------------------------------------------------------------------
    @classmethod
    def load_dir(cls, d: str | Path) -> "EditSet":
        d = Path(d)
        if not d.is_dir():
            raise FileNotFoundError(d)
        es = cls()
        for f in sorted(d.glob("*.npz")):
            if f.name.startswith("."):
                continue
            e = ModuleEdit.from_npz(f)
            if e.module in es:
                raise EditError(f"two files edit {e.module}")
            es.add(e)
        return es

    @classmethod
    def load(cls, path: str | Path) -> "EditSet":
        """A run folder (uses its edit/), an edit directory, or a single .npz file."""
        p = Path(path)
        if p.is_file():
            return cls([ModuleEdit.from_npz(p)])
        if (p / "edit").is_dir():
            return cls.load_dir(p / "edit")
        return cls.load_dir(p)

    def save_dir(self, d: str | Path, clear: bool = False) -> list[Path]:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        if clear:
            for f in d.glob("*.npz"):
                f.unlink()
        out = []
        for e in self:
            f = d / e.file_name()
            f.write_bytes(e.to_npz_bytes())
            out.append(f)
        return out

    @staticmethod
    def snapshot(d: str | Path) -> dict[str, str]:
        """{file name: sha256} of the *.npz files in d (pin the exact edit a measurement belongs to)."""
        return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(Path(d).glob("*.npz")) if not f.name.startswith(".")}

    # ---- checks ------------------------------------------------------------------------------------------
    def validate(self, spec: ModelSpec | None = None, weights=None, max_rank: int | None = MAX_RANK,
                 refuse_rescale: bool = False) -> list[dict]:
        return [check_module(e, spec, weights, max_rank, refuse_rescale) for e in self]

    def norms(self, weights=None) -> list[dict]:
        out = []
        for e in self:
            D = e.delta()
            rec = {"module": e.module, "rank": e.rank, "delta_fro": float(np.linalg.norm(D))}
            if weights is not None:
                wn = float(np.linalg.norm(np.asarray(weights.get(e.module), dtype=np.float32)))
                rec.update(weight_fro=wn, rel_change=float(np.linalg.norm(D) / wn) if wn else float("inf"))
            out.append(rec)
        return out

    def summary(self) -> dict:
        return {"modules": self.modules(), "ranks": [e.rank for e in self],
                "delta_fro": [float(np.linalg.norm(e.delta())) for e in self]}


def bf16_round(x: np.ndarray) -> np.ndarray:
    """Round float32 values to bfloat16 (round to nearest, ties to even) and return them as float32."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return r.view(np.float32)


def realised_fraction(edits: "EditSet", read_weight, dtype: str = "bfloat16") -> dict[str, float]:
    """Per module: ||W' - W||_F / ||delta||_F after the edit is cast back to the model's dtype. Small edits on a
    bfloat16 model can be partly rounded away (W' = bf16(W + delta)); `predict_logit_shift` and an unmerged LoRA adapter
    do not see that loss, the edited model does. Values well below 1 mean: make the edit stronger or accept less."""
    out = {}
    for e in edits:
        W = np.asarray(read_weight(e.module), dtype=np.float32)
        d = e.delta().astype(np.float32)
        if e.is_vector and d.size == W.size and d.shape != W.shape:
            d = d.reshape(W.shape)
        W2 = bf16_round(W + d) if dtype == "bfloat16" else (W + d)
        out[e.module] = float(np.linalg.norm(W2 - W) / max(np.linalg.norm(d), 1e-30))
    return out


class WeightSource:
    """Adapter giving `get(name)` / `shape(name)` / `in` over a backend's read_weight or a dict of arrays."""

    def __init__(self, getter, shapes: dict | None = None, names: Iterable[str] | None = None):
        self._get = getter if callable(getter) else (lambda n: getter[n])
        self._names = set(names) if names is not None else (set(getter) if isinstance(getter, dict) else None)
        self._shapes = shapes or {}

    def get(self, name: str) -> np.ndarray:
        return np.asarray(self._get(canonical(name)), dtype=np.float32)

    def shape(self, name: str):
        n = canonical(name)
        return self._shapes.get(n) or tuple(self.get(n).shape)

    def __contains__(self, name: str) -> bool:
        return True if self._names is None else canonical(name) in self._names


# ---- PEFT export ---------------------------------------------------------------------------------------------

def export_peft(edits: EditSet, out_dir: str | Path, base_model: str = "", module_prefix: str = "model.language_model.",
                peft_prefix: str = "base_model.model.", dtype: str = "F32", task_type: str | None = "CAUSAL_LM",
                max_rank: int | None = None) -> Path:
    """Write a PEFT LoRA adapter whose delta equals B @ A (or its Frobenius-optimal rank-`max_rank` compression).

    PEFT computes delta = lora_B @ lora_A * (lora_alpha / r). We store lora_A = A, lora_B = B and set
    lora_alpha = r per module (rank_pattern / alpha_pattern when ranks differ), so the scaling is exactly 1.
    Module paths are those of the Hugging Face Gemma4ForConditionalGeneration (`model.language_model.layers...`);
    pass module_prefix="model." for a text-only Gemma4ForCausalLM checkpoint. Tensors are written in float32 by
    default (dtype="BF16" halves the size but rounds B and A, so the delta is no longer exact). task_type defaults to
    CAUSAL_LM, the value the competition's adapter format and vLLM-served adapters carry.
    """
    from .io.safetensors_np import save_file

    if not edits:
        raise EditError("empty edit set")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors, targets, ranks = {}, [], {}
    for e in edits:
        if e.is_vector:
            raise EditError(f"PEFT LoRA export supports 2D linear projections only; cannot export 1D parameter {e.module}")
        if max_rank is not None and e.rank > max_rank:
            e = e.compressed(max_rank=max_rank)
        path = module_prefix + e.module.removeprefix("model.language_model.").removesuffix(".weight")
        targets.append(path)
        ranks[path] = e.rank
        tensors[f"{peft_prefix}{path}.lora_A.weight"] = e.A
        tensors[f"{peft_prefix}{path}.lora_B.weight"] = e.B
    r0 = max(ranks.values())
    rank_pattern = {re.escape(p): r for p, r in ranks.items() if r != r0}
    cfg = {
        "peft_type": "LORA", "task_type": task_type, "base_model_name_or_path": base_model, "r": r0, "lora_alpha": r0,
        "rank_pattern": rank_pattern, "alpha_pattern": dict(rank_pattern), "target_modules": sorted(targets),
        "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False, "use_rslora": False, "use_dora": False,
        "init_lora_weights": True, "inference_mode": True, "modules_to_save": None, "layers_to_transform": None,
        "layers_pattern": None, "revision": None,
    }
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=1))
    (out / "weightprog_export.json").write_text(json.dumps({
        "note": "delta = lora_B @ lora_A exactly (lora_alpha == r per module)", "exported_utc": _now(),
        "modules": [e.module for e in edits], "norms": edits.norms()}, indent=1))
    save_file(tensors, out / "adapter_model.safetensors", default_dtype=dtype, metadata={"format": "pt"})
    return out
