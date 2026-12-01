"""Resident local model server (`weightprog serve`) and transparent `RemoteBackend` client.

Keeps one loaded model in memory across CLI invocations and Python scripts, eliminating the 15-60 s checkpoint
reload penalty per command. Uses Python's stdlib `http.server` and `urllib.request` with binary `.npy`/`.npz`
payloads (zero extra dependencies).

    # Terminal 1 (or background):
    weightprog serve --model-dir /path/to/model --port 8765

    # Terminal 2 / Python:
    from weightprog.evaluate import open_model
    be = open_model("http://127.0.0.1:8765")   # connects in milliseconds; full Backend API
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import threading
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .backends.base import SERVED, BackendBase, Force, Generate, Sampling, SegmentResult, Tokenizer
from .edits import EditSet, ModuleEdit
from .names import ModelSpec


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.asarray(arr), allow_pickle=False)
    return buf.getvalue()


def _from_npy_bytes(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


def _npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _from_npz_bytes(data: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _pack_edit_set(edit_set: EditSet) -> bytes:
    meta = [{"module": e.module, "meta": e.meta} for e in edit_set]
    arrays: dict[str, np.ndarray] = {"__meta__": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)}
    for i, e in enumerate(edit_set):
        arrays[f"B_{i}"] = np.asarray(e.B, dtype=np.float32)
        arrays[f"A_{i}"] = np.asarray(e.A, dtype=np.float32)
    return _npz_bytes(arrays)


def _unpack_edit_set(data: bytes) -> EditSet:
    arrs = _from_npz_bytes(data)
    meta = json.loads(arrs["__meta__"].tobytes().decode("utf-8"))
    edits = [ModuleEdit(m["module"], arrs[f"B_{i}"], arrs[f"A_{i}"], m.get("meta") or {}) for i, m in enumerate(meta)]
    return EditSet(edits)


def _encode_patch_resid(patch_resid: dict[int, dict[int, np.ndarray]] | None) -> dict | None:
    if not patch_resid:
        return None
    out = {}
    for layer, pos_map in patch_resid.items():
        out[str(int(layer))] = {str(int(p)): base64.b64encode(_npy_bytes(np.asarray(v, dtype=np.float32))).decode("ascii")
                                for p, v in pos_map.items()}
    return out


def _decode_patch_resid(raw: dict | None) -> dict[int, dict[int, np.ndarray]] | None:
    if not raw:
        return None
    return {int(l): {int(p): _from_npy_bytes(base64.b64decode(b64)) for p, b64 in pm.items()} for l, pm in raw.items()}


def _pack_weights_dict(weights: dict[str, np.ndarray]) -> bytes:
    keys = list(weights.keys())
    arrays: dict[str, np.ndarray] = {"__keys__": np.frombuffer(json.dumps(keys).encode("utf-8"), dtype=np.uint8)}
    for i, k in enumerate(keys):
        arrays[f"W_{i}"] = np.asarray(weights[k], dtype=np.float32)
    return _npz_bytes(arrays)


def _unpack_weights_dict(data: bytes) -> dict[str, np.ndarray]:
    arrs = _from_npz_bytes(data)
    keys = json.loads(arrs["__keys__"].tobytes().decode("utf-8"))
    return {k: arrs[f"W_{i}"] for i, k in enumerate(keys)}


class _ModelHTTPServer(HTTPServer):
    """Single-threaded HTTP server so every model call runs on the thread that loaded the backend
    (required by MLX 0.32+, whose Metal GPU streams are thread-local)."""

    allow_reuse_address = True

    def __init__(self, addr, backend, *, base_replace: dict[str, np.ndarray] | None = None,
                 max_passes: int | None = None):
        self.backend = backend
        self.lock = threading.Lock()
        self.registered_edits: dict[str, EditSet] = {}
        self.registered_replacements: dict[str, dict[str, np.ndarray]] = {}
        self.max_passes: int | None = None if max_passes is None else int(max_passes)
        self.passes_used: int = 0
        self._base_originals: dict | None = None
        if base_replace:
            self._base_originals = backend._replace(base_replace)
        super().__init__(addr, _Handler)

    def server_close(self) -> None:
        if self._base_originals:
            try:
                self.backend._restore(self._base_originals)
            finally:
                self._base_originals = None
        super().server_close()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        return

    def _send(self, code: int, body: bytes, content_type: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj: dict | list):
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

    def _read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length", "0"))
        return self.rfile.read(n) if n > 0 else b""

    def _consume_pass(self) -> bool:
        if self.server.max_passes is not None and self.server.passes_used >= self.server.max_passes:
            self._send_json(429, {"error": f"forward-pass budget exhausted ({self.server.passes_used}/{self.server.max_passes})"})
            return False
        self.server.passes_used += 1
        return True

    @contextlib.contextmanager
    def _edit_ctx(self, req: dict):
        with contextlib.ExitStack() as stack:
            rep_id = req.get("replace_id")
            if rep_id:
                w = self.server.registered_replacements.get(rep_id)
                if w is None:
                    raise KeyError(f"unknown replace_id {rep_id!r}")
                stack.enter_context(self.server.backend.replace_weights(w))
            edit_id = req.get("edit_id")
            if edit_id:
                es = self.server.registered_edits.get(edit_id)
                if es is None:
                    raise KeyError(f"unknown edit_id {edit_id!r}")
                stack.enter_context(self.server.backend.edits(es, unmerged=bool(req.get("unmerged", False))))
            yield

    def do_GET(self):  # noqa: N802
        be = self.server.backend
        try:
            if self.path == "/health":
                self._send_json(200, {"ok": True, "backend": be.name, "arch": be.spec.arch,
                                      "model_dir": str(be.model_dir), "dtype": getattr(be, "dtype", None)})
            elif self.path == "/budget":
                self._send_json(200, {"passes_used": self.server.passes_used, "max_passes": self.server.max_passes})
            elif self.path == "/spec":
                from .names import read_config
                with self.server.lock:
                    wn = be.weight_names()
                cfg = read_config(be.model_dir)
                self._send_json(200, {"model_dir": str(be.model_dir), "backend": be.name,
                                      "dtype": getattr(be, "dtype", None), "prefill_chunk": be.prefill_chunk,
                                      "weight_names": wn, "config": cfg})
            elif self.path == "/tokenizer":
                tok_file = Path(be.model_dir) / "tokenizer.json"
                self._send(200, tok_file.read_bytes(), "application/json")
            else:
                self._send_json(404, {"error": f"unknown endpoint {self.path}"})
        except Exception as exc:  # noqa: BLE001
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def do_POST(self):  # noqa: N802
        be = self.server.backend
        body = self._read_body()
        try:
            if self.path == "/register_edit":
                es = _unpack_edit_set(body)
                # Unique handle per registration so two clients sharing the same edit cannot drop each other's id
                eid = uuid.uuid4().hex[:16]
                with self.server.lock:
                    self.server.registered_edits[eid] = es
                self._send_json(200, {"edit_id": eid})
                return
            if self.path == "/register_replace":
                w = _unpack_weights_dict(body)
                rid = uuid.uuid4().hex[:16]
                with self.server.lock:
                    self.server.registered_replacements[rid] = w
                self._send_json(200, {"replace_id": rid})
                return
            req = json.loads(body.decode("utf-8")) if body else {}
            if self.path == "/drop_edit":
                eid = req.get("edit_id")
                with self.server.lock:
                    self.server.registered_edits.pop(eid, None)
                self._send_json(200, {"ok": True})
            elif self.path == "/drop_replace":
                rid = req.get("replace_id")
                with self.server.lock:
                    self.server.registered_replacements.pop(rid, None)
                self._send_json(200, {"ok": True})
            elif self.path == "/shutdown":
                self._send_json(200, {"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
            elif self.path == "/read_weight":
                with self.server.lock, self._edit_ctx(req):
                    arr = be.read_weight(req["name"])
                self._send(200, _npy_bytes(arr), "application/octet-stream")
            elif self.path == "/read_rows":
                with self.server.lock, self._edit_ctx(req):
                    arr = be.read_rows(req["name"], req["rows"])
                self._send(200, _npy_bytes(arr), "application/octet-stream")
            elif self.path == "/logprobs":
                with self.server.lock:
                    if not self._consume_pass():
                        return
                    with self._edit_ctx(req):
                        arr = be.logprobs(req["ids"], req["positions"])
                self._send(200, _npy_bytes(arr), "application/octet-stream")
            elif self.path == "/capture":
                patch_resid = _decode_patch_resid(req.get("patch_resid"))
                with self.server.lock:
                    if not self._consume_pass():
                        return
                    with self._edit_ctx(req):
                        cap = be.capture(req["ids"], req["positions"], layers=req.get("layers", ()),
                                         what=req.get("what", ("resid",)), attn_layers=req.get("attn_layers", ()),
                                         patch_resid=patch_resid)
                self._send(200, _npz_bytes(cap), "application/octet-stream")
            elif self.path == "/second_moment":
                from .construct.covariance import second_moment as _sm
                with self.server.lock:
                    if not self._consume_pass():
                        return
                    with self._edit_ctx(req):
                        extra = req.get("extra_positions")
                        if extra is not None:
                            extra = [(e[0], e[1], float(e[2])) for e in extra]
                        C, n = _sm(be, req["texts"], int(req["layer"]), bos=req.get("bos", "<bos>"),
                                   stride=int(req.get("stride", 1)), skip=int(req.get("skip", 1)),
                                   space=req.get("space", "mlp"), text_weights=req.get("text_weights"),
                                   extra_positions=extra)
                self._send(200, _npz_bytes({"C": C, "n": np.array([n], dtype=np.int64)}), "application/octet-stream")
            elif self.path == "/diagnostic_table":
                from .self_edit import layer_diagnostic_table as _ldt
                with self.server.lock:
                    if not self._consume_pass():
                        return
                    with self._edit_ctx(req):
                        rows = _ldt(be, sample_text=req.get("sample_text", "def f(x):\n    return x * 2 + 1\n"))
                self._send_json(200, {"rows": rows})
            elif self.path == "/decode_segments":
                segs = []
                for s in req["segments"]:
                    if s["kind"] == "generate":
                        segs.append(Generate(s["max_new"], s.get("stop_ids", ())))
                    else:
                        segs.append(Force(s["ids"]))
                sp = req.get("sampling") or {}
                sampling = Sampling(temperature=sp.get("temperature", SERVED.temperature),
                                    top_p=sp.get("top_p", SERVED.top_p),
                                    top_k=sp.get("top_k", SERVED.top_k))
                with self.server.lock:
                    if not self._consume_pass():
                        return
                    with self._edit_ctx(req):
                        outs = be.decode_segments(req["ids"], segs, draws=req.get("draws", 1), seeds=req.get("seeds"),
                                                  sampling=sampling, abort_on_unclosed=req.get("abort_on_unclosed", True))
                ser = [[{"tokens": r.tokens, "closed": r.closed, "stop_id": r.stop_id, "skipped": r.skipped}
                        for r in draw] for draw in outs]
                self._send_json(200, {"draws": ser})
            else:
                self._send_json(404, {"error": f"unknown endpoint {self.path}"})
        except Exception as exc:  # noqa: BLE001
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})


def start_server(backend, host: str = "127.0.0.1", port: int = 0, *,
                 base_replace: dict[str, np.ndarray] | None = None,
                 max_passes: int | None = None) -> tuple[_ModelHTTPServer, threading.Thread, str]:
    """Start a background HTTP model server wrapping `backend`. Returns `(server, thread, url)`."""
    srv = _ModelHTTPServer((host, port), backend, base_replace=base_replace, max_passes=max_passes)
    actual_port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th, f"http://{host}:{actual_port}"


def serve_forever(backend, host: str = "127.0.0.1", port: int = 8765, *,
                  base_replace: dict[str, np.ndarray] | None = None,
                  max_passes: int | None = None) -> None:
    """Run the HTTP model server in the foreground until Ctrl-C or `POST /shutdown`."""
    srv = _ModelHTTPServer((host, port), backend, base_replace=base_replace, max_passes=max_passes)
    actual_port = srv.server_address[1]
    print(f"WEIGHTPROG_SERVER=http://{host}:{actual_port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


class RemoteBackend(BackendBase):
    """Client implementing the full `Backend` protocol over a running `weightprog serve` HTTP server
    (works both locally and over SSH tunnels to remote GPUs without needing a local checkpoint copy)."""

    name = "remote"

    def __init__(self, url: str, timeout: float = 3600.0):
        self.url = url.rstrip("/")
        self.timeout = float(timeout)
        self._active_edit_id: str | None = None
        self._active_unmerged: bool = False
        self._active_replace_id: str | None = None
        info = self._get_json("/spec")
        self.model_dir = Path(info["model_dir"])
        self.dtype = info.get("dtype")
        self.prefill_chunk = int(info.get("prefill_chunk", 2048))
        cfg = info.get("config")
        self.spec = ModelSpec.from_config(cfg if cfg is not None else self.model_dir)
        if (self.model_dir / "tokenizer.json").is_file():
            self.tokenizer = Tokenizer(self.model_dir)
        else:
            self.tokenizer = Tokenizer.from_str(self._request("GET", "/tokenizer").decode("utf-8"))
        self._weight_names = list(info["weight_names"])

    def _request(self, method: str, path: str, body: bytes | None = None, content_type: str = "application/json") -> bytes:
        req = urllib.request.Request(self.url + path, data=body, method=method)
        if body is not None:
            req.add_header("Content-Type", content_type)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                # Read in 64 MiB chunks to avoid macOS/BSD socket.recv_into EINVAL on >2 GiB responses
                chunks = []
                while True:
                    buf = resp.read(64 * 1024 * 1024)
                    if not buf:
                        break
                    chunks.append(buf)
                return b"".join(chunks)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"weightprog server {method} {path} failed ({exc.code}): {detail}") from exc

    def _get_json(self, path: str) -> dict:
        return json.loads(self._request("GET", path).decode("utf-8"))

    def _post_json(self, path: str, payload: dict) -> bytes:
        return self._request("POST", path, json.dumps(payload).encode("utf-8"), "application/json")

    def _edit_fields(self) -> dict:
        out = {}
        if self._active_edit_id is not None:
            out.update({"edit_id": self._active_edit_id, "unmerged": self._active_unmerged})
        if self._active_replace_id is not None:
            out["replace_id"] = self._active_replace_id
        return out

    def load(self, model_dir, dtype: str = "bfloat16", device: str | None = None):
        return self

    def health(self) -> dict:
        return self._get_json("/health")

    def budget(self) -> dict:
        return self._get_json("/budget")

    def shutdown(self) -> None:
        self._post_json("/shutdown", {})

    @contextlib.contextmanager
    def replace_weights(self, weights: dict[str, np.ndarray]):
        if not weights:
            yield {}
            return
        prev_id = self._active_replace_id
        res = json.loads(self._request("POST", "/register_replace", _pack_weights_dict(weights),
                                       "application/octet-stream").decode("utf-8"))
        rid = res["replace_id"]
        self._active_replace_id = rid
        try:
            yield {"replace_id": rid}
        finally:
            self._active_replace_id = prev_id
            try:
                self._post_json("/drop_replace", {"replace_id": rid})
            except Exception:  # noqa: BLE001
                pass

    def remote_second_moment(self, texts, layer: int, bos: str | None = "<bos>", stride: int = 1, skip: int = 1,
                             *, space: str = "mlp", text_weights=None, extra_positions=None) -> tuple[np.ndarray, int]:
        ser_texts = [t if isinstance(t, str) else [int(x) for x in t] for t in texts]
        ser_extra = None
        if extra_positions is not None:
            ser_extra = [[[int(x) for x in ids], [int(p) for p in pos], float(w)] for ids, pos, w in extra_positions]
        payload = {"texts": ser_texts, "layer": int(layer), "bos": bos, "stride": int(stride), "skip": int(skip),
                   "space": space, "text_weights": None if text_weights is None else [float(w) for w in text_weights],
                   "extra_positions": ser_extra, **self._edit_fields()}
        arrs = _from_npz_bytes(self._post_json("/second_moment", payload))
        return arrs["C"], int(arrs["n"][0])

    @contextlib.contextmanager
    def edits(self, edit_set, *, unmerged: bool = False):
        if not edit_set:
            yield {}
            return
        prev_id, prev_unmerged = self._active_edit_id, self._active_unmerged
        res = json.loads(self._request("POST", "/register_edit", _pack_edit_set(edit_set),
                                       "application/octet-stream").decode("utf-8"))
        eid = res["edit_id"]
        self._active_edit_id, self._active_unmerged = eid, bool(unmerged)
        try:
            yield {"edit_id": eid, "unmerged": bool(unmerged)}
        finally:
            self._active_edit_id, self._active_unmerged = prev_id, prev_unmerged
            try:
                self._post_json("/drop_edit", {"edit_id": eid})
            except Exception:  # noqa: BLE001
                pass

    def weight_names(self) -> list[str]:
        return list(self._weight_names)

    def read_weight(self, name: str) -> np.ndarray:
        return _from_npy_bytes(self._post_json("/read_weight", {"name": name, **self._edit_fields()}))

    def read_rows(self, name: str, rows: Sequence[int]) -> np.ndarray:
        return _from_npy_bytes(self._post_json("/read_rows", {"name": name, "rows": [int(r) for r in rows],
                                                              **self._edit_fields()}))

    def logprobs(self, ids: Sequence[int], positions: Sequence[int]) -> np.ndarray:
        return _from_npy_bytes(self._post_json("/logprobs", {"ids": [int(i) for i in ids],
                                                             "positions": [int(p) for p in positions],
                                                             **self._edit_fields()}))

    def capture(self, ids: Sequence[int], positions: Sequence[int], layers: Iterable[int] = (),
                what: Iterable[str] = ("resid",), attn_layers: Iterable[int] = (),
                patch_resid: dict[int, dict[int, np.ndarray]] | None = None) -> dict[str, np.ndarray]:
        payload = {"ids": [int(i) for i in ids], "positions": [int(p) for p in positions],
                   "layers": [int(l) for l in layers], "what": list(what),
                   "attn_layers": [int(l) for l in attn_layers],
                   "patch_resid": _encode_patch_resid(patch_resid), **self._edit_fields()}
        return _from_npz_bytes(self._post_json("/capture", payload))

    def remote_diagnostic_table(self, sample_text: str = "def f(x):\n    return x * 2 + 1\n") -> list[dict]:
        """Compute `layer_diagnostic_table` server-side so the 4–5 GB unembedding matrix never crosses HTTP."""
        raw = json.loads(self._post_json("/diagnostic_table", {"sample_text": sample_text, **self._edit_fields()}).decode("utf-8"))
        return list(raw["rows"])

    def decode_segments(self, ids: Sequence[int], segments: Sequence[Generate | Force], draws: int = 1,
                        seeds: Sequence[int] | None = None, sampling: Sampling = SERVED,
                        abort_on_unclosed: bool = True) -> list[list[SegmentResult]]:
        segs = [{"kind": "generate", "max_new": s.max_new, "stop_ids": list(s.stop_ids)}
                if isinstance(s, Generate) else {"kind": "force", "ids": list(s.ids)} for s in segments]
        payload = {"ids": [int(i) for i in ids], "segments": segs, "draws": int(draws),
                   "seeds": None if seeds is None else [int(s) for s in seeds],
                   "sampling": {"temperature": sampling.temperature, "top_p": sampling.top_p, "top_k": sampling.top_k},
                   "abort_on_unclosed": bool(abort_on_unclosed), **self._edit_fields()}
        raw = json.loads(self._post_json("/decode_segments", payload).decode("utf-8"))
        return [[SegmentResult(tokens=r["tokens"], closed=r["closed"], stop_id=r["stop_id"], skipped=r["skipped"])
                 for r in draw] for draw in raw["draws"]]
