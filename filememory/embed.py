"""File memory P2: sentence embeddings, in this process, on the CPU. No Ollama, no network, no new package.

Why not Ollama: with ``OLLAMA_MAX_LOADED_MODELS=1`` an embedding call would evict the local chat model and the next chat
turn would pay a cold start. ``onnxruntime`` + ``tokenizers`` + ``numpy`` are already installed (kokoro and the wake word
use them), so this is one small int8 model file next to the other models in ``data/models``.

The model (``MODEL``): BAAI bge-small-en-v1.5 (MIT licence), the ONNX int8 export published by Xenova, 384 dimensions,
about 34 MB. ``scripts/get_embedder.py`` downloads and verifies it once. Everything here degrades quietly: no model
file, no onnxruntime or a model that will not load means ``available()`` is False and file memory behaves exactly as it
did before P2 (names + BM25).

``Embedder`` loads on first use and unloads itself after ``IDLE_UNLOAD_S`` of not being used. There is no polling thread:
one ``threading.Timer`` is armed when the model loads, and when it fires it either unloads (idle long enough) or arms
itself again for the time that is left. The timer is cancelled by ``unload()`` and ``close()``.

Privacy: this module sees the text only to turn it into numbers. It never logs text or vectors, and an error message that
could quote text is reduced to the exception's class name.
"""
from __future__ import annotations

import functools
import importlib.util
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

log = logging.getLogger("zynx.filememory.embed")

DIM = 384
MAX_TOKENS = 256                       # a chunk is about 800 characters = 170-200 tokens; this is a hard cap
BATCH = 32                             # most texts per model call
TOKEN_BUDGET = 512                     # padded tokens per model call: keeps one call (and the arena) small
IDLE_UNLOAD_S = 180.0                  # 3 minutes without a call and the model leaves memory
LOAD_RETRY_S = 300.0                   # after a model that would not load, do not try again for this long


@dataclass(frozen=True)
class ModelSpec:
    id: str                            # stored in blobs.embed_model: a different id re-embeds lazily
    repo: str
    onnx_remote: str
    onnx_name: str                     # file name in <DATA_DIR>/models/embed/
    onnx_size: int
    onnx_sha256: str
    tokenizer_remote: str
    tokenizer_name: str
    tokenizer_size: int
    tokenizer_sha256: str
    query_prefix: str                  # BGE: a short instruction goes before a SEARCH QUERY, never before a passage
    pooling: str = "cls"               # bge pools the first token; (MiniLM would be "mean")
    licence: str = "MIT (base model BAAI/bge-small-en-v1.5)"


MODEL = ModelSpec(
    id="bge-small-en-v1.5-int8",
    repo="Xenova/bge-small-en-v1.5",
    onnx_remote="onnx/model_quantized.onnx",
    onnx_name="bge-small-en-v1.5-int8.onnx",
    onnx_size=34014426,
    onnx_sha256="6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
    tokenizer_remote="tokenizer.json",
    tokenizer_name="bge-small-en-v1.5-tokenizer.json",
    tokenizer_size=711396,
    tokenizer_sha256="d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    query_prefix="Represent this sentence for searching relevant passages: ",
)


class EmbedUnavailable(RuntimeError):
    """No usable model right now (file missing, package missing, or it would not load). Callers fall back quietly."""


def default_model_dir() -> Path:
    import config

    return Path(config.DATA_DIR) / "models" / "embed"


@functools.lru_cache(maxsize=1)
def _have_packages() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("onnxruntime", "tokenizers", "numpy"))


def _rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 1048576
    except Exception:
        return 0.0


class Embedder:
    """Lazy, thread-safe sentence embedder. ``embed()`` returns L2-normalised float32 vectors (n x 384)."""

    dim = DIM

    def __init__(self, model_dir: str | Path | Callable[[], Path] | None = None, spec: ModelSpec = MODEL, *,
                 idle_s: float = IDLE_UNLOAD_S, clock: Callable[[], float] = time.monotonic,
                 timer_factory: Callable[..., threading.Timer] = threading.Timer) -> None:
        self.spec = spec
        self.model_id = spec.id
        self._dir_src = model_dir
        self._idle_s = idle_s
        self._clock = clock
        self._timer_factory = timer_factory
        self._lock = threading.RLock()
        self._session = None
        self._tok = None
        self._inputs: list[str] = []
        self._timer: Optional[threading.Timer] = None
        self._last_used = 0.0
        self._failed_until = 0.0              # a clock value: do not retry a model that failed to load before this
        self._failed_sig: Optional[tuple] = None
        self.on_unload: list[Callable[[], None]] = []      # called (best effort) whenever the model leaves memory
        self.loads = 0                        # how many times the model was loaded in this process (for tests, status)
        self.last_load_ms = 0.0

    # ------------------------------------------------------------ where the model is

    @property
    def model_dir(self) -> Path:
        src = self._dir_src
        if src is None:
            return default_model_dir()
        return Path(src()) if callable(src) else Path(src)

    @property
    def onnx_path(self) -> Path:
        return self.model_dir / self.spec.onnx_name

    @property
    def tokenizer_path(self) -> Path:
        return self.model_dir / self.spec.tokenizer_name

    def _sig(self) -> tuple:
        """Size and date of the model files: a replaced file is a new chance after a failed load."""
        sig = []
        for p in (self.onnx_path, self.tokenizer_path):
            try:
                st = p.stat()
                sig.append((st.st_size, st.st_mtime_ns))
            except OSError:
                sig.append(None)
        return tuple(sig)

    def available(self) -> bool:
        """Cheap (two stats): is there a model file that has not just failed to load, and are the packages installed?"""
        if not _have_packages():
            return False
        sig = self._sig()
        if None in sig:
            return False
        if self._failed_sig == sig and self._clock() < self._failed_until:
            return False
        return True

    @property
    def loaded(self) -> bool:
        return self._session is not None

    # ------------------------------------------------------------ load, unload, idle timer

    def _load(self) -> None:
        if self._session is not None:
            return
        if not self.available():
            raise EmbedUnavailable("embedding model not available")
        t0 = time.perf_counter()
        sig = self._sig()
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            so = ort.SessionOptions()
            so.intra_op_num_threads = 2            # leave the other cores to the PC's owner
            so.inter_op_num_threads = 1
            so.enable_mem_pattern = False          # the pattern cache keeps buffers for every distinct input shape
            # The CPU memory arena stays ON: switching it off made every call 3-5x slower on this PC (measured). The
            # memory comes back anyway because the whole session is dropped by the idle timer; "same as requested"
            # stops the arena doubling its blocks.
            so.log_severity_level = 4              # fatal only: nothing about our inputs reaches a log
            sess = ort.InferenceSession(str(self.onnx_path), sess_options=so,
                                        providers=[("CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})])
            tok = Tokenizer.from_file(str(self.tokenizer_path))
            tok.enable_truncation(max_length=MAX_TOKENS)
            tok.no_padding()                        # batches are padded by hand, to their own longest text
            self._inputs = [i.name for i in sess.get_inputs()]
            self._session, self._tok = sess, tok
        except Exception as e:                      # a bad model file must not break search or indexing
            self._failed_sig, self._failed_until = sig, self._clock() + LOAD_RETRY_S
            log.warning("the embedding model would not load (%s); meaning search is off for now", type(e).__name__)
            raise EmbedUnavailable(type(e).__name__) from None
        self.loads += 1
        self.last_load_ms = (time.perf_counter() - t0) * 1000
        log.info("embedding model loaded in %.0f ms", self.last_load_ms)

    def _arm(self, delay: float) -> None:
        """Start the one idle timer (the caller holds the lock and has checked there is none)."""
        t = self._timer_factory(max(0.05, delay), self._on_timer)
        t.daemon = True
        self._timer = t
        t.start()

    def _touch(self) -> None:
        self._last_used = self._clock()
        if self._timer is None and self._session is not None:
            self._arm(self._idle_s)

    def _on_timer(self) -> None:
        with self._lock:                            # waits for a running embed() to finish: never unloads mid-call
            self._timer = None
            if self._session is None:
                return
            left = self._idle_s - (self._clock() - self._last_used)
            if left > 0.05:
                self._arm(left)                      # used recently: sleep again for the rest of the idle time
            else:
                self._drop()

    def _drop(self) -> None:
        self._session = self._tok = None
        self._inputs = []
        for fn in list(self.on_unload):
            try:
                fn()
            except Exception:                         # a hook must never stop the unload
                log.debug("an unload hook failed")
        import gc

        gc.collect()
        log.info("embedding model unloaded")

    def unload(self) -> None:
        """Free the model now and cancel the idle timer. A later ``embed()`` loads it again."""
        with self._lock:
            t, self._timer = self._timer, None
            if t is not None:
                t.cancel()
            if self._session is not None:
                self._drop()

    close = unload

    def letters_per_piece(self, text: str) -> Optional[float]:
        """How many letters of ``text`` fall on each word piece the model's vocabulary cuts it into: whole words give 3 or
        more, random letters about 1.3-2 ("jhzfwyhcsjqpkxojtcdqnfyk" is 19 pieces). None while the tokenizer is not loaded."""
        with self._lock:
            tok = self._tok
            if tok is None:
                return None
            pieces = len(tok.encode(text, add_special_tokens=False).tokens)
            return sum(c.isalpha() for c in text) / pieces if pieces else None

    # ------------------------------------------------------------ the work

    def embed(self, texts: Sequence[str], is_query: bool = False):
        """L2-normalised float32 array (n x 384). ``is_query`` adds the model's search-query instruction in front.

        Raises ``EmbedUnavailable`` when there is no usable model. Texts are cut at ``MAX_TOKENS`` tokens.
        """
        import numpy as np

        if not texts:
            return np.zeros((0, DIM), dtype=np.float32)
        items = [(self.spec.query_prefix + t) if is_query else t for t in texts]
        with self._lock:
            self._load()
            try:
                out = self._run(items, np)
            finally:
                self._touch()
            return out

    def _batches(self, lens: list[int]) -> list[list[int]]:
        """Indices grouped by similar length, each group padded to at most ``TOKEN_BUDGET`` tokens (so two full chunks
        or thirty-two file names per model call): no time is wasted on padding."""
        order = sorted(range(len(lens)), key=lens.__getitem__)
        out: list[list[int]] = []
        cur: list[int] = []
        for j in order:
            if cur and (len(cur) + 1) * lens[j] > TOKEN_BUDGET or len(cur) >= BATCH:
                out.append(cur)
                cur = []
            cur.append(j)
        if cur:
            out.append(cur)
        return out

    def _run(self, items: list[str], np):
        assert self._tok is not None and self._session is not None
        encs = self._tok.encode_batch(items)
        out = np.zeros((len(items), DIM), dtype=np.float32)
        for idx in self._batches([max(1, len(e.ids)) for e in encs]):
            width = max(1, max(len(encs[j].ids) for j in idx))
            ids = np.zeros((len(idx), width), dtype=np.int64)                # 0 is [PAD]
            mask = np.zeros((len(idx), width), dtype=np.int64)
            for r, j in enumerate(idx):
                n = len(encs[j].ids)
                ids[r, :n] = encs[j].ids
                mask[r, :n] = 1
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0]
            if hidden.ndim == 3:
                if self.spec.pooling == "cls":
                    vec = hidden[:, 0, :]
                else:
                    m = mask[:, :, None].astype(np.float32)
                    vec = (hidden * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1.0)
            else:
                vec = hidden
            vec = vec.astype(np.float32)
            norm = np.linalg.norm(vec, axis=1, keepdims=True)
            out[idx] = vec / np.maximum(norm, 1e-12)
        return out


# ------------------------------------------------------------------ vectors <-> bytes

def pack(vec) -> bytes:
    """One vector as float16 bytes (768 for 384 dimensions). Half the size; cosine barely moves."""
    import numpy as np

    return np.asarray(vec, dtype=np.float16).tobytes()


def unpack(blob: bytes):
    import numpy as np

    return np.frombuffer(blob, dtype=np.float16)


def file_title(name: str) -> str:
    """The words of a file name for the 'title' pseudo-chunk: no extension, separators and camel case turned to spaces."""
    from filememory import names

    n = name.rstrip(" .")
    e = names.ext_of(n)
    stem = n[:-(len(e) + 1)] if e else n
    stem = names.fold(stem)
    import re

    stem = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", stem)
    return re.sub(r"[\s_\-.()\[\]]+", " ", stem).strip()


def rss_mb() -> float:
    return _rss_mb()


def model_files_exist(model_dir: str | Path, spec: ModelSpec = MODEL) -> bool:
    d = Path(model_dir)
    return os.path.isfile(d / spec.onnx_name) and os.path.isfile(d / spec.tokenizer_name)
