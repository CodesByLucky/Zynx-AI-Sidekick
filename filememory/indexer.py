"""The background indexer: reads documents into the index only when the PC is yours to spare.

It sleeps on an Event (every 30 s, or when poked), works only while ``gate()`` is true, runs at idle thread priority,
does one bounded unit at a time (200 ms or less: a slice of the folder scan, one PDF page, one hash) and checks the gate
again between units. When there is nothing left it closes the database, so an idle app holds no index in memory.

The gate (``default_gate``): on AC, no task running, no full-screen app, not in focus mode, not PAUSED, system CPU under
25% over the last minute, and no keyboard or mouse for 2 minutes. The app tells it about tasks, focus, pause and
full-screen with ``set_probes``; the defaults are safe (nothing running, nothing full-screen).

P2: when the text pass has nothing left it goes on to the meaning pass, under the same gate, in the same bounded units:
it embeds the chunks of the files that have text but no vector (the text is read again from the file, because the index
keeps only words), then the file NAMES. A unit embeds a handful of chunks (about 80 ms each on this CPU, so 2 or 3 per
200 ms unit; more for short ones), saves them, and checks the gate again. The embedder loads only when there is such work
and unloads itself after 3 idle minutes. With no model file the pass does not exist and nothing changes.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Optional

from filememory import catalog, extract, names, settings
from filememory import embed as emb_mod
from filememory.catalog import ProjectEntry, ScanState
from filememory.store import Pending, Store

if TYPE_CHECKING:
    from filememory.memory import FileMemory

log = logging.getLogger("zynx.filememory.indexer")

WORK_MS = 200.0                  # one unit of work
WAKE_S = 30.0                    # how often a sleeping indexer looks at the gate
UNIT_PAUSE_S = 0.05              # breathing room between units while working
ERROR_BACKOFF_S = 60.0
IDLE_NEEDED_S = 120.0
CPU_MAX_PCT = 25.0
CPU_WINDOW_S = 60.0
SCAN_CAP_S = 60.0                # a folder scan that takes longer than this is cut and not allowed to purge
THREAD_PRIORITY_IDLE = -15
EMBED_CHARS_PER_CALL = 1700      # one model call takes about two full chunks (800 characters each) or many short texts
EMBED_MAX_PER_UNIT = 16          # never more than this many chunks in one model call
NAME_BATCH = 32                  # file names embedded together (they are a few words each)
EMBED_DEFER_S = 600.0            # a blob that could not be embedded is left alone for this long
EMBED_FAILURES_MAX = 3           # this many embedding errors in a row: stop and let the loop back off


def _health(component: str, ok: bool, detail: str = "") -> None:
    """Tell the health board, if there is one. Best effort: indexing never fails because of it."""
    try:
        import health

        health.report(component, ok, detail)
    except Exception:
        pass


# ------------------------------------------------------------------ the gate

class CpuWindow:
    """System CPU averaged over the last minute, sampled at most every ``min_gap`` seconds (psutil, imported lazily)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, sampler: Optional[Callable[[], float]] = None,
                 window_s: float = CPU_WINDOW_S, min_gap: float = 5.0) -> None:
        self._clock, self._sampler, self._window, self._gap = clock, sampler, window_s, min_gap
        self._samples: deque[tuple[float, float]] = deque()
        self._primed = False

    def average(self) -> Optional[float]:
        now = self._clock()
        if not self._samples or now - self._samples[-1][0] >= self._gap:
            if self._sampler is None:
                import psutil

                self._sampler = lambda: psutil.cpu_percent(interval=None)
            value = self._sampler()
            if self._primed:
                self._samples.append((now, value))
            else:
                self._primed = True            # psutil's first reading is meaningless (nothing to compare with)
        while self._samples and now - self._samples[0][0] > self._window:
            self._samples.popleft()
        return sum(v for _, v in self._samples) / len(self._samples) if self._samples else None


def _on_ac() -> bool:
    import psutil

    batt = psutil.sensors_battery()
    return batt is None or batt.power_plugged is not False        # a desktop has no battery


def _idle_seconds() -> float:
    import bus

    return float(bus.user_idle_seconds())


_never: Callable[[], bool] = lambda: False       # noqa: E731


@dataclass
class Probes:
    task_running: Callable[[], bool] = _never
    focus_mode: Callable[[], bool] = _never
    paused: Callable[[], bool] = _never
    full_screen: Callable[[], bool] = _never
    on_ac: Callable[[], bool] = _on_ac
    idle_seconds: Callable[[], float] = _idle_seconds
    cpu_avg: Callable[[], Optional[float]] = field(default_factory=lambda: CpuWindow().average)


PROBES = Probes()


def set_probes(**kw: Callable) -> Probes:
    """The app's view of itself: ``task_running``, ``focus_mode``, ``paused``, ``full_screen`` (plus, for tests, the others)."""
    for k, fn in kw.items():
        if not hasattr(PROBES, k):
            raise TypeError(f"unknown probe {k!r}")
        setattr(PROBES, k, fn)
    return PROBES


def gate_reason(probes: Optional[Probes] = None) -> Optional[str]:
    """None when background work may run, else the first reason it may not. A probe that fails counts as 'no'."""
    p = probes or PROBES

    def call(fn: Callable, blocked):
        try:
            return fn()
        except Exception:
            return blocked

    if call(p.paused, True):
        return "paused"
    if call(p.focus_mode, True):
        return "focus mode"
    if call(p.task_running, True):
        return "a task is running"
    if call(p.full_screen, True):
        return "full-screen app"
    if settings.ac_only() and not call(p.on_ac, False):
        return "on battery"
    if call(p.idle_seconds, 0.0) < IDLE_NEEDED_S:
        return "you are using the PC"
    cpu = call(p.cpu_avg, None)
    if cpu is not None and cpu >= CPU_MAX_PCT:
        return "the PC is busy"
    return None


def default_gate(probes: Optional[Probes] = None) -> bool:
    return gate_reason(probes) is None


def _set_idle_priority() -> None:
    """Idle thread priority on Windows, so a game or a build always wins. A no-op elsewhere."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        k = ctypes.windll.kernel32
        k.SetThreadPriority(k.GetCurrentThread(), THREAD_PRIORITY_IDLE)
    except Exception:
        log.debug("could not lower the indexer's priority")


# ------------------------------------------------------------------ the work

@dataclass
class Progress:
    files: int = 0          # files finished in this call
    steps: int = 0          # work units done
    more: bool = False      # is there still something to do


@dataclass
class _ScanJob:
    gen: object
    state: ScanState
    entries: list = field(default_factory=list)
    projects: list = field(default_factory=list)


@dataclass
class _FileJob:
    pending: Pending
    blob: Optional[str] = None
    ex: Optional[extract.Extraction] = None


@dataclass
class _EmbedJob:
    blob: str
    chunks: list                                   # [(chunk_id, ord, start, end)] still without a vector
    files: list                                    # [(file_id, path, size, mtime_ns)] that hold this content
    ex: Optional[extract.Extraction] = None
    todo: Optional[list] = None                    # [(chunk_id, text)] once the text has been read again


class Indexer:
    def __init__(self, owner: "FileMemory", *, gate: Optional[Callable[[], bool]] = None,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time,
                 sleep: Optional[Callable[[float], object]] = None,
                 priority: Callable[[], None] = _set_idle_priority) -> None:
        self.owner = owner
        self.store: Store = owner.store
        self._gate = gate or default_gate
        self._clock, self._wall = clock, wall
        self._priority = priority
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._sleep_fn = sleep or self._default_sleep
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._scan: Optional[_ScanJob] = None
        self._job: Optional[_FileJob] = None
        self._next_scan: Optional[float] = None          # a value of self._clock
        self._ejob: Optional[_EmbedJob] = None
        self._defer: dict[str, float] = {}               # blob -> clock value before which it is not tried again
        self._vm: Optional[str] = None                   # the model id the vectors table was last made to belong to
        self._embed_fail = 0
        self._embed_busy = False
        self._embed_off_until = 0.0                      # clock value: the model failed to load, leave it alone until then
        self.files_done = 0
        self.chunks_embedded = 0
        self.names_embedded = 0
        self.last_error = ""

    # ------------------------------------------------------------ control

    def _default_sleep(self, seconds: float) -> None:
        self._wake.wait(seconds)
        self._wake.clear()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="filememory-indexer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        t, self._thread = self._thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=3)
        emb = getattr(self.owner, "embedder", None)
        if emb is not None:
            emb.unload()                                 # frees the model and cancels its idle timer
        self.store.close()

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        self._paused.clear()
        self._wake.set()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def wake(self) -> None:
        self._wake.set()

    def rebuild(self) -> None:
        """Forget the index and start over (the catalog refills at the next scan, which is now)."""
        with self._lock:
            self._scan = self._job = self._ejob = None
            self._defer.clear()
            self._vm = None
            self.store.rebuild()
            self._next_scan = None
        self._wake.set()

    # ------------------------------------------------------------ the thread

    def _loop(self) -> None:
        try:
            self._priority()
        except Exception:
            pass
        failures = 0
        while not self._stop.is_set():
            try:
                if self._paused.is_set() or not self._safe_gate():
                    self._sleep_fn(WAKE_S)
                    continue
                prog = self.run_once(WORK_MS)
                failures = 0
                if prog.more:
                    self._sleep_fn(UNIT_PAUSE_S)
                else:
                    self.store.close()
                    self._sleep_fn(WAKE_S)
            except Exception as e:
                failures += 1
                self.last_error = type(e).__name__
                log.exception("the indexer hit an error")
                _health("indexer", False, f"{type(e).__name__} while indexing")
                try:
                    self.store.recover()
                except Exception:
                    pass
                self._sleep_fn(min(ERROR_BACKOFF_S * failures, 600.0))

    def _safe_gate(self) -> bool:
        try:
            return bool(self._gate())
        except Exception:
            return False

    # ------------------------------------------------------------ one bounded unit

    def run_once(self, max_ms: float = WORK_MS) -> Progress:
        """Do work for about ``max_ms`` (at least one step) and return. Safe to call from any thread."""
        with self._lock:
            deadline = self._clock() + max_ms / 1000.0
            before = self.files_done
            steps = 0
            while self._step(deadline):
                steps += 1
                if self._clock() >= deadline:
                    break
            return Progress(self.files_done - before, steps, self.has_work())

    def has_work(self) -> bool:
        return bool(self._scan or self._job or self._scan_due() or self.store.pending_count() > 0 or self._embed_work())

    def _scan_due(self) -> bool:
        if self._next_scan is None:
            last = self.store.last_scan() if self.store.exists() else None
            age = (self._wall() - last) if last else None
            interval = settings.scan_minutes() * 60
            self._next_scan = self._clock() + (max(0.0, interval - age) if age is not None else 0.0)
        return self._clock() >= self._next_scan

    def _step(self, deadline: float) -> bool:
        if self._scan is not None:
            self._scan_step(deadline)
            return True
        if self._job is not None:
            self._file_step(deadline)
            return True
        if self._scan_due():
            self._start_scan()
            return True
        pending = self.store.next_pending()
        if pending is None:
            return self._embed_step(deadline)            # the text pass has nothing left: go on to meaning
        self._job = _FileJob(pending)
        self._file_step(deadline)
        return True

    # ------------------------------------------------------------ the catalog scan, in slices

    def _start_scan(self) -> None:
        state = ScanState()
        roots = [str(r) for r in self.owner.roots()]
        gen = catalog.scan_iter(roots, state, exclude=self.owner.exclude_paths(),
                                protected=[str(p) for p in settings.protected()],
                                deadline=time.monotonic() + SCAN_CAP_S)
        self._scan = _ScanJob(gen, state)

    def _scan_step(self, deadline: float) -> None:
        job = self._scan
        assert job is not None
        for item in job.gen:
            (job.projects if isinstance(item, ProjectEntry) else job.entries).append(item)
            if self._clock() >= deadline:
                return
        self._scan = None
        self.owner.apply_scan(job.entries, job.projects, job.state)
        self._next_scan = self._clock() + settings.scan_minutes() * 60
        _health("indexer", True)

    # ------------------------------------------------------------ one file

    def _file_step(self, deadline: float) -> None:
        job = self._job
        assert job is not None
        if job.ex is None:
            if self._prepare(job):
                self._job = None
            return
        if job.ex.step(deadline):
            self._finish(job)
            self._job = None

    def _prepare(self, job: _FileJob) -> bool:
        """Check the file is still what the catalog said, hash it, reuse a copy's text. True when the file is settled."""
        p = job.pending
        store = self.store
        name = os.path.basename(p.path)
        try:
            st = os.stat(p.path)
        except OSError:
            store.delete_file(p.id)                          # gone since the scan
            return True
        attrs = int(getattr(st, "st_file_attributes", 0) or 0)
        if names.secret_name(name) or names.secret_path(p.path, [str(r) for r in self.owner.roots()]):
            store.link(p.id, None, "secret")                 # a secret-looking name OR folder: listed by name, never opened
        elif attrs & catalog.OFFLINE_MASK:
            store.link(p.id, None, "skipped", "offline")     # online-only OneDrive file: never read, never downloaded
        elif st.st_size > catalog.MAX_FILE_BYTES:
            store.link(p.id, None, "skipped", "too big")
        elif st.st_size == 0:
            store.link(p.id, None, "skipped", "empty")
        else:
            if (st.st_size, st.st_mtime_ns, attrs) != (p.size, p.mtime_ns, p.attrs):
                store.set_stat(p.id, st.st_size, st.st_mtime_ns, attrs)
            h = catalog.content_hash(p.path, st.st_size)
            if h is None:
                store.link(p.id, None, "error", "unreadable")
            else:
                info = store.blob_info(h)
                if info is not None and info[0] == extract.EXTRACTOR_VER and not info[1]:
                    store.link(p.id, h, "ok")                # an exact copy was read already: count it once
                elif p.ext in extract.EXTRACTABLE:
                    job.blob = h
                    job.ex = extract.Extraction(p.path, p.ext, clock=self._clock)
                    return False
                else:                                        # a kind with no reader (.doc, .xls...): hash only
                    store.save_blob(h, p.ext, extract.Extracted(extractor="none"), [])
                    store.link(p.id, h, "ok")
        self.files_done += 1
        return True

    def _finish(self, job: _FileJob) -> None:
        assert job.ex is not None and job.blob is not None
        p, ex = job.pending, job.ex.result()
        if ex.error:
            self.store.link(p.id, None, "error", ex.error)   # marked once; a new size/date makes it pending again
        else:
            self.store.save_blob(job.blob, p.ext, ex, extract.chunk_text(ex.text))
            self.store.link(p.id, job.blob, "ok")
        self.files_done += 1

    # ------------------------------------------------------------ the meaning pass (P2)

    def _embedder(self):
        """The owner's embedder if there is one with a usable model, else None (then there is no meaning pass)."""
        e = getattr(self.owner, "embedder", None)
        if e is None or self._clock() < self._embed_off_until or not e.available():
            return None
        return e

    def _deferred(self) -> list[str]:
        now = self._clock()
        for b in [b for b, until in self._defer.items() if until <= now]:
            del self._defer[b]
        return list(self._defer)[:200]

    def _embed_work(self) -> bool:
        e = self._embedder()
        if e is None:
            return False
        if self._ejob is not None:
            return True
        return self.store.embed_pending(e.model_id, self._deferred())

    def embed_status(self) -> dict:
        e = getattr(self.owner, "embedder", None)
        return {"model": getattr(e, "model_id", None), "available": bool(e is not None and e.available()),
                "loaded": bool(e is not None and getattr(e, "loaded", False)),
                "chunks_done": self.chunks_embedded, "names_done": self.names_embedded}

    def _give_up_on(self, blob: str) -> bool:
        self._defer[blob] = self._clock() + EMBED_DEFER_S
        self._ejob = None
        return True

    def _embed_step(self, deadline: float) -> bool:
        e = self._embedder()
        if e is None:
            return False
        try:
            more = self._embed_unit(e, deadline)
        except emb_mod.EmbedUnavailable:
            self._ejob = None
            self._embed_off_until = self._clock() + EMBED_DEFER_S      # no spinning on a model that will not load
            _health("indexer", False, "the embedding model would not load; meaning search is off")
            return False
        except Exception as exc:                          # one bad text must not stop the others
            self._embed_fail += 1
            self.last_error = type(exc).__name__
            log.warning("embedding failed (%s)", type(exc).__name__)
            if self._embed_fail >= EMBED_FAILURES_MAX:
                self._embed_fail = 0
                raise
            if self._ejob is not None:
                return self._give_up_on(self._ejob.blob)
            return True
        self._embed_fail = 0
        if more:
            self._embed_busy = True
        elif self._embed_busy:
            self._embed_busy = False
            _health("indexer", True)
        return more

    def _embed_unit(self, e, deadline: float) -> bool:
        store = self.store
        job = self._ejob
        if job is None:
            if self._vm != e.model_id:
                store.ensure_vector_model(e.model_id)     # a different model than last time wipes the old vectors
                self._vm = e.model_id
            found = store.embed_job(e.model_id, self._deferred())
            if found is None:
                return self._embed_names(e)
            job = self._ejob = _EmbedJob(*found)
        if job.todo is None:
            return self._embed_read(job, deadline)
        batch: list = []
        chars = 0
        while job.todo and len(batch) < EMBED_MAX_PER_UNIT:
            text = job.todo[0][1]
            if batch and chars + len(text) > EMBED_CHARS_PER_CALL:
                break
            batch.append(job.todo.pop(0))
            chars += len(text)
        vecs = e.embed([t for _, t in batch])
        store.save_vectors(e.model_id, [(cid, emb_mod.pack(v)) for (cid, _), v in zip(batch, vecs)])
        self.chunks_embedded += len(batch)
        if not job.todo:
            self._ejob = None
        return True

    def _embed_read(self, job: _EmbedJob, deadline: float) -> bool:
        """Read the blob's text again (the index keeps only words) and line it up with the chunks that lack a vector."""
        if job.ex is None:
            path = None
            roots = [str(r) for r in self.owner.roots()]
            for _fid, p, size, mtime in job.files:
                if names.secret_path(p, roots) or catalog.is_offline(p):
                    continue                                 # never open a secret-looking or online-only file, for any reason
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                if (st.st_size, st.st_mtime_ns) == (size, mtime):    # still the file the catalog described
                    path = p
                    break
            if path is None:
                return self._give_up_on(job.blob)
            job.ex = extract.Extraction(path, names.ext_of(os.path.basename(path)), clock=self._clock)
        if not job.ex.step(deadline):
            return True
        ex = job.ex.result()
        job.ex = None
        if ex.error or not ex.text:
            return self._give_up_on(job.blob)
        by_ord = {c.ord: c for c in extract.chunk_text(ex.text)}
        todo = []
        for cid, o, start, end in job.chunks:
            c = by_ord.get(o)
            if c is None or (c.start, c.end) != (start, end):          # the reader changed: the scan will re-read the file
                return self._give_up_on(job.blob)
            todo.append((cid, c.text))
        job.todo = todo
        return True

    def _embed_names(self, e) -> bool:
        """The 'title' pseudo-chunk: the words of each document's file name, a few at a time. False when none are left."""
        rows = self.store.name_job(NAME_BATCH)
        if not rows:
            return False
        titles = [emb_mod.file_title(n) or n for _, n in rows]
        vecs = e.embed(titles)
        kept = self.store.save_name_vectors(e.model_id, [(fid, emb_mod.pack(v)) for (fid, _), v in zip(rows, vecs)])
        if kept == 0:
            self._vm = None                                # the vectors table belongs to another model: sort that out
        self.names_embedded += kept
        return True
