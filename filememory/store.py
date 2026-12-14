"""``index.db``: the catalog and the text index, in SQLite. Separate from ``zynx.db`` because it can always be rebuilt.

* One connection behind a lock, opened on demand and closed when idle (``close()``), so an idle app holds no database.
* ``PRAGMA user_version`` migrations from day one (``migrate``). WAL. ``quick_check`` once per process; a damaged or
  too-new file is moved to ``index.db.bad`` and a fresh one is built (learned aliases are salvaged when they can be).
* The full-text table is contentless: your text is not stored in it. It does hold the individual (stemmed) words of each
  chunk, as any search index must, so ``data/`` stays a protected folder. ``detail=column`` drops word positions, which
  keeps the sentences from being rebuilt in order; phrase queries become "all these words in one chunk".
* A file that is trashed, moved out of the folders or excluded is purged at the next scan (``apply_scan``);
  ``forget_folder`` excludes a folder and purges it at once.
* P2 vectors: ``vectors(chunk_id, vec)`` holds one float16 vector per chunk (a positive ``chunk_id``) and one per file
  NAME (``chunk_id = -files.id``: the "title" pseudo-chunk). They die with their chunks (``_drop_blob``) and files
  (``_sweep``). ``meta.vec_model`` says which model made them; a different model wipes them and ``blobs.embed_model``
  says which blobs are completely embedded, so a model change re-embeds lazily. A vector is a lossy summary of a passage,
  but it still says something about the text, so it is as private as the word index: ``data/`` stays protected.
* Speed: the catalog snapshot (and, for meaning search, the vector matrix) is kept in memory between searches. Every write
  bumps a generation counter (``_tx``), and a cache is only served while its generation is current, so a scan, a pick, a
  forgotten folder, a rebuild or an index pass can never leave a stale answer behind. The caches are dropped after
  ``CACHE_TTL_S`` of not being used (one lazily re-armed timer, no polling), when the embedder unloads, and on ``stop``.
  The index file belongs to this process: a change made by another process is not noticed until a write here.
* Cost per file: the three questions the indexer asks for every file (the next file to read, the next blob to embed, the
  files that hold a blob) are each a seek on an index (``files_pending``, ``blobs_embed``, ``files_blob_status``, made by
  migration 2), so the 3,000th document costs what the first did. ``tests/test_filememory_scale.py`` counts SQLite steps
  to keep it so. A query that must stay this way has no ``OR`` on ``embed_model`` and no ``ORDER BY`` on a table it
  filters by another index: either made SQLite read every row.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, NamedTuple, Optional, Sequence

from filememory import extract as xt
from filememory.catalog import Entry, ProjectEntry

log = logging.getLogger("zynx.filememory.store")

CACHE_TTL_S = 180.0                    # a cache nobody used for this long is dropped (the embedder's idle time)
VEC_RESIDENT_MAX_ROWS = 20_000         # more vectors than this are scanned from SQLite in blocks, as before
VEC_F32_MAX_BYTES = 16 * 1024 * 1024   # up to this size the matrix is kept as float32 (no conversion per query)
FTS_SQL = ("CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, content='', contentless_delete=1, "
           "detail=column, tokenize='porter unicode61 remove_diacritics 2')")
_COLS = "id,path,name,ext,size,mtime_ns,attrs,kind,root,status,note,blob"


def _v1(con: sqlite3.Connection) -> None:
    """Version 0 -> 1: every table, created if missing, with any column an older file lacks added."""
    tables = {
        "files": ("CREATE TABLE IF NOT EXISTS files (id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL)",
                  {"root": "TEXT NOT NULL DEFAULT ''", "name": "TEXT NOT NULL DEFAULT ''",
                   "ext": "TEXT NOT NULL DEFAULT ''", "size": "INTEGER NOT NULL DEFAULT 0",
                   "mtime_ns": "INTEGER NOT NULL DEFAULT 0", "attrs": "INTEGER NOT NULL DEFAULT 0",
                   "kind": "TEXT NOT NULL DEFAULT 'other'", "blob": "TEXT", "project_id": "INTEGER",
                   "seen_scan": "INTEGER NOT NULL DEFAULT 0", "status": "TEXT NOT NULL DEFAULT 'pending'",
                   "note": "TEXT NOT NULL DEFAULT ''"}),
        "blobs": ("CREATE TABLE IF NOT EXISTS blobs (hash TEXT PRIMARY KEY)",
                  {"ext": "TEXT", "pages": "INTEGER NOT NULL DEFAULT 0", "chars": "INTEGER NOT NULL DEFAULT 0",
                   "extractor": "TEXT", "extractor_ver": "INTEGER NOT NULL DEFAULT 0", "embed_model": "TEXT",
                   "indexed_at": "TEXT", "error": "TEXT"}),
        "chunks": ("CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, blob TEXT NOT NULL)",
                   {"ord": "INTEGER NOT NULL DEFAULT 0", "start": "INTEGER NOT NULL DEFAULT 0",
                    "end": "INTEGER NOT NULL DEFAULT 0"}),
        "vectors": ("CREATE TABLE IF NOT EXISTS vectors (chunk_id INTEGER PRIMARY KEY)", {"vec": "BLOB"}),   # P2: float16 x dim
        "projects": ("CREATE TABLE IF NOT EXISTS projects (id INTEGER PRIMARY KEY, root TEXT UNIQUE)",
                     {"name": "TEXT", "markers": "TEXT", "langs": "TEXT", "mtime_ns": "INTEGER NOT NULL DEFAULT 0",
                      "names": "TEXT", "base": "TEXT", "blob": "TEXT", "seen_scan": "INTEGER NOT NULL DEFAULT 0"}),
        "aliases": ("CREATE TABLE IF NOT EXISTS aliases (phrase TEXT NOT NULL, blob TEXT NOT NULL, "
                    "PRIMARY KEY (phrase, blob))", {"picks": "INTEGER NOT NULL DEFAULT 1", "last_used": "TEXT"}),
        "meta": ("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY)", {"value": "TEXT"}),
    }
    for table, (create, cols) in tables.items():
        con.execute(create)
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        for col, decl in cols.items():
            if col not in have:
                con.execute(f'ALTER TABLE {table} ADD COLUMN "{col}" {decl}')
    for ddl in ("CREATE INDEX IF NOT EXISTS files_blob ON files(blob)",
                "CREATE INDEX IF NOT EXISTS files_status ON files(status)",
                "CREATE INDEX IF NOT EXISTS files_size ON files(size)",
                "CREATE INDEX IF NOT EXISTS chunks_blob ON chunks(blob)"):
        con.execute(ddl)
    try:
        con.execute(FTS_SQL)
    except sqlite3.OperationalError as e:                   # an SQLite without FTS5: names still work
        log.warning("full-text search unavailable (%s); content search is off", e)


def _v2(con: sqlite3.Connection) -> None:
    """Version 1 -> 2: indexes for the queries that run once per file. Without them each call read (and the embedding
    pass even rewrote) every blob, so indexing slowed down with every document already in the index (3,000 documents
    took over 20 minutes). Data is untouched. ``files_pending`` replaces ``files_status`` (same first column) and
    ``files_blob_status`` replaces ``files_blob``: "the files of this blob that are ok" must be one seek, because with
    two one-column indexes SQLite may pick the ``status`` one and read every ok file for every blob."""
    con.execute("CREATE INDEX IF NOT EXISTS blobs_embed ON blobs(embed_model, indexed_at DESC, hash)")
    con.execute("CREATE INDEX IF NOT EXISTS files_pending ON files(status, mtime_ns)")
    con.execute("CREATE INDEX IF NOT EXISTS files_blob_status ON files(blob, status)")
    con.execute("DROP INDEX IF EXISTS files_status")
    con.execute("DROP INDEX IF EXISTS files_blob")


MIGRATIONS = [_v1, _v2]                 # MIGRATIONS[n] upgrades user_version n to n + 1
LATEST = len(MIGRATIONS)


def migrate(con: sqlite3.Connection) -> int:
    """Upgrade the database to ``LATEST``, one transaction per version. Returns the version it ends at."""
    v = con.execute("PRAGMA user_version").fetchone()[0]
    if v > LATEST:
        raise sqlite3.DatabaseError(f"index.db is version {v}, newer than this Zynx ({LATEST})")
    while v < LATEST:
        con.execute("BEGIN IMMEDIATE")
        try:
            MIGRATIONS[v](con)
            v += 1
            con.execute(f"PRAGMA user_version = {v}")
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise
    return v


class Pending(NamedTuple):
    id: int
    path: str
    ext: str
    size: int
    mtime_ns: int
    attrs: int


class ScanStats(NamedTuple):
    scan_id: int
    new: int
    changed: int
    removed: int
    files: int


class Snapshot:
    """The catalog as the search needs it, held in memory: files, projects and the two meta values that decide whether a
    re-scan is due. ``prep`` is a scratch dict the search fills with data derived from ``rows`` (it dies with the snapshot)."""

    __slots__ = ("rows", "projects", "last_scan", "roots_meta", "gen", "prep", "lock")

    def __init__(self, rows: list, projects: list, last_scan: Optional[float], roots_meta: Optional[str], gen: int) -> None:
        self.rows, self.projects, self.last_scan, self.roots_meta, self.gen = rows, projects, last_scan, roots_meta, gen
        self.prep = None
        self.lock = threading.Lock()


class _VecCache:
    __slots__ = ("ids", "mat", "model", "dim", "gen")

    def __init__(self, ids, mat, model: str, dim: int, gen: int) -> None:
        self.ids, self.mat, self.model, self.dim, self.gen = ids, mat, model, dim, gen


class Store:
    def __init__(self, path: str | Path, *, clock: Callable[[], float] = time.monotonic,
                 timer_factory: Callable[..., threading.Timer] = threading.Timer, cache_ttl_s: float = CACHE_TTL_S) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._con: Optional[sqlite3.Connection] = None
        self._checked = False
        self.fts_ok = True
        self.rebuilt = 0                       # how many times a damaged file was replaced in this process
        # in-memory caches, valid only for the generation they were made in (see ``_tx``)
        self._clock, self._timer_factory, self._ttl = clock, timer_factory, cache_ttl_s
        self._gen_snap = 0                     # bumped by every write that can change the catalog
        self._gen_vec = 0                      # bumped by every write that can change the vectors
        self._snap: Optional[Snapshot] = None
        self._vec: Optional[_VecCache] = None
        self._cache_used = 0.0
        self._cache_timer: Optional[threading.Timer] = None
        self.cache_hits = 0                    # for tests and status: how often the snapshot was served from memory
        self.cache_loads = 0

    # ------------------------------------------------------------ connection

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(self.path), timeout=10, isolation_level=None, check_same_thread=False)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
        except BaseException:
            con.close()                        # an open handle would stop us moving a damaged file aside (Windows)
            raise
        return con

    def _open(self) -> sqlite3.Connection:
        try:
            con = self._connect()
            try:
                if not self._checked:
                    ok = con.execute("PRAGMA quick_check").fetchone()
                    if not ok or ok[0] != "ok":
                        raise sqlite3.DatabaseError("quick_check failed")
                migrate(con)
                self._checked = True
            except BaseException:
                con.close()
                raise
        except sqlite3.OperationalError as e:
            if "locked" in str(e) or "busy" in str(e):
                raise                          # another process has it: not damage
            con = self._replace_damaged(e)
        except sqlite3.DatabaseError as e:
            con = self._replace_damaged(e)
        self.fts_ok = bool(con.execute("SELECT 1 FROM sqlite_master WHERE name='chunks_fts'").fetchone())
        return con

    def _replace_damaged(self, why: Exception) -> sqlite3.Connection:
        log.warning("index.db is damaged or too new (%s): setting it aside as index.db.bad and starting fresh", why)
        salvage = self._salvage_aliases()
        bad = self.path.with_name(self.path.name + ".bad")
        for suffix in ("-wal", "-shm"):
            try:
                self.path.with_name(self.path.name + suffix).unlink()
            except OSError:
                pass
        try:
            os.replace(self.path, bad)
        except OSError:
            try:
                self.path.unlink()
            except OSError:
                pass
        self.rebuilt += 1
        self.drop_caches()
        con = self._connect()
        migrate(con)
        self._checked = True
        if salvage:
            con.executemany("INSERT OR IGNORE INTO aliases(phrase, blob, picks, last_used) VALUES (?,?,?,?)", salvage)
        return con

    def _salvage_aliases(self) -> list[tuple]:
        """What you taught it is small and precious: copy it out of a damaged file if SQLite can still read it."""
        try:
            con = sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True, timeout=2)
            try:
                return [tuple(r) for r in con.execute("SELECT phrase, blob, picks, last_used FROM aliases")]
            finally:
                con.close()
        except Exception:
            return []

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._con is None:
                self._con = self._open()
            yield self._con

    @contextmanager
    def _tx(self, snap: bool = True, vec: bool = True) -> Iterator[sqlite3.Connection]:
        """A write transaction. When it commits, the generation of every cache it may have made stale moves on: ``snap``
        for the catalog snapshot, ``vec`` for the vector matrix. Callers that provably touch neither (the high-frequency
        embedding writes, aliases) say so; every other caller invalidates both, which is always safe."""
        with self._read() as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                yield con
            except BaseException:
                con.execute("ROLLBACK")
                raise
            else:
                con.execute("COMMIT")
                if snap:
                    self._gen_snap += 1
                if vec:
                    self._gen_vec += 1

    def close(self) -> None:
        """Release the file (and its -wal). The next call opens it again, so idle time costs no memory."""
        with self._lock:
            if self._con is not None:
                try:
                    self._con.close()
                finally:
                    self._con = None

    @property
    def is_open(self) -> bool:
        return self._con is not None

    def recover(self) -> None:
        """After a ``DatabaseError`` in the middle of work: drop the connection and re-check the file next time."""
        with self._lock:
            self.close()
            self._checked = False
            self.drop_caches()

    def exists(self) -> bool:
        return self.path.exists()

    # ------------------------------------------------------------ meta, exclusions

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._read() as con:
            r = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
            return r[0] if r else default

    def set_meta(self, key: str, value: str) -> None:
        with self._tx(vec=False) as con:
            con.execute("INSERT INTO meta(key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (key, value))

    def excluded(self) -> list[str]:
        try:
            return [str(p) for p in json.loads(self.get_meta("excluded", "[]") or "[]")]
        except ValueError:
            return []

    def last_scan(self) -> Optional[float]:
        v = self.get_meta("last_scan")
        return float(v) if v else None

    # ------------------------------------------------------------ the catalog

    def snapshot(self) -> list[Entry]:
        """Every file row, straight from the database (see ``cached_snapshot`` for the in-memory form the search uses)."""
        with self._read() as con:
            return self._load_rows(con)

    @staticmethod
    def _load_rows(con: sqlite3.Connection) -> list[Entry]:
        return [Entry(path, name, ext, size, mt, at, kind, root, status, note, blob, fid)
                for fid, path, name, ext, size, mt, at, kind, root, status, note, blob
                in con.execute(f"SELECT {_COLS} FROM files")]

    # ------------------------------------------------------------ in-memory caches

    def peek_snapshot(self) -> Optional[Snapshot]:
        """The cached snapshot if it is still current (nothing written since, file still there), else None. No database."""
        with self._lock:
            s = self._snap
            if s is not None and s.gen == self._gen_snap and self.path.exists():
                self._touch_cache()
                return s
            return None

    def cached_snapshot(self) -> Snapshot:
        """Catalog rows, projects and scan meta, from memory while nothing was written, else read once and kept."""
        with self._lock:
            s = self.peek_snapshot()
            if s is not None:
                self.cache_hits += 1
                return s
            with self._read() as con:
                gen = self._gen_snap
                last = self._meta(con, "last_scan")
                s = Snapshot(self._load_rows(con), self._load_projects(con), float(last) if last else None,
                             self._meta(con, "roots"), gen)
            self._snap = s
            self.cache_loads += 1
            self._touch_cache()
            return s

    def _touch_cache(self) -> None:
        self._cache_used = self._clock()
        if self._cache_timer is None and (self._snap is not None or self._vec is not None):
            t = self._timer_factory(self._ttl, self._on_cache_timer)
            t.daemon = True
            self._cache_timer = t
            t.start()

    def _on_cache_timer(self) -> None:
        with self._lock:
            self._cache_timer = None
            if self._snap is None and self._vec is None:
                return
            left = self._ttl - (self._clock() - self._cache_used)
            if left > 0.05:
                t = self._timer_factory(left, self._on_cache_timer)       # used since: sleep for what is left
                t.daemon = True
                self._cache_timer = t
                t.start()
            else:
                self._snap = self._vec = None

    def drop_vector_cache(self) -> None:
        """Forget the in-memory vector matrix (the embedder calls this when it unloads)."""
        with self._lock:
            self._vec = None

    def drop_caches(self) -> None:
        """Forget every in-memory cache and cancel the timer."""
        with self._lock:
            t, self._cache_timer = self._cache_timer, None
            if t is not None:
                t.cancel()
            self._snap = self._vec = None
            self._gen_snap += 1
            self._gen_vec += 1

    def apply_scan(self, entries: Sequence[Entry], projects: Sequence[ProjectEntry], *, roots: Sequence[str],
                   complete: bool, exclude: Sequence[str] = ()) -> ScanStats:
        """Make the catalog match the disk. Unseen rows are purged only after a complete scan."""
        with self._tx() as con:
            scan_id = int(self._meta(con, "scan_id") or 0) + 1
            existing = {r[0]: r[1:] for r in con.execute("SELECT path,id,size,mtime_ns,attrs FROM files")}
            new, changed, same = [], [], []
            for e in entries:
                old = existing.get(e.path)
                row = (e.root, e.name, e.ext, e.size, e.mtime_ns, e.attrs, e.kind, scan_id, e.status, e.note)
                if old is None:
                    new.append((e.path, *row))
                elif tuple(old[1:]) != (e.size, e.mtime_ns, e.attrs):
                    changed.append((*row, old[0]))
                else:
                    same.append((scan_id, old[0]))
            con.executemany("INSERT INTO files(path,root,name,ext,size,mtime_ns,attrs,kind,seen_scan,status,note) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?,?)", new)
            con.executemany("UPDATE files SET root=?,name=?,ext=?,size=?,mtime_ns=?,attrs=?,kind=?,seen_scan=?,"
                            "status=?,note=?,blob=NULL WHERE id=?", changed)
            con.executemany("UPDATE files SET seen_scan=? WHERE id=?", same)
            removed = 0
            if complete:
                removed += con.execute("DELETE FROM files WHERE seen_scan<>?", (scan_id,)).rowcount
            removed += self._purge_roots(con, roots, exclude)
            self._apply_projects(con, projects, roots, scan_id, complete)
            self._sweep(con)
            self._set_meta(con, "scan_id", str(scan_id))
            self._set_meta(con, "last_scan", str(time.time()))
            self._set_meta(con, "last_scan_complete", "1" if complete else "0")
            if self._meta(con, "extractor_ver") != str(xt.EXTRACTOR_VER):       # the reader improved: read again, lazily
                con.execute("UPDATE files SET status='pending', blob=NULL WHERE kind='doc' AND status IN ('ok','error')")
                self._set_meta(con, "extractor_ver", str(xt.EXTRACTOR_VER))
            return ScanStats(scan_id, len(new), len(changed), removed, len(entries))

    @staticmethod
    def _meta(con: sqlite3.Connection, key: str) -> Optional[str]:
        r = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r[0] if r else None

    @staticmethod
    def _set_meta(con: sqlite3.Connection, key: str, value: str) -> None:
        con.execute("INSERT INTO meta(key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (key, value))

    @staticmethod
    def _purge_roots(con: sqlite3.Connection, roots: Sequence[str], exclude: Sequence[str]) -> int:
        n = 0
        have = [r[0] for r in con.execute("SELECT DISTINCT root FROM files")]
        for r in have:
            if r not in roots:
                n += con.execute("DELETE FROM files WHERE root=?", (r,)).rowcount
        for ex in exclude:
            low = os.path.normcase(os.path.normpath(ex)) + os.sep
            n += con.execute("DELETE FROM files WHERE lower(substr(path,1,?))=?", (len(low), low.lower())).rowcount
        return n

    def _apply_projects(self, con: sqlite3.Connection, projects: Sequence[ProjectEntry], roots: Sequence[str],
                        scan_id: int, complete: bool) -> None:
        import hashlib

        old = {r[0]: (r[1], r[2], r[3]) for r in con.execute("SELECT root,id,mtime_ns,markers FROM projects")}
        for p in projects:
            markers = json.dumps(p.markers)
            blob = "proj:" + hashlib.sha256(os.path.normcase(p.path).encode()).hexdigest()[:16]
            prev = old.get(p.path)
            if prev is None:
                con.execute("INSERT INTO projects(root,name,markers,langs,mtime_ns,names,base,blob,seen_scan) "
                            "VALUES (?,?,?,?,?,?,?,?,?)",
                            (p.path, p.name, markers, json.dumps(p.langs), p.mtime_ns, json.dumps(p.names), p.root, blob,
                             scan_id))
            else:
                con.execute("UPDATE projects SET name=?,markers=?,langs=?,mtime_ns=?,names=?,base=?,blob=?,seen_scan=? "
                            "WHERE id=?", (p.name, markers, json.dumps(p.langs), p.mtime_ns, json.dumps(p.names), p.root,
                                           blob, scan_id, prev[0]))
            if prev is None or prev[1] != p.mtime_ns:
                text = xt.prepare(" ".join([p.name, *p.langs, *p.names, p.readme]))
                self._write_blob(con, blob, "project", xt.Extracted(text, 0, len(text), "project"), xt.chunk_text(text))
        if complete:
            con.execute("DELETE FROM projects WHERE seen_scan<>?", (scan_id,))
        if roots:
            con.execute("DELETE FROM projects WHERE base NOT IN (%s)" % ",".join("?" * len(roots)), tuple(roots))
        else:
            con.execute("DELETE FROM projects")

    def _sweep(self, con: sqlite3.Connection) -> None:
        """Drop text for content no file or project points at any more (an orphan), and the name vectors of gone files."""
        orphans = [r[0] for r in con.execute(
            "SELECT hash FROM blobs WHERE hash NOT IN (SELECT blob FROM files WHERE blob IS NOT NULL) "
            "AND hash NOT IN (SELECT blob FROM projects WHERE blob IS NOT NULL)")]
        for h in orphans:
            self._drop_blob(con, h)
        # Always in the same transaction as the file deletion, so a reused file id can never inherit an old name vector.
        con.execute("DELETE FROM vectors WHERE chunk_id < 0 AND -chunk_id NOT IN (SELECT id FROM files)")

    def _drop_blob(self, con: sqlite3.Connection, h: str) -> None:
        ids = [r[0] for r in con.execute("SELECT id FROM chunks WHERE blob=?", (h,))]
        if ids:
            if self.fts_ok:
                con.executemany("DELETE FROM chunks_fts WHERE rowid=?", [(i,) for i in ids])
            con.executemany("DELETE FROM vectors WHERE chunk_id=?", [(i,) for i in ids])
            con.execute("DELETE FROM chunks WHERE blob=?", (h,))
        con.execute("DELETE FROM blobs WHERE hash=?", (h,))

    def forget_folder(self, folder: str | Path) -> int:
        """Exclude a folder for good and purge what is known about it now. Returns the files removed."""
        norm = os.path.normcase(os.path.normpath(str(folder)))
        with self._tx() as con:
            cur = json.loads(self._meta(con, "excluded") or "[]")
            if norm not in cur:
                cur.append(norm)
            self._set_meta(con, "excluded", json.dumps(cur))
            n = self._purge_roots(con, [r[0] for r in con.execute("SELECT DISTINCT root FROM files")], [norm])
            pre = norm + os.sep
            con.execute("DELETE FROM projects WHERE lower(substr(root,1,?))=?", (len(pre), pre.lower()))
            self._sweep(con)
            return n

    # ------------------------------------------------------------ indexing work

    def next_pending(self) -> Optional[Pending]:
        with self._read() as con:
            r = con.execute("SELECT id,path,ext,size,mtime_ns,attrs FROM files WHERE status='pending' "
                            "ORDER BY mtime_ns DESC LIMIT 1").fetchone()
            return Pending(*r) if r else None

    def pending_count(self) -> int:
        with self._read() as con:
            return con.execute("SELECT count(*) FROM files WHERE status='pending'").fetchone()[0]

    def blob_info(self, h: str) -> Optional[tuple[int, Optional[str]]]:
        """(extractor_ver, error) of an indexed blob, or None."""
        with self._read() as con:
            r = con.execute("SELECT extractor_ver, error FROM blobs WHERE hash=?", (h,)).fetchone()
            return (r[0], r[1]) if r else None

    def save_blob(self, h: str, ext: str, ex: xt.Extracted, chunks: Sequence[xt.Chunk]) -> None:
        with self._tx() as con:
            self._write_blob(con, h, ext, ex, chunks)

    def _write_blob(self, con: sqlite3.Connection, h: str, ext: str, ex: xt.Extracted, chunks: Sequence[xt.Chunk]) -> None:
        self._drop_blob(con, h)
        con.execute("INSERT INTO blobs(hash,ext,pages,chars,extractor,extractor_ver,indexed_at,error) VALUES (?,?,?,?,?,?,?,?)",
                    (h, ext, ex.pages, ex.chars, ex.extractor, ex.ver, time.strftime("%Y-%m-%dT%H:%M:%S"), ex.error))
        for c in chunks:
            cid = con.execute('INSERT INTO chunks(blob,ord,start,"end") VALUES (?,?,?,?)', (h, c.ord, c.start, c.end)).lastrowid
            if self.fts_ok:
                con.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?,?)", (cid, c.text))

    def link(self, file_id: int, blob: Optional[str], status: str, note: str = "") -> None:
        with self._tx() as con:
            con.execute("UPDATE files SET blob=?, status=?, note=? WHERE id=?", (blob, status, note, file_id))

    def set_stat(self, file_id: int, size: int, mtime_ns: int, attrs: int) -> None:
        with self._tx() as con:
            con.execute("UPDATE files SET size=?, mtime_ns=?, attrs=? WHERE id=?", (size, mtime_ns, attrs, file_id))

    def delete_file(self, file_id: int) -> None:
        with self._tx() as con:
            con.execute("DELETE FROM files WHERE id=?", (file_id,))
            self._sweep(con)

    # ------------------------------------------------------------ vectors (P2)

    def ensure_vector_model(self, model_id: str) -> bool:
        """Make ``vectors`` belong to ``model_id``. A different model wipes them (and marks every blob as not embedded),
        so the new model re-embeds lazily. True when something was wiped."""
        with self._tx(snap=False) as con:
            if self._meta(con, "vec_model") == model_id:
                return False
            n = con.execute("DELETE FROM vectors").rowcount
            con.execute("UPDATE blobs SET embed_model=NULL")
            self._set_meta(con, "vec_model", model_id)
            return n > 0

    def vector_model(self) -> Optional[str]:
        return self.get_meta("vec_model")

    def has_vectors(self, model_id: str) -> bool:
        with self._read() as con:
            if self._meta(con, "vec_model") != model_id:
                return False
            return con.execute("SELECT 1 FROM vectors LIMIT 1").fetchone() is not None

    _EMBEDDABLE = "EXISTS (SELECT 1 FROM files f WHERE f.blob=b.hash AND f.status='ok')"

    def embed_job(self, model_id: str, exclude: Sequence[str] = ()) -> Optional[tuple[str, list[tuple[int, int, int, int]],
                                                                                  list[tuple[int, str, int, int]]]]:
        """The next file-backed blob with chunks that have text but no vector: (blob, [(chunk_id, ord, start, end)],
        [(file_id, path, size, mtime_ns)]). Blobs with nothing missing are marked complete on the way. None when done.
        Project blobs are not embedded (their text is not kept anywhere to read again).

        Cost: it looks only at the blobs it walks past (a seek on ``blobs_embed``, newest first), never at the whole table,
        so the 3,000th call costs what the first did. A blob it walks past that has nothing missing is marked complete."""
        skip = f" AND b.hash NOT IN ({','.join('?' * len(exclude))})" if exclude else ""
        with self._tx(snap=False, vec=False) as con:         # only blobs.embed_model changes: neither cache is affected
            for cond, args in self._undone(model_id):
                sql = ("SELECT b.hash FROM blobs b WHERE " + cond + " AND " + self._EMBEDDABLE + skip +
                       " ORDER BY b.indexed_at DESC, b.hash LIMIT 1")
                while True:
                    row = con.execute(sql, (*args, *exclude)).fetchone()
                    if row is None:
                        break
                    h = row[0]
                    chunks = con.execute('SELECT c.id, c.ord, c.start, c."end" FROM chunks c WHERE c.blob=? AND NOT EXISTS '
                                         "(SELECT 1 FROM vectors v WHERE v.chunk_id=c.id) ORDER BY c.ord", (h,)).fetchall()
                    if not chunks:                           # nothing missing: complete (and so out of the next query)
                        con.execute("UPDATE blobs SET embed_model=? WHERE hash=?", (model_id, h))
                        continue
                    # (sorted here, not in SQL: with an ORDER BY the planner preferred the files_pending index, read
                    # every ok file for every call and sorted nothing; a blob has a handful of files at most)
                    files = con.execute("SELECT id, path, size, mtime_ns FROM files WHERE blob=? AND status='ok'",
                                        (h,)).fetchall()
                    files.sort(key=lambda f: -f[3])
                    return h, [tuple(c) for c in chunks], [tuple(f) for f in files]
            return None

    @staticmethod
    def _undone(model_id: str) -> tuple[tuple[str, tuple], ...]:
        """``blobs`` conditions, to try one after the other, that together mean "not marked complete for ``model_id``":
        never marked, or marked by another model. Separate queries rather than one OR so that each is a seek on
        ``blobs_embed`` that already comes in the order wanted (an OR would be sorted every time). Only the first ever
        finds anything in practice: ``ensure_vector_model`` clears the mark of every blob when the model changes."""
        return (("b.embed_model IS NULL", ()), ("b.embed_model<?", (model_id,)), ("b.embed_model>?", (model_id,)))

    def save_vectors(self, model_id: str, rows: Sequence[tuple[int, bytes]]) -> int:
        """Store ``(chunk_id, float16 bytes)`` pairs. A chunk that no longer exists (its file changed while we were
        working) is ignored, and so is a write for a model that is no longer the current one. Returns rows kept."""
        kept = 0
        with self._tx(snap=False) as con:
            if self._meta(con, "vec_model") != model_id:
                return 0
            for cid, vec in rows:
                kept += con.execute("INSERT OR REPLACE INTO vectors(chunk_id, vec) SELECT ?, ? WHERE EXISTS "
                                    "(SELECT 1 FROM chunks WHERE id=?)", (cid, vec, cid)).rowcount
        return kept

    def name_job(self, limit: int) -> list[tuple[int, str]]:
        """Documents whose NAME has no vector yet: [(file_id, name)]. Secret-named files are never included."""
        with self._read() as con:
            return [(r[0], r[1]) for r in con.execute(
                "SELECT f.id, f.name FROM files f WHERE f.kind='doc' AND f.status IN ('ok','skipped','error','pending') "
                "AND NOT EXISTS (SELECT 1 FROM vectors v WHERE v.chunk_id=-f.id) ORDER BY f.mtime_ns DESC LIMIT ?", (limit,))]

    def save_name_vectors(self, model_id: str, rows: Sequence[tuple[int, bytes]]) -> int:
        kept = 0
        with self._tx(snap=False) as con:
            if self._meta(con, "vec_model") != model_id:
                return 0
            for fid, vec in rows:
                kept += con.execute("INSERT OR REPLACE INTO vectors(chunk_id, vec) SELECT ?, ? WHERE EXISTS "
                                    "(SELECT 1 FROM files WHERE id=?)", (-fid, vec, fid)).rowcount
        return kept

    def embed_pending(self, model_id: str, exclude: Sequence[str] = ()) -> bool:
        """Is any chunk (or file name) still waiting for a vector? Cheap: complete blobs are skipped by ``embed_model``."""
        skip = f" AND b.hash NOT IN ({','.join('?' * len(exclude))})" if exclude else ""
        names_sql = ("SELECT 1 FROM files f WHERE f.kind='doc' AND f.status IN ('ok','skipped','error','pending') "
                     "AND NOT EXISTS (SELECT 1 FROM vectors v WHERE v.chunk_id=-f.id)")
        with self._read() as con:
            if self._meta(con, "vec_model") != model_id:        # the vectors are about to be replaced: everything waits
                if con.execute("SELECT 1 FROM chunks c JOIN blobs b ON b.hash=c.blob WHERE " + self._EMBEDDABLE + skip,
                               tuple(exclude)).fetchone():
                    return True
                return con.execute("SELECT 1 FROM files f WHERE f.kind='doc' AND f.status IN ('ok','skipped','error','pending')"
                                   ).fetchone() is not None
            for cond, args in self._undone(model_id):
                if con.execute("SELECT 1 FROM blobs b WHERE " + cond + " AND " + self._EMBEDDABLE + skip +
                               " AND EXISTS (SELECT 1 FROM chunks c WHERE c.blob=b.hash AND "
                               "NOT EXISTS (SELECT 1 FROM vectors v WHERE v.chunk_id=c.id)) LIMIT 1",
                               (*args, *exclude)).fetchone():
                    return True
            return con.execute(names_sql + " LIMIT 1").fetchone() is not None

    def vector_scan(self, qvec, model_id: str, *, dim: int, top: int = 120, block: int = 4096,
                    min_cos: float = 0.0) -> list[tuple[int, float]]:
        """Cosine of ``qvec`` (unit length) against every stored vector. Returns ``(chunk_id, cos)`` best first, at most
        ``top``, none under ``min_cos``; empty when the vectors belong to another model.

        The vectors are kept in memory as ONE numpy matrix (float32 up to 16 MB, else float16 converted ``block`` rows at
        a time: at most about 18 MB for 20,000 vectors) that is rebuilt after any write that could change them and dropped
        by the idle timer / the embedder's unload. Above 20,000 vectors nothing is kept: they are read from SQLite in
        blocks of ``block`` rows, so no decoded copy of the table ever exists."""
        import numpy as np

        with self._read() as con:
            if self._meta(con, "vec_model") != model_id:
                return []
            cache = self._vector_cache(con, model_id, dim)
            if cache is None:
                return self._scan_stream(con, qvec, dim, top, block, min_cos)
            self._touch_cache()
            if len(cache.ids) == 0:
                return []
            q = np.asarray(qvec, dtype=np.float32)
            if cache.mat.dtype == np.float32:
                cos = cache.mat @ q
            else:
                cos = np.empty(len(cache.ids), dtype=np.float32)
                for i in range(0, len(cache.ids), block):
                    cos[i:i + block] = cache.mat[i:i + block].astype(np.float32) @ q
            return self._top(cache.ids, cos, top, min_cos)

    @staticmethod
    def _top(ids, cos, top: int, min_cos: float) -> list[tuple[int, float]]:
        import numpy as np

        keep = np.nonzero(cos >= min_cos)[0]
        if keep.size == 0:
            return []
        if keep.size > top:
            keep = keep[np.argpartition(-cos[keep], top - 1)[:top]]
        order = keep[np.argsort(-cos[keep], kind="stable")]
        return [(int(ids[i]), float(cos[i])) for i in order]

    def _vector_cache(self, con: sqlite3.Connection, model_id: str, dim: int) -> Optional[_VecCache]:
        """The resident matrix for the current generation (built now if needed), or None when there are too many rows."""
        import numpy as np

        c = self._vec
        if c is not None and c.gen == self._gen_vec and c.model == model_id and c.dim == dim:
            return c
        self._vec = None
        n = con.execute("SELECT count(*) FROM vectors").fetchone()[0]
        if n > VEC_RESIDENT_MAX_ROWS:
            return None
        dtype = np.float32 if n * dim * 4 <= VEC_F32_MAX_BYTES else np.float16
        ids = np.empty(n, dtype=np.int64)
        mat = np.empty((n, dim), dtype=dtype)
        k = 0
        cur = con.execute("SELECT chunk_id, vec FROM vectors")
        while True:
            rows = cur.fetchmany(4096)
            if not rows:
                break
            good = [r for r in rows if r[1] is not None and len(r[1]) == dim * 2]
            if not good:
                continue
            m = len(good)
            ids[k:k + m] = np.fromiter((r[0] for r in good), dtype=np.int64, count=m)
            mat[k:k + m] = np.frombuffer(b"".join(r[1] for r in good), dtype=np.float16).reshape(m, dim)
            k += m
        c = _VecCache(ids[:k], mat[:k], model_id, dim, self._gen_vec)
        self._vec = c
        return c

    def _scan_stream(self, con: sqlite3.Connection, qvec, dim: int, top: int, block: int, min_cos: float):
        import numpy as np

        best_ids = np.zeros(0, dtype=np.int64)
        best_cos = np.zeros(0, dtype=np.float32)
        cur = con.execute("SELECT chunk_id, vec FROM vectors")
        while True:
            rows = cur.fetchmany(block)
            if not rows:
                break
            want = dim * 2
            good = [r for r in rows if r[1] is not None and len(r[1]) == want]
            if not good:
                continue
            ids = np.fromiter((r[0] for r in good), dtype=np.int64, count=len(good))
            mat = np.frombuffer(b"".join(r[1] for r in good), dtype=np.float16).reshape(len(good), dim)
            cos = mat.astype(np.float32) @ qvec.astype(np.float32)
            keep = cos >= min_cos
            if not keep.any():
                continue
            best_ids = np.concatenate([best_ids, ids[keep]])
            best_cos = np.concatenate([best_cos, cos[keep]])
            if len(best_cos) > top * 4:                    # keep the working set small between blocks
                sel = np.argpartition(-best_cos, top - 1)[:top]
                best_ids, best_cos = best_ids[sel], best_cos[sel]
        order = np.argsort(-best_cos)[:top]
        return [(int(best_ids[i]), float(best_cos[i])) for i in order]

    def owners(self, chunk_ids: Sequence[int]) -> dict[int, str]:
        """{chunk_id: blob} for positive ids."""
        out: dict[int, str] = {}
        ids = [i for i in chunk_ids if i > 0]
        with self._read() as con:
            for i in range(0, len(ids), 400):
                part = ids[i:i + 400]
                out.update(con.execute("SELECT id, blob FROM chunks WHERE id IN (%s)" % ",".join("?" * len(part)), part))
        return out

    # ------------------------------------------------------------ search

    def fts_blobs(self, expr: str, limit: int = 300) -> dict[str, float]:
        """{blob: relevance} for an FTS5 expression (higher is better; the best chunk of each blob counts)."""
        with self._read() as con:
            if not self.fts_ok:
                return {}
            try:
                rows = con.execute("SELECT rowid, bm25(chunks_fts) FROM chunks_fts WHERE chunks_fts MATCH ? "
                                   "ORDER BY bm25(chunks_fts) LIMIT ?", (expr, limit)).fetchall()
            except sqlite3.OperationalError:
                return {}
            out: dict[str, float] = {}
            for i in range(0, len(rows), 400):
                part = rows[i:i + 400]
                owner = dict(con.execute("SELECT id, blob FROM chunks WHERE id IN (%s)" % ",".join("?" * len(part)),
                                         [r[0] for r in part]))
                for rid, score in part:
                    b = owner.get(rid)
                    if b is not None:
                        out[b] = max(out.get(b, float("-inf")), -float(score))
            return out

    def projects(self) -> list[dict]:
        with self._read() as con:
            return self._load_projects(con)

    @staticmethod
    def _load_projects(con: sqlite3.Connection) -> list[dict]:
        out = []
        for rid, root, name, markers, langs, names_, base, blob in con.execute(
                "SELECT id,root,name,markers,langs,names,base,blob FROM projects"):
            out.append({"id": rid, "path": root, "name": name, "markers": json.loads(markers or "[]"),
                        "langs": json.loads(langs or "{}"), "names": json.loads(names_ or "[]"), "root": base,
                        "blob": blob})
        return out

    # ------------------------------------------------------------ aliases (what you called things)

    def record_alias(self, phrase: str, blobs: Sequence[str]) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        with self._tx(snap=False, vec=False) as con:         # aliases are read fresh by every search
            for b in blobs:
                con.execute("INSERT INTO aliases(phrase,blob,picks,last_used) VALUES (?,?,1,?) "
                            "ON CONFLICT(phrase,blob) DO UPDATE SET picks=picks+1, last_used=excluded.last_used",
                            (phrase, b, now))

    def aliases(self) -> list[tuple[str, str, int]]:
        with self._read() as con:
            return [(p, b, n) for p, b, n in con.execute("SELECT phrase, blob, picks FROM aliases")]

    # ------------------------------------------------------------ housekeeping

    def reset_content(self) -> None:
        """Forget every file and all text; keep what you taught it (aliases) and the folders you excluded."""
        with self._tx() as con:
            for t in ("files", "projects", "blobs", "chunks", "vectors"):
                con.execute(f"DELETE FROM {t}")
            if self.fts_ok:
                con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('delete-all')")
            con.execute("DELETE FROM meta WHERE key NOT IN ('excluded')")
        try:
            with self._read() as con:
                con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.DatabaseError:
            pass

    def rebuild(self) -> None:
        """Start the index again from nothing (the catalog refills at the next scan)."""
        self.reset_content()

    def status(self, model_id: Optional[str] = None) -> dict:
        """Counters for the index. ``model_id`` (the embedder's) lets it report the vectors that count for that model."""
        with self._read() as con:
            q = lambda sql: con.execute(sql).fetchone()[0]       # noqa: E731
            last = self._meta(con, "last_scan")
            # P2 counters: chunks of file-backed blobs with / without a vector, and file names with a vector.
            backed = "c.blob IN (SELECT blob FROM files WHERE status='ok' AND blob IS NOT NULL)"
            mine = model_id is not None and self._meta(con, "vec_model") == model_id
            total_chunks = q(f"SELECT count(*) FROM chunks c WHERE {backed}")
            embedded = q(f"SELECT count(*) FROM chunks c WHERE {backed} AND EXISTS "
                         "(SELECT 1 FROM vectors v WHERE v.chunk_id=c.id)") if mine else 0
            names_done = q("SELECT count(*) FROM vectors WHERE chunk_id<0") if mine else 0
            size = 0
            for suffix in ("", "-wal"):
                try:
                    size += self.path.with_name(self.path.name + suffix).stat().st_size
                except OSError:
                    pass
            return {
                "catalogued": q("SELECT count(*) FROM files"),
                "indexed": q("SELECT count(*) FROM files WHERE kind='doc' AND status='ok'"),
                "waiting": q("SELECT count(*) FROM files WHERE status='pending'"),
                "errors": q("SELECT count(*) FROM files WHERE status='error'"),
                "skipped": q("SELECT count(*) FROM files WHERE status='skipped'"),
                "secret": q("SELECT count(*) FROM files WHERE status='secret'"),
                "projects": q("SELECT count(*) FROM projects"),
                "chunks": q("SELECT count(*) FROM chunks"),
                "embedded": embedded,
                "embed_waiting": total_chunks - embedded,
                "names_embedded": names_done,
                "last_scan": float(last) if last else None,
                "db_bytes": size,
                "fts": self.fts_ok,
                "version": q("PRAGMA user_version"),
            }
