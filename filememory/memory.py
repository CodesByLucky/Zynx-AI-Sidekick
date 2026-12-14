"""``FileMemory``: the one object the rest of Zynx talks to (``filememory.get()``).

It ties the catalog, the index, the indexer and the search together, reads the ``filememory`` config block, and keeps
the privacy rule in one place: ``cloud_line`` and the ``cloud`` half of ``render`` hold names, sizes, folders and how
a file matched; the ``local`` half may hold paths and snippets re-read from the files.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, NamedTuple, Optional, Sequence

from filememory import catalog, embed, names, search, settings
from filememory.catalog import Entry, ProjectEntry, ScanState
from filememory.indexer import Indexer, Progress, gate_reason
from filememory.search import Hit, SearchResult
from filememory.store import Snapshot, Store

log = logging.getLogger("zynx.filememory")

STALE_S = 300.0                 # a search re-scans the catalog when the last scan is older than this (about 1 s)
EMPTY_RESCAN_AFTER_S = 10.0     # a search that finds nothing re-scans once if the last scan is older than this


class CatalogView(NamedTuple):
    """What a search works on: the files and projects, whether they came from the index, and (when they did) the cached
    ``Snapshot`` they belong to, which carries data the search derived from them once."""

    rows: list
    projects: list
    persisted: bool
    snap: Optional[Snapshot] = None


class FileMemory:
    def __init__(self, data_dir: str | Path, *, gate: Optional[Callable[[], bool]] = None, embedder=None) -> None:
        self.path = Path(data_dir) / "index.db"
        self.store = Store(self.path)
        # P2: the in-process sentence embedder (loads lazily, unloads when idle). Without its model file (see
        # scripts/get_embedder.py) it reports unavailable and everything works as before, by names and words.
        self.embedder = embedder if embedder is not None else embed.Embedder(Path(data_dir) / "models" / "embed")
        hooks = getattr(self.embedder, "on_unload", None)
        if isinstance(hooks, list):
            hooks.append(self.store.drop_vector_cache)      # the vector matrix leaves memory together with the model
        self.indexer = Indexer(self, gate=gate)

    # ------------------------------------------------------------ settings

    def enabled(self) -> bool:
        return settings.enabled()

    def roots(self) -> list[Path]:
        return settings.roots()

    def exclude_paths(self) -> list[str]:
        out = settings.exclude_paths()
        if self.store.exists():
            try:
                out += self.store.excluded()
            except sqlite3.Error:
                pass
        return out

    # ------------------------------------------------------------ the catalog

    def apply_scan(self, entries: Sequence[Entry], projects: Sequence[ProjectEntry], state: ScanState) -> None:
        roots = [str(r) for r in self.roots()]
        self.store.apply_scan(entries, projects, roots=roots, complete=state.complete, exclude=self.exclude_paths())
        self.store.set_meta("roots", json.dumps(roots))

    def scan_now(self) -> catalog.ScanResult:
        """Scan the folders now (about 1 s for 5,000 files) and update the catalog."""
        roots = [str(r) for r in self.roots()]
        res = catalog.scan(roots, exclude=self.exclude_paths(), protected=[str(p) for p in settings.protected()])
        self.apply_scan(res.entries, res.projects, res.state)
        return res

    def _catalog_age(self) -> float:
        """Seconds since the stored catalog was made (0 when it is a live scan or the feature is off)."""
        if not self.enabled() or not self.store.exists():
            return 0.0
        try:
            last = self.store.last_scan()
        except sqlite3.Error:
            return 0.0
        return time.time() - last if last else 0.0

    def catalog_rows(self, max_age_s: float = STALE_S) -> tuple[list[Entry], list[dict], bool]:
        """(files, projects, from_the_index). Re-scans first when the stored catalog is older than ``max_age_s``.

        With the feature off, or if the database is unusable, it is a live scan that touches no database.
        """
        v = self.catalog_view(max_age_s)
        return v.rows, v.projects, v.persisted

    def catalog_view(self, max_age_s: float = STALE_S) -> CatalogView:
        """Like ``catalog_rows`` but also hands back the in-memory snapshot, which is reused until something is written."""
        roots = [str(r) for r in self.roots()]
        if not roots:
            return CatalogView([], [], False)
        if self.enabled():
            try:
                snap: Optional[Snapshot] = None
                fresh = False
                if self.store.exists():
                    snap = self.store.peek_snapshot()                  # in memory: no database is opened at all
                    last, roots_meta = (snap.last_scan, snap.roots_meta) if snap else (
                        self.store.last_scan(), self.store.get_meta("roots"))
                    fresh = last is not None and time.time() - last <= max_age_s and roots_meta == json.dumps(roots)
                if not fresh:
                    self.scan_now()
                    snap = None
                snap = snap or self.store.cached_snapshot()
                return CatalogView(snap.rows, snap.projects, True, snap)
            except sqlite3.Error:
                log.warning("index.db could not be used; searching by name only", exc_info=True)
                self.store.recover()
        res = catalog.scan(roots, exclude=settings.exclude_paths(), protected=[str(p) for p in settings.protected()])
        projects = [{"path": p.path, "name": p.name, "root": p.root, "blob": None} for p in res.projects]
        return CatalogView(res.entries, projects, False)

    # ------------------------------------------------------------ search

    def search(self, query: str, ext: Optional[str] = None, folder: Optional[str] = None, limit: int = 10, *,
               include_projects: bool = False) -> SearchResult:
        try:
            res = search.search(query, ext, folder, limit, mem=self, include_projects=include_projects)
            if not res.hits and not res.error and not res.query.empty and self._catalog_age() >= EMPTY_RESCAN_AFTER_S:
                self.scan_now()                         # nothing found: the file may be brand new, look once more
                res = search.search(query, ext, folder, limit, mem=self, include_projects=include_projects)
            return res
        finally:
            if not self.indexer.running:
                self.store.close()                      # nothing else is using it: idle memory stays near zero

    def snippet(self, path: str, query: str, max_chars: int = 300) -> Optional[str]:
        """A passage around the query words, re-read from the file now. For ``local_view`` only; never stored."""
        return search.snippet(self, path, query, max_chars)

    def cloud_line(self, hit: Hit) -> str:
        """``CV.pdf, 212 KB, Documents\\Jobs (matched by content)``: name, size, folder, match kind. Never text."""
        return search.cloud_line(hit, [str(r) for r in self.roots()])

    def render(self, result: SearchResult, max_snippets: int = 3) -> tuple[str, str]:
        """(cloud_view, local_view) for a ``find_files`` result.

        cloud: ``Best match: CV.pdf, 212 KB, Documents\\Jobs (matched by content). Also: ...`` or, when
        ``need_choice``, ``I'm not sure which one you mean. Top matches: 1) ...; 2) ...; 3) ...``, or, when the result is
        not ``confident`` (only a weak likeness in meaning: no name, no word of the text, no learned alias),
        ``I'm not sure, nothing fits clearly. Closest by meaning: 1) ...`` (three names at most).
        local: full paths with size and date, other copies, and a re-read snippet for content matches.
        """
        hits = result.hits
        if not hits:
            return "No files found.", "No files found."
        roots = [str(r) for r in self.roots()]
        lines = [search.cloud_line(h, roots) for h in hits]
        if not getattr(result, "confident", True):
            cloud = "I'm not sure, nothing fits clearly. Closest by meaning: " + "; ".join(
                f"{i}) {line}" for i, line in enumerate(lines[:search.MAX_WEAK_HITS], 1))
            max_snippets = 0                                   # nothing to quote: the words are not in these files
        elif result.need_choice:
            cloud = "I'm not sure which one you mean. Top matches: " + "; ".join(
                f"{i}) {line}" for i, line in enumerate(lines[:3], 1))
        else:
            cloud = f"Best match: {lines[0]}."
            if len(lines) > 1:
                cloud += " Also: " + "; ".join(lines[1:5])
            if result.total > min(len(lines), 5):
                cloud += f"; and {result.total - min(len(lines), 5)} more"
        local: list[str] = []
        shown = 0
        for h in hits:
            when = datetime.fromtimestamp(h.mtime).strftime("%Y-%m-%d %H:%M") if h.mtime else ""
            what = "project folder" if h.kind == "project" else search.human(h.size)
            local.append(f"{h.path}  ({what}{', ' + when if when else ''})")
            local.extend(f"    also: {c}" for c in h.copies)
            if h.match != "name" and h.kind != "project" and shown < max_snippets:
                shown += 1
                s = self.snippet(h.path, result.query.raw)
                if s:
                    local.append(f"    ...{s}")
        return cloud, "\n".join(local)

    def record_pick(self, phrase: str, path: str) -> bool:
        """Remember that "<phrase>" meant this file (a learned alias, local only). Next time it wins."""
        key = names.alias_key(names.parse(names.cap_query(phrase)))
        p = Path(path)
        if not key or not self.enabled() or names.secret_name(p.name):
            return False
        try:
            rp = p.resolve()
        except (OSError, RuntimeError, ValueError):
            return False
        roots = self.roots()
        if not any(rp.is_relative_to(r) for r in roots) or not rp.is_file():
            return False
        if names.secret_path(str(rp), [str(r) for r in roots]):
            return False                                       # a secret-looking folder: not remembered, not opened
        targets = ["path:" + search._norm(str(rp))]            # by place, for a file that is not indexed yet
        if names.kind_of_ext(names.ext_of(rp.name)) == "doc" and not catalog.is_offline(str(rp)):   # (online-only: no download)
            h = catalog.content_hash(str(rp))
            if h:
                targets.append(h)
        self.store.record_alias(key, targets)
        return True

    def forget_folder(self, folder: str | Path) -> int:
        """Exclude a folder for good and purge what is known about it at once. Returns the files removed."""
        try:
            rp = Path(folder).resolve()
        except (OSError, RuntimeError, ValueError):
            return 0
        if not any(rp.is_relative_to(r) for r in self.roots()):
            return 0
        return self.store.forget_folder(rp)

    # ------------------------------------------------------------ the indexer

    def start(self) -> None:
        if self.enabled():
            self.indexer.start()

    def stop(self) -> None:
        self.indexer.stop()
        self.embedder.unload()
        self.store.drop_caches()

    def pause(self) -> None:
        self.indexer.pause()

    def resume(self) -> None:
        self.indexer.resume()

    def rebuild(self) -> None:
        self.indexer.rebuild()

    def index_now(self, seconds: float = 60.0, unit_ms: float = 200.0) -> Progress:
        """Index in the foreground, ignoring the gate, until nothing is left or ``seconds`` pass. For tools and tests."""
        end = time.monotonic() + seconds
        total = Progress()
        while time.monotonic() < end:
            p = self.indexer.run_once(unit_ms)
            total.files += p.files
            total.steps += p.steps
            total.more = p.more
            if not p.more:
                break
        return total

    # ------------------------------------------------------------ status

    def status(self) -> dict:
        base = {"enabled": self.enabled(), "running": self.indexer.running, "paused": self.indexer.paused,
                "gate": None, "catalogued": 0, "indexed": 0, "waiting": 0, "errors": 0, "last_scan": None,
                "db_bytes": 0, "embedded": 0, "embed_waiting": 0, "names_embedded": 0,
                "semantic": self.indexer.embed_status()}
        if not self.enabled() or not self.store.exists():
            return base
        base["gate"] = gate_reason()
        try:
            base.update(self.store.status(self.embedder.model_id))
        except sqlite3.Error:
            base["errors"] = -1
        return base

    def status_line(self) -> str:
        s = self.status()
        if not s["enabled"]:
            return "File memory: off."
        ago = "never" if not s["last_scan"] else f"{max(0, time.time() - s['last_scan']) / 60:.0f} min ago"
        extra = " (paused)" if s["paused"] else ""
        return (f"File memory: {s['indexed']} documents indexed, {s['waiting']} waiting, {s['errors']} errors; "
                f"last scan {ago}; index {s['db_bytes'] / 1048576:.1f} MB{extra}.")
