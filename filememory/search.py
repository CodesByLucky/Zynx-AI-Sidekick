"""File memory P0 + P1 ranking: which file does the owner mean?

Candidates come from four places: words in the file name (and its folders), synonyms (resume = cv = biodata...),
words in the indexed text (SQLite FTS5, BM25) and aliases (what the owner picked before). They are fused by
reciprocal-rank fusion, nudged by folder, recency, kind word and alias, and exact copies count once.

Scores are on one scale: rank 1 in one list is about 0.98, rank 1 in both is about 1.97; the nudges are a few hundredths,
the kind word is 0.5 and a learned alias is 3.0 (so a pick you made once wins next time). ``need_choice`` is true when the
top two are within ``CHOICE_MARGIN`` of each other: close enough that guessing would be a coin flip, so ask the owner.

Word coverage. Rank fusion only sees ORDER, so a file that holds all of "cybersecurity resume" and one that holds only
"cybersecurity" can end up a hair apart (and meaning can put the second first). So a query with two or more ideas also
adds ``COVERAGE_WEIGHT`` x (how much of the query a file holds: name 1.0, folder 0.5, text 0.7 per idea) to every file
that holds EVERY idea; a file with only some gets nothing, so one stray word of a plain-language question never beats
the file that means it. Coverage also decides whether to ask: when one of the next hits holds as many ideas as the first
and is not far behind (``RIVAL_MARGIN``), they are two equally good matches (two CVs for "resume") and the owner is asked;
a hit that holds clearly more ideas than the rest is answered without a card. A learned alias is a decision, never asked.

The meaning search (P2) is one more list in that fusion: ``rank()`` fuses ANY number of named, ordered lists, so the
"vector" list (best cosine per file group) is one more entry in ``sources`` and one weight. The query is embedded in this
process (``filememory.embed``), compared with the stored chunk vectors and file-name vectors in blocks (never a resident
decoded copy), and only strong matches count (``VEC_MIN_COS``, and within ``VEC_BAND`` of the best one). With no model,
no vectors or any error in that path the list is empty and the search is exactly the P0 + P1 search. With meaning in
play a file can score in four lists (name, words, meaning of its text, meaning of its name) plus nudges, so totals reach
about 5; a learned alias (3.0, on top of whatever the file earns) still puts a picked file first by more than 1.0.

Speed: a search over the stored catalog (5,600 files) does no per-file work that a previous search did not already do. The
rows come from the store's in-memory snapshot, and everything derived from them (lower-cased names joined into one string
for a C-speed substring scan, name words, copies by size, rows by blob / id / path) is computed once per snapshot, lazily,
in ``_Prep``. ``USE_PREP = False`` runs the original per-file loops instead; both give identical results (tested).

Privacy: ``Hit`` and ``cloud_line`` hold the name, size, folder and how it matched, never text. File text leaves this
package in exactly one place, ``snippet()``, which re-reads the original file for ``local_view``.
"""
from __future__ import annotations

import bisect
import itertools
import logging
import os
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Hashable, Mapping, Optional, Sequence

from filememory import catalog, extract, names, settings
from filememory.catalog import Entry

if TYPE_CHECKING:
    from filememory.memory import FileMemory

log = logging.getLogger("zynx.filememory.search")

RRF_K = 60
RRF_SCALE = 60.0               # makes rank 1 in one list score 60/61, about 0.98
CHOICE_MARGIN = 0.12           # top two closer than this => ask. One list rank apart is ~0.016, a folder step 0.04.
FOLDER_PRIOR = {"documents": 0.04, "desktop": 0.02, "downloads": 0.0}
FOLDER_DEFAULT = 0.01
RECENCY_MAX, RECENCY_HALF_LIFE_DAYS = 0.06, 180.0
KIND_BOOST = 0.5               # a kind word ("spreadsheet") prefers files of that kind
ALIAS_EXACT, ALIAS_PARTIAL = 3.0, 1.0
VEC_WEIGHT = 1.0              # weight of the meaning list in the fusion (names and words are 1.0 each)
TITLE_WEIGHT = 1.0            # ... and of the "file name means" list (it helped a little on the synthetic set: +1 top-1)
VEC_MIN_COS = 0.50            # a chunk or name this similar to the query counts at all (bge-small: unrelated text is < 0.5)
VEC_BAND = 0.10               # ... and only if within this of the best match, so a weak tail never adds noise
VEC_BOOST = 0.9               # extra score for a strong match, scaled by how far above VEC_MIN_COS it is (cosine-aware)
NAME_WEIGHT, CONTENT_WEIGHT = 1.0, 1.0
NAME_FULL_WEIGHT = 3.0        # name weight once meaning is in play AND some file's name holds every word of the query:
                              # "web cv" must stay with CV_web.pdf however close a cover letter is in meaning
GIBBERISH_LETTERS_PER_PIECE = 2.1   # a query this fragmented by the model's vocabulary (letters per word piece) is not words
VEC_SURE = 0.60               # a top hit found ONLY by meaning with less cosine than this is a guess: ask the owner
VEC_TOP_ROWS = 120            # nearest vectors fetched ...
VEC_GROUPS = 30               # ... and grouped into at most this many blobs / file names
SNIPPET_DEADLINE_S = 3.0      # re-reading a file for a passage gives up (None) after this long
MAX_WEAK_HITS = 3             # a result that is only a weak guess shows its few closest files, not ten
# Word coverage: how many of the query's ideas (word groups) a file holds in its name, folders or text. Rank fusion only
# sees ORDER, so "holds both words" and "holds one" can end up a hair apart; this adds the difference back as a score.
COVER_NAME, COVER_FOLDER, COVER_TEXT = 1.0, 0.5, 0.7     # what one idea is worth when found in the name / a folder / the text
COVERAGE_WEIGHT = 3.0         # added to a file that holds EVERY idea (scaled by where: all in the name = 1.0). One stray word of
                              # several earns nothing: a question in plain words ("what I spend monthly") shares a word or two
                              # with files that are not the answer, and meaning has to be able to beat them.
COVERAGE_MIN_IDEAS = 2        # ... and only when the query HAS several ideas ("all or some" needs two)
COVERAGE_TIE = 0.2            # coverage this close counts as the same ("in the name" 1.0 vs "in the text" 0.7 is not close)
RIVALS = 2                    # the next hits (after the first) checked for "just as good a match"
RIVAL_MARGIN = 1.5            # ... when they hold as many ideas and are within this score: ask, do not guess
PROJECT_WORDS = frozenset({"project", "repo", "repository", "codebase"})   # type words of a project row (stemmed)
PROJECT_PENALTY = 0.25        # a code folder ranks behind a file of the same strength unless the query says "project"
LISTING_SECRET_PENALTY = 0.5    # in a list with no search word (only a folder, a type) secret-looking files come last
NO_HASH_STATUS = frozenset({"secret", "skipped"})   # never read for "is it a copy?": secret-looking, online-only, too big
USE_PREP = True               # False: the original per-file loops (kept as the reference the tests compare against)
MAX_NAME_CANDIDATES = 300
MAX_GROUP_CANDIDATES = 60      # name matches that are compared for exact copies (the newest of the best-scoring)
MAX_CONTENT_CANDIDATES = 100
MAX_PEERS = 20                 # same-size files hashed per candidate when looking for exact copies
MAX_ALIAS_HASHES = 20          # unindexed candidates hashed to recognise a file you picked before
MAX_HASHES = 80                # files read for hashing in one search, whatever the number of candidates
SNIPPET_MATCHES = 200


@dataclass
class Hit:
    path: str
    name: str
    size: int
    mtime: float
    folder_display: str                       # Documents\Jobs : the form a cloud model may see
    match: str                                # name | content | both
    score: float
    copies: list[str] = field(default_factory=list)       # exact copies elsewhere (the hit's own path is not in it)
    snippet: Optional[str] = None             # only ever filled for local_view
    kind: str = "doc"                         # doc | image | code | archive | media | other | project (a code folder)
    coverage: float = 0.0                     # share of the query's ideas found in the name / folders / text (0..1)


@dataclass
class SearchResult:
    hits: list[Hit]
    need_choice: bool
    query: names.Query
    total: int = 0                            # groups found before the limit
    error: Optional[str] = None
    confident: bool = True                    # False: nothing fits clearly (found only by meaning, below ``VEC_SURE``)


# ------------------------------------------------------------------ small helpers

def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def _norm(p: str) -> str:
    return os.path.normcase(os.path.normpath(p))


def _under(path: str, base: str) -> bool:
    return path == base or path.startswith(base.rstrip(os.sep) + os.sep)


def display_folder(path: str, roots: Sequence[str]) -> str:
    """The folder as a cloud model may see it, relative to the parent of its root: Documents\\Jobs."""
    parent = os.path.dirname(path)
    np_ = _norm(parent)
    for r in roots:
        if _under(np_, _norm(r)):
            return parent[len(os.path.dirname(r.rstrip(os.sep))):].lstrip(os.sep)
    return os.path.basename(parent)


def _root_prior(root: str) -> float:
    return FOLDER_PRIOR.get(os.path.basename(root.rstrip(os.sep)).lower(), FOLDER_DEFAULT)


def _resolve_folder(folder: str, roots: Sequence[str]) -> Optional[str]:
    f = folder.strip()
    for r in roots:
        if os.path.basename(r.rstrip(os.sep)).casefold() == f.casefold():
            return _norm(r)
    try:
        p = _norm(str(Path(f).expanduser().resolve()))
    except (OSError, RuntimeError, ValueError):
        return None
    if any(_under(p, _norm(str(x))) for x in settings.protected()):
        return None                                        # the Zynx folder is never searched
    return p if any(_under(p, _norm(r)) for r in roots) else None


def _fts_expr(group: names.Group) -> str:
    parts = []
    for alt in group:
        terms = [f'"{t}"' for t in alt]
        parts.append(terms[0] if len(terms) == 1 else "(" + " AND ".join(terms) + ")")
    return " OR ".join(parts)


def rank(sources: Mapping[str, Sequence[tuple[Hashable, float]]], *, weights: Optional[Mapping[str, float]] = None,
         boosts: Optional[Mapping[Hashable, float]] = None, k: int = RRF_K) -> dict[Hashable, float]:
    """Reciprocal-rank fusion. ``sources`` maps a source name to ``(key, score)`` pairs, best first; equal scores share a
    rank. ``weights`` scales a source, ``boosts`` adds a flat amount to a key. Returns ``{key: fused score}``."""
    out: dict[Hashable, float] = defaultdict(float)
    for name, items in sources.items():
        w = (weights or {}).get(name, 1.0)
        last: Optional[float] = None
        pos_rank = 0
        for pos, (key, score) in enumerate(items, 1):
            if last is None or score != last:
                pos_rank, last = pos, score
            out[key] += w * RRF_SCALE / (k + pos_rank)
    for key, b in (boosts or {}).items():
        out[key] += b
    return dict(out)


# ------------------------------------------------------------------ names

def _is_project_word(g: names.Group) -> bool:
    return len(g) == 1 and len(g[0]) == 1 and g[0][0] in PROJECT_WORDS


def _name_info(e: Entry, q: names.Query, ntoks: Optional[list[str]] = None,
               dtoks_of: Optional[Callable[[], list[str]]] = None) -> Optional[tuple[float, bool, tuple[float, ...]]]:
    """(name score, every idea found in the file name, per idea: 1.0 name / 0.5 folder / 0.0) or None when nothing in
    name or folders matches. ``ntoks`` / ``dtoks_of`` let the caller hand in words it already worked out for this file.
    A project row is a folder: "project" / "repo" in the query is its own type word, so it counts as found."""
    groups = q.groups
    ntoks = ntoks if ntoks is not None else names.name_tokens(e.name)
    in_name = [names.group_matches(g, ntoks) for g in groups]
    words = [_is_project_word(g) for g in groups] if e.kind == "project" else []
    real = in_name                                        # (what the name itself says, before a project's type words count)
    if words:
        in_name = [hit or w for hit, w in zip(in_name, words)]
    n_name = sum(in_name)
    in_dir = [False] * len(groups)
    if n_name < len(groups):
        if dtoks_of is not None:
            dtoks = dtoks_of()
        else:
            rel = e.path[len(e.root):].lstrip(os.sep) if e.path.startswith(e.root) else ""
            dtoks = names.tokenize(os.path.dirname(rel))
        if dtoks:
            in_dir = [not hit and names.group_matches(g, dtoks) for g, hit in zip(groups, in_name)]
    n_dir = sum(in_dir)
    if not n_name and not n_dir:
        return None
    if words and not all(words) and not any((a or b) and not w for a, b, w in zip(real, in_dir, words)):
        return None                                       # only "project" fits: that says nothing about THIS folder
    score = (n_name + 0.5 * n_dir) / len(groups) + 0.01 * n_name / max(1, len(ntoks))
    per = tuple(COVER_NAME if a else COVER_FOLDER if b else 0.0 for a, b in zip(in_name, in_dir))
    return score, n_name == len(groups), per


def _coverage(n_ideas: int, ninfo: Sequence[tuple[float, bool, tuple[float, ...]]], text_mask: int,
              alias: float) -> tuple[float, bool]:
    """(share 0..1 of the query's ideas a file holds, whether it holds every one). Each idea counts for what its best
    place is worth (name 1.0, a folder 0.5, the text 0.7). A learned alias for exactly these words means the owner
    already said "this one"."""
    if not n_ideas:
        return 0.0, False
    if alias >= ALIAS_EXACT:
        return 1.0, True
    got = [0.0] * n_ideas
    for _s, _f, per in ninfo:
        for i, w in enumerate(per):
            if w > got[i]:
                got[i] = w
    if text_mask:
        for i in range(n_ideas):
            if text_mask >> i & 1 and got[i] < COVER_TEXT:
                got[i] = COVER_TEXT
    return sum(got) / n_ideas, all(got)


# ------------------------------------------------------------------ per-snapshot data

class _Prep:
    """Data derived from one catalog snapshot, computed the first time a search needs it and kept with the snapshot (so it
    is dropped with it, and a write can never leave it stale). Safe to share between threads: every piece is built once
    under a lock or is a plain dict that only ever gains correct entries."""

    def __init__(self, rows: list[Entry]) -> None:
        self.rows = rows
        self._lock = threading.Lock()
        self._big: Optional[str] = None
        self._starts: list[int] = []
        self._needle: dict[str, frozenset[int]] = {}
        self._ntoks: dict[int, list[str]] = {}
        self._dtoks: dict[int, list[str]] = {}
        self._maps: Optional[tuple] = None
        self._npaths: Optional[dict[str, Entry]] = None

    # -- the lower-cased, accent-folded path below the root, joined with NUL (which no path holds)
    def _build_big(self) -> None:
        with self._lock:
            if self._big is not None:
                return
            lows = [(names.fold(r.path[len(r.root):]) if r.path.startswith(r.root) else names.fold(r.path)).lower()
                    for r in self.rows]
            self._starts = list(itertools.accumulate((len(x) + 1 for x in lows), initial=0))
            self._big = "\x00".join(lows)

    def rows_containing(self, needle: str) -> frozenset[int]:
        """Indexes of the rows whose folded, lower-cased name or folders contain ``needle`` (one C-speed scan)."""
        got = self._needle.get(needle)
        if got is not None:
            return got
        if self._big is None:
            self._build_big()
        big, starts, n = self._big, self._starts, len(self.rows)
        assert big is not None
        found: list[int] = []
        pos = big.find(needle)
        while pos != -1:
            i = bisect.bisect_right(starts, pos) - 1
            found.append(i)
            if i + 1 >= n:
                break
            pos = big.find(needle, starts[i + 1])                  # on to the next row: each row is counted once
        out = frozenset(found)
        if len(self._needle) > 512:
            self._needle.clear()
        self._needle[needle] = out
        return out

    def candidates(self, needles: Sequence[tuple[str, ...]]) -> list[int]:
        """Row indexes (ascending) where, for some alternative, every needle occurs: the original ``any(all(...))``."""
        hit: set[int] = set()
        for alt in needles:
            sets = sorted((self.rows_containing(n) for n in alt), key=len)
            acc = set(sets[0])
            for x in sets[1:]:
                acc &= x
                if not acc:
                    break
            hit |= acc
        return sorted(hit)

    def name_words(self, i: int) -> list[str]:
        w = self._ntoks.get(i)
        if w is None:
            w = self._ntoks[i] = names.name_tokens(self.rows[i].name)
        return w

    def folder_words(self, i: int) -> list[str]:
        w = self._dtoks.get(i)
        if w is None:
            e = self.rows[i]
            rel = e.path[len(e.root):].lstrip(os.sep) if e.path.startswith(e.root) else ""
            w = self._dtoks[i] = names.tokenize(os.path.dirname(rel))
        return w

    def maps(self) -> tuple:
        """(by_path, by_blob, by_size, by_id) over every row of the snapshot."""
        if self._maps is None:
            with self._lock:
                if self._maps is None:
                    by_path = {r.path: r for r in self.rows}
                    by_id = {r.id: r for r in self.rows}
                    by_blob: dict[str, list[Entry]] = defaultdict(list)
                    by_size: dict[tuple[int, str], list[Entry]] = defaultdict(list)
                    for r in self.rows:
                        if r.blob:
                            by_blob[r.blob].append(r)
                        if r.kind == "doc" and r.size > 0 and r.status not in NO_HASH_STATUS:
                            by_size[(r.size, r.ext)].append(r)
                    self._maps = (by_path, by_blob, by_size, by_id)
        return self._maps

    def npaths(self) -> dict[str, Entry]:
        if self._npaths is None:
            with self._lock:
                if self._npaths is None:
                    self._npaths = {_norm(r.path): r for r in self.rows}
        return self._npaths


def _prep_of(snap) -> Optional[_Prep]:
    if snap is None or not USE_PREP:
        return None
    with snap.lock:
        if snap.prep is None:
            snap.prep = _Prep(snap.rows)
        return snap.prep


# ------------------------------------------------------------------ the search

def _needles(q: names.Query) -> list[tuple[str, ...]]:
    """A cheap necessary condition for a name match: each word's first letters must occur in the lower-cased name."""
    return [tuple(t[:3] if len(t) > 3 else t for t in alt) for g in q.groups for alt in g]


def _alias_boosts(q: names.Query, aliases: Sequence[tuple[str, str, int]]) -> dict[str, float]:
    """{blob or 'path:<path>': boost} from what the owner picked for these words before."""
    qt = set(q.tokens)
    out: dict[str, float] = {}
    if not qt:
        return out
    for phrase, blob, picks in aliases:
        pt = set(phrase.split())
        if pt == qt:
            b = ALIAS_EXACT + 0.2 * min(max(picks - 1, 0), 5)
        elif min(len(pt), len(qt)) >= 2 and (pt < qt or qt < pt):
            b = ALIAS_PARTIAL
        else:
            continue
        out[blob] = max(out.get(blob, 0.0), b)
    return out


def vector_hits(mem: "FileMemory", q: names.Query) -> tuple[dict[str, float], dict[int, float]]:
    """({blob: best chunk cosine}, {file id: cosine of its name}) for the query's meaning; both empty when there is no
    usable model or no vectors, or if anything goes wrong (the search then runs on names and words alone)."""
    emb = getattr(mem, "embedder", None)
    if emb is None or not q.groups:
        return {}, {}
    try:
        if not emb.available() or not mem.store.has_vectors(emb.model_id):
            return {}, {}
        qv = emb.embed([q.raw], is_query=True)[0]
        lpp = getattr(emb, "letters_per_piece", None)
        if callable(lpp) and not any(c.isdigit() for c in q.raw):       # (a code like "CIC-IDS2017" is a word search)
            fragmented = lpp(q.raw)
            if fragmented is not None and fragmented < GIBBERISH_LETTERS_PER_PIECE:
                return {}, {}                                              # random letters: they resemble everything a little
        scan = mem.store.vector_scan(qv, emb.model_id, dim=emb.dim, top=VEC_TOP_ROWS, min_cos=VEC_MIN_COS)
        owner = mem.store.owners([cid for cid, _ in scan])
    except Exception as e:                                  # noqa: BLE001 - never let the meaning list break a search
        log.warning("meaning search skipped (%s)", type(e).__name__)           # the class only: no text, no vectors
        return {}, {}
    if not scan:
        return {}, {}
    floor = scan[0][1] - VEC_BAND
    blobs: dict[str, float] = {}
    files: dict[int, float] = {}
    for cid, cos in scan:
        if cos < floor or len(blobs) + len(files) >= VEC_GROUPS:
            break
        if cid > 0:
            b = owner.get(cid)
            if b is not None and b not in blobs:
                blobs[b] = cos
        elif -cid not in files:
            files[-cid] = cos
    return blobs, files


def search(query: str, ext: Optional[str] = None, folder: Optional[str] = None, limit: int = 10, *,
           mem: Optional["FileMemory"] = None, include_projects: bool = False) -> SearchResult:
    """Find the files the owner means. Works with no index at all (names and synonyms); an index adds contents."""
    if mem is None:
        import filememory
        mem = filememory.get()
    q = names.parse(names.cap_query(query), ext)         # 200 characters and 12 words at most: a long query costs seconds
    if q.empty:
        return SearchResult([], False, q)
    roots = [str(r) for r in mem.roots()]
    prefix: Optional[str] = None
    if folder:
        prefix = _resolve_folder(folder, roots)
        if prefix is None:
            return SearchResult([], False, q, error="That folder isn't one I'm allowed to use.")
    elif q.folder:
        prefix = _resolve_folder(q.folder, roots)         # "invoice in downloads"; no such root: the words are just dropped
    view = mem.catalog_view() if hasattr(mem, "catalog_view") else None
    if view is not None:
        rows, projects, persisted, snap = view.rows, view.projects, view.persisted, view.snap
    else:
        (rows, projects, persisted), snap = mem.catalog_rows(), None
    prep = _prep_of(snap)
    whole = rows                                         # the snapshot's own list: while ``rows`` is it, nothing is filtered
    typed = bool(q.ext or q.types)                       # an explicit file type never matches a code folder
    if include_projects and not typed:
        rows = rows + [Entry(p["path"], p["name"], "", 0, 0, 0, "project", p["root"], "ok", "", p["blob"], 0)
                       for p in projects]
    if prefix is not None:
        rows = [r for r in rows if _under(_norm(r.path), prefix)]
    if q.ext:
        rows = [r for r in rows if r.ext == q.ext]
    elif q.types:
        rows = [r for r in rows if r.ext in q.types]
    elif q.kind and not q.groups:
        rows = [r for r in rows if r.ext in q.exts]
    project_asked = any(_is_project_word(g) for g in q.groups)

    unfiltered = prep is not None and rows is whole
    if prep is not None:
        p_path, p_blob, p_size, p_id = prep.maps()
    by_path: dict[str, Entry] = p_path if unfiltered else {r.path: r for r in rows}

    # --- name candidates (rows by path)
    name_info: dict[str, tuple[float, bool, tuple[float, ...]]] = {}
    if q.groups:
        needles = _needles(q)
        if prep is not None:
            for i in prep.candidates(needles):           # rows holding the first letters of a query word, found in one scan
                r = prep.rows[i]
                if not unfiltered and by_path.get(r.path) is not r:
                    continue                             # removed by the folder / extension filter
                info = _name_info(r, q, prep.name_words(i), lambda i=i: prep.folder_words(i))
                if info is not None:
                    name_info[r.path] = info
            extra = [r for r in rows if r.kind == "project"] if include_projects and not typed else []
        else:
            extra = rows
        for r in extra:                                  # (projects only, when a snapshot is in use) or every row
            low = names.fold(r.path[len(r.root):]).lower() if r.path.startswith(r.root) else names.fold(r.path).lower()
            if not (project_asked and r.kind == "project") and not any(all(n in low for n in alt) for alt in needles):
                continue                                 # no query word even appears in its name or folders: skip the work
            info = _name_info(r, q)
            if info is not None:
                name_info[r.path] = info
    else:
        name_info = {r.path: (1.0, True, ()) for r in rows}
    if len(name_info) > MAX_NAME_CANDIDATES:             # many equal matches: the newest ones are the ones you mean
        top = sorted(name_info, key=lambda p: (name_info[p][0], by_path[p].mtime_ns), reverse=True)[:MAX_NAME_CANDIDATES]
        name_info = {p: name_info[p] for p in top}

    # --- content candidates (blobs) and aliases
    content: dict[str, float] = {}
    text_ideas: dict[str, int] = {}                       # blob -> bit mask of the query ideas its text holds
    alias_boost: dict[str, float] = {}
    if persisted and q.groups:
        cov: dict[str, list[float]] = {}
        masks: dict[str, int] = {}
        for gi, g in enumerate(q.groups):
            for blob, rel in mem.store.fts_blobs(_fts_expr(g)).items():
                c = cov.setdefault(blob, [0, 0.0])
                c[0] += 1
                c[1] += rel
                masks[blob] = masks.get(blob, 0) | (1 << gi)
        best = sorted(cov.items(), key=lambda kv: (kv[1][0], kv[1][1]), reverse=True)[:MAX_CONTENT_CANDIDATES]
        content = {b: c[0] * 1000 + c[1] for b, c in best}
        text_ideas = {b: masks[b] for b in content}
    if persisted and q.tokens:
        alias_boost = _alias_boosts(q, mem.store.aliases())
    vec_blob: dict[str, float] = {}
    vec_file: dict[int, float] = {}
    if persisted and q.groups:
        vec_blob, vec_file = vector_hits(mem, q)

    by_blob: dict[str, list[Entry]]
    by_size: dict[tuple[int, str], list[Entry]]                           # same size and kind of file: maybe a copy
    if unfiltered:
        by_blob, by_size = p_blob, p_size
    else:
        by_blob, by_size = defaultdict(list), defaultdict(list)
        for r in rows:
            if r.blob:
                by_blob[r.blob].append(r)
            if r.kind == "doc" and r.size > 0 and r.status not in NO_HASH_STATUS:
                by_size[(r.size, r.ext)].append(r)

    path_alias = any(k.startswith("path:") for k in alias_boost)
    if not path_alias:
        by_npath: dict[str, Entry] = {}
    elif unfiltered:
        by_npath = prep.npaths()
    else:
        by_npath = {_norm(r.path): r for r in rows}
    best_names = sorted(name_info, key=lambda p: (name_info[p][0], by_path[p].mtime_ns), reverse=True)
    cand: dict[str, Entry] = {p: by_path[p] for p in best_names[:MAX_GROUP_CANDIDATES]}
    for blob in content:
        for r in by_blob.get(blob, ()):
            cand.setdefault(r.path, r)
    for blob in vec_blob:
        for r in by_blob.get(blob, ()):
            cand.setdefault(r.path, r)
    if vec_file:
        if prep is not None:
            for fid in vec_file:
                r = p_id.get(fid)
                if r is not None and by_path.get(r.path) is r:
                    cand.setdefault(r.path, r)
        else:
            for r in rows:
                if r.id in vec_file:
                    cand.setdefault(r.path, r)
    for key in alias_boost:
        if key.startswith("path:"):
            hit_row = by_npath.get(key[5:])
            if hit_row is not None:
                cand.setdefault(hit_row.path, hit_row)
        else:
            for r in by_blob.get(key, ()):
                cand.setdefault(r.path, r)

    # --- exact copies count once
    hashes: dict[str, Optional[str]] = {}

    def sig_of(e: Entry) -> Optional[str]:
        if e.blob:
            return e.blob
        if e.status in NO_HASH_STATUS or names.secret_path(e.path, roots):
            return None                                  # reading it to compare would open a file that must stay shut
        if e.path not in hashes:
            hashes[e.path] = catalog.content_hash(e.path, e.size) if len(hashes) < MAX_HASHES else None   # bounded work
        return hashes[e.path]

    groups: dict[str, list[Entry]] = {}
    # a learned alias is keyed by content hash: hash the best few unindexed candidates so a renamed file is still known
    hash_budget = MAX_ALIAS_HASHES if any(not k.startswith("path:") for k in alias_boost) else 0
    for e in sorted(cand.values(), key=lambda c: -name_info.get(c.path, (0.0, False))[0]):
        sig: Optional[str] = e.blob
        peers = [p for p in by_size.get((e.size, e.ext), ()) if p.path != e.path][:MAX_PEERS] if e.kind == "doc" else []
        if sig is None and (peers or (hash_budget > 0 and e.kind == "doc")):
            if not peers:
                hash_budget -= 1
            sig = sig_of(e)
        key = sig or "p:" + e.path
        members = groups.setdefault(key, [])
        if all(m.path != e.path for m in members):
            members.append(e)
        if sig:
            for p in peers:
                if sig_of(p) == sig and all(m.path != p.path for m in members):
                    members.append(p)

    # --- scores per group
    prior = {r: _root_prior(r) for r in roots}
    now = time.time()
    name_list: list[tuple[str, float]] = []
    vec_list: list[tuple[str, float]] = []
    title_list: list[tuple[str, float]] = []
    boosts: dict[Hashable, float] = defaultdict(float)
    meta: dict[str, dict] = {}
    for key, members in groups.items():
        rep = min(members, key=lambda m: (-prior.get(m.root, _root_prior(m.root)), len(m.path), -m.mtime_ns))
        ninfo = [name_info[m.path] for m in members if m.path in name_info]
        n_score = max((s for s, _f, _p in ninfo), default=0.0)
        n_full = any(f for _s, f, _p in ninfo)
        if n_score > 0:
            name_list.append((key, n_score))
        newest = max(m.mtime_ns for m in members) / 1e9
        age_days = max(0.0, (now - newest) / 86400.0) if newest else 3650.0
        b = prior.get(rep.root, _root_prior(rep.root)) + RECENCY_MAX * 0.5 ** (age_days / RECENCY_HALF_LIFE_DAYS)
        if q.kind and q.groups and any(m.ext in q.exts for m in members):
            b += KIND_BOOST
        al = max([alias_boost.get(key, 0.0)] + [alias_boost.get(m.blob or "", 0.0) for m in members] +
                 ([alias_boost.get("path:" + _norm(m.path), 0.0) for m in members] if path_alias else [0.0]))
        b += al
        # a secret-looking file (by name or by folder) is a name-only hit: whatever the index may hold about its text counts for nothing
        sec = any(m.status == "secret" or names.secret_path(m.path, roots) for m in members)
        coverage, complete = _coverage(len(q.groups), ninfo, 0 if sec else text_ideas.get(key, 0), al)
        if len(q.groups) >= COVERAGE_MIN_IDEAS and complete:
            b += COVERAGE_WEIGHT * coverage
        if rep.kind == "project" and not project_asked:
            b -= PROJECT_PENALTY
        if sec and not q.groups:
            b -= LISTING_SECRET_PENALTY                  # "my downloads", "pdf": a key or password file is not the one to lead with
        v_blob = -1.0 if sec else max([vec_blob.get(key, -1.0)] + [vec_blob.get(m.blob or "", -1.0) for m in members])
        v_title = max([vec_file.get(m.id, -1.0) for m in members])
        if v_blob > 0:
            vec_list.append((key, v_blob))
        if v_title > 0:
            title_list.append((key, v_title))
        v_best = max(v_blob, v_title)
        if v_best > 0:
            b += VEC_BOOST * min(1.0, max(0.0, (v_best - VEC_MIN_COS) / (1.0 - VEC_MIN_COS)))
        boosts[key] += b
        in_text = key in content and not sec
        meta[key] = {"rep": rep, "members": members, "full": n_full, "content": in_text or v_blob > 0, "secret": sec,
                     "cos": v_best, "words": in_text or n_score > 0 or al > 0,       # a learned alias is as good as a word
                     "cover": coverage, "alias": al}
    name_list.sort(key=lambda kv: kv[1], reverse=True)
    content_list = sorted(((k, content[k]) for k in groups if k in content and not meta[k]["secret"]),
                          key=lambda kv: kv[1], reverse=True)

    vec_list.sort(key=lambda kv: kv[1], reverse=True)
    title_list.sort(key=lambda kv: kv[1], reverse=True)
    w_name = NAME_WEIGHT
    if (vec_list or title_list) and any(m["full"] for m in meta.values()):
        w_name = NAME_FULL_WEIGHT                         # only when meaning is in play: no model => exactly P0 + P1
    scores = rank({"name": name_list, "content": content_list, "vector": vec_list, "title": title_list},
                  weights={"name": w_name, "content": CONTENT_WEIGHT, "vector": VEC_WEIGHT, "title": TITLE_WEIGHT},
                  boosts=boosts)
    ordered = sorted((k for k in groups if k in scores), key=lambda k: (-scores[k], -meta[k]["rep"].mtime_ns, meta[k]["rep"].name.lower()))
    hits: list[Hit] = []
    for key in ordered[:max(1, limit)]:
        m = meta[key]
        rep: Entry = m["rep"]
        full, has_content = m["full"], m["content"]
        label = "both" if full and has_content else "name" if full else "content" if has_content else "name"
        hits.append(Hit(rep.path, rep.name, rep.size, rep.mtime_ns / 1e9, display_folder(rep.path, roots), label,
                        round(scores[key], 4), [x.path for x in m["members"] if x.path != rep.path], None, rep.kind,
                        round(m["cover"], 3)))
    need = bool(q.groups) and len(hits) >= 2 and hits[0].score - hits[1].score < CHOICE_MARGIN
    if q.groups and len(hits) >= 2 and not need:
        need = _has_rival(ordered, hits, meta)
    # No name, no word of the text and no learned alias: only a weak likeness in meaning. That is a guess, not a match.
    # Judged over the first few hits: when one of them does hold a word, the result is a real (if unsure) match, not a guess.
    top_few = ordered[:max(MAX_WEAK_HITS, RIVALS + 1)]
    weak = bool(hits) and bool(q.groups) and not any(meta[k]["words"] for k in top_few) and 0 < meta[ordered[0]]["cos"] < VEC_SURE
    if weak:
        hits = hits[:MAX_WEAK_HITS]                              # gibberish matches a little of everything: show three, not ten
        need = need or len(hits) >= 2
    return SearchResult(hits, need, q, total=len(ordered), confident=not weak)


def _has_rival(ordered: Sequence[str], hits: Sequence[Hit], meta: Mapping[str, dict]) -> bool:
    """True when one of the next ``RIVALS`` hits holds as many of the query's ideas as the first and is not far behind:
    two equally good matches (two CVs for "resume") must be asked about however the meaning scores happen to fall. A hit
    that holds clearly more ideas than the rest is a winner and is not asked about. A learned alias is a decision."""
    top = meta[ordered[0]]
    if top["alias"] > 0 or top["cover"] <= 0:
        return False                                             # the owner chose this one / only a likeness in meaning
    for k, h in zip(ordered[1:1 + RIVALS], hits[1:1 + RIVALS]):
        if hits[0].score - h.score >= RIVAL_MARGIN:
            break
        if meta[k]["cover"] >= top["cover"] - COVERAGE_TIE:
            return True
    return False


# ------------------------------------------------------------------ snippet and cloud line

def snippet(mem: "FileMemory", path: str, query: str, max_chars: int = 300) -> Optional[str]:
    """A short passage around the query words, re-read from the original file now. Local use only (``local_view``).

    Nothing is stored. Returns None for a secret-looking name OR folder, an online-only (OneDrive) file, a path outside the
    chosen folders, a file with no reader or no text, when none of the query words occurs, or when reading the file takes
    longer than ``SNIPPET_DEADLINE_S`` (a page that is already being parsed cannot be interrupted, only the next one).
    """
    p = Path(path)
    try:
        resolved = p.resolve()
        rp = _norm(str(resolved))
    except (OSError, RuntimeError, ValueError):
        return None
    roots = [str(r) for r in mem.roots()]
    if not any(_under(rp, _norm(r)) for r in roots) or names.secret_name(p.name) or names.secret_path(str(resolved), roots):
        return None
    ext = names.ext_of(p.name)
    if ext not in extract.EXTRACTABLE or catalog.is_offline(str(resolved)):
        return None                                      # (opening an online-only file would make OneDrive download it)
    reading = extract.Extraction(p, ext)
    deadline = time.monotonic() + SNIPPET_DEADLINE_S
    while not reading.step(deadline):
        if time.monotonic() >= deadline:
            reading.close()
            return None
    ex = reading.result()
    if ex.error or not ex.text:
        return None
    q = names.parse(names.cap_query(query))
    words = sorted({t for g in q.groups for alt in g for t in alt if len(t) >= 2}, key=len, reverse=True)
    if not words:
        return None
    rx = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + ")", re.IGNORECASE)
    text = ex.text
    found = [(m.start(), m.group(0).lower()) for _, m in zip(range(SNIPPET_MATCHES), rx.finditer(text))]
    if not found:
        return None
    best_start, best_n = found[0][0], 0
    for pos, _ in found:
        lo = max(0, pos - max_chars // 4)
        n = len({w for q_, w in found if lo <= q_ < lo + max_chars})
        if n > best_n:
            best_start, best_n = lo, n
    a, b = best_start, min(len(text), best_start + max_chars)
    if a > 0:
        sp = text.find(" ", a, a + 30)
        a = sp + 1 if sp != -1 else a
    if b < len(text):
        sp = text.rfind(" ", a, b)
        b = sp if sp > a else b
    out = text[a:b].strip()
    return ("..." if a > 0 else "") + out + ("..." if b < len(text) else "")


_MATCH_WORDS = {"name": "name", "content": "content", "both": "name and content"}


def cloud_line(hit: Hit, roots: Optional[Sequence[str]] = None) -> str:
    """``CV.pdf, 212 KB, Documents\\Jobs (matched by content)``: name, size, folder and how it matched. Never text."""
    size = "project folder" if hit.kind == "project" else human(hit.size)         # a code folder has no size: say what it is
    s = f"{hit.name}, {size}, {hit.folder_display} (matched by {_MATCH_WORDS.get(hit.match, 'name')})"
    if hit.copies:
        also = []
        for c in hit.copies:
            d = display_folder(c, roots) if roots else os.path.basename(os.path.dirname(c))
            if d not in also:
                also.append(d)
        s += " (also in " + ", ".join(also) + ")"
    return s
