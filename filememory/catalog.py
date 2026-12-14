"""The catalog: every file in the chosen folders, by name, size and date. No file is opened here (except a project's
README, 2 KB).

Walks like ``tools/files.py`` (os.scandir, no symlinks or junctions, no hidden folders, never the Zynx folder) with a
time and file cap. A folder that looks like code (``.git``, ``pyproject.toml``, ``package.json``...) becomes ONE project
row and nothing below it is listed. Secret-looking names and OneDrive online-only files are listed by name only: they
are never opened, hashed or read, so nothing is pulled down from the cloud. "Secret-looking" covers the folders too: a
file below a folder named like "passwords" is listed by name only (``names.secret_path`` says the same thing for a path).

``scan_iter`` is the resumable form (a generator the indexer steps through in small slices); ``scan`` runs it to the end.
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, NamedTuple, Optional, Sequence

from filememory import names

log = logging.getLogger("zynx.filememory.catalog")

MAX_FILES = 150_000
SCAN_SECONDS = 5.0
MAX_FILE_BYTES = 100 * 1024 * 1024               # documents over this are listed but never read
FULL_HASH_MAX = 8 * 1024 * 1024                  # under this the whole file is hashed; above it, the two ends
HASH_PART = 64 * 1024
README_BYTES = 2048
PROJECT_WALK_LIMIT = 2000

FILE_ATTRIBUTE_HIDDEN = 0x2
FILE_ATTRIBUTE_SYSTEM = 0x4
FILE_ATTRIBUTE_OFFLINE = 0x1000
FILE_ATTRIBUTE_RECALL_ON_OPEN = 0x40000
FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x400000
# Any of these means "the bytes live in the cloud": reading the file would download it.
OFFLINE_MASK = FILE_ATTRIBUTE_OFFLINE | FILE_ATTRIBUTE_RECALL_ON_OPEN | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS

SKIP_DIRS = frozenset({"node_modules", "__pycache__", ".git", ".venv", "venv", "site-packages", "$recycle.bin",
                       "system volume information"})
SKIP_FILES = frozenset({"desktop.ini", "thumbs.db", ".ds_store"})
PARTIAL_EXT = frozenset({"crdownload", "part", "tmp", "download", "partial", "opdownload"})
PROJECT_FILES = frozenset({"pyproject.toml", "package.json", "requirements.txt", "cargo.toml", "go.mod", "pom.xml",
                           "build.gradle", "build.gradle.kts", "cmakelists.txt"})
LANGUAGES = {"py": "Python", "js": "JavaScript", "ts": "TypeScript", "jsx": "JavaScript", "tsx": "TypeScript",
             "java": "Java", "c": "C", "h": "C", "cc": "C++", "cpp": "C++", "hpp": "C++", "cs": "C#", "go": "Go",
             "rs": "Rust", "rb": "Ruby", "php": "PHP", "swift": "Swift", "kt": "Kotlin", "scala": "Scala", "lua": "Lua",
             "r": "R", "sql": "SQL", "sh": "Shell", "ps1": "PowerShell", "html": "HTML", "css": "CSS",
             "ipynb": "Jupyter"}


class Entry(NamedTuple):
    path: str
    name: str
    ext: str
    size: int
    mtime_ns: int
    attrs: int
    kind: str                  # doc | image | code | archive | media | other
    root: str
    status: str                # pending (to be read) | ok (by name) | skipped | secret
    note: str = ""             # why it was skipped
    blob: Optional[str] = None
    id: int = 0


@dataclass
class ProjectEntry:
    path: str                  # the project folder
    name: str
    root: str
    markers: list[str]
    langs: dict[str, int]
    readme: str
    names: list[str]           # top-level names
    mtime_ns: int


@dataclass
class ScanState:
    seen: int = 0
    files: int = 0
    truncated: bool = False
    root_errors: int = 0
    started: float = field(default_factory=time.monotonic)

    @property
    def complete(self) -> bool:
        """Only a complete scan may purge rows it did not see (a cap or an unreadable root would purge too much)."""
        return not self.truncated and self.root_errors == 0


@dataclass
class ScanResult:
    entries: list[Entry]
    projects: list[ProjectEntry]
    state: ScanState
    seconds: float


def _attrs(entry: os.DirEntry, st: os.stat_result) -> int:
    """Windows file attributes (0 elsewhere). A separate function so tests can pretend a file is online-only."""
    return int(getattr(st, "st_file_attributes", 0) or 0)


def _norm(p: str) -> str:
    return os.path.normcase(os.path.normpath(p))


def _file_attrs(path: str, st: os.stat_result) -> int:
    """Windows file attributes of a path (0 elsewhere). A separate function so tests can pretend a file is online-only."""
    return int(getattr(st, "st_file_attributes", 0) or 0)


def is_offline(path: str) -> bool:
    """True when the file's bytes live in the cloud (OneDrive online-only): opening it would download it. A file that
    cannot be examined counts as offline, so the caller stays away."""
    try:
        return bool(_file_attrs(path, os.stat(path)) & OFFLINE_MASK)
    except OSError:
        return True


def _under(path: str, base: str) -> bool:
    return path == base or path.startswith(base.rstrip(os.sep) + os.sep)


# ------------------------------------------------------------------ one file

def make_entry(e: os.DirEntry, root: str, secret_dir: bool = False) -> Optional[Entry]:
    name = e.name
    low = name.lower()
    ext = names.ext_of(name)
    if low in SKIP_FILES or low.startswith("~$") or ext in PARTIAL_EXT:
        return None
    st = e.stat(follow_symlinks=False)
    attrs = _attrs(e, st)
    if attrs & (FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM) and not names.secret_name(name):
        return None
    kind = names.kind_of_ext(ext)
    status, note = "ok", ""
    if secret_dir or names.secret_name(name):
        status = "secret"
    elif attrs & OFFLINE_MASK:
        status, note = "skipped", "offline"
    elif kind == "doc":
        if st.st_size > MAX_FILE_BYTES:
            status, note = "skipped", "too big"
        elif st.st_size == 0:
            status, note = "skipped", "empty"
        else:
            status = "pending"
    return Entry(e.path, name, ext, st.st_size, st.st_mtime_ns, attrs, kind, root, status, note)


# ------------------------------------------------------------------ projects

def _project_markers(children: Iterable[os.DirEntry]) -> list[str]:
    found = []
    for c in children:
        low = c.name.lower()
        if low == ".git" or low in PROJECT_FILES or low.endswith(".sln"):
            found.append(c.name)
    return found


def _count_languages(folder: str) -> dict[str, int]:
    """Files per language below a project folder, by extension. Bounded; names only, nothing is opened."""
    counts: dict[str, int] = {}
    stack, seen = [folder], 0
    while stack and seen < PROJECT_WALK_LIMIT:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for e in it:
                    seen += 1
                    if seen >= PROJECT_WALK_LIMIT:
                        break
                    try:
                        if e.is_symlink():
                            continue
                        if e.is_dir(follow_symlinks=False):
                            if e.name.lower() not in SKIP_DIRS and not e.name.startswith("."):
                                stack.append(e.path)
                        else:
                            lang = LANGUAGES.get(names.ext_of(e.name))
                            if lang:
                                counts[lang] = counts.get(lang, 0) + 1
                    except OSError:
                        continue
        except OSError:
            continue
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def _make_project(folder: str, children: Sequence[os.DirEntry], root: str, markers: list[str]) -> ProjectEntry:
    readme = ""
    for c in children:
        if c.name.lower().startswith("readme") and not names.secret_name(c.name):
            try:
                if c.is_file(follow_symlinks=False) and not c.is_symlink():
                    if _attrs(c, c.stat(follow_symlinks=False)) & OFFLINE_MASK:
                        break                                          # online-only: reading it would download it
                    with open(c.path, "rb") as f:
                        readme = f.read(README_BYTES).decode("utf-8", errors="ignore")
                    break
            except OSError:
                continue
    try:
        mtime = os.stat(folder).st_mtime_ns
    except OSError:
        mtime = 0
    return ProjectEntry(folder, os.path.basename(folder), root, sorted(markers), _count_languages(folder), readme,
                        sorted(c.name for c in children)[:60], mtime)


# ------------------------------------------------------------------ the walk

def scan_iter(roots: Sequence[str], state: Optional[ScanState] = None, *, exclude: Iterable[str] = (),
              protected: Iterable[str] = (), max_files: int = MAX_FILES, deadline: Optional[float] = None,
              clock: Callable[[], float] = time.monotonic) -> Iterator[Entry | ProjectEntry]:
    """Yield an ``Entry`` per file and a ``ProjectEntry`` per code folder. ``state`` reports caps and failures."""
    state = state if state is not None else ScanState()
    excl = {_norm(p) for p in exclude}
    prot = {_norm(p) for p in protected}
    for root in roots:
        root = str(root)
        nroot = _norm(root)
        if any(_under(nroot, p) for p in prot) or nroot in excl:
            continue
        stack = [(root, False, True)]                       # (folder, inside a secret-named folder, is a root)
        while stack:
            cur, sec, is_root = stack.pop()
            try:
                with os.scandir(cur) as it:
                    children = list(it)
            except OSError:
                if is_root:
                    state.root_errors += 1
                continue
            if not is_root:
                markers = _project_markers(children)
                if markers and not sec:                         # (a secret-named folder is no project: its files are listed, by name)
                    yield _make_project(cur, children, root, markers)
                    continue
            for e in children:
                state.seen += 1
                if state.seen > max_files or (deadline is not None and clock() > deadline):
                    state.truncated = True
                    return
                try:
                    if e.is_symlink() or (hasattr(e, "is_junction") and e.is_junction()):
                        continue
                    if e.is_dir(follow_symlinks=False):
                        low = e.name.lower()
                        if low in SKIP_DIRS or e.name.startswith((".", "$")):
                            continue
                        ne = _norm(e.path)
                        if ne in prot or ne in excl:
                            continue
                        if _attrs(e, e.stat(follow_symlinks=False)) & (FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM):
                            continue
                        stack.append((e.path, sec or names.secret_name(e.name), False))
                    elif e.is_file(follow_symlinks=False):
                        entry = make_entry(e, root, sec)
                        if entry is not None:
                            state.files += 1
                            yield entry
                except OSError:
                    continue


def scan(roots: Sequence[str], *, exclude: Iterable[str] = (), protected: Iterable[str] = (),
         max_files: int = MAX_FILES, seconds: float = SCAN_SECONDS,
         clock: Callable[[], float] = time.monotonic) -> ScanResult:
    """The whole catalog in one call, capped by ``max_files`` and ``seconds``."""
    t0 = clock()
    state = ScanState()
    entries: list[Entry] = []
    projects: list[ProjectEntry] = []
    for item in scan_iter(roots, state, exclude=exclude, protected=protected, max_files=max_files,
                          deadline=t0 + seconds, clock=clock):
        (projects if isinstance(item, ProjectEntry) else entries).append(item)
    return ScanResult(entries, projects, state, clock() - t0)


# ------------------------------------------------------------------ exact copies

def content_hash(path: str, size: Optional[int] = None) -> Optional[str]:
    """sha256 of the whole file under 8 MB, else of its first and last 64 KB, always mixed with the size.

    None when the file cannot be read. Used for documents only: it is how two exact copies count once.
    """
    try:
        if size is None:
            size = os.stat(path).st_size
        h = hashlib.sha256(str(size).encode())
        with open(path, "rb") as f:
            if size <= FULL_HASH_MAX:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(block)
            else:
                h.update(f.read(HASH_PART))
                f.seek(max(0, size - HASH_PART))
                h.update(f.read(HASH_PART))
        return h.hexdigest()[:40]
    except OSError:
        return None
