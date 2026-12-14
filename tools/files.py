"""File tools.

All work happens inside the allow-listed folders (``config.allowed_folders()``). The safety gate
canonicalises and checks path arguments first; each tool checks again on its own, because the gate
cannot see a default value the tool fills in (``folder="Downloads"``). The zynx folder is never
searched, opened, moved or zipped. Delete means the Recycle Bin (send2trash); there is no permanent delete of user files.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import bus
import config
import openable
from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.files")

MAX_RESULTS = 25
MAX_SCANNED = 150_000
SCAN_SECONDS = 5.0
ZIP_MAX_BYTES = 1024 ** 3
ZIP_MAX_FILES = 20_000
_SKIP_DIRS = {"node_modules", "__pycache__", ".git", ".venv", "venv", "site-packages", "$recycle.bin"}
_PARTIAL_EXT = {".crdownload", ".part", ".tmp", ".download", ".partial", ".opdownload"}
# Opening these would RUN them (or mount / install them). open_file never does that.
_RUNNABLE_EXT = {
    ".exe", ".com", ".scr", ".pif", ".bat", ".cmd", ".ps1", ".psm1", ".ps1xml", ".vbs", ".vbe", ".js", ".jse",
    ".wsf", ".wsh", ".msi", ".msp", ".mst", ".lnk", ".url", ".reg", ".hta", ".cpl", ".jar", ".dll", ".sys",
    ".inf", ".appx", ".msix", ".appxbundle", ".msixbundle", ".appinstaller", ".application", ".gadget",
    ".py", ".pyw", ".pyz", ".sh", ".iso", ".img", ".vhd", ".vhdx", ".settingcontent-ms", ".library-ms",
    ".search-ms", ".chm", ".diagcab", ".xll", ".wll", ".sct", ".scf", ".msc", ".rdp", ".theme", ".themepack",
    ".job", ".xbap", ".website", ".jnlp", ".ocx", ".drv", ".psc1", ".psc2", ".ps2", ".vbscript", ".wsc", ".shb",
    ".shs", ".ade", ".adp", ".mde", ".cab", ".pkg", ".apk",
}


def _ext(p: Path) -> str:
    """Extension as Windows will see it (trailing dots and spaces are ignored by the file system)."""
    return Path(p.name.rstrip(" .")).suffix.lower()


# ------------------------------------------------------------------ path helpers (own second check)

def _resolve(p: str | Path) -> Optional[Path]:
    try:
        return Path(p).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def _protected() -> list[Path]:
    out = []
    for p in (config.ROOT,):
        r = _resolve(p)
        if r is not None:
            out.append(r)
    return out


def _is_protected(p: Path) -> bool:
    return any(p.is_relative_to(r) for r in _protected())


def _allowed_roots() -> list[Path]:
    return [Path(r) for r in config.allowed_folders()]


def _inside_allowed(p: Path) -> bool:
    return not _is_protected(p) and any(p.is_relative_to(r) for r in _allowed_roots())


def _display(p: Path) -> str:
    """Path as the cloud model may see it: relative to the parent of its allowed folder (Documents\\Jobs\\a.pdf)."""
    for r in _allowed_roots():
        if p.is_relative_to(r):
            return str(p.relative_to(r.parent))
    return p.name


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def _ago(ts: float) -> str:
    d = max(0, time.time() - ts)
    if d < 90:
        return "just now"
    if d < 5400:
        return f"{d / 60:.0f} min ago"
    if d < 129600:
        return f"{d / 3600:.0f} h ago"
    return f"{d / 86400:.0f} days ago"


def _resolve_folder(folder: Optional[str]) -> tuple[Optional[Path], Optional[str]]:
    """(canonical folder, None) or (None, error). A bare name like 'Downloads' maps to the allowed folder."""
    if not folder:
        return None, "no folder"
    f = folder.strip()
    for r in _allowed_roots():
        if r.name.casefold() == f.casefold():
            return r, None
    p = _resolve(f)
    if p is None or not _inside_allowed(p):
        return None, "That folder isn't one I'm allowed to use."
    if not p.is_dir():
        return None, "That folder doesn't exist."
    return p, None


def _walk(root: Path, deadline: float) -> Iterator[os.DirEntry]:
    """Files under root with os.scandir, skipping links/junctions, hidden and the protected folders."""
    stack = [root]
    seen = 0
    protected = _protected()
    while stack:
        cur = stack.pop()
        try:
            it = os.scandir(cur)
        except OSError:
            continue
        with it:
            for e in it:
                seen += 1
                if seen > MAX_SCANNED or time.monotonic() > deadline:
                    return
                try:
                    if e.is_symlink() or (hasattr(e, "is_junction") and e.is_junction()):
                        continue
                    if e.is_dir(follow_symlinks=False):
                        low = e.name.lower()
                        if low in _SKIP_DIRS or e.name.startswith("."):
                            continue
                        sub = Path(e.path)
                        if any(sub.is_relative_to(pr) for pr in protected):
                            continue
                        stack.append(sub)
                    elif e.is_file(follow_symlinks=False):
                        yield e
                except OSError:
                    continue


# ------------------------------------------------------------------ tools

@tool("find_files", tier=Tier.SAFE, group="files", path_args=("folder",),
      params={"query": "Words from the file name, or what the file is about (e.g. cybersecurity resume)",
              "ext": "Optional extension such as pdf",
              "folder": "Optional folder such as Downloads (default: all allowed folders)"})
def find_files(query: str, ext: Optional[str] = None, folder: Optional[str] = None) -> ToolResult:
    """Find files by name or by what they are about (you get names, sizes and folders, never the text)."""
    tokens = [t for t in re.split(r"\s+", (query or "").lower().strip()) if t]
    wanted_ext = (ext or "").lower().lstrip(".").strip() or None
    if not tokens and not wanted_ext:
        return _find_by_name(query, ext, folder)          # its "tell me part of the file name" answer
    res = _find_with_memory(query, wanted_ext, folder)
    return res if res is not None else _find_by_name(query, ext, folder)


# ------------------------------------------------------------------ content-aware search (filememory)

CHOICE_TIMEOUT_S = 60.0       # how long the owner has to pick (bus.ask_choice's own default)
TOOL_BUDGET_S = 80.0          # safety.TOOL_TIMEOUT_S is 90: stop asking well before the gate gives up on this call
MIN_CHOICE_S = 5.0            # a card that would live shorter than this is not worth showing
CHOICE_OPTIONS = 3


def _task_source() -> str:
    """Where the task came from (voice, chat, telegram, scheduler), so a choice card reaches the right screen.

    A tool gets no task context, so the gate publishes the source in ``bus.tool_source`` (a ContextVar, which
    ``asyncio.to_thread`` copies to the worker). Until that exists, or outside a task, it is "chat".
    """
    try:
        var = getattr(bus, "tool_source", None)
        value = var.get() if var is not None else None
        return value if value in bus.SOURCES else "chat"
    except Exception:
        return "chat"


def _ask_which(res, query: str, started: float) -> Optional[int]:
    """Ask the owner which of the top files they mean. The index of the pick, or None (no card, no answer, too late).

    Only names, sizes and folders go into the options. The call blocks the tool's worker thread, so it is held to
    what is left of the tool budget.
    """
    ask = getattr(bus, "ask_choice", None)
    if not callable(ask):
        return None
    left = TOOL_BUDGET_S - (time.monotonic() - started)
    if left < MIN_CHOICE_S:
        return None
    options = [f"{h.name}, {'project folder' if h.kind == 'project' else _human(h.size)}, {h.folder_display}"
               for h in res.hits[:CHOICE_OPTIONS]]
    summary = f"Which file do you mean by \"{' '.join((query or '').split())[:80]}\"?"
    try:
        picked = ask(summary, options, source=_task_source(), timeout_s=min(CHOICE_TIMEOUT_S, left))
    except Exception:
        log.warning("the file choice could not be asked", exc_info=True)
        return None
    if isinstance(picked, bool) or not isinstance(picked, int) or not 0 <= picked < len(options):
        return None
    return picked


def _find_with_memory(query: str, wanted_ext: Optional[str], folder: Optional[str]) -> Optional[ToolResult]:
    """Search names AND contents through the file memory. None means "use the plain name search instead": the feature
    is off, the folder is outside Documents/Downloads, the engine had a problem, or it found nothing.

    The cloud view holds names, sizes, folders and how each file matched, never any of the file's text; the local view
    adds full paths (no snippets). A code project comes back as one "project folder" row (open_file and zip_folder take a
    folder; send_file_to_phone refuses it, as it does any folder). Nothing in here may raise.
    """
    started = time.monotonic()
    try:
        from filememory import settings

        if not settings.enabled():
            return None                                    # off: no engine import, no database, same cost as before
        search_folder: Optional[str] = None
        if folder:
            root, _err = _resolve_folder(folder)
            if root is None or not any(root.is_relative_to(r) for r in settings.roots()):
                return None                                # Desktop, Pictures, a bad folder: the name search answers
            search_folder = str(root)
        import filememory

        fm = filememory.get()
        # include_projects: a code folder is ONE row ("my chatbot project"), shown as a "project folder", never a file to send
        res = fm.search(query, ext=wanted_ext, folder=search_folder, include_projects=True)
        if res.error or not res.hits:
            return None
        if not getattr(res, "confident", True):
            # Only a weak likeness in meaning: say so with the closest names; no choice card, no "best match".
            cloud, local = fm.render(res, max_snippets=0)
            return ToolResult(True, cloud, local_view=local)
        if res.need_choice:
            picked = _ask_which(res, query, started)
            if picked is not None:
                return _after_pick(fm, res, query, picked)
            from filememory.search import SearchResult

            top = SearchResult(res.hits[:CHOICE_OPTIONS], True, res.query, total=res.total)
            cloud, local = fm.render(top, max_snippets=0)
            return ToolResult(True, cloud.rstrip(".") + ". I got no answer, so use the first one unless the user "
                                    "says otherwise.", local_view=local)
        cloud, local = fm.render(res, max_snippets=0)
        return ToolResult(True, cloud, local_view=local)
    except Exception:
        log.warning("file memory search failed; using the name search", exc_info=True)
        return None


def _after_pick(fm, res, query: str, picked: int) -> ToolResult:
    """The owner chose: that file goes first, and the next "<query>" remembers it."""
    from filememory.search import SearchResult

    hit = res.hits[picked]
    try:
        fm.record_pick(query, hit.path)
    except Exception:
        log.warning("could not remember the file choice", exc_info=True)
    ordered = [hit] + [h for i, h in enumerate(res.hits) if i != picked]
    cloud, local = fm.render(SearchResult(ordered, False, res.query, total=res.total), max_snippets=0)
    return ToolResult(True, "You picked this one from the choices. " + cloud, local_view=local)


def _find_by_name(query: str, ext: Optional[str] = None, folder: Optional[str] = None) -> ToolResult:
    """The plain name search over every allowed folder (also the fallback when the file memory has nothing)."""
    tokens = [t for t in re.split(r"\s+", (query or "").lower().strip()) if t]
    wanted_ext = (ext or "").lower().lstrip(".").strip() or None
    in_folder = False
    if not folder and tokens:
        from filememory import names                      # (pure text helpers: "invoice in my downloads" is a folder, not a name)

        phrase, rest = names.split_folder(query or "")
        if phrase and _resolve_folder(phrase)[0] is not None:
            folder, in_folder = phrase, True
            tokens = [t for t in re.split(r"\s+", rest.lower().strip()) if t]
    if not tokens and not wanted_ext and not in_folder:
        return ToolResult(False, "Tell me part of the file name to look for.")
    if folder:
        root, err = _resolve_folder(folder)
        if root is None:
            return ToolResult(False, err or "That folder isn't one I'm allowed to use.")
        roots = [root]
    else:
        roots = _allowed_roots()
    deadline = time.monotonic() + SCAN_SECONDS
    hits: list[tuple[float, int, Path]] = []
    for root in roots:
        for e in _walk(root, deadline):
            low = e.name.lower()
            if wanted_ext and Path(low).suffix.lstrip(".") != wanted_ext:
                continue
            if all(t in low for t in tokens):
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                hits.append((st.st_mtime, st.st_size, Path(e.path)))
    if not hits:
        return ToolResult(True, "No files found.")
    hits.sort(key=lambda h: h[0], reverse=True)
    top = hits[:MAX_RESULTS]
    shown = top[:10]
    cloud = f"Found {len(hits)} file{'s' if len(hits) != 1 else ''}: " + "; ".join(
        f"{p.name}, {_human(size)}, {_display(p.parent)}" for _, size, p in shown)
    if len(hits) > len(shown):
        cloud += f"; and {len(hits) - len(shown)} more"
    local = "\n".join(f"{p}  ({_human(size)}, {datetime.fromtimestamp(m):%Y-%m-%d %H:%M})" for m, size, p in top)
    return ToolResult(True, cloud, local_view=local)


@tool("open_file", tier=Tier.SAFE, group="files", path_args=("path",),
      params={"path": "Full path, or one starting with a folder name like Downloads\\file.pdf"})
def open_file(path: str) -> ToolResult:
    """Open a file or folder in its default app (documents, images, audio, video and archives only)."""
    p = _resolve(path)
    if p is None or not _inside_allowed(p):
        return ToolResult(False, "That path isn't in the folders I'm allowed to use.")
    if not p.exists():
        return ToolResult(False, "That file doesn't exist.")
    # The allow-list (openable.py) is the rule; _RUNNABLE_EXT stays as belt and braces if the lists ever drift apart.
    ok, why = openable.can_open(p)
    if not ok:
        return ToolResult(False, why)
    if p.is_file() and _ext(p) in _RUNNABLE_EXT:
        return ToolResult(False, f"I won't open {_ext(p)} files because that would run them. Open it yourself if you trust it.")
    os.startfile(str(p))
    return ToolResult(True, f"Opened {p.name}.")


@tool("latest_file", tier=Tier.SAFE, group="files", path_args=("folder",),
      params={"folder": "Folder name or path, default Downloads"})
def latest_file(folder: str = "Downloads") -> ToolResult:
    """The most recently modified file in a folder."""
    root, err = _resolve_folder(folder)
    if root is None:
        return ToolResult(False, err or "That folder isn't one I'm allowed to use.")
    best: Optional[tuple[float, os.DirEntry]] = None
    try:
        with os.scandir(root) as it:
            for e in it:
                try:
                    if not e.is_file(follow_symlinks=False) or e.is_symlink() or e.name.startswith(("~$", ".")):
                        continue
                    if Path(e.name).suffix.lower() in _PARTIAL_EXT:
                        continue
                    m = e.stat(follow_symlinks=False).st_mtime
                except OSError:
                    continue
                if best is None or m > best[0]:
                    best = (m, e)
    except OSError:
        return ToolResult(False, "I couldn't read that folder.")
    if best is None:
        return ToolResult(True, f"There are no files in {_display(root)}.")
    m, e = best
    p = Path(e.path)
    size = e.stat(follow_symlinks=False).st_size
    return ToolResult(True, f"Newest in {_display(root)}: {_display(p)} ({_human(size)}, {_ago(m)}).", local_view=str(p))


@tool("move_file", tier=Tier.CONFIRM, group="files", path_args=("src", "dst"), mutates_files=True,
      params={"src": "File or folder to move", "dst": "Destination folder, or the new full path"})
def move_file(src: str, dst: str) -> ToolResult:
    """Move or rename a file or folder inside the allowed folders. Never overwrites."""
    s, d = _resolve(src), _resolve(dst)
    if s is None or d is None or not _inside_allowed(s) or not _inside_allowed(d):
        return ToolResult(False, "Both paths must be inside the folders I'm allowed to use.")
    if any(s == r for r in _allowed_roots()) or any(pr.is_relative_to(s) for pr in _protected()):
        return ToolResult(False, "I won't move that folder.")
    if not s.exists():
        return ToolResult(False, "The source doesn't exist.")
    target = d / s.name if d.is_dir() else d
    if target.exists():
        return ToolResult(False, f"{target.name} already exists there; I won't overwrite it.")
    if not target.parent.is_dir():
        return ToolResult(False, "The destination folder doesn't exist.")
    if not _inside_allowed(target):
        return ToolResult(False, "The destination isn't inside the folders I'm allowed to use.")
    if _ext(target) in _RUNNABLE_EXT and _ext(target) != _ext(s):
        return ToolResult(False, f"I won't rename something into a {_ext(target)} program or script.")
    if s.is_dir() and (target == s or target.is_relative_to(s)):
        return ToolResult(False, "I can't move a folder into itself.")
    shutil.move(str(s), str(target))
    return ToolResult(True, f"Moved {s.name} to {_display(target.parent)}.", local_view=f"{s} -> {target}")


@tool("trash_file", tier=Tier.CONFIRM, group="files", path_args=("path",), mutates_files=True,
      params={"path": "File or folder to send to the Recycle Bin"})
def trash_file(path: str) -> ToolResult:
    """Send a file or folder to the Recycle Bin (recoverable). There is no permanent delete."""
    p = _resolve(path)
    if p is None or not _inside_allowed(p):
        return ToolResult(False, "That path isn't in the folders I'm allowed to use.")
    if any(p == r for r in _allowed_roots()) or any(pr.is_relative_to(p) for pr in _protected()):
        return ToolResult(False, "I won't delete that folder.")
    if not p.exists():
        return ToolResult(False, "That doesn't exist.")
    import send2trash

    send2trash.send2trash(str(p))
    return ToolResult(True, f"Sent {p.name} to the Recycle Bin.", local_view=str(p))


def _cleanup_tmp(max_age_s: float = 24 * 3600) -> None:
    """Delete our own old zips and screenshots from data/tmp (they can hold private data)."""
    try:
        now = time.time()
        for f in Path(config.TMP_DIR).iterdir():
            if f.is_file() and f.suffix.lower() in (".zip", ".png") and now - f.stat().st_mtime > max_age_s:
                f.unlink(missing_ok=True)
    except OSError:
        pass


@tool("zip_folder", tier=Tier.SAFE, group="files", path_args=("path",),
      params={"path": "Folder to zip"})
def zip_folder(path: str) -> ToolResult:
    """Zip a folder into data/tmp and return the zip's path (sending it still needs approval)."""
    p = _resolve(path)
    if p is None or not _inside_allowed(p):
        return ToolResult(False, "That path isn't in the folders I'm allowed to use.")
    if not p.is_dir():
        return ToolResult(False, "That isn't a folder.")
    tmp = Path(config.TMP_DIR)
    tmp.mkdir(parents=True, exist_ok=True)
    _cleanup_tmp()
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", p.name)[:40] or "folder"
    out = tmp / f"{safe_name}_{datetime.now():%Y%m%d_%H%M%S}.zip"
    n_files = total = 0
    try:
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for e in _walk(p, time.monotonic() + 60):
                size = e.stat(follow_symlinks=False).st_size
                n_files += 1
                total += size
                if n_files > ZIP_MAX_FILES or total > ZIP_MAX_BYTES:
                    raise ValueError("folder is too big to zip")
                zf.write(e.path, arcname=str(Path(e.path).relative_to(p)))
    except ValueError as err:
        out.unlink(missing_ok=True)
        return ToolResult(False, f"{err}. I stop at {ZIP_MAX_FILES} files or 1 GB.")
    except OSError:
        out.unlink(missing_ok=True)
        return ToolResult(False, "I couldn't create the zip.")
    shown = f"data\\tmp\\{out.name}"
    return ToolResult(True, f"Zipped {_display(p)}: {n_files} files, {_human(out.stat().st_size)}. Zip: {shown}",
                      local_view=str(out))
