"""App tools: open, close, list and switch to apps.

``os.startfile`` plus a Start Menu shortcut lookup to open, psutil and pywin32 to list, close and
switch. Only fixed aliases and the user's own Start Menu shortcuts can be launched (never a path or
a command line the model made up), and shells / registry / admin consoles are never opened.
"""
from __future__ import annotations

import difflib
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

import psutil

from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.apps")

# Spoken name -> what ShellExecute is given. Fixed in code, never from the model.
_ALIASES: dict[str, str] = {
    "notepad": "notepad.exe", "calculator": "calc.exe", "calc": "calc.exe", "paint": "mspaint.exe",
    "file explorer": "explorer.exe", "explorer": "explorer.exe", "task manager": "taskmgr.exe",
    "snipping tool": "snippingtool.exe", "settings": "ms-settings:", "windows settings": "ms-settings:",
}
# Process names to look for when closing, by spoken name.
_PROCESS_ALIASES: dict[str, tuple[str, ...]] = {
    "vs code": ("code",), "vscode": ("code",), "visual studio code": ("code",),
    "chrome": ("chrome",), "google chrome": ("chrome",), "edge": ("msedge",), "microsoft edge": ("msedge",),
    "word": ("winword",), "excel": ("excel",), "powerpoint": ("powerpnt",), "outlook": ("outlook",),
    "calculator": ("calculatorapp", "calc", "calculator"), "paint": ("mspaint",),
    "notepad": ("notepad",), "firefox": ("firefox",), "spotify": ("spotify",), "vlc": ("vlc",),
    "teams": ("ms-teams", "teams"), "whatsapp": ("whatsapp",), "telegram": ("telegram",),
}
# Never opened, whatever the user or a model asks. Names are normalised (lowercase letters and digits only).
_DENY_EXACT = frozenset({
    "cmd", "wt", "mmc", "bash", "wsl", "python", "pythonw", "services", "winsat", "secpol",
    "terminal", "msconfig", "gpedit", "regedit", "certmgr", "wscript", "cscript", "mshta", "rundll32",
})
_DENY_CONTAINS = (
    "powershell", "pwsh", "commandprompt", "windowsterminal", "registryeditor", "systemconfiguration",
    "grouppolicy", "localsecuritypolicy", "computermanagement", "eventviewer", "devicemanager",
    "diskmanagement", "taskscheduler", "windowssubsystemforlinux",
)
# Never closed.
_PROTECTED_PROCS = frozenset({
    "system", "registry", "smss", "csrss", "wininit", "winlogon", "services", "lsass", "svchost", "dwm",
    "fontdrvhost", "explorer", "sihost", "taskhostw", "ctfmon", "searchhost", "startmenuexperiencehost",
    "shellexperiencehost", "runtimebroker", "python", "pythonw", "memcompression", "securityhealthservice",
    "msmpeng", "wmiprvse", "audiodg", "spoolsv",
})

_INDEX_TTL_S = 300
_index_lock = threading.Lock()
_index: dict[str, Any] = {"at": 0.0, "items": {}}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _start_menu_dirs() -> list[Path]:
    dirs = []
    for var in ("ProgramData", "APPDATA"):
        base = os.environ.get(var)
        if base:
            dirs.append(Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
    return dirs


def _start_menu_index(force: bool = False) -> dict[str, Path]:
    """Shortcut display name -> .lnk path, cached for a few minutes."""
    with _index_lock:
        if not force and _index["items"] and time.time() - _index["at"] < _INDEX_TTL_S:
            return _index["items"]
        items: dict[str, Path] = {}
        for base in _start_menu_dirs():
            if not base.is_dir():
                continue
            root_depth = len(base.parts)
            for dirpath, dirnames, filenames in os.walk(base):
                if len(Path(dirpath).parts) - root_depth >= 3:
                    dirnames[:] = []
                for fn in filenames:
                    if fn.lower().endswith(".lnk") and "uninstall" not in fn.lower():
                        items.setdefault(fn[:-4], Path(dirpath) / fn)
        _index["items"], _index["at"] = items, time.time()
        return items


def _lnk_target(path: Path) -> str:
    """Target executable of a shortcut ('' when it cannot be read)."""
    try:
        import win32com.client

        return str(win32com.client.Dispatch("WScript.Shell").CreateShortCut(str(path)).TargetPath or "")
    except Exception:
        log.debug("could not read shortcut %s", path, exc_info=True)
        return ""


def _find_shortcut(name: str) -> Optional[tuple[str, Path]]:
    idx = _start_menu_index()
    key = _norm(name)
    if not key:
        return None
    by_norm = {_norm(n): n for n in idx}
    if key in by_norm:
        n = by_norm[key]
        return n, idx[n]
    starts = sorted((k for k in by_norm if k.startswith(key)), key=len)
    if starts:
        n = by_norm[starts[0]]
        return n, idx[n]
    if len(key) >= 3:
        contains = sorted((k for k in by_norm if key in k), key=len)
        if contains:
            n = by_norm[contains[0]]
            return n, idx[n]
    close = difflib.get_close_matches(key, list(by_norm), n=1, cutoff=0.8)
    if close:
        n = by_norm[close[0]]
        return n, idx[n]
    return None


def _denied(*names: str) -> bool:
    """True when any of these names (spoken name, shortcut name, target exe) is a shell or admin console."""
    for n in names:
        if not n:
            continue
        for cand in {_norm(n), _norm(Path(n).stem)}:
            if cand in _DENY_EXACT or any(tok in cand for tok in _DENY_CONTAINS):
                return True
    return False


def _plain_name(name: str) -> bool:
    return bool(name) and len(name) <= 60 and not re.search(r'[\\/:*?"<>|\x00-\x1f]', name)


@tool("open_app", tier=Tier.SAFE, group="apps", params={"name": "App name as the user says it, e.g. Chrome or Notepad"})
def open_app(name: str) -> ToolResult:
    """Open an application by name (Start Menu shortcut or a built-in Windows app)."""
    name = (name or "").strip()
    if not _plain_name(name):
        return ToolResult(False, "Give me the app's name, not a path or command.")
    if _denied(name):
        return ToolResult(False, f"I won't open {name}.")
    alias = _ALIASES.get(name.lower())
    if alias:
        os.startfile(alias)
        return ToolResult(True, f"Opened {name}.")
    found = _find_shortcut(name)
    if found is None:
        return ToolResult(False, f"I couldn't find an app called {name}.")
    display, lnk = found
    if _denied(display, _lnk_target(lnk)):
        return ToolResult(False, f"I won't open {display}.")
    os.startfile(str(lnk))
    return ToolResult(True, f"Opened {display}.")


# ------------------------------------------------------------------ windows and processes

def _top_windows() -> list[tuple[int, int, str]]:
    """Visible, titled top-level windows as (hwnd, pid, title)."""
    import ctypes

    import win32con
    import win32gui
    import win32process

    out: list[tuple[int, int, str]] = []

    def cloaked(hwnd: int) -> bool:
        try:
            val = ctypes.c_int(0)
            ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(val), ctypes.sizeof(val))
            return bool(val.value)
        except Exception:
            return False

    def cb(hwnd: int, _: Any) -> bool:
        try:
            if not win32gui.IsWindowVisible(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd)
            if not title or title == "Program Manager":
                return True
            if win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE) & win32con.WS_EX_TOOLWINDOW:
                return True
            if cloaked(hwnd):
                return True
            out.append((hwnd, win32process.GetWindowThreadProcessId(hwnd)[1], title))
        except Exception:
            pass
        return True

    win32gui.EnumWindows(cb, None)
    return out


def _proc_name(pid: int) -> str:
    try:
        return Path(psutil.Process(pid).name()).stem
    except Exception:
        return ""


def _iter_processes() -> list[Any]:
    return list(psutil.process_iter(["pid", "name"]))


def _post_close(hwnd: int) -> None:
    import win32con
    import win32gui

    win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)


def _focus(hwnd: int) -> bool:
    import ctypes

    import win32con
    import win32gui

    try:
        if win32gui.IsIconic(hwnd):
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        try:
            win32gui.SetForegroundWindow(hwnd)
        except Exception:                       # Windows blocks it unless an input event just happened
            ctypes.windll.user32.keybd_event(0x12, 0, 0, 0)          # tap Alt
            ctypes.windll.user32.keybd_event(0x12, 0, 2, 0)
            win32gui.SetForegroundWindow(hwnd)
        return True
    except Exception:
        log.debug("could not focus window", exc_info=True)
        return False


@tool("list_running_apps", tier=Tier.SAFE, group="apps", data_revealing=True)
def list_running_apps() -> ToolResult:
    """List the apps that currently have a window open."""
    wins = _top_windows()
    by_proc: dict[str, list[str]] = {}
    for _, pid, title in wins:
        by_proc.setdefault(_proc_name(pid) or "unknown", []).append(title)
    if not by_proc:
        return ToolResult(True, "No app windows are open.")
    names = sorted(by_proc, key=str.lower)
    local = "\n".join(f"{n}: " + " | ".join(t[:80] for t in by_proc[n][:4]) for n in names)
    return ToolResult(True, f"{len(names)} apps running: " + ", ".join(names), local_view=local)


@tool("switch_to_app", tier=Tier.SAFE, group="apps", params={"name": "App name or part of its window title"})
def switch_to_app(name: str) -> ToolResult:
    """Bring an open app's window to the front."""
    name = (name or "").strip()
    if not _plain_name(name):
        return ToolResult(False, "Give me the app's name.")
    key = _norm(name)
    wins = _top_windows()
    wanted = set(_PROCESS_ALIASES.get(name.lower(), ())) | {key}
    pick = next((w for w in wins if _norm(_proc_name(w[1])) in wanted), None)
    if pick is None:
        pick = next((w for w in wins if key and key in _norm(w[2])), None)
    if pick is None:
        return ToolResult(False, f"I don't see {name} open.")
    if not _focus(pick[0]):
        return ToolResult(False, f"I couldn't bring {name} to the front.")
    return ToolResult(True, f"Switched to {name}.")


def _own_pids() -> set[int]:
    pids = {os.getpid()}
    try:
        pids.update(p.pid for p in psutil.Process().parents())
    except Exception:
        pass
    return pids


def _procs_for(name: str) -> list[Any]:
    """Running processes the spoken name refers to (exact process names only, never substrings)."""
    spoken = name.lower().strip()
    own = _own_pids()
    procs = _iter_processes()

    def pick(stems: set[str]) -> list[Any]:
        out = []
        for p in procs:
            stem = _norm(Path(p.info.get("name") or "").stem)
            if stem in stems and stem not in _PROTECTED_PROCS and p.info.get("pid") not in own:
                out.append(p)
        return out

    out = pick({_norm(spoken)} | {_norm(s) for s in _PROCESS_ALIASES.get(spoken, ())})
    if not out:                                   # "Google Chrome" shortcut -> chrome.exe
        found = _find_shortcut(name)
        target = _lnk_target(found[1]) if found else ""
        if target:
            out = pick({_norm(Path(target).stem)})
    return out


@tool("close_app", tier=Tier.CONFIRM, group="apps", params={"name": "App name, e.g. Notepad"})
def close_app(name: str) -> ToolResult:
    """Close an app: ask its windows to close (so it can offer to save), or end it if it has none."""
    name = (name or "").strip()
    if not _plain_name(name):
        return ToolResult(False, "Give me the app's name.")
    if _norm(name) in _PROTECTED_PROCS:
        return ToolResult(False, f"I won't close {name}.")
    procs = _procs_for(name)
    if not procs:
        return ToolResult(False, f"I don't see {name} running.")
    if len(procs) > 60:
        return ToolResult(False, f"{name} matches too many processes; I won't close it.")
    pids = {p.info["pid"] for p in procs}
    windows = [w for w in _top_windows() if w[1] in pids]
    if windows:
        for hwnd, _, _ in windows:
            _post_close(hwnd)
        return ToolResult(True, f"Asked {name} to close ({len(windows)} window{'s' if len(windows) != 1 else ''}); "
                                "it may be waiting for you to save.")
    ended = 0
    for p in procs:
        try:
            p.terminate()
            ended += 1
        except Exception:
            log.debug("could not terminate %s", p.info.get("pid"), exc_info=True)
    if not ended:
        return ToolResult(False, f"I couldn't close {name}.")
    return ToolResult(True, f"Closed {name}.")
