"""Focus mode: quiet voice, minimised distractions, a break reminder at the end. Light helper (PDF p.14).

  * ``focus_start`` (Safe): silences TTS, politely minimises the windows of the apps listed in
    ``focus.distracting_apps`` (a WM_SYSCOMMAND minimise, never a close), and schedules the break
    reminder through ``scheduler.schedule_once``.
  * ``focus_close_distractions`` (Confirm): asks those same apps to close (WM_CLOSE posted to their
    windows, so an app with unsaved work can still ask to save). Only the configured names, never a
    system process, and nothing is ever force-ended.
  * ``focus_stop`` / ``focus_status`` (Safe).

State is in memory plus the scheduler job: a restart simply ends focus mode. There is no timer or
thread of its own; the end of the period arrives as the reminder notification.
"""
from __future__ import annotations

import logging
import math
import threading
from datetime import datetime, timedelta
from typing import Any, Optional

import bus
import config
from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.focus")

END_TEXT = "Focus time is over. Take a break."
MAX_MINUTES = 240

_lock = threading.RLock()
_state: dict[str, Any] = {"until": None, "job": None, "quiet": False}
_notifier_registered = False


# ------------------------------------------------------------------ OS helpers (replaced in tests)

def _tts() -> Any:
    try:
        import tts

        return tts
    except Exception:
        log.debug("tts is not available", exc_info=True)
        return None


def _scheduler() -> Any:
    import scheduler

    return scheduler


def _app_windows() -> list[tuple[int, int, str]]:
    """Visible top-level windows as (hwnd, pid, title)."""
    from tools import apps

    return apps._top_windows()


def _process_stem(pid: int) -> str:
    from tools import apps

    return apps._proc_name(pid)


def _norm(name: str) -> str:
    from tools import apps

    return apps._norm(name)


def _protected() -> frozenset:
    from tools import apps

    return apps._PROTECTED_PROCS


def _own_pids() -> set[int]:
    from tools import apps

    return apps._own_pids()


def _minimise(hwnd: int) -> None:
    """A polite minimise: post WM_SYSCOMMAND / SC_MINIMIZE. The app can ignore it; nothing is closed."""
    import win32con
    import win32gui

    if win32gui.IsIconic(hwnd):
        return
    win32gui.PostMessage(hwnd, win32con.WM_SYSCOMMAND, win32con.SC_MINIMIZE, 0)


def _ask_close(hwnd: int) -> None:
    from tools import apps

    apps._post_close(hwnd)


# ------------------------------------------------------------------ matching the configured apps

def _cfg() -> dict:
    try:
        return dict(config.load_config().get("focus") or {})
    except Exception:
        return {}


def distracting_names() -> list[str]:
    """Plain app names from the config. Anything odd or protected is dropped."""
    out: list[str] = []
    protected = _protected()
    for raw in _cfg().get("distracting_apps") or []:
        n = _norm(str(raw))
        if n and len(n) >= 3 and n not in protected and n not in out:
            out.append(n)
    return out


def _matching_windows() -> list[tuple[int, str]]:
    """(hwnd, app name) of windows that belong to a configured distracting app. Never our own, never system."""
    names = distracting_names()
    if not names:
        return []
    protected, own = _protected(), _own_pids()
    found: list[tuple[int, str]] = []
    for hwnd, pid, _title in _app_windows():
        if pid in own:
            continue
        stem = _norm(_process_stem(pid))
        if not stem or stem in protected:
            continue
        for n in names:
            if stem == n or (len(n) >= 5 and stem.startswith(n)):
                found.append((hwnd, n))
                break
    return found


# ------------------------------------------------------------------ state

def _set_quiet(on: bool) -> None:
    mod = _tts()
    if mod is None:
        return
    try:
        mod.set_quiet(on)
    except Exception:
        log.debug("tts.set_quiet failed", exc_info=True)


def _cancel_job() -> None:
    job = _state.get("job")
    _state["job"] = None
    if job:
        try:
            _scheduler().cancel_job(job)
        except Exception:
            log.debug("could not cancel the focus job", exc_info=True)


def _end() -> bool:
    """Leave focus mode. True when it was on."""
    with _lock:
        was_on = _state["until"] is not None
        _state["until"] = None
        _cancel_job()
        if _state["quiet"]:
            _state["quiet"] = False
            _set_quiet(False)
    return was_on


def _on_notify(title: str, text: str, opts: dict) -> None:
    """bus notifier: the break reminder arriving means the focus period is over, so un-quiet."""
    if END_TEXT in (text or "") and _state["until"] is not None:
        with _lock:
            _state["job"] = None                   # it has just fired
        _end()


def _register_notifier() -> None:
    global _notifier_registered
    if not _notifier_registered:
        _notifier_registered = True
        bus.register_notifier(_on_notify)


def _minutes_left() -> Optional[int]:
    until = _state["until"]
    if until is None:
        return None
    return max(0, math.ceil((until - datetime.now()).total_seconds() / 60))


# ------------------------------------------------------------------ tools

@tool("focus_start", tier=Tier.SAFE, group="focus", params={"minutes": "How long to focus, in minutes"})
def focus_start(minutes: int = 50) -> ToolResult:
    """Start focus mode: quiet voice, minimise distracting apps, remind me to take a break."""
    try:
        default = int(_cfg().get("default_minutes", 50))
    except (TypeError, ValueError):
        default = 50
    minutes = int(minutes) if int(minutes) > 0 else default
    minutes = max(1, min(minutes, MAX_MINUTES))
    with _lock:
        _end()                          # restarting replaces the old session
        _register_notifier()
        until = datetime.now() + timedelta(minutes=minutes)
        try:
            _state["job"] = _scheduler().schedule_once(until, END_TEXT, kind="reminder")
        except Exception:
            log.warning("could not schedule the break reminder", exc_info=True)
            return ToolResult(False, "I couldn't set up the break reminder, so I didn't start focus mode.")
        _state["until"] = until
        _state["quiet"] = True
        _set_quiet(True)
    names: list[str] = []
    for hwnd, name in _matching_windows():
        try:
            _minimise(hwnd)
            if name not in names:
                names.append(name)
        except Exception:
            log.debug("could not minimise a window", exc_info=True)
    extra = f" Minimised {', '.join(names)}." if names else ""
    return ToolResult(True, f"Focus mode on for {minutes} minute{'s' if minutes != 1 else ''}. I'll stay quiet.{extra}")


@tool("focus_close_distractions", tier=Tier.CONFIRM, group="focus", remote_blocked=True)
def focus_close_distractions() -> ToolResult:
    """Ask the configured distracting apps to close (they may ask to save first)."""
    wins = _matching_windows()
    if not wins:
        return ToolResult(True, "None of the distracting apps are open.")
    names: list[str] = []
    for hwnd, name in wins:
        try:
            _ask_close(hwnd)
            if name not in names:
                names.append(name)
        except Exception:
            log.debug("could not ask a window to close", exc_info=True)
    if not names:
        return ToolResult(False, "I couldn't ask those apps to close.")
    return ToolResult(True, f"Asked {', '.join(names)} to close ({len(wins)} window{'s' if len(wins) != 1 else ''}). "
                            "They may be waiting for you to save.")


@tool("focus_stop", tier=Tier.SAFE, group="focus")
def focus_stop() -> ToolResult:
    """Stop focus mode and let me talk again."""
    if _end():
        return ToolResult(True, "Focus mode is off.")
    return ToolResult(True, "Focus mode wasn't on.")


@tool("focus_status", tier=Tier.SAFE, group="focus")
def focus_status() -> ToolResult:
    """Is focus mode on, and how long is left."""
    left = _minutes_left()
    if left is None:
        return ToolResult(True, "Focus mode is off.")
    return ToolResult(True, f"Focus mode is on: about {left} minute{'s' if left != 1 else ''} left.")
