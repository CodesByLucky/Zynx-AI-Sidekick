"""Crash visibility (review M5, roadmap N7). Under autostart (pythonw) there is no console: Python drops an uncaught
exception in a thread, and a native crash (onnxruntime, PortAudio, Qt) ends the process without a trace. This module
puts both in logs/crash.log.

    crashlog.install()       as early as possible in main(); idempotent; returns the log path
    crashlog.record(...)     write one Python-level crash entry (the hooks call it; main's own hook may too)
    crashlog.uninstall()     give the hooks back (tests)

What it hooks: sys.excepthook (main thread), threading.excepthook (every other thread), sys.unraisablehook
(exceptions in __del__ and callbacks) and faulthandler (a native crash dumps every thread's Python stack). The file
is opened once and kept open for the life of the process, because faulthandler writes to the raw handle from inside
the crashing process. A file over about 1 MB is moved to crash.log.1 once, at install.

Each Python-level entry is "=== <timestamp> thread=<name> (<hook>) ===" plus the traceback and nothing else. A
traceback can quote an exception message, so well-known secret shapes (bot and API tokens, bearer headers,
password= values) are masked before anything is written.
"""
from __future__ import annotations

import datetime
import faulthandler
import logging
import os
import re
import sys
import threading
import traceback
from pathlib import Path
from types import TracebackType
from typing import Any, Optional, TextIO

log = logging.getLogger("zynx.crash")

FILE_NAME = "crash.log"
MAX_BYTES = 1_000_000                       # rotate once at install above this
RUNAWAY_FACTOR = 2                          # a crash loop inside one run stops writing at this many times MAX_BYTES

_lock = threading.Lock()
_file: Optional[TextIO] = None
_path: Optional[Path] = None
_written = 0
_prev: dict[str, Any] = {}                  # the hooks we replaced, for chaining and uninstall()
_fault_was_enabled = False

_SECRET_PATTERNS = (
    re.compile(r"(?<!\d)\d{5,}:[A-Za-z0-9_-]{20,}"),                                # Telegram bot token (also in .../bot<token>/)
    re.compile(r"\b(?:gsk|sk|ghp|gho|ghu|ghs|ghr|xox[abp])[-_][A-Za-z0-9_-]{12,}"),   # Groq / OpenAI / GitHub / Slack
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bya29\.[A-Za-z0-9._-]{20,}"),                                     # Google access token
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"),
)
_KEY_VALUE = re.compile(r"(?i)\b(api[_-]?key|token|secret|password|passwd|pwd|authorization)(\s*[=:]\s*)[^\s,;&\"']+")


def log_path() -> Path:
    """logs/crash.log under the LOGS_DIR in force right now (read from config at call time)."""
    import config

    return Path(config.LOGS_DIR) / FILE_NAME


def redact(text: str) -> str:
    """Mask token-shaped strings; keeps line breaks and everything else, so a traceback stays readable."""
    for pat in _SECRET_PATTERNS:
        text = pat.sub("<hidden>", text)
    return _KEY_VALUE.sub(r"\1\2<hidden>", text)


def _stamp() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _rotate(path: Path) -> None:
    try:
        if path.is_file() and path.stat().st_size >= MAX_BYTES:
            os.replace(path, path.with_name(path.name + ".1"))
    except OSError:
        log.debug("could not rotate %s", path, exc_info=True)


def _write(text: str) -> None:
    """Append to the open crash file. Never raises: this runs while something else is already failing."""
    global _written
    f = _file
    if f is None:
        return
    try:
        with _lock:
            if _written > MAX_BYTES * RUNAWAY_FACTOR:
                return                                        # a crash loop must not fill the disk
            f.write(text)
            f.flush()
            _written += len(text)
            if _written > MAX_BYTES * RUNAWAY_FACTOR:
                f.write("=== crash log full for this run; later crashes are not written ===\n")
                f.flush()
    except Exception:
        pass


def record(exc_type: Any, exc: Any, tb: Optional[TracebackType], thread: str = "", where: str = "excepthook") -> None:
    """One Python-level crash entry: timestamp, thread name, traceback. Also logged at CRITICAL to zynx.log."""
    name = thread or threading.current_thread().name
    try:
        body = redact("".join(traceback.format_exception(exc_type, exc, tb)))
    except Exception:
        body = f"{getattr(exc_type, '__name__', exc_type)}: (traceback could not be formatted)\n"
    _write(f"=== {_stamp()} thread={name} ({where}) ===\n{body}{'' if body.endswith(chr(10)) else chr(10)}\n")
    try:
        log.critical("uncaught exception in thread %s (%s)\n%s", name, where, body)
    except Exception:
        pass


def _excepthook(exc_type: Any, exc: Any, tb: Optional[TracebackType]) -> None:
    if not issubclass(exc_type, KeyboardInterrupt):
        record(exc_type, exc, tb, thread="MainThread", where="sys.excepthook")
    prev = _prev.get("excepthook")
    if prev is not None:
        try:
            prev(exc_type, exc, tb)
        except Exception:
            pass


def _threading_hook(args: Any) -> None:
    if args.exc_type is not SystemExit:                       # a thread calling sys.exit() is not a crash
        thread = args.thread.name if args.thread is not None else "(unknown thread)"
        record(args.exc_type, args.exc_value, args.exc_traceback, thread=thread, where="threading.excepthook")
    prev = _prev.get("threading")
    if prev is not None:
        try:
            prev(args)
        except Exception:
            pass


def _unraisable_hook(unraisable: Any) -> None:
    msg = getattr(unraisable, "err_msg", None) or "unraisable exception"
    exc_type = getattr(unraisable, "exc_type", None) or Exception
    record(exc_type, getattr(unraisable, "exc_value", None), getattr(unraisable, "exc_traceback", None),
           where=f"sys.unraisablehook: {msg}")
    prev = _prev.get("unraisable")
    if prev is not None:
        try:
            prev(unraisable)
        except Exception:
            pass


def install(path: Optional[Path] = None) -> Path:
    """Hook the process and open logs/crash.log (or `path`). Idempotent: later calls return the same path."""
    global _file, _path, _written, _fault_was_enabled
    with _lock:
        if _file is not None and _path is not None:
            return _path
        target = Path(path) if path is not None else log_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        _rotate(target)
        f = open(target, "a", encoding="utf-8", buffering=1)          # kept open on purpose, see the module docstring
        _file, _path, _written = f, target, 0
        _fault_was_enabled = faulthandler.is_enabled()
        faulthandler.enable(file=f, all_threads=True)
        _prev.update(excepthook=sys.excepthook, threading=threading.excepthook, unraisable=sys.unraisablehook)
        sys.excepthook = _excepthook
        threading.excepthook = _threading_hook
        sys.unraisablehook = _unraisable_hook
    # The start marker dates a native crash dump (faulthandler's own lines carry no time).
    _write(f"--- {_stamp()} start pid={os.getpid()} ---\n")
    return target


def uninstall() -> None:
    """Undo install(): put the earlier hooks back, switch faulthandler off and close the file."""
    global _file, _path
    with _lock:
        f, _file, _path = _file, None, None
        if f is None:
            return
        if sys.excepthook is _excepthook:
            sys.excepthook = _prev.get("excepthook") or sys.__excepthook__
        if threading.excepthook is _threading_hook:
            threading.excepthook = _prev.get("threading") or threading.__excepthook__
        if sys.unraisablehook is _unraisable_hook:
            sys.unraisablehook = _prev.get("unraisable") or sys.__unraisablehook__
        _prev.clear()
        try:
            faulthandler.disable()
            if _fault_was_enabled:
                faulthandler.enable()
        except Exception:
            pass
        try:
            f.close()
        except Exception:
            pass


def installed() -> bool:
    return _file is not None
