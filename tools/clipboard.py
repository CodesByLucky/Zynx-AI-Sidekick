"""Clipboard history: the last few text items you copied, kept locally. Light helper (PDF p.14, p.28).

A ClipboardWatcher (QObject on the Qt main thread) listens to ``QClipboard.dataChanged``: it is signal
driven, so there is no timer and no polling. Text items are stored in the ``clipboard`` table of the
data database (newest last), at most ``clipboard.max_items`` items of at most ``clipboard.max_chars``
characters each.

Privacy (PDF p.28: "local only, can be paused, passwords and one-time codes are not stored"):
  * paused => nothing is read or stored
  * items that look like passwords, one-time codes, API keys, JWTs, private keys or card numbers are
    NEVER stored (see ``sensitive_reason``), and neither is anything a password manager marks as
    "exclude from clipboard history"
  * the text is only ever in ``local_view``; a cloud model sees counts ("3 items, newest 2 min ago")
  * nothing here logs clipboard text

Tools run on worker threads, so putting an item back on the clipboard is queued onto the Qt thread.
Qt is imported lazily: importing this module costs almost nothing and works headless.
"""
from __future__ import annotations

import contextlib
import logging
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import config
from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.clipboard")

_SCHEMA = """CREATE TABLE IF NOT EXISTS clipboard (
    id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, created TEXT NOT NULL)"""
DEFAULT_MAX_ITEMS = 50
DEFAULT_MAX_CHARS = 5000
PREVIEW_CHARS = 500                      # per item in a history listing (clipboard_paste puts back the whole item)
PASTE_TIMEOUT_S = 3.0

# Clipboard formats a password manager (or Windows itself) sets to say "do not record this".
_EXCLUDE_FORMATS = ("ExcludeClipboardContentFromMonitorProcessing", "CanIncludeInClipboardHistory")

_paused = False                          # in memory: a restart starts recording again
_watcher: Any = None


# ------------------------------------------------------------------ settings and storage

def _cfg() -> dict:
    try:
        return dict(config.load_config().get("clipboard") or {})
    except Exception:
        return {}


def max_items() -> int:
    try:
        return max(1, int(_cfg().get("max_items", DEFAULT_MAX_ITEMS)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_ITEMS


def max_chars() -> int:
    try:
        return max(1, int(_cfg().get("max_chars", DEFAULT_MAX_CHARS)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_CHARS


def db_path() -> Path:
    return Path(config.DATA_DIR) / getattr(config, "DB_NAME", "zynx.db")


@contextlib.contextmanager
def _db():
    p = db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p, timeout=10)
    con.row_factory = sqlite3.Row
    try:
        con.execute(_SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


# ------------------------------------------------------------------ privacy filters

_API_KEY_PATTERNS = (
    re.compile(r"(?<![A-Za-z0-9])gsk_[A-Za-z0-9]{12,}"),                              # Groq
    re.compile(r"(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,})"),   # GitHub
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_\-]{16,}"),                            # OpenAI / Anthropic style
    re.compile(r"(?<![A-Za-z0-9])[sr]k_(?:live|test)_[A-Za-z0-9]{12,}"),              # Stripe
    re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"),                   # AWS access key id
    re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_\-]{30,}"),                           # Google API key
    re.compile(r"(?<![A-Za-z0-9])xox[abprs]-[A-Za-z0-9\-]{10,}"),                     # Slack
    re.compile(r"(?<![A-Za-z0-9])(?:glpat|hf|npm)[_-][A-Za-z0-9_\-]{20,}"),           # GitLab / Hugging Face / npm
    re.compile(r"(?<!\d)\d{8,10}:[A-Za-z0-9_\-]{35}(?![A-Za-z0-9_\-])"),              # Telegram bot token
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]{20,}=*"),                          # Authorization: Bearer ...
)
_JWT = re.compile(r"(?<![A-Za-z0-9_\-])eyJ[A-Za-z0-9_\-]{4,}\.[A-Za-z0-9_\-]{4,}\.[A-Za-z0-9_\-]*")
_PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY")
# card numbers: 13-19 digits in one run, or the usual 4-4-4-x and 4-6-5 groupings
_CARD_PATTERNS = (
    re.compile(r"(?<!\d)\d{13,19}(?!\d)"),
    re.compile(r"(?<!\d)\d{4}([ -])\d{4}\1\d{4}\1\d{1,7}(?!\d)"),
    re.compile(r"(?<!\d)\d{4}([ -])\d{6}\1\d{4,5}(?!\d)"),
)
_OTP_ONLY = re.compile(r"^\d{4,8}$|^\d{3}[ -]\d{3}$|^\d{4}[ -]\d{4}$")
_OTP_WORDS = re.compile(r"(?i)\b(?:otp|passcode|one[- ]time (?:code|password|pin)|"
                        r"(?:verification|security|authentication|confirmation|login|sign[- ]?in) (?:code|pin))\b")
_ASSIGNMENT = re.compile(
    r"(?i)\b(?:password|passwd|pwd|passcode|pin|secret|token|api[_ -]?key|access[_ -]?key|private[_ -]?key)\b"
    r"\s*[:=]\s*\S{4,}"
    r"|\b(?:password|passwd|pwd|passcode|pin)\s+is\s+\S{4,}")
_URLISH = re.compile(r"(?i)^(?:[a-z][a-z0-9+.\-]*://|www\.)\S+$")
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$")
_PATHISH = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|~?[\\/]|\.{1,2}[\\/])[\w\-. \\/:~()]+$|^[\w\-. ]+\\[\w\-. \\]+$")
_FILENAME = re.compile(r"(?i)^[\w\-.]+\.(?:pdf|docx?|xlsx?|pptx?|txt|csv|md|png|jpe?g|gif|zip|py|js|json|html?|mp[34]|exe|msi)$")


def _password_like(s: str) -> bool:
    """One token of 8-64 characters mixing letters with digits or symbols (structured text excepted)."""
    if not 8 <= len(s) <= 64 or re.search(r"\s", s):
        return False
    if _URLISH.match(s) or _EMAIL.match(s) or _PATHISH.match(s) or _FILENAME.match(s):
        return False
    has_alpha = any(c.isalpha() for c in s)
    has_digit = any(c.isdigit() for c in s)
    has_symbol = any(not c.isalnum() and c not in "_-." for c in s)
    return has_alpha and (has_digit or has_symbol)


def sensitive_reason(text: str) -> Optional[str]:
    """Why this text must never be stored (a short label, never the text itself), or None when it is fine."""
    s = (text or "").strip()
    if not s:
        return None
    for rx in _API_KEY_PATTERNS:
        if rx.search(s):
            return "api_key"
    if _JWT.search(s):
        return "jwt"
    if _PRIVATE_KEY.search(s):
        return "private_key"
    for rx in _CARD_PATTERNS:
        if rx.search(s):
            return "card_number"
    if _OTP_ONLY.match(s):
        return "one_time_code"
    if _OTP_WORDS.search(s) and re.search(r"(?<![\w.])\d{4,8}(?![\w.])", s):
        return "one_time_code"
    if _ASSIGNMENT.search(s):
        return "credential"
    if _password_like(s):
        return "password"
    return None


def looks_sensitive(text: str) -> bool:
    return sensitive_reason(text) is not None


# ------------------------------------------------------------------ the store (no Qt in here)

def is_paused() -> bool:
    return _paused


def set_paused(paused: bool) -> None:
    global _paused
    _paused = bool(paused)


def record(text: Any) -> bool:
    """Store one copied text unless paused / too long / sensitive / a consecutive repeat. True when stored."""
    if _paused or not isinstance(text, str):
        return False
    text = text.replace("\x00", "")
    if not text.strip() or len(text) > max_chars():
        return False
    why = sensitive_reason(text)
    if why:
        log.debug("clipboard item not stored (%s)", why)           # the label only, never the text
        return False
    with _db() as con:
        newest = con.execute("SELECT text FROM clipboard ORDER BY id DESC LIMIT 1").fetchone()
        if newest is not None and newest["text"] == text:
            return False
        con.execute("INSERT INTO clipboard (text, created) VALUES (?, ?)",
                    (text, datetime.now().isoformat(timespec="seconds")))
        con.execute("DELETE FROM clipboard WHERE id NOT IN (SELECT id FROM clipboard ORDER BY id DESC LIMIT ?)",
                    (max_items(),))
    return True


def history(n: Optional[int] = None) -> list[tuple[int, str, str]]:
    """Newest first: (id, text, created_iso)."""
    limit = max_items() if n is None else max(1, min(int(n), max_items()))
    with _db() as con:
        rows = con.execute("SELECT id, text, created FROM clipboard ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [(r["id"], r["text"], r["created"]) for r in rows]


def count() -> int:
    with _db() as con:
        return int(con.execute("SELECT COUNT(*) FROM clipboard").fetchone()[0])


def clear() -> int:
    """Delete the whole history. Returns how many items it held."""
    with _db() as con:
        n = int(con.execute("SELECT COUNT(*) FROM clipboard").fetchone()[0])
        con.execute("DELETE FROM clipboard")
    return n


def _ago(iso: str, now: Optional[datetime] = None) -> str:
    try:
        secs = ((now or datetime.now()) - datetime.fromisoformat(iso)).total_seconds()
    except (TypeError, ValueError):
        return "a while ago"
    if secs < 60:
        return "just now"
    if secs < 3600:
        return f"{int(secs // 60)} min ago"
    if secs < 86400:
        return f"{int(secs // 3600)} h ago"
    return f"{int(secs // 86400)} d ago"


# ------------------------------------------------------------------ the watcher (Qt main thread)

def _excluded_by_source(mime: Any) -> bool:
    """True when the app that set the clipboard asked not to be recorded (password managers do this)."""
    try:
        return any(any(tag in str(fmt) for tag in _EXCLUDE_FORMATS) for fmt in mime.formats())
    except Exception:
        return False


_watcher_class: Any = None


def __getattr__(name: str) -> Any:                  # ``tools.clipboard.ClipboardWatcher`` builds the Qt class on first use
    if name == "ClipboardWatcher":
        return _make_watcher_class()
    raise AttributeError(name)


def _make_watcher_class() -> Any:
    global _watcher_class
    if _watcher_class is not None:
        return _watcher_class
    from PySide6.QtCore import QObject, Qt, Signal, Slot
    from PySide6.QtGui import QGuiApplication

    class ClipboardWatcher(QObject):
        """Lives on the Qt main thread. Records on dataChanged; writes items back when asked."""

        paste_requested = Signal(str, object)           # (text, threading.Event to set when written)

        def __init__(self) -> None:
            super().__init__()
            self._clipboard = QGuiApplication.clipboard()
            self._last_written: Optional[str] = None
            self._clipboard.dataChanged.connect(self._on_changed)
            self.paste_requested.connect(self._on_paste_requested, Qt.QueuedConnection)

        def close(self) -> None:
            try:
                self._clipboard.dataChanged.disconnect(self._on_changed)
            except (RuntimeError, TypeError):
                pass

        @Slot()
        def _on_changed(self) -> None:
            if _paused:
                return                                  # paused: do not even read the clipboard
            try:
                mime = self._clipboard.mimeData()
                if mime is None or not mime.hasText() or _excluded_by_source(mime):
                    return
                text = mime.text()
                if text == self._last_written:
                    return                              # our own write-back (clipboard_paste, the panel)
                self._last_written = None
                record(text)
            except Exception:
                log.debug("clipboard change not recorded", exc_info=True)

        def write(self, text: str) -> None:
            self._last_written = text
            self._clipboard.setText(text)

        @Slot(str, object)
        def _on_paste_requested(self, text: str, done: Any) -> None:
            try:
                self.write(text)
            except Exception:
                log.warning("could not write to the clipboard", exc_info=True)
            finally:
                done.set()

    _watcher_class = ClipboardWatcher
    return ClipboardWatcher


def start_watcher() -> None:
    """Begin recording. Call on the Qt main thread once a QApplication exists (main.py does)."""
    global _watcher
    if _watcher is not None:
        return
    try:
        from PySide6.QtGui import QGuiApplication
    except ImportError:
        log.info("PySide6 is not installed; clipboard history is off")
        return
    if QGuiApplication.instance() is None:
        log.info("no Qt application (headless); clipboard history is off")
        return
    _watcher = _make_watcher_class()()
    log.info("clipboard history is on")


def stop_watcher() -> None:
    global _watcher
    w, _watcher = _watcher, None
    if w is not None:
        w.close()
        w.deleteLater()


def watcher_running() -> bool:
    return _watcher is not None


def put_on_clipboard(text: str, timeout: float = PASTE_TIMEOUT_S) -> bool:
    """Put text on the system clipboard from ANY thread (the write itself happens on the Qt thread).

    The write is not recorded again, so the history order does not change. False when there is no watcher.
    """
    w = _watcher
    if w is None:
        return False
    from PySide6.QtCore import QThread

    if QThread.currentThread() == w.thread():
        w.write(text)
        return True
    done = threading.Event()
    w.paste_requested.emit(text, done)                 # queued: delivered on the Qt main thread
    return done.wait(timeout)


# ------------------------------------------------------------------ tools

def _preview(text: str) -> str:
    return text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + f"... [{len(text) - PREVIEW_CHARS} more characters]"


@tool("clipboard_history", tier=Tier.SAFE, group="clipboard", private=True, data_revealing=True,
      params={"n": "How many recent items to list (1 is the newest)"})
def clipboard_history(n: int = 5) -> ToolResult:
    """List the most recent things you copied."""
    items = history(max(1, int(n)))
    note = " Recording is paused." if _paused else ""
    if not items:
        return ToolResult(True, "The clipboard history is empty." + note)
    k = len(items)
    cloud = f"{k} item{'s' if k != 1 else ''}, newest {_ago(items[0][2])}." + note
    local = "\n".join(f"{i}. ({_ago(created)}) {_preview(text)}" for i, (_id, text, created) in enumerate(items, 1))
    return ToolResult(True, cloud, local_view=local)


@tool("clipboard_paste", tier=Tier.SAFE, group="clipboard", private=True, data_revealing=True, mutates_data=True,
      params={"index": "Which item to put back on the clipboard: 1 is the newest, 2 the one before it"})
def clipboard_paste(index: int = 2) -> ToolResult:
    """Put an earlier clipboard item back on the clipboard (then press Ctrl+V)."""
    index = int(index)
    items = history()
    if index < 1:
        return ToolResult(False, "Use 1 for the newest item, 2 for the one before it, and so on.")
    if index > len(items):
        have = f"only {len(items)}" if items else "no"
        return ToolResult(False, f"The clipboard history has {have} item{'s' if len(items) != 1 else ''}.")
    text = items[index - 1][1]
    if not put_on_clipboard(text):
        return ToolResult(False, "I can't reach the clipboard right now (no desktop session).")
    return ToolResult(True, f"Put item {index} ({len(text)} characters) back on the clipboard. Press Ctrl+V to paste it.",
                      local_view=f"Item {index} is on the clipboard: {_preview(text)[:200]}")


@tool("clipboard_pause", tier=Tier.SAFE, group="clipboard", private=True, data_revealing=True, mutates_data=True,
      params={"paused": "true to stop recording, false to start again"})
def clipboard_pause(paused: bool = True) -> ToolResult:
    """Pause or resume the clipboard history."""
    set_paused(paused)
    return ToolResult(True, "Clipboard history is paused. Nothing you copy is stored." if _paused
                      else "Clipboard history is recording again.")


@tool("clipboard_clear", tier=Tier.CONFIRM, group="clipboard", private=True, data_revealing=True, mutates_files=False,
      mutates_data=True)
def clipboard_clear() -> ToolResult:
    """Delete the whole clipboard history."""
    n = clear()
    return ToolResult(True, f"Cleared the clipboard history ({n} item{'s' if n != 1 else ''}).")
