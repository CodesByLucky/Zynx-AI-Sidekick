"""Passive component health registry (roadmap N8). Nothing here polls.

Components report when something happens (``health.report("voice", False, "mic stream died")``), and the
readers (Telegram ``/status``, the tray tooltip) look at ``snapshot()`` / ``summary()``. State lives in memory
only, so a restart starts clean. Importing this module costs nothing: it uses only the standard library.

Rules for callers: report from any thread, never raise (a report is best effort), keep ``detail`` short and
free of user content (a type name or a short reason is enough). This module scrubs obvious secrets and token
paths anyway, and cuts the detail to 160 characters, because the text ends up on the phone and in a tooltip.
"""
from __future__ import annotations

import re
import threading
import time
from typing import Callable

# Components the app knows about, in the order /status lists them. Unknown names are allowed and listed after.
KNOWN: tuple[str, ...] = ("voice", "tts", "telegram", "ollama", "groq", "scheduler", "indexer")

MAX_DETAIL = 160
_MAX_NAME = 40

_lock = threading.Lock()
_state: dict[str, dict] = {}
_listeners: list[Callable[[], None]] = []
_clock: Callable[[], float] = time.time          # module level so tests can fake the time

# Things that must never reach a phone message or a tooltip, even by accident.
_SECRET_PATTERNS = (
    re.compile(r"\b\d{5,}:[A-Za-z0-9_-]{20,}"),                                    # Telegram bot token
    re.compile(r"\b(?:gsk|sk|ghp|gho|ghu|ghs|ghr|xox[abp])[-_][A-Za-z0-9_-]{12,}"),  # Groq, OpenAI, GitHub, Slack
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),                                           # AWS key id
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\b[A-Za-z0-9_+/=-]{32,}\b"),                                      # any long opaque string
)
# "token=abc", "password: hunter2": keep the label, hide the value.
_KEY_VALUE = re.compile(r"(?i)\b(api[_-]?key|token|secret|password|passwd|pwd)(\s*[=:]\s*)[^\s,;&\"']+")
# A path that names a secret store (token.json, client_secret.json, credentials, keyring, .env): hide the path.
_SECRET_PATH = re.compile(
    r"(?i)(?:[A-Za-z]:)?[\\/][^\s\"']*(?:token|secret|credential|password|keyring|\.env|id_rsa)[^\s\"']*"
)
_USER_PATH = re.compile(r"(?i)[A-Za-z]:\\Users\\[^\\/\s\"']+")


def scrub(text: str) -> str:
    """Cut secrets, secret-store paths and the user-profile prefix out of ``text``, then limit its length."""
    out = " ".join(str(text).split())                       # one line, no control characters
    out = _SECRET_PATH.sub("<path>", out)
    out = _KEY_VALUE.sub(r"\1\2<hidden>", out)
    for pat in _SECRET_PATTERNS:
        out = pat.sub("<hidden>", out)
    out = _USER_PATH.sub("~", out)
    if len(out) > MAX_DETAIL:
        out = out[: MAX_DETAIL - 3].rstrip() + "..."
    return out


def report(component: str, ok: bool, detail: str = "") -> None:
    """Record that ``component`` is ok or failed now. Cheap, thread-safe, never raises.

    ``detail`` only matters for a failure (it becomes the last error text); an ok report ignores it.
    Listeners (``subscribe``) are called, outside the lock, only when the picture changes: a flip between
    ok and failed, or a failing component getting a new error text.
    """
    try:
        name = " ".join(str(component).split())[:_MAX_NAME] or "unknown"
        now = _clock()
        ok = bool(ok)
        with _lock:
            st = _state.get(name)
            changed = st is None or st["ok"] != ok
            if st is None:
                st = _state[name] = {"ok": ok, "since": now, "last_ok_at": None, "last_error_at": None, "detail": ""}
            elif st["ok"] != ok:
                st["ok"], st["since"] = ok, now
            if ok:
                st["last_ok_at"] = now
            else:
                text = scrub(detail)
                changed = changed or text != st["detail"]
                st["last_error_at"], st["detail"] = now, text
            listeners = list(_listeners) if changed else []
        for fn in listeners:
            try:
                fn()
            except Exception:       # a broken listener (a closed window) must not break the reporter
                pass
    except Exception:               # health is best effort; the component that reports must never fail for it
        pass


def snapshot() -> dict[str, dict]:
    """A copy of everything reported so far: ``{name: {ok, since, last_ok_at, last_error_at, detail}}``.

    Times are epoch seconds (``None`` when it never happened). ``detail`` is the LAST error text and is kept
    after the component recovers, so a reader can say "ok, but failed 12 minutes ago". Never-reported
    components are absent.
    """
    with _lock:
        return {name: dict(st) for name, st in _state.items()}


def _ordered(names: list[str]) -> list[str]:
    return sorted(names, key=lambda n: (KNOWN.index(n) if n in KNOWN else len(KNOWN), n))


def summary() -> str:
    """``"all ok"``, or ``"<component>: <detail>"`` for the first failing one (known components first)."""
    with _lock:
        failing = [(n, st["detail"]) for n, st in _state.items() if not st["ok"]]
    if not failing:
        return "all ok"
    details = dict(failing)
    first = _ordered(list(details))[0]
    return f"{first}: {details[first] or 'failed'}"


def subscribe(callback: Callable[[], None]) -> None:
    """Call ``callback()`` (no arguments, from the reporting thread) whenever the picture changes.

    The tray uses this to refresh its tooltip without a timer. The callback must be cheap and thread-safe.
    """
    with _lock:
        if callback not in _listeners:
            _listeners.append(callback)


def unsubscribe(callback: Callable[[], None]) -> None:
    with _lock:
        if callback in _listeners:
            _listeners.remove(callback)


def reset() -> None:
    """Forget every report (tests). Subscribers stay: their owners unsubscribe themselves."""
    with _lock:
        _state.clear()
