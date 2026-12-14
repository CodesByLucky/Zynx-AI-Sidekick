"""Task queue, event bridge and cross-component hooks.

Only two things cross thread boundaries:
  * the task queue  -> submit_task() puts a Task on the core asyncio loop's queue
  * the event bus   -> Bridge, a QObject whose signals carry state back to UI and TTS

Nothing outside the Qt main thread touches widgets. Emit a Bridge signal instead.
Qt delivers a signal to a QObject slot on that object's own thread (queued), so
UI slots must be methods of QObjects that live in the main thread.
"""
from __future__ import annotations

import asyncio
import ctypes
import logging
import secrets
import sys
import threading
import time
import unicodedata
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

log = logging.getLogger("zynx.bus")

try:
    from PySide6.QtCore import QObject, Signal

    _HAVE_QT = True
except Exception:  # headless tests without PySide6
    _HAVE_QT = False

# ---------------------------------------------------------------- vocabulary

SOURCES = ("voice", "chat", "telegram", "scheduler")
REMOTE_SOURCES = ("telegram",)
STATES = (
    "idle", "listening", "thinking", "working", "speaking",
    "needs_approval", "remote_task", "error", "sleeping",
)

# reply(text, files) is awaited by the core loop when a task finishes.
ReplyFn = Callable[[str, list], Awaitable[None]]


@dataclass
class TaskContext:
    """Per-task mutable state handed to safety.execute(). The model never sees it."""

    source: str
    sender_id: Optional[int] = None
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    tainted: bool = False                         # set once the task read untrusted content
    counters: dict = field(default_factory=dict)  # e.g. {"file_moves": 3, "model_steps": 2}
    # Hard capability limits, checked by safety.execute (the model never sees or sets them):
    #   allowed_tools: the tool names the model was offered in this turn (set by the brain); a call to any other
    #     name is refused. None = no limit, which is what the router's rule fast path runs with.
    #   private: the task is private (its data stays on the PC): it may not use web search, the agent browser or
    #     the phone file senders, whatever the model asks for. Once True it stays True.
    allowed_tools: Optional[frozenset] = None
    private: bool = False

    @property
    def is_remote(self) -> bool:
        return self.source in REMOTE_SOURCES


# Which channel the task that is running a tool came from (voice, chat, telegram, scheduler). A tool gets no task
# context, so safety._run publishes the source here around the call; asyncio.to_thread copies it to the worker.
# It exists so a tool can show a choice card on the right screen. It carries no authority.
tool_source: ContextVar[str] = ContextVar("zynx_tool_source", default="chat")


@dataclass
class Task:
    text: str
    source: str                                   # one of SOURCES
    sender_id: Optional[int] = None
    attachments: list = field(default_factory=list)
    reply: Optional[ReplyFn] = None               # channel-specific; None => core only logs
    ctx: TaskContext = field(init=False)
    # set by the core when a long reply is meant to be heard in full (the morning brief): the sentences to
    # speak one by one. Empty => the usual rule (short replies spoken, long ones chat only).
    speak_parts: list = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"unknown task source {self.source!r}")
        self.ctx = TaskContext(source=self.source, sender_id=self.sender_id)


# ---------------------------------------------------------------- the bridge

if _HAVE_QT:

    class Bridge(QObject):
        state_changed = Signal(str)      # one of STATES
        caption = Signal(str)            # one-line "Searching Downloads..." for the Working state
        say = Signal(str)                # speak this (TTS) and show in the speech bubble
        chat_message = Signal(str, str)  # (role "user"|"assistant", text) for the mascot chat box
        ask_approval = Signal(object)    # ApprovalRequest dict, see docs/CONTRACTS.md
        approval_done = Signal(str, str) # (approval_id, decision "approved"|"denied"|"expired")
        ask_choice = Signal(object)      # ChoiceRequest dict {id, summary, options, source, expires_at}, see ask_choice()
        choice_done = Signal(str, str)   # (choice_id, outcome "picked"|"dismissed"|"timeout"|"cancelled"|"paused")
        toast = Signal(str, str)         # (title, text) Windows notification
        paused_changed = Signal(bool)    # kill switch state
        mic_muted_changed = Signal(bool)
        quit_requested = Signal()

else:

    class Bridge:  # type: ignore[no-redef]
        """Placeholder so imports succeed without PySide6; use NullBridge in tests."""

        def __init__(self) -> None:
            raise RuntimeError("PySide6 is not installed")


class _Signal:
    """Minimal stand-in for a Qt signal (direct, same-thread calls)."""

    def __init__(self) -> None:
        self._slots: list[Callable[..., Any]] = []

    def connect(self, fn: Callable[..., Any]) -> None:
        self._slots.append(fn)

    def emit(self, *args: Any) -> None:
        for fn in list(self._slots):
            try:
                fn(*args)
            except Exception:
                log.exception("NullBridge slot failed")


class NullBridge:
    """Headless bridge with the same signal names. Use in tests and pre-Qt startup."""

    _NAMES = (
        "state_changed", "caption", "say", "chat_message", "ask_approval",
        "approval_done", "ask_choice", "choice_done", "toast", "paused_changed", "mic_muted_changed",
        "quit_requested",
    )

    def __init__(self) -> None:
        for name in self._NAMES:
            setattr(self, name, _Signal())


_bridge: Any = NullBridge()


def set_bridge(bridge: Any) -> None:
    """main.py calls this once, with the real Bridge, before any thread starts."""
    global _bridge
    _bridge = bridge


def get_bridge() -> Any:
    """Safe from any thread and always non-None (NullBridge until main.py swaps it)."""
    return _bridge


# ---------------------------------------------------------------- core handle


class CoreHandle:
    """Filled in by main.py when the core asyncio loop starts."""

    loop: Optional[asyncio.AbstractEventLoop] = None
    queue: Optional["asyncio.Queue[Task]"] = None
    current_task: Optional["asyncio.Task[Any]"] = None  # asyncio task running the current Task
    current_text: str = ""                              # shown by /status


core = CoreHandle()


def submit_task(task: Task) -> "asyncio.Future[Any]":
    """Thread-safe. Voice, mascot chat, Telegram and the scheduler all call this."""
    if core.loop is None or core.queue is None:
        raise RuntimeError("core loop is not running")
    return asyncio.run_coroutine_threadsafe(core.queue.put(task), core.loop)


def cancel_current() -> None:
    """Thread-safe. Cancels the asyncio task running the current Task, if any.

    A tool worker thread blocked in ask_choice() cannot be cancelled with its task, so a pending choice is
    answered with None here first: the thread wakes up and the card goes away."""
    _cancel_choice("cancelled")
    loop = core.loop
    if loop is None:
        return

    def _cancel() -> None:
        t = core.current_task
        if t is not None and not t.done():
            t.cancel()

    try:
        loop.call_soon_threadsafe(_cancel)
    except RuntimeError:                       # the loop is closed (shutting down): nothing is running to cancel, and
        pass                                   # the kill switch must still finish pausing and telling the UI


def pause_and_cancel(reason: str) -> None:
    """The kill switch body. /stop, the global hotkey and the tray Pause all call this.

    Sets PAUSED (only the local user can clear it), cancels the running task and
    tells the UI. Handled BEFORE any model sees the message.
    """
    import safety  # late import: safety imports bus

    safety.set_paused(True, reason)
    _cancel_choice("paused")                  # first, so even a failing cancel_current() cannot leave a card open
    cancel_current()
    brain = sys.modules.get("brain")          # private tasks waiting for the resource guard; never import openai here
    if brain is not None:
        brain.cancel_deferred("kill switch")
    _bridge.paused_changed.emit(True)
    _bridge.state_changed.emit("sleeping")


def is_remote(source: str) -> bool:
    return source in REMOTE_SOURCES


# ---------------------------------------------------------------- channel hooks


class Services:
    """Optional capabilities registered by the component that provides them.

    A component that is not running leaves its hook as None, and callers must
    handle that (for example a tool replies 'phone channel is not connected').
    All hooks are plain callables that are safe to call from ANY thread and
    block until done (they marshal onto their own loop internally).
    """

    # telegram_bot registers these four:
    send_document: Optional[Callable[[str, str], None]] = None          # (path, caption); raises on failure
    send_text: Optional[Callable[[str], None]] = None                   # plain message to the owner
    send_approval_to_phone: Optional[Callable[[dict], None]] = None     # ApprovalRequest dict
    approval_closed: Optional[Callable[[str, str], None]] = None        # (approval_id, decision) edits the phone message
    # telegram_bot registers these two as well (a file choice that came from the phone is asked on the phone only):
    send_choice_to_phone: Optional[Callable[[dict], None]] = None       # ChoiceRequest dict; must not block
    choice_closed: Optional[Callable[[str, str], None]] = None          # (choice_id, outcome) edits the phone message


services = Services()

# notifiers: fn(title, text, opts). Registered by whoever can deliver:
#   mascot/tts  -> toast + speak (if opts["speak"])
#   telegram_bot -> phone message if user is away or opts["phone"] == "always"
_notifiers: list[Callable[[str, str, dict], None]] = []


def register_notifier(fn: Callable[[str, str, dict], None]) -> None:
    _notifiers.append(fn)


def notify(text: str, title: str = "Zynx", *, speak: bool = True, phone: str = "auto") -> None:
    """Proactive output (reminder fired, agenda, task finished). phone: auto|always|never."""
    opts = {"speak": speak, "phone": phone}
    for fn in list(_notifiers):
        try:
            fn(title, text, opts)
        except Exception:
            log.exception("notifier failed")


# ---------------------------------------------------------------- choices (a question with a 1/2/3 answer)
#
# "send me my resume" with two different CVs: the file search asks the owner which one instead of guessing. A choice
# carries NO authority: it only picks among files the search already found, and sending still needs the normal
# approval card afterwards. One choice is pending at a time. It is shown on the PC (mascot card) when the task came
# from voice/chat/scheduler and on the phone (inline keyboard) when it came from Telegram, never on both.

MAX_CHOICE_OPTIONS = 5
MAX_CHOICE_TEXT = 120
DEFAULT_CHOICE_TIMEOUT_S = 60.0
MAX_CHOICE_TIMEOUT_S = 75.0               # safety.TOOL_TIMEOUT_S is 90: the tool must answer before the gate cuts it
CHOICE_VIAS = ("mascot", "telegram", "repl", "local")


@dataclass
class _Choice:
    id: str
    summary: str
    options: list
    source: str
    expires_at: float
    event: threading.Event = field(default_factory=threading.Event)
    done: bool = False
    index: Optional[int] = None
    outcome: str = ""                      # picked | dismissed | timeout | cancelled | paused
    via: str = ""


_choice_lock = threading.Lock()
_choice: Optional[_Choice] = None


def _clean_choice_text(value: Any, limit: int = MAX_CHOICE_TEXT) -> str:
    """Plain one-line text for a card or a button: control and format characters (a bidi override could make a name
    read as another file) are dropped, line breaks become spaces, and it is cut to ``limit`` characters."""
    out = []
    for ch in str(value):
        cat = unicodedata.category(ch)
        if ch in "\t\n\r\v\f" or cat in ("Zl", "Zp"):
            out.append(" ")
        elif cat in ("Cc", "Cf", "Cs", "Co", "Cn"):
            continue
        else:
            out.append(ch)
    text = " ".join("".join(out).split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _choice_audit(entry: dict) -> None:
    """One audit line. Lazy import, and a failing audit never breaks the choice."""
    try:
        import audit

        audit.append(entry)
    except Exception:
        log.warning("could not audit a choice", exc_info=True)


def _paused_now() -> bool:
    try:
        import safety  # late import: safety imports bus

        return bool(safety.is_paused())
    except Exception:
        return True                        # cannot tell: a choice is only a convenience, so stay quiet


def _has_handler(signal_name: str) -> bool:
    """Does anything listen to this bridge signal? Without a listener nobody could answer, so do not wait."""
    b = _bridge
    sig = getattr(b, signal_name, None)
    slots = getattr(sig, "_slots", None)
    if slots is not None:                  # NullBridge
        return bool(slots)
    recv = getattr(b, "receivers", None)
    if callable(recv):                     # the real Qt Bridge
        try:
            return int(recv(f"2{signal_name}(PyObject)")) > 0
        except Exception:
            return True
    return True


def _finish_choice(c: _Choice, index: Optional[int], outcome: str, via: str) -> bool:
    """Resolve ``c`` exactly once. True if THIS call resolved it."""
    global _choice
    with _choice_lock:
        if c.done:
            return False
        c.done = True
        c.index = index if outcome == "picked" else None
        c.outcome, c.via = outcome, via
        if _choice is c:
            _choice = None
    c.event.set()
    return True


def _cancel_choice(outcome: str) -> None:
    """The kill switch and cancel_current(): answer a pending choice with None. Never raises."""
    with _choice_lock:
        c = _choice
    if c is not None:
        _finish_choice(c, None, outcome, "")


def resolve_choice(choice_id: str, index: Optional[int], via: str) -> bool:
    """Thread-safe, single use. ``index`` is the option picked (0-based), or None for "none of these" (the card was
    closed). False, and nothing changes, for an unknown or already used id, an index out of range, an unknown ``via``,
    or a ``via`` that does not match where the choice was asked (a phone tap cannot answer a PC choice, and the
    other way round)."""
    if not isinstance(choice_id, str) or via not in CHOICE_VIAS:
        return False
    if index is not None and (isinstance(index, bool) or not isinstance(index, int)):
        return False
    with _choice_lock:
        c = _choice
    if c is None or c.id != choice_id or c.done:
        return False
    if (c.source == "telegram") != (via == "telegram"):
        return False
    if index is not None and not 0 <= index < len(c.options):
        return False
    return _finish_choice(c, index, "dismissed" if index is None else "picked", via)


def ask_choice(summary: str, options: list[str], *, source: str = "chat",
               timeout_s: float = DEFAULT_CHOICE_TIMEOUT_S) -> Optional[int]:
    """Ask the owner to pick one of ``options`` (up to 5 short strings, normally file names). Blocking and
    thread-safe: call it from a tool worker thread (asyncio.to_thread), never from the Qt or the core loop thread.

    Returns the 0-based index of the option picked, or None: timed out, closed, cancelled by the kill switch or
    cancel_current(), Zynx is PAUSED, another choice is already pending, or there is nobody to show it to.
    The answer is a convenience only; it does not authorise anything."""
    global _choice
    if not isinstance(options, (list, tuple)):
        return None
    opts = [_clean_choice_text(o) or "(no name)" for o in list(options)[:MAX_CHOICE_OPTIONS]]
    if not opts:
        return None
    try:
        wait_s = float(timeout_s)
    except (TypeError, ValueError):
        return None
    if not wait_s > 0:                     # also catches NaN
        return None
    wait_s = min(wait_s, MAX_CHOICE_TIMEOUT_S)
    src = source if source in SOURCES else "chat"
    text = _clean_choice_text(summary) or "Which one?"

    def refused(why: str) -> None:
        _choice_audit({"source": src, "tool": "ask_choice", "args": {"count": len(opts)}, "tier": "safe",
                       "decision": "refused", "result_summary": why})

    if _paused_now():
        refused("Zynx is paused")
        return None
    c = _Choice(id=secrets.token_hex(8), summary=text, options=opts, source=src, expires_at=time.time() + wait_s)
    with _choice_lock:
        busy = _choice is not None and not _choice.done
        if not busy:
            _choice = c
    if busy:
        refused("another choice is already waiting")
        return None
    if _paused_now():                      # a pause that landed before we registered would have missed this choice
        _finish_choice(c, None, "paused", "")
        refused("Zynx is paused")
        return None

    req = {"id": c.id, "summary": c.summary, "options": list(c.options), "source": src, "expires_at": c.expires_at}
    delivered = False
    try:
        if src == "telegram":
            hook = services.send_choice_to_phone
            if hook is not None:
                hook(dict(req))
                delivered = True
        elif _has_handler("ask_choice"):
            _bridge.ask_choice.emit(dict(req))
            delivered = True
    except Exception:
        log.exception("could not show a choice")
    if not delivered:
        _finish_choice(c, None, "cancelled", "")
        refused("nowhere to show the choice")
        return None

    shown = " | ".join(f"{i + 1}. {o}" for i, o in enumerate(c.options))
    _choice_audit({"source": src, "tool": "ask_choice", "args": {"id": c.id, "count": len(c.options)}, "tier": "safe",
                   "shown_to_user": f"{c.summary} {shown}", "decision": "offered", "result_summary": ""})
    c.event.wait(wait_s)
    _finish_choice(c, None, "timeout", "")      # a no-op when somebody answered first

    # Tell the card (PC) or the phone message (Telegram) that it is over, from this thread, so a click in the UI
    # never waits on the disk or the network.
    try:
        if src == "telegram":
            closed = services.choice_closed
            if closed is not None:
                closed(c.id, c.outcome)
        else:
            sig = getattr(_bridge, "choice_done", None)
            if sig is not None:
                sig.emit(c.id, c.outcome)
    except Exception:
        log.exception("could not close a choice")
    picked = c.index if c.outcome == "picked" else None
    _choice_audit({"source": src, "tool": "ask_choice", "args": {"id": c.id, "index": picked}, "tier": "safe",
                   "decision": c.outcome,
                   "result_summary": f"option {picked + 1} picked via {c.via}" if picked is not None else c.outcome})
    return picked


# ---------------------------------------------------------------- presence


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


_MASK32 = 0xFFFFFFFF
# GetTickCount is a 32-bit unsigned millisecond counter that wraps every 49.7 days, and LASTINPUTINFO.dwTime is the
# same counter. Input that looks like it happened a few ms AFTER the tick we read (the two reads are not atomic) must
# count as "just now", not as 49.7 days ago.
_FUTURE_SKEW_MS = 60_000

# One private WinDLL pair, created on first use (not ctypes.windll: that object is shared by the whole process, and
# the tick function's return type must be unsigned). Tests replace _kernel32/_user32 or the two readers below.
_dlls: dict = {}


def _kernel32() -> Any:
    k = _dlls.get("kernel32")
    if k is None:
        k = ctypes.WinDLL("kernel32")
        k.GetTickCount.restype = ctypes.c_uint32        # the default (c_long) goes negative after 24.9 days of uptime
        k.GetTickCount.argtypes = []
        _dlls["kernel32"] = k
    return k


def _user32() -> Any:
    u = _dlls.get("user32")
    if u is None:
        u = ctypes.WinDLL("user32")
        u.GetLastInputInfo.argtypes = [ctypes.POINTER(_LASTINPUTINFO)]
        u.GetLastInputInfo.restype = ctypes.c_int
        _dlls["user32"] = u
    return u


def _last_input_tick() -> Optional[int]:
    """dwTime of the last input (the tick count when it happened), or None if Windows could not say."""
    try:
        info = _LASTINPUTINFO()
        info.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if not _user32().GetLastInputInfo(ctypes.byref(info)):
            return None
        return int(info.dwTime) & _MASK32
    except (OSError, AttributeError):
        log.debug("GetLastInputInfo failed", exc_info=True)
        return None


def _tick_count() -> int:
    """GetTickCount as an unsigned 32-bit number."""
    return int(_kernel32().GetTickCount()) & _MASK32


def user_idle_seconds() -> float:
    """Seconds since the last keyboard or mouse input (Windows GetLastInputInfo)."""
    last = _last_input_tick()                     # read the input time first, so a key press in between only
    if last is None:                              # makes the tick count newer, never older
        return 0.0
    try:
        delta = (_tick_count() - last) & _MASK32  # modulo 2**32: correct across the 24.9- and 49.7-day wraps
    except (OSError, AttributeError):
        log.debug("GetTickCount failed", exc_info=True)
        return 0.0
    if delta > _MASK32 - _FUTURE_SKEW_MS:         # input a hair "in the future"
        return 0.0
    return delta / 1000.0


def user_is_away(away_minutes: float) -> bool:
    return user_idle_seconds() >= away_minutes * 60
