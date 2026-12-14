"""Telegram phone channel (long polling, owner only).

Runs ON the core asyncio loop: ``await telegram_bot.start(bridge)`` / ``await telegram_bot.stop()``.
Never calls ``run_polling()`` (it would own the loop); it drives ``Application`` by hand.

Security model (PDF pages 18, 21, 27):
  * Allow-list. Every handler carries ``filters.User(OWNER) & filters.Chat(OWNER) & private`` and
    re-checks the sender inside the handler. Anyone else, and any group or channel, is ignored with
    no reply (the bot does not reveal that it exists) and written to the audit log as
    ``ignored_sender``.
  * ``/stop`` sits in a higher-priority handler group than everything else and calls
    ``bus.pause_and_cancel("telegram")`` before anything is queued. Updates are processed
    concurrently (``concurrent_updates``) so a slow handler (voice transcription, a blocked
    queue) can never hold ``/stop`` back.
  * Nothing in this file can lift the pause, change settings or allow-lists, or read secrets other
    than the bot token at start-up. Resuming is a local-only action (tray or hotkey).
  * Approvals show ``req["summary"]`` verbatim, are single use, and are resolved only through
    ``safety.resolve_approval(..., via="phone", sender_id=...)``.
  * The bot token is never logged: httpx/httpcore are muted, and a redaction filter scrubs
    anything that looks like a bot token from log records (PTB puts the token into the text of
    its ``InvalidToken`` exception, so this matters).
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import importlib
import inspect
import logging
import re
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Coroutine, Optional

import bus
import config
import health
import secrets_store
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions, Update
from telegram.constants import ChatAction, ChatType
from telegram.error import Forbidden, InvalidToken, NetworkError, RetryAfter, TelegramError, TimedOut
from telegram.ext import (
    Application,
    ApplicationBuilder,
    ApplicationHandlerStop,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    TypeHandler,
    filters,
)

log = logging.getLogger("zynx.telegram")

# ---------------------------------------------------------------- constants

MAX_TEXT = 4096                      # Telegram message text limit
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # sendDocument limit on the normal Bot API
MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024  # getFile limit on the normal Bot API
MAX_CAPTION = 1024
GROUP_STOP = -1                      # handled first, before everything else
GROUP_MAIN = 0
GROUP_IGNORE = 100                   # catch-all that only logs strangers
ALLOWED_UPDATES = ["message", "callback_query"]   # nothing else is ever delivered to us
IGNORE_LOG_WINDOW_S = 30.0           # one audit line per stranger per window (disk-fill guard)
IGNORE_GLOBAL_PER_MIN = 30           # ... and at most this many such lines per minute overall
TOMBSTONE_S = 3600.0                 # how long closed approvals stay in the map
EXPIRY_GRACE_S = 10.0                # our own expiry edit fires this long after safety's
UPLOAD_TIMEOUT_S = 300.0             # 50 MB over a slow home uplink needs far more than 20 s

_RETRY_DELAY_S = 1.0                 # module level so tests can zero it
_CB_PATTERN = r"^(ap|dn):[A-Za-z0-9_-]{1,32}$"
_CB_RE = re.compile(_CB_PATTERN)
_TOKEN_RE = re.compile(r"\d{5,}:[A-Za-z0-9_-]{20,}")
_VOICE_TMP_RE = re.compile(r"[0-9a-f]{32}\.ogg")

HELP_TEXT = (
    "Zynx phone commands\n"
    "/status - battery, CPU, RAM, current task, last actions\n"
    "/stop - emergency stop. Pauses Zynx; only you at the PC can resume\n"
    "/agenda - today and tomorrow\n"
    "/screenshot - send my screen (asks you to approve first)\n"
    "Or just type or speak what you want."
)

# ---------------------------------------------------------------- module state

_owner: int = 0
_app: Optional[Application] = None
_loop: Optional[asyncio.AbstractEventLoop] = None
_supervisor: Optional["asyncio.Task[None]"] = None
_bridge: Any = None
_notifier_registered = False
_last_poll_error = 0.0                   # monotonic time of the last getUpdates failure PTB told us about
_recovery_task: Optional["asyncio.Task[None]"] = None

POLL_QUIET_S = 45.0                      # no polling error for this long => getUpdates works again (PTB retries <= 30 s)

_ignore_state: dict[Any, list] = {}      # sender key -> [last logged (monotonic), suppressed count]
_ignore_global: list = [0.0, 0, 0]       # [window start, lines this window, suppressed in window]
_throttle_state: dict[str, float] = {}   # log key -> last logged (monotonic)
_audit_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None

_lock_loop: Optional[asyncio.AbstractEventLoop] = None
_lock: Optional[asyncio.Lock] = None


class PhoneSendError(RuntimeError):
    """Raised by the blocking send hooks when something could not be delivered."""


# ---------------------------------------------------------------- small helpers


def _import_optional(name: str) -> Any:
    """Import a component that belongs to another agent. None if it is missing or broken."""
    try:
        return importlib.import_module(name)
    except ImportError:
        return None
    except Exception as e:  # a broken module must not take the phone channel down
        log.warning("optional module %s failed to import: %s", name, type(e).__name__)
        return None


def _scrub(text: str, extra: Optional[str] = None) -> str:
    """Remove anything that looks like (or is) the bot token from a string."""
    out = _TOKEN_RE.sub("<bot-token>", text)
    candidates = [extra, getattr(getattr(_app, "bot", None), "token", None)]
    for tok in candidates:
        if isinstance(tok, str) and tok:
            out = out.replace(tok, "<bot-token>")
    return out


def _describe(exc: BaseException, extra: Optional[str] = None) -> str:
    return _scrub(f"{type(exc).__name__}: {exc}", extra)


def _log_throttled(key: str, level: int, msg: str, *args: Any, every: float = 60.0) -> None:
    now = time.monotonic()
    last = _throttle_state.get(key)
    if last is not None and now - last < every:
        return
    _throttle_state[key] = now
    log.log(level, msg, *args)


class _RedactFilter(logging.Filter):
    """Belt and braces: scrub bot tokens out of any record that reaches an installed handler."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            clean = _scrub(msg)
            if clean != msg:
                record.msg = clean
                record.args = None
            if record.exc_info and not record.exc_text:
                text = "".join(traceback.format_exception(*record.exc_info))
                clean_tb = _scrub(text)
                if clean_tb != text:
                    record.exc_text = clean_tb
        except Exception:
            pass
        return True


_REDACT = _RedactFilter()


def _install_log_redaction() -> None:
    """Mute the httpx request logger (it prints the token URL at INFO) and add the scrubber."""
    for name in ("httpx", "httpcore", "hpack"):
        logging.getLogger(name).setLevel(logging.WARNING)
    for name in ("", "zynx", "telegram", "httpx"):
        for handler in logging.getLogger(name).handlers:
            if _REDACT not in handler.filters:
                handler.addFilter(_REDACT)


def _utf16_len(s: str) -> int:
    return len(s) + sum(1 for c in s if c > "￿")


def _fit(s: str, limit: int) -> int:
    """Largest prefix length (in code points) whose UTF-16 length is <= limit."""
    units = 0
    for i, ch in enumerate(s):
        units += 2 if ch > "￿" else 1
        if units > limit:
            return i
    return len(s)


def split_text(text: str, limit: int = MAX_TEXT) -> list[str]:
    """Split into chunks of at most ``limit`` UTF-16 units, preferring line then word breaks.
    Lossless: ``"".join(split_text(t)) == t``."""
    chunks: list[str] = []
    rest = text
    while rest:
        if _utf16_len(rest) <= limit:
            chunks.append(rest)
            break
        cut = _fit(rest, limit)
        window = rest[:cut]
        brk = window.rfind("\n")
        if brk < cut // 2:
            brk = max(brk, window.rfind(" "))
        if brk >= cut // 2:
            cut = brk + 1
        chunks.append(rest[:cut])
        rest = rest[cut:]
    return chunks


def _inside(path: Path, base: Path) -> bool:
    try:
        return path.is_relative_to(base.resolve())
    except Exception:
        return False


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as e:
        log.warning("could not delete temp file %s: %s", path.name, type(e).__name__)


def _purge_stale_voice_files() -> None:
    """Remove voice downloads a crash may have left behind (only our own uuid-named .ogg files)."""
    try:
        now = time.time()
        for p in config.TMP_DIR.glob("*.ogg"):
            if _VOICE_TMP_RE.fullmatch(p.name) and now - p.stat().st_mtime > 600:
                _unlink_quiet(p)
    except Exception:
        pass


def _submit_guard() -> asyncio.Lock:
    """One lock per running loop, so tasks reach the core queue in the order they arrived."""
    global _lock, _lock_loop
    loop = asyncio.get_running_loop()
    if _lock is None or _lock_loop is not loop:
        _lock, _lock_loop = asyncio.Lock(), loop
    return _lock


# ---------------------------------------------------------------- allow-list


def _is_owner_update(update: Any) -> bool:
    """True only for the owner, in their private chat with the bot."""
    owner = _owner
    if not owner:
        return False
    user = getattr(update, "effective_user", None)
    chat = getattr(update, "effective_chat", None)
    if user is None or chat is None or getattr(user, "is_bot", False):
        return False
    return user.id == owner and chat.id == owner and chat.type == ChatType.PRIVATE


def _owner_filter() -> Any:
    """PTB filter used on every message handler. Evaluated at registration time."""
    return (
        filters.User(user_id=_owner)
        & filters.Chat(chat_id=_owner)
        & filters.ChatType.PRIVATE
        & filters.UpdateType.MESSAGE
    )


class _OwnerCallbackQueryHandler(CallbackQueryHandler):
    """CallbackQueryHandler has no ``filters`` argument, so the owner check lives here."""

    def check_update(self, update: object) -> Any:
        if not isinstance(update, Update) or not _is_owner_update(update):
            return None
        return super().check_update(update)


def _audit_sync(entry: dict) -> None:
    mod = _import_optional("audit")
    if mod is None or not hasattr(mod, "append"):
        return
    try:
        mod.append(entry)
    except Exception as e:
        log.warning("audit append failed: %s", type(e).__name__)


async def _audit(entry: dict) -> None:
    """audit.append fsyncs, so it runs on its own single worker thread: the event loop (and /stop)
    never waits on the disk, and a busy default thread pool cannot delay it either."""
    global _audit_pool
    if _audit_pool is None:
        _audit_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="tg-audit")
    try:
        await asyncio.get_running_loop().run_in_executor(_audit_pool, _audit_sync, entry)
    except RuntimeError:  # executor already shut down
        _audit_sync(entry)


async def _audit_ignored(update: Any) -> None:
    """Log (never answer) an update that is not from the owner's private chat.

    One audit line per sender per IGNORE_LOG_WINDOW_S (with a count of what was coalesced) and at
    most IGNORE_GLOBAL_PER_MIN lines per minute overall, so strangers cannot fill the disk or stall
    the loop through the audit log."""
    user = getattr(update, "effective_user", None)
    chat = getattr(update, "effective_chat", None)
    sender_id = getattr(user, "id", None)
    chat_id = getattr(chat, "id", None)
    key: Any = sender_id if sender_id is not None else ("chat", chat_id)
    now = time.monotonic()
    state = _ignore_state.get(key)
    if state is not None and now - state[0] < IGNORE_LOG_WINDOW_S:
        state[1] += 1
        return
    suppressed = state[1] if state is not None else 0
    if len(_ignore_state) > 1000:
        _ignore_state.clear()
    _ignore_state[key] = [now, 0]
    g = _ignore_global
    if now - g[0] >= 60.0:
        g[0], g[1] = now, 0
    if g[1] >= IGNORE_GLOBAL_PER_MIN:
        g[2] += 1
        return
    g[1] += 1
    other_senders, g[2] = g[2], 0
    kind = "other"
    if getattr(update, "callback_query", None) is not None:
        kind = "callback_query"
    elif getattr(update, "effective_message", None) is not None:
        kind = "message"
    chat_type = str(getattr(chat, "type", None))
    log.info("ignored update from non-owner: sender=%s chat_type=%s kind=%s", sender_id, chat_type, kind)
    await _audit(
        {
            "source": "telegram",
            "sender_id": sender_id,
            "tool": None,
            "args": {
                "chat_id": chat_id,
                "chat_type": chat_type,
                "update_kind": kind,
                "suppressed_since_last": suppressed,
                "suppressed_other_senders": other_senders,
            },
            "tier": None,
            "shown_to_user": None,
            "decision": "ignored_sender",
            "result_summary": "update from a sender that is not the owner (or not a private chat) ignored",
            "tainted": False,
        }
    )


# ---------------------------------------------------------------- sending


def _retry_delay(exc: RetryAfter) -> float:
    ra = getattr(exc, "_retry_after", None)
    if ra is not None and hasattr(ra, "total_seconds"):
        return float(ra.total_seconds())
    try:
        return float(exc.retry_after)
    except Exception:
        return 1.0


async def _with_retry(factory: Callable[[], Awaitable[Any]], attempts: int = 3) -> Any:
    """Retry flood-control and connection failures. A read timeout is NOT retried: the message
    may already have been delivered and a duplicate approval prompt would be worse than none."""
    delay = _RETRY_DELAY_S
    for i in range(attempts):
        last = i == attempts - 1
        try:
            return await factory()
        except RetryAfter as e:
            if last:
                raise
            await asyncio.sleep(min(_retry_delay(e) + 0.5, 30.0))
        except TimedOut:
            raise
        except NetworkError:
            if last:
                raise
            await asyncio.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")  # pragma: no cover


_NO_PREVIEW = LinkPreviewOptions(is_disabled=True)


async def _send_text(bot: Any, chat_id: int, text: str) -> None:
    # No link previews: Telegram's servers never fetch a URL in a reply (a one-time link, a search result).
    for chunk in split_text(text):
        if not chunk.strip():
            continue
        await _with_retry(lambda c=chunk: bot.send_message(chat_id=chat_id, text=c, link_preview_options=_NO_PREVIEW))


async def _typing(bot: Any, chat_id: int) -> None:
    try:
        await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    except Exception as e:
        log.debug("typing action failed: %s", type(e).__name__)


def _check_sendable(path: Any, *, strict_location: bool) -> Path:
    """Validate a file before it leaves the PC. Raises PhoneSendError with a human message.

    Always: exists, regular file, not empty, <= 50 MB, and nothing inside the zynx/ folder
    except data/tmp (audit log, databases, notes and config never go out).
    ``strict_location`` (used for files that arrive via a task reply, where no approval is
    guaranteed) additionally requires the file to be in a share folder or data/tmp."""
    try:
        p = Path(str(path)).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        raise PhoneSendError("file not found") from None
    if not p.is_file():
        raise PhoneSendError("not a regular file")
    size = p.stat().st_size
    if size == 0:
        raise PhoneSendError("file is empty")
    if size > MAX_UPLOAD_BYTES:
        raise PhoneSendError(f"file is {size / 1048576:.1f} MB; Telegram bots can send at most 50 MB")
    in_tmp = _inside(p, config.TMP_DIR)
    if _inside(p, config.ROOT) and not in_tmp:
        raise PhoneSendError("files inside the Zynx folder are never sent")
    if strict_location and not (in_tmp or any(_inside(p, s) for s in config.share_folders())):
        raise PhoneSendError("file is outside the shared folders")
    return p


def _read_capped(path: Path) -> bytes:
    """Read the file, never more than the limit (the size may have changed since the check)."""
    with open(path, "rb") as f:
        data = f.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise PhoneSendError("file grew past 50 MB while sending")
    return data


async def _upload(bot: Any, chat_id: int, path: Path, caption: Optional[str]) -> None:
    data = await asyncio.to_thread(_read_capped, path)
    cap = (caption or "")[:MAX_CAPTION] or None
    await _with_retry(
        lambda: bot.send_document(
            chat_id=chat_id,
            document=data,
            filename=path.name,
            caption=cap,
            disable_content_type_detection=True,
            read_timeout=UPLOAD_TIMEOUT_S,
            write_timeout=UPLOAD_TIMEOUT_S,
            connect_timeout=15.0,
            pool_timeout=15.0,
        )
    )


def _make_reply(chat_id: int) -> Callable[[str, list], Awaitable[None]]:
    """The ``reply(text, files)`` callable handed to every Telegram Task."""

    async def reply(text: str, files: Optional[list] = None) -> None:
        app = _app
        if app is None:
            log.warning("reply dropped: phone channel is not running")
            return
        bot = app.bot
        try:
            has_text = bool(text and text.strip())
            if has_text:
                await _send_text(bot, chat_id, text)
            for f in files or []:
                try:
                    p = _check_sendable(f, strict_location=True)
                except PhoneSendError as e:
                    await _send_text(bot, chat_id, f"I did not send {Path(str(f)).name}: {e}")
                    continue
                await _upload(bot, chat_id, p, None)
            if not has_text and not files:
                await _send_text(bot, chat_id, "Done.")
        except TelegramError as e:
            log.warning("could not deliver reply to the phone: %s", _describe(e))
        except Exception as e:
            log.warning("reply failed: %s", _describe(e))

    return reply


# ---------------------------------------------------------------- task submission


async def _submit(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str) -> bool:
    """Queue a remote Task. The (possibly blocking) submit runs in a thread so the event loop,
    and therefore /stop, is never held up by the queue."""
    chat_id = update.effective_chat.id
    task = bus.Task(text, "telegram", sender_id=update.effective_user.id, reply=_make_reply(chat_id))
    try:
        async with _submit_guard():
            await asyncio.to_thread(bus.submit_task, task)
    except RuntimeError:
        await _send_text(context.bot, chat_id, "Zynx is still starting up. Try again in a moment.")
        return False
    except Exception as e:
        log.error("could not queue a task: %s", _describe(e))
        await _send_text(context.bot, chat_id, "I could not queue that. Details are in the PC log.")
        return False
    await _typing(context.bot, chat_id)
    return True


# ---------------------------------------------------------------- command handlers


async def _cmd_stop(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner_update(update):
        await _audit_ignored(update)
        return
    chat_id = update.effective_chat.id
    paused, cancel_failed = True, False
    try:
        bus.pause_and_cancel("telegram")
    except Exception as e:
        log.error("pause_and_cancel failed: %s", _describe(e))
        # It sets the flag first and cancels second, so find out how far it got.
        try:
            paused = bool(_import_optional("safety").is_paused())  # type: ignore[union-attr]
        except Exception:
            paused = False
        cancel_failed = paused
        try:
            bus.cancel_current()  # at least stop the running task
            cancel_failed = False
        except Exception:
            pass
    # Reply first, record second. A successful pause is already audited by safety.set_paused.
    if paused:
        note = " I could not cancel the running task, it may finish its current step." if cancel_failed else ""
        await _send_text(context.bot, chat_id, "Paused. Only you at the PC can resume." + note)
    else:
        await _send_text(
            context.bot,
            chat_id,
            "I could not set the pause flag, so I am NOT paused. I cancelled the running task if "
            "there was one. Use the hotkey or tray at the PC.",
        )
        await _audit(
            {
                "source": "telegram",
                "sender_id": update.effective_user.id,
                "tool": "/stop",
                "args": {},
                "tier": None,
                "shown_to_user": None,
                "decision": "error",
                "result_summary": "kill switch from phone FAILED to set the pause flag",
                "tainted": False,
            }
        )
    raise ApplicationHandlerStop  # /stop is final: no lower-priority handler may see this update


def _health_lines(now: Optional[float] = None) -> list[str]:
    """One line per known component (then any other that reported): ok / failed + minutes since its last error.
    The details were scrubbed and cut to 160 characters by health.report, so they are safe to send."""
    snap = health.snapshot()
    now = time.time() if now is None else now
    lines = ["Health:"]
    for name in [*health.KNOWN, *sorted(n for n in snap if n not in health.KNOWN)]:
        st = snap.get(name)
        if st is None:
            lines.append(f"- {name}: no report yet")
            continue
        mins = None if st["last_error_at"] is None else max(0, int((now - st["last_error_at"]) // 60))
        if st["ok"]:
            lines.append(f"- {name}: ok" + ("" if mins is None else f" (last error {mins} min ago)"))
        else:
            lines.append(f"- {name}: failed, last error {mins} min ago: {st['detail'] or 'no detail'}")
    return lines


def _file_memory_line() -> str:
    """One line about the file index for /status, or "" when file memory is off, missing or raises: /status must
    never fail, or even mention a feature that is not there."""
    try:
        fm = _import_optional("filememory")
        mem = fm.get() if fm is not None else None
        if mem is None or not mem.enabled():
            return ""
        return " ".join(str(mem.status_line() or "").split())[:300]
    except Exception:
        return ""


def _status_text() -> str:
    lines: list[str] = ["Zynx status"]
    safety = _import_optional("safety")
    try:
        paused = bool(safety.is_paused()) if safety is not None else None
    except Exception:
        paused = None
    state = "PAUSED (resume at the PC)" if paused else "running" if paused is False else "unknown"
    if paused:
        try:
            why = " ".join(str(safety.pause_reason() or "").split())[:200]    # type: ignore[union-attr]
        except Exception:
            why = ""
        if why:
            state += f", reason: {why}"
    lines.append("State: " + state)
    try:
        import psutil

        try:
            batt = psutil.sensors_battery()
            if batt is None:
                lines.append("Battery: none detected")
            else:
                lines.append(f"Battery: {batt.percent:.0f}% ({'plugged in' if batt.power_plugged else 'on battery'})")
        except Exception:
            lines.append("Battery: unknown")
        try:
            lines.append(f"CPU: {psutil.cpu_percent(interval=0.3):.0f}%")
            vm = psutil.virtual_memory()
            lines.append(f"RAM: {vm.percent:.0f}% used, {vm.available / 2**30:.1f} GB free")
        except Exception:
            lines.append("CPU/RAM: unknown")
    except ImportError:
        lines.append("Battery/CPU/RAM: psutil is not installed")
    current = (getattr(bus.core, "current_text", "") or "").strip()
    lines.append("Current task: " + (current[:200] if current else "idle"))
    try:
        lines.extend(_health_lines())
    except Exception:
        lines.append("Health: unknown")
    fm_line = _file_memory_line()
    if fm_line:
        lines.append(fm_line)
    audit = _import_optional("audit")
    entries: list = []
    try:
        entries = list(audit.tail(5)) if audit is not None else []
    except Exception:
        lines.append("Last actions: audit log unavailable")
    else:
        lines.append("Last actions:" if entries else "Last actions: none yet")
        for e in entries:
            if not isinstance(e, dict):
                continue
            ts = str(e.get("ts", ""))[:19]
            lines.append(f"- {ts} {e.get('source') or '-'} {e.get('tool') or '-'} -> {e.get('decision') or '-'}")
    return "\n".join(lines)


async def _cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner_update(update):
        await _audit_ignored(update)
        return
    text = await asyncio.to_thread(_status_text)
    await _send_text(context.bot, update.effective_chat.id, text)


async def _cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner_update(update):
        await _audit_ignored(update)
        return
    await _send_text(context.bot, update.effective_chat.id, HELP_TEXT)


async def _cmd_agenda(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner_update(update):
        await _audit_ignored(update)
        return
    await _submit(update, context, "what's on today and tomorrow")


async def _cmd_screenshot(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner_update(update):
        await _audit_ignored(update)
        return
    # The approval is requested by safety (Confirm tier), never here.
    await _submit(update, context, "screenshot to phone")


async def _on_unknown_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner_update(update):
        await _audit_ignored(update)
        return
    await _send_text(context.bot, update.effective_chat.id, "Unknown command. Send /help to see what I understand.")


async def _on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner_update(update):
        await _audit_ignored(update)
        return
    text = (update.effective_message.text or "").strip()
    if text:
        await _submit(update, context, text)


async def _on_unsupported(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner_update(update):
        await _audit_ignored(update)
        return
    await _send_text(context.bot, update.effective_chat.id, "I can only handle text and voice notes for now.")


async def _on_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_owner_update(update):
        await _audit_ignored(update)
        return
    chat_id = update.effective_chat.id
    voice_note = update.effective_message.voice
    if voice_note is None:
        return
    if (getattr(voice_note, "file_size", None) or 0) > MAX_DOWNLOAD_BYTES:
        await _send_text(context.bot, chat_id, "That voice note is over 20 MB, which bots cannot download. Send a shorter one.")
        return
    voice_mod = await asyncio.to_thread(_import_optional, "voice")
    transcribe = getattr(voice_mod, "transcribe_file", None) if voice_mod is not None else None
    if transcribe is None:
        await _send_text(context.bot, chat_id, "voice notes are not available yet")
        return
    await _typing(context.bot, chat_id)
    path = config.TMP_DIR / f"{uuid.uuid4().hex}.ogg"
    transcript = ""
    try:
        config.TMP_DIR.mkdir(parents=True, exist_ok=True)
        tg_file = await context.bot.get_file(voice_note.file_id)
        if (getattr(tg_file, "file_size", None) or 0) > MAX_DOWNLOAD_BYTES:
            await _send_text(context.bot, chat_id, "That voice note is over 20 MB, which bots cannot download. Send a shorter one.")
            return
        await tg_file.download_to_drive(custom_path=path)
        result = await asyncio.to_thread(transcribe, str(path))
        if inspect.isawaitable(result):
            result = await result
        transcript = (result or "").strip() if isinstance(result, str) else ""
    except TelegramError as e:
        log.warning("voice note download failed: %s", _describe(e))
        await _send_text(context.bot, chat_id, "I could not download that voice note.")
        return
    except Exception as e:
        log.warning("voice note transcription failed: %s", _describe(e))
        await _send_text(context.bot, chat_id, "I could not transcribe that voice note.")
        return
    finally:
        _unlink_quiet(path)  # recordings never stay on disk
    if not transcript:
        await _send_text(context.bot, chat_id, "I could not make out any speech in that voice note.")
        return
    await _send_text(context.bot, chat_id, f"I heard: {transcript[:1500]}")
    await _submit(update, context, transcript)


async def _on_any_update(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Lowest priority catch-all. Logs strangers; no reply, no side effect except noting that polling works."""
    health.report("telegram", True)        # an update only arrives when getUpdates succeeded
    if isinstance(update, Update) and not _is_owner_update(update):
        await _audit_ignored(update)


async def _on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    err = context.error
    if err is None:
        return
    if isinstance(err, NetworkError):
        _log_throttled("handler-net", logging.WARNING, "telegram network problem: %s", _describe(err), every=30.0)
        return
    log.error("telegram handler error: %s", _describe(err))
    try:
        log.debug("trace:\n%s", _scrub("".join(traceback.format_exception(err))))
    except Exception:
        pass
    if isinstance(update, Update) and _is_owner_update(update):
        try:
            await _send_text(context.bot, update.effective_chat.id, "Something went wrong handling that. Details are in the PC log.")
        except Exception:
            pass


# ---------------------------------------------------------------- approvals


@dataclass
class _Approval:
    id: str
    summary: str
    expires_at: float
    chat_id: int
    message_id: Optional[int] = None
    closed: Optional[str] = None       # final decision once closed
    via_phone: bool = False
    closed_at: float = 0.0
    timer: Optional[asyncio.TimerHandle] = None


_approvals: dict[str, _Approval] = {}
_approvals_lock = threading.Lock()

_DECISION_LABELS = {
    "approved": "✅ Approved",
    "denied": "❌ Denied",
    "expired": "⌛ Expired - nothing was run",
    "handled": "⚠️ Already handled or expired - this tap did nothing",
    "shutdown": "⚠️ Zynx stopped - approval cancelled",
}


def _prune_approvals_locked() -> None:
    now = time.time()
    for aid in [a for a, r in _approvals.items() if r.closed and now - r.closed_at > TOMBSTONE_S]:
        del _approvals[aid]
    if len(_approvals) > 200:  # hard cap, oldest first
        for aid in sorted(_approvals, key=lambda a: _approvals[a].expires_at)[: len(_approvals) - 200]:
            del _approvals[aid]


def _begin_close(aid: str, decision: str, *, via_phone: Optional[bool] = None) -> Optional[_Approval]:
    """Mark an approval closed exactly once. Returns the record if THIS call closed it."""
    with _approvals_lock:
        rec = _approvals.get(aid)
        if rec is None or rec.closed:
            return None
        rec.closed = decision
        rec.closed_at = time.time()
        if via_phone is not None:
            rec.via_phone = via_phone
        timer, rec.timer = rec.timer, None
    if timer is not None:
        timer.cancel()
    return rec


def _closed_text(rec: _Approval) -> str:
    label = _DECISION_LABELS.get(rec.closed or "", f"Closed ({rec.closed})")
    if rec.closed in ("approved", "denied"):
        label += " (from phone)" if rec.via_phone else " (at the PC)"
    text = f"{label}\n\n{rec.summary}"
    return text if _utf16_len(text) <= MAX_TEXT else text[: _fit(text, MAX_TEXT - 1)] + "…"


async def _edit_message(bot: Any, chat_id: int, message_id: int, text: str) -> None:
    """Replace the message text and drop the buttons (an empty keyboard removes them)."""
    try:
        await bot.edit_message_text(
            chat_id=chat_id, message_id=message_id, text=text, reply_markup=InlineKeyboardMarkup([])
        )
    except TelegramError as e:
        log.debug("could not edit approval message: %s", _describe(e))


def _approval_message(rec: _Approval, source: Any) -> tuple[str, Optional[InlineKeyboardMarkup]]:
    header = "Approval needed" + (f" (task from {source})" if source else "")
    mins = max(0, int(round((rec.expires_at - time.time()) / 60)))
    footer = f"id {rec.id} - expires in {mins} min"
    approve_cb, deny_cb = f"ap:{rec.id}", f"dn:{rec.id}"
    cb_ok = bool(_CB_RE.match(approve_cb)) and len(approve_cb.encode()) <= 64 and len(deny_cb.encode()) <= 64
    can_approve = cb_ok
    summary = rec.summary
    overhead = _utf16_len(header) + _utf16_len(footer) + 200
    if _utf16_len(summary) + overhead > MAX_TEXT:
        # Never ask for approval of something the owner could not read in full.
        summary = summary[: _fit(summary, MAX_TEXT - overhead)] + "… [TRUNCATED]"
        footer = "Too long to review here, so you can only deny it from the phone. Approve at the PC if you want it."
        can_approve = False
    elif not cb_ok:
        footer = "Phone buttons are unavailable for this request. Approve or deny at the PC."
    text = f"{header}\n\n{summary}\n\n{footer}"
    if not cb_ok:
        return text, None
    row = []
    if can_approve:
        row.append(InlineKeyboardButton("✅ Approve", callback_data=approve_cb))
    row.append(InlineKeyboardButton("❌ Deny", callback_data=deny_cb))
    return text, InlineKeyboardMarkup([row])


async def _send_approval(rec: _Approval, source: Any) -> None:
    app = _app
    if app is None:
        return
    text, markup = _approval_message(rec, source)
    try:
        msg = await _with_retry(lambda: app.bot.send_message(chat_id=rec.chat_id, text=text, reply_markup=markup))
    except Exception as e:
        log.warning("could not send approval %s to the phone: %s (it can still be decided at the PC)", rec.id, _describe(e))
        with _approvals_lock:
            _approvals.pop(rec.id, None)
        return
    with _approvals_lock:
        rec.message_id = msg.message_id
        closed = rec.closed
    if closed:  # it was decided at the PC before the message even landed
        await _edit_message(app.bot, rec.chat_id, rec.message_id, _closed_text(rec))
        return
    loop = asyncio.get_running_loop()
    delay = max(1.0, rec.expires_at - time.time() + EXPIRY_GRACE_S)

    def _fire() -> None:
        task = loop.create_task(_on_closed(rec.id, "expired"))
        task.add_done_callback(_log_task_error)

    with _approvals_lock:
        if not rec.closed:
            rec.timer = loop.call_later(delay, _fire)


async def _on_closed(aid: str, decision: str) -> None:
    rec = _begin_close(aid, decision)
    app = _app
    if rec is None or app is None or rec.message_id is None:
        return  # unknown, already handled, or the sender will edit once the message exists
    await _edit_message(app.bot, rec.chat_id, rec.message_id, _closed_text(rec))


async def _on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    q = update.callback_query
    if q is None:
        return
    if not _is_owner_update(update):
        await _audit_ignored(update)  # no answer: a stranger gets no sign of life
        return
    m = _CB_RE.match(q.data or "")
    if m is None:
        return
    action, aid = q.data.split(":", 1)
    approved = action == "ap"
    user_id = update.effective_user.id
    try:
        await q.answer()
    except TelegramError:
        pass
    with _approvals_lock:
        rec = _approvals.get(aid)
    safety = _import_optional("safety")
    resolve = getattr(safety, "resolve_approval", None) if safety is not None else None
    ok = False
    if resolve is None:
        failure = "Approvals are not available right now. Decide at the PC."
    else:
        failure = ""
        try:
            ok = bool(resolve(aid, approved, via="phone", sender_id=user_id))
        except Exception as e:
            log.error("resolve_approval failed: %s", _describe(e))
            failure = "I could not record that decision. Nothing was run. Decide at the PC."
    msg = q.message
    chat_id = getattr(msg, "chat_id", None) or update.effective_chat.id
    message_id = getattr(msg, "message_id", None)
    if failure:
        await _send_text(context.bot, chat_id, failure)
        return
    if ok:
        # No await between resolve() and this close, so safety's own approval_closed() hook (which
        # runs later, in a worker thread) can never get in first and mislabel the source.
        closed = _begin_close(aid, "approved" if approved else "denied", via_phone=True)
        if closed is not None and closed.message_id is not None:
            await _edit_message(context.bot, closed.chat_id, closed.message_id, _closed_text(closed))
        elif closed is None and rec is None and message_id is not None:
            # a live approval we have no record of (restart): still show the outcome
            label = _DECISION_LABELS["approved" if approved else "denied"] + " (from phone)"
            await _edit_message(context.bot, chat_id, message_id, label)
        return
    # resolve_approval returned False: already decided, expired or never existed.
    if rec is None and message_id is not None:
        # A prompt we have no record of (old message, or the PC restarted): say so, drop the buttons.
        original = getattr(msg, "text", None) or ""
        text = _DECISION_LABELS["handled"] + (f"\n\n{original}" if original else "")
        await _edit_message(context.bot, chat_id, message_id, text[: _fit(text, MAX_TEXT)])
    # Otherwise we know this prompt: it is either already showing the real outcome (a second tap does
    # nothing visible) or it was decided or expired a moment ago and approval_closed()/our expiry timer
    # is about to edit it with the true decision. Overwriting it here could hide what really happened.


# ---------------------------------------------------------------- file choices (bus.ask_choice)
#
# "send me my resume" with two different CVs: when the task came from THIS chat, the question "which one?" is asked
# here, as an inline keyboard (one button per file, labelled 1/2/3 plus the name). A choice carries no authority: it
# only picks among files the search found, and sending still needs the normal approval card. Same safety rules as
# approvals: owner only, private chat only, single use, and a tap on anything stale or unknown only gets "expired".


@dataclass
class _Choice:
    id: str
    summary: str
    options: list
    expires_at: float
    chat_id: int
    message_id: Optional[int] = None
    closed: Optional[str] = None       # final outcome once closed
    picked: Optional[int] = None
    closed_at: float = 0.0
    timer: Optional[asyncio.TimerHandle] = None


_choices: dict[str, _Choice] = {}
_choices_lock = threading.Lock()

_CHOICE_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_CHOICE_CB_PATTERN = r"^ch:[0-9a-f]{16}:[0-4n]$"        # ch:<16 hex>:<option 0-4, or n = none of these>
_CHOICE_CB_RE = re.compile(_CHOICE_CB_PATTERN)
MAX_CHOICE_BUTTON = 40                                   # characters of a file name on its button; the message has it all
_CHOICE_LABELS = {
    "picked": "✅ Chosen",
    "dismissed": "None of these - nothing was chosen",
    "timeout": "⌛ Expired - nothing was chosen",
    "expired": "⌛ Expired - nothing was chosen",
    "cancelled": "⚠️ Cancelled - nothing was chosen",
    "paused": "⚠️ Zynx is paused - nothing was chosen",
    "shutdown": "⚠️ Zynx stopped - nothing was chosen",
}


def _prune_choices_locked() -> None:
    now = time.time()
    for cid in [c for c, r in _choices.items() if r.closed and now - r.closed_at > TOMBSTONE_S]:
        del _choices[cid]
    if len(_choices) > 50:  # hard cap, oldest first
        for cid in sorted(_choices, key=lambda c: _choices[c].expires_at)[: len(_choices) - 50]:
            del _choices[cid]


def _begin_choice_close(cid: str, outcome: str, picked: Optional[int] = None) -> Optional[_Choice]:
    """Mark a choice closed exactly once. Returns the record if THIS call closed it."""
    with _choices_lock:
        rec = _choices.get(cid)
        if rec is None or rec.closed:
            return None
        rec.closed, rec.picked, rec.closed_at = outcome, picked, time.time()
        timer, rec.timer = rec.timer, None
    if timer is not None:
        timer.cancel()
    return rec


def _claim_choice(cid: str, index: Optional[int], message_id: Any) -> Optional[_Choice]:
    """The record, now marked closed by this tap, or None if the tap is stale or foreign: unknown id, already used or
    ended, from a message that is not the one we sent, or an option number the choice does not have."""
    with _choices_lock:
        rec = _choices.get(cid)
        if (rec is None or rec.closed or rec.message_id is None or message_id != rec.message_id
                or (index is not None and index >= len(rec.options))):
            return None
        rec.closed = "dismissed" if index is None else "picked"
        rec.picked, rec.closed_at = index, time.time()
        timer, rec.timer = rec.timer, None
    if timer is not None:
        timer.cancel()
    return rec


def _choice_body(rec: _Choice) -> str:
    return rec.summary + "\n\n" + "\n".join(f"{i + 1}. {name}" for i, name in enumerate(rec.options))


def _choice_text(rec: _Choice) -> str:
    left = max(0, int(rec.expires_at - time.time()))
    return (f"{_choice_body(rec)}\n\nTap a button to choose. This only picks the file; sending it still asks for "
            f"your approval.\nid {rec.id[:6]} - expires in {left} s")


def _choice_closed_text(rec: _Choice) -> str:
    label = _CHOICE_LABELS.get(rec.closed or "", f"Closed ({rec.closed})")
    if rec.closed == "picked" and rec.picked is not None and 0 <= rec.picked < len(rec.options):
        label += f": {rec.picked + 1}. {rec.options[rec.picked]}"
    text = f"{label}\n\n{_choice_body(rec)}"
    return text if _utf16_len(text) <= MAX_TEXT else text[: _fit(text, MAX_TEXT - 1)] + "…"


def _short_name(name: str) -> str:
    if len(name) <= MAX_CHOICE_BUTTON:
        return name
    keep = MAX_CHOICE_BUTTON - 3
    return name[: keep // 2] + "..." + name[-(keep - keep // 2):]       # the end (the extension) stays visible


def _choice_markup(rec: _Choice) -> InlineKeyboardMarkup:
    rows = [[InlineKeyboardButton(f"{i + 1}. {_short_name(name)}", callback_data=f"ch:{rec.id}:{i}")]
            for i, name in enumerate(rec.options)]
    rows.append([InlineKeyboardButton("None of these", callback_data=f"ch:{rec.id}:n")])
    return InlineKeyboardMarkup(rows)


async def _send_choice(rec: _Choice) -> None:
    app = _app
    if app is None:
        return
    try:
        msg = await _with_retry(lambda: app.bot.send_message(
            chat_id=rec.chat_id, text=_choice_text(rec), reply_markup=_choice_markup(rec)))
    except Exception as e:
        log.warning("could not send choice %s to the phone: %s", rec.id, _describe(e))
        with _choices_lock:
            _choices.pop(rec.id, None)
        bus.resolve_choice(rec.id, None, via="telegram")        # nobody can answer it: let the waiting tool go on at once
        return
    with _choices_lock:
        rec.message_id = msg.message_id
        closed = rec.closed
    if closed:  # it ended (timeout, kill switch) before the message even landed
        await _edit_message(app.bot, rec.chat_id, rec.message_id, _choice_closed_text(rec))
        return
    loop = asyncio.get_running_loop()
    delay = max(1.0, rec.expires_at - time.time() + EXPIRY_GRACE_S)

    def _fire() -> None:
        task = loop.create_task(_on_choice_closed(rec.id, "timeout"))
        task.add_done_callback(_log_task_error)

    with _choices_lock:
        if not rec.closed:
            rec.timer = loop.call_later(delay, _fire)       # backup: bus tells us at the deadline too


async def _on_choice_closed(cid: str, outcome: str) -> None:
    rec = _begin_choice_close(cid, outcome)
    app = _app
    if rec is None or app is None or rec.message_id is None:
        return  # unknown, already handled, or the sender will edit once the message exists
    await _edit_message(app.bot, rec.chat_id, rec.message_id, _choice_closed_text(rec))


async def _on_choice_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    q = update.callback_query
    if q is None:
        return
    if not _is_owner_update(update):
        await _audit_ignored(update)  # no answer: a stranger (or a group) gets no sign of life
        return
    if _CHOICE_CB_RE.match(q.data or "") is None:
        return
    _, cid, tail = q.data.split(":")
    index: Optional[int] = None if tail == "n" else int(tail)
    rec = _claim_choice(cid, index, getattr(q.message, "message_id", None))
    try:
        await q.answer("This choice has expired." if rec is None else None)
    except TelegramError:
        pass
    if rec is None:
        return                                      # stale, unknown, on another message or already used: nothing changes
    try:
        ok = bool(bus.resolve_choice(cid, index, via="telegram"))
    except Exception as e:
        log.error("resolve_choice failed: %s", _describe(e))
        ok = False
    if not ok:                                      # bus already gave up on it (timeout, kill switch)
        with _choices_lock:
            rec.closed, rec.picked = "expired", None
    if rec.message_id is not None:
        await _edit_message(context.bot, rec.chat_id, rec.message_id, _choice_closed_text(rec))


def _log_task_error(task: "asyncio.Task[Any]") -> None:
    if not task.cancelled() and task.exception() is not None:
        log.warning("phone task failed: %s", _describe(task.exception()))  # type: ignore[arg-type]


def _log_future_error(fut: "concurrent.futures.Future[Any]") -> None:
    try:
        if not fut.cancelled() and fut.exception() is not None:
            log.warning("phone task failed: %s", _describe(fut.exception()))  # type: ignore[arg-type]
    except Exception:
        pass


# ---------------------------------------------------------------- bus.services hooks


def _svc_send_approval(req: dict) -> None:
    """Sync, any thread, never blocks. Posts the approval prompt to the owner's phone."""
    loop, app = _loop, _app
    if loop is None or app is None:
        log.warning("approval not sent to the phone: channel is not connected")
        return
    try:
        aid = str(req["id"])
        summary = str(req["summary"])
    except Exception:
        log.error("malformed approval request ignored")
        return
    try:
        expires_at = float(req.get("expires_at") or time.time() + 300)
    except (TypeError, ValueError):
        expires_at = time.time() + 300
    rec = _Approval(id=aid, summary=summary, expires_at=expires_at, chat_id=_owner)
    with _approvals_lock:
        _prune_approvals_locked()
        _approvals[aid] = rec
    fut = asyncio.run_coroutine_threadsafe(_send_approval(rec, req.get("source")), loop)
    fut.add_done_callback(_log_future_error)


def _svc_approval_closed(approval_id: str, decision: str) -> None:
    """Sync, any thread. The approval was resolved elsewhere (mascot) or expired."""
    loop = _loop
    if loop is None or _app is None:
        return
    fut = asyncio.run_coroutine_threadsafe(_on_closed(str(approval_id), str(decision)), loop)
    fut.add_done_callback(_log_future_error)


def _svc_send_choice(req: dict) -> None:
    """Sync, any thread, never blocks. Posts a file choice to the owner's phone. Raises PhoneSendError when it cannot
    be shown, so bus.ask_choice answers None at once instead of waiting for nobody."""
    loop, app = _loop, _app
    if loop is None or app is None:
        raise PhoneSendError("phone channel is not connected")
    try:
        cid = str(req["id"])
        options = [str(o) for o in req["options"]][:5]
        summary = str(req.get("summary") or "Which one?")
    except Exception:
        raise PhoneSendError("malformed choice request") from None
    if req.get("source") != "telegram":
        raise PhoneSendError("only a choice that came from the phone is asked on the phone")
    if not _CHOICE_ID_RE.match(cid) or not options or not _owner:
        raise PhoneSendError("choice cannot be sent")
    try:
        expires_at = float(req.get("expires_at") or time.time() + 60)
    except (TypeError, ValueError):
        expires_at = time.time() + 60
    rec = _Choice(id=cid, summary=summary, options=options, expires_at=expires_at, chat_id=_owner)
    with _choices_lock:
        _prune_choices_locked()
        _choices[cid] = rec
    fut = asyncio.run_coroutine_threadsafe(_send_choice(rec), loop)
    fut.add_done_callback(_log_future_error)


def _svc_choice_closed(choice_id: str, outcome: str) -> None:
    """Sync, any thread. The choice ended without a tap (timeout, kill switch, cancel): take the buttons away."""
    loop = _loop
    if loop is None or _app is None:
        return
    fut = asyncio.run_coroutine_threadsafe(_on_choice_closed(str(choice_id), str(outcome)), loop)
    fut.add_done_callback(_log_future_error)


def _call_blocking(factory: Callable[[], Coroutine[Any, Any, Any]], timeout: float) -> Any:
    """Run a coroutine on the bot's loop from another thread and wait for it."""
    loop = _loop
    if loop is None or _app is None:
        raise PhoneSendError("phone channel is not connected")
    try:
        on_loop = asyncio.get_running_loop() is loop
    except RuntimeError:
        on_loop = False
    if on_loop:
        raise RuntimeError("blocking phone call made on the bot's own event loop; call it from a worker thread")
    fut = asyncio.run_coroutine_threadsafe(factory(), loop)
    try:
        return fut.result(timeout)
    except concurrent.futures.TimeoutError:
        fut.cancel()
        raise PhoneSendError("timed out talking to Telegram") from None
    except TelegramError as e:
        raise PhoneSendError(_describe(e)) from None


def _require_bot() -> Any:
    app = _app
    if app is None:
        raise PhoneSendError("phone channel is not connected")
    return app.bot


def _svc_send_document(path: str, caption: str = "") -> None:
    """Blocking, thread-safe. Raises PhoneSendError on any failure or if the file is over 50 MB."""
    p = _check_sendable(path, strict_location=False)

    async def go() -> None:
        await _upload(_require_bot(), _owner, p, caption)

    _call_blocking(go, UPLOAD_TIMEOUT_S + 60)


def _svc_send_text(text: str) -> None:
    """Plain message to the owner. Blocks until sent, except on the bot's own loop (fire and forget)."""
    body = str(text)

    async def go() -> None:
        await _send_text(_require_bot(), _owner, body)

    try:
        on_loop = asyncio.get_running_loop() is _loop
    except RuntimeError:
        on_loop = False
    if on_loop and _loop is not None and _app is not None:
        task = _loop.create_task(go())
        task.add_done_callback(_log_task_error)
        return
    _call_blocking(go, 60.0)


def _notifier(title: str, text: str, opts: dict) -> None:
    """bus.notify() target. Never blocks (it can be called from the core loop thread)."""
    loop = _loop
    if loop is None or _app is None:
        return
    mode = (opts or {}).get("phone", "auto")
    if mode == "always":
        pass
    elif mode == "auto":
        try:
            away = bus.user_is_away(float(config.load_config().get("away_minutes", 10)))
        except Exception:
            away = False
        if not away:
            return
    else:
        return
    body = text if not title or title == "Zynx" else f"{title}\n{text}"

    async def go() -> None:
        await _send_text(_require_bot(), _owner, body)

    fut = asyncio.run_coroutine_threadsafe(go(), loop)
    fut.add_done_callback(_log_future_error)


_HOOKS = {
    "send_document": _svc_send_document,
    "send_text": _svc_send_text,
    "send_approval_to_phone": _svc_send_approval,
    "approval_closed": _svc_approval_closed,
    "send_choice_to_phone": _svc_send_choice,
    "choice_closed": _svc_choice_closed,
}


def _register_hooks() -> None:
    global _notifier_registered
    for name, fn in _HOOKS.items():
        setattr(bus.services, name, fn)
    if not _notifier_registered:  # bus has no unregister; _notifier checks our state itself
        bus.register_notifier(_notifier)
        _notifier_registered = True


def _unregister_hooks() -> None:
    for name, fn in _HOOKS.items():
        if getattr(bus.services, name, None) is fn:
            setattr(bus.services, name, None)


# ---------------------------------------------------------------- application wiring


def _build_application(token: str) -> Application:
    return (
        ApplicationBuilder()
        .token(token)
        .concurrent_updates(True)   # a slow handler must never delay /stop
        .job_queue(None)            # we do not use PTB's scheduler
        .connect_timeout(10.0)
        .read_timeout(20.0)
        .write_timeout(20.0)
        .pool_timeout(10.0)
        .build()
    )


def _register_handlers(app: Application) -> None:
    own = _owner_filter()
    # Highest priority: the kill switch, before anything can be queued.
    app.add_handler(CommandHandler("stop", _cmd_stop, filters=own), group=GROUP_STOP)
    # Group 0: first match wins, so the order below matters.
    app.add_handler(CommandHandler("status", _cmd_status, filters=own), group=GROUP_MAIN)
    app.add_handler(CommandHandler("agenda", _cmd_agenda, filters=own), group=GROUP_MAIN)
    app.add_handler(CommandHandler("screenshot", _cmd_screenshot, filters=own), group=GROUP_MAIN)
    app.add_handler(CommandHandler(["start", "help"], _cmd_help, filters=own), group=GROUP_MAIN)
    app.add_handler(MessageHandler(own & filters.COMMAND, _on_unknown_command), group=GROUP_MAIN)
    app.add_handler(MessageHandler(own & filters.TEXT & ~filters.COMMAND, _on_text), group=GROUP_MAIN)
    app.add_handler(MessageHandler(own & filters.VOICE, _on_voice), group=GROUP_MAIN)
    app.add_handler(MessageHandler(own, _on_unsupported), group=GROUP_MAIN)
    app.add_handler(_OwnerCallbackQueryHandler(_on_callback, pattern=_CB_PATTERN), group=GROUP_MAIN)
    app.add_handler(_OwnerCallbackQueryHandler(_on_choice_callback, pattern=_CHOICE_CB_PATTERN), group=GROUP_MAIN)
    # Lowest priority: log strangers, do nothing else.
    app.add_handler(TypeHandler(Update, _on_any_update), group=GROUP_IGNORE)
    app.add_error_handler(_on_error)


def _polling_error(exc: TelegramError) -> None:
    global _last_poll_error
    hint = " (is another Zynx instance polling with the same token?)" if type(exc).__name__ == "Conflict" else ""
    _log_throttled("polling", logging.WARNING, "telegram polling problem: %s%s; retrying", type(exc).__name__, hint)
    _last_poll_error = time.monotonic()
    health.report("telegram", False, f"polling: {type(exc).__name__}{hint}")
    _ensure_recovery_watch()


def _ensure_recovery_watch() -> None:
    """PTB tells us when getUpdates fails but never when it works again, so while the channel is marked failed
    one small task on the bot's loop waits until no new error has come for POLL_QUIET_S. It exists only during
    an outage; there is no steady polling."""
    global _recovery_task
    if _recovery_task is not None and not _recovery_task.done():
        return
    try:
        _recovery_task = asyncio.get_running_loop().create_task(_watch_recovery(), name="telegram-health")
    except RuntimeError:
        pass                                  # no running loop (a unit test calling the callback directly)


async def _watch_recovery() -> None:
    while True:
        left = POLL_QUIET_S - (time.monotonic() - _last_poll_error)
        if left <= 0:
            break
        await asyncio.sleep(left)                 # a newer error moves the deadline: look again after waking
    health.report("telegram", True)


async def _teardown(app: Application) -> None:
    """Reverse of initialize/start/start_polling; every step is best effort and time-boxed."""
    try:
        if app.updater is not None and app.updater.running:
            await asyncio.wait_for(app.updater.stop(), 3.5)
    except (Exception, asyncio.TimeoutError) as e:
        log.debug("updater stop failed: %s", _describe(e))
    try:
        if app.running:
            await asyncio.wait_for(app.stop(), 1.5)
    except (Exception, asyncio.TimeoutError) as e:
        log.debug("application stop failed: %s", _describe(e))
    try:
        await asyncio.wait_for(app.shutdown(), 1.5)
    except (Exception, asyncio.TimeoutError) as e:
        log.debug("application shutdown failed: %s", _describe(e))


async def _connect(token: str) -> str:
    """One connection attempt. Returns "ok", "retry" (network down) or "fatal" (do not retry)."""
    global _app
    app = _build_application(token)
    _register_handlers(app)
    _app = app
    ok = False
    try:
        await app.initialize()
        await app.start()
        await app.updater.start_polling(
            timeout=30,
            drop_pending_updates=True,
            allowed_updates=ALLOWED_UPDATES,
            error_callback=_polling_error,
        )
        ok = True
        health.report("telegram", True)
        return "ok"
    except (InvalidToken, Forbidden) as e:
        log.error("Phone channel disabled: Telegram rejected the bot token (%s). Set a new one with scripts/set_secrets.py.", type(e).__name__)
        _toast("Telegram rejected the bot token. Phone channel is off.")
        health.report("telegram", False, "bot token rejected")
        return "fatal"
    except (NetworkError, TimedOut, OSError) as e:
        _log_throttled("connect", logging.WARNING, "Telegram is not reachable yet (%s); will keep retrying", type(e).__name__, every=300.0)
        health.report("telegram", False, f"not reachable ({type(e).__name__})")
        return "retry"
    except Exception as e:
        log.error("Phone channel failed to start: %s", _describe(e, token))
        health.report("telegram", False, f"failed to start ({type(e).__name__})")
        return "fatal"
    finally:
        if not ok:
            if _app is app:
                _app = None
            await _teardown(app)


def _toast(text: str) -> None:
    try:
        sig = getattr(_bridge, "toast", None)
        if sig is not None:
            sig.emit("Zynx", text)
    except Exception:
        pass


async def _retry_forever(token: str) -> None:
    delay = 5.0
    while True:
        await asyncio.sleep(delay)
        result = await _connect(token)
        if result == "ok":
            _on_online()
            return
        if result == "fatal":
            return
        delay = min(delay * 2, 120.0)


def _on_online() -> None:
    _register_hooks()
    log.info("Phone channel online (long polling, owner only)")


async def start(bridge: Any = None) -> None:
    """Start the phone channel on the running (core) asyncio loop. Never raises."""
    global _owner, _loop, _supervisor, _bridge
    if _app is not None or _supervisor is not None:
        log.debug("telegram_bot.start() called twice; ignored")
        return
    try:
        owner = int(config.owner_id())
    except Exception:
        owner = 0
    if owner == 0:
        log.warning("Phone channel disabled: owner_telegram_id is 0 in config.yaml")
        return
    try:
        token = secrets_store.get_secret("telegram_token")
    except Exception:
        log.warning("Phone channel disabled: no Telegram bot token stored (run scripts/set_secrets.py)")
        return
    _owner, _loop, _bridge = owner, asyncio.get_running_loop(), bridge
    _install_log_redaction()
    _purge_stale_voice_files()
    try:
        result = await _connect(token)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # defensive: start() must never take the process down
        log.error("Phone channel failed to start: %s", _describe(e, token))
        return
    if result == "ok":
        _on_online()
    elif result == "retry":
        _supervisor = asyncio.create_task(_retry_forever(token), name="telegram-connect-retry")


async def stop() -> None:
    """Stop polling and release everything. Safe to call twice or without start()."""
    global _app, _supervisor, _audit_pool, _recovery_task
    _unregister_hooks()
    rec, _recovery_task = _recovery_task, None
    if rec is not None:
        rec.cancel()
    sup, _supervisor = _supervisor, None
    if sup is not None:
        sup.cancel()
        try:
            await sup
        except (asyncio.CancelledError, Exception):
            pass
    app, _app = _app, None
    # Take the buttons off any prompt that is still open.
    with _approvals_lock:
        open_recs = [r for r in _approvals.values() if not r.closed]
    edits = []
    for rec in open_recs:
        closed = _begin_close(rec.id, "shutdown")
        if closed is not None and closed.message_id is not None and app is not None:
            edits.append(_edit_message(app.bot, closed.chat_id, closed.message_id, _closed_text(closed)))
    with _choices_lock:
        open_choices = [r for r in _choices.values() if not r.closed]
    for crec in open_choices:                       # the same for a file choice that is still waiting for a tap
        cclosed = _begin_choice_close(crec.id, "shutdown")
        bus.resolve_choice(crec.id, None, via="telegram")  # nobody can tap it any more: let the waiting tool go on
        if cclosed is not None and cclosed.message_id is not None and app is not None:
            edits.append(_edit_message(app.bot, cclosed.chat_id, cclosed.message_id, _choice_closed_text(cclosed)))
    if edits:
        try:
            await asyncio.wait_for(asyncio.gather(*edits, return_exceptions=True), 2.0)
        except (Exception, asyncio.TimeoutError):
            pass
    pool, _audit_pool = _audit_pool, None
    if pool is not None:
        pool.shutdown(wait=False)
    if app is not None:
        await _teardown(app)
        log.info("Phone channel stopped")


# ---------------------------------------------------------------- manual smoke test


if __name__ == "__main__":
    # Manual check for when a real bot token and owner id are configured:
    #   .venv\Scripts\python telegram_bot.py
    # Send /status, /help, text and a voice note from your phone. Text is echoed back. Ctrl+C quits.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    async def _smoke() -> None:
        bus.core.loop = asyncio.get_running_loop()
        bus.core.queue = asyncio.Queue()
        await start(bus.get_bridge())
        if _app is None and _supervisor is None:
            print("Phone channel did not start; see the log line above.")
            return
        print("Phone channel running. Press Ctrl+C to stop.")
        try:
            while True:
                task = await bus.core.queue.get()
                bus.core.current_text = task.text
                if task.reply is not None:
                    await task.reply(f"smoke test echo: {task.text}", [])
                bus.core.current_text = ""
        finally:
            await stop()

    try:
        asyncio.run(_smoke())
    except KeyboardInterrupt:
        pass
