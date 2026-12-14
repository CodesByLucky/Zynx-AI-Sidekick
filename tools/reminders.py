"""Reminders, timers and alarms.

Persistent APScheduler jobs (see scheduler.py): they survive a restart and fire a toast, speech
and, if the user is away, a Telegram message. Times are local.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from typing import Optional

import scheduler
from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.reminders")

MAX_MINUTES = 60 * 24 * 365
_HHMM = re.compile(r"^\s*([01]?\d|2[0-3])\s*[:.]\s*([0-5]\d)\s*$")


def _clean(text: str, limit: int = 200) -> str:
    return re.sub(r"[\x00-\x1f\x7f]", " ", text or "").strip()[:limit]


def _fmt_when(dt: datetime) -> str:
    today = datetime.now().date()
    if dt.date() == today:
        return dt.strftime("today at %I:%M %p").replace(" 0", " ")
    if dt.date() == today + timedelta(days=1):
        return dt.strftime("tomorrow at %I:%M %p").replace(" 0", " ")
    return dt.strftime("%a %d %b at %I:%M %p").replace(" 0", " ")


def _parse_local(at: str) -> Optional[datetime]:
    try:
        dt = datetime.fromisoformat(at.strip())
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


# mutates_data on the four tools that change the owner's reminders: a task that has read untrusted text (news,
# a web page, a mail) needs an approval card to add or cancel one. An untainted "cancel my 7 am alarm" runs at once.
@tool("set_reminder", tier=Tier.SAFE, group="reminders", mutates_data=True,
      params={"text": "What to remind about", "in_minutes": "Minutes from now",
              "at": "Local date-time in ISO format, e.g. 2026-10-26T18:00"})
def set_reminder(text: str, in_minutes: Optional[float] = None, at: Optional[str] = None) -> ToolResult:
    """Remind the user at a time or after some minutes."""
    text = _clean(text)
    if not text:
        return ToolResult(False, "What should I remind you about?")
    if (in_minutes is None) == (at is None):
        return ToolResult(False, "Give me either in_minutes or a time (at), not both.")
    now = datetime.now()
    if in_minutes is not None:
        if not 0 < float(in_minutes) <= MAX_MINUTES:
            return ToolResult(False, "That's not a sensible number of minutes.")
        when = now + timedelta(minutes=float(in_minutes))
    else:
        when = _parse_local(at or "")
        if when is None:
            return ToolResult(False, "I couldn't read that time. Use a format like 2026-10-26T18:00.")
        if when <= now:
            return ToolResult(False, "That time has already passed.")
    try:
        jid = scheduler.schedule_once(when, text, kind="reminder")
    except Exception:
        log.exception("could not schedule reminder")
        return ToolResult(False, "I couldn't set that reminder (the scheduler isn't available).")
    return ToolResult(True, f"Reminder set for {_fmt_when(when)}: {text} (id {jid}).")


@tool("set_timer", tier=Tier.SAFE, group="reminders", mutates_data=True,
      params={"minutes": "Length in minutes (can be fractional)", "label": "Optional name"})
def set_timer(minutes: float, label: str = "") -> ToolResult:
    """Start a countdown timer."""
    if not 0 < float(minutes) <= 60 * 24 * 7:
        return ToolResult(False, "A timer must be between a moment and a week.")
    label = _clean(label, 80)
    when = datetime.now() + timedelta(minutes=float(minutes))
    try:
        jid = scheduler.schedule_once(when, label or f"{minutes:g} minutes", kind="timer")
    except Exception:
        log.exception("could not schedule timer")
        return ToolResult(False, "I couldn't start that timer (the scheduler isn't available).")
    pretty = f"{minutes:g} minute{'s' if minutes != 1 else ''}"
    return ToolResult(True, f"Timer set for {pretty}{' (' + label + ')' if label else ''} (id {jid}).")


@tool("set_alarm", tier=Tier.SAFE, group="reminders", mutates_data=True,
      params={"time": "Time as HH:MM, 24 hour", "repeat": "once, daily or weekdays", "label": "Optional name"})
def set_alarm(time: str, repeat: str = "once", label: str = "") -> ToolResult:
    """Set an alarm at HH:MM, once or repeating."""
    m = _HHMM.match(time or "")
    if not m:
        return ToolResult(False, "Give the alarm time as HH:MM, for example 07:00.")
    hour, minute = int(m.group(1)), int(m.group(2))
    repeat = (repeat or "once").strip().lower()
    if repeat not in ("once", "daily", "weekdays"):
        return ToolResult(False, "Repeat must be once, daily or weekdays.")
    label = _clean(label, 80)
    try:
        if repeat == "once":
            now = datetime.now()
            when = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if when <= now:
                when += timedelta(days=1)
            jid = scheduler.schedule_once(when, label or f"{hour:02d}:{minute:02d}", kind="alarm")
            return ToolResult(True, f"Alarm set for {_fmt_when(when)} (id {jid}).")
        jid = scheduler.schedule_alarm(hour, minute, repeat, label)
    except Exception:
        log.exception("could not schedule alarm")
        return ToolResult(False, "I couldn't set that alarm (the scheduler isn't available).")
    return ToolResult(True, f"Alarm set for {hour:02d}:{minute:02d} {'every day' if repeat == 'daily' else 'on weekdays'} (id {jid}).")


@tool("list_reminders", tier=Tier.SAFE, group="reminders")
def list_reminders() -> ToolResult:
    """List pending reminders, timers and alarms."""
    try:
        jobs = scheduler.list_jobs()
    except Exception:
        log.exception("could not list reminders")
        return ToolResult(False, "I couldn't read the reminders (the scheduler isn't available).")
    if not jobs:
        return ToolResult(True, "You have no reminders, timers or alarms.")
    lines = []
    for j in jobs[:20]:
        when = _fmt_when(j["next_run"]) if j["next_run"] else "paused"
        lines.append(f"{j['id']}: {j['name']} - {when}{' (repeats)' if j['recurring'] else ''}")
    return ToolResult(True, f"{len(jobs)} pending: " + "; ".join(lines))


@tool("cancel_reminder", tier=Tier.SAFE, group="reminders", mutates_data=True, params={"id": "The reminder id from list_reminders"})
def cancel_reminder(id: str) -> ToolResult:
    """Cancel a reminder, timer or alarm by id."""
    jid = _clean(id, 40)
    try:
        ok = scheduler.cancel_job(jid)
    except Exception:
        log.exception("could not cancel reminder")
        ok = False
    return ToolResult(ok, f"Cancelled {jid}." if ok else f"I couldn't find a reminder with id {jid}.")
