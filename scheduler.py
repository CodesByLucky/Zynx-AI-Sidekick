"""Persistent reminders, timers, alarms and the 08:00 morning brief.

APScheduler 3.11 BackgroundScheduler with a SQLAlchemy job store in ``data/jobs.sqlite``, so jobs
survive a restart. Jobs point at TOP-LEVEL functions of this module by import path (that is what
makes them picklable) and carry only plain strings. When a job fires it speaks through
``bus.notify``; nothing here runs a tool, so there is nothing for the safety gate to approve.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import bus
import config
import health

log = logging.getLogger("zynx.scheduler")

AGENDA_JOB_ID = "daily_agenda"
USER_JOB_PREFIXES = ("rem-", "tmr-", "alm-")     # reminders, timers, alarms: the only jobs the user sees or cancels
MISFIRE_GRACE_S = 12 * 3600          # a reminder due while the PC slept still fires within 12 h
LATE_AFTER_S = 120                   # fired this long after its time => say it is late
HEALTH_FAILURE_TTL_S = 24 * 3600     # a failed job that never runs again (one-shot) stops counting after a day
ERROR_RETVAL_PREFIX = "error:"       # a job that catches its own failure returns this + the exception type name

_lock = threading.RLock()
_scheduler: Any = None
_db_path_override: Optional[Path] = None
# Health bookkeeping has its OWN lock. APScheduler can call the listener on the scheduler thread while that thread
# holds its job-store lock (a job that finishes before add_done_callback runs), and start() holds `_lock` while it
# adds jobs: sharing `_lock` here would be a lock-order deadlock (found by tests/test_tools_reminders.py).
_health_lock = threading.Lock()
_failing: dict[str, tuple[float, str]] = {}      # job id -> (when it last raised, exception type) for health
_clock = time.time                               # module level so tests can fake the time


def _on_job_event(event: Any) -> None:
    """APScheduler listener (runs on a scheduler thread) feeding the health registry (N8).

    A job that raises makes `scheduler` fail; the same job running fine again clears it (and a one-shot
    that never runs again stops counting after a day). Only the exception TYPE is reported, never its
    message, because a reminder's text is the user's own words.
    """
    try:
        job_id = str(getattr(event, "job_id", "") or "job")
        now = _clock()
        exc = getattr(event, "exception", None)
        retval = getattr(event, "retval", None)
        failed_kind = type(exc).__name__ if exc is not None else (
            retval[len(ERROR_RETVAL_PREFIX):] if isinstance(retval, str) and retval.startswith(ERROR_RETVAL_PREFIX) else None
        )
        with _health_lock:
            for jid in [j for j, (t, _) in _failing.items() if now - t > HEALTH_FAILURE_TTL_S]:
                del _failing[jid]
            _failing.pop(job_id, None)
            if failed_kind is not None:
                _failing[job_id] = (now, failed_kind)
            latest = list(_failing.items())[-1] if _failing else None
        if latest is None:
            health.report("scheduler", True)
        else:
            health.report("scheduler", False, f"job {latest[0]} raised {latest[1][1]}")
    except Exception:
        log.debug("scheduler health listener failed", exc_info=True)


# ------------------------------------------------------------------ job bodies (top level = picklable)

def fire_reminder(text: str, kind: str = "reminder", due_iso: str = "") -> None:
    """Runs on a scheduler thread when a reminder, timer or alarm is due."""
    prefix = {"timer": "Timer done", "alarm": "Alarm", "reminder": "Reminder"}.get(kind, "Reminder")
    body = f"{prefix}: {text}" if text else f"{prefix}!"
    try:
        if due_iso:
            late = (datetime.now() - datetime.fromisoformat(due_iso)).total_seconds()
            if late > LATE_AFTER_S:
                body += f" (was due {datetime.fromisoformat(due_iso):%H:%M})"
    except ValueError:
        pass
    log.info("firing %s: %s", kind, text)
    bus.notify(body, title=prefix)


def send_daily_agenda() -> Optional[str]:
    """08:00 every day: the morning brief (weather, today's calendar, reminders left, headlines) to the
    toast/voice and, always, the phone. If the brief cannot be built, today's agenda alone.

    Both are read through ``safety.execute`` like any other tool call (source "scheduler"), so a paused bot
    sends nothing and the reads are audited.
    """
    try:
        import asyncio

        import safety
        import tools

        tools.load_all()
        title = "Good morning"
        res = asyncio.run(safety.execute("morning_brief", {}, bus.TaskContext(source="scheduler")))
        if not res.ok and res.decision == "ran":           # the brief failed; a paused or refused gate stays so
            log.warning("morning brief failed (%s); sending the agenda instead", res.cloud_view)
            title = "Today's agenda"
            res = asyncio.run(safety.execute("agenda", {"day": "today"}, bus.TaskContext(source="scheduler")))
    except Exception as e:
        log.exception("could not build the daily agenda")
        return ERROR_RETVAL_PREFIX + type(e).__name__       # swallowed here, so tell the health listener (N8)
    if not res.ok:
        log.warning("daily agenda skipped: %s", res.cloud_view)
        return
    bus.notify(res.local_view if isinstance(res.local_view, str) else res.cloud_view,
               title=title, phone="always")
    return None


# ------------------------------------------------------------------ lifecycle

def _db_url() -> str:
    path = _db_path_override or (Path(config.DATA_DIR) / "jobs.sqlite")
    path.parent.mkdir(parents=True, exist_ok=True)
    return "sqlite:///" + str(path.resolve()).replace("\\", "/")


def start(bridge: Any = None, db_path: Optional[Path] = None) -> None:
    """Start the scheduler (idempotent). ``db_path`` is for tests; the app uses data/jobs.sqlite."""
    global _scheduler, _db_path_override
    with _lock:
        if _scheduler is not None:
            return
        from apscheduler.executors.pool import ThreadPoolExecutor
        from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
        from apscheduler.schedulers.background import BackgroundScheduler

        from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED

        _db_path_override = Path(db_path) if db_path else None
        try:
            sched = BackgroundScheduler(
                jobstores={"default": SQLAlchemyJobStore(url=_db_url())},
                executors={"default": ThreadPoolExecutor(2)},
                job_defaults={"coalesce": True, "max_instances": 1, "misfire_grace_time": MISFIRE_GRACE_S},
            )
            sched.add_listener(_on_job_event, EVENT_JOB_EXECUTED | EVENT_JOB_ERROR)
            sched.start()
            sched.add_job(
                "scheduler:send_daily_agenda", trigger="cron", hour=8, minute=0, id=AGENDA_JOB_ID,
                replace_existing=True, misfire_grace_time=3600, name="Morning brief",
            )
        except Exception as e:
            health.report("scheduler", False, f"start failed: {type(e).__name__}")
            raise
        with _health_lock:
            _failing.clear()
        _scheduler = sched
        health.report("scheduler", True)
        log.info("scheduler started (%d jobs)", len(sched.get_jobs()))


def stop() -> None:
    global _scheduler
    with _lock:
        sched, _scheduler = _scheduler, None
    if sched is not None:
        try:
            sched.shutdown(wait=False)
        except Exception:
            log.exception("scheduler shutdown failed")


def is_running() -> bool:
    return _scheduler is not None


def _sched() -> Any:
    if _scheduler is None:
        start(bus.get_bridge())         # a tool asked before main started us: start with defaults
    return _scheduler


# ------------------------------------------------------------------ API for tools/reminders.py

def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:6]}"


def schedule_once(run_at: datetime, text: str, kind: str = "reminder") -> str:
    """One-shot job at a naive local datetime. Returns the job id."""
    jid = _new_id({"timer": "tmr", "alarm": "alm"}.get(kind, "rem"))
    _sched().add_job(
        "scheduler:fire_reminder", trigger="date", run_date=run_at, id=jid, name=text[:80],
        kwargs={"text": text, "kind": kind, "due_iso": run_at.isoformat(timespec="seconds")},
        misfire_grace_time=MISFIRE_GRACE_S,
    )
    return jid


def schedule_alarm(hour: int, minute: int, repeat: str, label: str) -> str:
    """Repeating alarm. repeat: daily | weekdays."""
    jid = _new_id("alm")
    _sched().add_job(
        "scheduler:fire_reminder", trigger="cron", hour=hour, minute=minute,
        day_of_week="mon-fri" if repeat == "weekdays" else "*", id=jid,
        name=f"{label or 'Alarm'} ({repeat} {hour:02d}:{minute:02d})"[:80],
        kwargs={"text": label or f"{hour:02d}:{minute:02d}", "kind": "alarm"},
        misfire_grace_time=3600,
    )
    return jid


def schedule_daily(job_id: str, func_ref: str, hour: int, minute: int, name: str = "",
                   misfire_grace_s: int = 6 * 3600) -> str:
    """A fixed, internal job that runs ``func_ref`` ("module:function", a TOP-LEVEL function) every day.

    The job is stored in ``jobs.sqlite`` by import path, so it survives a restart exactly like ``fire_reminder``;
    calling this again with the same id replaces it (no duplicates). It is not a reminder: ``list_jobs`` hides
    it and ``cancel_job`` refuses it (its id must not look like a reminder id). A run missed while the PC slept
    still happens within ``misfire_grace_s``. Used by ``backup.register``.
    """
    if not job_id or job_id.startswith(USER_JOB_PREFIXES):
        raise ValueError("an internal job id must not look like a reminder id")
    if ":" not in func_ref:
        raise ValueError("func_ref must be 'module:function'")
    _sched().add_job(
        func_ref, trigger="cron", hour=int(hour), minute=int(minute), id=job_id, replace_existing=True,
        misfire_grace_time=int(misfire_grace_s), name=(name or job_id)[:80],
    )
    return job_id


def list_jobs() -> list[dict]:
    """User-visible jobs (reminders, timers, alarms), soonest first. Internal jobs (the 08:00 brief, the
    nightly backup) are not listed."""
    out = []
    for job in _sched().get_jobs():
        if not job.id.startswith(USER_JOB_PREFIXES):
            continue
        out.append({
            "id": job.id, "name": job.name,
            "next_run": job.next_run_time.replace(tzinfo=None) if job.next_run_time else None,
            "recurring": job.trigger.__class__.__name__ != "DateTrigger",
        })
    out.sort(key=lambda j: (j["next_run"] is None, j["next_run"] or datetime.max))
    return out


def cancel_job(job_id: str) -> bool:
    """Cancel a reminder/timer/alarm by id. The daily agenda job cannot be cancelled this way."""
    if job_id == AGENDA_JOB_ID or not job_id.startswith(USER_JOB_PREFIXES):
        return False
    try:
        _sched().remove_job(job_id)
        return True
    except Exception:
        return False
