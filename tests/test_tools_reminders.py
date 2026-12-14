"""Reminders, timers, alarms and the scheduler: persistence across a restart.

A real APScheduler runs against a SQLite file in tmp_path (never data/jobs.sqlite).
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_tools_common import no_real_os, tree  # noqa: E402,F401  (fixtures)

import bus  # noqa: E402
import scheduler  # noqa: E402
import tools  # noqa: E402
import tools.reminders  # noqa: E402,F401


def call(_tool: str, **kw):
    return tools.get(_tool).fn(**kw)


@pytest.fixture
def sched(tmp_path, monkeypatch):
    fired: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(bus, "notify", lambda *a, **k: fired.append((a, k)))
    scheduler.stop()
    db = tmp_path / "jobs.sqlite"
    scheduler.start(bus.NullBridge(), db_path=db)
    yield type("S", (), {"db": db, "fired": fired})
    scheduler.stop()


def wait_for(cond, timeout=8.0, step=0.05):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(step)
    return False


def job_ids():
    return {j["id"] for j in scheduler.list_jobs()}


# ------------------------------------------------------------------ the tools

def test_set_reminder_in_minutes_fires_with_bus_notify(sched):
    r = call("set_reminder", text="stretch", in_minutes=0.03)             # ~2 s
    assert r.ok and "stretch" in r.cloud_view and "rem-" in r.cloud_view
    assert wait_for(lambda: sched.fired)
    (text, *_), kw = sched.fired[0]
    assert text == "Reminder: stretch" and kw["title"] == "Reminder"


def test_set_reminder_at_iso_time(sched):
    at = (datetime.now() + timedelta(hours=2)).replace(microsecond=0).isoformat()
    r = call("set_reminder", text="call the bank", at=at)
    assert r.ok and "today" in r.cloud_view or "tomorrow" in r.cloud_view
    jobs = scheduler.list_jobs()
    assert len(jobs) == 1 and jobs[0]["next_run"] == datetime.fromisoformat(at)
    # timezone-aware input is converted to local time
    aware = (datetime.now().astimezone() + timedelta(hours=3)).replace(microsecond=0)
    assert call("set_reminder", text="x", at=aware.isoformat()).ok


@pytest.mark.parametrize("kw", [
    {"text": "", "in_minutes": 5},
    {"text": "x"},                                                          # neither
    {"text": "x", "in_minutes": 5, "at": "2999-01-01T10:00"},               # both
    {"text": "x", "in_minutes": 0},
    {"text": "x", "in_minutes": -3},
    {"text": "x", "in_minutes": 10 ** 9},
    {"text": "x", "at": "yesterday-ish"},
    {"text": "x", "at": "2001-01-01T10:00"},                                # in the past
])
def test_set_reminder_validation(sched, kw):
    r = call("set_reminder", **kw)
    assert not r.ok and scheduler.list_jobs() == []


def test_set_timer_and_label(sched):
    r = call("set_timer", minutes=0.03, label="tea")
    assert r.ok and "tmr-" in r.cloud_view and "tea" in r.cloud_view
    assert wait_for(lambda: sched.fired)
    assert sched.fired[0][0][0] == "Timer done: tea" and sched.fired[0][1]["title"] == "Timer done"
    assert not call("set_timer", minutes=0).ok and not call("set_timer", minutes=-1).ok
    assert not call("set_timer", minutes=60 * 24 * 8).ok


def test_set_alarm_once_picks_the_next_occurrence(sched):
    now = datetime.now()
    past = (now - timedelta(minutes=5)).strftime("%H:%M")
    r = call("set_alarm", time=past)
    assert r.ok and "tomorrow" in r.cloud_view
    nxt = scheduler.list_jobs()[0]["next_run"]
    assert nxt > now and nxt.strftime("%H:%M") == past
    r = call("set_alarm", time="23:59", label="late")
    assert r.ok


def test_set_alarm_daily_and_weekdays_are_cron_jobs(sched):
    assert call("set_alarm", time="07:00", repeat="weekdays", label="gym").ok
    assert call("set_alarm", time="06:30", repeat="daily").ok
    jobs = {j["name"]: j for j in scheduler.list_jobs()}
    assert all(j["recurring"] for j in jobs.values()) and len(jobs) == 2
    assert any("weekdays 07:00" in n for n in jobs) and any("daily 06:30" in n for n in jobs)
    wk = next(j for j in scheduler._scheduler.get_jobs() if "weekdays" in j.name)
    assert str(wk.trigger.fields[4]) == "mon-fri" and wk.next_run_time.weekday() < 5
    assert wk.kwargs == {"text": "gym", "kind": "alarm"}


@pytest.mark.parametrize("bad", ["", "7", "25:00", "07:60", "seven", "7am", "07:00:00", "-1:00"])
def test_set_alarm_rejects_bad_times(sched, bad):
    assert not call("set_alarm", time=bad).ok
    assert not call("set_alarm", time="07:00", repeat="monthly").ok
    assert scheduler.list_jobs() == []


def test_list_and_cancel_reminders(sched):
    call("set_reminder", text="one", in_minutes=30)
    call("set_timer", minutes=45, label="two")
    r = call("list_reminders")
    assert r.ok and "2 pending" in r.cloud_view and "one" in r.cloud_view and "two" in r.cloud_view
    rid = scheduler.list_jobs()[0]["id"]
    assert call("cancel_reminder", id=rid).ok and rid not in job_ids()
    assert not call("cancel_reminder", id=rid).ok                                  # already gone
    assert not call("cancel_reminder", id="nonsense").ok
    assert call("cancel_reminder", id=scheduler.list_jobs()[0]["id"]).ok
    assert "no reminders" in call("list_reminders").cloud_view


def test_the_daily_agenda_job_exists_is_hidden_and_cannot_be_cancelled(sched):
    job = scheduler._scheduler.get_job(scheduler.AGENDA_JOB_ID)
    assert job is not None and str(job.trigger.fields[5]) == "8" and str(job.trigger.fields[6]) == "0"
    assert scheduler.AGENDA_JOB_ID not in job_ids()
    assert not call("cancel_reminder", id=scheduler.AGENDA_JOB_ID).ok
    assert scheduler._scheduler.get_job(scheduler.AGENDA_JOB_ID) is not None
    assert not scheduler.cancel_job("daily_agenda") and not scheduler.cancel_job("anything-else")


def test_the_8am_job_sends_the_morning_brief_to_the_phone_always(sched, tree, monkeypatch):
    import tools.calendar  # noqa: F401
    from tools import brief

    monkeypatch.setattr(brief, "weather_part", lambda: "Pune: 24C, clear.")      # no network in tests
    monkeypatch.setattr(brief, "news_part", lambda n: ["Markets open higher"])
    call("add_event", title="Dentist", start=datetime.now().replace(hour=15, minute=0, second=0, microsecond=0).isoformat())
    scheduler.send_daily_agenda()
    (text, *_), kw = sched.fired[-1]
    assert "Dentist" in text and "Pune" in text and kw["phone"] == "always" and kw["title"] == "Good morning"
    import audit

    line = [l for l in audit.tail(5) if l["tool"] == "morning_brief"][-1]   # it went through the gate and is audited
    assert line["source"] == "scheduler" and line["decision"] == "ran" and "Dentist" not in line["result_summary"]
    # a paused bot sends nothing, and does not fall back to the agenda either
    import safety

    n = len(sched.fired)
    safety.set_paused(True, "test")
    scheduler.send_daily_agenda()
    assert len(sched.fired) == n
    assert [l["tool"] for l in audit.tail(1)] == ["morning_brief"]


def test_the_8am_job_falls_back_to_the_agenda_when_the_brief_fails(sched, tree, monkeypatch):
    import tools.calendar  # noqa: F401
    from tools import brief

    monkeypatch.setattr(brief, "build", lambda now=None: (False, "", "all unavailable"))
    call("add_event", title="Dentist", start=datetime.now().replace(hour=15, minute=0, second=0, microsecond=0).isoformat())
    scheduler.send_daily_agenda()
    (text, *_), kw = sched.fired[-1]
    assert "Dentist" in text and kw["phone"] == "always" and kw["title"] == "Today's agenda"
    import audit

    assert [l["tool"] for l in audit.tail(2)] == ["morning_brief", "agenda"]


# ------------------------------------------------------------------ persistence: "still fires after restarting the bot"

def test_reminder_survives_a_restart_and_still_fires(tmp_path, monkeypatch):
    fired = []
    monkeypatch.setattr(bus, "notify", lambda *a, **k: fired.append((a, k)))
    scheduler.stop()
    db = tmp_path / "restart.sqlite"
    scheduler.start(bus.NullBridge(), db_path=db)
    r = call("set_reminder", text="stretch", in_minutes=0.07)                 # ~4 s from now
    assert r.ok
    jid = scheduler.list_jobs()[0]["id"]
    scheduler.stop()                                                           # "quit the bot"
    assert not scheduler.is_running() and db.exists()
    assert fired == []
    scheduler.start(bus.NullBridge(), db_path=db)                              # a NEW scheduler, same SQLite file
    try:
        assert jid in job_ids(), "the job was lost across the restart"
        assert wait_for(lambda: fired, timeout=10), "the reminder never fired after the restart"
        assert fired[0][0][0] == "Reminder: stretch"
        assert wait_for(lambda: jid not in job_ids())                          # one-shot jobs remove themselves
    finally:
        scheduler.stop()


def test_a_reminder_due_while_the_pc_slept_still_fires_late_and_says_so(tmp_path, monkeypatch):
    fired = []
    monkeypatch.setattr(bus, "notify", lambda *a, **k: fired.append((a, k)))
    scheduler.stop()
    db = tmp_path / "slept.sqlite"
    scheduler.start(bus.NullBridge(), db_path=db)
    # due in 1 s, then the "PC sleeps" (scheduler stopped) well past the due time
    due = datetime.now() + timedelta(seconds=1)
    scheduler.schedule_once(due, "pay rent", kind="reminder")
    scheduler.stop()
    time.sleep(1.6)
    scheduler.start(bus.NullBridge(), db_path=db)
    try:
        assert wait_for(lambda: fired, timeout=8), "a missed reminder inside the grace window must still fire"
        assert fired[0][0][0].startswith("Reminder: pay rent")
    finally:
        scheduler.stop()


def test_late_reminder_text_mentions_the_original_time(monkeypatch):
    fired = []
    monkeypatch.setattr(bus, "notify", lambda *a, **k: fired.append((a, k)))
    due = datetime.now() - timedelta(hours=2)
    scheduler.fire_reminder("pay rent", "reminder", due.isoformat(timespec="seconds"))
    assert fired[0][0][0].startswith("Reminder: pay rent (was due ")
    fired.clear()
    scheduler.fire_reminder("on time", "alarm", datetime.now().isoformat(timespec="seconds"))
    assert fired[0][0][0] == "Alarm: on time"
    scheduler.fire_reminder("", "timer")
    assert fired[-1][0][0] == "Timer done!"


def test_jobs_use_top_level_functions_so_they_pickle(sched):
    call("set_reminder", text="p", in_minutes=30)
    import pickle

    job = scheduler._scheduler.get_jobs()[0]
    assert job.func_ref == "scheduler:fire_reminder"
    pickle.loads(pickle.dumps(job.__getstate__()))
    assert scheduler.fire_reminder.__module__ == "scheduler" and "<locals>" not in scheduler.fire_reminder.__qualname__


def test_start_is_idempotent_and_stop_is_safe_twice(sched):
    scheduler.start(bus.NullBridge())
    scheduler.start(bus.NullBridge())
    scheduler.stop()
    scheduler.stop()
    assert not scheduler.is_running()


def test_reminder_tool_failure_is_graceful_when_scheduler_breaks(monkeypatch):
    monkeypatch.setattr(scheduler, "schedule_once", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("db locked")))
    r = call("set_reminder", text="x", in_minutes=5)
    assert not r.ok and "db locked" not in r.cloud_view
