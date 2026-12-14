"""scheduler.py extras: health reporting (N8) and internal daily jobs (N9). Reminder behaviour itself is covered
by tests/test_tools_reminders.py. A real APScheduler runs against a SQLite file in tmp_path."""
from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bus  # noqa: E402
import health  # noqa: E402
import scheduler  # noqa: E402


def boom(**kw) -> None:                      # a job body that raises (module level, so APScheduler can store it)
    raise ValueError("private reminder text must not leak")


def fine(**kw) -> None:
    return None


@pytest.fixture
def sched(tmp_path, monkeypatch):
    monkeypatch.setattr(bus, "notify", lambda *a, **k: None)
    health.reset()
    scheduler.stop()
    scheduler._failing.clear()
    scheduler.start(bus.NullBridge(), db_path=tmp_path / "jobs.sqlite")
    yield
    scheduler.stop()
    health.reset()


def wait_for(cond, timeout=8.0, step=0.05):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(step)
    return False


def ev(job_id, exception=None, retval=None):
    return SimpleNamespace(job_id=job_id, exception=exception, retval=retval)


# ------------------------------------------------------------------ health

def test_start_reports_the_scheduler_ok(sched):
    st = health.snapshot()["scheduler"]
    assert st["ok"] is True and health.summary() == "all ok"


def test_a_failed_start_is_reported_and_raised(tmp_path, monkeypatch):
    health.reset()
    scheduler.stop()

    def bad_url():
        raise OSError("disk is read-only")

    monkeypatch.setattr(scheduler, "_db_url", bad_url)
    with pytest.raises(OSError):
        scheduler.start(bus.NullBridge(), db_path=tmp_path / "x.sqlite")
    assert not scheduler.is_running()
    assert health.summary() == "scheduler: start failed: OSError"
    health.reset()


def test_a_job_that_raises_marks_the_scheduler_failed_without_leaking_its_message(sched):
    scheduler._on_job_event(ev("rem-abc123", ValueError("private reminder text must not leak")))
    assert health.summary() == "scheduler: job rem-abc123 raised ValueError"
    assert "private" not in health.snapshot()["scheduler"]["detail"]


def test_the_same_job_running_fine_again_clears_the_failure(sched):
    scheduler._on_job_event(ev("nightly_backup", RuntimeError("x")))
    scheduler._on_job_event(ev("rem-other"))                    # an unrelated job succeeding must not hide it
    assert health.summary() == "scheduler: job nightly_backup raised RuntimeError"
    scheduler._on_job_event(ev("nightly_backup"))
    assert health.summary() == "all ok"


def test_two_failing_jobs_need_both_to_recover(sched):
    scheduler._on_job_event(ev("a", KeyError("x")))
    scheduler._on_job_event(ev("b", OSError("y")))
    assert health.summary() == "scheduler: job b raised OSError"
    scheduler._on_job_event(ev("b"))
    assert health.summary() == "scheduler: job a raised KeyError"
    scheduler._on_job_event(ev("a"))
    assert health.summary() == "all ok"


def test_an_old_one_shot_failure_expires(sched, monkeypatch):
    scheduler._on_job_event(ev("rem-once", ValueError("x")))
    real = time.time()
    monkeypatch.setattr(scheduler, "_clock", lambda: real + scheduler.HEALTH_FAILURE_TTL_S + 5)
    scheduler._on_job_event(ev("tmr-other"))
    assert health.summary() == "all ok"


def test_a_job_that_swallows_its_own_error_can_say_so_through_its_return_value(sched):
    scheduler._on_job_event(ev("daily_agenda", None, retval="error:TimeoutError"))
    assert health.summary() == "scheduler: job daily_agenda raised TimeoutError"
    scheduler._on_job_event(ev("daily_agenda", None, retval=None))
    assert health.summary() == "all ok"


def test_the_listener_does_not_need_the_start_lock(sched):
    """APScheduler may call the listener on its own thread while start() holds scheduler._lock and waits for the
    job store: if the listener also took that lock the two would deadlock (it did once)."""
    import threading

    done = threading.Event()
    with scheduler._lock:
        t = threading.Thread(target=lambda: (scheduler._on_job_event(ev("rem-x", ValueError("x"))), done.set()))
        t.start()
        assert done.wait(3), "the health listener blocked on scheduler._lock"
    t.join()
    assert health.summary().startswith("scheduler: job rem-x")


def test_the_listener_never_raises(sched):
    scheduler._on_job_event(None)
    scheduler._on_job_event(object())


def test_a_real_job_that_raises_and_one_that_succeeds_reach_the_registry(sched):
    run_at = datetime.now() + timedelta(seconds=0.4)
    scheduler._sched().add_job(boom, trigger="date", run_date=run_at, id="rem-boom1", kwargs={})
    assert wait_for(lambda: not health.snapshot()["scheduler"]["ok"]), "the failure never reached health"
    assert health.summary() == "scheduler: job rem-boom1 raised ValueError"
    scheduler._sched().add_job(fine, trigger="date", run_date=datetime.now() + timedelta(seconds=0.4), id="rem-boom1",
                               replace_existing=True, kwargs={})
    assert wait_for(lambda: health.snapshot()["scheduler"]["ok"]), "the recovery never reached health"


def test_send_daily_agenda_reports_a_swallowed_crash_through_its_return_value(sched, monkeypatch):
    import tools

    def broken():
        raise RuntimeError("tools failed to load")

    monkeypatch.setattr(tools, "load_all", broken)
    assert scheduler.send_daily_agenda() == "error:RuntimeError"


# ------------------------------------------------------------------ internal daily jobs

def test_schedule_daily_is_fixed_replaces_and_stays_out_of_the_reminder_list(sched):
    assert scheduler.schedule_daily("my_job", "backup:scheduled_backup", 3, 0, name="Nightly") == "my_job"
    scheduler.schedule_daily("my_job", "backup:scheduled_backup", 4, 30, name="Nightly")
    jobs = [j for j in scheduler._scheduler.get_jobs() if j.id == "my_job"]
    assert len(jobs) == 1 and str(jobs[0].trigger.fields[5]) == "4" and str(jobs[0].trigger.fields[6]) == "30"
    assert jobs[0].misfire_grace_time == 6 * 3600
    assert "my_job" not in {j["id"] for j in scheduler.list_jobs()}
    assert scheduler.cancel_job("my_job") is False and scheduler._scheduler.get_job("my_job") is not None


@pytest.mark.parametrize("job_id", ["", "rem-x", "tmr-x", "alm-x"])
def test_schedule_daily_refuses_ids_that_look_like_reminders(sched, job_id):
    with pytest.raises(ValueError):
        scheduler.schedule_daily(job_id, "backup:scheduled_backup", 3, 0)


def test_schedule_daily_needs_a_module_function_reference(sched):
    with pytest.raises(ValueError):
        scheduler.schedule_daily("my_job", "no_colon_here", 3, 0)


def test_reminders_still_list_and_cancel(sched):
    jid = scheduler.schedule_once(datetime.now() + timedelta(hours=1), "stretch")
    assert [j["id"] for j in scheduler.list_jobs()] == [jid]
    assert scheduler.cancel_job(jid) is True and scheduler.list_jobs() == []
