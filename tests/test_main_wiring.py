"""main.py start-up wiring: crash log first, one writer for data\\, the saved pause, the nightly backup, the BLAS cap.

None of these tests starts Qt, a microphone or a real data lock: every collaborator is replaced.
"""
from __future__ import annotations

import os
import sys
import threading
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main  # noqa: E402


@pytest.fixture
def calls(monkeypatch):
    """Replace every start-up collaborator and record the order they are called in."""
    seen: list[str] = []
    monkeypatch.setattr(main.crashlog, "install", lambda *a, **k: seen.append("crashlog"))
    monkeypatch.setattr(main.datalock, "acquire", lambda *a, **k: seen.append("datalock"))
    monkeypatch.setattr(main, "setup_logging", lambda console=True: seen.append("logging"))
    monkeypatch.setattr(main, "migrate_legacy_data", lambda: seen.append("migrate"))
    monkeypatch.setattr(main, "run_headless", lambda: seen.append("headless") or 0)
    monkeypatch.setattr(main, "run_app", lambda: seen.append("app") or 0)
    monkeypatch.setattr(main, "acquire_single_instance", lambda *a, **k: True)
    return seen


def test_crash_log_is_installed_before_anything_else(calls):
    assert main.main(["--headless"]) == 0
    assert calls[0] == "crashlog"


def test_the_data_lock_is_taken_before_the_database_can_be_touched(calls):
    assert main.main(["--headless"]) == 0
    assert calls == ["crashlog", "logging", "datalock", "migrate", "headless"]
    calls.clear()
    assert main.main([]) == 0
    assert calls == ["crashlog", "logging", "datalock", "migrate", "app"]


def test_a_second_zynx_on_the_same_data_folder_exits_with_code_3(calls, monkeypatch, capsys):
    def busy(*a, **k):
        raise main.datalock.DataLockError("Zynx is running; stop it first (pid 4242)")

    monkeypatch.setattr(main.datalock, "acquire", busy)
    assert main.main(["--headless"]) == main.datalock.EXIT_CODE == 3
    assert "migrate" not in calls and "headless" not in calls          # nothing opened the database
    assert "Zynx is running; stop it first" in capsys.readouterr().err
    calls.clear()
    assert main.main([]) == 3
    assert "app" not in calls and "migrate" not in calls


def test_check_and_version_take_no_lock(calls, monkeypatch):
    monkeypatch.setattr(main, "run_check", lambda: calls.append("check") or 0)
    assert main.main(["--check"]) == 0
    assert "datalock" not in calls


def test_the_numpy_thread_cap_is_set_unless_the_owner_chose_otherwise(calls, monkeypatch):
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    main.main(["--headless"])
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
    main.cap_blas_threads()
    assert os.environ["OPENBLAS_NUM_THREADS"] == "4"


def test_importing_main_does_not_load_numpy():
    import subprocess

    out = subprocess.run([sys.executable, "-c", "import sys, main; print('numpy' in sys.modules)"],
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "False", "the BLAS cap in main() only works while main does not import numpy first"


def test_the_saved_pause_is_restored_and_a_failure_is_not_fatal(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(main.safety, "load_persisted_pause", lambda: seen.append("load"))
    main.restore_pause()
    assert seen == ["load"]

    def boom():
        raise OSError("disk on fire")

    monkeypatch.setattr(main.safety, "load_persisted_pause", boom)
    main.restore_pause()                                              # logs, does not raise


def test_the_backup_job_is_registered_and_the_catch_up_runs_off_the_main_thread(monkeypatch):
    seen: dict = {}
    fake = SimpleNamespace(register=lambda sched: seen.setdefault("registered", sched),
                           maybe_run=lambda: seen.setdefault("thread", threading.current_thread()))
    monkeypatch.setattr(main, "_import_optional", lambda name: fake if name == "backup" else None)
    comps = main.Components(bridge=None, cfg={}, ct=None)
    sched = object()
    comps._start_backups(sched)
    for _ in range(100):
        if "thread" in seen:
            break
        threading.Event().wait(0.05)
    assert seen["registered"] is sched
    assert seen["thread"] is not threading.main_thread()
    assert seen["thread"].daemon


def test_a_backup_module_that_will_not_register_never_stops_startup(monkeypatch):
    def boom(sched):
        raise RuntimeError("no scheduler")

    fake = SimpleNamespace(register=boom, maybe_run=lambda: pytest.fail("must not run after a failed register"))
    monkeypatch.setattr(main, "_import_optional", lambda name: fake)
    main.Components(bridge=None, cfg={}, ct=None)._start_backups(object())


def _only(name, mod, monkeypatch):
    monkeypatch.setattr(main, "_import_optional", lambda n: mod if n == name else None)
    monkeypatch.setattr(main, "phone_configured", lambda: False)


def test_file_memory_starts_with_the_app_and_stops_with_it(monkeypatch):
    seen: list[str] = []
    fake = SimpleNamespace(start=lambda cfg: seen.append("start"), stop=lambda: seen.append("stop"))
    _only("fmservice", fake, monkeypatch)
    comps = main.Components(bridge=None, cfg={}, ct=SimpleNamespace(core=SimpleNamespace()))
    comps.start_all()
    assert seen == ["start"]
    comps.stop_all()
    assert seen == ["start", "stop"]


def test_file_memory_that_will_not_start_never_stops_the_app(monkeypatch):
    def boom(cfg):
        raise RuntimeError("index.db is corrupt")

    _only("fmservice", SimpleNamespace(start=boom, stop=lambda: pytest.fail("never started, nothing to stop")),
          monkeypatch)
    comps = main.Components(bridge=None, cfg={}, ct=SimpleNamespace(core=SimpleNamespace()))
    comps.start_all()
    comps.stop_all()
