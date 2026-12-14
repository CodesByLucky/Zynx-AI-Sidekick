"""Tests for crashlog.py: thread, main-thread and unraisable exceptions and native crashes land in logs/crash.log
(review M5, roadmap N7). Everything writes under tmp_path; the hooks are put back after each test."""
from __future__ import annotations

import faulthandler
import re
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# crashlog chains to the hook it replaced; under pytest that is pytest's own, which turns every deliberate crash
# below into a warning. They are expected here.
pytestmark = pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning",
                                        "ignore::pytest.PytestUnraisableExceptionWarning")

import config  # noqa: E402
import crashlog  # noqa: E402


@pytest.fixture()
def crash_file(tmp_path):
    path = tmp_path / "logs" / "crash.log"
    before = (sys.excepthook, threading.excepthook, sys.unraisablehook)
    crashlog.install(path)
    yield path
    crashlog.uninstall()
    assert (sys.excepthook, threading.excepthook, sys.unraisablehook) == before


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _raise_in_thread(exc: BaseException, name: str = "fake-worker") -> None:
    def boom() -> None:
        raise exc

    t = threading.Thread(target=boom, name=name)
    t.start()
    t.join()


def test_a_thread_that_raises_is_logged_with_timestamp_thread_name_and_traceback(crash_file):
    _raise_in_thread(ValueError("worker blew up"))
    text = _text(crash_file)
    assert re.search(r"^=== \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d thread=fake-worker \(threading\.excepthook\) ===$",
                     text, re.M)
    assert "Traceback (most recent call last)" in text and "ValueError: worker blew up" in text
    assert "in boom" in text                                            # the failing frame is in the stack


def test_a_thread_calling_sys_exit_is_not_a_crash(crash_file):
    before = _text(crash_file)
    _raise_in_thread(SystemExit(0), name="polite-exit")
    assert _text(crash_file) == before


def test_the_main_thread_hook_logs_but_ignores_ctrl_c(crash_file):
    try:
        raise RuntimeError("main thread failure")
    except RuntimeError:
        sys.excepthook(*sys.exc_info())
    text = _text(crash_file)
    assert "thread=MainThread (sys.excepthook)" in text and "RuntimeError: main thread failure" in text
    size = len(text)
    try:
        raise KeyboardInterrupt
    except KeyboardInterrupt:
        sys.excepthook(*sys.exc_info())
    assert len(_text(crash_file)) == size


def test_unraisable_exceptions_are_logged(crash_file):
    try:
        raise OSError("in a destructor")
    except OSError as exc:
        sys.unraisablehook(SimpleNamespace(exc_type=OSError, exc_value=exc, exc_traceback=exc.__traceback__,
                                           err_msg="Exception ignored in: <Thing>", object=None))
    text = _text(crash_file)
    assert "sys.unraisablehook: Exception ignored in: <Thing>" in text and "OSError: in a destructor" in text


def test_crashes_also_reach_the_normal_log_at_critical(crash_file, caplog):
    with caplog.at_level("CRITICAL", logger="zynx.crash"):
        _raise_in_thread(KeyError("k"), name="loud")
    assert any("thread loud" in r.getMessage() and "KeyError" in r.getMessage() for r in caplog.records)


def test_secrets_in_an_exception_message_are_masked(crash_file):
    secret_bot = "123456789:AAFakeTokenForUnitTestsOnly00000000"
    secret_key = "gsk_abcdefghijklmnopqrstuvwx"
    _raise_in_thread(RuntimeError(f"url failed token=hunter2 bot{secret_bot} key {secret_key} Bearer abcdefgh12345678"))
    text = _text(crash_file)
    for leaked in (secret_bot, secret_key, "hunter2", "abcdefgh12345678"):
        assert leaked not in text
    assert "RuntimeError: url failed" in text and "<hidden>" in text


def test_install_is_idempotent(tmp_path):
    first = tmp_path / "a" / "crash.log"
    try:
        assert crashlog.install(first) == first
        hooks = (sys.excepthook, threading.excepthook, sys.unraisablehook)
        prev = dict(crashlog._prev)
        assert crashlog.install(tmp_path / "b" / "crash.log") == first      # the second call is a no-op
        assert (sys.excepthook, threading.excepthook, sys.unraisablehook) == hooks and crashlog._prev == prev
        assert crashlog.installed() and not (tmp_path / "b").exists()
        _raise_in_thread(ValueError("once"))
        assert _text(first).count("ValueError: once") == 1                  # chained once, not twice
    finally:
        crashlog.uninstall()
    assert not crashlog.installed()
    crashlog.uninstall()                                                    # and uninstall twice is harmless


def test_faulthandler_writes_to_the_crash_file_and_is_restored(crash_file):
    assert faulthandler.is_enabled()
    crashlog.uninstall()
    assert faulthandler.is_enabled() == crashlog._fault_was_enabled
    crashlog.install(crash_file)                                            # for the fixture's own teardown


def test_the_path_comes_from_config_at_call_time(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOGS_DIR", tmp_path / "somewhere" / "logs")
    try:
        p = crashlog.install()
        assert p == tmp_path / "somewhere" / "logs" / "crash.log" and p.is_file()
        assert "start pid=" in _text(p)                                     # the start marker dates a native dump
    finally:
        crashlog.uninstall()


def test_a_file_over_the_cap_is_rotated_once_at_install(tmp_path, monkeypatch):
    monkeypatch.setattr(crashlog, "MAX_BYTES", 1000)
    path = tmp_path / "crash.log"
    path.write_text("x" * 1500, encoding="utf-8")
    try:
        crashlog.install(path)
        assert (tmp_path / "crash.log.1").read_text(encoding="utf-8") == "x" * 1500
        assert len(_text(path)) < 200                                       # a fresh file with just the start marker
    finally:
        crashlog.uninstall()
    small = tmp_path / "small.log"
    small.write_text("keep me\n", encoding="utf-8")
    try:
        crashlog.install(small)
        assert _text(small).startswith("keep me\n") and not (tmp_path / "small.log.1").exists()
    finally:
        crashlog.uninstall()


def test_a_crash_loop_stops_writing_at_twice_the_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(crashlog, "MAX_BYTES", 600)
    path = tmp_path / "crash.log"
    try:
        crashlog.install(path)
        for i in range(30):
            _raise_in_thread(ValueError(f"loop {i}"))
        size = len(_text(path))
        assert size < 600 * 2 + 1500
        assert "crash log full for this run" in _text(path)
        _raise_in_thread(ValueError("one more"))
        assert len(_text(path)) == size
    finally:
        crashlog.uninstall()


def test_a_native_crash_leaves_a_stack_in_the_file(tmp_path):
    """A child process installs crashlog and then segfaults: faulthandler must have written every thread's stack."""
    path = tmp_path / "native" / "crash.log"
    code = (
        "import ctypes, faulthandler, sys, threading\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import crashlog\n"
        f"crashlog.install({str(path)!r})\n"
        "ctypes.windll.kernel32.SetErrorMode(0x8003) if hasattr(ctypes, 'windll') else None  # no Windows error dialog\n"
        "def where_it_dies():\n"
        "    faulthandler._sigsegv()\n"
        "where_it_dies()\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, cwd=str(ROOT))
    assert r.returncode != 0
    text = path.read_text(encoding="utf-8")
    assert "start pid=" in text
    assert re.search(r"(Windows fatal exception|Fatal Python error)", text)
    assert "most recent call first" in text and "where_it_dies" in text
