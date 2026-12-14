"""health.py: the passive component registry behind /status and the tray tooltip (roadmap N8)."""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import health  # noqa: E402


@pytest.fixture(autouse=True)
def clean():
    health.reset()
    yield
    health.reset()


class Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(health, "_clock", c)
    return c


def test_nothing_reported_is_all_ok():
    assert health.summary() == "all ok" and health.snapshot() == {}


def test_ok_report_records_state_and_times(clock):
    health.report("voice", True)
    st = health.snapshot()["voice"]
    assert st == {"ok": True, "since": 1000.0, "last_ok_at": 1000.0, "last_error_at": None, "detail": ""}
    assert health.summary() == "all ok"


def test_failure_then_recovery_keeps_the_last_error(clock):
    health.report("tts", True)
    clock.t = 1100.0
    health.report("tts", False, "device lost")
    st = health.snapshot()["tts"]
    assert st["ok"] is False and st["since"] == 1100.0 and st["last_error_at"] == 1100.0 and st["detail"] == "device lost"
    assert st["last_ok_at"] == 1000.0
    assert health.summary() == "tts: device lost"
    clock.t = 1300.0
    health.report("tts", True, "ignored on an ok report")
    st = health.snapshot()["tts"]
    assert st["ok"] and st["since"] == 1300.0 and st["last_ok_at"] == 1300.0
    assert st["last_error_at"] == 1100.0 and st["detail"] == "device lost"      # remembered for /status
    assert health.summary() == "all ok"


def test_since_only_moves_when_the_state_flips(clock):
    health.report("groq", True)
    clock.t = 1500.0
    health.report("groq", True)
    assert health.snapshot()["groq"]["since"] == 1000.0
    health.report("groq", False, "429")
    clock.t = 1600.0
    health.report("groq", False, "429 again")
    assert health.snapshot()["groq"]["since"] == 1500.0


def test_summary_names_the_first_known_failing_component():
    health.report("zeta", False, "odd one")                  # unknown names are allowed, listed after the known ones
    health.report("scheduler", False, "job x raised KeyError")
    health.report("voice", False, "mic stream died")
    assert health.summary() == "voice: mic stream died"
    health.report("voice", True)
    assert health.summary() == "scheduler: job x raised KeyError"
    health.report("scheduler", True)
    assert health.summary() == "zeta: odd one"


def test_failure_without_detail_still_says_something():
    health.report("ollama", False)
    assert health.summary() == "ollama: failed"


def test_detail_is_cut_to_160_chars():
    health.report("voice", False, "x " * 400)
    d = health.snapshot()["voice"]["detail"]
    assert len(d) <= 160 and d.endswith("...")


@pytest.mark.parametrize("secret", [
    "123456789:AAFakeTokenForUnitTestsOnly00000000",
    "gsk_abcdefghijklmnopqrstuvwx",
    "sk-abcdefghijklmnopqrstuvwxyz012345",
    "Bearer abcdefghijklmnop12345678",
    "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
    "A" * 40,
])
def test_secrets_are_scrubbed_from_the_detail(secret):
    health.report("telegram", False, f"request failed with {secret} in the url")
    d = health.snapshot()["telegram"]["detail"]
    assert secret not in d and "<hidden>" in d and "request failed" in d


def test_key_value_secrets_keep_the_label_only():
    health.report("groq", False, "bad call: api_key=hunter2hunter2 token: abc123")
    d = health.snapshot()["groq"]["detail"]
    assert "hunter2" not in d and "abc123" not in d and "api_key=<hidden>" in d and "token: <hidden>" in d


def test_paths_of_secret_files_and_the_user_profile_are_scrubbed():
    health.report("indexer", False, r"cannot read C:\Users\example_user\AppData\Local\Zynx\gmail_token.json now")
    d = health.snapshot()["indexer"]["detail"]
    assert "gmail_token" not in d and "example_user" not in d and "<path>" in d
    health.report("indexer", False, r"cannot open C:\Users\example_user\Documents\notes.txt")
    d = health.snapshot()["indexer"]["detail"]
    assert "example_user" not in d and d.startswith("cannot open ~")


def test_detail_is_one_line():
    health.report("voice", False, "line one\nline two\r\n\tand three")
    assert health.snapshot()["voice"]["detail"] == "line one line two and three"


def test_snapshot_is_a_copy():
    health.report("voice", False, "x")
    health.snapshot()["voice"]["ok"] = True
    health.snapshot().clear()
    assert health.summary() == "voice: x"


def test_report_never_raises():
    health.report(None, "yes", object())                      # type: ignore[arg-type]
    health.report("", False, 12345)                           # type: ignore[arg-type]
    assert "unknown" in health.snapshot()


def test_reset_clears_everything():
    health.report("voice", False, "x")
    health.reset()
    assert health.snapshot() == {} and health.summary() == "all ok"


def test_report_is_thread_safe():
    def worker(n: int) -> None:
        for i in range(200):
            health.report(f"c{n % 4}", i % 2 == 0, f"d{i}")

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert set(health.snapshot()) == {"c0", "c1", "c2", "c3"}


def test_listeners_hear_only_real_changes():
    calls: list[int] = []

    def cb() -> None:
        calls.append(1)

    health.subscribe(cb)
    health.subscribe(cb)                                      # twice is still once
    try:
        health.report("voice", True)                          # first report: a change
        health.report("voice", True)                          # nothing new
        health.report("voice", False, "boom")                 # flip
        health.report("voice", False, "boom")                 # same error again
        health.report("voice", False, "other boom")           # new text on a failing component
        health.report("voice", True)                          # recovery
        assert len(calls) == 4
    finally:
        health.unsubscribe(cb)
    health.report("voice", False, "again")
    assert len(calls) == 4


def test_a_broken_listener_does_not_break_the_reporter():
    def bad() -> None:
        raise RuntimeError("closed window")

    health.subscribe(bad)
    try:
        health.report("voice", False, "x")
    finally:
        health.unsubscribe(bad)
    assert health.summary() == "voice: x"


def test_known_components_are_the_ones_in_the_brief():
    assert health.KNOWN == ("voice", "tts", "telegram", "ollama", "groq", "scheduler", "indexer")
