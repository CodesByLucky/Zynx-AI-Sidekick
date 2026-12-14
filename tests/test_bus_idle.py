"""bus.user_idle_seconds / user_is_away across the 32-bit tick counter (docs/REVIEW.md H3).

GetTickCount is an unsigned 32-bit millisecond counter: it passes 2**31 after 24.9 days of uptime and wraps to 0
after 49.7 days. The old code read it as a signed int, so "away" was never true in the second half of every cycle.
The two OS reads are replaced here, so nothing depends on how long this PC has been up.
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bus  # noqa: E402

MS = 1000
FIVE_MIN = 300 * MS


def ticks(monkeypatch, now: int, last):
    """Pretend GetTickCount returns `now` and GetLastInputInfo reports `last` (None = the call failed)."""
    monkeypatch.setattr(bus, "_tick_count", lambda: now & 0xFFFFFFFF)
    monkeypatch.setattr(bus, "_last_input_tick", lambda: last)


def test_normal_uptime(monkeypatch):
    ticks(monkeypatch, 10_000_000, 10_000_000 - FIVE_MIN)
    assert bus.user_idle_seconds() == 300.0


def test_past_2_to_the_31_ticks_the_old_signed_read_gave_zero(monkeypatch):
    """The review's probe: 2**31 + 1000 ticks, last input five minutes ago -> 300 s (the old code said 0.0)."""
    now = 2 ** 31 + 1000
    ticks(monkeypatch, now, now - FIVE_MIN)
    assert bus.user_idle_seconds() == 300.0
    assert bus.user_is_away(5) is True
    assert bus.user_is_away(5.1) is False


def test_the_counter_wraps_at_2_to_the_32(monkeypatch):
    """Tick count 2**32 + 5 is 5 after the wrap; the last input was 300 s before the wrap."""
    last = 2 ** 32 - (FIVE_MIN - 5)
    ticks(monkeypatch, 2 ** 32 + 5, last)
    assert bus.user_idle_seconds() == 300.0
    ticks(monkeypatch, 5, last)                              # the same thing as the OS reports it
    assert bus.user_idle_seconds() == 300.0


def test_input_just_after_the_wrap(monkeypatch):
    ticks(monkeypatch, 2 ** 32 + 2500, 2 ** 32 + 500)
    assert bus.user_idle_seconds() == 2.0


def test_user_is_away_after_six_seconds_with_a_tiny_threshold(monkeypatch):
    """The roadmap check: user_is_away(0.1) is true after 6 s without input, false right after input."""
    now = 2 ** 31 + 123_456
    ticks(monkeypatch, now, now - 6 * MS)
    assert bus.user_is_away(0.1) is True                     # 0.1 minutes = 6 s
    ticks(monkeypatch, now, now - 5 * MS)
    assert bus.user_is_away(0.1) is False


def test_input_a_few_ms_in_the_future_is_just_now_not_49_days_ago(monkeypatch):
    """The two reads are not atomic: dwTime can be a hair newer than the tick we read."""
    ticks(monkeypatch, 1_000_000, 1_000_000 + 15)
    assert bus.user_idle_seconds() == 0.0
    ticks(monkeypatch, 5, 2 ** 32 - 10)                      # ... also across the wrap: 15 ms ago, not 49.7 days
    assert bus.user_idle_seconds() == 0.015
    ticks(monkeypatch, 2 ** 32 - 10, 5)                      # 15 ms in the future across the wrap
    assert bus.user_idle_seconds() == 0.0


def test_a_long_idle_stretch_is_still_reported(monkeypatch):
    forty_days = 40 * 24 * 3600 * MS                          # more than 2**31 ms, less than 2**32 ms
    ticks(monkeypatch, 2 ** 32 - 1000, 2 ** 32 - 1000 - forty_days)
    assert bus.user_idle_seconds() == forty_days / 1000


def test_a_failed_get_last_input_info_means_not_away(monkeypatch):
    ticks(monkeypatch, 123456, None)
    assert bus.user_idle_seconds() == 0.0
    assert bus.user_is_away(0.1) is False


def test_a_failing_tick_call_means_not_away(monkeypatch):
    monkeypatch.setattr(bus, "_last_input_tick", lambda: 100)

    def boom():
        raise OSError("no kernel32")

    monkeypatch.setattr(bus, "_tick_count", boom)
    assert bus.user_idle_seconds() == 0.0


def test_the_tick_count_is_always_an_unsigned_32_bit_number(monkeypatch):
    """Even if the OS (or a signed restype) hands back something wider or negative, _tick_count is in [0, 2**32)."""
    fn = {"value": 2 ** 32 + 7}
    k = SimpleNamespace(GetTickCount=lambda: fn["value"])
    monkeypatch.setattr(bus, "_kernel32", lambda: k)
    assert bus._tick_count() == 7
    fn["value"] = -1000                                       # what a signed c_long gives after 24.9 days
    assert bus._tick_count() == 2 ** 32 - 1000


def test_the_real_dll_handles_are_unsigned_and_private():
    if sys.platform != "win32":
        pytest.skip("Windows only")
    k = bus._kernel32()
    assert k.GetTickCount.restype is ctypes.c_uint32
    assert k is not ctypes.windll.kernel32                   # not the process-wide shared handle
    now = bus._tick_count()
    assert 0 <= now <= 0xFFFFFFFF
    last = bus._last_input_tick()
    assert last is None or 0 <= last <= 0xFFFFFFFF
    idle = bus.user_idle_seconds()                            # a read-only call; whatever the keyboard did lately
    assert idle >= 0.0


def test_cancel_current_on_a_closed_loop_does_not_raise():
    """The kill switch must finish (pause, tell the UI) even if /stop arrives while the core loop is shutting down."""
    import asyncio

    loop = asyncio.new_event_loop()
    loop.close()
    old = bus.core.loop
    bus.core.loop = loop
    try:
        bus.cancel_current()                   # used to raise RuntimeError('Event loop is closed')
    finally:
        bus.core.loop = old
