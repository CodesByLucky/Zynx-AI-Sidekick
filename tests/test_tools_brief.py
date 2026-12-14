"""Morning brief (tools/brief.py).

Every network call is faked at ``requests.get`` (the real weather and news functions run on top of it), the
scheduler is faked, and the calendar is a throw-away zynx.db under tmp_path.
"""
from __future__ import annotations

import asyncio
import sqlite3
import sys
import threading
import time
from datetime import date, datetime
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_tools_common import no_real_os, tree  # noqa: E402,F401  (fixtures)

import audit  # noqa: E402
import bus  # noqa: E402
import safety  # noqa: E402
import scheduler  # noqa: E402
import tools  # noqa: E402
import tools.brief as brief  # noqa: E402
import tools.calendar as cal  # noqa: E402
import tools.weather_news as wn  # noqa: E402

TODAY = date(2026, 10, 27)
NOW = datetime(2026, 10, 27, 8, 0)
OWNER = 4242

GEO = {"results": [{"name": "Pune", "latitude": 18.52, "longitude": 73.85}]}
FORECAST = {
    "current": {"temperature_2m": 24.4, "apparent_temperature": 25.1, "relative_humidity_2m": 60,
                "weather_code": 0, "wind_speed_10m": 9.6},
    "daily": {"temperature_2m_max": [30.2], "temperature_2m_min": [18.1], "precipitation_probability_max": [10]},
}
HEADLINES = [
    ("Monsoon leaves Pune two weeks early - The Hindu", "The Hindu"),
    ("Metro line 3 opens to the public on Friday - Pune Mirror", "Pune Mirror"),
    ("India beat Australia in the second Test - ESPNcricinfo", "ESPNcricinfo"),
    ("Fourth story that must not appear - Some Paper", "Some Paper"),
    ("Fifth story that must not appear - Other Paper", "Other Paper"),
]


def rss(items) -> bytes:
    body = "".join(f'<item><title>{t}</title><link>https://example.com/{i}</link>'
                   f'<source url="https://example.com">{s}</source></item>' for i, (t, s) in enumerate(items))
    return (f'<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>Top stories</title>'
            f"{body}</channel></rss>").encode("utf-8")


class Resp:
    def __init__(self, data=None, content: bytes = b""):
        self._data, self.content = data, content

    def raise_for_status(self) -> None:
        pass

    def json(self):
        return self._data


class FakeNet:
    """Stands in for requests.get: weather (geocode + forecast) and the news RSS feed."""

    def __init__(self) -> None:
        self.mode = "ok"                     # ok | offline | slow
        self.headlines = list(HEADLINES)
        self.calls: list[str] = []
        self.release = threading.Event()

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append(url)
        if self.mode == "offline":
            raise requests.ConnectionError("no network in tests")
        if self.mode == "slow":
            self.release.wait(5)
            raise requests.Timeout("too slow")          # nothing is cached after a slow test
        if url == wn.GEOCODE_URL:
            return Resp(GEO)
        if url == wn.FORECAST_URL:
            return Resp(FORECAST)
        if url.startswith("https://news.google.com/"):
            return Resp(content=rss(self.headlines))
        raise AssertionError(f"unexpected URL in a test: {url}")


@pytest.fixture
def net(monkeypatch):
    fake = FakeNet()
    wn._cache.clear()
    monkeypatch.setattr(wn.requests, "get", fake.get)
    yield fake
    fake.release.set()
    wn._cache.clear()


class FakeScheduler:
    def __init__(self) -> None:
        self.running = True
        self.broken = False
        self.jobs = [
            {"id": "rem-1", "name": "Call the bank", "next_run": datetime(2026, 10, 27, 18, 0), "recurring": False},
            {"id": "alm-1", "name": "Alarm (weekdays 07:00)", "next_run": datetime(2026, 10, 28, 7, 0), "recurring": True},
            {"id": "rem-0", "name": "Already gone", "next_run": datetime(2026, 10, 27, 7, 30), "recurring": False},
            {"id": "tmr-1", "name": "Paused one", "next_run": None, "recurring": False},
        ]

    def list_jobs(self):
        if self.broken:
            raise RuntimeError("job store unreadable")
        return list(self.jobs)


@pytest.fixture
def sched(monkeypatch):
    fake = FakeScheduler()
    monkeypatch.setattr(scheduler, "is_running", lambda: fake.running)
    monkeypatch.setattr(scheduler, "list_jobs", fake.list_jobs)

    def never(*a, **k):
        raise AssertionError("the brief must never start the scheduler")

    monkeypatch.setattr(scheduler, "start", never)
    return fake


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    monkeypatch.setattr(cal, "_today", lambda: TODAY)
    monkeypatch.setattr(brief, "_now", lambda: NOW)


def run() -> tools.ToolResult:
    return tools.get("morning_brief").fn()


def add_day(tree) -> None:
    cal.add_event("Dentist", "2026-10-27T15:30", "2026-10-27T16:30")
    cal.add_event("Pay rent", "2026-10-27", all_day=True)
    cal.add_event("Tomorrow thing", "2026-10-28T09:00")


# ------------------------------------------------------------------ registration

def test_registered_exactly_as_the_catalog_says():
    spec = tools.get("morning_brief")
    assert spec is not None and spec.tier == tools.Tier.SAFE and spec.group == "brief"
    assert spec.private and spec.taints
    assert not (spec.outbound or spec.mutates_files or spec.data_revealing or spec.remote_blocked or spec.path_args)
    params = spec.schema["function"]["parameters"]
    assert params["properties"] == {} and params["required"] == []


def test_the_module_never_imports_a_process_secret_or_gate_api():
    import re

    src = Path(brief.__file__).read_text(encoding="utf-8")
    bad = re.compile(r"^\s*(?:import|from)\s+(?:subprocess|keyring|secrets_store|safety|brain|router)\b", re.M)
    assert bad.findall(src) == []
    assert "print(" not in src


# ------------------------------------------------------------------ the whole brief

def test_full_brief_is_one_short_speakable_paragraph(tree, net, sched):
    add_day(tree)
    r = run()
    assert r.ok
    text = r.local_view
    assert "\n" not in text and text.startswith("Good morning. ")
    assert "Pune: 24C, clear sky, today 18 to 30C, 10% chance of rain." in text
    for noise in ("feels like", "humidity", "wind"):
        assert noise not in text
    assert "Today: all day Pay rent, 3:30 PM Dentist." in text and "Tomorrow thing" not in text
    assert "Reminders: 6:00 PM Call the bank." in text
    assert "Alarm" not in text and "Already gone" not in text and "Paused one" not in text
    assert ("Headlines: Monsoon leaves Pune two weeks early; Metro line 3 opens to the public on Friday; "
            "India beat Australia in the second Test.") in text
    assert "The Hindu" not in text and "Fourth story" not in text
    assert len(text) < 500


def test_cloud_view_is_counts_only(tree, net, sched):
    add_day(tree)
    r = run()
    assert r.cloud_view == "Morning brief ready: weather ok, 2 events today, 1 reminder left today, 3 headlines."
    for secret in ("Dentist", "Pay rent", "bank", "Monsoon", "Metro", "Pune"):
        assert secret not in r.cloud_view
    assert r.for_backend(cloud=True) == r.cloud_view


def test_empty_day_is_said_plainly(tree, net, sched):
    sched.jobs = []
    r = run()
    assert "Nothing on your calendar today." in r.local_view and "No reminders left today." in r.local_view
    assert "0 events today, 0 reminders left today" in r.cloud_view


def test_long_lists_are_capped_and_long_headlines_trimmed(tree, net, sched):
    for h in range(7):
        cal.add_event(f"Meeting {h}", f"2026-10-27T{9 + h:02d}:00")
    sched.jobs = [{"id": f"rem-{i}", "name": f"Thing {i}", "next_run": datetime(2026, 10, 27, 12 + i, 0),
                   "recurring": False} for i in range(5)]
    long_title = "Very long headline " + "word " * 60
    net.headlines = [(long_title + "- Paper", "Paper")]
    r = run()
    assert "Meeting 4, and 2 more." in r.local_view and "Meeting 5" not in r.local_view
    assert "Thing 2, and 2 more." in r.local_view and "Thing 3" not in r.local_view
    head = r.local_view.split("Headlines: ", 1)[1]
    assert head.endswith("....") or head.endswith("...")
    assert len(head) <= brief.HEADLINE_CHARS + 5
    assert "7 events today, 5 reminders left today, 1 headline." in r.cloud_view


def test_spoken_parts_splits_the_brief_into_short_sentences(tree, net, sched):
    add_day(tree)
    parts = brief.spoken_parts(run().local_view)
    assert parts[0] == "Good morning." and parts[1].startswith("Pune: 24C")
    assert parts[2] == "Today: all day Pay rent, 3:30 PM Dentist." and parts[-1].startswith("Headlines: ")
    assert all(len(p) <= 203 for p in parts)
    long = "Words " + "word " * 80
    assert brief.spoken_parts("A. " + long) == ["A.", brief._trim(long, 200)]
    assert len(brief.spoken_parts("A. " + long)[1]) <= 203


@pytest.mark.parametrize("hour,greeting", [(6, "Good morning."), (13, "Good afternoon."), (21, "Good evening.")])
def test_greeting_follows_the_clock(hour, greeting):
    local, _ = brief.compose(NOW.replace(hour=hour), "Sunny.", [], [], [])
    assert local.startswith(greeting)


# ------------------------------------------------------------------ each part degrades on its own

def test_offline_still_gives_the_calendar_and_reminders(tree, net, sched):
    add_day(tree)
    net.mode = "offline"
    r = run()
    assert r.ok
    assert "Weather unavailable." in r.local_view and "Headlines unavailable." in r.local_view
    assert "3:30 PM Dentist" in r.local_view and "6:00 PM Call the bank" in r.local_view
    assert r.cloud_view == ("Morning brief ready: weather unavailable, 2 events today, 1 reminder left today, "
                            "headlines unavailable.")


def test_a_slow_network_is_cut_off_by_the_time_budget(tree, net, sched, monkeypatch):
    add_day(tree)
    net.mode = "slow"
    monkeypatch.setattr(brief, "BUDGET_S", 0.6)
    t0 = time.monotonic()
    r = run()
    took = time.monotonic() - t0
    assert took < 2.0, f"the brief waited {took:.1f} s for a hung network"
    assert "Weather unavailable." in r.local_view and "Headlines unavailable." in r.local_view
    assert "Today: all day Pay rent, 3:30 PM Dentist." in r.local_view


def test_config_budget_is_used_and_clamped(tree, monkeypatch):
    tree.cfg["brief"] = {"budget_s": 0.01, "headlines": 99}
    assert brief._settings() == (0.5, 5)
    tree.cfg["brief"] = {"budget_s": "nonsense"}
    assert brief._settings() == (brief.BUDGET_S, brief.HEADLINES)


def test_parts_run_in_parallel(monkeypatch):
    def slow(value):
        def f(*a):
            time.sleep(0.4)
            return value
        return f

    monkeypatch.setattr(brief, "weather_part", slow("Sunny."))
    monkeypatch.setattr(brief, "agenda_part", slow(["9:00 AM Standup"]))
    monkeypatch.setattr(brief, "reminders_part", slow([]))
    monkeypatch.setattr(brief, "news_part", slow(["One"]))
    t0 = time.monotonic()
    ok, local, _ = brief.build(NOW)
    assert ok and time.monotonic() - t0 < 1.0
    assert "Sunny." in local and "9:00 AM Standup" in local and "Headlines: One." in local


def test_scheduler_not_running_says_unavailable_and_is_not_started(tree, net, sched):
    sched.running = False
    r = run()
    assert r.ok and "Reminders unavailable." in r.local_view and "reminders unavailable" in r.cloud_view


def test_broken_scheduler_or_calendar_does_not_sink_the_rest(tree, net, sched, monkeypatch):
    add_day(tree)
    sched.broken = True

    def broken_db(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(cal, "_events_between", broken_db)
    r = run()
    assert r.ok
    assert "Calendar unavailable." in r.local_view and "Reminders unavailable." in r.local_view
    assert "Pune: 24C" in r.local_view and "Headlines: Monsoon" in r.local_view


def test_everything_unavailable_is_an_honest_failure(monkeypatch):
    def boom(*a):
        raise OSError("down")

    for name in ("weather_part", "agenda_part", "reminders_part", "news_part"):
        monkeypatch.setattr(brief, name, boom)
    r = run()
    assert not r.ok and "couldn't put the brief together" in r.cloud_view


def test_unknown_city_or_no_headlines_is_handled(tree, net, sched, monkeypatch):
    monkeypatch.setattr(wn, "_get_json", lambda url, params: {"results": []} if url == wn.GEOCODE_URL else FORECAST)
    net.headlines = []
    r = run()
    assert "Weather unavailable." in r.local_view
    assert "Headlines" not in r.local_view and "0 headlines" in r.cloud_view


# ------------------------------------------------------------------ through the real safety gate

async def test_runs_through_the_real_gate_taints_the_task_and_is_audited(tree, net, sched):
    add_day(tree)
    ctx = bus.TaskContext(source="voice")
    r = await safety.execute("morning_brief", {}, ctx)
    assert r.ok and r.decision == "ran" and "Dentist" in r.local_view
    assert ctx.tainted, "headlines are web text: the task must be tainted"
    last = audit.tail(1)[0]
    assert last["tool"] == "morning_brief" and last["tier"] == "safe" and last["decision"] == "ran"
    assert "Dentist" not in last["result_summary"]                  # the audit line holds the cloud view only


async def test_from_the_phone_it_runs_for_the_owner_only(tree, net, sched):
    r = await safety.execute("morning_brief", {}, bus.TaskContext(source="telegram", sender_id=OWNER))
    assert r.ok and r.decision == "ran" and safety.pending_approvals() == []
    stranger = await safety.execute("morning_brief", {}, bus.TaskContext(source="telegram", sender_id=999))
    assert stranger.decision == "refused" and stranger.local_view is None


async def test_extra_arguments_are_refused(tree):
    r = await safety.execute("morning_brief", {"city": "Mumbai"}, bus.TaskContext(source="chat"))
    assert r.decision == "refused"


def test_paused_bot_runs_nothing(tree, net, sched):
    safety.set_paused(True, "test")
    r = asyncio.run(safety.execute("morning_brief", {}, bus.TaskContext(source="scheduler")))
    assert r.decision == "paused" and net.calls == []


async def test_the_core_speaks_the_brief_in_full_sentence_by_sentence(tree, net, sched, monkeypatch):
    import main

    add_day(tree)
    bridge = bus.NullBridge()
    said = []
    bridge.say.connect(said.append)
    monkeypatch.setattr(bus, "_bridge", bridge)
    got = {}

    async def reply(t, files):
        got["text"] = t

    task = bus.Task("give me my morning brief", "chat", reply=reply)
    await main.Core().handle(task)
    assert said == brief.spoken_parts(got["text"]) and len(said) > 2    # queued sentence by sentence, not one blob
    assert said[0] == "Good morning." and all(len(p) <= 200 for p in said)
