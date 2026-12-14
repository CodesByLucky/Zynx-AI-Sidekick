"""Runtime guardrails (Agent 13): the resource guard acts on RAM and CPU, and finished local tasks reach the phone
when the owner is away. Everything is faked: psutil numbers, the clock, voice, the mascot, the router, the brain,
the safety gate and the phone. Nothing real is loaded, opened or sent."""
from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bus  # noqa: E402
import config  # noqa: E402
import guardrails  # noqa: E402
import main  # noqa: E402
import router  # noqa: E402
import safety  # noqa: E402
from bus import NullBridge, Task  # noqa: E402
from light_common import qapp  # noqa: E402,F401
from tools import ToolResult  # noqa: E402

CFG = {"resources": {"idle_ram_mb_limit": 400, "idle_cpu_pct_limit": 3, "log_interval_s": 60}, "mascot": {"fps": 10}}
OWNER = 4242


@pytest.fixture(autouse=True)
def no_running_task():
    bus.core.current_task = None
    yield
    bus.core.current_task = None
    bus.core.current_text = ""


# ====================================================================== fakes for the resource guard

class Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class Numbers:
    """Fake psutil readings: what the next sample() returns (RSS MB, CPU % of the machine)."""

    def __init__(self, rss: float = 150.0, cpu: float = 0.1) -> None:
        self.rss, self.cpu = rss, cpu

    def __call__(self) -> tuple[float, float]:
        return self.rss, self.cpu


class FakeVoice:
    """voice.py as the guard sees it. Anything that could start the voice thread or open the mic fails the test."""

    def __init__(self, loaded: bool = True) -> None:
        self._stt = NS(loaded=loaded)
        self.unloads = 0

    def unload_stt(self) -> None:
        self.unloads += 1
        self._stt.loaded = False

    def start(self, *a, **k):
        raise AssertionError("the guard must never start voice")

    def set_muted(self, *a, **k):
        raise AssertionError("the guard must never touch the microphone")

    def _get_stt(self, *a, **k):
        raise AssertionError("the guard must never create an STT engine")


class Rig:
    def __init__(self, cfg: dict | None = None, *, voice=None, mascot: bool = True, interval: float = 60.0) -> None:
        self.clock = Clock()
        self.nums = Numbers()
        self.voice = voice
        self.fps: list[float] = []
        self.guard = guardrails.ResourceGuard(
            CFG if cfg is None else cfg, interval, set_fps=self.fps.append if mascot else None,
            sample=self.nums, voice=lambda: self.voice, clock=self.clock)

    def minutes(self, n: int = 1, *, rss: float | None = None, cpu: float | None = None) -> None:
        """n log intervals pass; the guard checks after each one."""
        if rss is not None:
            self.nums.rss = rss
        if cpu is not None:
            self.nums.cpu = cpu
        for _ in range(n):
            self.clock.t += 60
            self.guard.check()


def guard_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "zynx.guardrails"]


# ====================================================================== RAM: unload speech-to-text early

def test_idle_ram_over_the_limit_unloads_stt_once_per_load_and_logs_once(caplog):
    caplog.set_level(logging.INFO, logger="zynx.guardrails")
    rig = Rig(voice=FakeVoice(loaded=True))
    rig.minutes(rss=380)
    assert rig.voice.unloads == 0 and guard_lines(caplog) == []            # under the limit: nothing
    rig.minutes(rss=450)
    assert rig.voice.unloads == 1
    rig.minutes(4, rss=450)                                                # still over, nothing left to unload
    assert rig.voice.unloads == 1
    lines = guard_lines(caplog)
    assert len(lines) == 1 and "450 MB is over the 400 MB limit: unloaded the speech-to-text model early" in lines[0]

    rig.voice._stt.loaded = True                                           # a voice command loaded it again
    rig.minutes(rss=460)
    assert rig.voice.unloads == 2 and len(guard_lines(caplog)) == 2
    rig.minutes(3, rss=300)
    lines = guard_lines(caplog)
    assert len(lines) == 3 and "back under the 400 MB limit" in lines[2]   # logged once, not every minute


def test_ram_over_the_limit_with_nothing_loaded_is_logged_once(caplog):
    caplog.set_level(logging.INFO, logger="zynx.guardrails")
    rig = Rig(voice=FakeVoice(loaded=False))
    rig.minutes(5, rss=500)
    assert rig.voice.unloads == 0
    lines = guard_lines(caplog)
    assert len(lines) == 1 and "nothing to unload" in lines[0]


def test_ram_rule_waits_while_a_task_runs_or_the_app_was_busy():
    rig = Rig(voice=FakeVoice(loaded=True))
    bus.core.current_task = object()                                      # a task is running
    rig.minutes(3, rss=900)
    assert rig.voice.unloads == 0
    bus.core.current_task = None
    rig.guard.activity.on_state("listening")                              # a wake word since the last check
    rig.guard.activity.on_state("idle")
    rig.minutes(rss=900)
    assert rig.voice.unloads == 0                                          # busy since the previous check
    rig.minutes(rss=900)
    assert rig.voice.unloads == 1                                          # a full quiet interval: act


def test_ram_rule_never_imports_voice(monkeypatch):
    monkeypatch.delitem(sys.modules, "voice", raising=False)
    guard = guardrails.ResourceGuard(CFG, 60, sample=Numbers(rss=900), clock=Clock())    # the real default lookup
    guard.check()
    assert "voice" not in sys.modules and guard.ram_over


def test_stt_loaded_prefers_a_public_probe_and_never_creates_an_engine():
    assert guardrails.stt_loaded(NS(stt_loaded=lambda: True, _stt=None))
    assert not guardrails.stt_loaded(NS(stt_loaded=lambda: False, _stt=NS(loaded=True)))
    assert guardrails.stt_loaded(NS(_stt=NS(loaded=True)))
    assert not guardrails.stt_loaded(NS(_stt=None))                       # voice imported, STT never used
    assert not guardrails.stt_loaded(NS())


# ====================================================================== CPU: mascot at 5 fps

def test_ten_idle_minutes_over_the_cpu_limit_lower_the_mascot_to_5_fps_once(caplog):
    caplog.set_level(logging.INFO, logger="zynx.guardrails")
    rig = Rig()
    rig.minutes(9, cpu=3.5)
    assert rig.fps == []                                                   # not yet a 10-minute average
    rig.minutes(cpu=3.5)
    assert rig.fps == [5.0] and rig.guard.fps_lowered
    rig.minutes(30, cpu=3.5)
    assert rig.fps == [5.0]                                                # one call per change
    lines = guard_lines(caplog)
    assert len(lines) == 1 and "averaged 3.5%" in lines[0] and "lowered to 5 fps" in lines[0]


def test_it_is_the_average_that_counts_not_one_spike():
    rig = Rig()
    rig.minutes(9, cpu=1.0)
    rig.minutes(cpu=15.0)                                                  # (9 * 1 + 15) / 10 = 2.4, under 3
    assert rig.fps == []
    rig.minutes(cpu=15.0)                                                  # (8 * 1 + 2 * 15) / 10 = 3.8
    assert rig.fps == [5.0]


def test_busy_minutes_are_left_out_of_the_idle_average():
    rig = Rig()
    bus.core.current_task = object()
    rig.minutes(20, cpu=60.0)                                              # a long task: not idle CPU
    assert rig.fps == []
    bus.core.current_task = None
    rig.minutes(10, cpu=1.0)
    assert rig.fps == []                                                   # the busy minutes were never counted
    rig.minutes(2, cpu=9.0)                                                # (8 * 1 + 2 * 9) / 10 = 2.6
    assert rig.fps == []
    rig.minutes(cpu=9.0)                                                   # (7 * 1 + 3 * 9) / 10 = 3.4
    assert rig.fps == [5.0]


def test_hysteresis_restores_only_under_half_the_limit_after_ten_fresh_minutes(caplog):
    caplog.set_level(logging.INFO, logger="zynx.guardrails")
    rig = Rig()
    rig.minutes(10, cpu=4.0)
    assert rig.fps == [5.0]
    rig.minutes(9, cpu=0.2)
    assert rig.fps == [5.0]                                                # the window restarted at the change
    rig.minutes(1, cpu=0.2)
    assert rig.fps == [5.0, 10.0]                                          # 0.2% < 1.5%: back to the configured fps
    rig.minutes(10, cpu=2.5)
    assert rig.fps == [5.0, 10.0]                                          # under the limit: no change
    rig.minutes(10, cpu=4.0)
    assert rig.fps == [5.0, 10.0, 5.0]
    rig.minutes(30, cpu=2.0)                                               # under 3% but not under 1.5%: stays low
    assert rig.fps == [5.0, 10.0, 5.0]
    lines = guard_lines(caplog)
    assert len(lines) == 3 and "back to 10 fps" in lines[1]


def test_no_mascot_or_a_slow_mascot_means_no_frame_rate_rule():
    rig = Rig(mascot=False)
    rig.minutes(30, cpu=50.0)
    assert not rig.guard.fps_lowered
    slow = Rig({**CFG, "mascot": {"fps": 5}})
    slow.minutes(30, cpu=50.0)
    assert slow.fps == []


def test_the_configured_fps_and_limits_are_used():
    rig = Rig({"resources": {"idle_ram_mb_limit": 250, "idle_cpu_pct_limit": 1}, "mascot": {"fps": 8}},
              voice=FakeVoice(loaded=True))
    rig.minutes(10, rss=260, cpu=1.2)
    assert rig.voice.unloads == 1 and rig.fps == [5.0]
    rig.minutes(10, cpu=0.4)
    assert rig.fps == [5.0, 8.0]


def test_missing_or_bad_config_never_breaks_startup(caplog):
    g = guardrails.ResourceGuard({}, 60, sample=Numbers(), clock=Clock())
    assert (g.ram_limit_mb, g.cpu_limit_pct, g.normal_fps) == (400.0, 3.0, 10.0)
    g = guardrails.ResourceGuard({"resources": None, "mascot": "big"}, 60, sample=Numbers(), clock=Clock())
    assert (g.ram_limit_mb, g.cpu_limit_pct, g.normal_fps) == (400.0, 3.0, 10.0)
    g = guardrails.ResourceGuard({"resources": {"idle_ram_mb_limit": "lots", "idle_cpu_pct_limit": None}}, 60,
                                 sample=Numbers(), clock=Clock())
    assert (g.ram_limit_mb, g.cpu_limit_pct) == (400.0, 3.0)
    assert any("is not a number" in m for m in guard_lines(caplog))


def test_the_window_follows_the_log_interval():
    assert guardrails.ResourceGuard(CFG, 60, sample=Numbers()).samples_needed == 10
    assert guardrails.ResourceGuard(CFG, 30, sample=Numbers()).samples_needed == 20
    assert guardrails.ResourceGuard(CFG, 1, sample=Numbers()).samples_needed == 120     # main never goes under 5 s


def test_activity_treats_a_stuck_busy_state_as_idle_after_five_minutes():
    clock = Clock()
    act = guardrails.Activity(clock)
    assert act.quiet()
    act.on_state("speaking")
    assert not act.quiet()
    clock.t += 60
    assert not act.quiet()                                                 # still speaking
    clock.t += guardrails.STALE_BUSY_S
    assert act.quiet()                                                     # TTS never said "idle": not busy forever
    act.on_state("sleeping")
    assert act.quiet()                                                     # sleeping, error, idle are not busy


def test_the_sampler_reports_the_machine_share(monkeypatch):
    class Proc:
        def cpu_percent(self, interval):
            return 36.0

        def memory_info(self):
            return NS(rss=300 * 2**20)

    import psutil

    monkeypatch.setattr(psutil, "Process", Proc)
    monkeypatch.setattr(psutil, "cpu_count", lambda: 12)
    assert guardrails.process_sampler()() == (300.0, 3.0)                 # 36% of one core = 3% of 12 threads


# ====================================================================== main.py wiring

def test_resource_logger_runs_the_guard_after_the_log_line_and_survives_a_failing_guard(monkeypatch, caplog):
    import resources

    order: list[str] = []
    monkeypatch.setattr(resources, "log_resources", lambda: order.append("log"))
    checked = threading.Event()

    class Guard:
        def check(self):
            order.append("check")
            checked.set()
            raise RuntimeError("boom")

    rl = main.ResourceLogger(5)
    rl.guard = Guard()
    rl.start()
    try:
        assert checked.wait(5)
        time.sleep(0.05)
        assert rl._thread.is_alive()                                       # a broken guard never stops the log
    finally:
        rl.stop()
        rl._thread.join(5)
    assert order == ["log", "check"]
    assert any("resource guard failed" in r.getMessage() for r in caplog.records)


def test_qt_caller_runs_set_fps_on_the_qt_thread_not_the_caller(qapp):  # noqa: F811
    from PySide6.QtCore import QObject

    class FakeMascot(QObject):
        def __init__(self):
            super().__init__()
            self.calls: list = []

        def set_fps(self, fps):
            self.calls.append((fps, threading.current_thread()))

    m = FakeMascot()
    call = main.qt_caller(m.set_fps)
    worker = threading.Thread(target=lambda: call(5))
    worker.start()
    worker.join(5)
    assert m.calls == []                                                   # queued, not run on the worker
    deadline = time.monotonic() + 3
    while not m.calls and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.005)
    assert m.calls == [(5.0, threading.main_thread())]


def test_make_resource_guard_wires_the_mascot_and_the_bridge(qapp, monkeypatch):  # noqa: F811
    from PySide6.QtCore import QObject

    monkeypatch.setattr(guardrails, "process_sampler", lambda: Numbers())  # no real psutil reads

    class FakeMascot(QObject):
        def __init__(self):
            super().__init__()
            self.fps: list = []

        def set_fps(self, fps):
            self.fps.append(fps)

    bridge, m = NullBridge(), FakeMascot()
    guard = main.make_resource_guard(CFG, bridge, m, 60)
    assert isinstance(guard, guardrails.ResourceGuard) and guard.samples_needed == 10
    bridge.state_changed.emit("thinking")
    assert not guard.activity.quiet()                                      # the bridge feeds the idle check
    guard._set_fps(5)
    for _ in range(50):
        qapp.processEvents()
    assert m.fps == [5.0]

    assert main.make_resource_guard(CFG, NullBridge(), None, 60)._set_fps is None   # no mascot: no fps rule
    real = bus.Bridge()                                                    # the Qt bridge the app uses
    guard = main.make_resource_guard(CFG, real, m, 60)
    worker = threading.Thread(target=lambda: real.state_changed.emit("speaking"))   # the core thread emits
    worker.start()
    worker.join(5)
    deadline = time.monotonic() + 3
    while guard.activity.quiet() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.005)
    assert not guard.activity.quiet()

    def broken(*a, **k):
        raise RuntimeError("guard cannot be built")

    monkeypatch.setattr(guardrails, "ResourceGuard", broken)
    assert main.make_resource_guard(CFG, NullBridge(), m, 60) is None      # never breaks startup


# ====================================================================== away: finished tasks reach the phone

class Phone:
    """Records bus.notify calls; the presence, pause and phone-channel switches."""

    def __init__(self, monkeypatch) -> None:
        self.sent: list[tuple[str, str, dict]] = []
        self.away = True
        self.paused = False
        self.presence_checks = 0
        monkeypatch.setattr(bus, "_notifiers", [lambda title, text, opts: self.sent.append((title, text, opts))])
        monkeypatch.setattr(bus.services, "send_text", lambda text: None, raising=False)
        monkeypatch.setattr(config, "owner_id", lambda: OWNER)
        monkeypatch.setattr(bus, "user_is_away", self._away)
        monkeypatch.setattr(safety, "is_paused", lambda: self.paused)
        monkeypatch.setattr(bus, "_bridge", NullBridge())

    def _away(self, _minutes: float) -> bool:
        self.presence_checks += 1
        return self.away

    @property
    def texts(self) -> list[str]:
        return [t for _, t, _ in self.sent]


@pytest.fixture
def phone(monkeypatch):
    return Phone(monkeypatch)


PRIVATE_TEXT = "09:00 Dentist with Dr Rao"


def use_rule(monkeypatch, *, private: bool, local: str = PRIVATE_TEXT, tool: str = "agenda") -> list:
    ran: list = []

    async def execute(name, args, ctx):
        ran.append(name)
        return ToolResult(True, "2 events today", local_view=local)

    monkeypatch.setattr(router, "route", lambda text: router.Route(kind="rule", tool=tool, args={}, private=private))
    monkeypatch.setattr(safety, "execute", execute)
    return ran


def use_brain(monkeypatch, *, private: bool, answer: str) -> None:
    async def run(task, route):
        assert route.private is private
        return answer, []

    monkeypatch.setattr(router, "route", lambda text: router.Route(kind="brain", private=private, groups=["notes"]))
    monkeypatch.setattr(main, "_brain", lambda: NS(run=run))


async def run_task(text: str, source: str = "chat") -> list:
    replies: list = []

    async def reply(t, files):
        replies.append(t)

    task = Task(text, source, sender_id=OWNER if source == "telegram" else None, reply=reply)
    await main.Core().handle(task)
    return replies


@pytest.mark.parametrize("source", ["voice", "chat", "scheduler"])
async def test_a_private_rule_result_sends_only_a_pointer_when_away(phone, monkeypatch, source):
    use_rule(monkeypatch, private=True)
    replies = await run_task("what's on today?", source)
    assert replies == [PRIVATE_TEXT]                                       # the PC still gets the full result
    assert phone.sent == [("Zynx", guardrails.PRIVATE_DONE, {"speak": False, "phone": "always"})]
    assert "Dentist" not in phone.texts[0]


async def test_a_private_brain_result_never_leaves_the_pc(phone, monkeypatch):
    use_brain(monkeypatch, private=True, answer="Your note says: the locker code is 4471")
    await run_task("what did I write in my locker note")
    assert phone.texts == [guardrails.PRIVATE_DONE]                       # neither the answer nor the question
    assert "4471" not in phone.texts[0] and "locker" not in phone.texts[0]


async def test_a_non_private_result_goes_in_full_capped_at_1500_chars(phone, monkeypatch):
    use_brain(monkeypatch, private=False, answer="Pune metro runs 6 am to 11 pm.")
    await run_task("look up Pune metro timings")
    assert phone.texts == ["Done: look up Pune metro timings\nPune metro runs 6 am to 11 pm."]

    phone.sent.clear()
    use_brain(monkeypatch, private=False, answer="word " * 1000)
    await run_task("search best python course")
    (text,) = phone.texts
    assert text.startswith("Done: search best python course\nword word") and len(text) <= 1500
    assert text.endswith("...")


async def test_nothing_goes_out_while_the_owner_is_at_the_pc(phone, monkeypatch):
    use_rule(monkeypatch, private=False, local="Volume is now 30%.", tool="set_volume")
    phone.away = False
    await run_task("volume 30")
    assert phone.sent == [] and phone.presence_checks == 1


async def test_telegram_tasks_are_never_sent_twice(phone, monkeypatch):
    use_rule(monkeypatch, private=False, local="Battery 80%, plugged in.", tool="battery_status")
    replies = await run_task("battery", "telegram")
    assert replies == ["Battery 80%, plugged in."]                         # the one phone reply
    assert phone.sent == [] and phone.presence_checks == 0


async def test_the_kill_switch_stops_every_notice(phone, monkeypatch):
    ran = use_rule(monkeypatch, private=False, local="Opened Notepad.", tool="open_app")
    phone.paused = True
    replies = await run_task("open notepad")
    assert replies == ["I'm paused. Resume from the PC."] and ran == [] and phone.sent == []

    phone.paused = False

    async def execute_then_pause(name, args, ctx):                         # /stop arrives while the task runs
        phone.paused = True
        return ToolResult(True, "Opened Notepad.")

    monkeypatch.setattr(safety, "execute", execute_then_pause)
    await run_task("open notepad")
    assert phone.sent == []


@pytest.mark.parametrize("owner, hook", [(0, "set"), (OWNER, None)])
async def test_no_phone_channel_means_nothing_happens_quietly(phone, monkeypatch, caplog, owner, hook):
    use_rule(monkeypatch, private=False, local="Opened Notepad.", tool="open_app")
    monkeypatch.setattr(config, "owner_id", lambda: owner)
    if hook is None:
        monkeypatch.setattr(bus.services, "send_text", None, raising=False)
    await run_task("open notepad")
    assert phone.sent == [] and phone.presence_checks == 0
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


async def test_a_failed_task_sends_a_failure_pointer(phone, monkeypatch):
    async def boom(name, args, ctx):
        raise RuntimeError("tool exploded with C:\\Users\\example_user\\secret.txt")

    monkeypatch.setattr(router, "route", lambda text: router.Route(kind="rule", tool="agenda", private=True))
    monkeypatch.setattr(safety, "execute", boom)
    await run_task("what's on today")
    assert phone.texts == [guardrails.PRIVATE_FAILED]


async def test_a_route_that_was_never_recorded_counts_as_private(phone):
    task = Task("read my notes", "chat")
    main.Core()._tell_phone_if_away(task, "note: the locker code is 4471", False)
    assert phone.texts == [guardrails.PRIVATE_DONE]


def test_a_broken_pause_check_fails_closed(phone, monkeypatch):
    def broken():
        raise RuntimeError("safety is broken")

    monkeypatch.setattr(safety, "is_paused", broken)
    assert guardrails.tell_phone_if_away("chat", "open notepad", "Opened.", private=False) is False
    assert phone.sent == []


def test_away_text_clips_the_request_and_never_echoes_a_private_result():
    long_request = "please   find\nevery invoice from last year and " + "x" * 80
    t = guardrails.away_text(long_request, "", private=False, error=True)
    req = t[len("Failed: "):-len(". Details are in the PC log.")]
    assert req.endswith("...") and len(req) == 63 and "\n" not in req
    assert req.startswith("please find every invoice")
    assert guardrails.away_text("lock the pc", "", private=False) == "Done: lock the pc."
    assert guardrails.away_text("", "", private=False) == "Done: your request."
    assert guardrails.away_text("note: pin 4471", "Saved.", private=True) == guardrails.PRIVATE_DONE
    assert guardrails.away_text("note: pin 4471", "secret", private=True, error=True) == guardrails.PRIVATE_FAILED
