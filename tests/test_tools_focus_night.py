"""Focus mode (tools/focus.py) and the night filter (tools/night.py).

No real window is minimised or closed (the win32 calls and the window list are replaced), no real job is
scheduled, and the night overlay is a real QWidget on Qt's offscreen platform.
"""
from __future__ import annotations

import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from light_common import ctx, phone_ctx, probe, qapp, run_in_thread  # noqa: E402,F401
from test_tools_common import no_real_os, tree  # noqa: E402,F401  (fixtures)

import bus  # noqa: E402
import tools  # noqa: E402
import tools.focus as focus  # noqa: E402
import tools.night as night  # noqa: E402

tools.load_all()
REAL_MINIMISE, REAL_ASK_CLOSE = focus._minimise, focus._ask_close       # before any test replaces them


def call(_tool: str, **kw):
    return tools.get(_tool).fn(**kw)


# ================================================================== focus mode

OWN_PID = 4000
WINDOWS = [                                    # (hwnd, pid, title)
    (101, 11, "WhatsApp"), (102, 12, "Spotify Premium"), (103, 13, "Document1 - Word"), (104, 14, "Settings"),
    (105, OWN_PID, "Zynx chat"), (106, 16, "File Explorer"), (107, 17, "Telegram"), (108, 18, "Steam"),
    (109, 19, "Discord | #general"),
]
STEMS = {11: "WhatsApp.Root", 12: "Spotify", 13: "WINWORD", 14: "SystemSettings", OWN_PID: "python",
         16: "explorer", 17: "Telegram", 18: "steamwebhelper", 19: "Discord"}


class FakeTts:
    def __init__(self):
        self.calls = []

    def set_quiet(self, quiet):
        self.calls.append(bool(quiet))


class FakeScheduler:
    def __init__(self):
        self.scheduled, self.cancelled, self.n = [], [], 0

    def schedule_once(self, run_at, text, kind="reminder"):
        self.n += 1
        jid = f"rem-test{self.n:02d}"
        self.scheduled.append((jid, run_at, text, kind))
        return jid

    def cancel_job(self, job_id):
        self.cancelled.append(job_id)
        return True


@pytest.fixture
def env(tree, monkeypatch):
    e = type("E", (), {})()
    e.tts, e.sched = FakeTts(), FakeScheduler()
    e.minimised, e.closed = [], []
    tree.cfg["focus"] = {"default_minutes": 30, "break_minutes": 10,
                         "distracting_apps": ["whatsapp", "spotify", "discord", "steam", "telegram"]}
    monkeypatch.setattr(focus, "_tts", lambda: e.tts)
    monkeypatch.setattr(focus, "_scheduler", lambda: e.sched)
    monkeypatch.setattr(focus, "_app_windows", lambda: list(WINDOWS))
    monkeypatch.setattr(focus, "_process_stem", lambda pid: STEMS.get(pid, ""))
    monkeypatch.setattr(focus, "_own_pids", lambda: {OWN_PID})
    monkeypatch.setattr(focus, "_minimise", lambda h: e.minimised.append(h))
    monkeypatch.setattr(focus, "_ask_close", lambda h: e.closed.append(h))
    monkeypatch.setattr(bus, "_notifiers", [])
    monkeypatch.setattr(focus, "_notifier_registered", False)
    focus._state.update(until=None, job=None, quiet=False)
    yield e
    focus._state.update(until=None, job=None, quiet=False)


def test_focus_tool_tiers_and_flags():
    s = tools.get("focus_start")
    assert s.tier.value == "safe" and s.group == "focus" and s.private is False and s.outbound is False
    assert s.mutates_files is False and s.remote_blocked is False
    assert list(s.schema["function"]["parameters"]["properties"]) == ["minutes"]                 # no close_distractions flag
    c = tools.get("focus_close_distractions")
    assert c.tier.value == "confirm" and c.group == "focus" and c.remote_blocked is True
    assert c.schema["function"]["parameters"]["properties"] == {}
    for n in ("focus_stop", "focus_status"):
        assert tools.get(n).tier.value == "safe" and tools.get(n).group == "focus"


def test_focus_start_quiets_minimises_listed_apps_and_schedules_the_break(env):
    before = datetime.now()
    r = call("focus_start", minutes=50)
    assert r.ok and r.cloud_view.startswith("Focus mode on for 50 minutes.")
    assert env.tts.calls == [True]
    assert sorted(env.minimised) == [101, 102, 107, 108, 109]                    # WhatsApp, Spotify, Telegram, Steam, Discord
    assert 103 not in env.minimised and 104 not in env.minimised                 # Word and Settings are not on the list
    assert 105 not in env.minimised and 106 not in env.minimised                 # our own window; Explorer never
    assert env.closed == []                                                      # nothing is ever closed by focus_start
    (jid, run_at, text, kind), = env.sched.scheduled
    assert text == "Focus time is over. Take a break." and kind == "reminder"
    assert timedelta(minutes=49, seconds=50) < run_at - before < timedelta(minutes=50, seconds=10)
    assert "whatsapp" in r.cloud_view and "spotify" in r.cloud_view
    assert focus._state["job"] == jid


def test_focus_start_with_nothing_to_minimise(env, monkeypatch):
    monkeypatch.setattr(focus, "_app_windows", lambda: [])
    r = call("focus_start", minutes=25)
    assert r.ok and "Minimised" not in r.cloud_view and env.minimised == [] and env.tts.calls == [True]


def test_minutes_default_and_limits(env, tree):
    assert call("focus_start", minutes=0).cloud_view.startswith("Focus mode on for 30 minutes.")        # config default
    assert call("focus_start", minutes=-4).cloud_view.startswith("Focus mode on for 30 minutes.")
    assert call("focus_start", minutes=99999).cloud_view.startswith("Focus mode on for 240 minutes.")
    assert call("focus_start", minutes=1).cloud_view.startswith("Focus mode on for 1 minute.")


def test_restarting_replaces_the_old_session_and_cancels_its_job(env):
    call("focus_start", minutes=20)
    first = focus._state["job"]
    call("focus_start", minutes=40)
    assert env.sched.cancelled == [first] and focus._state["job"] != first and len(env.sched.scheduled) == 2


def test_focus_stop_cancels_the_job_and_unquiets(env):
    call("focus_start", minutes=20)
    job = focus._state["job"]
    r = call("focus_stop")
    assert r.ok and r.cloud_view == "Focus mode is off."
    assert env.sched.cancelled == [job] and env.tts.calls == [True, False] and focus._state["until"] is None


def test_focus_stop_when_not_on_changes_nothing(env):
    r = call("focus_stop")
    assert r.ok and "wasn't on" in r.cloud_view and env.tts.calls == [] and env.sched.cancelled == []


def test_focus_status(env):
    assert call("focus_status").cloud_view == "Focus mode is off."
    call("focus_start", minutes=50)
    msg = call("focus_status").cloud_view
    assert re.fullmatch(r"Focus mode is on: about (49|50) minutes left\.", msg), msg
    call("focus_start", minutes=1)
    assert call("focus_status").cloud_view == "Focus mode is on: about 1 minute left."


def test_the_break_reminder_ends_focus_mode_and_unquiets(env):
    call("focus_start", minutes=10)
    bus.notify("Battery is low")                                   # some other notification: focus carries on
    assert focus._state["until"] is not None and env.tts.calls == [True]
    bus.notify("Reminder: Focus time is over. Take a break.", title="Reminder")      # what scheduler.fire_reminder sends
    assert focus._state["until"] is None and focus._state["job"] is None
    assert env.tts.calls == [True, False]
    assert env.sched.cancelled == []                               # the job already fired: nothing to cancel
    assert call("focus_status").cloud_view == "Focus mode is off."
    bus.notify("Reminder: Focus time is over. Take a break.")      # a stray repeat does not un-quiet again
    assert env.tts.calls == [True, False]


def test_only_one_notifier_is_registered_however_often_focus_starts(env):
    for _ in range(3):
        call("focus_start", minutes=5)
    assert len(bus._notifiers) == 1


def test_a_failing_scheduler_means_focus_does_not_start_half_way(env, monkeypatch):
    def broken():
        raise RuntimeError("no scheduler")

    monkeypatch.setattr(focus, "_scheduler", broken)
    r = call("focus_start", minutes=10)
    assert not r.ok and env.tts.calls == [] and env.minimised == [] and focus._state["until"] is None


def test_focus_close_distractions_only_asks_the_configured_apps_to_close(env):
    r = call("focus_close_distractions")
    assert r.ok and sorted(env.closed) == [101, 102, 107, 108, 109]
    assert "Asked" in r.cloud_view and "waiting for you to save" in r.cloud_view
    assert env.minimised == [] and env.tts.calls == [] and env.sched.scheduled == []


def test_close_distractions_with_none_open(env, monkeypatch):
    monkeypatch.setattr(focus, "_app_windows", lambda: [(103, 13, "Document1 - Word")])
    r = call("focus_close_distractions")
    assert r.ok and r.cloud_view == "None of the distracting apps are open." and env.closed == []


def test_system_and_protected_processes_are_never_touched_even_if_configured(env, tree):
    tree.cfg["focus"]["distracting_apps"] = ["explorer", "dwm", "svchost", "winlogon", "python", "sys", "x", "whatsapp"]
    assert focus.distracting_names() == ["sys", "whatsapp"]        # protected names and 1-2 letter names are dropped
    call("focus_close_distractions")                               # "sys" only matches a process called exactly "sys"
    call("focus_start", minutes=5)
    assert env.closed == [101] and env.minimised == [101]


def test_short_names_match_whole_process_names_only(env, tree, monkeypatch):
    tree.cfg["focus"]["distracting_apps"] = ["spot", "tele"]
    assert focus.distracting_names() == ["spot", "tele"]
    assert focus._matching_windows() == []                         # "spot" must not catch "spotify": 5+ letters for prefixes
    monkeypatch.setattr(focus, "_process_stem", lambda pid: "tele" if pid == 17 else "")
    assert [h for h, _n in focus._matching_windows()] == [107]


def test_empty_or_missing_config_means_nothing_is_touched(env, tree):
    tree.cfg["focus"] = {"distracting_apps": []}
    assert call("focus_start", minutes=5).ok and env.minimised == []
    del tree.cfg["focus"]
    assert call("focus_close_distractions").cloud_view == "None of the distracting apps are open."


def test_minimise_is_a_polite_wm_syscommand_and_close_is_a_posted_wm_close(monkeypatch):
    import win32con
    import win32gui

    posted = []
    monkeypatch.setattr(win32gui, "PostMessage", lambda h, m, w, l: posted.append((h, m, w, l)))
    monkeypatch.setattr(win32gui, "IsIconic", lambda h: h == 9)
    REAL_MINIMISE(5)
    REAL_MINIMISE(9)                                               # already minimised: left alone
    REAL_ASK_CLOSE(7)
    assert posted == [(5, win32con.WM_SYSCOMMAND, win32con.SC_MINIMIZE, 0), (7, win32con.WM_CLOSE, 0, 0)]


def test_focus_source_has_no_way_to_kill_a_process():
    src = Path(focus.__file__).read_text(encoding="utf-8")
    code = "\n".join(line.split("#")[0] for line in src.splitlines())
    for banned in ("terminate", "kill", "TerminateProcess", "taskkill", "subprocess", "os.system", "SW_HIDE"):
        assert banned not in code, banned


async def test_gate_focus_start_is_safe_and_focus_close_is_confirm(tree, env):
    res, card = await probe("focus_start", {"minutes": 15}, ctx("voice"))
    assert card is None and res.ok and env.closed == []
    res, card = await probe("focus_start", {"minutes": 15}, phone_ctx())                    # fine from the phone too (Safe)
    assert card is None and res.ok and env.closed == []

    res, card = await probe("focus_close_distractions", {}, ctx("voice"), approve=False)
    assert card is not None and card["summary"] == "focus_close_distractions()"
    assert res.decision == "denied" and env.closed == []                                    # never closes without approval
    res, card = await probe("focus_close_distractions", {}, ctx("voice"), approve=True)
    assert card is not None and res.ok and sorted(env.closed) == [101, 102, 107, 108, 109]


async def test_gate_blocks_closing_apps_from_the_phone_outright(tree, env):
    res, card = await probe("focus_close_distractions", {}, phone_ctx())
    assert card is None and res.decision == "refused" and "only be done from the PC" in res.cloud_view
    assert env.closed == []


async def test_gate_rejects_the_old_close_distractions_flag_on_focus_start(tree, env):
    res, card = await probe("focus_start", {"minutes": 15, "close_distractions": True}, ctx("voice"))
    assert res.decision == "refused" and env.closed == [] and env.minimised == []


# ================================================================== night mode

@pytest.fixture
def ctl(qapp, tree):
    from PySide6.QtCore import QEvent

    night.uninstall()
    night.install(None)
    assert night._controller is not None
    yield night._controller
    night.uninstall()
    qapp.sendPostedEvents(None, QEvent.DeferredDelete)


def overlays(qapp):
    return [w for w in qapp.topLevelWidgets() if type(w).__name__ == "_Overlay" and w.isVisible()]


def test_night_tool_tiers_and_flags():
    for n in ("night_mode", "night_status"):
        s = tools.get(n)
        assert s.tier.value == "safe" and s.group == "night" and s.private is False and s.data_revealing is False
    props = tools.get("night_mode").schema["function"]["parameters"]["properties"]
    assert props["on"]["type"] == "boolean" and props["strength"]["type"] == "integer"
    p = tools.get("open_panel")
    assert p.tier.value == "safe" and p.group == "panels" and p.data_revealing is True and p.private is False


def test_headless_mode_says_so_instead_of_crashing(monkeypatch):
    from PySide6.QtGui import QGuiApplication

    night.uninstall()
    monkeypatch.setattr(QGuiApplication, "instance", staticmethod(lambda: None))
    night.install(None)
    assert night._controller is None
    for r in (call("night_mode", on=True), call("night_mode", on=False), call("night_status")):
        assert r.ok is False and "headless mode" in r.cloud_view
    assert night.is_on() is False


def test_the_tools_without_install_say_not_available(qapp):
    night.uninstall()
    assert "headless" in call("night_mode").cloud_view


def test_on_creates_one_click_through_overlay_per_screen_with_the_right_flags(qapp, ctl):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication

    assert overlays(qapp) == []                                    # zero cost while off: no window exists
    r = call("night_mode", on=True)
    assert r.ok and r.cloud_view == "Night mode is on at 22 percent."
    ovs = overlays(qapp)
    assert len(ovs) == len(QGuiApplication.screens()) >= 1
    w, screen = ovs[0], QGuiApplication.screens()[0]
    flags = w.windowFlags()
    for f in (Qt.FramelessWindowHint, Qt.WindowStaysOnTopHint, Qt.Tool, Qt.WindowTransparentForInput, Qt.WindowDoesNotAcceptFocus):
        assert flags & f, f
    for a in (Qt.WA_TranslucentBackground, Qt.WA_ShowWithoutActivating, Qt.WA_TransparentForMouseEvents):
        assert w.testAttribute(a), a
    assert w.focusPolicy() == Qt.NoFocus and w.geometry() == screen.geometry()
    assert w.isVisible() and not w.isActiveWindow()                # shown without taking focus


def test_overlay_colour_and_alpha_follow_the_config(qapp, ctl, tree):
    call("night_mode", on=True)
    c = overlays(qapp)[0]._color
    assert (c.red(), c.green(), c.blue()) == (0xff, 0x8a, 0x1f) and c.alpha() == round(255 * 22 / 100)
    tree.cfg["night"] = {"strength_pct": 35, "color": "#3366ff"}
    call("night_mode", on=True)
    c = overlays(qapp)[0]._color
    assert (c.red(), c.green(), c.blue()) == (0x33, 0x66, 0xff) and c.alpha() == round(255 * 35 / 100)
    tree.cfg["night"] = {"color": "not a colour"}
    call("night_mode", on=True)
    c = overlays(qapp)[0]._color
    assert (c.red(), c.green(), c.blue()) == (0xff, 0x8a, 0x1f)


def test_the_overlay_really_paints_a_translucent_tint(qapp, ctl):
    call("night_mode", on=True, strength=40)
    px = overlays(qapp)[0].grab().toImage().pixelColor(3, 3)
    assert abs(px.alphaF() - 0.40) < 0.03 and px.red() > px.blue()


@pytest.mark.parametrize("asked,shown", [(100, 60), (61, 60), (60, 60), (30, 30), (5, 5), (1, 5), (0, 22), (-10, 22)])
def test_strength_is_clamped_to_5_60_and_zero_means_the_default(qapp, ctl, asked, shown):
    r = call("night_mode", on=True, strength=asked)
    assert r.cloud_view == f"Night mode is on at {shown} percent."
    assert overlays(qapp)[0]._color.alpha() == round(255 * shown / 100)
    assert call("night_status").cloud_view == f"Night mode is on at {shown} percent."


def test_configured_default_strength_is_clamped_too(qapp, ctl, tree):
    tree.cfg["night"] = {"strength_pct": 90}
    assert call("night_mode", on=True).cloud_view == "Night mode is on at 60 percent."
    tree.cfg["night"] = {"strength_pct": 1}
    assert call("night_mode", on=True).cloud_view == "Night mode is on at 5 percent."


def test_off_destroys_the_overlay(qapp, ctl):
    from PySide6.QtCore import QEvent
    from shiboken6 import isValid

    call("night_mode", on=True)
    w = overlays(qapp)[0]
    r = call("night_mode", on=False)
    assert r.ok and r.cloud_view == "Night mode is off."
    assert overlays(qapp) == [] and ctl.overlays == [] and not ctl.on
    qapp.sendPostedEvents(None, QEvent.DeferredDelete)
    assert not isValid(w)                                          # the widget is deleted, not just hidden
    assert call("night_status").cloud_view == "Night mode is off."
    assert call("night_mode", on=False).ok                         # off twice is fine


def test_switching_on_again_updates_in_place_and_never_stacks_windows(qapp, ctl):
    call("night_mode", on=True, strength=20)
    first = overlays(qapp)[0]
    call("night_mode", on=True, strength=50)
    assert overlays(qapp) == [first] and first._color.alpha() == round(255 * 50 / 100)


def test_screens_changing_while_on_rebuilds_the_overlays(qapp, ctl, monkeypatch):
    from PySide6.QtGui import QGuiApplication

    call("night_mode", on=True)
    one = overlays(qapp)
    real = QGuiApplication.screens()
    monkeypatch.setattr(QGuiApplication, "screens", staticmethod(lambda: real + real))      # a second monitor appears
    call("night_mode", on=True)
    assert len(ctl.overlays) == 2 * len(real) and not any(w in ctl.overlays for w in one)


def test_a_monitor_appearing_or_leaving_while_on_re_covers_the_screens_without_polling(qapp, ctl, monkeypatch):
    from PySide6.QtGui import QGuiApplication

    call("night_mode", on=True)
    real = QGuiApplication.screens()
    monkeypatch.setattr(QGuiApplication, "screens", staticmethod(lambda: real + real))
    qapp.screenAdded.emit(real[0])                                 # Qt's own signal: no timer is running to notice it
    qapp.processEvents()
    assert len(ctl.overlays) == 2 * len(real)
    monkeypatch.setattr(QGuiApplication, "screens", staticmethod(lambda: real))
    qapp.screenRemoved.emit(real[0])
    qapp.processEvents()
    assert len(ctl.overlays) == len(real)
    call("night_mode", on=False)
    qapp.screenAdded.emit(real[0])
    qapp.processEvents()
    assert ctl.overlays == []                                      # off stays off


def test_night_mode_from_a_worker_thread_is_applied_on_the_qt_thread(qapp, ctl):
    import threading

    where = []
    real_apply = ctl.apply
    ctl.apply = lambda on, pct: (where.append(threading.current_thread() is threading.main_thread()), real_apply(on, pct))[1]
    r = run_in_thread(lambda: call("night_mode", on=True, strength=30), qapp)
    assert r.ok and where == [True] and len(overlays(qapp)) >= 1
    r = run_in_thread(lambda: call("night_mode", on=False), qapp)
    assert r.ok and overlays(qapp) == []


def test_a_stuck_main_thread_gives_a_clear_error_not_a_hang(qapp, ctl, monkeypatch):
    monkeypatch.setattr(night, "WAIT_S", 0.05)
    import threading

    out = []
    t = threading.Thread(target=lambda: out.append(call("night_mode", on=True)))
    t.start()
    t.join(2)                                                      # nobody pumps events: the wait times out
    assert out and out[0].ok is False and "couldn't reach the screen" in out[0].cloud_view
    qapp.processEvents()
    ctl.apply(False, 0)


def test_uninstall_removes_the_overlay_and_the_controller(qapp, ctl):
    call("night_mode", on=True)
    night.uninstall()
    assert overlays(qapp) == [] and night._controller is None and night.is_on() is False
    night.uninstall()                                              # twice is fine


async def test_gate_night_tools_are_safe_even_from_the_phone(tree, qapp, ctl, monkeypatch):
    monkeypatch.setattr(ctl, "submit", lambda on, pct: True)       # the gate runs tools on a thread, the event loop is not pumped here
    res, card = await probe("night_mode", {"on": True, "strength": 25}, ctx("voice"))
    assert card is None and res.ok and res.cloud_view == "Night mode is on at 25 percent."
    res, card = await probe("night_mode", {"on": False}, phone_ctx())
    assert card is None and res.ok
    res, card = await probe("night_status", {}, phone_ctx())
    assert card is None and res.ok
    res, card = await probe("night_mode", {"on": "yes"}, ctx("voice"))
    assert res.decision == "refused"
