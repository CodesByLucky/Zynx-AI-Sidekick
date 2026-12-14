"""Tests for mascot.py. Qt runs offscreen (tests/conftest.py); safety, voice and tts are faked."""
from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QSize, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

import bus  # noqa: E402
import config  # noqa: E402
import mascot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = 'send_file_to_phone(path="C:\\Users\\example_user\\Documents\\project.zip", size=31.2 MB)'


# Created at import time on purpose: pytest imports every test module before running any test, so this
# QApplication exists before test_contracts.py asks for "a" Qt application (a bare QCoreApplication would
# make every widget test here impossible for the rest of the process).
_APP = QApplication.instance() or QApplication([])


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        pytest.skip("a QCoreApplication from another test module owns the process")
    return app


class FakeSafety:
    def __init__(self):
        self.resolved, self.cleared = [], []
        self.resolve_result, self.resolve_raises, self.clear_result = True, None, True

    def resolve_approval(self, approval_id, approved, via, sender_id=None):
        if self.resolve_raises:
            raise self.resolve_raises
        self.resolved.append((approval_id, approved, via))
        return self.resolve_result

    def clear_paused(self, via):
        self.cleared.append(via)
        return self.clear_result


class FakeVoice:
    def __init__(self):
        self.muted = []

    def set_muted(self, m):
        self.muted.append(m)


class FakeTts:
    def __init__(self):
        self.stops, self.quiet = 0, []

    def stop_speaking(self):
        self.stops += 1

    def set_quiet(self, q):
        self.quiet.append(q)


class Env:
    def __init__(self, tmp_path, monkeypatch):
        self.tmp, self.mp = tmp_path, monkeypatch
        self.safety, self.voice, self.tts = FakeSafety(), FakeVoice(), FakeTts()
        monkeypatch.setattr(mascot, "POS_FILE", tmp_path / "mascot_pos.json")
        monkeypatch.setattr(mascot, "_safety", lambda: self.safety)
        monkeypatch.setattr(mascot, "_voice", lambda: self.voice)
        monkeypatch.setattr(mascot, "_tts", lambda: self.tts)
        self.windows = []

    def window(self, bridge=None, cfg=None, show=True, **kw):
        bridge = bridge if bridge is not None else bus.NullBridge()
        cfg = cfg or {"mascot": {"x": 200, "y": 150, "fps": 10}}
        kw.setdefault("fullscreen_probe", lambda: False)
        w = mascot.MascotWindow(bridge, cfg, **kw)
        self.windows.append(w)
        if show:
            w.show()
        return w


@pytest.fixture()
def env(qapp, tmp_path, monkeypatch):
    e = Env(tmp_path, monkeypatch)
    yield e
    for w in e.windows:
        w.shutdown()
        w.deleteLater()
    QTest.qWait(10)


def send_mouse(w: QWidget, kind: str, gx: int, gy: int) -> None:
    typ = {"press": QEvent.MouseButtonPress, "move": QEvent.MouseMove, "release": QEvent.MouseButtonRelease}[kind]
    button = Qt.NoButton if kind == "move" else Qt.LeftButton
    buttons = Qt.NoButton if kind == "release" else Qt.LeftButton
    ev = QMouseEvent(typ, QPointF(gx - w.x(), gy - w.y()), QPointF(gx, gy), button, buttons, Qt.NoModifier)
    QApplication.sendEvent(w, ev)


def collect(signal) -> list:
    out: list = []
    signal.connect(lambda *a: out.append(a if len(a) != 1 else a[0]))
    return out


# ====================================================================== window flags / assets

def test_window_is_frameless_translucent_always_on_top_tool(env):
    w = env.window()
    f = w.windowFlags()
    assert f & Qt.FramelessWindowHint and f & Qt.WindowStaysOnTopHint and f & Qt.Tool
    assert w.testAttribute(Qt.WA_TranslucentBackground)
    assert (w.width(), w.height()) == (128, 128)


def test_every_bus_state_resolves_to_a_gif_or_the_idle_fallback():
    for s in bus.STATES:
        p = mascot.gif_for_state(s)
        assert p is not None and p.exists() and p.suffix == ".gif", s
    assert mascot.gif_for_state("needs_approval").name == "approval.gif"
    assert mascot.gif_for_state("remote_task").name == "remote.gif"
    assert mascot.gif_for_state("idle").name == "idle.gif"
    gifs = {p.stem for p in config.MASCOT_DIR.glob("*.gif")}
    assert {"idle", "listening", "thinking", "working", "speaking", "approval", "remote", "error", "sleeping"} <= gifs


def test_missing_art_falls_back_to_idle_then_to_a_plain_blob(env, tmp_path):
    only_idle = tmp_path / "art"
    only_idle.mkdir()
    (only_idle / "idle.gif").write_bytes((config.MASCOT_DIR / "idle.gif").read_bytes())
    for s in bus.STATES:
        assert mascot.gif_for_state(s, only_idle) == only_idle / "idle.gif"
    w = env.window(movies_dir=only_idle)
    w.on_state("speaking")                                     # no speaking.gif: shows the idle movie
    assert w._movie is w._movie_for("idle") and w.is_animating()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert mascot.gif_for_state("idle", empty) is None
    w2 = env.window(movies_dir=empty)
    for s in bus.STATES:
        w2.on_state(s)                                         # nothing to animate, nothing crashes
    w2.grab()
    assert not w2.is_animating()


def test_generated_gifs_are_small_and_transparent():
    from PIL import Image

    still = {mascot.STATE_FILES.get(s, s) for s in mascot.STATIC_STATES}   # one frame is enough there
    for p in config.MASCOT_DIR.glob("*.gif"):
        assert p.stat().st_size < 40 * 1024, p.name
        with Image.open(p) as im:
            assert im.size == (128, 128) and im.n_frames >= (1 if p.stem in still else 2)
            assert im.convert("RGBA").getpixel((0, 0))[3] == 0     # transparent corner
            assert min(im.info.get("duration", 100), 1000) >= 90   # <= ~10 fps


# ====================================================================== click vs drag

def test_tracker_four_px_is_a_click_five_px_is_a_drag():
    t = mascot.ClickDragTracker()
    t.press(QPoint(100, 100), QPoint(50, 60))
    assert t.move(QPoint(104, 100)) is None and t.release() == "click"
    t.press(QPoint(100, 100), QPoint(50, 60))
    assert t.move(QPoint(105, 100)) == QPoint(55, 60) and t.release() == "drag"
    t.press(QPoint(100, 100), QPoint(50, 60))
    assert t.move(QPoint(103, 104)) is not None and t.release() == "drag"      # 3-4-5 triangle
    t.press(QPoint(100, 100), QPoint(50, 60))
    assert t.move(QPoint(103, 103)) is None and t.release() == "click"         # 4.2 px
    assert t.release() == "none"


def test_tracker_once_dragging_it_stays_a_drag_even_if_cursor_returns():
    t = mascot.ClickDragTracker()
    t.press(QPoint(0, 0), QPoint(0, 0))
    t.move(QPoint(20, 0))
    assert t.move(QPoint(1, 0)) == QPoint(1, 0) and t.release() == "drag"


def test_window_click_under_5px_opens_the_chat_box_and_does_not_move(env):
    w = env.window()
    start = w.pos()
    gx, gy = w.x() + 60, w.y() + 60
    send_mouse(w, "press", gx, gy)
    send_mouse(w, "move", gx + 4, gy)
    assert w.pos() == start                                    # < 5 px: nothing moves yet
    send_mouse(w, "release", gx + 4, gy)
    assert w.chat.isVisible() and w.pos() == start
    assert not mascot.POS_FILE.exists()                        # a click does not save a position
    # clicking again toggles it closed
    send_mouse(w, "press", gx, gy)
    send_mouse(w, "release", gx, gy)
    assert not w.chat.isVisible()


def test_window_drag_5px_or_more_moves_and_saves_position_and_does_not_open_chat(env):
    w = env.window()
    start = w.pos()
    gx, gy = w.x() + 60, w.y() + 60
    send_mouse(w, "press", gx, gy)
    send_mouse(w, "move", gx + 5, gy)
    assert w.pos() == start + QPoint(5, 0)
    send_mouse(w, "move", gx + 40, gy + 25)
    assert w.pos() == start + QPoint(40, 25)                   # cursor offset is preserved while dragging
    send_mouse(w, "release", gx + 40, gy + 25)
    assert not w.chat.isVisible()
    assert mascot.load_position() == (start.x() + 40, start.y() + 25)


def test_position_persists_across_windows_and_is_clamped_to_a_screen(env):
    mascot.save_position(321, 234)
    assert mascot.load_position() == (321, 234)
    w = env.window(show=False)
    assert (w.x(), w.y()) == (321, 234)
    assert not (env.tmp / "mascot_pos.json.tmp").exists()      # atomic write left nothing behind
    screens = [QRect(0, 0, 1920, 1080)]
    assert mascot.clamp_position(300, 300, screens) == (300, 300)
    x, y = mascot.clamp_position(9000, 9000, screens)
    assert 0 <= x <= 1920 - 128 and 0 <= y <= 1080 - 128
    assert mascot.clamp_position(5, 5, []) == (5, 5)
    mascot.POS_FILE.write_text("{ not json", encoding="utf-8")
    assert mascot.load_position() is None                      # corrupt file falls back to config x/y
    w2 = env.window(show=False, cfg={"mascot": {"x": 40, "y": 50}})
    assert (w2.x(), w2.y()) == (40, 50)


def test_position_file_is_data_dir_not_config_yaml():
    assert mascot.POS_FILE.name == "mascot_pos.json" and mascot.POS_FILE.parent.name == "data"


def test_popup_placement_helpers():
    avail = QRect(0, 0, 1920, 1080)
    anchor = QRect(1000, 500, 128, 128)
    p = mascot.place_beside(QSize(324, 200), anchor, avail)
    assert p.x() == anchor.right() + 8 and p.y() == anchor.bottom() - 200
    edge = QRect(1900 - 128, 500, 128, 128)
    assert mascot.place_beside(QSize(324, 200), edge, avail).x() < edge.left()          # flips to the left
    a = mascot.place_above(QSize(200, 50), anchor, avail)
    assert a.y() < anchor.top()
    top = QRect(1000, 0, 128, 128)
    assert mascot.place_above(QSize(200, 50), top, avail).y() >= top.bottom()            # no room: below


# ====================================================================== state machine + animation

def test_state_changed_slot_switches_movies_for_every_state(env):
    b = bus.NullBridge()
    w = env.window(b)
    seen = {}
    for s in bus.STATES:
        b.state_changed.emit(s)
        assert w.current_state() == s
        seen[s] = w._movie
    assert w.display_state() == "sleeping"                    # last emitted state
    assert seen["listening"] is not seen["thinking"] is not seen["speaking"]
    assert len({id(m) for m in seen.values() if m is not None}) == len(bus.STATES)   # one QMovie per state
    b.state_changed.emit("nonsense")
    assert w.current_state() == "sleeping"                    # unknown states are ignored


def test_animation_runs_only_when_visible_awake_and_unpaused(env):
    b = bus.NullBridge()
    w = env.window(b)
    b.state_changed.emit("working")
    assert w.is_animating()
    w.hide()
    assert not w.is_animating()                               # hidden => stopped
    w.show()
    assert w.is_animating()
    b.state_changed.emit("sleeping")
    assert not w.is_animating()                               # asleep => stopped
    b.state_changed.emit("working")
    assert w.is_animating()
    b.paused_changed.emit(True)
    assert not w.is_animating() and w.display_state() == "sleeping"
    b.state_changed.emit("speaking")                          # late TTS state must not wake a paused bot
    assert not w.is_animating() and w.display_state() == "sleeping"
    b.paused_changed.emit(False)
    b.state_changed.emit("idle")
    assert w.is_animating() and w.display_state() == "idle"


def test_idle_movie_runs_at_most_10_fps(env):
    from PIL import Image

    w = env.window()
    assert w._movie is not None and w._movie.speed() <= 100
    delays = []
    with Image.open(config.MASCOT_DIR / "idle.gif") as im:
        for i in range(im.n_frames):
            im.seek(i)
            delays.append(im.info["duration"])
    assert min(delays) >= 100
    w.set_fps(5)
    assert w._movie_for("working").speed() == 50


def test_needs_approval_is_a_static_frame_plus_a_pulse(env):
    b = bus.NullBridge()
    w = env.window(b)
    b.state_changed.emit("needs_approval")
    assert not w.is_animating()                               # no GIF clock
    assert w._pulse_timer.isActive()
    QTest.qWait(300)
    assert w.windowOpacity() < 1.0                            # pulsing
    b.state_changed.emit("working")
    assert not w._pulse_timer.isActive() and w.windowOpacity() == 1.0


def test_mic_muted_shows_sleeping_and_unmuting_wakes(env):
    b = bus.NullBridge()
    w = env.window(b)
    b.mic_muted_changed.emit(True)
    assert w.display_state() == "sleeping" and not w.is_animating()
    assert w.act_mute.isChecked() and w.tray_mute.isChecked()
    b.state_changed.emit("thinking")                          # chat commands still show activity while muted
    assert w.display_state() == "thinking"
    b.state_changed.emit("idle")
    assert w.display_state() == "sleeping"
    b.mic_muted_changed.emit(False)
    assert w.display_state() == "idle" and w.is_animating() and not w.act_mute.isChecked()


def test_ten_minutes_idle_falls_asleep_and_a_click_wakes(env):
    w = env.window(cfg={"mascot": {"sleep_after_s": 0.05}})
    w.set_state("idle")
    QTest.qWait(200)
    assert w.display_state() == "sleeping" and not w.is_animating()
    b = w.bridge
    b.state_changed.emit("thinking")                          # any activity wakes it
    assert w.display_state() == "thinking"
    b.state_changed.emit("idle")
    QTest.qWait(200)
    assert w.display_state() == "sleeping"
    w.on_click()
    assert w.display_state() == "idle" and w.chat.isVisible()


def test_error_state_returns_to_idle_after_3s(env, monkeypatch):
    assert mascot.ERROR_SECONDS == 3.0
    monkeypatch.setattr(mascot, "ERROR_SECONDS", 0.05)
    b = bus.NullBridge()
    w = env.window(b)
    b.state_changed.emit("error")
    assert w.display_state() == "error"
    QTest.qWait(250)
    assert w.display_state() == "idle"


def test_caption_and_speech_bubble(env):
    b = bus.NullBridge()
    w = env.window(b)
    b.caption.emit("ignored while idle")
    assert not w.bubble.isVisible()
    b.state_changed.emit("working")
    b.caption.emit("Searching Downloads...")
    assert w.bubble.isVisible() and w.bubble.text == "Searching Downloads..."
    b.state_changed.emit("speaking")                          # leaving the working states clears the caption
    assert not w.bubble.isVisible()
    b.say.emit("Opened Notepad")
    assert w.bubble.isVisible() and w.bubble.text == "Opened Notepad"
    b.say.emit("x" * 400)
    assert len(w.bubble.text) <= 220


def test_real_qt_bridge_delivers_signals_from_other_threads(env):
    b = bus.Bridge()
    w = env.window(b)
    th = threading.Thread(target=lambda: (b.state_changed.emit("working"), b.caption.emit("Zipping...")))
    th.start()
    th.join()
    deadline = time.monotonic() + 3
    while w.current_state() != "working" and time.monotonic() < deadline:
        QTest.qWait(10)
    assert w.current_state() == "working" and w.is_animating()
    QTest.qWait(30)
    assert w.bubble.text == "Zipping..."


# ====================================================================== chat box

def test_chat_submit_builds_a_chat_task(env, monkeypatch):
    b = bus.NullBridge()
    w = env.window(b)
    tasks = []
    monkeypatch.setattr(bus, "submit_task", lambda t: tasks.append(t))
    msgs, says = collect(b.chat_message), collect(b.say)
    w.open_chat()
    w.chat.edit.setText("  open notepad ")
    w.chat.edit.returnPressed.emit()
    assert len(tasks) == 1
    t = tasks[0]
    assert isinstance(t, bus.Task) and t.source == "chat" and t.text == "open notepad" and t.reply is not None
    assert w.chat.edit.text() == "" and msgs == [("user", "open notepad")]
    assert w.chat.history == [("user", "open notepad")]
    asyncio.run(t.reply("Opened Notepad", ["C:\\x\\a.zip"]))
    assert ("assistant", "Opened Notepad\n[files: a.zip]") in msgs and says == ["Opened Notepad"]
    assert w.chat.history[-1][0] == "assistant"
    asyncio.run(t.reply("long " * 100, []))                     # 500 chars: shown in the chat, not spoken
    assert msgs[-1][0] == "assistant" and len(msgs[-1][1]) > 400 and says == ["Opened Notepad"]


def test_speaking_state_cannot_get_stuck_if_tts_never_says_idle(env, monkeypatch):
    monkeypatch.setattr(mascot, "SPEAKING_MAX_S", 0.05)
    b = bus.NullBridge()
    w = env.window(b)
    b.state_changed.emit("speaking")
    assert w.display_state() == "speaking"
    QTest.qWait(250)
    assert w.display_state() == "idle"                          # watchdog, normally TTS ends speaking itself
    b.state_changed.emit("speaking")
    b.state_changed.emit("idle")                                # the normal path cancels the watchdog
    QTest.qWait(250)
    assert w.display_state() == "idle"


def test_close_does_the_full_cleanup_main_py_relies_on(env):
    w = env.window()
    w.move(321, 123)
    w.chat.show()
    w.close()                                                   # main.py stops the mascot with .close()
    assert not w.isVisible() and not w.chat.isVisible() and not w.tray.isVisible()
    assert mascot.load_position() == (321, 123)
    assert not w._sleep_timer.isActive() and not w.watcher._timer.isActive()


def test_chat_empty_text_is_not_sent_and_core_down_is_handled(env, monkeypatch):
    b = bus.NullBridge()
    w = env.window(b)
    tasks = []
    monkeypatch.setattr(bus, "submit_task", lambda t: tasks.append(t))
    w.chat.edit.setText("   ")
    w.chat.edit.returnPressed.emit()
    assert tasks == []

    def down(task):
        raise RuntimeError("core loop is not running")

    monkeypatch.setattr(bus, "submit_task", down)
    w.chat.edit.setText("hello")
    w.chat.edit.returnPressed.emit()
    assert "not ready" in w.chat.history[-1][1]


def test_chat_escape_closes_and_history_keeps_last_few(env):
    w = env.window()
    w.open_chat()
    assert w.chat.isVisible()
    QTest.keyClick(w.chat, Qt.Key_Escape)
    assert not w.chat.isVisible()
    for i in range(10):
        w.chat.add_message("user" if i % 2 == 0 else "assistant", f"line {i}")
    assert len(w.chat.history) == w.chat.MAX_LINES and w.chat.history[-1][1] == "line 9"
    w.chat.add_message("assistant", "<b>bold</b> & <script>")
    assert "&lt;b&gt;" in w.chat._log.text()                   # chat text is escaped, never rendered as HTML


def test_chat_opens_beside_the_mascot(env):
    w = env.window()
    w.open_chat()
    g, c = w.frameGeometry(), w.chat.frameGeometry()
    assert c.left() >= g.right() or c.right() <= g.left()


def test_long_assistant_answer_opens_the_chat_box(env):
    b = bus.NullBridge()
    w = env.window(b)
    b.chat_message.emit("assistant", "word " * 80)
    assert w.chat.isVisible()


# ====================================================================== approval card

def req(i="ab12cd34", summary=SUMMARY):
    return {"id": i, "tool": "send_file_to_phone", "args": {"path": "C:\\x"}, "summary": summary,
            "source": "voice", "expires_at": time.time() + 300}


def test_approval_card_shows_the_summary_verbatim(env):
    b = bus.NullBridge()
    w = env.window(b)
    b.ask_approval.emit(req())
    card = w._cards["ab12cd34"]
    assert card.isVisible()
    assert card.summary_box.toPlainText() == SUMMARY            # exact raw tool + params, never reworded
    assert card.summary_box.isReadOnly()
    nasty = '<b>delete</b> &amp; "quotes" \\\\server\\share  x'
    b.ask_approval.emit(req("00000001", nasty))
    assert w._cards["00000001"].summary_box.toPlainText() == nasty   # plain text: markup is shown, not rendered
    assert "expires in" in card.info.text()


def test_approval_card_never_takes_focus_and_has_no_default_button(env):
    w = env.window()
    w.on_ask_approval(req())
    card = w._cards["ab12cd34"]
    assert card.windowFlags() & Qt.WindowDoesNotAcceptFocus
    for b in (card.approve_btn, card.deny_btn):
        assert not b.autoDefault() and not b.isDefault() and b.focusPolicy() == Qt.NoFocus


def test_approve_and_deny_call_resolve_approval_via_mascot(env):
    w = env.window()
    w.on_ask_approval(req("aaaa1111"))
    w._cards["aaaa1111"].approve_btn.click()
    assert env.safety.resolved == [("aaaa1111", True, "mascot")]
    assert not w._cards["aaaa1111"].approve_btn.isEnabled()      # single use: no double click
    w.on_ask_approval(req("bbbb2222"))
    w._cards["bbbb2222"].deny_btn.click()
    assert env.safety.resolved[-1] == ("bbbb2222", False, "mascot")


def test_approval_done_closes_the_card_and_moves_the_state_machine(env):
    b = bus.NullBridge()
    w = env.window(b)
    b.state_changed.emit("needs_approval")
    b.ask_approval.emit(req("aaaa1111"))
    card = w._cards["aaaa1111"]
    b.approval_done.emit("aaaa1111", "approved")
    assert "aaaa1111" not in w._cards and not card.isVisible()
    assert w.current_state() == "working"                       # approved -> Working (Diagram E)
    b.state_changed.emit("needs_approval")
    b.ask_approval.emit(req("bbbb2222"))
    b.approval_done.emit("bbbb2222", "denied")
    assert w.current_state() == "idle"                          # denied -> Idle
    b.state_changed.emit("needs_approval")
    b.ask_approval.emit(req("cccc3333"))
    b.approval_done.emit("cccc3333", "expired")
    assert w.current_state() == "idle"
    b.approval_done.emit("unknown", "approved")                 # unknown ids are ignored


def test_approval_resolution_failures_are_visible_and_safe(env):
    w = env.window()
    w.on_ask_approval(req("aaaa1111"))
    env.safety.resolve_raises = NotImplementedError("stub")
    card = w._cards["aaaa1111"]
    card.approve_btn.click()
    assert card.isVisible() and card.error.isVisible()          # stays open, tells the user, can retry
    assert card.approve_btn.isEnabled()
    env.safety.resolve_raises = None
    env.safety.resolve_result = False                           # already resolved elsewhere (phone / expired)
    card.approve_btn.click()
    assert "aaaa1111" not in w._cards


def test_two_approvals_stack_without_overlapping(env):
    w = env.window()
    w.on_ask_approval(req("aaaa1111"))
    w.on_ask_approval(req("bbbb2222"))
    a, c = w._cards["aaaa1111"], w._cards["bbbb2222"]
    assert a.frameGeometry().top() != c.frameGeometry().top()
    assert not a.frameGeometry().intersects(c.frameGeometry())


# ====================================================================== menus, tray, kill switch

def test_right_click_menu_has_the_documented_items(env):
    w = env.window()
    texts = [a.text() for a in w.menu.actions()]
    assert texts[:5] == ["Mute mic", "Hide for 1 hour", "Pause bot (kill switch)", "Open logs", "Quit"]
    t = [a.text() for a in w.tray_menu.actions()]
    for need in ("Mute mic", "Hide for 1 hour", "Pause bot (kill switch)", "Resume", "Open logs", "Quit"):
        assert need in t


def test_mute_action_calls_voice_set_muted(env):
    w = env.window()
    w.act_mute.trigger()
    assert env.voice.muted == [True] and w.tray_mute.isChecked() and w.display_state() == "sleeping"
    w.tray_mute.trigger()
    assert env.voice.muted == [True, False] and not w.act_mute.isChecked()


def test_pause_action_is_the_kill_switch(env, monkeypatch):
    calls = []
    monkeypatch.setattr(bus, "pause_and_cancel", lambda reason: calls.append(reason))
    w = env.window()
    w.act_pause.trigger()
    assert calls == ["tray"] and env.tts.stops == 1            # paused AND silenced
    w.tray_pause.trigger()
    assert calls == ["tray", "tray"]


def test_pause_failure_still_cancels_and_tells_the_user(env, monkeypatch):
    cancelled = []

    def boom(reason):
        raise NotImplementedError("safety stub")

    monkeypatch.setattr(bus, "pause_and_cancel", boom)
    monkeypatch.setattr(bus, "cancel_current", lambda: cancelled.append(1))
    b = bus.NullBridge()
    toasts = collect(b.toast)
    w = env.window(b)
    w.act_pause.trigger()
    assert cancelled == [1] and toasts and "Pause" in toasts[0][1]


def test_tray_resume_only_ever_calls_clear_paused_with_local(env):
    b = bus.NullBridge()
    states, paused = collect(b.state_changed), collect(b.paused_changed)
    w = env.window(b)
    assert not w.tray_resume.isEnabled()                        # nothing to resume yet
    b.paused_changed.emit(True)
    assert w.tray_resume.isEnabled() and not w.tray_pause.isEnabled()
    assert "tray" in w.act_pause.text().lower()                 # right-click menu points to the tray for Resume
    w.act_pause.trigger()                                       # disabled: does nothing
    states.clear(), paused.clear()
    w.tray_resume.trigger()
    assert env.safety.cleared == ["local"]
    assert paused == [False] and states == ["idle"]
    assert w.display_state() == "idle"


def test_resume_refused_by_safety_changes_nothing(env):
    b = bus.NullBridge()
    w = env.window(b)
    b.paused_changed.emit(True)
    env.safety.clear_result = False
    states = collect(b.state_changed)
    w.tray_resume.trigger()
    assert env.safety.cleared == ["local"] and states == [] and w.display_state() == "sleeping"


def test_clear_paused_is_only_called_in_the_tray_resume_handler():
    src = (ROOT / "mascot.py").read_text(encoding="utf-8")
    calls = [ln for ln in src.splitlines() if "clear_paused(" in ln and not ln.lstrip().startswith("#")]
    assert len(calls) == 1 and 'via="local"' in calls[0]
    for other in ("voice.py", "tts.py", "hotkey.py", "autostart.py"):
        assert "clear_paused" not in (ROOT / other).read_text(encoding="utf-8")


def test_hide_for_one_hour_hides_and_can_be_cancelled(env):
    w = env.window()
    w.act_hide.trigger()
    assert not w.isVisible() and not w.is_animating()
    assert w._hide_timer.isActive() and abs(w._hide_timer.interval() - 3_600_000) < 5
    w.tray_show.trigger()
    assert w.isVisible() and not w._hide_timer.isActive()


def test_quit_action_emits_quit_requested(env):
    b = bus.NullBridge()
    quits = collect(b.quit_requested)
    w = env.window(b)
    w.act_quit.trigger()
    assert quits == [()] or quits == [None] or len(quits) == 1
    assert mascot.POS_FILE.exists()                              # position saved on the way out


# ====================================================================== full screen + notifier + factory

def test_is_fullscreen_window_rule():
    mon = (0, 0, 1920, 1080)
    assert mascot.is_fullscreen_window((0, 0, 1920, 1080), mon, style=0)                  # borderless game
    assert not mascot.is_fullscreen_window((-8, -8, 1928, 1040), mon, style=0x00C00000)   # maximised normal window
    assert not mascot.is_fullscreen_window((-8, -8, 1928, 1088), mon, style=0x00C00000)   # ...even auto-hide taskbar
    assert not mascot.is_fullscreen_window((100, 100, 900, 700), mon, style=0)
    assert mascot.is_fullscreen_window((-2, -2, 1922, 1082), mon, style=0x00000000)


def test_foreground_probe_never_raises():
    assert mascot.foreground_is_fullscreen() in (True, False)


def test_fullscreen_watcher_emits_only_on_changes(qapp):
    seq = iter([False, True, True, False])
    w = mascot.FullscreenWatcher(lambda: next(seq))
    out = collect(w.changed)
    for _ in range(4):
        w.poll()
    assert out == [True, False]
    assert mascot.FULLSCREEN_POLL_MS == 2000


def test_fullscreen_hides_mascot_and_turns_voice_replies_into_toasts(env):
    b = bus.NullBridge()
    w = env.window(b)
    shown = []
    w.tray.showMessage = lambda *a, **k: shown.append(a)        # type: ignore[assignment]
    w.tray.isVisible = lambda: True                              # type: ignore[assignment]
    w.on_fullscreen(True)
    assert not w.isVisible() and env.tts.quiet == [True]
    b.say.emit("Opened Notepad")
    assert [(a[0], a[1]) for a in shown] == [("Zynx", "Opened Notepad")] and not w.bubble.isVisible()
    w.on_fullscreen(False)
    assert w.isVisible() and env.tts.quiet == [True, False]
    b.say.emit("Back again")
    assert w.bubble.isVisible()


def test_fullscreen_watcher_is_wired_through_the_probe(env):
    state = {"v": False}
    w = env.window(fullscreen_probe=lambda: state["v"])
    state["v"] = True
    w.watcher.poll()
    assert not w.isVisible()
    state["v"] = False
    w.watcher.poll()
    assert w.isVisible()


def test_create_mascot_builds_everything_and_registers_the_notifier(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(mascot, "POS_FILE", tmp_path / "mascot_pos.json")
    b = bus.NullBridge()
    toasts, says = collect(b.toast), collect(b.say)
    before = list(bus._notifiers)
    w = mascot.create_mascot(b, {"mascot": {"x": 200, "y": 200, "fps": 10}})
    try:
        qapp.aboutToQuit.disconnect(w.shutdown)                   # keep test objects out of the real quit path
        assert isinstance(w, QWidget) and w.isVisible()
        assert mascot._notify in bus._notifiers
        assert bus._notifiers.count(mascot._notify) == 1
        assert w.tray is not None and w.tray.contextMenu() is w.tray_menu and w.chat is not None
        mascot.create_mascot(b, {"mascot": {}}).shutdown()        # a second call must not double-register
        assert bus._notifiers.count(mascot._notify) == 1
        bus.notify("water time", title="Reminder", speak=True)
        assert ("Reminder", "water time") in toasts and "water time" in says
        n = len(says)
        bus.notify("silent one", title="Info", speak=False)
        assert ("Info", "silent one") in toasts and len(says) == n
        assert len(bus._notifiers) <= len(before) + 1
    finally:
        w.shutdown()
        for n in list(bus._notifiers):
            if n is mascot._notify:
                bus._notifiers.remove(n)
        mascot._notifier_registered = False
        mascot._notify_bridge = None


def test_toast_duplicates_within_two_seconds_are_dropped(env):
    w = env.window()
    shown = []
    w.tray.showMessage = lambda *a, **k: shown.append(a)        # type: ignore[assignment]
    w.tray.isVisible = lambda: True                              # type: ignore[assignment]
    w.on_toast("Zynx", "same")
    w.on_toast("Zynx", "same")
    w.on_toast("Zynx", "different")
    assert [a[1] for a in shown] == ["same", "different"]


def test_mascot_makes_no_network_or_shell_calls():
    import re

    src = (ROOT / "mascot.py").read_text(encoding="utf-8")
    for bad in ("subprocess", "os.system", "requests", "urllib", "socket"):
        assert bad not in src
    assert not re.search(r"(?<![\w.])(eval|exec)\(", src)           # QMenu.exec( is fine; bare exec/eval is not


def test_tts_receives_say_from_a_worker_thread_through_the_real_bridge(qapp):
    """bridge.say -> tts.speak works across threads with the real Qt Bridge (queued to the main thread)."""
    from test_voice import FakeTtsEngine

    b = bus.Bridge()
    eng = FakeTtsEngine()
    sp = __import__("tts")._Speaker(engine_factory=lambda: eng)
    sp.start(b)
    try:
        assert sp.wait_ready(3)
        th = threading.Thread(target=lambda: b.say.emit("Spoken from the core loop"))
        th.start()
        th.join()
        deadline = time.monotonic() + 3
        while not eng.spoken and time.monotonic() < deadline:
            QTest.qWait(10)
        assert eng.spoken == ["Spoken from the core loop"]
    finally:
        sp.shutdown()


# ====================================================================== tray tooltip = health summary (N8)

@pytest.fixture()
def clean_health():
    import health

    health.reset()
    yield health
    health.reset()


def test_tray_tooltip_shows_all_ok_then_the_first_failure(env, clean_health):
    w = env.window()
    assert w.tray.toolTip() == "Zynx: all ok"
    clean_health.report("voice", False, "mic stream died")           # event driven: no timer needed
    assert w.tray.toolTip() == "Zynx: voice: mic stream died"
    clean_health.report("voice", True)
    assert w.tray.toolTip() == "Zynx: all ok"


def test_tray_tooltip_updates_when_a_worker_thread_reports(env, clean_health):
    w = env.window()
    t = threading.Thread(target=clean_health.report, args=("tts", False, "device lost"))
    t.start()
    t.join()
    QTest.qWait(50)                                                  # the signal hops to the GUI thread
    assert w.tray.toolTip() == "Zynx: tts: device lost"


def test_tray_tooltip_is_refreshed_when_the_menu_opens_and_on_state_changes(env, clean_health):
    w = env.window()
    w.tray.setToolTip("stale")
    w.tray_menu.aboutToShow.emit()
    assert w.tray.toolTip() == "Zynx: all ok"
    w.tray.setToolTip("stale")
    w.on_state("thinking")
    assert w.tray.toolTip() == "Zynx: all ok"
    assert w.toolTip().startswith("Zynx - ")                          # the mascot's own tooltip still shows the state


def test_tray_tooltip_fits_the_windows_limit(env, clean_health):
    w = env.window()
    clean_health.report("voice", False, "x" * 400)
    assert len(w.tray.toolTip()) <= 120 and w.tray.toolTip().startswith("Zynx: voice: ")


def test_every_window_hears_health_and_a_closed_one_stops_listening(env, clean_health):
    a, b = env.window(), env.window()
    clean_health.report("groq", False, "429")
    assert a.tray.toolTip() == b.tray.toolTip() == "Zynx: groq: 429"
    a.shutdown()
    clean_health.report("groq", True)
    assert a.tray.toolTip() == "Zynx: groq: 429"                      # unsubscribed
    assert b.tray.toolTip() == "Zynx: all ok"
    a.shutdown()                                                      # twice is harmless


def test_the_health_tooltip_path_uses_no_timer():
    import inspect

    for fn in (mascot.MascotWindow.tray_tooltip, mascot.MascotWindow._refresh_tray_tooltip):
        assert "QTimer" not in inspect.getsource(fn)


# ====================================================================== file choice card (bus.ask_choice)

FILES = ["CV_cybersecurity.pdf", "CV_2023_web.pdf", "Resume_old.docx"]


def choice_req(i="c0ffee0123456789", options=None, source="voice", expires=300, summary="Which resume?"):
    return {"id": i, "summary": summary, "options": list(FILES if options is None else options), "source": source,
            "expires_at": time.time() + expires}


@pytest.fixture()
def resolved(monkeypatch):
    """bus.resolve_choice replaced by a recorder (the real one is covered by tests/test_bus_choice.py)."""
    calls = []
    monkeypatch.setattr(bus, "resolve_choice", lambda cid, idx, via: calls.append((cid, idx, via)) or True)
    return calls


def test_choice_card_shows_the_question_and_one_button_per_option(env, resolved):
    b = bus.NullBridge()
    w = env.window(b)
    b.ask_choice.emit(choice_req())
    card = w._choice_card
    assert card is not None and card.isVisible()
    assert card.summary_label.text() == "Which resume?"
    assert [x.text() for x in card.option_buttons] == [f"{i + 1}  {n}" for i, n in enumerate(FILES)]
    assert "expires in" in card.info.text() and "from voice" in card.info.text()
    for x in (*card.option_buttons, card.none_btn):                      # no default button: a stray Enter picks nothing
        assert not x.autoDefault() and not x.isDefault() and x.focusPolicy() == Qt.NoFocus


def test_choice_card_is_shown_without_taking_focus(env, resolved):
    w = env.window()
    w.on_ask_choice(choice_req())
    card = w._choice_card
    assert card.testAttribute(Qt.WA_ShowWithoutActivating) and not (card.windowFlags() & Qt.WindowDoesNotAcceptFocus)
    assert not card.frameGeometry().intersects(w.frameGeometry())        # beside/above the mascot, not on top of it


def test_choice_card_text_is_plain_and_ampersands_are_not_mnemonics(env, resolved):
    w = env.window()
    nasty = ["R&D plan.pdf", "<b>bold</b>.txt"]
    w.on_ask_choice(choice_req(options=nasty, summary="<i>Which</i> & this?"))
    card = w._choice_card
    assert card.summary_label.text() == "<i>Which</i> & this?" and card.summary_label.textFormat() == Qt.PlainText
    assert card.option_buttons[0].text() == "1  R&&D plan.pdf"             # shown as "R&D plan.pdf", no underlined D
    assert card.option_buttons[1].text() == "2  <b>bold</b>.txt"
    assert "R&amp;D plan.pdf" in card.option_buttons[0].toolTip()          # the tooltip carries the whole, escaped name


def test_a_long_name_is_elided_in_the_middle_but_keeps_its_ending(env, resolved):
    w = env.window()
    long_name = "A" * 100 + "_final_version.pdf"
    w.on_ask_choice(choice_req(options=[long_name, "b.txt"]))
    text = w._choice_card.option_buttons[0].text()
    assert len(text) < len(long_name) and text.endswith(".pdf") and "…" in text   # the extension stays visible


def test_clicking_an_option_resolves_it_via_mascot_once_and_closes_the_card(env, resolved):
    w = env.window()
    w.on_ask_choice(choice_req())
    card = w._choice_card
    card.option_buttons[1].click()
    assert resolved == [("c0ffee0123456789", 1, "mascot")]
    assert w._choice_card is None and not card.isVisible()
    card.option_buttons[2].click()                                       # single use: a second click does nothing
    card._choose(0)
    assert len(resolved) == 1


@pytest.mark.parametrize("key,idx", [(Qt.Key_1, 0), (Qt.Key_2, 1), (Qt.Key_3, 2)])
def test_keys_1_2_3_pick_an_option(env, resolved, key, idx):
    w = env.window()
    w.on_ask_choice(choice_req())
    QTest.keyClick(w._choice_card, key)
    assert resolved == [("c0ffee0123456789", idx, "mascot")] and w._choice_card is None


def test_a_key_with_no_option_and_other_keys_do_nothing(env, resolved):
    w = env.window()
    w.on_ask_choice(choice_req(options=["a.txt", "b.txt"]))
    for key in (Qt.Key_3, Qt.Key_5, Qt.Key_0, Qt.Key_A, Qt.Key_Return, Qt.Key_Space):
        QTest.keyClick(w._choice_card, key)
    assert resolved == [] and w._choice_card is not None


def test_escape_and_the_none_button_answer_none(env, resolved):
    w = env.window()
    w.on_ask_choice(choice_req("aaaaaaaaaaaaaaaa"))
    QTest.keyClick(w._choice_card, Qt.Key_Escape)
    assert resolved == [("aaaaaaaaaaaaaaaa", None, "mascot")] and w._choice_card is None
    w.on_ask_choice(choice_req("bbbbbbbbbbbbbbbb"))
    w._choice_card.none_btn.click()
    assert resolved[-1] == ("bbbbbbbbbbbbbbbb", None, "mascot") and w._choice_card is None


def test_closing_the_card_resolves_none(env, resolved):
    w = env.window()
    w.on_ask_choice(choice_req())
    w._choice_card.close()                                               # e.g. Alt+F4, or any other way to close it
    assert resolved == [("c0ffee0123456789", None, "mascot")] and w._choice_card is None


def test_a_card_that_runs_out_answers_none_and_goes_away(env, resolved):
    w = env.window()
    w.on_ask_choice(choice_req(expires=-5))                              # already past its time (the core gave up)
    assert resolved == [("c0ffee0123456789", None, "mascot")] and w._choice_card is None
    w.on_ask_choice(choice_req("dddddddddddddddd", expires=30))
    card = w._choice_card
    assert card is not None and card._tick_timer.isActive()              # the approval card's 1 s countdown
    card.expires_at = time.time() - 2
    card._tick()
    assert resolved[-1] == ("dddddddddddddddd", None, "mascot") and w._choice_card is None


def test_choice_done_from_the_core_closes_the_card_without_answering(env, resolved):
    b = bus.NullBridge()
    w = env.window(b)
    b.ask_choice.emit(choice_req())
    card = w._choice_card
    b.choice_done.emit("someone-else", "picked")                         # another id: ignored
    assert w._choice_card is card
    b.choice_done.emit("c0ffee0123456789", "paused")                     # the kill switch, a timeout, a cancel
    assert w._choice_card is None and not card.isVisible()
    assert resolved == []                                                # the core already has its answer
    assert not card._tick_timer.isActive()                               # no timer left running


def test_a_failed_answer_keeps_the_card_open_and_can_be_retried(env, monkeypatch):
    attempts = []

    def flaky(cid, idx, via):
        attempts.append((cid, idx, via))
        if len(attempts) == 1:
            raise RuntimeError("boom")
        return True

    monkeypatch.setattr(bus, "resolve_choice", flaky)
    w = env.window()
    w.on_ask_choice(choice_req())
    card = w._choice_card
    card.option_buttons[0].click()
    assert card.isVisible() and card.error.isVisible() and card.option_buttons[0].isEnabled()
    card.option_buttons[0].click()
    assert len(attempts) == 2 and w._choice_card is None


def test_an_answer_that_arrives_too_late_still_closes_the_card(env, monkeypatch):
    monkeypatch.setattr(bus, "resolve_choice", lambda cid, idx, via: False)      # the core timed out a moment ago
    w = env.window()
    w.on_ask_choice(choice_req())
    w._choice_card.option_buttons[0].click()
    assert w._choice_card is None


def test_a_new_choice_replaces_a_stale_card_and_a_phone_choice_is_not_shown(env, resolved):
    w = env.window()
    w.on_ask_choice(choice_req("1111111111111111"))
    old = w._choice_card
    w.on_ask_choice(choice_req("2222222222222222"))
    assert w._choice_card is not old and w._choice_card.choice_id == "2222222222222222" and not old.isVisible()
    assert resolved == []                                                # replacing is not an answer
    w.on_ask_choice(choice_req("3333333333333333", source="telegram"))   # answered on the phone only
    assert w._choice_card.choice_id == "2222222222222222"
    w.on_ask_choice({"id": "", "options": FILES})                         # malformed: ignored
    w.on_ask_choice(choice_req("4444444444444444", options=[]))
    w.on_ask_choice("not a dict")                                        # type: ignore[arg-type]
    assert w._choice_card.choice_id == "2222222222222222"


def test_choice_card_stacks_above_an_approval_card_without_overlap(env, resolved):
    w = env.window()
    w.on_ask_approval(req("aaaa1111"))
    w.on_ask_choice(choice_req())
    a, c = w._cards["aaaa1111"], w._choice_card
    assert not a.frameGeometry().intersects(c.frameGeometry())
    w.move(300, 400)                                                     # dragging the mascot keeps the stack together
    assert not a.frameGeometry().intersects(c.frameGeometry())
    w.on_approval_done("aaaa1111", "denied")                             # the approval logic is untouched by a choice
    assert w._choice_card is c and c.isVisible()


def test_a_choice_never_changes_the_state_machine_or_calls_safety(env, resolved):
    b = bus.NullBridge()
    w = env.window(b)
    b.state_changed.emit("working")
    b.ask_choice.emit(choice_req())
    assert w.current_state() == "working"
    w._choice_card.option_buttons[0].click()
    assert w.current_state() == "working" and env.safety.resolved == []   # no approval was resolved by a choice


def test_shutdown_closes_the_choice_card_without_answering(env, resolved):
    w = env.window()
    w.on_ask_choice(choice_req())
    card = w._choice_card
    w.shutdown()
    assert not card.isVisible() and w._choice_card is None and resolved == []


def _wait_for(pred, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not pred() and time.monotonic() < deadline:
        QTest.qWait(10)
    return pred()


def test_a_choice_from_a_worker_thread_through_the_real_bridge_end_to_end(env, tmp_path, monkeypatch):
    """bus.ask_choice (tool worker thread) -> real Qt Bridge -> card on the GUI thread -> click -> the thread gets
    the index. Also: with nobody listening, the real Bridge makes ask_choice return None at once."""
    import safety

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)                    # audit.jsonl stays in tmp
    monkeypatch.setattr(safety, "_paused", False)
    monkeypatch.setattr(bus, "_choice", None)
    b = bus.Bridge()
    monkeypatch.setattr(bus, "_bridge", b)
    t0 = time.monotonic()
    assert bus.ask_choice("Which?", FILES) is None and time.monotonic() - t0 < 1     # no mascot connected yet
    w = env.window(b)
    out = []
    th = threading.Thread(target=lambda: out.append(bus.ask_choice("Which resume?", FILES, source="voice")))
    th.start()
    assert _wait_for(lambda: w._choice_card is not None)
    assert w._choice_card.isVisible()
    w._choice_card.option_buttons[2].click()
    th.join(5)
    assert out == [2]
    assert _wait_for(lambda: w._choice_card is None, 2)                  # choice_done hops back to the GUI thread


def test_the_kill_switch_closes_the_card_through_the_real_bridge(env, tmp_path, monkeypatch):
    import safety

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(safety, "_paused", False)
    monkeypatch.setattr(safety, "_pause_reason", "")
    monkeypatch.setattr(bus, "_choice", None)
    b = bus.Bridge()
    monkeypatch.setattr(bus, "_bridge", b)
    w = env.window(b)
    out = []
    th = threading.Thread(target=lambda: out.append(bus.ask_choice("Which?", FILES)))
    th.start()
    assert _wait_for(lambda: w._choice_card is not None)
    bus.pause_and_cancel("test")
    th.join(5)
    assert out == [None]
    assert _wait_for(lambda: w._choice_card is None, 3)


# ====================================================================== tray: pause indexing / rebuild index


class FakeFileMemory:
    """Stands in for the filememory package AND for the object get() returns."""

    def __init__(self, enabled=True, paused=False, rebuild_raises=None):
        self.on, self.calls, self.rebuild_raises = enabled, [], rebuild_raises
        self.indexer = types.SimpleNamespace(paused=paused)
        self.rebuilt = threading.Event()

    def enabled(self):
        return self.on

    def get(self):
        return self

    def pause(self):
        self.calls.append("pause")
        self.indexer.paused = True

    def resume(self):
        self.calls.append("resume")
        self.indexer.paused = False

    def rebuild(self):
        self.calls.append("rebuild")
        self.rebuilt.set()
        if self.rebuild_raises:
            raise self.rebuild_raises


@pytest.fixture()
def fm(monkeypatch):
    f = FakeFileMemory()
    monkeypatch.setattr(mascot, "_filememory", lambda: f)
    return f


def test_the_index_items_are_hidden_until_the_menu_opens_and_filememory_is_not_touched_at_startup(env, monkeypatch):
    touched = []
    monkeypatch.setattr(mascot, "_filememory", lambda: touched.append(1) or FakeFileMemory())
    w = env.window()
    assert touched == []                                                 # building the window never touches filememory
    assert not w.tray_index_pause.isVisible() and not w.tray_index_rebuild.isVisible()
    assert [w.tray_index_pause.text(), w.tray_index_rebuild.text()] == ["Pause indexing", "Rebuild index"]
    w.tray_menu.aboutToShow.emit()
    assert touched                                                       # ... only opening the menu does


def test_the_index_items_show_when_file_memory_is_on(env, fm):
    w = env.window()
    w.tray_menu.aboutToShow.emit()
    assert w.tray_index_pause.isVisible() and w.tray_index_rebuild.isVisible() and w.tray_index_sep.isVisible()
    assert w.tray_index_pause.text() == "Pause indexing"
    assert [a.text() for a in w.tray_menu.actions()].count("Rebuild index") == 1
    assert "Pause indexing" not in [a.text() for a in w.menu.actions()]    # tray only


def test_the_index_items_hide_when_file_memory_is_off_and_come_back(env, fm):
    w = env.window()
    fm.on = False
    w.tray_menu.aboutToShow.emit()
    assert not w.tray_index_pause.isVisible() and not w.tray_index_rebuild.isVisible()
    assert not w.tray_index_sep.isVisible()
    fm.on = True
    w.tray_menu.aboutToShow.emit()
    assert w.tray_index_pause.isVisible()


def test_the_index_items_hide_when_filememory_cannot_be_imported_or_raises(env, monkeypatch):
    def boom():
        raise ImportError("no filememory")

    monkeypatch.setattr(mascot, "_filememory", boom)
    w = env.window()
    w.tray_menu.aboutToShow.emit()                                       # the menu still opens
    assert not w.tray_index_pause.isVisible() and not w.tray_index_rebuild.isVisible()
    broken = FakeFileMemory()
    broken.enabled = lambda: 1 / 0                                       # type: ignore[assignment]
    monkeypatch.setattr(mascot, "_filememory", lambda: broken)
    w.tray_menu.aboutToShow.emit()
    assert not w.tray_index_pause.isVisible()


def test_the_package_without_a_module_level_enabled_falls_back_to_the_facade(env, monkeypatch):
    mem = FakeFileMemory(enabled=False)
    pkg = types.SimpleNamespace(get=lambda: mem)                         # no filememory.enabled()
    monkeypatch.setattr(mascot, "_filememory", lambda: pkg)
    w = env.window()
    w.tray_menu.aboutToShow.emit()
    assert not w.tray_index_pause.isVisible()
    mem.on = True
    w.tray_menu.aboutToShow.emit()
    assert w.tray_index_pause.isVisible()


def test_pause_indexing_toggles_to_resume_indexing_and_back(env, fm):
    w = env.window()
    w.tray_menu.aboutToShow.emit()
    w.tray_index_pause.trigger()
    assert fm.calls == ["pause"] and w.tray_index_pause.text() == "Resume indexing"
    w.tray_index_pause.trigger()
    assert fm.calls == ["pause", "resume"] and w.tray_index_pause.text() == "Pause indexing"


def test_the_label_follows_the_index_when_it_was_paused_elsewhere(env, fm):
    fm.indexer.paused = True
    w = env.window()
    w.tray_menu.aboutToShow.emit()
    assert w.tray_index_pause.text() == "Resume indexing"
    w.tray_index_pause.trigger()
    assert fm.calls == ["resume"]


def test_rebuild_index_asks_nothing_toasts_and_rebuilds(env, fm):
    b = bus.NullBridge()
    toasts = collect(b.toast)
    w = env.window(b)
    w.tray_index_rebuild.trigger()
    assert ("Zynx", "Rebuilding the file index") in toasts               # at once, with no confirmation step
    assert fm.rebuilt.wait(3) and fm.calls == ["rebuild"]
    w._index_thread.join(3)


def test_rebuild_does_not_block_the_gui_thread(env, monkeypatch):
    release, started = threading.Event(), threading.Event()

    class Slow(FakeFileMemory):
        def rebuild(self):
            started.set()
            release.wait(5)

    slow = Slow()
    monkeypatch.setattr(mascot, "_filememory", lambda: slow)
    w = env.window()
    t0 = time.monotonic()
    w.tray_index_rebuild.trigger()
    assert time.monotonic() - t0 < 1 and started.wait(3)                 # returned while the rebuild is still running
    release.set()
    w._index_thread.join(3)


def test_index_failures_become_a_toast_not_an_exception(env, monkeypatch):
    b = bus.NullBridge()
    toasts = collect(b.toast)
    f = FakeFileMemory(rebuild_raises=RuntimeError("db locked"))
    monkeypatch.setattr(mascot, "_filememory", lambda: f)
    w = env.window(b)
    w.tray_index_rebuild.trigger()
    w._index_thread.join(3)
    assert any("Could not rebuild" in t[1] for t in toasts)

    def nope():
        raise RuntimeError("nope")

    f.pause = nope                                                       # type: ignore[assignment]
    w.tray_index_pause.trigger()
    assert any("Could not change file indexing" in t[1] for t in toasts)
    assert w.tray_index_pause.text() == "Pause indexing"                 # the label did not flip on a failure


def test_mascot_imports_filememory_only_inside_functions():
    import ast

    tree = ast.parse((ROOT / "mascot.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        assert not any(n.split(".")[0] == "filememory" for n in names)
