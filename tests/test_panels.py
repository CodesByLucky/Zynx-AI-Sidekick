"""The four small on-demand windows (panels.py) and the open_panel tool.

Real widgets on Qt's offscreen platform, real SQLite under tmp_path. Nothing is shown on a real screen.
"""
from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from light_common import ctx, phone_ctx, probe, qapp, run_in_thread  # noqa: E402,F401
from test_tools_common import no_real_os, tree  # noqa: E402,F401  (fixtures)

import panels  # noqa: E402
import tools  # noqa: E402
import tools.calendar as cal  # noqa: E402
import tools.clipboard as cb  # noqa: E402
import tools.notes as notes  # noqa: E402

tools.load_all()
TODAY = date(2026, 10, 26)       # a Monday


@pytest.fixture(autouse=True)
def clean(qapp, tree, monkeypatch):
    from PySide6.QtCore import QEvent

    monkeypatch.setattr(cal, "_today", lambda: TODAY)
    monkeypatch.setattr(panels, "CALENDAR_VIEW", "list")        # the web calendar and to-do windows have their own tests
    monkeypatch.setattr(panels, "TODO_VIEW", "list")            # (test_almanac_panel.py, test_almanac_tasks_panel.py)
    cb.set_paused(False)
    cb._watcher = None
    panels.close_all()
    yield
    panels.close_all()
    cb.stop_watcher()
    cb.set_paused(False)
    qapp.sendPostedEvents(None, QEvent.DeferredDelete)


def call(_tool: str, **kw):
    return tools.get(_tool).fn(**kw)


def texts(listw):
    return [listw.item(i).text() for i in range(listw.count())]


def destroy(qapp, w):
    """Close a panel and let Qt run the deferred delete."""
    from PySide6.QtCore import QEvent

    w.close()
    qapp.sendPostedEvents(None, QEvent.DeferredDelete)


# ------------------------------------------------------------------ names

@pytest.mark.parametrize("raw,key", [
    ("calendar", "calendar"), ("Calendar", "calendar"), ("my calendar", "calendar"), ("the calendar window", "calendar"),
    ("agenda", "calendar"), ("clipboard", "clipboard"), ("clipboard history", "clipboard"), ("my clipboard panel", "clipboard"),
    ("todo", "todo"), ("to-do", "todo"), ("to do", "todo"), ("To-Do list", "todo"), ("my todo list", "todo"), ("tasks", "todo"),
    ("notes", "notes"), ("note", "notes"), ("my notes", "notes"),
])
def test_names_are_normalised(raw, key):
    assert panels.normalize(raw) == key


@pytest.mark.parametrize("raw", ["", "settings", "calendar; rm -rf", "cal", "chrome", None, "../../etc"])
def test_unknown_names_are_none(raw):
    assert panels.normalize(raw) is None
    assert panels.show_panel(raw) is False


def test_importing_panels_does_not_load_qt():
    import subprocess

    root = Path(__file__).resolve().parents[1]
    code = f"import sys; sys.path.insert(0, {str(root)!r}); import panels; print(any(m.startswith('PySide6') for m in sys.modules))"
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60, cwd=str(root))
    assert out.returncode == 0, out.stderr[-300:]
    assert out.stdout.strip().splitlines()[-1] == "False"


# ------------------------------------------------------------------ open / reuse / destroy

def test_open_reuse_close_destroy_lifecycle(qapp):
    from shiboken6 import isValid

    assert panels.open_panels() == {}
    assert panels.show_panel("calendar") is True
    w = panels.open_panels()["calendar"]
    assert w.isVisible() and w.windowTitle() == "Zynx - Calendar"
    assert panels.show_panel("my calendar") is True                  # same window again: reused, not duplicated
    assert panels.open_panels()["calendar"] is w and len(panels.open_panels()) == 1
    assert [t for t in qapp.topLevelWidgets() if type(t).__name__ == "CalendarPanel"] == [w]

    destroy(qapp, w)
    assert panels.open_panels() == {} and not isValid(w)               # gone for good: no hidden cached window
    assert panels.show_panel("calendar")
    w2 = panels.open_panels()["calendar"]
    assert w2 is not w and w2.isVisible()


def test_one_window_per_name_all_four_can_be_open_at_once(qapp):
    for n in ("calendar", "clipboard", "todo", "notes"):
        assert panels.show_panel(n)
    assert sorted(panels.open_panels()) == ["calendar", "clipboard", "notes", "todo"]
    assert len({id(w) for w in panels.open_panels().values()}) == 4
    for n in ("calendar", "clipboard", "todo", "notes"):
        assert panels.show_panel(n)
    assert len(panels.open_panels()) == 4


def test_reopening_brings_the_window_to_the_front_and_refreshes_it(qapp):
    call("add_todo", text="first job")
    panels.show_panel("todo")
    w = panels.open_panels()["todo"]
    assert texts(w.list) == ["first job"]
    raised = []
    w.raise_ = lambda: raised.append(1)
    w.activateWindow = lambda: raised.append(2)
    call("add_todo", text="second job")
    panels.show_panel("todo")
    assert raised == [1, 2] and texts(w.list) == ["first job", "second job"]


def test_escape_closes_a_panel(qapp):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QShortcut
    from shiboken6 import isValid

    panels.show_panel("notes")
    w = panels.open_panels()["notes"]
    w.findChildren(QShortcut)[0].activated.emit()                  # what pressing Esc does
    qapp.sendPostedEvents(None, QEvent.DeferredDelete)
    assert panels.open_panels() == {} and not isValid(w)


@pytest.mark.parametrize("name", ["calendar", "clipboard", "todo", "notes"])
def test_panels_are_plain_fixed_size_windows_with_no_timers_animation_or_styling(qapp, name):
    from PySide6.QtCore import QPropertyAnimation, QTimer, Qt
    from PySide6.QtGui import QMovie

    panels.show_panel(name)
    w = panels.open_panels()[name]
    assert w.minimumSize() == w.maximumSize() and 300 <= w.width() <= 480 and 380 <= w.height() <= 500
    assert w.windowFlags() & Qt.Window and not w.windowFlags() & Qt.FramelessWindowHint
    assert not w.windowFlags() & Qt.WindowStaysOnTopHint
    assert not w.testAttribute(Qt.WA_TranslucentBackground) and w.windowOpacity() == 1.0
    assert w.testAttribute(Qt.WA_DeleteOnClose)
    assert w.styleSheet() == "" and all(c.styleSheet() == "" for c in w.findChildren(type(w)))
    for kind in (QTimer, QPropertyAnimation, QMovie):
        assert w.findChildren(kind) == [], kind


def test_opening_from_the_qt_thread_creates_no_helper_objects(qapp):
    panels._dispatcher = None
    panels.show_panel("calendar")
    assert panels._dispatcher is None                                # the queued hand-off object exists only for worker threads


def test_show_panel_without_a_desktop_is_false_not_a_crash(monkeypatch):
    from PySide6.QtCore import QCoreApplication

    monkeypatch.setattr(QCoreApplication, "instance", staticmethod(lambda: None))
    assert panels.show_panel("calendar") is False and panels.open_panels() == {}


def test_a_panel_that_fails_to_build_is_reported_not_raised(monkeypatch):
    monkeypatch.setattr(panels, "_show_now", lambda key: (_ for _ in ()).throw(RuntimeError("boom")))
    assert panels.show_panel("calendar") is False


def test_show_panel_from_a_worker_thread_is_queued_onto_the_qt_thread(qapp):
    import threading

    made_on = []
    real = panels._show_now
    panels._show_now = lambda key: (made_on.append(threading.current_thread() is threading.main_thread()), real(key))[1]
    try:
        assert run_in_thread(lambda: panels.show_panel("clipboard"), qapp) is True
        for _ in range(50):
            qapp.processEvents()
        w = panels.open_panels()["clipboard"]
    finally:
        panels._show_now = real
    assert made_on == [True] and w.thread() == qapp.thread()


# ------------------------------------------------------------------ calendar

def add(title, start, **kw):
    r = call("add_event", title=title, start=start, **kw)
    assert r.ok, r.cloud_view


def test_calendar_shows_todays_agenda_and_the_next_14_days_from_the_same_helpers(qapp):
    add("Dentist", "2026-10-26T15:30", end="2026-10-26T16:30")
    add("Pay rent", "2026-10-26", all_day=True)
    add("Raj call", "2026-10-27T09:00")                          # tomorrow: first day of "next 14 days"
    add("Last day", "2026-11-09T18:00")                          # 14th day after tomorrow's window starts -> inside
    add("Too far", "2026-11-11T10:00")                           # outside the window
    add("Gym", "2026-10-26T07:00", rrule="FREQ=WEEKLY;BYDAY=MO")
    panels.show_panel("calendar")
    w = panels.open_panels()["calendar"]
    assert sorted(texts(w.today)) == sorted(["7:00 AM: Gym (repeats)", "all day: Pay rent", "3:30 PM: Dentist"])
    up = texts(w.upcoming)
    assert "Tue 27 Oct, 9:00 AM: Raj call" in up and "Mon 09 Nov, 7:00 AM: Gym (repeats)" in up
    assert "Mon 02 Nov, 7:00 AM: Gym (repeats)" in up and "Mon 26 Oct" not in " ".join(up)    # today is in the other list
    assert any("Last day" in t for t in up) and not any("Too far" in t for t in up)
    assert not any("#" in t for t in texts(w.today) + up)                                       # no internal ids shown
    assert w.status.text().startswith("3 today, ")
    # the panel shows what the calendar tool's own agenda says (same helpers, no second recurrence engine)
    agenda = [ln.rsplit(" [#", 1)[0] for ln in cal.agenda_text("today").splitlines()[1:]]
    assert sorted(agenda) == sorted(texts(w.today))


def test_calendar_empty_states(qapp):
    panels.show_panel("calendar")
    w = panels.open_panels()["calendar"]
    assert texts(w.today) == ["Nothing on today."] and texts(w.upcoming) == ["Nothing coming up."]
    assert w.status.text() == "0 today, 0 coming up"


def test_calendar_is_read_only_there_is_no_way_to_edit_events_from_it(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QAbstractItemView, QLineEdit, QPlainTextEdit, QPushButton

    add("Dentist", "2026-10-26T15:30")
    panels.show_panel("calendar")
    w = panels.open_panels()["calendar"]
    for lst in (w.today, w.upcoming):
        assert lst.editTriggers() == QAbstractItemView.NoEditTriggers
        assert lst.selectionMode() == QAbstractItemView.NoSelection
        assert lst.dragDropMode() == QAbstractItemView.NoDragDrop
        for i in range(lst.count()):
            assert not lst.item(i).flags() & Qt.ItemIsEditable and not lst.item(i).flags() & Qt.ItemIsUserCheckable
    assert w.findChildren(QLineEdit) == [] and w.findChildren(QPlainTextEdit) == []
    assert [b.text() for b in w.findChildren(QPushButton)] == ["Refresh"]
    w.today.itemDoubleClicked.emit(w.today.item(0))
    assert len(cal._events_between(datetime(2026, 10, 26), datetime(2026, 10, 27))) == 1        # still exactly the one event


def test_calendar_refresh_button_picks_up_new_events(qapp):
    from PySide6.QtWidgets import QPushButton

    panels.show_panel("calendar")
    w = panels.open_panels()["calendar"]
    add("Late addition", "2026-10-26T20:00")
    assert texts(w.today) == ["Nothing on today."]                   # nothing polls: the panel only changes on Refresh
    [b for b in w.findChildren(QPushButton) if b.text() == "Refresh"][0].click()
    assert texts(w.today) == ["8:00 PM: Late addition"]


# ------------------------------------------------------------------ clipboard

def test_clipboard_panel_lists_newest_first_with_one_line_previews(qapp):
    for t in ("oldest copy", "middle\nwith two lines", "newest copy " + "x" * 200):
        cb.record(t)
    panels.show_panel("clipboard")
    w = panels.open_panels()["clipboard"]
    rows = texts(w.list)
    assert rows[0].startswith("newest copy ") and len(rows[0]) <= 120 and rows[0].endswith("...")
    assert rows[1:] == ["middle with two lines", "oldest copy"]
    assert w.status.text() == "3 items"


def test_clipboard_panel_shows_at_most_the_stored_50(qapp, tree):
    for i in range(55):
        cb.record(f"clip number {i}")
    panels.show_panel("clipboard")
    assert panels.open_panels()["clipboard"].list.count() == 50


def test_double_click_copies_the_item_back_without_changing_the_history(qapp):
    cb.start_watcher()
    for t in ("first thing", "second thing"):
        qapp.clipboard().setText(t)
    panels.show_panel("clipboard")
    w = panels.open_panels()["clipboard"]
    assert texts(w.list) == ["second thing", "first thing"]
    w.list.itemDoubleClicked.emit(w.list.item(1))
    assert qapp.clipboard().text() == "first thing" and w.status.text() == "Copied to the clipboard."
    assert [t for _i, t, _c in cb.history()] == ["second thing", "first thing"]


def test_double_click_works_without_the_watcher_too(qapp):
    cb.record("kept text")
    panels.show_panel("clipboard")
    w = panels.open_panels()["clipboard"]
    w.list.itemDoubleClicked.emit(w.list.item(0))
    assert qapp.clipboard().text() == "kept text"


def test_pause_checkbox_reflects_and_controls_the_history(qapp):
    cb.set_paused(True)
    panels.show_panel("clipboard")
    w = panels.open_panels()["clipboard"]
    assert w.pause_box.isChecked() is True
    w.pause_box.setChecked(False)
    assert cb.is_paused() is False
    w.pause_box.setChecked(True)
    assert cb.is_paused() is True
    cb.set_paused(False)
    panels.show_panel("clipboard")                                   # reopening syncs the box with the real state
    assert w.pause_box.isChecked() is False


def test_clear_asks_a_plain_yes_no_question_defaulting_to_no(qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    cb.record("keep one")
    cb.record("keep two")
    panels.show_panel("clipboard")
    w = panels.open_panels()["clipboard"]
    asked = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda parent, title, text, buttons, default: asked.append((title, text, buttons, default)) or QMessageBox.No))
    w.clear_btn.click()
    assert len(asked) == 1 and asked[0][1] == "Delete all 2 items from the clipboard history?"
    assert asked[0][3] == QMessageBox.No and asked[0][2] == QMessageBox.Yes | QMessageBox.No
    assert cb.count() == 2 and w.list.count() == 2                  # answered No: nothing deleted
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    w.clear_btn.click()
    assert cb.count() == 0 and w.list.count() == 0 and w.status.text() == "0 items"


def test_clear_with_nothing_to_clear_does_not_ask(qapp, monkeypatch):
    panels.show_panel("clipboard")
    monkeypatch.setattr(panels, "_confirm", lambda *a: pytest.fail("asked about clearing an empty history"))
    panels.open_panels()["clipboard"].clear_btn.click()


# ------------------------------------------------------------------ to-do

def test_todo_panel_lists_open_items_only_with_checkboxes(qapp):
    from PySide6.QtCore import Qt

    call("add_todo", text="buy milk", list_name="shopping")
    call("add_todo", text="call the bank")
    call("add_todo", text="already done")
    call("complete_todo", text="already done")
    panels.show_panel("todo")
    w = panels.open_panels()["todo"]
    assert texts(w.list) == ["call the bank", "buy milk   (shopping)"] or texts(w.list) == ["buy milk   (shopping)", "call the bank"]
    for i in range(w.list.count()):
        assert w.list.item(i).flags() & Qt.ItemIsUserCheckable and w.list.item(i).checkState() == Qt.Unchecked
        assert not w.list.item(i).flags() & Qt.ItemIsEditable
    assert w.status.text() == "2 open"


def test_ticking_an_item_completes_it_through_the_notes_helper(qapp, monkeypatch):
    from PySide6.QtCore import Qt

    call("add_todo", text="water the plants")
    call("add_todo", text="send the report")
    seen = []
    real = notes.complete_todo
    monkeypatch.setattr(notes, "complete_todo", lambda **kw: seen.append(kw) or real(**kw))
    panels.show_panel("todo")
    w = panels.open_panels()["todo"]
    row = texts(w.list).index("water the plants")
    w.list.item(row).setCheckState(Qt.Checked)
    assert seen == [{"id": 1}]
    assert texts(w.list) == ["send the report"]                      # it left the list
    assert "[ ] water" not in call("list_todos").local_view and "water the plants" not in call("list_todos").local_view
    assert "water the plants" in call("list_todos", show_done=True).local_view
    assert w.status.text() == "1 open"


def test_todo_empty_state(qapp):
    panels.show_panel("todo")
    w = panels.open_panels()["todo"]
    assert w.list.count() == 0 and w.status.text() == "Nothing to do."


# ------------------------------------------------------------------ notes

def test_notes_panel_lists_titles_and_shows_the_selected_text_read_only(qapp):
    call("add_note", text="Book the flights before Friday.\nWindow seat.", title="Trip")
    call("add_note", text="Ask HR about joining date")
    panels.show_panel("notes")
    w = panels.open_panels()["notes"]
    rows = texts(w.list)
    assert len(rows) == 2 and rows[0].startswith("Ask HR about joining date") and rows[1].startswith("Trip   (20")
    assert w.text.isReadOnly() and w.text.toPlainText() == ""
    w.list.setCurrentRow(1)
    assert w.text.toPlainText() == "Book the flights before Friday.\nWindow seat."
    w.list.setCurrentRow(0)
    assert w.text.toPlainText() == "Ask HR about joining date"
    w.text.setPlainText("typing is blocked only for the user, programmatic changes are not saved")
    assert "typing is blocked" not in call("search_notes", query="typing").local_view     # the panel never writes notes


def test_notes_empty_state(qapp):
    panels.show_panel("notes")
    w = panels.open_panels()["notes"]
    assert w.list.count() == 0 and w.status.text() == "No notes yet."


def test_a_note_with_markup_is_shown_as_plain_text(qapp):
    call("add_note", text="<b>bold</b> <script>alert(1)</script>", title="markup")
    panels.show_panel("notes")
    w = panels.open_panels()["notes"]
    w.list.setCurrentRow(0)
    assert w.text.toPlainText() == "<b>bold</b> <script>alert(1)</script>"


# ------------------------------------------------------------------ the open_panel tool

def test_open_panel_tool_opens_the_window_and_validates_the_name(qapp):
    r = call("open_panel", name="my calendar")
    assert r.ok and r.cloud_view == "Opened your calendar." and "calendar" in panels.open_panels()
    assert call("open_panel", name="To-do list").cloud_view == "Opened your to-do."
    r = call("open_panel", name="settings")
    assert r.ok is False and "calendar, clipboard, to-do or notes" in r.cloud_view
    assert sorted(panels.open_panels()) == ["calendar", "todo"]


def test_open_panel_opens_several_windows_named_in_one_call(qapp):
    r = call("open_panel", name="calendar and to-do")
    assert r.ok and r.cloud_view == "Opened your calendar and to-do."
    assert sorted(panels.open_panels()) == ["calendar", "todo"]
    r = call("open_panel", name="calendar, clipboard & notes")
    assert r.ok and r.cloud_view == "Opened your calendar and clipboard and notes."
    assert sorted(panels.open_panels()) == ["calendar", "clipboard", "notes", "todo"] and len(panels.open_panels()) == 4


@pytest.mark.parametrize("name", ["calendar and settings", "calendar, chrome", "", "a, b, c, d, e"])
def test_open_panel_with_one_unknown_name_opens_nothing_and_says_what_it_can_open(qapp, name):
    r = call("open_panel", name=name)
    assert r.ok is False and "calendar, clipboard, to-do or notes" in r.cloud_view
    assert panels.open_panels() == {}


def test_open_panel_that_opens_only_some_says_which_did_not_open(qapp, monkeypatch):
    real = panels.show_panel
    monkeypatch.setattr(panels, "show_panel", lambda key: False if key == "todo" else real(key))
    r = call("open_panel", name="calendar and to-do")
    assert r.ok is False and r.cloud_view == "Opened your calendar, but I couldn't open the to-do."
    assert sorted(panels.open_panels()) == ["calendar"]


def test_normalize_many_reads_lists_of_window_names():
    assert panels.normalize_many("calendar and to-do") == ["calendar", "todo"]
    assert panels.normalize_many("both calendar, clipboard & the notes window") == ["calendar", "clipboard", "notes"]
    assert panels.normalize_many("calendar") == ["calendar"] and panels.normalize_many("calendar and calendar") == ["calendar"]
    for bad in ("", None, "calendar and files", "x and y and z and w and v", "and", "calendar; rm -rf /"):
        assert panels.normalize_many(bad) is None


def test_open_panel_cloud_view_has_no_content(qapp):
    call("add_note", text="very private thing", title="private")
    r = call("open_panel", name="notes")
    assert "private" not in r.cloud_view


def test_open_panel_without_a_desktop_says_so(monkeypatch):
    monkeypatch.setattr(panels, "show_panel", lambda name: False)
    r = call("open_panel", name="calendar")
    assert r.ok is False and "no desktop session" in r.cloud_view


async def test_gate_local_open_panel_is_safe_but_the_phone_needs_approval(tree, monkeypatch):
    opened = []
    monkeypatch.setattr(panels, "show_panel", lambda name: opened.append(name) or True)
    res, card = await probe("open_panel", {"name": "calendar"}, ctx("voice"))
    assert card is None and res.ok and opened == ["calendar"]
    res, card = await probe("open_panel", {"name": "calendar"}, phone_ctx(), approve=False, via="phone", sender=4242)
    assert card is not None and card["tool"] == "open_panel" and res.decision == "denied" and opened == ["calendar"]
    res, card = await probe("open_panel", {"name": "notes"}, phone_ctx(), approve=True, via="phone", sender=4242)
    assert card is not None and res.ok and opened == ["calendar", "notes"]


# ------------------------------------------------------------------ mascot menus

def test_mascot_menu_helper_adds_the_four_entries_and_each_opens_its_panel(qapp, monkeypatch):
    from PySide6.QtWidgets import QMenu

    import mascot

    opened = []
    monkeypatch.setattr(panels, "show_panel", lambda name: opened.append(name) or True)
    menu = QMenu()
    mascot._add_panel_actions(menu)
    acts = [a for a in menu.actions() if not a.isSeparator()]
    assert [a.text() for a in acts] == ["Calendar", "Clipboard", "To-do", "Notes"]
    for a in acts:
        a.trigger()
    assert opened == ["calendar", "clipboard", "todo", "notes"]


def test_mascot_survives_a_panel_that_fails_to_open(qapp, monkeypatch):
    import mascot

    monkeypatch.setattr(panels, "show_panel", lambda name: (_ for _ in ()).throw(RuntimeError("boom")))
    mascot._show_panel("calendar")                                   # logged, not raised
