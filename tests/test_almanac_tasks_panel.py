"""The to-do window (almanac_panel.py + assets/almanac/tasks.html): the owner's Almanac Tasks page in an embedded web view, on Qt's
offscreen platform. Real QtWebEngine and real SQLite under tmp_path; nothing is shown on a real screen and nothing leaves the PC.
The calendar window has its own tests (test_almanac_panel.py); the code both share is tested there."""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("PySide6.QtWebEngineWidgets")

from light_common import qapp  # noqa: E402,F401  (fixture)
from test_almanac_panel import _Info, js, pump, wait_for  # noqa: E402
from test_tools_common import no_real_os, tree  # noqa: E402,F401  (fixtures)

import audit  # noqa: E402
import panels  # noqa: E402
import tasks_ui as ui  # noqa: E402
import tools  # noqa: E402
import tools.notes as notes  # noqa: E402

tools.load_all()
ROOT = Path(__file__).resolve().parents[1]
STATUS = "(document.getElementById('status') || {}).textContent"
CONNECTED = "Saved in your Zynx to-do list"
TODAY = date.today()


@pytest.fixture(autouse=True)
def clean(qapp, tree, monkeypatch):
    from PySide6.QtCore import QEvent

    monkeypatch.setattr(panels, "CALENDAR_VIEW", "web")
    monkeypatch.setattr(panels, "TODO_VIEW", "web")
    panels.close_all()
    yield
    panels.close_all()
    qapp.sendPostedEvents(None, QEvent.DeferredDelete)


def open_window(qapp, name: str = "todo"):
    assert panels.show_panel(name) is True
    w = panels.open_panels()[name]
    wait_for(qapp, lambda: js(qapp, w, STATUS) in (CONNECTED, "Saved in your Zynx calendar"), "the page to connect to Zynx")
    return w


def rows():
    with notes._db() as con:
        return [dict(r) for r in con.execute("SELECT * FROM todos ORDER BY id")]


def count(qapp, w, selector: str):
    return js(qapp, w, f"document.querySelectorAll({selector!r}).length")


def next_friday() -> date:
    return TODAY + timedelta(days=((4 - TODAY.weekday()) % 7) or 7)


# ------------------------------------------------------------------ opening

def test_the_window_is_the_almanac_tasks_page_and_shows_what_voice_added(qapp):
    tools.get("add_todo").fn(text="buy milk", list_name="shopping")
    ui.add("Call the bank", TODAY.isoformat(), 1)
    w = open_window(qapp)
    assert type(w).__name__ == "TasksPanel" and w.windowTitle() == "Zynx - To-do" and w.isVisible()
    wait_for(qapp, lambda: count(qapp, w, ".task") == 1, "today's task")
    assert js(qapp, w, "document.querySelector('.task .tx').textContent") == "Call the bank"
    assert js(qapp, w, "document.querySelector('.task').classList.contains('pri')") is True
    assert js(qapp, w, "document.querySelector('.brand').textContent") == "AlmanacTasks"
    js(qapp, w, "document.querySelector('.vbtn[data-v=anytime]').click(); 1")
    wait_for(qapp, lambda: js(qapp, w, "document.querySelector('.task .tx').textContent") == "buy milk", "the voice-added task in Anytime")
    assert js(qapp, w, "document.querySelector('.task .lst').textContent") == "shopping"            # the list voice put it on
    assert w.page.js_errors == []


def test_the_window_can_be_resized_and_has_no_timers_of_its_own(qapp):
    from PySide6.QtCore import QTimer, Qt

    w = open_window(qapp)
    assert w.minimumSize() != w.maximumSize() and w.testAttribute(Qt.WA_DeleteOnClose)
    assert w.findChildren(QTimer) == []


def test_opening_it_again_reuses_the_window_and_reads_the_list_again(qapp):
    w = open_window(qapp)
    assert count(qapp, w, ".task") == 0
    ui.add("Added later", TODAY.isoformat(), 0)
    assert panels.show_panel("to-do list") is True and panels.open_panels()["todo"] is w and len(panels.open_panels()) == 1
    wait_for(qapp, lambda: count(qapp, w, ".task") == 1, "the new task after reopening")


def test_the_calendar_and_the_to_do_window_can_be_open_together_and_closed_separately(qapp):
    cal = open_window(qapp, "calendar")
    todo = open_window(qapp, "todo")
    assert cal is not todo and sorted(panels.open_panels()) == ["calendar", "todo"]
    todo.close()
    from PySide6.QtCore import QEvent

    qapp.sendPostedEvents(None, QEvent.DeferredDelete)
    assert sorted(panels.open_panels()) == ["calendar"]
    assert js(qapp, cal, "typeof window.zynxReload") == "function"                              # the calendar is untouched


# ------------------------------------------------------------------ the page changes the same to-dos

def test_a_task_typed_in_the_window_with_a_day_and_a_bang_is_stored_with_both(qapp):
    w = open_window(qapp)
    js(qapp, w, "var i = document.getElementById('addInput'); i.value = 'call mom fri !'; i.dispatchEvent(new Event('input'));"
                "document.getElementById('add').requestSubmit(); 1")
    wait_for(qapp, lambda: rows(), "the new to-do in the database")
    r = rows()[0]
    assert (r["text"], r["due"], r["pri"], r["list_name"], r["done"]) == ("call mom", next_friday().isoformat(), 1, "todo", 0)
    listed = tools.get("list_todos").fn()
    assert "call mom" in listed.local_view and f"due {next_friday().isoformat()} *" in listed.local_view     # voice sees it
    line = audit.tail(1)[0]
    assert line["tool"] == "todo_window.add" and line["source"] == "todo-window" and line["decision"] == "ran"
    assert line["args"]["title"] == "call mom" and line["args"]["pri"] == 1


def test_ticking_a_task_finishes_it_and_unticking_reopens_it(qapp):
    ui.add("Call the bank", TODAY.isoformat(), 0)
    w = open_window(qapp)
    wait_for(qapp, lambda: count(qapp, w, ".task .bul") == 1, "the task")
    js(qapp, w, "document.querySelector('.task .bul').click(); 1")
    wait_for(qapp, lambda: rows()[0]["done"] == 1, "the task to be finished")
    assert rows()[0]["done_at"] and audit.tail(1)[0]["tool"] == "todo_window.complete"
    assert tools.get("list_todos").fn().local_view == "Your to-do list is empty."                    # voice agrees: nothing open
    js(qapp, w, "document.querySelector('.task .bul').click(); 1")                                  # (it stays in view until you leave it)
    wait_for(qapp, lambda: rows()[0]["done"] == 0, "the task to be reopened")
    assert rows()[0]["done_at"] is None and audit.tail(1)[0]["tool"] == "todo_window.reopen"


def test_editing_a_task_in_the_window_updates_it(qapp):
    ui.add("Call the bank", TODAY.isoformat(), 0)
    w = open_window(qapp)
    wait_for(qapp, lambda: count(qapp, w, ".task .tt") == 1, "the task")
    js(qapp, w, "document.querySelector('.task .tt').click(); 1")
    wait_for(qapp, lambda: js(qapp, w, "(document.getElementById('e-t') || {}).value") == "Call the bank", "the edit form")
    js(qapp, w, "document.getElementById('e-t').value = 'Call the bank about the loan'; document.getElementById('e-d').value = '"
                + (TODAY + timedelta(days=2)).isoformat() + "';"
                "document.querySelector('.edit [data-act=pri]').click(); document.querySelector('.edit').requestSubmit(); 1")
    wait_for(qapp, lambda: rows()[0]["text"] == "Call the bank about the loan", "the edit to be saved")
    r = rows()[0]
    assert (r["due"], r["pri"]) == ((TODAY + timedelta(days=2)).isoformat(), 1) and len(rows()) == 1
    assert audit.tail(1)[0]["tool"] == "todo_window.update"


def test_deleting_a_task_removes_it_and_undo_brings_back_the_same_one(qapp):
    tools.get("add_todo").fn(text="filler")
    ui.add("Call the bank", TODAY.isoformat(), 1)
    made = rows()[1]["created"]
    w = open_window(qapp)
    wait_for(qapp, lambda: count(qapp, w, ".task .del") == 1, "the task")
    js(qapp, w, "document.querySelector('.task .del').click(); 1")
    wait_for(qapp, lambda: [r["text"] for r in rows()] == ["filler"], "the task to be deleted")
    assert audit.tail(1)[0]["tool"] == "todo_window.remove"
    wait_for(qapp, lambda: js(qapp, w, "document.getElementById('toast').hidden") is False, "the undo toast")
    js(qapp, w, "document.getElementById('toastUndo').click(); 1")
    wait_for(qapp, lambda: len(rows()) == 2, "the task to come back")
    back = rows()[1]
    assert (back["id"], back["text"], back["pri"], back["created"]) == (2, "Call the bank", 1, made)
    assert audit.tail(1)[0]["tool"] == "todo_window.restore"


def test_delete_all_finished_in_the_logbook_and_undo(qapp):
    for n in ("one", "two"):
        ui.add(n, "", 0)
    for i in (1, 2):
        ui.save({"id": str(i), "t": "x", "due": "", "pri": 0, "done": True, "at": 1_700_000_000_000 + i, "ord": i})
    ui.add("still open", "", 0)
    w = open_window(qapp)
    js(qapp, w, "document.querySelector('.vbtn[data-v=logbook]').click(); 1")
    wait_for(qapp, lambda: count(qapp, w, ".task") == 2, "the finished tasks")
    js(qapp, w, "document.getElementById('clearDone').click(); 1")
    wait_for(qapp, lambda: [r["text"] for r in rows()] == ["still open"], "the finished tasks to be deleted")
    assert audit.tail(1)[0]["tool"] == "todo_window.clear_done"
    wait_for(qapp, lambda: js(qapp, w, "document.getElementById('toast').hidden") is False, "the undo toast")
    js(qapp, w, "document.getElementById('toastUndo').click(); 1")
    wait_for(qapp, lambda: len(rows()) == 3, "the finished tasks to come back")
    assert sorted(r["done"] for r in rows()) == [0, 1, 1]


def test_dragging_a_task_onto_a_view_moves_it_by_saving_its_new_date(qapp):
    ui.add("Call the bank", "", 0)
    w = open_window(qapp)
    js(qapp, w, "document.querySelector('.vbtn[data-v=anytime]').click(); 1")
    wait_for(qapp, lambda: count(qapp, w, ".task") == 1, "the task in Anytime")
    # (what the drop onto "Today" does: the page saves the task with today's date)
    js(qapp, w, "document.querySelector('.task').dispatchEvent(new DragEvent('dragstart', {bubbles: true, dataTransfer: new DataTransfer()}));"
                "var d = new DataTransfer(); var b = document.querySelector('.vbtn[data-v=today]');"
                "b.dispatchEvent(new DragEvent('dragover', {bubbles: true, cancelable: true, dataTransfer: d}));"
                "b.dispatchEvent(new DragEvent('drop', {bubbles: true, cancelable: true, dataTransfer: d})); 1")
    wait_for(qapp, lambda: rows()[0]["due"] == TODAY.isoformat(), "the task to get today's date")


def test_a_title_made_of_html_is_drawn_as_plain_text(qapp):
    evil = '<img src=x onerror="document.title=\'pwned\'"><b>bold</b>'
    ui.add(evil, TODAY.isoformat(), 0)
    w = open_window(qapp)
    wait_for(qapp, lambda: count(qapp, w, ".task") == 1, "the task")
    assert js(qapp, w, "document.querySelectorAll('.task img, .task b').length") == 0
    assert js(qapp, w, "document.querySelector('.task .tx').textContent") == evil
    assert js(qapp, w, "document.title") == "Almanac Tasks"
    assert w.page.js_errors == []


def test_changes_made_while_a_save_is_in_flight_are_not_overwritten_by_an_older_read(qapp):
    ui.add("Call the bank", TODAY.isoformat(), 0)
    w = open_window(qapp)
    wait_for(qapp, lambda: count(qapp, w, ".task .bul") == 1, "the task")
    # a read is started, then the task is ticked before the read comes back: the tick must win
    js(qapp, w, "window.zynxReload(); document.querySelector('.task .bul').click(); 1")
    wait_for(qapp, lambda: rows()[0]["done"] == 1, "the tick to be saved")
    pump(qapp, 0.5)
    assert js(qapp, w, "document.querySelector('.task').classList.contains('done')") is True


# ------------------------------------------------------------------ the bridge itself

def test_every_bridge_slot_answers_json_and_never_raises_on_nonsense(qapp):
    w = open_window(qapp)
    b = w.bridge
    for call in (lambda: b.add("", "no", 3), lambda: b.add("x", "2026-13-40", 0), lambda: b.save("{not json"), lambda: b.save("[]"),
                 lambda: b.save('{"id": "7", "t": "x"}'), lambda: b.remove(0), lambda: b.remove(99999), lambda: b.clear_done("nope"),
                 lambda: b.clear_done("{}"), lambda: b.restore_many("nope"), lambda: b.restore_many('{"a": 1}')):
        r = json.loads(call())
        assert r["ok"] is False and isinstance(r["error"], str) and r["error"]
    assert rows() == []
    ok = json.loads(b.add("Fine", TODAY.isoformat(), 1))
    assert ok["ok"] and len(rows()) == 1
    saved = json.loads(b.save(json.dumps({"id": str(ok["id"]), "t": "Fine", "due": "", "pri": 1, "done": True, "at": 1_700_000_000_000, "ord": 1})))
    assert saved["ok"] and saved["action"] == "complete"
    assert json.loads(b.tasks())["ok"] and json.loads(b.remove(ok["id"]))["ok"]
    tools_seen = [x["tool"] for x in audit.tail(10) if x["tool"].startswith("todo_window.")]
    assert tools_seen[-3:] == ["todo_window.add", "todo_window.complete", "todo_window.remove"]


def test_a_bridge_failure_is_an_error_answer_not_an_exception(qapp, monkeypatch):
    w = open_window(qapp)
    monkeypatch.setattr(ui, "tasks", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    assert json.loads(w.bridge.tasks()) == {"ok": False, "error": "Zynx could not do that."}


def test_a_failing_audit_write_does_not_stop_the_change(qapp, monkeypatch):
    w = open_window(qapp)
    monkeypatch.setattr(audit, "append", lambda e: (_ for _ in ()).throw(OSError("disk full")))
    assert json.loads(w.bridge.add("Fine", "", 0))["ok"] and len(rows()) == 1


def test_the_to_do_page_is_as_closed_as_the_calendar_page(qapp):
    w = open_window(qapp)
    for url, blocked in (("https://fonts.googleapis.com/css2", True), ("http://127.0.0.1:8765/x", True), ("file:///C:/Windows/win.ini", True),
                         ("data:font/woff2;base64,AAAA", False)):
        info = _Info(url)
        w.blocker.interceptRequest(info)
        assert info.blocked is blocked
    html = (ROOT / "assets" / "almanac" / "tasks.html").read_text(encoding="utf-8")
    assert "googleapis" not in html and "gstatic" not in html and "https://" not in html and "connect-src 'none'" in html
    assert "window.claude" not in html


# ------------------------------------------------------------------ the fallback

def test_when_the_web_view_cannot_start_the_plain_checklist_opens_instead(qapp, monkeypatch):
    import almanac_panel

    monkeypatch.setattr(panels, "_almanac_cls", {})
    monkeypatch.setattr(almanac_panel, "build", lambda *a: (_ for _ in ()).throw(RuntimeError("no web engine here")))
    tools.get("add_todo").fn(text="buy milk")
    assert panels.show_panel("todo") is True
    w = panels.open_panels()["todo"]
    assert type(w).__name__ == "TodoPanel" and w.list.item(0).text() == "buy milk"


def test_the_list_view_can_be_chosen(qapp, monkeypatch):
    monkeypatch.setattr(panels, "TODO_VIEW", "list")
    assert panels.show_panel("todo")
    assert type(panels.open_panels()["todo"]).__name__ == "TodoPanel"
