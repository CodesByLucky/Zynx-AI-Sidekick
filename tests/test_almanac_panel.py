"""The calendar window (almanac_panel.py): the owner's Almanac page in an embedded web view, on Qt's offscreen platform.

Real QtWebEngine and real SQLite under tmp_path; nothing is shown on a real screen and nothing leaves the PC. Each test that opens the
window waits for the page to connect to Zynx (a Chromium helper process starts, so these are the slowest panel tests).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("PySide6.QtWebEngineWidgets")

from light_common import qapp  # noqa: E402,F401  (fixture)
from test_tools_common import no_real_os, tree  # noqa: E402,F401  (fixtures)

import audit  # noqa: E402
import calendar_ui as ui  # noqa: E402
import panels  # noqa: E402
import tools  # noqa: E402
import tools.calendar as cal  # noqa: E402

tools.load_all()
ROOT = Path(__file__).resolve().parents[1]
STATUS = "(document.getElementById('status') || {}).textContent"          # (safe on the blank page shown before the page loads)
CONNECTED = "Saved in your Zynx calendar"
TODAY = date.today()


@pytest.fixture(autouse=True)
def clean(qapp, tree, monkeypatch):
    from PySide6.QtCore import QEvent

    monkeypatch.setattr(panels, "CALENDAR_VIEW", "web")
    panels.close_all()
    yield
    panels.close_all()
    qapp.sendPostedEvents(None, QEvent.DeferredDelete)


def pump(qapp, seconds: float = 0.05) -> None:
    from PySide6.QtCore import QEventLoop

    qapp.processEvents(QEventLoop.AllEvents, int(seconds * 1000))
    time.sleep(0.005)


def js(qapp, w, code: str, timeout: float = 15.0):
    """Run JavaScript in the window's page and return its (JSON-able) result."""
    box: dict = {}
    w.page.runJavaScript(code, lambda r: box.setdefault("v", r))
    end = time.monotonic() + timeout
    while "v" not in box and time.monotonic() < end:
        pump(qapp)
    assert "v" in box, f"no answer from the page for: {code[:80]}"
    return box["v"]


def wait_for(qapp, fn, what: str, timeout: float = 20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = fn()
        if v:
            return v
        pump(qapp)
    raise AssertionError(f"timed out waiting for {what}")


def open_window(qapp):
    assert panels.show_panel("calendar") is True
    w = panels.open_panels()["calendar"]
    wait_for(qapp, lambda: js(qapp, w, STATUS) == CONNECTED, "the page to connect to Zynx")
    return w


def rows():
    with cal.connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM events ORDER BY id")]


def add_by_voice(title: str, day: date, clock: str = "", **kw):
    start = f"{day.isoformat()}T{clock}" if clock else day.isoformat()
    return tools.get("add_event").fn(title=title, start=start, all_day=not clock, **kw)


# ------------------------------------------------------------------ opening

def test_the_window_is_the_almanac_page_and_shows_what_voice_added(qapp):
    add_by_voice("Dentist", TODAY, "15:30")
    add_by_voice("Mom's birthday", TODAY + timedelta(days=1))
    w = open_window(qapp)
    assert type(w).__name__ == "CalendarPanel" and w.windowTitle() == "Zynx - Calendar" and w.isVisible()
    wait_for(qapp, lambda: js(qapp, w, "document.querySelectorAll('.item').length") == 1, "today's entry in the day sheet")
    assert js(qapp, w, "document.querySelector('.item .tt').textContent") == "Dentist"
    assert js(qapp, w, "document.querySelector('.item .tm').textContent") == "15:30"
    assert js(qapp, w, "document.querySelector('.brand').textContent") == "Almanac"
    assert js(qapp, w, "typeof window.zynxReload") == "function"
    assert w.page.js_errors == []


def test_the_window_can_be_resized_and_has_no_timers_of_its_own(qapp):
    from PySide6.QtCore import QTimer, Qt

    w = open_window(qapp)
    assert w.minimumSize() != w.maximumSize() and w.testAttribute(Qt.WA_DeleteOnClose)
    assert not w.windowFlags() & Qt.WindowStaysOnTopHint and not w.windowFlags() & Qt.FramelessWindowHint
    assert w.findChildren(QTimer) == []                                      # nothing is polled


def test_opening_it_again_reuses_the_window_and_reads_the_calendar_again(qapp):
    w = open_window(qapp)
    assert js(qapp, w, "document.querySelectorAll('.ev').length") == 0
    add_by_voice("Added later", TODAY, "10:00")
    assert panels.show_panel("my calendar") is True and panels.open_panels()["calendar"] is w and len(panels.open_panels()) == 1
    wait_for(qapp, lambda: js(qapp, w, "document.querySelectorAll('.ev').length") == 1, "the new entry after reopening")


# ------------------------------------------------------------------ the page changes the same events

def test_an_entry_typed_in_the_window_is_the_same_event_voice_reads_and_leaves_an_audit_line(qapp):
    w = open_window(qapp)
    js(qapp, w, "document.getElementById('fTitle').value = '3pm Dentist'; document.getElementById('tag2').checked = true;"
                "document.getElementById('form').requestSubmit(); 1")
    wait_for(qapp, lambda: rows(), "the new event in the database")
    r = rows()[0]
    assert (r["title"], r["start"], r["all_day"], r["tag"]) == ("Dentist", f"{TODAY.isoformat()}T15:00", 0, 2)     # "3pm" read as the time
    listed = tools.get("list_events").fn(start=TODAY.isoformat(), end=TODAY.isoformat())
    assert "Dentist" in listed.local_view and "Dentist" not in listed.cloud_view
    line = audit.tail(1)[0]
    assert line["tool"] == "calendar_window.add" and line["source"] == "calendar-window" and line["decision"] == "ran"
    assert line["args"]["title"] == "Dentist" and line["args"]["time"] == "15:00"
    wait_for(qapp, lambda: js(qapp, w, "document.querySelectorAll('.item').length") == 1, "the entry in the day sheet")


def test_editing_an_entry_in_the_window_updates_the_event(qapp):
    add_by_voice("Dentist", TODAY, "15:30", )
    w = open_window(qapp)
    wait_for(qapp, lambda: js(qapp, w, "document.querySelectorAll('.item button').length") == 1, "the entry")
    js(qapp, w, "document.querySelector('.item button').click(); 1")
    assert js(qapp, w, "document.getElementById('fTitle').value") == "Dentist"
    js(qapp, w, "document.getElementById('fTitle').value = 'Dentist and hygienist'; document.getElementById('fTime').value = '16:45';"
                "document.getElementById('tag3').checked = true; document.getElementById('form').requestSubmit(); 1")
    wait_for(qapp, lambda: rows()[0]["title"] == "Dentist and hygienist", "the edit to be saved")
    r = rows()[0]
    assert (r["start"], r["tag"]) == (f"{TODAY.isoformat()}T16:45", 3) and len(rows()) == 1
    assert audit.tail(1)[0]["tool"] == "calendar_window.update"


def test_deleting_in_the_window_removes_the_event_and_undo_brings_it_back(qapp):
    add_by_voice("Dentist", TODAY, "15:30")
    w = open_window(qapp)
    wait_for(qapp, lambda: js(qapp, w, "document.querySelectorAll('.item button').length") == 1, "the entry")
    js(qapp, w, "document.querySelector('.item button').click(); document.getElementById('fDelete').click(); 1")
    wait_for(qapp, lambda: rows() == [], "the event to be deleted")
    assert audit.tail(1)[0]["tool"] == "calendar_window.remove"
    wait_for(qapp, lambda: js(qapp, w, "document.getElementById('toast').hidden") is False, "the undo toast")
    js(qapp, w, "document.getElementById('toastUndo').click(); 1")
    wait_for(qapp, lambda: len(rows()) == 1, "the event to come back")
    assert (rows()[0]["title"], rows()[0]["start"]) == ("Dentist", f"{TODAY.isoformat()}T15:30")
    assert audit.tail(1)[0]["tool"] == "calendar_window.restore"


def test_a_repeating_entry_shows_a_repeats_label_and_cannot_be_dragged(qapp):
    tools.get("add_event").fn(title="Gym", start=f"{TODAY.isoformat()}T07:00", rrule="FREQ=DAILY")
    w = open_window(qapp)
    wait_for(qapp, lambda: js(qapp, w, "document.querySelectorAll('.ev').length") >= 1, "the repeats")
    assert js(qapp, w, "document.querySelector('.ev').getAttribute('draggable')") == "false"
    assert js(qapp, w, "document.querySelector('.item .rp').textContent") == "repeats"


def test_a_title_made_of_html_is_drawn_as_plain_text(qapp):
    evil = '<img src=x onerror="document.title=\'pwned\'"><b>bold</b>'
    ui.add(evil, TODAY.isoformat(), "09:00", 0)
    w = open_window(qapp)
    wait_for(qapp, lambda: js(qapp, w, "document.querySelectorAll('.ev').length") == 1, "the entry")
    assert js(qapp, w, "document.querySelectorAll('.ev img, .ev b, .item img, .item b').length") == 0
    assert js(qapp, w, "document.querySelector('.item .tt').textContent") == evil
    assert js(qapp, w, "document.title") == "Almanac Calendar"
    assert w.page.js_errors == []


# ------------------------------------------------------------------ the bridge itself (what the page can ask Zynx)

def test_every_bridge_slot_answers_json_and_never_raises_on_nonsense(qapp):
    w = open_window(qapp)
    b = w.bridge
    for call in (lambda: b.entries("x", "y"), lambda: b.add("", "no", "no", 5), lambda: b.update(0, "", "", 0), lambda: b.move(-1, "bad"),
                 lambda: b.remove(99999), lambda: b.restore("{not json"), lambda: b.restore('{"title":1}'), lambda: b.restore("[]")):
        r = json.loads(call())
        assert r["ok"] is False and isinstance(r["error"], str) and r["error"]
    assert rows() == []
    ok = json.loads(b.add("Fine", TODAY.isoformat(), "", 1))
    assert ok["ok"] and len(rows()) == 1
    assert json.loads(b.move(ok["eid"], (TODAY + timedelta(days=2)).isoformat()))["ok"]
    snap = json.loads(b.remove(ok["eid"]))
    assert snap["ok"] and json.loads(b.restore(json.dumps(snap["snapshot"])))["ok"]
    tools_seen = [x["tool"] for x in audit.tail(8) if x["tool"].startswith("calendar_window.")]
    assert tools_seen[-4:] == ["calendar_window.add", "calendar_window.move", "calendar_window.remove", "calendar_window.restore"]


def test_a_bridge_failure_is_an_error_answer_not_an_exception(qapp, monkeypatch):
    w = open_window(qapp)
    monkeypatch.setattr(ui, "entries", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    r = json.loads(w.bridge.entries("2026-11-01", "2026-11-30"))
    assert r == {"ok": False, "error": "Zynx could not do that."}


def test_a_failing_audit_write_does_not_stop_the_change(qapp, monkeypatch):
    w = open_window(qapp)
    monkeypatch.setattr(audit, "append", lambda e: (_ for _ in ()).throw(OSError("disk full")))
    assert json.loads(w.bridge.add("Fine", TODAY.isoformat(), "", 0))["ok"] and len(rows()) == 1


# ------------------------------------------------------------------ what the page cannot do

class _Info:
    def __init__(self, url: str):
        from PySide6.QtCore import QUrl

        self.u, self.blocked = QUrl(url), False

    def requestUrl(self):
        return self.u

    def block(self, value: bool):
        self.blocked = value


@pytest.mark.parametrize("url,blocked", [("https://fonts.googleapis.com/css2", True), ("http://127.0.0.1:8765/x", True), ("ftp://x/y", True),
                                         ("file:///C:/Windows/win.ini", True), ("ws://localhost:9/", True), ("HTTPS://EVIL.example/", True),
                                         ("data:font/woff2;base64,AAAA", False), ("qrc:///qtwebchannel/qwebchannel.js", False),
                                         ("blob:null/1", False)])
def test_every_request_that_would_leave_the_page_is_blocked(qapp, url, blocked):
    w = open_window(qapp)
    info = _Info(url)
    w.blocker.interceptRequest(info)
    assert info.blocked is blocked


def test_the_page_cannot_be_navigated_away_after_it_has_loaded(qapp):
    from PySide6.QtCore import QUrl
    from PySide6.QtWebEngineCore import QWebEnginePage

    w = open_window(qapp)
    for url in ("https://example.com/", "file:///C:/Windows/win.ini", "javascript:alert(1)"):
        assert w.page.acceptNavigationRequest(QUrl(url), QWebEnginePage.NavigationType.NavigationTypeTyped, True) is False
    assert w.page.createWindow(QWebEnginePage.WebWindowType.WebBrowserTab) is None


def test_no_page_can_use_the_network_even_by_script(qapp):
    w = open_window(qapp)
    js(qapp, w, "window.__r = 'pending'; fetch('http://127.0.0.1:1/').then(() => { window.__r = 'reached'; }, () => { window.__r = 'blocked'; }); 1")
    wait_for(qapp, lambda: js(qapp, w, "window.__r") != "pending", "the request to fail")
    assert js(qapp, w, "window.__r") == "blocked"


def test_the_window_uses_an_off_the_record_profile_and_no_web_fonts(qapp):
    w = open_window(qapp)
    assert w.profile.isOffTheRecord()
    html = (ROOT / "assets" / "almanac" / "index.html").read_text(encoding="utf-8")
    assert "googleapis" not in html and "gstatic" not in html and "http://" not in html.replace("http://www.w3.org/2000/svg", "")
    assert "https://" not in html and "Content-Security-Policy" in html and "connect-src 'none'" in html


# ------------------------------------------------------------------ closing, memory and the fallback

def test_closing_destroys_the_window_and_the_browser_helper_process_exits(qapp):
    import psutil
    from shiboken6 import isValid

    w = open_window(qapp)
    me = psutil.Process()
    assert any("WebEngine" in c.name() for c in me.children(recursive=True))
    w.close()
    from PySide6.QtCore import QEvent

    qapp.sendPostedEvents(None, QEvent.DeferredDelete)
    assert panels.open_panels() == {} and not isValid(w)

    def gone() -> bool:
        return not any("WebEngine" in c.name() for c in me.children(recursive=True))
    wait_for(qapp, gone, "the QtWebEngine helper process to exit", timeout=30)
    assert panels.show_panel("calendar") and panels.open_panels()["calendar"] is not w            # a fresh window next time


def test_when_the_web_view_cannot_start_the_plain_list_opens_instead(qapp, monkeypatch):
    import almanac_panel

    monkeypatch.setattr(panels, "_almanac_cls", {})
    monkeypatch.setattr(almanac_panel, "build", lambda *a: (_ for _ in ()).throw(RuntimeError("no web engine here")))
    add_by_voice("Dentist", TODAY, "15:30")
    assert panels.show_panel("calendar") is True
    w = panels.open_panels()["calendar"]
    assert type(w).__name__ == "CalendarPanel" and hasattr(w, "today") and "Dentist" in w.today.item(0).text()


def test_the_list_view_can_be_chosen(qapp, monkeypatch):
    monkeypatch.setattr(panels, "CALENDAR_VIEW", "list")
    assert panels.show_panel("calendar")
    assert hasattr(panels.open_panels()["calendar"], "today")


def test_opening_the_other_panels_never_loads_the_web_engine():
    code = ("import sys; sys.path.insert(0, %r); import panels; panels._widget_classes(); "
            "print(any(m.startswith('PySide6.QtWebEngine') for m in sys.modules))") % str(ROOT)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                         env={**__import__("os").environ, "QT_QPA_PLATFORM": "offscreen"})
    assert out.stdout.strip().splitlines()[-1] == "False", out.stderr[-500:]
