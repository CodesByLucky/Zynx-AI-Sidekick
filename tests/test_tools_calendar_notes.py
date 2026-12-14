"""Calendar, notes and to-dos (private tools).

Each test uses its own zynx.db and notes folder under tmp_path.
"""
from __future__ import annotations

import sqlite3
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_tools_common import no_real_os, tree  # noqa: E402,F401  (fixtures)

import tools  # noqa: E402
import tools.calendar as cal  # noqa: E402
import tools.notes as notes  # noqa: E402

TODAY = date(2026, 10, 26)       # a Monday


@pytest.fixture(autouse=True)
def fixed_today(monkeypatch):
    monkeypatch.setattr(cal, "_today", lambda: TODAY)


def call(_tool: str, **kw):
    return tools.get(_tool).fn(**kw)


# ------------------------------------------------------------------ calendar

def test_add_all_day_birthday_that_repeats_yearly(tree):
    r = call("add_event", title="Mom's birthday", start="2026-11-14", all_day=True, rrule="FREQ=YEARLY")
    assert r.ok and "#1" in r.cloud_view
    assert "Mom" not in r.cloud_view and "Mom's birthday" in r.local_view         # private: title is local only
    r = call("list_events", start="2026-11-01", end="2026-11-30")
    assert r.ok and r.cloud_view == "1 event in that range (ids 1)." and "Mom" not in r.cloud_view
    assert "all day: Mom's birthday (repeats) [#1]" in r.local_view and "Sat 14 Nov" in r.local_view
    assert "1 event" in call("list_events", start="2027-11-01", end="2027-11-30").cloud_view    # next year too
    assert "0 events" in call("list_events", start="2026-12-01", end="2026-12-31").cloud_view
    assert "0 events" in call("list_events", start="2026-11-15", end="2026-11-30").cloud_view


def test_agenda_for_a_day_counts_in_cloud_view_titles_local(tree):
    call("add_event", title="Dentist", start="2026-10-26T15:30", end="2026-10-26T16:30")
    call("add_event", title="Pay rent", start="2026-10-26", all_day=True)
    call("add_event", title="Tomorrow thing", start="2026-10-27T09:00")
    r = call("agenda", day="today")
    assert r.ok and r.cloud_view == "2 events today (ids 1, 2)."
    assert "Dentist" not in r.cloud_view and "Pay rent" not in r.cloud_view
    assert "3:30 PM: Dentist" in r.local_view and "all day: Pay rent" in r.local_view and "Tomorrow" not in r.local_view
    r = call("agenda", day="tomorrow")
    assert r.cloud_view == "1 event tomorrow (ids 3)." and "9:00 AM: Tomorrow thing" in r.local_view
    assert "0 events" in call("agenda", day="2026-12-25").cloud_view
    assert call("agenda").cloud_view.startswith("2 events today")                     # default day
    assert not call("agenda", day="whenever the moon").ok
    assert "Nothing on your calendar" in cal.agenda_text("2026-12-25")


def test_weekly_recurrence_expands_inside_the_window_only(tree):
    r = call("add_event", title="Gym", start="2026-10-19T07:00", end="2026-10-19T08:00", rrule="FREQ=WEEKLY;BYDAY=MO")
    assert r.ok
    r = call("list_events", start="2026-10-26", end="2026-11-15")
    assert r.cloud_view.startswith("3 events")                                          # 26 Oct, 2 Nov, 9 Nov
    lines = r.local_view.splitlines()
    assert [l.split(",")[0] for l in lines] == ["Mon 26 Oct", "Mon 02 Nov", "Mon 09 Nov"]
    assert "7:00 AM: Gym (repeats)" in lines[0]
    assert "0 events" in call("list_events", start="2026-10-20", end="2026-10-25").cloud_view   # before the next Monday
    assert "0 events" in call("list_events", start="2026-10-12", end="2026-10-18").cloud_view   # before the series began


def test_rrule_with_until_and_count(tree):
    call("add_event", title="Course", start="2026-10-26T18:00", rrule="FREQ=DAILY;COUNT=3")
    assert call("list_events", start="2026-10-26", end="2026-11-30").cloud_view.startswith("3 events")
    call("add_event", title="Sprint", start="2026-10-26T10:00", rrule="FREQ=DAILY;UNTIL=20261028T235959")
    assert call("agenda", day="2026-10-28").cloud_view.startswith("2 events")


@pytest.mark.parametrize("rule", [
    "FREQ=SECONDLY", "FREQ=MINUTELY", "FREQ=HOURLY;INTERVAL=1", "garbage", "FREQ=WEEKLY\nDTSTART:20000101T000000",
    "FREQ=WEEKLY;DTSTART=20000101", "FREQ=FORTNIGHTLY", "BYDAY=MO", "FREQ=DAILY;" + "X" * 300, "RRULE:FREQ=",
])
def test_bad_or_expensive_rrules_are_refused(tree, rule):
    r = call("add_event", title="x", start="2026-10-26T10:00", rrule=rule)
    assert not r.ok
    assert call("list_events").cloud_view.startswith("0 events")


def test_event_validation(tree):
    assert not call("add_event", title="", start="2026-10-26").ok
    assert not call("add_event", title="x", start="not a date at all").ok
    assert not call("add_event", title="x", start="2026-10-26T10:00", end="nonsense").ok
    assert not call("add_event", title="x", start="2026-10-26T10:00", end="2026-10-26T09:00").ok
    assert not call("list_events", start="junk").ok
    assert not call("list_events", start="2026-10-26", end="2026-10-20").ok


def test_natural_ish_dates_are_accepted(tree):
    assert call("add_event", title="Meeting", start="Fri 3pm").ok
    assert call("add_event", title="Other", start="14 Nov 2026 10:30").ok
    r = call("list_events", start="2026-10-26", end="2026-11-30")
    assert r.cloud_view.startswith("2 events")


def test_multi_day_all_day_event_end_date_is_inclusive(tree):
    call("add_event", title="Trip", start="2026-11-02", end="2026-11-04", all_day=True)
    for d, n in (("2026-11-01", 0), ("2026-11-02", 1), ("2026-11-03", 1), ("2026-11-04", 1), ("2026-11-05", 0)):
        assert call("agenda", day=d).cloud_view.startswith(f"{n} event"), d


def test_timed_event_overlapping_midnight_shows_on_both_days(tree):
    call("add_event", title="Night shift", start="2026-10-26T22:00", end="2026-10-27T06:00")
    assert call("agenda", day="2026-10-26").cloud_view.startswith("1 event")
    assert call("agenda", day="2026-10-27").cloud_view.startswith("1 event")
    assert call("agenda", day="2026-10-28").cloud_view.startswith("0 event")


def test_delete_event_is_confirm_private_and_works(tree):
    spec = tools.get("delete_event")
    assert spec.tier == tools.Tier.CONFIRM and spec.private
    call("add_event", title="Secret meeting", start="2026-10-26T10:00")
    r = call("delete_event", id=1)
    assert r.ok and "Secret meeting" not in r.cloud_view and "Secret meeting" in r.local_view
    assert not call("delete_event", id=1).ok and not call("delete_event", id=999).ok
    assert call("agenda").cloud_view.startswith("0 events")


def test_all_calendar_tools_are_private_and_cloud_views_never_contain_titles(tree):
    title = "ZEBRA-CONFIDENTIAL-TITLE"
    for n in ("add_event", "list_events", "delete_event", "agenda"):
        assert tools.get(n).private
    views = [call("add_event", title=title, start="2026-10-26T11:00").cloud_view,
             call("list_events").cloud_view, call("agenda").cloud_view, call("agenda", day="today").cloud_view,
             call("delete_event", id=1).cloud_view]
    assert all(title not in v for v in views)
    assert title in call("add_event", title=title, start="2026-10-26T11:00").local_view


def test_events_table_schema_and_sql_injection_is_inert(tree):
    r = call("add_event", title="x'); DROP TABLE events;--", start="2026-10-26T10:00")
    assert r.ok
    con = sqlite3.connect(tree.data / "zynx.db")
    assert con.execute("SELECT count(*) FROM events").fetchone()[0] == 1
    cols = [c[1] for c in con.execute("PRAGMA table_info(events)")]
    assert {"id", "title", "start", "end", "all_day", "rrule"} <= set(cols)
    con.close()


def test_calendar_db_lives_in_data_dir_and_is_created_on_first_use(tree):
    assert not (tree.data / "zynx.db").exists()
    assert call("agenda").ok
    assert (tree.data / "zynx.db").exists()


# ------------------------------------------------------------------ notes

def test_add_note_writes_markdown_and_indexes_it(tree):
    r = call("add_note", text="ask HR about joining date\nand the laptop", title="HR")
    assert r.ok and r.cloud_view == "Saved note #1." and "HR" in r.local_view
    md = list(tree.notes.glob("0001_*.md"))
    assert len(md) == 1 and md[0].name == "0001_hr.md"
    body = md[0].read_text(encoding="utf-8")
    assert body.startswith("# HR") and "ask HR about joining date" in body
    con = sqlite3.connect(tree.data / "zynx.db")
    row = con.execute("SELECT title, path FROM notes_index WHERE id = 1").fetchone()
    assert row == ("HR", "0001_hr.md")
    con.close()


def test_note_titles_cannot_escape_the_notes_folder(tree):
    r = call("add_note", text="x", title="..\\..\\..\\evil")
    assert r.ok
    files = [p for p in tree.data.rglob("*.md")]
    assert files and all(p.resolve().is_relative_to(tree.notes.resolve()) for p in files)
    r = call("add_note", text="y", title="C:\\Windows\\System32\\pwn")
    assert all(p.resolve().is_relative_to(tree.notes.resolve()) for p in tree.data.rglob("*.md"))
    assert not (tree.root / "evil.md").exists()


def test_search_notes_cloud_view_is_counts_and_ids_only(tree):
    call("add_note", text="my passport number is A1234567", title="Passport")
    call("add_note", text="buy milk and eggs", title="Shopping")
    call("add_note", text="renew passport in March", title="Renewal")
    r = call("search_notes", query="passport")
    assert r.ok and r.cloud_view == "2 notes match (ids 3, 1)."
    assert "A1234567" not in r.cloud_view and "Passport" not in r.cloud_view
    assert "Passport" in r.local_view and "A1234567" in r.local_view
    assert "1 note match" in call("search_notes", query="passport march").cloud_view          # all words must match
    assert "0 notes" in call("search_notes", query="nonexistent").cloud_view
    assert call("search_notes", query="  ").cloud_view == "3 notes match (ids 3, 2, 1)."      # no query: the latest


def test_a_whole_request_passed_as_the_query_still_finds_the_notes(tree):
    """A small local model often passes the user's sentence itself: the filler words must not have to match."""
    call("add_note", text="buy milk and eggs", title="Shopping")
    call("add_note", text="book the trip to Goa", title="Trip")
    assert call("search_notes", query="summarise your notes").cloud_view == "2 notes match (ids 2, 1)."
    assert call("search_notes", query="Show me all my notes.").cloud_view == "2 notes match (ids 2, 1)."
    assert call("search_notes", query="summarise my notes about the trip").cloud_view == "1 note match (ids 2)."
    assert call("search_notes").ok                                                            # query is optional


def test_search_treats_like_wildcards_literally(tree):
    call("add_note", text="100% sure", title="pct")
    call("add_note", text="under_score", title="us")
    call("add_note", text="plain text", title="plain")
    assert "1 note match" in call("search_notes", query="%").cloud_view
    assert "1 note match" in call("search_notes", query="_").cloud_view
    assert "0 notes" in call("search_notes", query="\\").cloud_view


def test_add_note_validation_and_size_cap(tree):
    assert not call("add_note", text="   ").ok
    r = call("add_note", text="z" * 50000)
    assert r.ok
    assert len(next(tree.notes.glob("*.md")).read_text()) < notes.MAX_NOTE + 200


# ------------------------------------------------------------------ to-dos

def test_todo_lifecycle(tree):
    r = call("add_todo", text="milk", list_name="Shopping")
    assert r.ok and r.cloud_view == "Added to-do #1." and "milk" not in r.cloud_view
    call("add_todo", text="call plumber")
    call("add_todo", text="eggs", list_name="shopping")
    r = call("list_todos")
    assert r.cloud_view == "3 open to-dos (ids 1, 3, 2)." and "milk" not in r.cloud_view
    assert "#1 [ ] milk (shopping)" in r.local_view and "#2 [ ] call plumber" in r.local_view
    assert call("list_todos", list_name="shopping").cloud_view.startswith("2 open")
    r = call("complete_todo", id=1)
    assert r.ok and "milk" not in r.cloud_view and "milk" in r.local_view
    assert call("list_todos").cloud_view.startswith("2 open")
    assert call("list_todos", show_done=True).cloud_view.startswith("3 to-dos")
    assert "#1 [x] milk" in call("list_todos", show_done=True).local_view
    assert not call("complete_todo", id=1).ok                                # already done
    assert not call("complete_todo", id=99).ok


def test_complete_todo_by_text(tree):
    call("add_todo", text="buy milk")
    call("add_todo", text="buy bread")
    call("add_todo", text="call mom")
    assert not call("complete_todo", text="buy").ok                          # ambiguous
    assert call("complete_todo", text="mom").ok
    assert not call("complete_todo", text="nothing like this").ok
    assert not call("complete_todo").ok
    assert call("list_todos").cloud_view.startswith("2 open")


def test_todos_are_mirrored_to_a_readable_markdown_file(tree):
    call("add_todo", text="milk", list_name="shopping")
    call("add_todo", text="file taxes")
    call("complete_todo", id=2)
    md = (tree.notes / "todos.md").read_text(encoding="utf-8")
    assert "## shopping" in md and "- [ ] milk" in md and "- [x] file taxes" in md and "## todo" in md


def test_empty_todo_list_and_validation(tree):
    assert call("list_todos").cloud_view == "0 to-dos."
    assert not call("add_todo", text="  ").ok


def test_notes_tools_are_all_private_safe_tier():
    for n in ("add_note", "search_notes", "add_todo", "list_todos", "complete_todo"):
        s = tools.get(n)
        assert s.private and s.tier == tools.Tier.SAFE and s.group == "notes"


def test_calendar_and_notes_share_one_db_without_clashing(tree):
    call("add_event", title="e", start="2026-10-26T10:00")
    call("add_note", text="n")
    call("add_todo", text="t")
    con = sqlite3.connect(tree.data / "zynx.db")
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()
    assert {"events", "notes_index", "todos"} <= tables
