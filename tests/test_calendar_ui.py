"""What the calendar window reads and writes (calendar_ui.py): the same events voice and chat use. No Qt, real SQLite under tmp_path."""
from __future__ import annotations

import sqlite3
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_tools_common import no_real_os, tree  # noqa: E402,F401  (fixtures)

import calendar_ui as ui  # noqa: E402
import tools  # noqa: E402
import tools.calendar as cal  # noqa: E402

tools.load_all()
TODAY = date(2026, 11, 5)


@pytest.fixture(autouse=True)
def fixed_today(monkeypatch):
    monkeypatch.setattr(cal, "_today", lambda: TODAY)


def call(name: str, **kw):
    return tools.get(name).fn(**kw)


def got(first="2026-11-01", last="2026-11-30"):
    r = ui.entries(first, last)
    assert r["ok"], r
    return r["entries"]


def rows():
    with cal.connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM events ORDER BY id")]


# ------------------------------------------------------------------ the same events as voice and chat

def test_an_event_added_by_voice_shows_in_the_window_and_one_added_in_the_window_is_found_by_voice(tree):
    call("add_event", title="Dentist", start="2026-11-14T15:30")
    call("add_event", title="Mom's birthday", start="2026-11-14", all_day=True)
    e = got()
    assert [(x["date"], x["time"], x["title"], x["tag"], x["rep"]) for x in e] == [
        ("2026-11-14", "", "Mom's birthday", 0, False), ("2026-11-14", "15:30", "Dentist", 0, False)]
    assert ui.add("Pay rent", "2026-11-15", "", 2)["ok"]
    r = call("list_events", start="2026-11-15", end="2026-11-15")
    assert r.ok and "Pay rent" in r.local_view and "all day" in r.local_view                       # voice sees it
    assert call("agenda", day="2026-11-15").ok


def test_a_repeating_event_shows_on_every_repeat_with_unique_ids_and_the_rep_flag(tree):
    call("add_event", title="Gym", start="2026-11-02T07:00", rrule="FREQ=WEEKLY;BYDAY=MO,WE")
    e = got()
    assert [x["date"] for x in e] == ["2026-11-02", "2026-11-04", "2026-11-09", "2026-11-11", "2026-11-16", "2026-11-18",
                                      "2026-11-23", "2026-11-25", "2026-11-30"]
    assert all(x["rep"] and x["eid"] == 1 and x["time"] == "07:00" for x in e)
    assert len({x["id"] for x in e}) == len(e)                                   # the page keys on id: one per repeat


def test_a_multi_day_event_shows_on_each_day_with_its_time_on_the_first_only(tree):
    call("add_event", title="Goa trip", start="2026-11-13", end="2026-11-15", all_day=True)
    call("add_event", title="Night shift", start="2026-11-20T22:00", end="2026-11-21T06:00")
    e = got()
    assert [(x["date"], x["title"], x["span"]) for x in e if x["title"] == "Goa trip"] == [
        ("2026-11-13", "Goa trip", True), ("2026-11-14", "Goa trip", True), ("2026-11-15", "Goa trip", True)]
    assert [(x["date"], x["time"]) for x in e if x["title"] == "Night shift"] == [("2026-11-20", "22:00"), ("2026-11-21", "")]
    assert len({x["id"] for x in e}) == len(e)


def test_only_the_asked_days_are_returned_and_a_span_is_clipped_to_them(tree):
    call("add_event", title="Trip", start="2026-11-13", end="2026-11-18", all_day=True)
    assert [x["date"] for x in got("2026-11-15", "2026-11-16")] == ["2026-11-15", "2026-11-16"]
    assert got("2026-11-19", "2026-11-25") == []


@pytest.mark.parametrize("a,b", [("2026-11-30", "2026-11-01"), ("x", "2026-11-01"), ("2026-11-01", None), (None, None), ("2026-13-01", "2026-12-01"),
                                 ("2026-01-01", "2028-01-01"), ("1900-01-01", "1900-01-05"), (5, 6), ("2026-11-01; DROP", "2026-11-02")])
def test_a_bad_range_is_an_error_answer_not_a_crash(tree, a, b):
    r = ui.entries(a, b)
    assert r["ok"] is False and r["error"]


def test_a_broken_database_row_does_not_crash_the_window(tree, monkeypatch):
    call("add_event", title="Fine", start="2026-11-14")
    with cal.connect() as con:
        con.execute("INSERT INTO events (title, start, all_day, created) VALUES ('Bad', 'not a date', 0, 'x')")
    r = ui.entries("2026-11-01", "2026-11-30")
    assert r["ok"] is False and "could not be read" in r["error"]


# ------------------------------------------------------------------ writing

def test_add_stores_a_timed_or_all_day_entry_with_its_colour(tree):
    assert ui.add("Dentist", "2026-11-14", "15:30", 1)["ok"]
    assert ui.add("Birthday", "2026-11-15", "", 3)["ok"]
    r1, r2 = rows()
    assert (r1["title"], r1["start"], r1["all_day"], r1["tag"], r1["end"], r1["rrule"]) == ("Dentist", "2026-11-14T15:30", 0, 1, None, None)
    assert (r2["start"], r2["all_day"], r2["tag"]) == ("2026-11-15T00:00", 1, 3)


@pytest.mark.parametrize("title,day,clock", [("", "2026-11-14", ""), ("   ", "2026-11-14", ""), (None, "2026-11-14", ""),
                                             ("x", "2026-11-31", ""), ("x", "14/11/2026", ""), ("x", None, ""), ("x", "2026-11-14", "25:00"),
                                             ("x", "2026-11-14", "9am"), ("x", "2026-11-14", "12:60"), ("x", "0001-01-01", ""), ("x", "9999-01-01", "")])
def test_add_refuses_what_it_cannot_read(tree, title, day, clock):
    r = ui.add(title, day, clock, 0)
    assert r["ok"] is False and r["error"] and rows() == []


def test_titles_lose_control_characters_and_are_cut_and_the_colour_is_clamped(tree):
    ui.add("a\x00b\nc\x1fd\x7f" + "x" * 500, "2026-11-14", "", 99)
    ui.add("ok", "2026-11-14", "", "banana")
    ui.add("neg", "2026-11-14", "", -1)
    r = rows()
    assert r[0]["title"].startswith("a b c d ") and len(r[0]["title"]) == ui.MAX_TITLE and "\x00" not in r[0]["title"]
    assert [x["tag"] for x in r] == [0, 0, 0]


def test_a_script_in_a_title_is_stored_as_text_only(tree):
    t = '<img src=x onerror="alert(1)"><script>fetch("http://evil")</script>'
    assert ui.add(t, "2026-11-14", "", 0)["ok"]
    assert got()[0]["title"] == t                                                  # data stays data; the page escapes it when drawing


def test_update_changes_title_time_and_colour_and_a_timed_event_keeps_its_length(tree):
    call("add_event", title="Dentist", start="2026-11-14T15:30", end="2026-11-14T16:30")
    assert ui.update(1, "Dentist (moved)", "17:00", 2)["ok"]
    r = rows()[0]
    assert (r["title"], r["start"], r["end"], r["all_day"], r["tag"]) == ("Dentist (moved)", "2026-11-14T17:00", "2026-11-14T18:00", 0, 2)
    assert ui.update("1", "Dentist", "", 0)["ok"]                                  # no time: it becomes all day
    r = rows()[0]
    assert (r["start"], r["end"], r["all_day"]) == ("2026-11-14T00:00", None, 1)
    assert ui.update(1, "Dentist", "08:15", 0)["ok"] and rows()[0]["start"] == "2026-11-14T08:15" and rows()[0]["end"] is None


def test_update_on_a_repeating_event_changes_the_series_and_keeps_its_rule(tree):
    call("add_event", title="Gym", start="2026-11-02T07:00", rrule="FREQ=WEEKLY;BYDAY=MO")
    assert ui.update(1, "Gym class", "08:00", 1)["ok"]
    assert rows()[0]["rrule"] == "FREQ=WEEKLY;BYDAY=MO"
    assert {(x["title"], x["time"], x["tag"]) for x in got()} == {("Gym class", "08:00", 1)}


def test_an_all_day_span_keeps_its_end_when_only_the_title_changes(tree):
    call("add_event", title="Trip", start="2026-11-13", end="2026-11-15", all_day=True)
    assert ui.update(1, "Goa trip", "", 1)["ok"]
    assert len([x for x in got() if x["title"] == "Goa trip"]) == 3


@pytest.mark.parametrize("args", [(999, "x", "", 0), (0, "x", "", 0), (-3, "x", "", 0), ("abc", "x", "", 0), (None, "x", "", 0), (True, "x", "", 0),
                                  (1, "", "", 0), (1, "x", "7pm", 0), ("1; DROP TABLE events", "x", "", 0)])
def test_update_refuses_what_it_cannot_use_and_changes_nothing(tree, args):
    call("add_event", title="Dentist", start="2026-11-14T15:30")
    before = rows()
    assert ui.update(*args)["ok"] is False
    assert rows() == before


def test_move_puts_a_single_event_on_another_day_keeping_time_and_length(tree):
    call("add_event", title="Dentist", start="2026-11-14T15:30", end="2026-11-14T16:30")
    call("add_event", title="Trip", start="2026-11-20", end="2026-11-22", all_day=True)
    assert ui.move(1, "2026-11-17")["ok"] and ui.move(2, "2026-11-25")["ok"]
    a, b = rows()
    assert (a["start"], a["end"]) == ("2026-11-17T15:30", "2026-11-17T16:30")
    assert (b["start"], b["end"], b["all_day"]) == ("2026-11-25T00:00", "2026-11-28T00:00", 1)         # the end moved with it


def test_a_repeating_event_cannot_be_moved_and_a_bad_move_changes_nothing(tree):
    call("add_event", title="Gym", start="2026-11-02T07:00", rrule="FREQ=WEEKLY;BYDAY=MO")
    call("add_event", title="Dentist", start="2026-11-14T15:30")
    before = rows()
    r = ui.move(1, "2026-11-05")
    assert r["ok"] is False and "repeating" in r["error"]
    for args in ((2, "nope"), (2, None), (2, "2026-02-30"), (77, "2026-11-05"), ("x", "2026-11-05")):
        assert ui.move(*args)["ok"] is False
    assert rows() == before


def test_remove_then_restore_brings_back_the_same_event_with_a_new_id(tree):
    call("add_event", title="Gym", start="2026-11-02T07:00", rrule="FREQ=WEEKLY;BYDAY=MO")
    ui.update(1, "Gym", "07:00", 3)
    r = ui.remove(1)
    assert r["ok"] and rows() == [] and r["snapshot"]["rrule"] == "FREQ=WEEKLY;BYDAY=MO" and r["snapshot"]["tag"] == 3
    back = ui.restore(r["snapshot"])
    assert back["ok"] and back["eid"] != 1
    row = rows()[0]
    assert (row["title"], row["start"], row["rrule"], row["tag"]) == ("Gym", "2026-11-02T07:00", "FREQ=WEEKLY;BYDAY=MO", 3)
    assert ui.remove(1)["ok"] is False                                              # the old id is gone for good


@pytest.mark.parametrize("snap", [None, "x", [], {}, {"title": "a"}, {"title": "", "start": "2026-11-02T07:00"}, {"title": "a", "start": "garbage"},
                                  {"title": "a", "start": "2026-11-02T07:00", "end": "2026-11-01T07:00"},
                                  {"title": "a", "start": "2026-11-02T07:00", "rrule": "FREQ=SECONDLY"},
                                  {"title": "a", "start": "2026-11-02T07:00", "rrule": "FREQ=DAILY;DTSTART=19700101"},
                                  {"title": "a", "start": "2026-11-02T07:00", "rrule": 5}])
def test_restore_checks_its_input_like_any_other(tree, snap):
    assert ui.restore(snap)["ok"] is False and rows() == []


def test_removing_one_event_leaves_the_others(tree):
    call("add_event", title="A", start="2026-11-14")
    call("add_event", title="B", start="2026-11-15")
    assert ui.remove(1)["ok"] and [r["title"] for r in rows()] == ["B"]


# ------------------------------------------------------------------ the colour column

def test_a_database_from_before_the_colour_column_is_upgraded_and_keeps_its_events(tree):
    db = tree.data / "zynx.db"
    con = sqlite3.connect(db)
    con.execute('CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, start TEXT NOT NULL, "end" TEXT, '
                "all_day INTEGER NOT NULL DEFAULT 0, rrule TEXT, created TEXT NOT NULL)")
    con.execute("INSERT INTO events (title, start, all_day, created) VALUES ('Old event', '2026-11-14T10:00', 0, 'x')")
    con.commit()
    con.close()
    e = got()
    assert [(x["title"], x["tag"]) for x in e] == [("Old event", 0)]
    assert ui.update(1, "Old event", "10:00", 2)["ok"] and got()[0]["tag"] == 2
    assert call("list_events", start="2026-11-14", end="2026-11-14").ok                 # the tools are unaffected


def test_the_tools_do_not_know_about_colours_and_still_work_on_the_new_table(tree):
    r = call("add_event", title="Plain", start="2026-11-14T09:00")
    assert r.ok and rows()[0]["tag"] == 0
    assert "tag" not in tools.get("add_event").schema["function"]["parameters"]["properties"]
