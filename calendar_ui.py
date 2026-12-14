"""What the calendar window (the Almanac page, ``assets/almanac``) reads and writes. No Qt in here.

The window shows and edits the SAME events the voice, chat and phone commands use (table ``events`` in ``data/zynx.db``,
``tools/calendar.py``): "mark 14 November as Mom's birthday" appears in the window, and an entry added in the window is read
out in the morning brief. Nothing here is a model tool: the owner clicking in their own window is the authority, the way
ticking a to-do in its window is. The panel (``almanac_panel.py``) writes one audit line per change.

Rules every function follows:
  * input comes from a web page, so it is treated as untrusted: dates, times, tag and ids are parsed strictly, titles lose
    control characters and are cut at ``MAX_TITLE``; nothing raises (a bad request is ``{"ok": False, "error": ...}``)
  * a repeating event is ONE row: the window shows every repeat, edits (title, time, colour) and delete apply to the whole
    series, and a single repeat cannot be dragged elsewhere
  * the colour (``tag`` 0 to 3) is the only thing stored that voice and chat never set
"""
from __future__ import annotations

import logging
import re
from datetime import date, datetime, time, timedelta
from typing import Any, Optional

from tools import calendar as cal

log = logging.getLogger("zynx.calendar_ui")

MAX_TITLE = 200               # same as the add_event tool
MAX_SPAN_DAYS = 62            # an event longer than this is shown on its first 62 days only
MAX_RANGE_DAYS = 500          # the most days one ``entries`` call returns
MAX_ENTRIES = 3000
TAGS = (0, 1, 2, 3)

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_CTRL = re.compile(r"[\x00-\x1f\x7f]")


# ------------------------------------------------------------------ parsing (strict)

def _day(s: Any) -> Optional[date]:
    if not isinstance(s, str) or not _DATE.match(s):
        return None
    try:
        d = date.fromisoformat(s)
    except ValueError:
        return None
    return d if 1970 <= d.year <= 2200 else None


def _clock(s: Any) -> Optional[time]:
    """``"15:30"`` -> time, anything else (including "") -> None. Ask ``_has_clock`` first to tell "no time" from a bad one."""
    m = _TIME.match(s) if isinstance(s, str) else None
    return time(int(m.group(1)), int(m.group(2))) if m else None


def _has_clock(s: Any) -> bool:
    return isinstance(s, str) and s.strip() != ""


def _title(s: Any) -> str:
    return _CTRL.sub(" ", s if isinstance(s, str) else "").strip()[:MAX_TITLE]


def _tag(v: Any) -> int:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return 0
    return n if n in TAGS else 0


def _eid(v: Any) -> Optional[int]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if v > 0 else None
    if isinstance(v, str) and v.isdigit() and len(v) < 12:
        return int(v) or None
    return None


def _bad(msg: str) -> dict:
    return {"ok": False, "error": msg}


# ------------------------------------------------------------------ reading

def entries(first: Any, last: Any) -> dict:
    """Every entry on a day from ``first`` to ``last`` (ISO dates, both included), one per day for an event that spans days.

    ``{"ok": True, "entries": [{id, eid, date, time, title, tag, rep, span}, ...]}``. ``id`` is unique per entry (the page
    keys on it); ``eid`` is the event it belongs to; ``time`` is "HH:MM" or "" (all day); ``rep`` marks a repeating event."""
    a, b = _day(first), _day(last)
    if a is None or b is None or b < a:
        return _bad("That date range is not valid.")
    if (b - a).days + 1 > MAX_RANGE_DAYS:
        return _bad("That date range is too long.")
    ws, we = datetime.combine(a, time(0, 0)), datetime.combine(b + timedelta(days=1), time(0, 0))
    out: list[dict] = []
    try:
        with cal.connect() as con:
            rows = con.execute("SELECT * FROM events ORDER BY id").fetchall()
        for row in rows:
            for s, e, r in cal._expand(row, ws, we):
                out.extend(_per_day(s, e, r, a, b))
                if len(out) >= MAX_ENTRIES:
                    break
            if len(out) >= MAX_ENTRIES:
                break
    except Exception:                                    # a damaged row or database: show what there is, never crash the window
        log.warning("could not read the calendar", exc_info=True)
        return _bad("The calendar could not be read.")
    out.sort(key=lambda x: (x["date"], x["time"], x["title"].lower(), x["eid"]))
    return {"ok": True, "entries": out[:MAX_ENTRIES]}


def _per_day(s: datetime, e: datetime, row: Any, first: date, last: date) -> list[dict]:
    all_day = bool(row["all_day"])
    end_day = (e - timedelta(seconds=1)).date() if e > s else s.date()
    end_day = min(end_day, s.date() + timedelta(days=MAX_SPAN_DAYS - 1))
    rep = bool(row["rrule"])
    span = end_day > s.date()
    try:
        tag = _tag(row["tag"])
    except (IndexError, KeyError):
        tag = 0
    out = []
    d = max(s.date(), first)
    while d <= min(end_day, last):
        first_day = d == s.date()
        out.append({
            "id": str(row["id"]) if not (rep or span) else f"{row['id']}#{d.isoformat()}",
            "eid": int(row["id"]),
            "date": d.isoformat(),
            "time": "" if (all_day or not first_day) else s.strftime("%H:%M"),
            "title": str(row["title"]),
            "tag": tag,
            "rep": rep,
            "span": span,
        })
        d += timedelta(days=1)
    return out


# ------------------------------------------------------------------ writing

def add(title: Any, day: Any, clock: Any = "", tag: Any = 0) -> dict:
    """A new single entry on ``day`` (all day when ``clock`` is empty)."""
    t, d = _title(title), _day(day)
    if not t:
        return _bad("The entry needs a title.")
    if d is None:
        return _bad("That date is not valid.")
    if _has_clock(clock):
        c = _clock(clock)
        if c is None:
            return _bad("That time is not valid.")
        start, all_day = datetime.combine(d, c), 0
    else:
        start, all_day = datetime.combine(d, time(0, 0)), 1
    with cal.connect() as con:
        cur = con.execute('INSERT INTO events (title, start, "end", all_day, rrule, created, tag) VALUES (?,?,?,?,?,?,?)',
                          (t, start.isoformat(timespec="minutes"), None, all_day, None,
                           datetime.now().isoformat(timespec="seconds"), _tag(tag)))
        eid = cur.lastrowid
    return {"ok": True, "eid": eid}


def update(eid: Any, title: Any, clock: Any = "", tag: Any = 0) -> dict:
    """Change the title, the time of day and the colour of an event (every repeat of a repeating one)."""
    n, t = _eid(eid), _title(title)
    if n is None:
        return _bad("That entry does not exist.")
    if not t:
        return _bad("The entry needs a title.")
    with cal.connect() as con:
        row = con.execute("SELECT * FROM events WHERE id = ?", (n,)).fetchone()
        if row is None:
            return _bad("That entry does not exist any more.")
        start = datetime.fromisoformat(row["start"])
        end = datetime.fromisoformat(row["end"]) if row["end"] else None
        if _has_clock(clock):
            c = _clock(clock)
            if c is None:
                return _bad("That time is not valid.")
            was_timed = not row["all_day"]
            new_start = datetime.combine(start.date(), c)
            if was_timed and end is not None:
                end = new_start + (end - start)                 # a timed event keeps its length
            elif not was_timed:
                end = None                                      # an all-day span has no clock end
            start, all_day = new_start, 0
        else:
            if not row["all_day"]:                              # timed -> all day
                end = None
            start, all_day = datetime.combine(start.date(), time(0, 0)), 1
        con.execute('UPDATE events SET title=?, start=?, "end"=?, all_day=?, tag=? WHERE id=?',
                    (t, start.isoformat(timespec="minutes"), end.isoformat(timespec="minutes") if end else None,
                     all_day, _tag(tag), n))
    return {"ok": True, "eid": n}


def move(eid: Any, day: Any) -> dict:
    """Put a single (not repeating) event on another day, keeping its time and length."""
    n, d = _eid(eid), _day(day)
    if n is None:
        return _bad("That entry does not exist.")
    if d is None:
        return _bad("That date is not valid.")
    with cal.connect() as con:
        row = con.execute("SELECT * FROM events WHERE id = ?", (n,)).fetchone()
        if row is None:
            return _bad("That entry does not exist any more.")
        if row["rrule"]:
            return _bad("A repeating entry can't be moved here. Ask Zynx to change it.")
        start = datetime.fromisoformat(row["start"])
        shift = datetime.combine(d, start.time()) - start
        end = datetime.fromisoformat(row["end"]) + shift if row["end"] else None
        con.execute('UPDATE events SET start=?, "end"=? WHERE id=?',
                    ((start + shift).isoformat(timespec="minutes"), end.isoformat(timespec="minutes") if end else None, n))
    return {"ok": True, "eid": n}


def remove(eid: Any) -> dict:
    """Delete an event (all its repeats). Returns ``snapshot``: what ``restore`` needs for an Undo."""
    n = _eid(eid)
    if n is None:
        return _bad("That entry does not exist.")
    with cal.connect() as con:
        row = con.execute("SELECT * FROM events WHERE id = ?", (n,)).fetchone()
        if row is None:
            return _bad("That entry does not exist any more.")
        snap = {"title": row["title"], "start": row["start"], "end": row["end"], "all_day": int(row["all_day"]),
                "rrule": row["rrule"], "tag": _tag(row["tag"])}
        con.execute("DELETE FROM events WHERE id = ?", (n,))
    return {"ok": True, "eid": n, "snapshot": snap}


def restore(snap: Any) -> dict:
    """Undo of ``remove``: the event comes back (with a new id). The snapshot is checked like any input."""
    if not isinstance(snap, dict):
        return _bad("There is nothing to restore.")
    t = _title(snap.get("title"))
    try:
        start = datetime.fromisoformat(str(snap.get("start")))
        end = datetime.fromisoformat(str(snap["end"])) if snap.get("end") else None
    except ValueError:
        return _bad("There is nothing to restore.")
    if not t or (end is not None and end < start):
        return _bad("There is nothing to restore.")
    rule = snap.get("rrule")
    if rule:
        if not isinstance(rule, str) or cal._check_rrule(rule, start):
            return _bad("There is nothing to restore.")
        rule = rule.strip().removeprefix("RRULE:")
    else:
        rule = None
    all_day = 1 if snap.get("all_day") else 0
    with cal.connect() as con:
        cur = con.execute('INSERT INTO events (title, start, "end", all_day, rrule, created, tag) VALUES (?,?,?,?,?,?,?)',
                          (t, start.isoformat(timespec="minutes"), end.isoformat(timespec="minutes") if end else None,
                           all_day, rule, datetime.now().isoformat(timespec="seconds"), _tag(snap.get("tag"))))
        eid = cur.lastrowid
    return {"ok": True, "eid": eid}
