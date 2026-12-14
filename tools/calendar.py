"""Own calendar: SQLite events with all-day flags and recurrence.

Events live in ``data/zynx.db`` (table ``events``). Titles are private: a cloud model only ever
gets counts and ids (``cloud_view``); the titles are in ``local_view`` and in the 08:00 agenda that
goes to the toast, the voice and the owner's own Telegram chat. Recurrence uses python-dateutil
rrule strings such as ``FREQ=WEEKLY;BYDAY=MO``. All times are naive local time.
"""
from __future__ import annotations

import contextlib
import logging
import re
import sqlite3
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Optional

from dateutil import parser as dtparser
from dateutil import rrule as rr

import config
from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.calendar")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    start TEXT NOT NULL,
    "end" TEXT,
    all_day INTEGER NOT NULL DEFAULT 0,
    rrule TEXT,
    created TEXT NOT NULL,
    tag INTEGER NOT NULL DEFAULT 0
)
"""
# ``tag`` is the colour (0 to 3) the calendar window shows an entry in; voice and chat never set it. A database made before the
# column existed gets it added in ``connect`` (nothing else about the table changes).
_RRULE_OK = re.compile(r"^(RRULE:)?[A-Za-z0-9=;,:+\-]{3,200}$")
_ALLOWED_FREQ = {"DAILY", "WEEKLY", "MONTHLY", "YEARLY"}   # nothing finer: keeps expansion cheap
MAX_OCCURRENCES = 500


def db_path() -> Path:
    return Path(config.DATA_DIR) / "zynx.db"


@contextlib.contextmanager
def connect():
    """A short-lived connection: commits on success, always closes. Tables are created on first use."""
    p = db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p, timeout=10)
    con.row_factory = sqlite3.Row
    try:
        con.execute(_SCHEMA)
        if not any(c[1] == "tag" for c in con.execute("PRAGMA table_info(events)")):
            con.execute("ALTER TABLE events ADD COLUMN tag INTEGER NOT NULL DEFAULT 0")
        yield con
        con.commit()
    finally:
        con.close()


# ------------------------------------------------------------------ parsing

def _today() -> date:
    return datetime.now().date()


def _parse_dt(s: str) -> Optional[datetime]:
    """Naive local datetime from ISO or a natural-ish string, None when unreadable."""
    s = (s or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        try:
            dt = dtparser.parse(s, default=datetime.combine(_today(), time(0, 0)))
        except (ValueError, OverflowError):
            return None
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


def _parse_day(s: str) -> Optional[date]:
    s = (s or "today").strip().lower()
    today = _today()
    if s in ("", "today"):
        return today
    if s == "tomorrow":
        return today + timedelta(days=1)
    if s == "yesterday":
        return today - timedelta(days=1)
    dt = _parse_dt(s)
    return dt.date() if dt else None


_DAY_WORDS = ("today", "tomorrow", "yesterday")


def _parse_bound(s: str) -> Optional[datetime]:
    """A list_events range bound: _parse_dt, plus the words today / tomorrow / yesterday (the router's rules pass these)."""
    if s.strip().lower() in _DAY_WORDS:
        return datetime.combine(_parse_day(s), time(0, 0))
    return _parse_dt(s)


def _check_rrule(rule: str, dtstart: datetime) -> Optional[str]:
    """Error text, or None when the rule is acceptable."""
    r = rule.strip()
    if not _RRULE_OK.match(r) or "DTSTART" in r.upper():
        return "That repeat rule isn't valid. Example: FREQ=WEEKLY;BYDAY=MO"
    m = re.search(r"FREQ=([A-Za-z]+)", r, re.IGNORECASE)
    if not m or m.group(1).upper() not in _ALLOWED_FREQ:
        return "Repeats can be DAILY, WEEKLY, MONTHLY or YEARLY."
    try:
        rr.rrulestr(r.removeprefix("RRULE:"), dtstart=dtstart)
    except (ValueError, TypeError):
        return "That repeat rule isn't valid. Example: FREQ=WEEKLY;BYDAY=MO"
    return None


# ------------------------------------------------------------------ expansion

def _expand(row: sqlite3.Row, win_start: datetime, win_end: datetime) -> list[tuple[datetime, datetime, sqlite3.Row]]:
    """Occurrences of one event overlapping [win_start, win_end)."""
    start = datetime.fromisoformat(row["start"])
    all_day = bool(row["all_day"])
    if all_day:
        start = datetime.combine(start.date(), time(0, 0))
    if row["end"]:
        end = datetime.fromisoformat(row["end"])
    else:
        end = start + (timedelta(days=1) if all_day else timedelta(0))
    if all_day and end <= start:
        end = start + timedelta(days=1)
    dur = end - start
    out = []
    if row["rrule"]:
        try:
            rule = rr.rrulestr(row["rrule"].removeprefix("RRULE:"), dtstart=start)
            for occ in rule.between(win_start - dur, win_end, inc=True):
                if len(out) >= MAX_OCCURRENCES:
                    break
                if occ + max(dur, timedelta(seconds=1)) > win_start and occ < win_end:
                    out.append((occ, occ + dur, row))
        except Exception:
            log.warning("bad rrule on event %s", row["id"], exc_info=True)
    elif start < win_end and max(end, start + timedelta(seconds=1)) > win_start:
        out.append((start, end, row))
    return out


def _events_between(win_start: datetime, win_end: datetime) -> list[tuple[datetime, datetime, sqlite3.Row]]:
    with connect() as con:
        rows = con.execute("SELECT * FROM events").fetchall()
    occ: list[tuple[datetime, datetime, sqlite3.Row]] = []
    for row in rows:
        occ.extend(_expand(row, win_start, win_end))
    occ.sort(key=lambda o: (o[0], o[2]["id"]))
    return occ[:MAX_OCCURRENCES]


def _line(o: tuple[datetime, datetime, sqlite3.Row], with_date: bool) -> str:
    s, e, row = o
    when = "all day" if row["all_day"] else s.strftime("%I:%M %p").lstrip("0")
    day = s.strftime("%a %d %b") + ", " if with_date else ""
    rep = " (repeats)" if row["rrule"] else ""
    return f"{day}{when}: {row['title']}{rep} [#{row['id']}]"


def agenda_text(day: str = "today") -> str:
    """Plain-text agenda for a day (used by the 08:00 job and the /agenda command)."""
    d = _parse_day(day)
    if d is None:
        return "I couldn't read that date."
    start = datetime.combine(d, time(0, 0))
    occ = _events_between(start, start + timedelta(days=1))
    label = {0: "today", 1: "tomorrow"}.get((d - _today()).days, d.strftime("%a %d %b"))
    if not occ:
        return f"Nothing on your calendar {label}."
    return f"Your agenda for {label}:\n" + "\n".join(_line(o, False) for o in occ)


# ------------------------------------------------------------------ tools

@tool("add_event", tier=Tier.SAFE, group="calendar", private=True, mutates_data=True,
      params={"title": "Event title", "start": "Start, ISO e.g. 2026-11-14 or 2026-11-14T15:00",
              "end": "Optional end, ISO", "all_day": "true for an all-day event",
              "rrule": "Optional repeat, e.g. FREQ=WEEKLY;BYDAY=MO or FREQ=YEARLY"})
def add_event(title: str, start: str, end: Optional[str] = None, all_day: bool = False,
              rrule: Optional[str] = None) -> ToolResult:
    """Add an event to the calendar."""
    title = re.sub(r"[\x00-\x1f\x7f]", " ", title or "").strip()[:200]
    if not title:
        return ToolResult(False, "The event needs a title.")
    s = _parse_dt(start)
    if s is None:
        return ToolResult(False, "I couldn't read the start time. Use a format like 2026-11-14T15:00.")
    e = _parse_dt(end) if end else None
    if end and e is None:
        return ToolResult(False, "I couldn't read the end time.")
    if all_day:
        s = datetime.combine(s.date(), time(0, 0))
        if e:                                    # the end date of an all-day event is inclusive
            e = datetime.combine(e.date(), time(0, 0)) + timedelta(days=1)
    if e is not None and e < s:
        return ToolResult(False, "The event can't end before it starts.")
    if rrule:
        err = _check_rrule(rrule, s)
        if err:
            return ToolResult(False, err)
    with connect() as con:
        cur = con.execute(
            'INSERT INTO events (title, start, "end", all_day, rrule, created) VALUES (?,?,?,?,?,?)',
            (title, s.isoformat(timespec="minutes"), e.isoformat(timespec="minutes") if e else None,
             1 if all_day else 0, rrule.strip().removeprefix("RRULE:") if rrule else None,
             datetime.now().isoformat(timespec="seconds")),
        )
        eid = cur.lastrowid
    when = s.strftime("%a %d %b %Y") + ("" if all_day else s.strftime(", %I:%M %p"))
    return ToolResult(True, f"Added event #{eid} on {when}.", local_view=f"Added \"{title}\" on {when} (#{eid}).")


@tool("list_events", tier=Tier.SAFE, group="calendar", private=True,
      params={"start": "Range start (default today)", "end": "Range end (default 7 days after start)"})
def list_events(start: Optional[str] = None, end: Optional[str] = None) -> ToolResult:
    """List calendar events in a date range."""
    s = _parse_bound(start) if start else datetime.combine(_today(), time(0, 0))
    if s is None:
        return ToolResult(False, "I couldn't read the start date.")
    if end:
        e = _parse_bound(end)
        if e is None:
            return ToolResult(False, "I couldn't read the end date.")
        if e.time() == time(0, 0) and (end.strip().lower() in _DAY_WORDS or ("T" not in end and ":" not in end)):
            e += timedelta(days=1)             # a bare end date includes that whole day
    else:
        e = s + timedelta(days=7)
    if e <= s:
        return ToolResult(False, "The end must be after the start.")
    occ = _events_between(s, e)
    if not occ:
        return ToolResult(True, "0 events in that range.", local_view="No events in that range.")
    ids = sorted({o[2]["id"] for o in occ})
    cloud = f"{len(occ)} event{'s' if len(occ) != 1 else ''} in that range (ids {', '.join(map(str, ids[:15]))})."
    return ToolResult(True, cloud, local_view="\n".join(_line(o, True) for o in occ))


@tool("delete_event", tier=Tier.CONFIRM, group="calendar", private=True, mutates_data=True, params={"id": "Event id"})
def delete_event(id: int) -> ToolResult:
    """Delete one event (and all its repeats) by id."""
    with connect() as con:
        row = con.execute("SELECT title FROM events WHERE id = ?", (int(id),)).fetchone()
        if row is None:
            return ToolResult(False, f"There is no event #{int(id)}.")
        con.execute("DELETE FROM events WHERE id = ?", (int(id),))
    return ToolResult(True, f"Deleted event #{int(id)}.", local_view=f"Deleted \"{row['title']}\" (#{int(id)}).")


@tool("agenda", tier=Tier.SAFE, group="calendar", private=True,
      params={"day": "today, tomorrow or a date like 2026-11-14"})
def agenda(day: str = "today") -> ToolResult:
    """What is on the calendar for a day."""
    d = _parse_day(day)
    if d is None:
        return ToolResult(False, "I couldn't read that date.")
    start = datetime.combine(d, time(0, 0))
    occ = _events_between(start, start + timedelta(days=1))
    label = {0: "today", 1: "tomorrow"}.get((d - _today()).days, d.strftime("%a %d %b"))
    if not occ:
        return ToolResult(True, f"0 events {label}.", local_view=f"Nothing on your calendar {label}.")
    ids = sorted({o[2]["id"] for o in occ})
    return ToolResult(True, f"{len(occ)} event{'s' if len(occ) != 1 else ''} {label} (ids {', '.join(map(str, ids[:15]))}).",
                      local_view=agenda_text(day))


# ------------------------------------------------------------------ .ics export (Agent 12, additive)
# RFC 5545: CRLF line ends, content lines folded at 75 octets (never inside a UTF-8 character), TEXT escaping
# of backslash ; , and newlines, all-day events as VALUE=DATE, timed events in the PC's own time zone (TZID plus
# a VTIMEZONE built from the zone's real rules), stored rrules passed through (UNTIL normalised to the form
# RFC 5545 requires next to that DTSTART). One VEVENT per stored event: a repeating event goes out once as a
# series with its RRULE, never expanded. The file goes to Documents\Zynx Documents and never overwrites anything.

from datetime import timezone, tzinfo  # noqa: E402

ICS_FOLDER = "Zynx Documents"
ICS_STEM = "Zynx calendar"
ICS_PRODID = "-//Zynx//Zynx sidekick calendar//EN"
MAX_EXPORT_DAYS = 3660
FALLBACK_TZID = "Zynx-Local"
_TZ_SCAN_YEARS = 30
_ICS_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_UNTIL = re.compile(r"\bUNTIL=([0-9]{8}(?:T[0-9]{6}Z?)?)(?=;|$)")


def _local_zone() -> tuple[str, tzinfo]:
    """(TZID, tzinfo) of this PC: its IANA zone via tzlocal, else a fixed UTC offset named Zynx-Local."""
    try:
        from zoneinfo import ZoneInfo

        import tzlocal

        name = tzlocal.get_localzone_name()
        if name:
            return name, ZoneInfo(name)
    except Exception:
        log.info("no IANA time zone name for this PC; exporting with a fixed UTC offset")
    return FALLBACK_TZID, timezone(datetime.now().astimezone().utcoffset() or timedelta(0))


def ics_escape(text: str) -> str:
    """RFC 5545 3.3.11 TEXT: backslash, semicolon, comma and newlines escaped; other control characters dropped."""
    s = _ICS_CTRL.sub(" ", str(text or "")).replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")
    return s.replace("\r\n", "\\n").replace("\r", "\\n").replace("\n", "\\n")


def ics_fold(line: str) -> str:
    """RFC 5545 3.1: split a content line so no physical line exceeds 75 octets (continuations start with a space)."""
    out: list[str] = []
    cur: list[str] = []
    size, limit = 0, 75
    for ch in line:
        n = len(ch.encode("utf-8", "replace"))
        if size + n > limit:
            out.append("".join(cur))
            cur, size, limit = [], 0, 74
        cur.append(ch)
        size += n
    out.append("".join(cur))
    return "\r\n ".join(out)


def _ics_local(dt: datetime) -> str:
    return f"{dt.year:04d}{dt.month:02d}{dt.day:02d}T{dt.hour:02d}{dt.minute:02d}{dt.second:02d}"


def _ics_date(d: date) -> str:
    return f"{d.year:04d}{d.month:02d}{d.day:02d}"


def _ics_utc(dt: datetime) -> str:
    return _ics_local(dt.astimezone(timezone.utc)) + "Z"


def _ics_offset(td: timedelta) -> str:
    secs = int(td.total_seconds())
    sign, secs = ("-" if secs < 0 else "+"), abs(secs)
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{sign}{h:02d}{m:02d}" + (f"{s:02d}" if s else "")


def _ics_param(value: str) -> str:
    return f'"{value}"' if any(c in value for c in ':;,') else value


def _vtimezone(tzid: str, tz: tzinfo, first: datetime, last: datetime) -> list[str]:
    """VTIMEZONE for naive local times first..last (RFC 5545 3.6.5). One block when the UTC offset never changes
    in that span (India, for example); otherwise one STANDARD/DAYLIGHT block per real transition, found by a
    day-by-day scan and then bisected to the second."""
    def info(ts: int) -> tuple[timedelta, bool, str]:
        loc = datetime.fromtimestamp(ts, timezone.utc).astimezone(tz)
        return loc.utcoffset() or timedelta(0), bool(loc.dst()), loc.tzname() or tzid

    lo = max(first, last - timedelta(days=365 * _TZ_SCAN_YEARS)) - timedelta(days=2)
    ts = int(lo.replace(tzinfo=tz).timestamp())
    stop = int((last + timedelta(days=2)).replace(tzinfo=tz).timestamp())
    off, dst, name = info(ts)
    blocks = [("DAYLIGHT" if dst else "STANDARD", datetime(min(1970, lo.year), 1, 1), off, off, name)]
    while ts < stop:
        nxt = min(ts + 86400, stop)
        if info(nxt)[0] != off:
            a, b = ts, nxt                                # offset(a) is the old one, offset(b) the new one
            while b - a > 1:
                mid = (a + b) // 2
                a, b = (mid, b) if info(mid)[0] == off else (a, mid)
            new_off, new_dst, new_name = info(b)
            onset = (datetime.fromtimestamp(b, timezone.utc) + off).replace(tzinfo=None)   # wall time before the change
            blocks.append(("DAYLIGHT" if new_dst else "STANDARD", onset, off, new_off, new_name))
            off = new_off
        ts = nxt
    lines = ["BEGIN:VTIMEZONE", f"TZID:{tzid}"]
    for kind, onset, frm, to, nm in blocks:
        lines += [f"BEGIN:{kind}", f"DTSTART:{_ics_local(onset)}", f"TZOFFSETFROM:{_ics_offset(frm)}",
                  f"TZOFFSETTO:{_ics_offset(to)}", f"TZNAME:{ics_escape(nm)}", f"END:{kind}"]
    return lines + ["END:VTIMEZONE"]


def _ics_rrule(rule: str, start: datetime, all_day: bool, tz: tzinfo) -> Optional[str]:
    """The stored rule as an RFC 5545 RRULE value, or None when it is not a rule Zynx itself accepts.
    UNTIL becomes a DATE for all-day events and a UTC date-time for timed ones (RFC 5545 3.3.10)."""
    if _check_rrule(rule, start):
        return None
    r = rule.strip().removeprefix("RRULE:").upper()

    def until(m: "re.Match[str]") -> str:
        v = m.group(1)
        if all_day:
            return "UNTIL=" + v[:8]
        if v.endswith("Z"):
            return "UNTIL=" + v
        local = datetime.strptime(v, "%Y%m%dT%H%M%S") if "T" in v else datetime.strptime(v, "%Y%m%d")
        return "UNTIL=" + _ics_utc(local.replace(tzinfo=tz))   # same instant dateutil uses for a naive UNTIL

    try:
        return _UNTIL.sub(until, r)
    except ValueError:
        return None


def _vevent(row: sqlite3.Row, tzid: str, tz: tzinfo, stamp: str) -> tuple[list[str], bool]:
    """(VEVENT lines, has a rule). Raises ValueError for a row whose stored dates are unreadable."""
    start = datetime.fromisoformat(row["start"])
    all_day = bool(row["all_day"])
    uid = f"zynx-event-{int(row['id'])}-{re.sub(r'[^0-9]', '', row['created'] or '')}@zynx.local"
    lines = ["BEGIN:VEVENT", f"UID:{uid}", f"DTSTAMP:{stamp}"]
    if all_day:
        s = start.date()
        e = datetime.fromisoformat(row["end"]).date() if row["end"] else s + timedelta(days=1)
        lines += [f"DTSTART;VALUE=DATE:{_ics_date(s)}", f"DTEND;VALUE=DATE:{_ics_date(max(e, s + timedelta(days=1)))}"]
        start = datetime.combine(s, time(0, 0))
    else:
        lines.append(f"DTSTART;TZID={_ics_param(tzid)}:{_ics_local(start)}")
        end = datetime.fromisoformat(row["end"]) if row["end"] else None
        if end is not None and end > start:
            lines.append(f"DTEND;TZID={_ics_param(tzid)}:{_ics_local(end)}")
    rule = _ics_rrule(row["rrule"], start, all_day, tz) if row["rrule"] else None
    if row["rrule"] and rule is None:
        log.warning("event %s: stored repeat rule is not valid; exported as a single event", row["id"])
    if rule:
        lines.append(f"RRULE:{rule}")
    lines += [f"SUMMARY:{ics_escape(row['title'])}", "END:VEVENT"]
    return lines, bool(rule)


def ics_calendar(days: int = 365) -> tuple[str, int, int]:
    """(iCalendar text with CRLF line ends, events exported, repeating events) for every stored event with at
    least one occurrence between today and ``days`` days from now."""
    win_start = datetime.combine(_today(), time(0, 0))
    win_end = win_start + timedelta(days=days)
    with connect() as con:
        rows = con.execute("SELECT * FROM events ORDER BY id").fetchall()
    tzid, tz = _local_zone()
    stamp = _ics_utc(datetime.now(timezone.utc))
    events: list[list[str]] = []
    repeating = 0
    timed: list[datetime] = []
    for row in rows:
        try:
            probe = row
            if row["rrule"] and _check_rrule(row["rrule"], datetime.fromisoformat(row["start"])):
                # A rule Zynx refuses (hand-edited DB, e.g. FREQ=SECONDLY) is exported as one event and never
                # expanded: _expand builds the whole between() list before its cap.
                probe = {**dict(row), "rrule": None}
            if not _expand(probe, win_start, win_end):
                continue
            lines, has_rule = _vevent(row, tzid, tz, stamp)
        except (ValueError, TypeError):
            log.warning("event %s has unreadable dates; not exported", row["id"])
            continue
        events.append(lines)
        repeating += has_rule
        if not row["all_day"]:
            timed.append(datetime.fromisoformat(row["start"]))
    out = ["BEGIN:VCALENDAR", "VERSION:2.0", f"PRODID:{ICS_PRODID}", "CALSCALE:GREGORIAN", "METHOD:PUBLISH",
           "X-WR-CALNAME:Zynx"]
    if timed:
        out += _vtimezone(tzid, tz, min(timed), win_end)
    for ev in events:
        out += ev
    out.append("END:VCALENDAR")
    return "".join(ics_fold(line) + "\r\n" for line in out), len(events), repeating


def _ics_dir() -> Optional[Path]:
    """``Documents\\Zynx Documents`` inside the allowed Documents folder (the folder make_word_file uses)."""
    for p in config.allowed_folders():
        if p.name.casefold() == "documents":
            return p / ICS_FOLDER
    return None


def _write_new(folder: Path, stem: str, ext: str, data: bytes) -> Path:
    """Create ``stem.ext`` or ``stem (2).ext`` ... exclusively ("xb"): an existing file is never touched."""
    for n in range(1, 1000):
        path = folder / (f"{stem}{ext}" if n == 1 else f"{stem} ({n}){ext}")
        if path.exists():
            continue
        try:
            with open(path, "xb") as f:
                f.write(data)
            return path
        except FileExistsError:
            continue
    raise OSError("too many calendar exports with that name")


@tool("export_calendar", tier=Tier.SAFE, group="calendar", private=True, mutates_files=True,
      params={"days": "How many days ahead to include (default 365)"})
def export_calendar(days: int = 365) -> ToolResult:
    """Export the calendar to an .ics file in Documents\\Zynx Documents (import it into Google Calendar or Outlook)."""
    try:
        days = int(days)
    except (TypeError, ValueError):
        return ToolResult(False, "days must be a whole number.")
    if days < 1:
        return ToolResult(False, "Export at least one day.")
    days = min(days, MAX_EXPORT_DAYS)
    folder = _ics_dir()
    try:
        inside = folder is not None \
            and any(folder.resolve().is_relative_to(Path(r)) for r in config.allowed_folders()) \
            and not folder.resolve().is_relative_to(Path(config.ROOT).resolve())
    except OSError:
        inside = False
    if folder is None or not inside:
        return ToolResult(False, "I can't save there: the Zynx Documents folder isn't inside an allowed Documents folder.")
    text, n, repeating = ics_calendar(days)
    if n == 0:
        return ToolResult(True, f"0 events in the next {days} days, so there was nothing to export.",
                          local_view=f"Nothing on your calendar in the next {days} days, so I didn't create a file.")
    folder.mkdir(parents=True, exist_ok=True)
    path = _write_new(folder, ICS_STEM, ".ics", text.encode("utf-8"))
    shown = f"{folder.parent.name}\\{folder.name}\\{path.name}"
    rep = f", {repeating} repeating" if repeating else ""
    cloud = f"Exported {n} event{'s' if n != 1 else ''}{rep} to {shown}."
    return ToolResult(True, cloud, local_view=cloud + " Import it into Google Calendar, Outlook or your phone's calendar.")
