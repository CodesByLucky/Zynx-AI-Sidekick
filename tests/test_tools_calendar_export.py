"""export_calendar (the additive .ics export in tools/calendar.py).

There is no iCalendar library in the venv, so ``parse_ics`` below is a small STRICT RFC 5545 reader: CRLF only,
every physical line at most 75 octets, unfolding, content-line grammar, BEGIN/END nesting, the required
properties, value formats, TEXT escapes, and a VTIMEZONE for every TZID. Every exported file is read back with
it, and the repeating events are expanded again from the file and compared with Zynx's own calendar.
"""
from __future__ import annotations

import asyncio
import codecs
import re
import sqlite3
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from dateutil import rrule as rr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_tools_common import make_junction, no_real_os, tree  # noqa: E402,F401  (fixtures)

import audit  # noqa: E402
import bus  # noqa: E402
import safety  # noqa: E402
import tools  # noqa: E402
import tools.calendar as cal  # noqa: E402

TODAY = date(2026, 10, 26)        # a Monday
OWNER = 4242


# ------------------------------------------------------------------ a strict RFC 5545 reader

class IcsError(AssertionError):
    pass


_NAME = re.compile(r"[A-Za-z0-9-]+")
_PARAM = re.compile(r';([A-Za-z0-9-]+)=("[^"\x00-\x08\x0a-\x1f\x7f]*"|[^";:,\x00-\x08\x0a-\x1f\x7f]*)')
_CTL = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")
_DATE = re.compile(r"^\d{8}$")
_LOCAL = re.compile(r"^\d{8}T\d{6}$")
_UTC = re.compile(r"^\d{8}T\d{6}Z$")
_OFFSET = re.compile(r"^[+-]\d{4}(\d{2})?$")


class Comp:
    def __init__(self, name: str):
        self.name, self.props, self.children = name, [], []

    def all(self, name: str) -> list:
        return [p for p in self.props if p[0] == name]

    def one(self, name: str, required: bool = True):
        got = self.all(name)
        if len(got) > 1 or (required and not got):
            raise IcsError(f"{self.name} must have exactly one {name}, has {len(got)}")
        return got[0] if got else None

    def kids(self, name: str) -> list:
        return [c for c in self.children if c.name == name]


def unescape(value: str) -> str:
    out, i = [], 0
    while i < len(value):
        ch = value[i]
        if ch == "\\":
            nxt = value[i + 1: i + 2]
            if nxt in ("n", "N"):
                out.append("\n")
            elif nxt in ("\\", ";", ","):
                out.append(nxt)
            else:
                raise IcsError(f"bad TEXT escape \\{nxt!r} in {value!r}")
            i += 2
            continue
        if ch in ";,":
            raise IcsError(f"unescaped {ch!r} in a single TEXT value: {value!r}")
        out.append(ch)
        i += 1
    return "".join(out)


def parse_ics(raw: bytes) -> Comp:
    if raw.startswith(codecs.BOM_UTF8):
        raise IcsError("no byte-order mark allowed")
    text = raw.decode("utf-8")                                   # strict: invalid UTF-8 raises
    if not text.endswith("\r\n"):
        raise IcsError("the last line must end with CRLF")
    physical = text[:-2].split("\r\n")
    for n, line in enumerate(physical, 1):
        if "\r" in line or "\n" in line:
            raise IcsError(f"bare CR or LF on physical line {n}")
        if not line:
            raise IcsError(f"empty line {n}")
        if len(line.encode("utf-8")) > 75:
            raise IcsError(f"physical line {n} is {len(line.encode('utf-8'))} octets (max 75)")
    logical: list[str] = []
    for line in physical:
        if line[0] in " \t":
            if not logical:
                raise IcsError("continuation line before any content line")
            logical.append(logical.pop() + line[1:])
        else:
            logical.append(line)
    root = Comp("ROOT")
    stack = [root]
    for line in logical:
        m = _NAME.match(line)
        if not m:
            raise IcsError(f"no property name in {line!r}")
        name, i, params = m.group(0).upper(), m.end(), {}
        while i < len(line) and line[i] == ";":
            pm = _PARAM.match(line, i)
            if not pm:
                raise IcsError(f"bad parameter in {line!r}")
            params[pm.group(1).upper()] = pm.group(2).strip('"')
            i = pm.end()
        if i >= len(line) or line[i] != ":":
            raise IcsError(f"missing ':' in {line!r}")
        value = line[i + 1:]
        if _CTL.search(value):
            raise IcsError(f"control character in the value of {name}")
        if name == "BEGIN":
            comp = Comp(value.upper())
            stack[-1].children.append(comp)
            stack.append(comp)
        elif name == "END":
            if len(stack) < 2 or stack[-1].name != value.upper():
                raise IcsError(f"END:{value} does not close {stack[-1].name}")
            stack.pop()
        else:
            if len(stack) < 2:
                raise IcsError(f"property {name} outside any component")
            stack[-1].props.append((name, params, value))
    if len(stack) != 1:
        raise IcsError(f"{stack[-1].name} is never closed")
    cals = root.kids("VCALENDAR")
    if len(cals) != 1 or len(root.children) != 1:
        raise IcsError("exactly one VCALENDAR expected")
    vcal = cals[0]
    if vcal.one("VERSION")[2] != "2.0":
        raise IcsError("VERSION must be 2.0")
    vcal.one("PRODID")
    if not vcal.children:
        raise IcsError("a VCALENDAR needs at least one component")
    tzids = {}
    for vtz in vcal.kids("VTIMEZONE"):
        tzid = vtz.one("TZID")[2]
        obs = [c for c in vtz.children if c.name in ("STANDARD", "DAYLIGHT")]
        if not obs:
            raise IcsError("VTIMEZONE without STANDARD/DAYLIGHT")
        for o in obs:
            if not _LOCAL.match(o.one("DTSTART")[2]):
                raise IcsError("observance DTSTART must be a local date-time")
            for p in ("TZOFFSETFROM", "TZOFFSETTO"):
                if not _OFFSET.match(o.one(p)[2]):
                    raise IcsError(f"bad {p}")
        tzids[tzid] = vtz
    uids = set()
    for ev in vcal.kids("VEVENT"):
        uid = ev.one("UID")[2]
        if not uid or uid in uids:
            raise IcsError(f"missing or duplicate UID {uid!r}")
        uids.add(uid)
        if not _UTC.match(ev.one("DTSTAMP")[2]):
            raise IcsError("DTSTAMP must be UTC")
        _, sp, sv = ev.one("DTSTART")
        dtend = ev.one("DTEND", required=False)
        if sp.get("VALUE") == "DATE":
            if not _DATE.match(sv) or "TZID" in sp:
                raise IcsError(f"bad all-day DTSTART {sv}")
        elif "TZID" in sp:
            if sp["TZID"] not in tzids:
                raise IcsError(f"TZID {sp['TZID']} has no VTIMEZONE")
            if not _LOCAL.match(sv):
                raise IcsError(f"a TZID DTSTART must be local time, got {sv}")
        elif not _UTC.match(sv):
            raise IcsError(f"floating DTSTART {sv} (needs TZID or UTC)")
        if dtend is not None:
            _, ep, evv = dtend
            if ep.get("VALUE") != sp.get("VALUE") or ep.get("TZID") != sp.get("TZID") or len(evv) != len(sv):
                raise IcsError("DTEND must have the same value type as DTSTART")
            if evv <= sv:
                raise IcsError("DTEND must be after DTSTART")
        rule = ev.one("RRULE", required=False)
        if rule is not None:
            until = re.search(r"UNTIL=([0-9TZ]+)", rule[2])
            if until:
                want = _DATE if sp.get("VALUE") == "DATE" else _UTC
                if not want.match(until.group(1)):
                    raise IcsError(f"UNTIL {until.group(1)} does not match DTSTART's type")
            if "COUNT=" in rule[2] and until:
                raise IcsError("COUNT and UNTIL together")
        unescape(ev.one("SUMMARY")[2])
    return vcal


# ------------------------------------------------------------------ reading a parsed file back into times

def observances(vtz: Comp) -> list[tuple[datetime, timedelta, timedelta]]:
    """(onset in UTC, offset from, offset to), oldest first, from the file's own VTIMEZONE."""
    def off(s: str) -> timedelta:
        sign = -1 if s[0] == "-" else 1
        return sign * timedelta(hours=int(s[1:3]), minutes=int(s[3:5]), seconds=int(s[5:7] or 0))

    out = []
    for o in vtz.children:
        frm, to = off(o.one("TZOFFSETFROM")[2]), off(o.one("TZOFFSETTO")[2])
        onset_local = datetime.strptime(o.one("DTSTART")[2], "%Y%m%dT%H%M%S")
        out.append((onset_local - frm, frm, to))
    return sorted(out)


def utc_to_local(obs, utc: datetime) -> datetime:
    current = [o for o in obs if o[0] <= utc]
    return utc + (current[-1][2] if current else obs[0][1])


def local_to_utc(obs, local: datetime) -> datetime:
    for onset, _frm, to in reversed(obs):
        if local - to >= onset:
            return local - to
    return local - obs[0][1]


def file_occurrences(vcal: Comp, win_start: datetime, win_end: datetime) -> dict[str, list[datetime]]:
    """SUMMARY -> naive local start times in the window, expanded from the FILE (RFC semantics: a TZID rule
    expands in local wall time; a UTC UNTIL is turned back into local time through the file's VTIMEZONE)."""
    tz = {v.one("TZID")[2]: observances(v) for v in vcal.kids("VTIMEZONE")}
    out: dict[str, list[datetime]] = {}
    for ev in vcal.kids("VEVENT"):
        _, sp, sv = ev.one("DTSTART")
        start = datetime.strptime(sv, "%Y%m%d" if sp.get("VALUE") == "DATE" else "%Y%m%dT%H%M%S")
        rule = ev.one("RRULE", required=False)
        title = unescape(ev.one("SUMMARY")[2])
        if rule is None:
            times = [start]
        else:
            r = rule[2]
            m = re.search(r"UNTIL=(\d{8}T\d{6})Z", r)
            if m:
                local = utc_to_local(tz[sp["TZID"]], datetime.strptime(m.group(1), "%Y%m%dT%H%M%S"))
                r = r.replace(m.group(0), "UNTIL=" + local.strftime("%Y%m%dT%H%M%S"))
            times = list(rr.rrulestr(r, dtstart=start).between(win_start, win_end, inc=True))
        out[title] = [t for t in times if win_start <= t < win_end]
    return out


# ------------------------------------------------------------------ fixtures and helpers

@pytest.fixture(autouse=True)
def fixed_today(monkeypatch):
    monkeypatch.setattr(cal, "_today", lambda: TODAY)


@pytest.fixture
def ist(monkeypatch):
    monkeypatch.setattr(cal, "_local_zone", lambda: ("Asia/Kolkata", ZoneInfo("Asia/Kolkata")))


@pytest.fixture
def london(monkeypatch):
    monkeypatch.setattr(cal, "_local_zone", lambda: ("Europe/London", ZoneInfo("Europe/London")))


def export(**kw) -> tools.ToolResult:
    return tools.get("export_calendar").fn(**kw)


def out_dir(tree) -> Path:
    return tree.docs / "Zynx Documents"


def insert_raw(title: str, start: str, end=None, all_day=0, rrule=None) -> None:
    with cal.connect() as con:
        con.execute('INSERT INTO events (title, start, "end", all_day, rrule, created) VALUES (?,?,?,?,?,?)',
                    (title, start, end, all_day, rrule, "2026-10-26T09:00:00"))


def add_mixed(tree) -> None:
    assert cal.add_event("Mom's birthday", "2026-11-14", all_day=True, rrule="FREQ=YEARLY").ok
    assert cal.add_event("Gym", "2026-10-19T07:00", "2026-10-19T08:00", rrule="FREQ=WEEKLY;BYDAY=MO").ok
    assert cal.add_event("Standup", "2026-10-26T09:30", "2026-10-26T09:45", rrule="FREQ=DAILY;UNTIL=20261030T235959").ok
    assert cal.add_event("Dentist", "2026-10-28T15:30", "2026-10-28T16:30").ok
    assert cal.add_event("Call back", "2026-10-29T11:00").ok                                # no end
    assert cal.add_event("Trip to Goa", "2026-11-01", "2026-11-03", all_day=True).ok         # inclusive end date
    assert cal.add_event("Long gone", "2026-09-01T10:00").ok                                 # before the window


# ------------------------------------------------------------------ the parser itself must be strict

@pytest.mark.parametrize("bad", [
    b"BEGIN:VCALENDAR\nVERSION:2.0\nPRODID:x\nEND:VCALENDAR\n",                                  # LF only
    b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:x\r\nEND:VCALENDAR\r\n",                          # no component
    b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:x\r\nBEGIN:VEVENT\r\nEND:VCALENDAR\r\n",           # bad nesting
    b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:" + b"x" * 80 + b"\r\nEND:VCALENDAR\r\n",          # over 75 octets
    b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:x\r\nBEGIN:VEVENT\r\nUID:1\r\nDTSTAMP:20261026T000000Z\r\n"
    b"DTSTART:20261026T100000\r\nSUMMARY:a\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n",                   # floating time
    b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:x\r\nBEGIN:VEVENT\r\nUID:1\r\nDTSTAMP:20261026T000000Z\r\n"
    b"DTSTART;VALUE=DATE:20261026\r\nSUMMARY:a, b\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n",            # unescaped comma
    b"BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:x\r\nBEGIN:VEVENT\r\nUID:1\r\nDTSTAMP:20261026T000000Z\r\n"
    b"DTSTART;TZID=Nowhere:20261026T100000\r\nSUMMARY:a\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n",     # TZID without VTIMEZONE
])
def test_the_reader_rejects_invalid_files(bad):
    with pytest.raises((IcsError, UnicodeDecodeError)):
        parse_ics(bad)


# ------------------------------------------------------------------ the export

def test_registered_exactly_as_the_catalog_says():
    spec = tools.get("export_calendar")
    assert spec is not None and spec.tier == tools.Tier.SAFE and spec.group == "calendar"
    assert spec.private and spec.mutates_files
    assert not (spec.outbound or spec.data_revealing or spec.taints or spec.remote_blocked or spec.path_args)
    params = spec.schema["function"]["parameters"]
    assert params["properties"] == {"days": {"type": "integer", "description": params["properties"]["days"]["description"]}}
    assert params["required"] == []


def test_export_is_strictly_valid_and_round_trips_every_occurrence(tree, ist):
    add_mixed(tree)
    r = export()
    assert r.ok, r.cloud_view
    assert r.cloud_view == "Exported 6 events, 3 repeating to Documents\\Zynx Documents\\Zynx calendar.ics."
    for title in ("Mom", "Gym", "Standup", "Dentist", "Goa"):
        assert title not in r.cloud_view
    path = out_dir(tree) / "Zynx calendar.ics"
    raw = path.read_bytes()
    assert raw.count(b"\r\n") == raw.count(b"\n"), "every line ends in CRLF"
    vcal = parse_ics(raw)
    events = {unescape(e.one("SUMMARY")[2]): e for e in vcal.kids("VEVENT")}
    assert set(events) == {"Mom's birthday", "Gym", "Standup", "Dentist", "Call back", "Trip to Goa"}
    bday = events["Mom's birthday"]
    assert bday.one("DTSTART")[1:] == ({"VALUE": "DATE"}, "20261114")
    assert bday.one("DTEND")[1:] == ({"VALUE": "DATE"}, "20261115")
    assert bday.one("RRULE")[2] == "FREQ=YEARLY"
    assert events["Trip to Goa"].one("DTEND")[2] == "20261104"                     # exclusive end
    gym = events["Gym"]
    assert gym.one("DTSTART")[1:] == ({"TZID": "Asia/Kolkata"}, "20261019T070000")
    assert gym.one("DTEND")[2] == "20261019T080000" and gym.one("RRULE")[2] == "FREQ=WEEKLY;BYDAY=MO"
    assert events["Standup"].one("RRULE")[2] == "FREQ=DAILY;UNTIL=20261030T182959Z"   # 23:59:59 IST in UTC
    assert events["Call back"].one("DTEND", required=False) is None
    (vtz,) = vcal.kids("VTIMEZONE")
    assert vtz.one("TZID")[2] == "Asia/Kolkata" and len(vtz.children) == 1
    std = vtz.children[0]
    assert std.name == "STANDARD" and std.one("TZOFFSETFROM")[2] == std.one("TZOFFSETTO")[2] == "+0530"
    assert all(e.one("UID")[2].endswith("@zynx.local") for e in vcal.kids("VEVENT"))

    win_start = datetime(2026, 10, 26)
    win_end = win_start + timedelta(days=365)
    from_file = file_occurrences(vcal, win_start, win_end)
    mine: dict[str, list[datetime]] = {}
    for s, _e, row in cal._events_between(win_start, win_end):
        mine.setdefault(row["title"], []).append(s)
    assert from_file == mine, "the exported file must describe exactly the occurrences Zynx itself shows"
    assert len(mine["Standup"]) == 5 and len(mine["Gym"]) == 53


def test_a_second_export_gets_the_same_uids(tree, ist):
    add_mixed(tree)
    export()
    export()
    a = parse_ics((out_dir(tree) / "Zynx calendar.ics").read_bytes())
    b = parse_ics((out_dir(tree) / "Zynx calendar (2).ics").read_bytes())
    uids = lambda v: sorted(e.one("UID")[2] for e in v.kids("VEVENT"))   # noqa: E731
    assert uids(a) == uids(b), "re-importing must update events, not duplicate them"


def test_special_characters_are_escaped_and_come_back_exactly(tree, ist):
    title = 'Lunch, with Raj; bring \\ "stuff"\nand the second line'
    insert_raw(title, "2026-10-27T13:00", "2026-10-27T14:00")
    assert export().ok
    raw = (out_dir(tree) / "Zynx calendar.ics").read_bytes()
    assert b"SUMMARY:Lunch\\, with Raj\\; bring \\\\ \"stuff\"\\nand the second line" in raw.replace(b"\r\n ", b"")
    (ev,) = parse_ics(raw).kids("VEVENT")
    assert unescape(ev.one("SUMMARY")[2]) == title


def test_long_unicode_titles_fold_at_75_octets_without_splitting_a_character(tree, ist):
    title = ("Ma ka janmdin " + "जन्मदिन मुबारक हो माँ 🎂🎉 " * 6).strip()[:200]
    assert cal.add_event(title, "2026-11-14", all_day=True).ok
    assert cal.add_event("x" * 200, "2026-11-15T10:00").ok
    raw = (out_dir(tree) / "Zynx calendar.ics").read_bytes() if export().ok else b""
    lines = raw.split(b"\r\n")[:-1]
    assert max(len(line) for line in lines) <= 75
    assert sum(1 for line in lines if line.startswith(b" ")) >= 6               # really folded
    for line in lines:
        line.decode("utf-8")                                                     # no character cut in half
    got = {unescape(e.one("SUMMARY")[2]) for e in parse_ics(raw).kids("VEVENT")}
    assert got == {title.strip(), "x" * 200}


def test_never_overwrites_an_existing_file(tree, ist):
    add_mixed(tree)
    folder = out_dir(tree)
    folder.mkdir(parents=True)
    keep = folder / "Zynx calendar.ics"
    keep.write_bytes(b"KEEP ME")
    r1, r2 = export(), export()
    assert r1.ok and r1.cloud_view.endswith("Zynx calendar (2).ics.")
    assert r2.ok and r2.cloud_view.endswith("Zynx calendar (3).ics.")
    assert keep.read_bytes() == b"KEEP ME"
    assert sorted(p.name for p in folder.iterdir()) == ["Zynx calendar (2).ics", "Zynx calendar (3).ics", "Zynx calendar.ics"]
    for name in ("Zynx calendar (2).ics", "Zynx calendar (3).ics"):
        parse_ics((folder / name).read_bytes())


def test_nothing_to_export_writes_no_file(tree, ist):
    assert cal.add_event("Long gone", "2026-09-01T10:00").ok
    r = export()
    assert r.ok and "nothing to export" in r.cloud_view
    assert not out_dir(tree).exists()


def test_the_days_window(tree, ist):
    assert cal.add_event("Far away", "2027-12-01T10:00").ok                     # 401 days ahead
    assert "nothing to export" in export().cloud_view
    r = export(days=500)
    assert r.ok and r.cloud_view.startswith("Exported 1 event to")
    assert not export(days=0).ok and not export(days=-5).ok
    assert export(days=10 ** 9).ok                                               # clamped, not a crash


def test_refused_when_documents_is_not_an_allowed_folder(tree, ist):
    add_mixed(tree)
    tree.cfg["allowed_folders"] = [str(tree.dl), str(tree.desk)]
    r = export()
    assert not r.ok and "allowed" in r.cloud_view
    assert not out_dir(tree).exists() and list(tree.dl.iterdir()) == [] and list(tree.desk.iterdir()) == []


def test_refused_when_zynx_documents_is_a_junction_into_the_zynx_folder(tree, ist):
    add_mixed(tree)
    if not make_junction(out_dir(tree), tree.zynx):
        pytest.skip("cannot create a junction here")
    r = export()
    assert not r.ok
    assert not list(tree.zynx.glob("*.ics"))


def test_a_daylight_saving_zone_gets_real_transitions(tree, london):
    assert cal.add_event("Gym", "2026-10-19T07:00", "2026-10-19T08:00", rrule="FREQ=WEEKLY;BYDAY=MO").ok
    assert cal.add_event("Standup", "2026-10-20T09:30", rrule="FREQ=WEEKLY;UNTIL=20270601T235959").ok
    assert export().ok
    vcal = parse_ics((out_dir(tree) / "Zynx calendar.ics").read_bytes())
    (vtz,) = vcal.kids("VTIMEZONE")
    blocks = [(c.name, c.one("DTSTART")[2], c.one("TZOFFSETFROM")[2], c.one("TZOFFSETTO")[2], c.one("TZNAME")[2])
              for c in vtz.children]
    assert ("STANDARD", "20261025T020000", "+0100", "+0000", "GMT") in blocks      # clocks go back 25 Oct 2026
    assert ("DAYLIGHT", "20270328T010000", "+0000", "+0100", "BST") in blocks      # and forward 28 Mar 2027
    events = {unescape(e.one("SUMMARY")[2]): e for e in vcal.kids("VEVENT")}
    assert events["Standup"].one("RRULE")[2] == "FREQ=WEEKLY;UNTIL=20270601T225959Z"   # 1 June is BST, UTC+1
    obs = observances(vtz)
    assert local_to_utc(obs, datetime(2026, 10, 19, 7)) == datetime(2026, 10, 19, 6)    # summer: 06:00Z
    assert local_to_utc(obs, datetime(2026, 10, 26, 7)) == datetime(2026, 10, 26, 7)    # winter: 07:00Z
    win_start = datetime(2026, 10, 19)
    win_end = datetime(2026, 10, 26) + timedelta(days=365)
    mine: dict[str, list[datetime]] = {}
    for s, _e, row in cal._events_between(win_start, win_end):
        mine.setdefault(row["title"], []).append(s)
    from_file = file_occurrences(vcal, win_start, win_end)
    assert from_file["Gym"] == mine["Gym"] and all(t.hour == 7 for t in from_file["Gym"])
    assert from_file["Standup"] == mine["Standup"]


def test_without_an_iana_zone_name_it_uses_a_fixed_offset(tree, monkeypatch):
    import tzlocal

    def no_name():
        raise OSError("registry unreadable")

    monkeypatch.setattr(tzlocal, "get_localzone_name", no_name)
    assert cal.add_event("Dentist", "2026-10-28T15:30", "2026-10-28T16:30").ok
    assert export().ok
    vcal = parse_ics((out_dir(tree) / "Zynx calendar.ics").read_bytes())
    (vtz,) = vcal.kids("VTIMEZONE")
    assert vtz.one("TZID")[2] == cal.FALLBACK_TZID and len(vtz.children) == 1
    (ev,) = vcal.kids("VEVENT")
    assert ev.one("DTSTART")[1] == {"TZID": cal.FALLBACK_TZID}


def test_bad_stored_rows_are_skipped_or_exported_without_a_rule(tree, ist):
    insert_raw("Every second", "2026-10-27T10:00", rrule="FREQ=SECONDLY")        # a rule Zynx itself refuses
    insert_raw("Broken", "not a date")
    assert cal.add_event("Fine", "2026-10-28T10:00").ok
    r = export()
    assert r.ok and r.cloud_view.startswith("Exported 2 events to")
    vcal = parse_ics((out_dir(tree) / "Zynx calendar.ics").read_bytes())
    events = {unescape(e.one("SUMMARY")[2]): e for e in vcal.kids("VEVENT")}
    assert set(events) == {"Every second", "Fine"}
    assert events["Every second"].one("RRULE", required=False) is None


def test_all_day_until_becomes_a_date(tree, ist):
    insert_raw("Exam week", "2026-11-02T00:00", all_day=1, rrule="FREQ=DAILY;UNTIL=20261106T000000")
    assert export().ok
    (ev,) = parse_ics((out_dir(tree) / "Zynx calendar.ics").read_bytes()).kids("VEVENT")
    assert ev.one("RRULE")[2] == "FREQ=DAILY;UNTIL=20261106"


def test_folding_helper_edge_cases():
    assert cal.ics_fold("A" * 75) == "A" * 75
    folded = cal.ics_fold("A" * 76)
    assert folded == "A" * 75 + "\r\n A"
    emoji = cal.ics_fold("SUMMARY:" + "🎂" * 40)
    assert all(len(p.encode("utf-8")) <= 75 for p in emoji.split("\r\n"))
    assert emoji.replace("\r\n ", "") == "SUMMARY:" + "🎂" * 40
    assert cal.ics_escape("a\r\nb\rc\nd\x07e") == "a\\nb\\nc\\nd e"


# ------------------------------------------------------------------ through the real safety gate

async def test_runs_through_the_real_gate_and_is_audited(tree, ist):
    add_mixed(tree)
    r = await safety.execute("export_calendar", {}, bus.TaskContext(source="chat"))
    assert r.ok and r.decision == "ran"
    last = audit.tail(1)[0]
    assert last["tool"] == "export_calendar" and last["tier"] == "safe" and last["decision"] == "ran"
    assert (out_dir(tree) / "Zynx calendar.ics").exists()


async def test_a_tainted_task_must_ask_before_writing_the_file(tree, ist):
    add_mixed(tree)
    ctx = bus.TaskContext(source="chat")
    ctx.tainted = True
    cards = []
    bus.get_bridge().ask_approval.connect(cards.append)
    task = asyncio.create_task(safety.execute("export_calendar", {"days": 30}, ctx))
    for _ in range(300):
        if cards:
            break
        await asyncio.sleep(0.01)
    assert cards and cards[0]["tool"] == "export_calendar" and cards[0]["args"] == {"days": 30}
    assert safety.resolve_approval(cards[0]["id"], False, "mascot")
    r = await asyncio.wait_for(task, 5)
    assert r.decision == "denied" and not out_dir(tree).exists()


async def test_wrong_argument_types_are_refused(tree):
    for args in ({"days": "all"}, {"days": 1.5}, {"days": 30, "path": "C:\\Windows"}):
        r = await safety.execute("export_calendar", args, bus.TaskContext(source="chat"))
        assert r.decision == "refused", args
    assert not out_dir(tree).exists()


def test_existing_calendar_tools_still_work_next_to_the_export(tree):
    assert cal.add_event("Dentist", "2026-10-26T15:30").ok
    assert tools.get("agenda").fn().cloud_view == "1 event today (ids 1)."
    assert isinstance(sqlite3.connect(cal.db_path()).execute("SELECT COUNT(*) FROM events").fetchone()[0], int)
