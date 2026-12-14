"""What the to-do window (the Almanac Tasks page, ``assets/almanac/tasks.html``) reads and writes. No Qt in here.

The window shows and edits the SAME to-dos voice and chat use (table ``todos`` in ``data/zynx.db``, ``tools/notes.py``): "add milk to
the shopping list" appears in it (with its list name), and a task made in it is listed by "what's on my to-do list". Like the calendar
window, these writes are not model tool calls: the owner clicking in their own window is the authority. The panel
(``almanac_panel.py``) writes one audit line per change.

A task as the page sees it: ``{id, t, due, pri, done, at, ord, c, list}``
  id    the row id, as text            due   "YYYY-MM-DD" or ""        pri   0 or 1
  t     the title                      at    when it was finished, ms since 1970 (0 = not finished)
  ord   the order it is shown in       c     when it was made, ms     list  the list name ("todo" unless a voice command named one)

Rules every function follows:
  * input comes from a web page, so it is treated as untrusted: ids, dates, flags and numbers are parsed strictly, titles lose control
    characters and are cut at ``MAX_TITLE``; nothing raises (a bad request is ``{"ok": False, "error": ...}``)
  * ``todos.md`` (the readable copy next to the notes) is rewritten after every change, as the tools do
"""
from __future__ import annotations

import logging
import math
import re
from datetime import date, datetime
from typing import Any, Optional

from tools import notes

log = logging.getLogger("zynx.tasks_ui")

MAX_TITLE = 300                 # same as the add_todo tool
MAX_OPEN = 2000                 # the most open tasks returned
MAX_DONE = 1000                 # the most finished tasks returned (newest first)
MAX_ORD = 1e12

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ------------------------------------------------------------------ parsing (strict)

def _id(v: Any) -> Optional[int]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if 0 < v < 10 ** 12 else None
    if isinstance(v, str) and v.isdigit() and len(v) < 12:
        return int(v) or None
    return None


def _due(v: Any) -> Optional[str]:
    """"" -> "" (no date); a real day -> itself; anything else -> None (refused)."""
    if v is None or v == "":
        return ""
    if not isinstance(v, str) or not _DATE.match(v):
        return None
    try:
        d = date.fromisoformat(v)
    except ValueError:
        return None
    return v if 1970 <= d.year <= 2200 else None


def _title(v: Any) -> str:
    return notes._clean_line(v if isinstance(v, str) else "", MAX_TITLE)


def _flag(v: Any) -> int:
    return 1 if v in (1, True, "1", "true") else 0


def _ms(v: Any) -> Optional[int]:
    """A time in ms since 1970 -> itself, 0 -> 0, anything unusable -> None."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    n = int(v)
    return n if 0 <= n < 4_102_444_800_000 else None             # (before the year 2100)


def _ord(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > MAX_ORD:
        return None
    return float(v)


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000).isoformat(timespec="seconds")


def _to_ms(iso: Any) -> int:
    try:
        return int(datetime.fromisoformat(str(iso)).timestamp() * 1000)
    except (TypeError, ValueError, OverflowError, OSError):
        return 0


def _bad(msg: str) -> dict:
    return {"ok": False, "error": msg}


def _task(r: Any) -> dict:
    done = bool(r["done"])
    return {"id": str(r["id"]), "t": str(r["text"]), "due": r["due"] or "", "pri": 1 if r["pri"] else 0, "done": done,
            "at": (_to_ms(r["done_at"]) or _to_ms(r["created"])) if done else 0, "ord": float(r["ord"] or 0),
            "c": _to_ms(r["created"]), "list": str(r["list_name"] or "todo")}


# ------------------------------------------------------------------ reading

def tasks() -> dict:
    """Every open task and the newest finished ones: ``{"ok": True, "tasks": [...]}``."""
    try:
        with notes._db() as con:
            open_rows = con.execute("SELECT * FROM todos WHERE done = 0 ORDER BY id LIMIT ?", (MAX_OPEN,)).fetchall()
            done_rows = con.execute("SELECT * FROM todos WHERE done = 1 ORDER BY COALESCE(done_at, created) DESC, id DESC LIMIT ?",
                                    (MAX_DONE,)).fetchall()
        return {"ok": True, "tasks": [_task(r) for r in open_rows] + [_task(r) for r in done_rows]}
    except Exception:                                    # a damaged database: say so, never crash the window
        log.warning("could not read the to-dos", exc_info=True)
        return _bad("The to-do list could not be read.")


# ------------------------------------------------------------------ writing

def add(title: Any, due: Any = "", pri: Any = 0) -> dict:
    """A new task on the main list, last in order."""
    t, d = _title(title), _due(due)
    if not t:
        return _bad("The task needs a title.")
    if d is None:
        return _bad("That date is not valid.")
    with notes._db() as con:
        nxt = float(con.execute("SELECT COALESCE(MAX(ord), 0) + 1 FROM todos").fetchone()[0])
        cur = con.execute("INSERT INTO todos (text, list_name, created, due, pri, ord) VALUES (?,?,?,?,?,?)",
                          (t, "todo", datetime.now().isoformat(timespec="seconds"), d or None, _flag(pri), nxt))
        tid = cur.lastrowid
    notes._write_todos_md()
    return {"ok": True, "id": tid}


def save(task: Any) -> dict:
    """Make the stored task look like ``task`` (title, date, priority, done, order). A task that no longer exists is made again with
    the same id (that is how Undo of a delete works); it keeps the list name and creation time the page sends back."""
    if not isinstance(task, dict):
        return _bad("That task is not valid.")
    tid, t, d = _id(task.get("id")), _title(task.get("t")), _due(task.get("due"))
    if tid is None:
        return _bad("That task does not exist.")
    if not t:
        return _bad("The task needs a title.")
    if d is None:
        return _bad("That date is not valid.")
    at, order = _ms(task.get("at") or 0), _ord(task.get("ord") or 0)
    if at is None or order is None:
        return _bad("That task is not valid.")
    done, pri = bool(task.get("done")), _flag(task.get("pri"))
    now_ms = int(datetime.now().timestamp() * 1000)
    with notes._db() as con:
        row = con.execute("SELECT * FROM todos WHERE id = ?", (tid,)).fetchone()
        done_at = (_iso(at) if at else (row["done_at"] if row is not None and row["done_at"] else _iso(now_ms))) if done else None
        if row is None:
            seq = con.execute("SELECT COALESCE((SELECT seq FROM sqlite_sequence WHERE name = 'todos'), 0)").fetchone()[0]
            if tid > seq:                                 # only a task that existed can come back: the page cannot invent row ids
                return _bad("That task does not exist.")
            made = _ms(task.get("c") or 0) or now_ms
            lst = notes._clean_line(task.get("list") if isinstance(task.get("list"), str) else "", 40).lower() or "todo"
            con.execute("INSERT INTO todos (id, text, list_name, done, created, done_at, due, pri, ord) VALUES (?,?,?,?,?,?,?,?,?)",
                        (tid, t, lst, 1 if done else 0, _iso(made), done_at, d or None, pri, order))
            action = "restore"
        else:
            con.execute("UPDATE todos SET text=?, done=?, done_at=?, due=?, pri=?, ord=? WHERE id=?",
                        (t, 1 if done else 0, done_at, d or None, pri, order, tid))
            action = _what_changed(row, t, d, pri, done, order)
    notes._write_todos_md()
    return {"ok": True, "id": tid, "action": action}


def _what_changed(row: Any, t: str, d: str, pri: int, done: bool, order: float) -> str:
    if done != bool(row["done"]):
        return "complete" if done else "reopen"
    if t != row["text"] or d != (row["due"] or "") or pri != (1 if row["pri"] else 0):
        return "update"
    return "reorder" if order != float(row["ord"] or 0) else "update"


def remove(tid: Any) -> dict:
    """Delete one task. Returns the task as it was (what ``save`` needs for an Undo)."""
    n = _id(tid)
    if n is None:
        return _bad("That task does not exist.")
    with notes._db() as con:
        row = con.execute("SELECT * FROM todos WHERE id = ?", (n,)).fetchone()
        if row is None:
            return _bad("That task does not exist any more.")
        snap = _task(row)
        con.execute("DELETE FROM todos WHERE id = ?", (n,))
    notes._write_todos_md()
    return {"ok": True, "id": n, "task": snap}


def clear_done(ids: Any) -> dict:
    """Delete the finished tasks in ``ids`` (what the Logbook shows; an id that is not finished is left alone). Returns them
    (what ``restore_many`` needs for an Undo)."""
    if not isinstance(ids, list) or len(ids) > MAX_DONE * 2:
        return _bad("There is nothing to delete.")
    wanted = sorted({n for n in (_id(i) for i in ids) if n is not None})
    removed: list[dict] = []
    with notes._db() as con:
        for n in wanted:
            row = con.execute("SELECT * FROM todos WHERE id = ? AND done = 1", (n,)).fetchone()
            if row is not None:
                removed.append(_task(row))
                con.execute("DELETE FROM todos WHERE id = ?", (n,))
    notes._write_todos_md()
    return {"ok": True, "count": len(removed), "removed": removed}


def restore_many(items: Any) -> dict:
    """Undo of ``clear_done``: every valid task in the list is made again (an id already in use is left alone)."""
    if not isinstance(items, list) or len(items) > MAX_DONE * 2:
        return _bad("There is nothing to restore.")
    n = 0
    for it in items:
        tid = _id(it.get("id")) if isinstance(it, dict) else None
        if tid is None:
            continue
        with notes._db() as con:
            if con.execute("SELECT 1 FROM todos WHERE id = ?", (tid,)).fetchone():
                continue
        if save(it)["ok"]:
            n += 1
    return {"ok": True, "count": n}
