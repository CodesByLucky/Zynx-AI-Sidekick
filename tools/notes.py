"""Notes and to-dos.

Notes are markdown files in ``data/notes/`` plus an index row in ``data/zynx.db`` (for search).
To-dos live in the same database and are mirrored to ``data/notes/todos.md`` so they stay readable
and editable by hand. Everything here is private: a cloud model only sees counts and ids, the
text is in ``local_view``.
"""
from __future__ import annotations

import contextlib
import logging
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

import config
from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.notes")

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS notes_index (
        id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, path TEXT, created TEXT NOT NULL, body TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS todos (
        id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, list_name TEXT NOT NULL DEFAULT 'todo',
        done INTEGER NOT NULL DEFAULT 0, created TEXT NOT NULL, done_at TEXT,
        due TEXT, pri INTEGER NOT NULL DEFAULT 0, ord REAL)""",
)
# ``due`` (a day, YYYY-MM-DD), ``pri`` (1 = priority) and ``ord`` (the order the to-do window shows) are set in that window; voice and chat
# leave them empty. A database made before they existed gets them added in ``_db`` (nothing else about the table changes).
_TODO_COLUMNS = (("due", "TEXT"), ("pri", "INTEGER NOT NULL DEFAULT 0"), ("ord", "REAL"))
MAX_NOTE = 20000


def db_path() -> Path:
    return Path(config.DATA_DIR) / "zynx.db"


@contextlib.contextmanager
def _db():
    p = db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p, timeout=10)
    con.row_factory = sqlite3.Row
    try:
        for stmt in _SCHEMA:
            con.execute(stmt)
        have = {c[1] for c in con.execute("PRAGMA table_info(todos)")}
        for name, kind in _TODO_COLUMNS:
            if name not in have:
                con.execute(f"ALTER TABLE todos ADD COLUMN {name} {kind}")
        yield con
        con.commit()
    finally:
        con.close()


def _clean_line(s: str, limit: int) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f]", " ", s or "")).strip()[:limit]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:40] or "note"


def _write_todos_md() -> None:
    """Regenerate data/notes/todos.md from the database (best effort)."""
    try:
        notes_dir = Path(config.NOTES_DIR)
        notes_dir.mkdir(parents=True, exist_ok=True)
        with _db() as con:
            rows = con.execute("SELECT * FROM todos ORDER BY list_name, id").fetchall()
        out = ["# To-dos", ""]
        current = None
        for r in rows:
            if r["list_name"] != current:
                current = r["list_name"]
                out += ["", f"## {current}"]
            out.append(f"- [{'x' if r['done'] else ' '}] {r['text']}  <!-- #{r['id']} -->")
        (notes_dir / "todos.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    except OSError:
        log.warning("could not write todos.md", exc_info=True)


@tool("add_note", tier=Tier.SAFE, group="notes", private=True, mutates_data=True,
      params={"text": "The note", "title": "Optional title"})
def add_note(text: str, title: str = "") -> ToolResult:
    """Save a note."""
    body = (text or "").replace("\x00", "").strip()[:MAX_NOTE]
    if not body:
        return ToolResult(False, "What should the note say?")
    title = _clean_line(title, 80) or _clean_line(body.splitlines()[0], 60)
    now = datetime.now()
    notes_dir = Path(config.NOTES_DIR)
    notes_dir.mkdir(parents=True, exist_ok=True)
    with _db() as con:
        cur = con.execute("INSERT INTO notes_index (title, path, created, body) VALUES (?,?,?,?)",
                          (title, None, now.isoformat(timespec="seconds"), body))
        nid = cur.lastrowid
        path = notes_dir / f"{nid:04d}_{_slug(title)}.md"
        if not path.resolve().is_relative_to(notes_dir.resolve()):
            raise ValueError("note path escaped the notes folder")
        path.write_text(f"# {title}\n\n_{now:%Y-%m-%d %H:%M}_\n\n{body}\n", encoding="utf-8")
        con.execute("UPDATE notes_index SET path = ? WHERE id = ?", (path.name, nid))
    return ToolResult(True, f"Saved note #{nid}.", local_view=f"Saved note #{nid}: {title}")


# Words around a request for notes in general ("summarise your notes", "show all my notes"). A small model often
# passes the whole request as the query, and every word must match, so these are never search terms.
_NOTE_FILLER = frozenset("a about all an and any every everything for from in latest list me my note notes of on read "
                         "recent show summarise summarize summary the to what your".split())


@tool("search_notes", tier=Tier.SAFE, group="notes", private=True,
      params={"query": "Words to look for; empty for the latest notes"})
def search_notes(query: str = "") -> ToolResult:
    """Search your notes by title and text (no query: the 10 latest notes)."""
    words = [w for w in re.split(r"\s+", (query or "").lower().strip()) if w and w.strip(".,!?") not in _NOTE_FILLER][:6]
    where = (" WHERE " + " AND ".join("(lower(title) LIKE ? ESCAPE '\\' OR lower(body) LIKE ? ESCAPE '\\')"
                                      for _ in words)) if words else ""
    sql = "SELECT id, title, body, created FROM notes_index" + where + " ORDER BY id DESC LIMIT 10"
    params: list[str] = []
    for w in words:
        pat = "%" + w.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        params += [pat, pat]
    with _db() as con:
        rows = con.execute(sql, params).fetchall()
    if not rows:
        return (ToolResult(True, "0 notes match.", local_view="No notes match.") if words
                else ToolResult(True, "0 notes.", local_view="You have no notes yet."))
    ids = ", ".join(str(r["id"]) for r in rows)
    local = "\n".join(f"#{r['id']} {r['title']} ({r['created'][:10]}): {_clean_line(r['body'], 160)}" for r in rows)
    return ToolResult(True, f"{len(rows)} note{'s' if len(rows) != 1 else ''} match (ids {ids}).", local_view=local)


@tool("add_todo", tier=Tier.SAFE, group="notes", private=True, mutates_data=True,
      params={"text": "The to-do item", "list_name": "Optional list such as shopping"})
def add_todo(text: str, list_name: str = "") -> ToolResult:
    """Add an item to the to-do list."""
    item = _clean_line(text, 300)
    if not item:
        return ToolResult(False, "What should I add to the list?")
    lst = _clean_line(list_name, 40).lower() or "todo"
    with _db() as con:
        cur = con.execute("INSERT INTO todos (text, list_name, created) VALUES (?,?,?)",
                          (item, lst, datetime.now().isoformat(timespec="seconds")))
        tid = cur.lastrowid
    _write_todos_md()
    return ToolResult(True, f"Added to-do #{tid}.", local_view=f"Added \"{item}\" to {lst} (#{tid}).")


@tool("list_todos", tier=Tier.SAFE, group="notes", private=True,
      params={"list_name": "Optional list such as shopping", "show_done": "Include finished items"})
def list_todos(list_name: str = "", show_done: bool = False) -> ToolResult:
    """List to-do items."""
    lst = _clean_line(list_name, 40).lower()
    sql = "SELECT * FROM todos WHERE 1=1"
    params: list = []
    if lst:
        sql += " AND list_name = ?"
        params.append(lst)
    if not show_done:
        sql += " AND done = 0"
    sql += " ORDER BY list_name, id LIMIT 100"
    with _db() as con:
        rows = con.execute(sql, params).fetchall()
    if not rows:
        return ToolResult(True, "0 to-dos.", local_view="Your to-do list is empty.")
    ids = ", ".join(str(r["id"]) for r in rows[:30])
    local = "\n".join(f"#{r['id']} [{'x' if r['done'] else ' '}] {r['text']}" + (f" ({r['list_name']})" if r["list_name"] != "todo" else "")
                      + (f", due {r['due']}" if r["due"] else "") + (" *" if r["pri"] else "")
                      for r in rows)
    kind = "to-dos" if show_done else "open to-dos"
    return ToolResult(True, f"{len(rows)} {kind} (ids {ids}).", local_view=local)


@tool("complete_todo", tier=Tier.SAFE, group="notes", private=True, mutates_data=True,
      params={"id": "To-do id from list_todos", "text": "Or part of the item's text"})
def complete_todo(id: int = 0, text: str = "") -> ToolResult:
    """Mark a to-do as done, by id or by matching text."""
    with _db() as con:
        row: Optional[sqlite3.Row] = None
        if id:
            row = con.execute("SELECT * FROM todos WHERE id = ? AND done = 0", (int(id),)).fetchone()
        elif _clean_line(text, 100):
            like = "%" + _clean_line(text, 100).lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            rows = con.execute("SELECT * FROM todos WHERE done = 0 AND lower(text) LIKE ? ESCAPE '\\' LIMIT 2", (like,)).fetchall()
            if len(rows) > 1:
                return ToolResult(False, "More than one to-do matches; give me the id.")
            row = rows[0] if rows else None
        else:
            return ToolResult(False, "Which to-do? Give an id or some of its text.")
        if row is None:
            return ToolResult(False, "I couldn't find that open to-do.")
        con.execute("UPDATE todos SET done = 1, done_at = ? WHERE id = ?",
                    (datetime.now().isoformat(timespec="seconds"), row["id"]))
    _write_todos_md()
    return ToolResult(True, f"Completed to-do #{row['id']}.", local_view=f"Completed \"{row['text']}\" (#{row['id']}).")
