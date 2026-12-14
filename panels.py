"""Four small on-demand windows: Calendar, Clipboard, To-do, Notes. Light helper (not flashy, not RAM-hungry).

    show_panel(name) -> bool      safe to call from ANY thread (it is queued onto the Qt main thread)

Rules every panel follows:
  * created when asked for, DESTROYED when closed (WA_DeleteOnClose, no cached hidden windows); one
    window per name: asking again while it is open refreshes it and brings it to the front
  * plain native widgets, system font and colours: no stylesheet, animation, timer, sound or icon
  * Clipboard, To-do and Notes are read-only views of the same data the tools use. Notes are created by voice or text; the
    only things you can do there are tick a to-do, copy a clipboard item back, pause the clipboard history, and clear it
    (after a plain confirmation)
  * Calendar and To-do are the owner's Almanac pages in an embedded web view (``almanac_panel.py``): they show and edit the same events
    and to-dos voice and chat use. If the web view cannot start, the old plain list opens instead
  * nothing is polled: data is read when the window opens or Refresh is pressed

PySide6 is imported only when a panel is actually shown, so importing this module is free.
"""
from __future__ import annotations

import logging
import re
import threading
from datetime import datetime, time, timedelta
from typing import Any, Optional

log = logging.getLogger("zynx.panels")

TITLES = {"calendar": "Calendar", "clipboard": "Clipboard", "todo": "To-do", "notes": "Notes"}
_ALIASES = {
    "calendar": "calendar", "agenda": "calendar", "schedule": "calendar", "events": "calendar",
    "clipboard": "clipboard", "clipboard history": "clipboard",
    "todo": "todo", "todos": "todo", "to-do": "todo", "to-dos": "todo", "to do": "todo", "to dos": "todo",
    "todo list": "todo", "to-do list": "todo", "to do list": "todo", "tasks": "todo", "task list": "todo",
    "notes": "notes", "note": "notes",
}
CALENDAR_DAYS = 14

_open: dict[str, Any] = {}               # name -> the live window (main thread only)
_classes_cache: dict[str, Any] = {}
_almanac_cls: dict[str, Any] = {}        # name -> the web window class, once built; kept apart from _classes_cache on purpose:
                                         # building one loads QtWebEngine, which opening the clipboard or notes window must not do
CALENDAR_VIEW = "web"                    # "web": the Almanac calendar page; "list": the plain read-only list (also the fallback)
TODO_VIEW = "web"                        # "web": the Almanac tasks page; "list": the plain checklist (also the fallback)
_dispatcher: Any = None
_dispatch_lock = threading.Lock()


def normalize(name: str) -> Optional[str]:
    """'To-do list' / 'my calendar' / 'clipboard history' -> 'todo' / 'calendar' / 'clipboard'. None if unknown."""
    n = re.sub(r"\b(?:my|the|a|window|panel|app|view)\b", " ", (name or "").lower())
    n = re.sub(r"\s+", " ", n).strip()
    return _ALIASES.get(n)


_PANEL_SEP = re.compile(r"\s*(?:,|&|\band\b|\bplus\b|\bwith\b)\s*")


def normalize_many(names: str) -> Optional[list[str]]:
    """'calendar and to-do' / 'calendar, clipboard' -> ['calendar', 'todo'] (each window once, in the order said). A single name works as
    ``normalize`` does. None if the text is empty, names more than four windows, or any part is not a window we have."""
    parts = [p for p in _PANEL_SEP.split(re.sub(r"\b(?:both|all|together)\b", " ", names or "", flags=re.IGNORECASE)) if p.strip()]
    if not parts or len(parts) > 4:
        return None
    keys: list[str] = []
    for part in parts:
        k = normalize(part)
        if k is None:
            return None
        if k not in keys:
            keys.append(k)
    return keys


def _strip_id(line: str) -> str:
    return re.sub(r"\s*\[#\d+\]$", "", line)


def _confirm(parent: Any, title: str, text: str) -> bool:
    """A plain Yes/No question (default No). Replaced in tests."""
    from PySide6.QtWidgets import QMessageBox

    return QMessageBox.question(parent, title, text, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes


# ------------------------------------------------------------------ the widgets (built on first use)

def _widget_classes() -> dict[str, Any]:
    if _classes_cache:
        return _classes_cache
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
    from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QHBoxLayout, QLabel, QListWidget,
                                   QListWidgetItem, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)

    def read_only_list(parent: Any, selectable: bool = False) -> Any:
        w = QListWidget(parent)
        w.setEditTriggers(QAbstractItemView.NoEditTriggers)
        w.setSelectionMode(QAbstractItemView.SingleSelection if selectable else QAbstractItemView.NoSelection)
        w.setUniformItemSizes(True)
        return w

    def plain_item(text: str, selectable: bool = False) -> Any:
        """A list row that can be looked at (and selected) but not edited, checked or dragged."""
        item = QListWidgetItem(text)
        item.setFlags(Qt.ItemIsEnabled | (Qt.ItemIsSelectable if selectable else Qt.NoItemFlags))
        return item

    class _Panel(QWidget):
        key = ""
        size = (380, 460)

        def __init__(self) -> None:
            super().__init__(None, Qt.Window)
            self.setAttribute(Qt.WA_DeleteOnClose, True)
            self.setWindowTitle(f"Zynx - {TITLES[self.key]}")
            self.setFixedSize(*self.size)
            self.layout_ = QVBoxLayout(self)
            self.status = QLabel("", self)
            self.build()
            row = QHBoxLayout()
            refresh = QPushButton("Refresh", self)
            refresh.clicked.connect(self.refresh)
            row.addWidget(self.status, 1)
            row.addWidget(refresh)
            self.layout_.addLayout(row)
            QShortcut(QKeySequence("Esc"), self).activated.connect(self.close)
            self.refresh()

        def build(self) -> None:
            raise NotImplementedError

        def refresh(self) -> None:
            raise NotImplementedError

        def closeEvent(self, event: Any) -> None:
            if _open.get(self.key) is self:
                del _open[self.key]
            super().closeEvent(event)

    class CalendarPanel(_Panel):
        """The plain list: used when CALENDAR_VIEW is "list" or the web calendar cannot start."""
        key = "calendar"

        def build(self) -> None:
            self.layout_.addWidget(QLabel("Today", self))
            self.today = read_only_list(self)
            self.today.setMaximumHeight(130)
            self.layout_.addWidget(self.today)
            self.layout_.addWidget(QLabel(f"Next {CALENDAR_DAYS} days", self))
            self.upcoming = read_only_list(self)
            self.layout_.addWidget(self.upcoming, 1)
            hint = QLabel("To add or change events, ask Zynx.", self)
            self.layout_.addWidget(hint)

        def refresh(self) -> None:
            from tools import calendar as cal

            start = datetime.combine(cal._today(), time(0, 0))
            self.today.clear()
            self.upcoming.clear()
            todays = cal._events_between(start, start + timedelta(days=1))
            upcoming = cal._events_between(start + timedelta(days=1), start + timedelta(days=1 + CALENDAR_DAYS))
            for lst, rows, empty in ((self.today, [_strip_id(cal._line(o, False)) for o in todays], "Nothing on today."),
                                     (self.upcoming, [_strip_id(cal._line(o, True)) for o in upcoming], "Nothing coming up.")):
                for line in rows or [empty]:
                    lst.addItem(plain_item(line))
            self.status.setText(f"{len(todays)} today, {len(upcoming)} coming up")

    class ClipboardPanel(_Panel):
        key = "clipboard"
        size = (420, 460)

        def build(self) -> None:
            from tools import clipboard as cb

            self.cb = cb
            self.list = read_only_list(self, selectable=True)
            self.list.itemDoubleClicked.connect(self.copy_back)
            self.layout_.addWidget(QLabel("Double-click an item to copy it back to the clipboard.", self))
            self.layout_.addWidget(self.list, 1)
            row = QHBoxLayout()
            self.pause_box = QCheckBox("Pause (do not record)", self)
            self.pause_box.setChecked(cb.is_paused())
            self.pause_box.toggled.connect(cb.set_paused)
            self.clear_btn = QPushButton("Clear", self)
            self.clear_btn.clicked.connect(self.clear_history)
            row.addWidget(self.pause_box, 1)
            row.addWidget(self.clear_btn)
            self.layout_.addLayout(row)

        def refresh(self) -> None:
            self.list.clear()
            items = self.cb.history()
            for _id, text, _created in items:
                line = " ".join(text.split())
                item = plain_item(line if len(line) <= 120 else line[:117] + "...", selectable=True)
                item.setData(Qt.UserRole, text)
                self.list.addItem(item)
            self.pause_box.blockSignals(True)
            self.pause_box.setChecked(self.cb.is_paused())
            self.pause_box.blockSignals(False)
            self.status.setText(f"{len(items)} item{'s' if len(items) != 1 else ''}")

        def copy_back(self, item: Any) -> None:
            text = item.data(Qt.UserRole)
            if not isinstance(text, str):
                return
            if not self.cb.put_on_clipboard(text):          # no watcher running: write it directly (we are on the Qt thread)
                QGuiApplication.clipboard().setText(text)
            self.status.setText("Copied to the clipboard.")

        def clear_history(self) -> None:
            n = self.cb.count()
            if n and _confirm(self, "Clear clipboard history", f"Delete all {n} item{'s' if n != 1 else ''} from the clipboard history?"):
                self.cb.clear()
                self.refresh()

    class TodoPanel(_Panel):
        """The plain checklist: used when TODO_VIEW is "list" or the web to-do window cannot start."""
        key = "todo"
        size = (360, 420)

        def build(self) -> None:
            self.layout_.addWidget(QLabel("Tick an item when it is done.", self))
            self.list = read_only_list(self)
            self.list.itemChanged.connect(self.item_changed)
            self.layout_.addWidget(self.list, 1)

        def refresh(self) -> None:
            from tools import notes

            with notes._db() as con:
                rows = con.execute("SELECT id, text, list_name FROM todos WHERE done = 0 ORDER BY list_name, id LIMIT 200").fetchall()
            self.list.blockSignals(True)
            self.list.clear()
            for r in rows:
                label = r["text"] + (f"   ({r['list_name']})" if r["list_name"] != "todo" else "")
                item = QListWidgetItem(label)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Unchecked)
                item.setData(Qt.UserRole, int(r["id"]))
                self.list.addItem(item)
            self.list.blockSignals(False)
            self.status.setText(f"{len(rows)} open" if rows else "Nothing to do.")

        def item_changed(self, item: Any) -> None:
            if item.checkState() != Qt.Checked:
                return
            from tools import notes

            res = notes.complete_todo(id=int(item.data(Qt.UserRole)))
            self.refresh()
            if not res.ok:
                self.status.setText("That one couldn't be completed.")

    class NotesPanel(_Panel):
        key = "notes"
        size = (460, 480)

        def build(self) -> None:
            self.list = read_only_list(self, selectable=True)
            self.list.setMaximumHeight(170)
            self.list.currentItemChanged.connect(self.show_note)
            self.text = QPlainTextEdit(self)
            self.text.setReadOnly(True)
            self.layout_.addWidget(self.list)
            self.layout_.addWidget(self.text, 1)

        def refresh(self) -> None:
            from tools import notes

            with notes._db() as con:
                rows = con.execute("SELECT id, title, created, body FROM notes_index ORDER BY id DESC LIMIT 200").fetchall()
            self.list.blockSignals(True)
            self.list.clear()
            self.text.clear()
            for r in rows:
                item = plain_item(f"{r['title']}   ({str(r['created'])[:10]})", selectable=True)
                item.setData(Qt.UserRole, str(r["body"]))
                self.list.addItem(item)
            self.list.blockSignals(False)
            self.status.setText(f"{len(rows)} note{'s' if len(rows) != 1 else ''}" if rows else "No notes yet.")

        def show_note(self, current: Any, _previous: Any = None) -> None:
            self.text.setPlainText(current.data(Qt.UserRole) if current is not None else "")

    _classes_cache.update(calendar=CalendarPanel, clipboard=ClipboardPanel, todo=TodoPanel, notes=NotesPanel)
    return _classes_cache


# ------------------------------------------------------------------ opening (Qt main thread)

def _show_now(key: str) -> Any:
    """Main thread only: reuse the open window (refreshed, in front) or create it."""
    from shiboken6 import isValid

    w = _open.get(key)
    if w is not None and isValid(w):
        w.refresh()
    else:
        w = _new_window(key)
        _open[key] = w
    w.show()
    w.raise_()
    w.activateWindow()
    return w


def _new_window(key: str) -> Any:
    """A new window for ``key``. Calendar and to-do are the Almanac pages; when one cannot start the plain list opens instead."""
    if {"calendar": CALENDAR_VIEW, "todo": TODO_VIEW}.get(key) == "web":
        try:
            if key not in _almanac_cls:
                import almanac_panel

                _almanac_cls[key] = almanac_panel.build(_open, key)
            return _almanac_cls[key]()
        except Exception:
            log.warning("the web %s window could not start; opening the plain list", key, exc_info=True)
    return _widget_classes()[key]()


def open_panels() -> dict[str, Any]:
    """The windows that are open right now (name -> widget)."""
    return dict(_open)


def close_all() -> None:
    for w in list(_open.values()):
        try:
            w.close()
        except RuntimeError:
            pass
    _open.clear()


def _get_dispatcher(app: Any) -> Any:
    global _dispatcher
    with _dispatch_lock:
        if _dispatcher is None:
            from PySide6.QtCore import QObject, Qt, Signal, Slot

            class _Dispatcher(QObject):
                open_requested = Signal(str)

                def __init__(self) -> None:
                    super().__init__()
                    self.open_requested.connect(self._open, Qt.QueuedConnection)

                @Slot(str)
                def _open(self, key: str) -> None:
                    try:
                        _show_now(key)
                    except Exception:
                        log.warning("could not open the %s panel", key, exc_info=True)

            d = _Dispatcher()
            if d.thread() != app.thread():
                d.moveToThread(app.thread())         # created on a worker thread: hand it to the Qt thread
            _dispatcher = d
        return _dispatcher


def show_panel(name: str) -> bool:
    """Open (or bring forward) a panel. Safe from any thread. False for an unknown name or no desktop."""
    key = normalize(name)
    if key is None:
        return False
    try:
        from PySide6.QtCore import QCoreApplication, QThread
        from PySide6.QtWidgets import QApplication
    except ImportError:
        return False
    app = QCoreApplication.instance()
    if app is None or not isinstance(app, QApplication):
        return False
    if QThread.currentThread() == app.thread():
        try:
            _show_now(key)
        except Exception:
            log.warning("could not open the %s panel", key, exc_info=True)
            return False
        return True
    _get_dispatcher(app).open_requested.emit(key)
    return True
