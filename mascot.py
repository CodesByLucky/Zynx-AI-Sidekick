"""The face: mascot window, chat box, approval card, tray icon.

    create_mascot(bridge, cfg) -> QWidget      (call on the Qt main thread, after QApplication exists)

Spec: PDF pages 15-18 (interaction rules, Diagram E) and 29 (full-screen rule).
  * frameless, translucent, always-on-top Tool window ~128x128; drag by storing the cursor offset
  * press then move < 5 px = click (toggle the chat box beside the mascot), >= 5 px = drag
  * right-click menu: Mute mic, Hide for 1 hour, Pause bot, Open logs, Quit; the tray has the same
    menu plus Resume (the ONLY place safety.clear_paused is ever called, always via="local")
  * one QMovie per state from assets/mascot/<state>.gif (fallback: idle.gif), ~10 fps, animation stops
    when hidden / asleep / paused; needs_approval is a static frame plus a slow pulse
  * approval card shows the raw summary verbatim with Approve / Deny
  * choice card (bus.ask_choice): one button per file the search could not tell apart, keys 1-5, no authority
  * tray: "Pause indexing" / "Rebuild index" for the file memory, shown only when it is on
  * full-screen app in front => mascot hides and voice replies become toasts

All widget work happens on the Qt main thread; other threads only emit Bridge signals.
"""
from __future__ import annotations

import ctypes
import html
import json
import logging
import math
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, QPoint, QRect, QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import (QColor, QFontMetrics, QGuiApplication, QIcon, QMovie, QPainter, QPainterPath, QPen,
                           QPixmap, QTextOption)
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QLineEdit, QMenu, QPlainTextEdit,
                               QPushButton, QSystemTrayIcon, QVBoxLayout, QWidget)

import bus
import config
import health

log = logging.getLogger("zynx.mascot")

SIZE = 128                        # mascot window edge, px
CLICK_DRAG_PX = 5                  # PDF p.16: < 5 px is a click, >= 5 px is a drag
HIDE_SECONDS = 3600                # "Hide for 1 hour"
ERROR_SECONDS = 3.0                # Error state lasts 3 s, then Idle
SPEAKING_MAX_S = 45.0              # safety net: TTS normally ends "speaking" itself; never stay stuck longer
SPOKEN_MAX_CHARS = 300             # chat replies longer than this are not spoken (matches main.py)
SLEEP_AFTER_S = 600.0              # 10 minutes of Idle with no activity => Sleeping
FULLSCREEN_POLL_MS = 2000
POS_FILE: Path = config.DATA_DIR / "mascot_pos.json"       # deviation: config.yaml is not ours to edit

# state -> gif file stem (needs_approval/remote_task use the shorter art names)
STATE_FILES = {"needs_approval": "approval", "remote_task": "remote"}
STATIC_STATES = ("sleeping", "needs_approval")             # no GIF clock: first frame (+ pulse)
CAPTION_STATES = ("thinking", "working", "remote_task")
FALLBACK_COLORS = {
    "idle": "#46bebe", "listening": "#64e1af", "thinking": "#738ceb", "working": "#f0a546",
    "speaking": "#69cd7d", "needs_approval": "#ffb93c", "remote_task": "#a078e1",
    "error": "#f0787d", "sleeping": "#969eac",
}


# ---------------------------------------------------------------- lazy collaborators (patched in tests)

def _safety() -> Any:
    import safety

    return safety


def _voice() -> Any:
    import voice

    return voice


def _tts() -> Any:
    import tts

    return tts


def _filememory() -> Any:
    """The file-memory package, imported only when the tray menu opens or an indexing item is clicked (never at
    start-up: the idle budget has no room for it)."""
    import filememory

    return filememory


def _show_panel(name: str) -> None:
    """Open one of the small on-demand windows (panels.py). Runs on the Qt thread (a menu click)."""
    try:
        import panels

        panels.show_panel(name)
    except Exception:
        log.warning("could not open the %s panel", name, exc_info=True)


def _add_panel_actions(menu: Any) -> None:
    """Calendar / Clipboard / To-do / Notes entries (plain windows that exist only while open)."""
    menu.addSeparator()
    for label, name in (("Calendar", "calendar"), ("Clipboard", "clipboard"), ("To-do", "todo"), ("Notes", "notes")):
        menu.addAction(label).triggered.connect(lambda _checked=False, n=name: _show_panel(n))


# ---------------------------------------------------------------- pure helpers

def gif_for_state(state: str, directory: Optional[Path] = None) -> Optional[Path]:
    """assets/mascot/<state>.gif, else idle.gif, else None (the window then draws a plain blob)."""
    d = Path(directory) if directory is not None else config.MASCOT_DIR
    p = d / f"{STATE_FILES.get(state, state)}.gif"
    if p.exists():
        return p
    idle = d / "idle.gif"
    return idle if idle.exists() else None


class ClickDragTracker:
    """Press, move, release => "click" (moved < 5 px) or "drag" (>= 5 px). Pure logic, no Qt widgets."""

    def __init__(self, threshold: int = CLICK_DRAG_PX) -> None:
        self.threshold = threshold
        self.active = False
        self.dragging = False
        self._press = QPoint()
        self._offset = QPoint()

    def press(self, global_pos: QPoint, window_pos: QPoint) -> None:
        self._press = QPoint(global_pos)
        self._offset = global_pos - window_pos          # cursor offset inside the window
        self.active = True
        self.dragging = False

    def move(self, global_pos: QPoint) -> Optional[QPoint]:
        """New window position once the press has become a drag, else None."""
        if not self.active:
            return None
        if not self.dragging:
            d = global_pos - self._press
            if math.hypot(d.x(), d.y()) < self.threshold:
                return None
            self.dragging = True
        return global_pos - self._offset

    def release(self) -> str:
        if not self.active:
            return "none"
        self.active = False
        return "drag" if self.dragging else "click"


def clamp_position(x: int, y: int, screens: list[QRect], size: int = SIZE) -> tuple[int, int]:
    """Keep the mascot on a screen: unchanged if its centre is on one, else bottom-right of the first."""
    if not screens:
        return x, y
    cx, cy = x + size // 2, y + size // 2
    for r in screens:
        if r.contains(cx, cy):
            return x, y
    r = screens[0]
    return max(r.left(), r.right() - size - 24), max(r.top(), r.bottom() - size - 24)


def place_beside(size: QSize, anchor: QRect, avail: QRect, gap: int = 8) -> QPoint:
    """Top-left for a popup of `size` to the right of `anchor` (left if no room), bottoms aligned."""
    x = anchor.right() + gap
    if x + size.width() > avail.right():
        x = anchor.left() - size.width() - gap
    y = anchor.bottom() - size.height()
    x = max(avail.left(), min(x, avail.right() - size.width()))
    y = max(avail.top(), min(y, avail.bottom() - size.height()))
    return QPoint(x, y)


def place_above(size: QSize, anchor: QRect, avail: QRect, gap: int = 4, lift: int = 0) -> QPoint:
    """Top-left for a popup centred above `anchor` (below it if there is no room above)."""
    x = anchor.center().x() - size.width() // 2
    y = anchor.top() - size.height() - gap - lift
    if y < avail.top():
        y = anchor.bottom() + gap + lift                     # no room above: stack downward instead
    x = max(avail.left(), min(x, avail.right() - size.width()))
    y = max(avail.top(), min(y, avail.bottom() - size.height()))
    return QPoint(x, y)


def load_position() -> Optional[tuple[int, int]]:
    try:
        d = json.loads(POS_FILE.read_text(encoding="utf-8"))
        return int(d["x"]), int(d["y"])
    except Exception:
        return None


def save_position(x: int, y: int) -> None:
    try:
        POS_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = POS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"x": int(x), "y": int(y)}), encoding="utf-8")
        os.replace(tmp, POS_FILE)
    except Exception:
        log.warning("could not save the mascot position", exc_info=True)


def is_fullscreen_window(win: tuple[int, int, int, int], mon: tuple[int, int, int, int], style: int = 0) -> bool:
    """A window that covers its whole monitor and has no title bar (WS_CAPTION) is full screen.
    The caption test keeps maximised normal windows (taskbar auto-hide) from counting."""
    WS_CAPTION = 0x00C00000
    covers = win[0] <= mon[0] and win[1] <= mon[1] and win[2] >= mon[2] and win[3] >= mon[3]
    return covers and (style & WS_CAPTION) != WS_CAPTION


class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long), ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_ulong), ("rcMonitor", _RECT), ("rcWork", _RECT), ("dwFlags", ctypes.c_ulong)]


def foreground_is_fullscreen() -> bool:
    """Foreground window covers the monitor (GetForegroundWindow / GetWindowRect), PDF p.29."""
    if sys.platform != "win32":
        return False
    try:
        u = ctypes.WinDLL("user32")                        # private handle: no global prototype changes
        u.GetForegroundWindow.restype = ctypes.c_void_p
        hwnd = u.GetForegroundWindow()
        if not hwnd:
            return False
        pid = ctypes.c_ulong(0)
        u.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
        if pid.value == os.getpid():
            return False                                   # our own chat box is not a "full screen app"
        cls = ctypes.create_unicode_buffer(64)
        u.GetClassNameW(ctypes.c_void_p(hwnd), cls, 64)
        if cls.value in ("Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"):
            return False                                   # the desktop itself covers the monitor
        rect = _RECT()
        u.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect))
        u.MonitorFromWindow.restype = ctypes.c_void_p
        mon = u.MonitorFromWindow(ctypes.c_void_p(hwnd), 2)   # MONITOR_DEFAULTTONEAREST
        info = _MONITORINFO()
        info.cbSize = ctypes.sizeof(_MONITORINFO)
        if not u.GetMonitorInfoW(ctypes.c_void_p(mon), ctypes.byref(info)):
            return False
        style = u.GetWindowLongW(ctypes.c_void_p(hwnd), -16) & 0xFFFFFFFF   # GWL_STYLE
        m = info.rcMonitor
        return is_fullscreen_window((rect.left, rect.top, rect.right, rect.bottom),
                                    (m.left, m.top, m.right, m.bottom), style)
    except Exception:
        return False


class FullscreenWatcher(QObject):
    """Polls every ~2 s; emits changed(bool) only when the answer flips."""

    changed = Signal(bool)

    def __init__(self, probe: Callable[[], bool] = foreground_is_fullscreen, parent: Optional[QObject] = None,
                 interval_ms: int = FULLSCREEN_POLL_MS) -> None:
        super().__init__(parent)
        self._probe = probe
        self.value = False
        self._timer = QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self.poll)

    def start(self) -> None:
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def poll(self) -> None:
        try:
            v = bool(self._probe())
        except Exception:
            v = False
        if v != self.value:
            self.value = v
            self.changed.emit(v)


# ---------------------------------------------------------------- small popup widgets

_DARK = QColor(24, 32, 48, 235)
_BORDER = QColor(110, 190, 200, 255)
_AMBER = QColor(255, 185, 60, 255)


class _RoundedPanel(QWidget):
    """Frameless translucent top-most panel with a rounded dark background."""

    def __init__(self, border: QColor = _BORDER, radius: int = 14, focusable: bool = True) -> None:
        flags = Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
        if not focusable:
            flags |= Qt.WindowDoesNotAcceptFocus
        super().__init__(None, flags)
        self.setAttribute(Qt.WA_TranslucentBackground)
        if not focusable:
            self.setAttribute(Qt.WA_ShowWithoutActivating)
        self._border = border
        self._radius = radius

    def paintEvent(self, _e: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(self.rect().adjusted(1, 1, -1, -1), self._radius, self._radius)
        p.fillPath(path, _DARK)
        p.setPen(QPen(self._border, 1.6))
        p.drawPath(path)


class Bubble(_RoundedPanel):
    """Speech bubble / working caption above the mascot. Never takes input or focus."""

    def __init__(self) -> None:
        super().__init__(focusable=False)
        self.setWindowFlag(Qt.WindowTransparentForInput, True)
        self._label = QLabel(self)
        self._label.setWordWrap(True)
        self._label.setTextFormat(Qt.PlainText)
        self._label.setStyleSheet("color: #f2f6fa; font-size: 12px; background: transparent;")
        self._label.setMaximumWidth(250)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 9)
        lay.addWidget(self._label)
        self._caption = ""
        self._say = ""
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._say_expired)
        self.anchor: Optional[QRect] = None
        self.enabled = True

    @property
    def text(self) -> str:
        return self._label.text()

    def show_say(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        self._say = text if len(text) <= 220 else text[:217].rstrip() + "..."
        self._timer.start(int(min(14000, 3500 + 55 * len(self._say))))
        self._refresh()

    def set_caption(self, text: str) -> None:
        self._caption = (text or "").strip()
        self._refresh()

    def clear_caption(self) -> None:
        if self._caption:
            self._caption = ""
            self._refresh()

    def clear_all(self) -> None:
        self._say = self._caption = ""
        self._timer.stop()
        self._refresh()

    def _say_expired(self) -> None:
        self._say = ""
        self._refresh()

    def _refresh(self) -> None:
        text = self._say or self._caption
        if not text or not self.enabled:
            self.hide()
            return
        self._label.setText(text)
        self.adjustSize()
        self.reposition()
        if not self.isVisible():
            self.show()

    def reposition(self) -> None:
        if self.anchor is None:
            return
        avail = _avail_for(self.anchor)
        self.move(place_above(self.size(), self.anchor, avail))


class ChatBox(_RoundedPanel):
    """Small rounded text field with the last few exchanges above it. Enter sends, Esc closes."""

    submitted = Signal(str)
    MAX_LINES = 6

    def __init__(self) -> None:
        super().__init__()
        self._history: deque[tuple[str, str]] = deque(maxlen=self.MAX_LINES)
        self._log = QLabel(self)
        self._log.setWordWrap(True)
        self._log.setTextFormat(Qt.RichText)
        self._log.setAlignment(Qt.AlignLeft | Qt.AlignBottom)
        self._log.setMaximumWidth(300)
        self._log.setStyleSheet("color: #e8eef5; font-size: 12px; background: transparent;")
        self._log.hide()
        self.edit = QLineEdit(self)
        self.edit.setPlaceholderText("Ask Zynx...")
        self.edit.setMaxLength(1000)
        self.edit.setStyleSheet(
            "QLineEdit { background: rgba(255,255,255,0.10); color: #ffffff; border: 1px solid #5fb8c4;"
            " border-radius: 11px; padding: 6px 10px; font-size: 13px; }")
        self.edit.returnPressed.connect(self._enter)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)
        lay.addWidget(self._log)
        lay.addWidget(self.edit)
        self.setFixedWidth(324)

    @property
    def history(self) -> list[tuple[str, str]]:
        return list(self._history)

    def add_message(self, role: str, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        self._history.append(("user" if role == "user" else "assistant", text))
        rows = []
        for r, t in self._history:
            who, col = ("You", "#7fe3e3") if r == "user" else ("Zynx", "#ffd27f")
            rows.append(f'<b style="color:{col}">{who}</b>&nbsp; {html.escape(t[:600]).replace(chr(10), "<br>")}')
        self._log.setText("<br>".join(rows))
        self._log.show()
        self._fit()

    def _fit(self) -> None:
        lay = self.layout()
        lay.activate()
        self.resize(self.width(), lay.totalHeightForWidth(self.width()))

    def _enter(self) -> None:
        text = self.edit.text().strip()
        if not text:
            return
        self.edit.clear()
        self.submitted.emit(text)

    def show_beside(self, anchor: QRect, activate: bool = True) -> None:
        self._fit()
        avail = _avail_for(anchor)
        self.move(place_beside(self.size(), anchor, avail))
        if not activate:
            self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.show()
        self.raise_()
        if activate:
            self.activateWindow()
            self.edit.setFocus()
        else:
            self.setAttribute(Qt.WA_ShowWithoutActivating, False)

    def keyPressEvent(self, e: Any) -> None:
        if e.key() == Qt.Key_Escape:
            self.hide()
            return
        super().keyPressEvent(e)


class ApprovalCard(_RoundedPanel):
    """The card for one approval request. Shows req["summary"] verbatim (plain text, never rewritten).

    It never takes keyboard focus and has no default button, so a stray Enter cannot approve."""

    decided = Signal(str, bool)           # (approval_id, approved)

    def __init__(self, req: dict) -> None:
        super().__init__(border=_AMBER, focusable=False)
        self.req_id = str(req.get("id", ""))
        self.expires_at = float(req.get("expires_at") or 0)
        summary = req.get("summary")
        if summary is None:                                   # contract says it is always there; stay safe
            summary = f"{req.get('tool', '?')}({req.get('args', {})!r})"
        self.summary = str(summary)
        title = QLabel("Zynx wants to run this", self)
        title.setStyleSheet("color: #ffd27f; font-weight: bold; font-size: 12px; background: transparent;")
        self.summary_box = QPlainTextEdit(self)
        self.summary_box.setReadOnly(True)
        self.summary_box.setPlainText(self.summary)
        self.summary_box.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        self.summary_box.setFocusPolicy(Qt.NoFocus)
        self.summary_box.setFixedSize(340, 84)
        self.summary_box.setStyleSheet(
            "QPlainTextEdit { background: rgba(0,0,0,0.30); color: #ffffff; border: 1px solid #6b5a30;"
            " border-radius: 8px; font-family: Consolas, 'Courier New', monospace; font-size: 12px; }")
        src = str(req.get("source", "") or "")
        self.info = QLabel(f"from {src}" if src else "", self)
        self.info.setTextFormat(Qt.PlainText)                 # request fields are never parsed as markup
        self.info.setStyleSheet("color: #aab6c6; font-size: 11px; background: transparent;")
        self.approve_btn = QPushButton("Approve", self)
        self.deny_btn = QPushButton("Deny", self)
        for b, col in ((self.approve_btn, "#2e9e5b"), (self.deny_btn, "#c0443f")):
            b.setAutoDefault(False)
            b.setDefault(False)
            b.setFocusPolicy(Qt.NoFocus)
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(f"QPushButton {{ background: {col}; color: white; border: none; border-radius: 9px;"
                            " padding: 7px 18px; font-weight: bold; } QPushButton:disabled { background: #555; }")
        self.approve_btn.clicked.connect(lambda: self._decide(True))
        self.deny_btn.clicked.connect(lambda: self._decide(False))
        self.error = QLabel("", self)
        self.error.setTextFormat(Qt.PlainText)
        self.error.setStyleSheet("color: #ff9a96; font-size: 11px; background: transparent;")
        self.error.hide()
        row = QHBoxLayout()
        row.addWidget(self.approve_btn)
        row.addWidget(self.deny_btn)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 12)
        lay.setSpacing(7)
        lay.addWidget(title)
        lay.addWidget(self.summary_box)
        lay.addWidget(self.info)
        lay.addLayout(row)
        lay.addWidget(self.error)
        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(1000)
        self._tick_timer.timeout.connect(self._tick)
        self._src = src

    def start_countdown(self) -> None:
        self._tick()
        self._tick_timer.start()

    def _tick(self) -> None:
        if self.expires_at <= 0:
            return
        left = max(0, int(self.expires_at - time.time()))
        extra = f"expires in {left // 60}:{left % 60:02d}"
        self.info.setText(f"from {self._src} - {extra}" if self._src else extra)

    def _decide(self, approved: bool) -> None:
        self.set_busy(True)
        self.decided.emit(self.req_id, approved)

    def set_busy(self, busy: bool) -> None:
        self.approve_btn.setEnabled(not busy)
        self.deny_btn.setEnabled(not busy)

    def show_error(self, text: str) -> None:
        self.error.setText(text)
        self.error.show()
        self.set_busy(False)

    def closeEvent(self, e: Any) -> None:
        self._tick_timer.stop()
        super().closeEvent(e)


class ChoiceCard(_RoundedPanel):
    """The card for one file choice (bus.ask_choice): "which of these did you mean?", one button per option.

    Same look as the approval card. It carries no authority (the approval card still comes afterwards), so unlike
    the approval card it can take keys: click it, then press 1-5 to pick or Esc for "none of these". It is shown
    without stealing focus, so a stray digit typed into another window never lands here. Closing it, or letting
    it run out, answers "none". Text is shown as plain text, never as markup."""

    chosen = Signal(str, int)             # (choice_id, option index); -1 = none of these / closed
    MAX_OPTIONS = 5
    _KEYS = {Qt.Key_1: 0, Qt.Key_2: 1, Qt.Key_3: 2, Qt.Key_4: 3, Qt.Key_5: 4}

    def __init__(self, req: dict) -> None:
        super().__init__(border=_AMBER)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.choice_id = str(req.get("id", ""))
        try:
            self.expires_at = float(req.get("expires_at") or 0)
        except (TypeError, ValueError):
            self.expires_at = 0.0
        self.summary = str(req.get("summary") or "Which one?")
        self.options = [str(o) for o in (req.get("options") or [])][: self.MAX_OPTIONS]
        self._src = str(req.get("source", "") or "")
        self._answered = False
        title = QLabel("Zynx needs you to pick one", self)
        title.setStyleSheet("color: #ffd27f; font-weight: bold; font-size: 12px; background: transparent;")
        self.summary_label = QLabel(self.summary, self)
        self.summary_label.setTextFormat(Qt.PlainText)
        self.summary_label.setWordWrap(True)
        self.summary_label.setFixedWidth(340)
        self.summary_label.setStyleSheet("color: #ffffff; font-size: 12px; background: transparent;")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 12)
        lay.setSpacing(7)
        lay.addWidget(title)
        lay.addWidget(self.summary_label)
        self.option_buttons: list[QPushButton] = []
        metrics = QFontMetrics(self.font())
        for i, name in enumerate(self.options):
            b = QPushButton(self)
            shown = metrics.elidedText(f"{i + 1}  {name}", Qt.ElideMiddle, 300)
            b.setText(shown.replace("&", "&&"))              # a lone "&" would turn into a keyboard mnemonic
            b.setToolTip(f"<span>{html.escape(name)}</span>")   # the whole name; explicit markup so it is not guessed
            self._style_button(b, "#2f7f8f", bold=True)
            b.clicked.connect(lambda _checked=False, n=i: self._choose(n))
            self.option_buttons.append(b)
            lay.addWidget(b)
        self.none_btn = QPushButton("None of these (Esc)", self)
        self._style_button(self.none_btn, "#555b66", bold=False)
        self.none_btn.clicked.connect(lambda: self._choose(-1))
        self.info = QLabel("", self)
        self.info.setTextFormat(Qt.PlainText)
        self.info.setStyleSheet("color: #aab6c6; font-size: 11px; background: transparent;")
        self.error = QLabel("", self)
        self.error.setTextFormat(Qt.PlainText)
        self.error.setStyleSheet("color: #ff9a96; font-size: 11px; background: transparent;")
        self.error.hide()
        lay.addWidget(self.none_btn)
        lay.addWidget(self.info)
        lay.addWidget(self.error)
        self.setFixedWidth(372)
        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(1000)
        self._tick_timer.timeout.connect(self._tick)

    @staticmethod
    def _style_button(b: QPushButton, colour: str, bold: bool) -> None:
        b.setAutoDefault(False)                              # no default button: a stray Enter picks nothing
        b.setDefault(False)
        b.setFocusPolicy(Qt.NoFocus)
        b.setCursor(Qt.PointingHandCursor)
        b.setStyleSheet(f"QPushButton {{ background: {colour}; color: white; border: none; border-radius: 9px;"
                        f" padding: 7px 14px; text-align: left; font-weight: {'bold' if bold else 'normal'}; }}"
                        " QPushButton:disabled { background: #555; }")

    def start_countdown(self) -> None:
        self._tick()
        self._tick_timer.start()

    def _tick(self) -> None:
        if self.expires_at <= 0:
            return
        left = max(0, int(self.expires_at - time.time()))
        extra = f"expires in {left // 60}:{left % 60:02d} - keys 1-{len(self.options)}"
        self.info.setText(f"from {self._src} - {extra}" if self._src else extra)
        if time.time() >= self.expires_at + 1.0:             # the core has timed it out; do not leave a dead card
            self._choose(-1)

    def _choose(self, index: int) -> None:
        if self._answered:
            return
        self._answered = True
        self.set_busy(True)
        self.chosen.emit(self.choice_id, index)

    def set_busy(self, busy: bool) -> None:
        for b in (*self.option_buttons, self.none_btn):
            b.setEnabled(not busy)

    def show_error(self, text: str) -> None:
        """The answer could not be recorded: say so and let the owner try again."""
        self._answered = False
        self.error.setText(text)
        self.error.show()
        self.set_busy(False)

    def finish(self) -> None:
        """Close from the program's side (already answered, or the core says it is over): no answer is sent."""
        self._answered = True
        self.close()
        self.deleteLater()

    def keyPressEvent(self, e: Any) -> None:
        idx = self._KEYS.get(e.key())
        if idx is not None and idx < len(self.options):
            self._choose(idx)
            return
        if e.key() == Qt.Key_Escape:
            self._choose(-1)
            return
        super().keyPressEvent(e)

    def closeEvent(self, e: Any) -> None:
        self._tick_timer.stop()
        if not self._answered:                               # closed by any other route: that is "none of these"
            self._answered = True
            self.chosen.emit(self.choice_id, -1)
        super().closeEvent(e)


def _avail_for(anchor: QRect) -> QRect:
    scr = QGuiApplication.screenAt(anchor.center()) or QGuiApplication.primaryScreen()
    return scr.availableGeometry() if scr is not None else QRect(0, 0, 1920, 1080)


# ---------------------------------------------------------------- the mascot window

class MascotWindow(QWidget):
    _health_changed = Signal()          # health.report() may run on any thread; the signal hops to the GUI thread

    def __init__(self, bridge: Any, cfg: dict, movies_dir: Optional[Path] = None,
                 fullscreen_probe: Callable[[], bool] = foreground_is_fullscreen) -> None:
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(SIZE, SIZE)
        self.setWindowTitle("Zynx")
        self.setToolTip("Zynx")
        self.bridge = bridge
        mcfg = dict((cfg or {}).get("mascot") or {})
        self._movies_dir = Path(movies_dir) if movies_dir is not None else config.MASCOT_DIR
        self._fps = float(mcfg.get("fps", 10))
        self._sleep_after_s = float(mcfg.get("sleep_after_s", SLEEP_AFTER_S))
        self._default_pos = (int(mcfg.get("x", 1650)), int(mcfg.get("y", 820)))

        self._state = "idle"
        self._paused = False
        self._muted = False
        self._asleep = False
        self._hidden_by_user = False
        self._fullscreen = False
        self._display = ""
        self._movies: dict[str, Optional[QMovie]] = {}
        self._movie: Optional[QMovie] = None
        self._tracker = ClickDragTracker()
        self._cards: dict[str, ApprovalCard] = {}
        self._choice_card: Optional[ChoiceCard] = None
        self._index_paused = False                 # our own memory of the indexing pause, if the index cannot say
        self._index_thread: Optional[threading.Thread] = None
        self._last_toast: tuple[str, str, float] = ("", "", 0.0)

        self.bubble = Bubble()
        self.chat = ChatBox()
        self.chat.submitted.connect(self.on_chat_submit)

        self._error_timer = QTimer(self)
        self._error_timer.setSingleShot(True)
        self._error_timer.timeout.connect(self._error_over)
        self._sleep_timer = QTimer(self)
        self._sleep_timer.setSingleShot(True)
        self._sleep_timer.timeout.connect(self._fall_asleep)
        self._speak_timer = QTimer(self)
        self._speak_timer.setSingleShot(True)
        self._speak_timer.timeout.connect(self._speaking_over)
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.show_mascot)
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(120)
        self._pulse_timer.timeout.connect(self._pulse_tick)
        self._pulse_phase = 0.0

        self.watcher = FullscreenWatcher(fullscreen_probe, self)
        self.watcher.changed.connect(self.on_fullscreen)

        self._build_menus()
        self._build_tray()
        self._connect_bridge()
        # Tray tooltip = health.summary(). Refreshed when the menu opens, on every state change and the moment a
        # component's health changes (event driven: no timer).
        self.tray_menu.aboutToShow.connect(self._refresh_tray_tooltip)
        self.tray_menu.aboutToShow.connect(self._refresh_index_actions)
        self._health_changed.connect(self._refresh_tray_tooltip)
        self._health_cb = lambda: self._health_changed.emit()      # a plain function: compared by identity
        health.subscribe(self._health_cb)

        x, y = load_position() or self._default_pos
        screens = [s.availableGeometry() for s in QGuiApplication.screens()]
        self.move(*clamp_position(x, y, screens))
        self._refresh_display()

    # ------------------------------------------------------------ wiring

    def _connect_bridge(self) -> None:
        b = self.bridge
        b.state_changed.connect(self.on_state)
        b.caption.connect(self.on_caption)
        b.say.connect(self.on_say)
        b.chat_message.connect(self.on_chat_message)
        b.ask_approval.connect(self.on_ask_approval)
        b.approval_done.connect(self.on_approval_done)
        b.ask_choice.connect(self.on_ask_choice)
        b.choice_done.connect(self.on_choice_done)
        b.toast.connect(self.on_toast)
        b.paused_changed.connect(self.on_paused)
        b.mic_muted_changed.connect(self.on_mic_muted)

    def start(self) -> None:
        """Show the mascot and start the cheap background timers."""
        self.bubble.anchor = self.frameGeometry()
        self._update_visibility()
        self.watcher.start()
        if self.tray.isSystemTrayAvailable():
            self.tray.show()
        self._restart_sleep_timer()

    def closeEvent(self, e: Any) -> None:
        """main.py stops the mascot with .close(): remove the tray icon and save the position too."""
        self.shutdown()
        super().closeEvent(e)

    def shutdown(self) -> None:
        health.unsubscribe(self._health_cb)
        self.watcher.stop()
        for t in (self._error_timer, self._speak_timer, self._sleep_timer, self._hide_timer, self._pulse_timer):
            t.stop()
        save_position(self.x(), self.y())
        self.tray.hide()
        for w in (self.bubble, self.chat, *self._cards.values()):
            w.hide()
        if self._choice_card is not None:
            self._choice_card.finish()                 # the process is going away: no answer is sent
            self._choice_card = None
        self.hide()

    # ------------------------------------------------------------ menus + tray

    def _build_menus(self) -> None:
        self.menu = QMenu(self)
        self.act_mute = self.menu.addAction("Mute mic")
        self.act_mute.setCheckable(True)
        self.act_mute.toggled.connect(self._on_mute_toggled)
        self.act_hide = self.menu.addAction("Hide for 1 hour")
        self.act_hide.triggered.connect(lambda: self.hide_for(HIDE_SECONDS))
        self.act_pause = self.menu.addAction("Pause bot (kill switch)")
        self.act_pause.triggered.connect(self.do_pause)
        self.act_logs = self.menu.addAction("Open logs")
        self.act_logs.triggered.connect(self.open_logs)
        self.act_quit = self.menu.addAction("Quit")
        self.act_quit.triggered.connect(self.do_quit)
        _add_panel_actions(self.menu)          # after Quit: the first five entries are pinned by tests/test_mascot.py

        self.tray_menu = QMenu()
        self.tray_show = self.tray_menu.addAction("Show mascot")
        self.tray_show.triggered.connect(self.show_mascot)
        self.tray_mute = self.tray_menu.addAction("Mute mic")
        self.tray_mute.setCheckable(True)
        self.tray_mute.toggled.connect(self._on_mute_toggled)
        self.tray_hide = self.tray_menu.addAction("Hide for 1 hour")
        self.tray_hide.triggered.connect(lambda: self.hide_for(HIDE_SECONDS))
        self.tray_pause = self.tray_menu.addAction("Pause bot (kill switch)")
        self.tray_pause.triggered.connect(self.do_pause)
        self.tray_resume = self.tray_menu.addAction("Resume")
        self.tray_resume.triggered.connect(self.do_resume)
        self.tray_resume.setEnabled(False)
        _add_panel_actions(self.tray_menu)
        # File index (filememory): hidden until the menu is opened and the index is known to be on. Built without
        # importing filememory; _refresh_index_actions does that, when the menu opens.
        self.tray_index_sep = self.tray_menu.addSeparator()
        self.tray_index_pause = self.tray_menu.addAction("Pause indexing")
        self.tray_index_pause.triggered.connect(self.do_index_pause_toggle)
        self.tray_index_rebuild = self.tray_menu.addAction("Rebuild index")
        self.tray_index_rebuild.triggered.connect(self.do_index_rebuild)
        self._set_index_actions_visible(False)
        self.tray_logs = self.tray_menu.addAction("Open logs")
        self.tray_logs.triggered.connect(self.open_logs)
        self.tray_quit = self.tray_menu.addAction("Quit")
        self.tray_quit.triggered.connect(self.do_quit)

    def _build_tray(self) -> None:
        self.tray = QSystemTrayIcon(self._make_icon(), self)
        self.tray.setToolTip(self.tray_tooltip())
        self.tray.setContextMenu(self.tray_menu)
        self.tray.activated.connect(self._on_tray_activated)

    @staticmethod
    def tray_tooltip() -> str:
        """'Zynx: all ok' or 'Zynx: voice: mic stream died' (the first failing component). Windows cuts a
        tray tooltip at 127 characters."""
        text = f"Zynx: {health.summary()}"
        return text if len(text) <= 120 else text[:117] + "..."

    def _refresh_tray_tooltip(self) -> None:
        text = self.tray_tooltip()
        if self.tray.toolTip() != text:                      # setToolTip talks to the shell each time
            self.tray.setToolTip(text)

    def _make_icon(self) -> QIcon:
        p = gif_for_state("idle", self._movies_dir)
        pm = QPixmap(str(p)) if p is not None else QPixmap()
        if pm.isNull():
            pm = QPixmap(64, 64)
            pm.fill(Qt.transparent)
            q = QPainter(pm)
            q.setRenderHint(QPainter.Antialiasing)
            q.setBrush(QColor(FALLBACK_COLORS["idle"]))
            q.setPen(Qt.NoPen)
            q.drawEllipse(6, 10, 52, 48)
            q.end()
        return QIcon(pm)

    def _on_tray_activated(self, reason: Any) -> None:
        if reason in (QSystemTrayIcon.Trigger, QSystemTrayIcon.DoubleClick):
            self.show_mascot()
            self.open_chat()

    def contextMenuEvent(self, e: Any) -> None:
        self.menu.exec(e.globalPos())

    # ------------------------------------------------------------ menu actions

    def _on_mute_toggled(self, checked: bool) -> None:
        self.on_mic_muted(checked)
        try:
            _voice().set_muted(checked)
        except Exception:
            log.warning("voice.set_muted failed", exc_info=True)
            self.bridge.mic_muted_changed.emit(checked)

    def do_pause(self) -> None:
        """Kill switch (same body as /stop and the hotkey): PAUSED + cancel + silence."""
        try:
            bus.pause_and_cancel("tray")
        except Exception:
            log.exception("pause_and_cancel failed")
            try:
                bus.cancel_current()
            except Exception:
                pass
            self.bridge.toast.emit("Zynx", "Pause did not complete. See the logs.")
        try:
            _tts().stop_speaking()
        except Exception:
            pass

    def do_resume(self) -> None:
        """Tray only. The one place in the program that clears PAUSED, and only as the local user."""
        try:
            cleared = _safety().clear_paused(via="local")
        except Exception:
            log.exception("clear_paused failed")
            self.bridge.toast.emit("Zynx", "Could not resume. See the logs.")
            return
        if cleared is False:
            log.warning("clear_paused refused")
            return
        self.bridge.paused_changed.emit(False)
        self.bridge.state_changed.emit("idle")

    # ------------------------------------------------------------ file index items (tray only)

    def _set_index_actions_visible(self, on: bool) -> None:
        for a in (self.tray_index_sep, self.tray_index_pause, self.tray_index_rebuild):
            a.setVisible(bool(on))

    def _refresh_index_actions(self) -> None:
        """Runs when the tray menu opens: show the two index items only if file memory is on, and word the first
        one for the current state. Any failure just hides them (the menu must always open)."""
        try:
            fm = _filememory()
            enabled = getattr(fm, "enabled", None)
            mem = None
            if callable(enabled):
                on = bool(enabled())
            else:
                mem = fm.get()
                on = bool(mem.enabled())
            if on:
                if mem is None:
                    mem = fm.get()
                paused = getattr(getattr(mem, "indexer", None), "paused", None)
                if isinstance(paused, bool):
                    self._index_paused = paused
        except Exception:
            log.debug("file index menu items hidden", exc_info=True)
            on = False
        self.tray_index_pause.setText("Resume indexing" if self._index_paused else "Pause indexing")
        self._set_index_actions_visible(on)

    def do_index_pause_toggle(self) -> None:
        try:
            mem = _filememory().get()
            if self._index_paused:
                mem.resume()
                self._index_paused = False
            else:
                mem.pause()
                self._index_paused = True
            self.tray_index_pause.setText("Resume indexing" if self._index_paused else "Pause indexing")
        except Exception:
            log.warning("could not pause or resume file indexing", exc_info=True)
            self.bridge.toast.emit("Zynx", "Could not change file indexing. See the logs.")

    def do_index_rebuild(self) -> None:
        """No confirmation: the index only holds copies of what is on disk and refills by itself. The work runs on a
        short-lived thread (it takes the indexer's lock, which a busy step can hold for a moment)."""
        self.bridge.toast.emit("Zynx", "Rebuilding the file index")

        def work() -> None:
            try:
                _filememory().get().rebuild()
            except Exception:
                log.warning("could not rebuild the file index", exc_info=True)
                self.bridge.toast.emit("Zynx", "Could not rebuild the file index. See the logs.")

        self._index_thread = threading.Thread(target=work, name="index-rebuild", daemon=True)
        self._index_thread.start()

    def open_logs(self) -> None:
        try:
            config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
            os.startfile(str(config.LOGS_DIR))                 # type: ignore[attr-defined]
        except Exception:
            log.warning("could not open the logs folder", exc_info=True)

    def do_quit(self) -> None:
        save_position(self.x(), self.y())
        self.bridge.quit_requested.emit()

    def hide_for(self, seconds: float) -> None:
        self._hidden_by_user = True
        self._hide_timer.start(int(seconds * 1000))
        self._update_visibility()

    @Slot()
    def show_mascot(self) -> None:
        self._hidden_by_user = False
        self._hide_timer.stop()
        self._update_visibility()

    def _update_visibility(self) -> None:
        want = not self._hidden_by_user and not self._fullscreen
        if want and not self.isVisible():
            self.show()
        elif not want and self.isVisible():
            self.bubble.hide()
            self.chat.hide()
            self.hide()

    # ------------------------------------------------------------ state machine (Diagram E)

    def display_state(self) -> str:
        if self._paused:
            return "sleeping"
        if self._state == "idle" and (self._muted or self._asleep):
            return "sleeping"
        return self._state

    def current_state(self) -> str:
        return self._state

    def is_animating(self) -> bool:
        return self._movie is not None and self._movie.state() == QMovie.Running

    @Slot(str)
    def on_state(self, state: str) -> None:
        if state not in bus.STATES:
            log.warning("ignoring unknown state %r", state)
            return
        self.set_state(state)

    def set_state(self, state: str) -> None:
        self._state = state
        if state != "idle":
            self._asleep = False
        self._error_timer.stop()
        self._speak_timer.stop()
        if state == "error":
            self._error_timer.start(int(ERROR_SECONDS * 1000))
        elif state == "speaking":
            self._speak_timer.start(int(SPEAKING_MAX_S * 1000))
        if state not in CAPTION_STATES:
            self.bubble.clear_caption()
        self._restart_sleep_timer()
        self._refresh_display()

    def _error_over(self) -> None:
        if self._state == "error":
            self.set_state("idle")

    def _speaking_over(self) -> None:
        if self._state == "speaking":
            log.warning("no end-of-speech signal after %.0fs; going back to idle", SPEAKING_MAX_S)
            self.set_state("idle")

    def _restart_sleep_timer(self) -> None:
        self._sleep_timer.stop()
        if self._state == "idle" and not self._asleep and not self._paused and not self._muted:
            self._sleep_timer.start(int(self._sleep_after_s * 1000))

    def _fall_asleep(self) -> None:
        if self._state == "idle":
            self._asleep = True
            self._refresh_display()

    @Slot(bool)
    def on_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        self.tray_resume.setEnabled(self._paused)
        self.act_pause.setEnabled(not self._paused)
        self.tray_pause.setEnabled(not self._paused)
        self.act_pause.setText("Paused (resume from the tray icon)" if self._paused else "Pause bot (kill switch)")
        if self._paused:
            self._error_timer.stop()
            self.bubble.clear_all()
        self._restart_sleep_timer()
        self._refresh_display()

    @Slot(bool)
    def on_mic_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        for a in (self.act_mute, self.tray_mute):
            a.blockSignals(True)
            a.setChecked(self._muted)
            a.blockSignals(False)
        self._restart_sleep_timer()
        self._refresh_display()

    @Slot(bool)
    def on_fullscreen(self, full: bool) -> None:
        self._fullscreen = bool(full)
        try:
            _tts().set_quiet(self._fullscreen)
        except Exception:
            log.debug("tts.set_quiet unavailable", exc_info=True)
        self._update_visibility()

    # ------------------------------------------------------------ movies

    def _movie_for(self, state: str) -> Optional[QMovie]:
        if state in self._movies:
            return self._movies[state]
        path = gif_for_state(state, self._movies_dir)
        movie: Optional[QMovie] = None
        if path is not None:
            idle_path = gif_for_state("idle", self._movies_dir)
            if state != "idle" and path == idle_path:
                movie = self._movie_for("idle")                  # shared fallback, one movie
            else:
                movie = QMovie(str(path))
                if movie.isValid():
                    movie.setCacheMode(QMovie.CacheAll)
                    movie.setScaledSize(QSize(SIZE, SIZE))
                    movie.setSpeed(max(10, int(100 * self._fps / 10.0)))
                    movie.frameChanged.connect(self._on_frame)
                else:
                    log.warning("bad mascot gif %s", path.name)
                    movie = None
        self._movies[state] = movie
        return movie

    def set_fps(self, fps: float) -> None:
        """Resource guard hook: lower the animation rate (GIF speed is a percentage of 10 fps)."""
        self._fps = max(1.0, float(fps))
        for m in self._movies.values():
            if m is not None:
                m.setSpeed(max(10, int(100 * self._fps / 10.0)))

    def _on_frame(self, _n: int) -> None:
        self.update()

    def _refresh_display(self) -> None:
        disp = self.display_state()
        if disp != self._display:
            old = self._movie
            self._display = disp
            self._movie = self._movie_for(disp)
            if old is not None and old is not self._movie:
                old.stop()
            if self._movie is not None and self._movie is not old:
                self._movie.stop()
            self.setToolTip(f"Zynx - {disp}")
        self._refresh_tray_tooltip()
        self._apply_animation(self.isVisible())

    def _apply_animation(self, visible: bool) -> None:
        """Run the GIF only when it is allowed to: visible, not paused, not a static state."""
        m = self._movie
        run = visible and not self._paused and self._display not in STATIC_STATES
        if m is not None:
            if run:
                if m.state() == QMovie.NotRunning:
                    m.start()
                elif m.state() == QMovie.Paused:
                    m.setPaused(False)
            else:
                if m.state() != QMovie.NotRunning:
                    m.stop()
                m.jumpToFrame(0)                                # static: first frame, no timer
        pulse = visible and self._display == "needs_approval" and not self._paused
        if pulse and not self._pulse_timer.isActive():
            self._pulse_timer.start()
        elif not pulse and self._pulse_timer.isActive():
            self._pulse_timer.stop()
            self.setWindowOpacity(1.0)
        self.update()

    def _pulse_tick(self) -> None:
        self._pulse_phase += 0.45
        self.setWindowOpacity(0.72 + 0.28 * (0.5 + 0.5 * math.sin(self._pulse_phase)))

    def showEvent(self, e: Any) -> None:
        super().showEvent(e)
        self._apply_animation(True)

    def hideEvent(self, e: Any) -> None:
        super().hideEvent(e)
        self._apply_animation(False)

    def paintEvent(self, _e: Any) -> None:
        p = QPainter(self)                                      # no SmoothPixmapTransform: pixel art stays
        pm = self._movie.currentPixmap() if self._movie is not None else QPixmap()   # crisp at 125%/150%
        if not pm.isNull():
            p.drawPixmap(0, 0, SIZE, SIZE, pm)
            return
        p.setRenderHint(QPainter.Antialiasing)                  # no art at all: a plain coloured blob
        p.setPen(QPen(QColor("#1c3448"), 3))
        p.setBrush(QColor(FALLBACK_COLORS.get(self.display_state(), "#46bebe")))
        p.drawEllipse(self.rect().adjusted(14, 22, -14, -10))

    # ------------------------------------------------------------ mouse: click vs drag

    def mousePressEvent(self, e: Any) -> None:
        if e.button() == Qt.LeftButton:
            self._tracker.press(e.globalPosition().toPoint(), self.pos())
            e.accept()

    def mouseMoveEvent(self, e: Any) -> None:
        if e.buttons() & Qt.LeftButton:
            pos = self._tracker.move(e.globalPosition().toPoint())
            if pos is not None:
                self.move(pos)

    def mouseReleaseEvent(self, e: Any) -> None:
        if e.button() != Qt.LeftButton:
            return
        result = self._tracker.release()
        if result == "click":
            self.on_click()
        elif result == "drag":
            save_position(self.x(), self.y())

    def moveEvent(self, e: Any) -> None:
        super().moveEvent(e)
        geo = self.frameGeometry()
        self.bubble.anchor = geo
        if self.bubble.isVisible():
            self.bubble.reposition()
        if self.chat.isVisible():
            self.chat.move(place_beside(self.chat.size(), geo, _avail_for(geo)))
        self._place_cards()

    def on_click(self) -> None:
        if self._asleep:
            self._asleep = False
            self._restart_sleep_timer()
            self._refresh_display()
        if self.chat.isVisible():
            self.chat.hide()
        else:
            self.open_chat()

    def open_chat(self, activate: bool = True) -> None:
        self.chat.show_beside(self.frameGeometry(), activate)

    # ------------------------------------------------------------ bridge slots

    @Slot(str)
    def on_caption(self, text: str) -> None:
        if self._state in CAPTION_STATES and not self._paused:
            self.bubble.set_caption(text)

    @Slot(str)
    def on_say(self, text: str) -> None:
        if self._fullscreen or self._hidden_by_user or not self.isVisible():
            self.on_toast("Zynx", text)                       # PDF p.29: voice replies become toasts
        else:
            self.bubble.show_say(text)

    @Slot(str, str)
    def on_chat_message(self, role: str, text: str) -> None:
        self.chat.add_message(role, text)
        if role == "assistant" and len(text) > 200 and not self.chat.isVisible() and self.isVisible():
            self.open_chat(activate=False)                      # long answers live in the chat box

    @Slot(str, str)
    def on_toast(self, title: str, text: str) -> None:
        now = time.monotonic()
        if (title, text) == self._last_toast[:2] and now - self._last_toast[2] < 2.0:
            return
        self._last_toast = (title, text, now)
        if self.tray.isVisible():
            self.tray.showMessage(title, text[:240], QSystemTrayIcon.Information, 6000)
        else:
            log.info("toast: %s - %s", title, text[:120])

    # ------------------------------------------------------------ chat submit

    @Slot(str)
    def on_chat_submit(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        bridge = self.bridge

        async def reply(reply_text: str, files: Optional[list] = None) -> None:
            shown = reply_text
            if files:
                shown += "\n[files: " + ", ".join(Path(str(f)).name for f in files) + "]"
            bridge.chat_message.emit("assistant", shown)
            if len(reply_text) <= SPOKEN_MAX_CHARS and reply_text.count(chr(10)) < 3:
                bridge.say.emit(reply_text)             # short replies are spoken; long ones stay in the chat

        bridge.chat_message.emit("user", text)
        try:
            bus.submit_task(bus.Task(text, "chat", reply=reply))
        except Exception as exc:
            log.warning("chat task not submitted: %s", exc)
            bridge.chat_message.emit("assistant", "I'm not ready yet. Try again in a moment.")

    # ------------------------------------------------------------ approvals

    @Slot(object)
    def on_ask_approval(self, req: dict) -> None:
        rid = str(req.get("id", ""))
        if rid in self._cards:
            return
        card = ApprovalCard(req)
        card.decided.connect(self.on_decided)
        self._cards[rid] = card
        self.bubble.clear_all()
        card.adjustSize()
        card.start_countdown()
        self._place_cards()
        card.show()
        card.raise_()
        self.on_toast("Zynx needs approval", card.summary[:200])

    def _place_cards(self) -> None:
        geo = self.frameGeometry()
        avail = _avail_for(geo)
        for i, card in enumerate(self._cards.values()):
            card.move(place_above(card.size(), geo, avail, lift=i * (card.height() + 6)))
        self._place_choice_card()

    @Slot(str, bool)
    def on_decided(self, req_id: str, approved: bool) -> None:
        card = self._cards.get(req_id)
        try:
            matched = _safety().resolve_approval(req_id, approved, via="mascot")
        except Exception as exc:
            log.exception("resolve_approval failed")
            if card is not None:
                card.show_error(f"Could not send the decision ({type(exc).__name__}).")
            return
        if matched is False:                                    # already resolved or expired elsewhere
            self.on_approval_done(req_id, "expired")

    @Slot(str, str)
    def on_approval_done(self, req_id: str, decision: str) -> None:
        card = self._cards.pop(req_id, None)
        if card is not None:
            card.close()
            card.deleteLater()
            self._place_cards()
        if not self._cards and self._state == "needs_approval":
            # approved -> Working; denied / expired -> Idle (Diagram E); the core takes it from there
            self.set_state("working" if decision == "approved" else "idle")

    # ------------------------------------------------------------ file choices (bus.ask_choice)
    # A choice only picks among files the search already found; the approval card still follows. So this never
    # touches the state machine or safety. One card at a time, stacked above any approval cards.

    @Slot(object)
    def on_ask_choice(self, req: dict) -> None:
        if not isinstance(req, dict) or str(req.get("source", "")) == "telegram":
            return                                              # a phone choice is answered on the phone only
        card = ChoiceCard(req)
        if not card.options or not card.choice_id:
            card.deleteLater()
            return
        if self._choice_card is not None:
            self._close_choice_card(self._choice_card.choice_id)   # a stale card the core already gave up on
        card.chosen.connect(self.on_choice_chosen)
        self._choice_card = card
        self.bubble.clear_all()
        card.adjustSize()
        card.start_countdown()                                  # a card that is already past its time answers "none"
        if self._choice_card is not card:                       # ... and is gone again: do not show it
            return
        self._place_choice_card()
        card.show()
        card.raise_()
        self.on_toast("Zynx needs you to pick one", card.summary[:200])

    def _place_choice_card(self) -> None:
        card = self._choice_card
        if card is None:
            return
        geo = self.frameGeometry()
        lift = sum(c.height() + 6 for c in self._cards.values())
        card.move(place_above(card.size(), geo, _avail_for(geo), lift=lift))

    def _close_choice_card(self, choice_id: str) -> None:
        card = self._choice_card
        if card is None or card.choice_id != choice_id:
            return
        self._choice_card = None
        card.finish()

    @Slot(str, int)
    def on_choice_chosen(self, choice_id: str, index: int) -> None:
        card = self._choice_card if self._choice_card is not None and self._choice_card.choice_id == choice_id else None
        try:
            bus.resolve_choice(choice_id, None if index < 0 else index, via="mascot")
        except Exception as exc:
            log.exception("resolve_choice failed")
            if card is not None:
                card.show_error(f"Could not send the answer ({type(exc).__name__}).")
            return
        self._close_choice_card(choice_id)                      # False = it had already timed out: close it anyway

    @Slot(str, str)
    def on_choice_done(self, choice_id: str, outcome: str) -> None:
        self._close_choice_card(choice_id)                      # answered, timed out, cancelled or paused


# ---------------------------------------------------------------- notifier + factory

_notify_bridge: Any = None
_notifier_registered = False


def _notify(title: str, text: str, opts: dict) -> None:
    """bus.notify target (any thread): toast, and speak if opts["speak"]."""
    b = _notify_bridge
    if b is None:
        return
    b.toast.emit(title, text)
    if opts.get("speak"):
        from tools.brief import spoken_parts

        for part in spoken_parts(text):              # the 08:00 brief is heard in full, one sentence at a time
            b.say.emit(part)


def create_mascot(bridge: Any, cfg: dict) -> QWidget:
    """Build the mascot (plus its tray icon, chat box, bubble and approval cards) and show it."""
    global _notify_bridge, _notifier_registered
    app = QApplication.instance()
    if app is None:
        raise RuntimeError("create_mascot needs a QApplication")
    app.setQuitOnLastWindowClosed(False)                       # the tray keeps the app alive
    w = MascotWindow(bridge, cfg)
    _notify_bridge = bridge
    if not _notifier_registered:
        bus.register_notifier(_notify)
        _notifier_registered = True
    app.aboutToQuit.connect(w.shutdown)
    w.start()
    return w
