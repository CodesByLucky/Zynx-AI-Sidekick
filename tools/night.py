"""Night filter: a warm, click-through tint over the screen. Light helper (PDF p.14: "night mode on").

One frameless, always-on-top, click-through window per screen, filled with ``night.color`` at
``night.strength_pct`` percent opacity. It is created when night mode is switched on and DESTROYED when
it is switched off, so while off it costs nothing. It never takes focus, never blocks a click (the
window is transparent for input) and never appears in the taskbar.

Tools run on worker threads and may not touch widgets, so all window work happens in a small QObject
that lives on the Qt main thread (``install`` creates it); the tools hand it a request through a queued
signal and wait for it. ``open_panel`` (the "show my calendar" voice command) lives here too because it
uses the same hand-off. Without a Qt application (headless) the tools say so instead of failing.
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Optional

import config
from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.night")

MIN_PCT, MAX_PCT, DEFAULT_PCT = 5, 60, 22
DEFAULT_COLOR = "#ff8a1f"
WAIT_S = 3.0
HEADLESS = "Night mode isn't available in headless mode (no screen to tint)."

_controller: Any = None


def _cfg() -> dict:
    try:
        return dict(config.load_config().get("night") or {})
    except Exception:
        return {}


def clamp_pct(value: Any, default: Optional[int] = None) -> int:
    """5-60 percent; anything unusable (or 0, meaning "use the default") becomes the configured default."""
    base = default
    if base is None:
        try:
            base = int(_cfg().get("strength_pct", DEFAULT_PCT))
        except (TypeError, ValueError):
            base = DEFAULT_PCT
    try:
        v = int(value)
    except (TypeError, ValueError):
        v = 0
    if v <= 0:
        v = base
    return max(MIN_PCT, min(MAX_PCT, v))


def _make_controller_class() -> Any:
    from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
    from PySide6.QtGui import QColor, QGuiApplication, QPainter
    from PySide6.QtWidgets import QWidget

    class _Overlay(QWidget):
        """One screen's tint. Transparent for input, no focus, no taskbar button."""

        def __init__(self, screen: Any, color: QColor) -> None:
            flags = (Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
                     | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus)
            super().__init__(None, flags)
            self.setAttribute(Qt.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WA_ShowWithoutActivating, True)
            self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            self.setFocusPolicy(Qt.NoFocus)
            self._color = color
            try:
                self.setScreen(screen)                    # first, so a mixed-DPI setup sizes it for the right monitor
            except Exception:
                log.debug("could not assign the overlay to its screen", exc_info=True)
            self.setGeometry(screen.geometry())

        def set_color(self, color: QColor) -> None:
            self._color = color
            self.update()

        def paintEvent(self, _event: Any) -> None:
            p = QPainter(self)
            p.fillRect(self.rect(), self._color)
            p.end()

    class NightController(QObject):
        """Lives on the Qt main thread. ``apply`` is the only place that creates or destroys the overlays."""

        request = Signal(bool, int, object)               # (on, percent, threading.Event to set when done)

        def __init__(self) -> None:
            super().__init__()
            self.overlays: list[Any] = []
            self.on = False
            self.pct = clamp_pct(0)
            self.request.connect(self._on_request, Qt.QueuedConnection)
            app = QGuiApplication.instance()              # a monitor plugged in or out while on: re-cover the screens
            app.screenAdded.connect(self._screens_changed)
            app.screenRemoved.connect(self._screens_changed)

        def _screens_changed(self, *_screen: Any) -> None:
            if self.on:
                QTimer.singleShot(0, self._rebuild)       # after Qt has finished updating its screen list

        def _rebuild(self) -> None:
            if self.on:
                self._destroy()
                self.apply(True, self.pct)

        def _color(self, pct: int) -> QColor:
            c = QColor(str(_cfg().get("color", DEFAULT_COLOR)))
            if not c.isValid():
                c = QColor(DEFAULT_COLOR)
            c.setAlpha(round(255 * pct / 100))
            return c

        def apply(self, on: bool, pct: int) -> None:
            """Main thread only."""
            if on:
                color = self._color(pct)
                screens = QGuiApplication.screens()
                if self.overlays and len(self.overlays) != len(screens):
                    self._destroy()                      # screens changed since it was switched on: rebuild
                if self.overlays:
                    for w in self.overlays:
                        w.set_color(color)
                else:
                    for s in screens:
                        w = _Overlay(s, color)
                        w.show()
                        self.overlays.append(w)
                self.on, self.pct = True, pct
            else:
                self._destroy()
                self.on = False

        def _destroy(self) -> None:
            for w in self.overlays:
                w.hide()
                w.deleteLater()
            self.overlays = []

        @Slot(bool, int, object)
        def _on_request(self, on: bool, pct: int, done: Any) -> None:
            try:
                self.apply(on, pct)
            except Exception:
                log.warning("night overlay failed", exc_info=True)
            finally:
                done.set()

        def submit(self, on: bool, pct: int) -> bool:
            """Any thread. True once the main thread has applied it."""
            if QThread.currentThread() == self.thread():
                self.apply(on, pct)
                return True
            done = threading.Event()
            self.request.emit(on, pct, done)
            return done.wait(WAIT_S)

    return NightController


def install(bridge: Any = None) -> None:
    """Create the main-thread controller. Call on the Qt main thread after the QApplication exists."""
    global _controller
    if _controller is not None:
        return
    try:
        from PySide6.QtGui import QGuiApplication
    except ImportError:
        log.info("PySide6 is not installed; night mode is off")
        return
    if QGuiApplication.instance() is None:
        log.info("no Qt application (headless); night mode is off")
        return
    _controller = _make_controller_class()()


def uninstall() -> None:
    """Remove the overlay and the controller (app shutdown)."""
    global _controller
    c, _controller = _controller, None
    if c is not None:
        try:
            c.apply(False, 0)
        except Exception:
            log.debug("night overlay cleanup failed", exc_info=True)
        c.deleteLater()


def is_on() -> bool:
    return _controller is not None and bool(_controller.on)


@tool("night_mode", tier=Tier.SAFE, group="night",
      params={"on": "true to turn the warm screen tint on, false to turn it off",
              "strength": "Tint strength in percent, 5 to 60 (0 means the usual setting)"})
def night_mode(on: bool = True, strength: int = 0) -> ToolResult:
    """Turn the warm night-time screen tint on or off."""
    c = _controller
    if c is None:
        return ToolResult(False, HEADLESS)
    if not on:
        if not c.submit(False, c.pct):
            return ToolResult(False, "I couldn't reach the screen to turn night mode off.")
        return ToolResult(True, "Night mode is off.")
    pct = clamp_pct(strength)
    if not c.submit(True, pct):
        return ToolResult(False, "I couldn't reach the screen to turn night mode on.")
    return ToolResult(True, f"Night mode is on at {pct} percent.")


@tool("night_status", tier=Tier.SAFE, group="night")
def night_status() -> ToolResult:
    """Is the night tint on, and how strong."""
    c = _controller
    if c is None:
        return ToolResult(False, HEADLESS)
    if c.on:
        return ToolResult(True, f"Night mode is on at {c.pct} percent.")
    return ToolResult(True, "Night mode is off.")


@tool("open_panel", tier=Tier.SAFE, group="panels", data_revealing=True,
      params={"name": "Which window: calendar, clipboard, todo or notes (several at once: 'calendar and todo')"})
def open_panel(name: str) -> ToolResult:
    """Open a small window on the PC: the calendar, clipboard history, to-do list or notes. Several can be named at once."""
    import panels

    keys = panels.normalize_many(name)
    if keys is None:
        return ToolResult(False, "I can open: calendar, clipboard, to-do or notes.")
    opened = [k for k in keys if panels.show_panel(k)]
    names = [panels.TITLES[k].lower() for k in opened]
    if len(opened) < len(keys):
        failed = [panels.TITLES[k].lower() for k in keys if k not in opened]
        if not opened:
            return ToolResult(False, "I can't open windows right now (no desktop session).")
        return ToolResult(False, f"Opened your {' and '.join(names)}, but I couldn't open the {' and '.join(failed)}.")
    return ToolResult(True, f"Opened your {' and '.join(names)}.")
