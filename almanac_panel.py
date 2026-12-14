"""The calendar window and the to-do window: the owner's Almanac pages (``assets/almanac/index.html`` and ``tasks.html``) in an embedded
web view.

They replace the small read-only lists that used to be Zynx's calendar and to-do windows. Each page shows and edits the same data voice,
chat and the phone use (``calendar_ui.py``: events; ``tasks_ui.py``: to-dos), so "mark 14 November as Mom's birthday" appears in the
calendar, "add milk to the shopping list" in the to-do window, and what is made in a window is read out by voice.

How they are kept small and closed (the pages are OUR files, but they show text that came from anywhere: titles):
  * created when asked for and destroyed when closed, like every panel; the browser helper process exits with the last window
  * an off-the-record profile (nothing is written to disk), no cache, no cookies, no spell checker
  * no network: every request that is not ``data:`` / ``qrc:`` / ``blob:`` is blocked, the fonts are inlined as ``data:``,
    and each page carries a content-security-policy that allows nothing else
  * a page cannot navigate anywhere after it has loaded, open windows, use the clipboard, WebGL, plugins or any permission
  * the only door to Zynx is the ``zynx`` object of each window; every slot validates its input again and never raises
  * every change made in a window is one audit line (tool ``calendar_window.<action>`` / ``todo_window.<action>``), like a change by voice

PySide6 and QtWebEngine are imported only when a window is opened.
"""
from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("zynx.almanac")

ASSETS = Path(__file__).resolve().parent / "assets" / "almanac"
FONTS = (("Archivo-latin.woff2", "font/woff2"), ("MartianMono-latin.woff2", "font/woff2"))
ALLOWED_SCHEMES = frozenset({"data", "qrc", "blob", "about"})
CHROMIUM_FLAGS = "--disable-gpu"           # one process fewer and ~40 MB less; these pages need no GPU

# key -> page file, window title, class name, default size, smallest size, what a row of it is called in an audit line
WINDOWS = {
    "calendar": ("index.html", "Zynx - Calendar", "CalendarPanel", (1240, 800), (760, 520), "event"),
    "todo": ("tasks.html", "Zynx - To-do", "TasksPanel", (1160, 780), (720, 520), "to-do"),
}
TITLE = WINDOWS["calendar"][1]


def page_html(page: str = "index.html") -> str:
    """A page with its two fonts inlined as ``data:`` urls (a missing font file just leaves the system font in place)."""
    html = (ASSETS / page).read_text(encoding="utf-8")
    for name, mime in FONTS:
        try:
            data = base64.b64encode((ASSETS / "fonts" / name).read_bytes()).decode("ascii")
        except OSError:
            log.warning("font %s is missing; using the system font", name)
            continue
        html = html.replace(f"url(fonts/{name})", f"url(data:{mime};base64,{data})")
    return html


def audit_change(kind: str, action: str, args: dict, result: dict) -> None:
    """One audit line for a change made in a window (``kind`` is "calendar" or "todo"). A failure to write it never blocks the change."""
    try:
        import audit

        ok = bool(result.get("ok"))
        noun = WINDOWS[kind][5]
        audit.append({"source": f"{kind}-window", "tool": f"{kind}_window.{action}", "args": args, "tier": "safe",
                      "decision": "ran" if ok else "failed",
                      "result_summary": (f"{action} {noun} #{result.get('eid', result.get('id', '?'))}" if ok
                                         else str(result.get("error", ""))[:200])})
    except Exception:
        log.warning("could not write the audit line for a %s change", kind, exc_info=True)


_core_cache: dict[str, Any] = {}


def _core() -> dict[str, Any]:
    """The Qt pieces every window shares, built once (this is where QtWebEngine is first loaded)."""
    if _core_cache:
        return _core_cache
    import os

    if "QTWEBENGINE_CHROMIUM_FLAGS" not in os.environ:
        os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = CHROMIUM_FLAGS          # (read when the engine starts, so before the first view)
    from PySide6.QtCore import QFile, QIODevice
    from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineSettings, QWebEngineUrlRequestInterceptor

    def with_channel_script(html: str) -> str:
        """Qt's web-channel script is read from Qt's own resources and put in the page, so the page loads no other script
        (a file page may not load a ``qrc:`` script, and the policy allows only inline ones)."""
        tag = '<script src="qrc:///qtwebchannel/qwebchannel.js"></script>'
        f = QFile(":/qtwebchannel/qwebchannel.js")
        if tag not in html or not f.open(QIODevice.ReadOnly):
            log.warning("the web-channel script is not available; the page would not reach Zynx")
            return html
        js = bytes(f.readAll()).decode("utf-8", errors="replace").replace("</script", "<\\/script")
        return html.replace(tag, "<script>\n" + js + "\n</script>")

    def reply(obj: dict) -> str:
        return json.dumps(obj, ensure_ascii=False)

    def safe(fn):
        """A slot never raises into the page: any surprise is a plain error answer."""
        def wrapper(*a: Any) -> str:
            try:
                return reply(fn(*a))
            except Exception:
                log.warning("window call %s failed", getattr(fn, "__name__", "?"), exc_info=True)
                return reply({"ok": False, "error": "Zynx could not do that."})
        wrapper.__name__ = fn.__name__
        return wrapper

    class Blocker(QWebEngineUrlRequestInterceptor):
        """Blocks every request that would leave the page: it needs nothing from the network or the disk."""

        def interceptRequest(self, info: Any) -> None:
            if info.requestUrl().scheme().lower() not in ALLOWED_SCHEMES:
                info.block(True)

    class Page(QWebEnginePage):
        def __init__(self, profile: Any, parent: Any) -> None:
            super().__init__(profile, parent)
            self.js_errors: list[str] = []
            self.loaded_once = False
            s = self.settings()
            for name, value in (("JavascriptCanOpenWindows", False), ("LocalContentCanAccessRemoteUrls", False),
                                ("LocalContentCanAccessFileUrls", False), ("PluginsEnabled", False),
                                ("JavascriptCanAccessClipboard", False), ("ScreenCaptureEnabled", False),
                                ("WebGLEnabled", False), ("Accelerated2dCanvasEnabled", False),
                                ("AutoLoadIconsForPage", False), ("ErrorPageEnabled", False), ("PdfViewerEnabled", False),
                                ("DnsPrefetchEnabled", False), ("FullScreenSupportEnabled", False), ("JavascriptEnabled", True)):
                attr = getattr(QWebEngineSettings.WebAttribute, name, None)
                if attr is not None:
                    s.setAttribute(attr, value)
            perm = getattr(self, "permissionRequested", None)
            if perm is not None:
                perm.connect(lambda p: p.deny())              # camera, microphone, location, notifications ...: never
            self.loadFinished.connect(self._done)

        def _done(self, _ok: bool) -> None:
            self.loaded_once = True

        def acceptNavigationRequest(self, url: Any, nav_type: Any, is_main_frame: bool) -> bool:
            return not self.loaded_once                        # the page loads once; after that nothing may navigate it away

        def createWindow(self, _kind: Any) -> Any:
            return None

        def javaScriptConsoleMessage(self, level: Any, message: str, line: int, source: str) -> None:
            if "Error" in str(level) or "Warning" in str(level):
                self.js_errors.append(f"{message} ({line})"[:300])
                del self.js_errors[:-20]
                log.debug("page: %s (line %s)", message[:200], line)

    _core_cache.update(with_channel_script=with_channel_script, reply=reply, safe=safe, Blocker=Blocker, Page=Page)
    return _core_cache


def _calendar_bridge(base: type) -> type:
    from PySide6.QtCore import Slot

    import calendar_ui as ui

    safe = _core()["safe"]

    class Bridge(base):
        """The calendar page's only way in. Strings in, a JSON string out."""

        @Slot(str, str, result=str)
        @safe
        def entries(self, first: str, last: str) -> dict:
            return ui.entries(first, last)

        @Slot(str, str, str, int, result=str)
        @safe
        def add(self, title: str, day: str, clock: str, tag: int) -> dict:
            r = ui.add(title, day, clock, tag)
            audit_change("calendar", "add", {"title": title, "date": day, "time": clock, "tag": tag}, r)
            return r

        @Slot(int, str, str, int, result=str)
        @safe
        def update(self, eid: int, title: str, clock: str, tag: int) -> dict:
            r = ui.update(eid, title, clock, tag)
            audit_change("calendar", "update", {"id": eid, "title": title, "time": clock, "tag": tag}, r)
            return r

        @Slot(int, str, result=str)
        @safe
        def move(self, eid: int, day: str) -> dict:
            r = ui.move(eid, day)
            audit_change("calendar", "move", {"id": eid, "date": day}, r)
            return r

        @Slot(int, result=str)
        @safe
        def remove(self, eid: int) -> dict:
            r = ui.remove(eid)
            audit_change("calendar", "remove", {"id": eid}, {k: v for k, v in r.items() if k != "snapshot"})
            return r

        @Slot(str, result=str)
        @safe
        def restore(self, snapshot: str) -> dict:
            try:
                snap = json.loads(snapshot)
            except ValueError:
                snap = None
            r = ui.restore(snap)
            audit_change("calendar", "restore", {"title": snap.get("title") if isinstance(snap, dict) else None}, r)
            return r

    return Bridge


def _json(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


def _todo_bridge(base: type) -> type:
    from PySide6.QtCore import Slot

    import tasks_ui as ui

    safe = _core()["safe"]

    class Bridge(base):
        """The to-do page's only way in. Strings in, a JSON string out."""

        @Slot(result=str)
        @safe
        def tasks(self) -> dict:
            return ui.tasks()

        @Slot(str, str, int, result=str)
        @safe
        def add(self, title: str, due: str, pri: int) -> dict:
            r = ui.add(title, due, pri)
            audit_change("todo", "add", {"title": title, "due": due, "pri": pri}, r)
            return r

        @Slot(str, result=str)
        @safe
        def save(self, task: str) -> dict:
            t = _json(task)
            r = ui.save(t)
            d = t if isinstance(t, dict) else {}
            audit_change("todo", str(r.get("action") or "update"),
                         {"id": d.get("id"), "title": d.get("t"), "due": d.get("due"), "pri": d.get("pri"), "done": d.get("done")}, r)
            return r

        @Slot(int, result=str)
        @safe
        def remove(self, tid: int) -> dict:
            r = ui.remove(tid)
            audit_change("todo", "remove", {"id": tid}, {k: v for k, v in r.items() if k != "task"})
            return r

        @Slot(str, result=str)
        @safe
        def clear_done(self, ids: str) -> dict:
            r = ui.clear_done(_json(ids))
            audit_change("todo", "clear_done", {"count": r.get("count")}, {k: v for k, v in r.items() if k != "removed"})
            return r

        @Slot(str, result=str)
        @safe
        def restore_many(self, items: str) -> dict:
            r = ui.restore_many(_json(items))
            audit_change("todo", "restore", {"count": r.get("count")}, r)
            return r

    return Bridge


def build(registry: dict, key: str = "calendar") -> type:
    """The window class for ``key`` ("calendar" or "todo"). ``registry`` is ``panels._open``: a window removes itself from it on close."""
    page_file, title, class_name, size, smallest, _noun = WINDOWS[key]
    core = _core()
    from PySide6.QtCore import QObject, QUrl, Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWebChannel import QWebChannel
    from PySide6.QtWebEngineCore import QWebEngineProfile
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    Bridge = (_calendar_bridge if key == "calendar" else _todo_bridge)(QObject)
    Page, Blocker, with_channel_script = core["Page"], core["Blocker"], core["with_channel_script"]

    class WebPanel(QWidget):
        def __init__(self) -> None:
            super().__init__(None, Qt.Window)
            self.setAttribute(Qt.WA_DeleteOnClose, True)
            self.setWindowTitle(title)
            screen = QGuiApplication.primaryScreen()
            room = screen.availableGeometry() if screen is not None else None
            w, h = (min(size[0], int(room.width() * 0.92)), min(size[1], int(room.height() * 0.92))) if room else size
            self.resize(w, h)
            self.setMinimumSize(min(smallest[0], w), min(smallest[1], h))
            lay = QVBoxLayout(self)
            lay.setContentsMargins(0, 0, 0, 0)
            self.profile = QWebEngineProfile(self)                 # no storage name: off the record, nothing on disk
            self.profile.setHttpCacheType(QWebEngineProfile.HttpCacheType.NoCache)
            self.profile.setPersistentCookiesPolicy(QWebEngineProfile.PersistentCookiesPolicy.NoPersistentCookies)
            self.profile.setSpellCheckEnabled(False)
            self.blocker = Blocker(self)
            self.profile.setUrlRequestInterceptor(self.blocker)
            self.view = QWebEngineView(self)
            self.page = Page(self.profile, self.view)
            self.view.setPage(self.page)
            self.view.setContextMenuPolicy(Qt.NoContextMenu)
            self.bridge = Bridge(self)
            self.channel = QWebChannel(self)
            self.channel.registerObject("zynx", self.bridge)
            self.page.setWebChannel(self.channel)
            lay.addWidget(self.view)
            self.page.setHtml(with_channel_script(page_html(page_file)), QUrl.fromLocalFile(str(ASSETS) + "/"))

        def refresh(self) -> None:
            """Opened again while open: have the page read its data again (nothing is polled)."""
            self.page.runJavaScript("window.zynxReload && window.zynxReload()")

        def closeEvent(self, event: Any) -> None:
            if registry.get(key) is self:
                del registry[key]
            super().closeEvent(event)

    WebPanel.key = key
    WebPanel.__name__ = WebPanel.__qualname__ = class_name
    return WebPanel
