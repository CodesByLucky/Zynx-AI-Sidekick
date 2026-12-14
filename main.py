"""Zynx composition root.

    python main.py             full app: Qt mascot on the main thread, core asyncio loop in its own thread,
                               voice / TTS / scheduler / Telegram / hotkey as available
    python main.py --headless  core loop + NullBridge + a stdin chat REPL (no Qt), for testing
    python main.py --check     import every component and print which are present
    python main.py --version   print the version (version.py)

Every optional component is imported and started inside its own try/except: a missing or broken module
is logged and skipped, and the rest keeps running (CONTRACTS.md). Qt is only imported in the GUI path,
so `import main` is cheap and safe in tests. The model stack (openai, ~30 MB) is imported on the first
task that needs it; rule-path commands never load it.
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
import importlib
import logging
import logging.handlers
import os
import sys
import threading
from typing import Any, Callable, Optional

import bus
import config
import crashlog
import datalock
import router
import safety
from bus import Task
from version import __version__

log = logging.getLogger("zynx.main")

MAX_SPOKEN_CHARS = 300          # longer replies go to the chat box only
ERROR_RESET_S = 3.0             # how long the mascot shows "error" before going idle
_SPEAKING_SOURCES = ("voice", "chat", "scheduler")
SPOKEN_IN_FULL = ("morning_brief",)  # rule tools whose long reply is read out sentence by sentence (Task.speak_parts)
_MIRROR_SOURCES = ("voice", "telegram")      # shown in the mascot chat box via bridge.chat_message
ROUTE_PRIVATE = "route_private"              # ctx.counters key: 1 if the task's route was private (read by _deliver)


# ------------------------------------------------------------------ small helpers


def rule_text(result: Any) -> str:
    """What the user sees for a rule-path tool call. The user is local, so they get the full view."""
    text = (result.for_backend(cloud=False) or "").strip()
    if text:
        return text
    return "Done." if getattr(result, "ok", False) else "That didn't work."


# How tools/apps.py words "there is no such app". These two prefixes are the ONLY coupling to that file: a
# test calls the real tools with made-up names and asserts the messages still start with them, so a wording
# change breaks a test instead of silently disabling the "open <document name>" fallback.
APP_NOT_FOUND_PREFIX = "I couldn't find an app"            # open_app
WINDOW_NOT_FOUND_PREFIX = "I don't see "                   # switch_to_app ("I don't see X open.")
_NOT_FOUND_PREFIX = {"open_app": APP_NOT_FOUND_PREFIX, "switch_to_app": WINDOW_NOT_FOUND_PREFIX}
ESCALATE_GROUPS = ("files", "apps")


def app_not_found(tool: Optional[str], result: Any) -> bool:
    """True only for a failed open_app/switch_to_app whose message says the app does not exist.
    Access denied, launch errors and successes never match."""
    prefix = _NOT_FOUND_PREFIX.get(tool or "")
    return bool(prefix) and not getattr(result, "ok", True) and str(getattr(result, "cloud_view", "")).startswith(prefix)


_pause_warned = False


def _is_paused() -> bool:
    """safety.is_paused(), but a broken or stubbed safety module must not swallow tasks silently.
    (safety.execute still fails closed, so tools cannot run either way.)"""
    global _pause_warned
    try:
        return bool(safety.is_paused())
    except Exception:
        if not _pause_warned:
            _pause_warned = True
            log.exception("safety.is_paused() failed; treating as not paused")
        return False


def _brain():
    """Import the brain on first use (pulls in openai)."""
    import brain

    return brain


# ------------------------------------------------------------------ the core loop


class Core:
    """Consumes Tasks one at a time. `handle()` is the whole behaviour from CONTRACTS.md."""

    def __init__(self) -> None:
        self.tts_active = False         # set by main() when tts.start() succeeded: TTS emits "idle" itself
        self._reset_handle: Optional[asyncio.TimerHandle] = None

    async def run_forever(self) -> None:
        queue = bus.core.queue
        assert queue is not None
        while True:
            task = await queue.get()
            try:
                await self.handle(task)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("core loop: unexpected error while handling a task")

    # -- one task
    async def handle(self, task: Task) -> None:
        self._cancel_reset()
        bridge = bus.get_bridge()

        if _is_paused():
            await self._deliver(task, "I'm paused. Resume from the PC.", [], paused=True)
            return

        bridge.state_changed.emit("remote_task" if task.ctx.is_remote else "thinking")
        if task.source in _MIRROR_SOURCES and "deferred_at" not in task.ctx.counters:
            bridge.chat_message.emit("user", task.text)         # a queued private task coming back was shown already

        me = asyncio.current_task()
        inner = asyncio.ensure_future(self._work(task))
        bus.core.current_task = inner
        bus.core.current_text = task.text
        text, files, failed = "", [], False
        try:
            text, files = await inner
        except asyncio.CancelledError:
            if me is not None and me.cancelling():      # the whole loop is shutting down
                inner.cancel()
                raise
            text, files = "Stopped.", []                # bus.cancel_current(): the kill switch or a cancel
        except Exception:
            log.exception("task %s failed", task.ctx.task_id)
            failed = True
            text, files = "Something went wrong. Check the log.", []
        finally:
            bus.core.current_task = None
            bus.core.current_text = ""
        await self._deliver(task, text, files, error=failed)

    async def _work(self, task: Task) -> tuple[str, list]:
        try:
            r = router.route(task.text)
        except Exception:
            log.exception("router failed; handing the task to the brain")
            r = router.Route(kind="brain")
        task.ctx.counters[ROUTE_PRIVATE] = int(bool(r.private))    # a private result never goes to the phone
        if r.kind == "reject":
            return str(r.args.get("reason") or "I can't help with that."), []
        if r.kind == "rule":
            if not task.ctx.is_remote:
                bus.get_bridge().state_changed.emit("working")
            result = await safety.execute(r.tool, r.args, task.ctx)   # the fast path is gated too
            if app_not_found(r.tool, result):
                escalated = await self._escalate(task)
                if escalated is not None:
                    return escalated            # the user sees only the final reply, not the failed open_app
            text = rule_text(result)
            if r.tool in SPOKEN_IN_FULL and result.ok:
                from tools.brief import spoken_parts

                task.speak_parts = spoken_parts(text)
            return text, list(result.files)
        try:
            brain = _brain()
        except ImportError as e:
            log.exception("brain unavailable")
            return f"My brain isn't available ({type(e).__name__}).", []
        return await brain.run(task, r)

    async def _escalate(self, task: Task) -> Optional[tuple[str, list]]:
        """"open <document name>" reached open_app and no such app exists. Hand the ORIGINAL text to the
        cloud planner once, with files+apps only, so it can find_files / latest_file and then open_file.
        Returns None (keep the original failure message) if there is no usable cloud backend."""
        if task.ctx.counters.get("rule_escalated"):
            return None                                     # once per task, never a loop
        task.ctx.counters["rule_escalated"] = 1
        try:
            brain = _brain()
        except ImportError:
            log.exception("brain unavailable; keeping the original failure message")
            return None
        route = router.Route(kind="brain", private=False, groups=list(ESCALATE_GROUPS))
        log.info("task %s: no such app; escalating once to the brain (groups %s)", task.ctx.task_id, "+".join(ESCALATE_GROUPS))
        try:
            return await brain.escalate(task, route)
        except brain.NoCloudBackend as e:
            log.info("task %s: no usable cloud backend (%s); keeping the original failure message", task.ctx.task_id, e)
        except Exception:
            log.exception("escalation failed; keeping the original failure message")
        return None

    # -- output
    async def _deliver(self, task: Task, text: str, files: list, *, error: bool = False, paused: bool = False) -> None:
        bridge = bus.get_bridge()
        if task.ctx.is_remote and files:
            # Remote channels never receive tool-produced files here. Files reach the phone only through the
            # approved send_file_to_phone / screenshot_to_phone tools (bus.services.send_document).
            log.info("task %s: dropped %d file(s) from the remote reply", task.ctx.task_id, len(files))
            files = []
        if task.reply is not None:
            try:
                await task.reply(text, files)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("reply callback failed")
        if task.source in _MIRROR_SOURCES and text:
            bridge.chat_message.emit("assistant", text)

        spoken = self._speak(task, text)
        if error:
            bridge.state_changed.emit("error")
            self._schedule_reset()
        elif _is_paused():
            pass                                        # the kill switch left the mascot sleeping; keep it so
        elif spoken and self.tts_active:
            bridge.state_changed.emit("speaking")        # idle is TTS's job from here
        else:
            bridge.state_changed.emit("idle")
        if not paused:
            self._tell_phone_if_away(task, text, error)

    def _tell_phone_if_away(self, task: Task, text: str, error: bool) -> None:
        """PDF p.7: a voice/chat/scheduler task that finishes while the owner is away also reaches the phone
        (guardrails.py). A private route sends only a pointer; a route that was never recorded counts as private."""
        try:
            import guardrails

            brain = sys.modules.get("brain")
            if brain is not None and brain.is_waiting(task):
                return                                  # only queued for the resource guard: nothing finished yet
            private = bool(task.ctx.counters.get(ROUTE_PRIVATE, 1))
            guardrails.tell_phone_if_away(task.source, task.text, text, private=private, error=error)
        except Exception:
            log.exception("could not tell the phone about a finished task")

    def _speak(self, task: Task, text: str) -> bool:
        """Emit bridge.say for short replies. Returns True if something is being spoken."""
        if task.source not in _SPEAKING_SOURCES or not text:
            return False
        if task.source == "voice" and task.reply is not None:
            return True                                  # the voice reply callback emits say itself (no double speech)
        if task.speak_parts:
            for part in task.speak_parts:                # queued one by one; TTS speaks them in order
                bus.get_bridge().say.emit(part)
            return True
        if len(text) <= MAX_SPOKEN_CHARS and text.count("\n") < 3:
            bus.get_bridge().say.emit(text)
            return True
        if task.source == "voice":
            bus.get_bridge().say.emit("That's a long one, so I've put it in the chat.")
            return True
        return False                                     # long results go to chat only

    def _schedule_reset(self) -> None:
        try:
            loop = asyncio.get_running_loop()
            self._reset_handle = loop.call_later(ERROR_RESET_S, self._reset_to_idle)
        except RuntimeError:
            pass

    def _reset_to_idle(self) -> None:
        self._reset_handle = None
        if not _is_paused():
            bus.get_bridge().state_changed.emit("idle")

    def _cancel_reset(self) -> None:
        if self._reset_handle is not None:
            self._reset_handle.cancel()
            self._reset_handle = None


class CoreThread:
    """Runs the core asyncio loop in its own thread and publishes it on bus.core."""

    def __init__(self, core: Optional[Core] = None) -> None:
        self.core = core or Core()
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.thread: Optional[threading.Thread] = None
        self.task: Optional[asyncio.Task] = None
        self._ready = threading.Event()

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name="zynx-core", daemon=True)
        self.thread.start()
        if not self._ready.wait(10):
            raise RuntimeError("core loop did not start")

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self.loop = loop
        bus.core.loop = loop
        bus.core.queue = asyncio.Queue()
        self.task = loop.create_task(self.core.run_forever())    # the loop itself only keeps a weak reference
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            try:
                pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                for t in pending:
                    t.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:
                log.exception("core loop cleanup failed")
            finally:
                loop.close()

    def call(self, coro, timeout: float = 10.0):
        """Run a coroutine on the core loop from another thread and wait for it."""
        assert self.loop is not None
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def stop(self) -> None:
        loop = self.loop
        if loop is None or not loop.is_running():
            return
        loop.call_soon_threadsafe(loop.stop)
        if self.thread is not None:
            self.thread.join(5)
        bus.core.loop = None
        bus.core.queue = None


# ------------------------------------------------------------------ optional components


def _import_optional(name: str):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name == name:
            log.info("component %s is not present; skipped", name)
        else:
            log.exception("component %s failed to import (missing %s); skipped", name, e.name)
    except Exception:
        log.exception("component %s failed to import; skipped", name)
    return None


def phone_configured() -> bool:
    """True only when the owner id is set AND the bot token exists. Never reads or logs the token."""
    try:
        import secrets_store

        return config.owner_id() != 0 and bool(secrets_store.has_secret("telegram_token"))
    except Exception:
        log.exception("could not check the phone channel configuration; treating it as not configured")
        return False


class Components:
    """Starts optional components one by one and stops the ones that started, in reverse order."""

    def __init__(self, bridge: Any, cfg: dict, ct: CoreThread) -> None:
        self.bridge = bridge
        self.cfg = cfg
        self.ct = ct
        self.started: list[tuple[str, Callable[[], None]]] = []
        self.mascot: Any = None

    def _try(self, label: str, start: Callable[[], Any], stop: Optional[Callable[[], None]] = None) -> bool:
        try:
            start()
        except Exception:
            log.exception("component %s failed to start; skipped", label)
            return False
        if stop is not None:
            self.started.append((label, stop))
        log.info("component %s started", label)
        return True

    def start_all(self) -> None:
        bridge, cfg = self.bridge, self.cfg

        if (mod := _import_optional("mascot")) is not None:
            def start_mascot() -> None:
                self.mascot = mod.create_mascot(bridge, cfg)

            self._try("mascot", start_mascot, lambda: self.mascot.close() if self.mascot is not None else None)

        # Light helpers that need the Qt main thread (start_all runs there): clipboard history, night filter.
        # Each is skipped (and logged) on its own if it fails; neither polls or runs a thread.
        if (mod := _import_optional("tools.clipboard")) is not None:
            self._try("clipboard", mod.start_watcher, mod.stop_watcher)
        if (mod := _import_optional("tools.night")) is not None:
            self._try("night", lambda: mod.install(bridge), mod.uninstall)

        if (mod := _import_optional("tts")) is not None:
            if self._try("tts", lambda: mod.start(bridge), mod.shutdown):
                self.ct.core.tts_active = True

        if (mod := _import_optional("voice")) is not None:
            self._try("voice", lambda: mod.start(bridge, cfg), mod.shutdown)

        if (mod := _import_optional("hotkey")) is not None:
            self._try("hotkey", mod.start, mod.stop)

        if (mod := _import_optional("scheduler")) is not None:
            if self._try("scheduler", lambda: mod.start(bridge), mod.stop):
                self._start_backups(mod)

        # File memory: the background indexer for Documents and Downloads (gated: AC, idle PC, nothing running). The
        # search itself needs no component, find_files calls the engine directly; this only keeps the index fresh.
        if (mod := _import_optional("fmservice")) is not None:
            self._try("filememory", lambda: mod.start(cfg), mod.stop)

        # telegram_bot costs ~55 MB RSS and ~1.2 s to import: do not even import it until the phone is set up.
        if not phone_configured():
            log.info("phone channel not configured; telegram_bot not loaded")
        elif (mod := _import_optional("telegram_bot")) is not None:
            def start_telegram() -> None:
                fut = asyncio.run_coroutine_threadsafe(mod.start(bridge), self.ct.loop)   # type: ignore[arg-type]

                def done(f: Any) -> None:
                    exc = f.exception()
                    if exc is not None:
                        log.error("telegram_bot.start failed: %s: %s", type(exc).__name__, exc)

                fut.add_done_callback(done)

            self._try("telegram", start_telegram, lambda: self.ct.call(mod.stop(), 10))

    def _start_backups(self, scheduler_mod: Any) -> None:
        """Nightly 03:00 backup job, plus one catch-up now if the newest backup is over a day old (the PC was off or
        asleep at 03:00). The catch-up runs on its own daemon thread: it must never delay start-up."""
        if (mod := _import_optional("backup")) is None:
            return
        try:
            mod.register(scheduler_mod)
        except Exception:
            log.exception("could not schedule the nightly backup")
            return
        threading.Thread(target=mod.maybe_run, name="backup-catchup", daemon=True).start()

    # Started lazily by their first tool call (agent browser, one-time link server), so start_all starts nothing
    # for them. They are stopped last, and only if something ever imported them.
    LAZY_MODULES = ("tools.webctl", "fileserver")

    def stop_all(self) -> None:
        while self.started:
            label, stop = self.started.pop()
            try:
                stop()
            except Exception:
                log.exception("component %s failed to stop cleanly", label)
        for name in self.LAZY_MODULES:
            mod = sys.modules.get(name)
            if mod is not None and hasattr(mod, "shutdown"):
                try:
                    mod.shutdown()
                except Exception:
                    log.exception("%s failed to shut down cleanly", name)


# ------------------------------------------------------------------ process plumbing

_mutex_handle: Any = None


def acquire_single_instance(name: str = "Local\\ZynxSingleInstance") -> bool:
    """Named mutex: a second launch (autostart + manual) finds it and exits. True = we are the only one."""
    global _mutex_handle
    if os.name != "nt":
        return True
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateMutexW.restype = ctypes.c_void_p
        k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = k32.CreateMutexW(None, False, name)
        err = ctypes.get_last_error()
    except Exception:
        log.exception("single-instance guard failed; continuing without it")
        return True
    if not handle:
        return True
    if err == 183:                      # ERROR_ALREADY_EXISTS
        k32.CloseHandle(handle)
        return False
    _mutex_handle = handle              # keep it open for the life of the process
    return True


def setup_logging(console: bool = True) -> None:
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    fh = logging.handlers.RotatingFileHandler(config.LOGS_DIR / "zynx.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    if console and sys.stderr is not None:
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(fmt)
        root.addHandler(sh)
    for noisy in ("httpx", "httpx2", "httpcore", "openai", "apscheduler", "telegram", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # Uncaught exceptions (any thread) and native crashes are caught by crashlog.install(), called first in main():
    # it writes logs/crash.log and also logs CRITICAL here. Do not set sys.excepthook here: it would replace that.


class ResourceLogger:
    """Appends one psutil line to logs/resources.log every resources.log_interval_s, then lets the resource
    guard (guardrails.ResourceGuard, set once the components are up) act on this process's RAM and CPU."""

    def __init__(self, interval_s: float) -> None:
        self.interval = max(5.0, float(interval_s))
        self.guard: Any = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="zynx-reslog", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        import resources

        while True:
            try:
                resources.log_resources()
            except Exception:
                log.exception("resource logging failed")
            guard = self.guard
            if guard is not None:
                try:
                    guard.check()
                except Exception:
                    log.exception("resource guard failed")
            if self._stop.wait(self.interval):
                return

    def stop(self) -> None:
        self._stop.set()


def qt_caller(fn: Callable[[float], None]) -> Callable[[float], None]:
    """Make a Qt widget's one-number method callable from any thread: every call is queued to the widget's own
    (main) thread through a signal and never runs on the caller's thread. Call this on the Qt main thread."""
    from PySide6.QtCore import QObject, Qt, Signal

    class _Relay(QObject):
        call = Signal(float)

    relay = _Relay()
    relay.call.connect(fn, Qt.QueuedConnection)

    def call(value: float) -> None:
        relay.call.emit(float(value))                  # the closure keeps the relay alive

    return call


def make_resource_guard(cfg: dict, bridge: Any, mascot: Any, interval_s: float) -> Any:
    """The acting half of the resource log (PDF p.28, guardrails.py). Call on the Qt main thread after the
    components started. None if it cannot be built: resources are then logged only, as before."""
    mod = _import_optional("guardrails")
    if mod is None:
        return None
    try:
        set_fps = qt_caller(mascot.set_fps) if hasattr(mascot, "set_fps") else None
        guard = mod.ResourceGuard(cfg, interval_s, set_fps=set_fps)
        bridge.state_changed.connect(guard.activity.on_state)
    except Exception:
        log.exception("resource guard failed to start; resources are only logged")
        return None
    log.info("resource guard on: idle RAM limit %.0f MB, idle CPU limit %g%% (10-minute average)%s",
             guard.ram_limit_mb, guard.cpu_limit_pct, "" if set_fps else "; no mascot, so no frame-rate rule")
    return guard


def _model_check_thread() -> None:
    def work() -> None:
        try:
            brain = _brain()
            brain.check_models()
            up, has = brain.local_model_status()
            if not up:
                log.info("Ollama is not running; private tasks will say so until it is")
            elif not has:
                log.warning("Ollama is running but the configured local model is not installed")
        except Exception:
            log.exception("model check failed")

    threading.Thread(target=work, name="zynx-modelcheck", daemon=True).start()


# ------------------------------------------------------------------ modes


def run_app() -> int:
    """Full app. Qt owns the main thread; everything else hangs off the Bridge and the task queue."""
    import signal

    from PySide6.QtWidgets import QApplication

    import tools

    if QApplication.instance() is None:
        # The calendar window's web view starts long after the app does; Qt wants this said before the app exists (no cost if it never starts).
        from PySide6.QtCore import QCoreApplication, Qt

        QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)            # tray app: closing the chat box must not quit
    app.setApplicationName("Zynx")
    signal.signal(signal.SIGINT, signal.SIG_DFL)    # Ctrl+C in a dev console just exits

    bridge = bus.Bridge()
    bus.set_bridge(bridge)
    cfg = config.load_config()
    failed = tools.load_all()
    if failed:
        log.error("tool modules failed to import: %s", ", ".join(failed))
    log.info("tools loaded: %d registered", len(tools.REGISTRY))
    restore_pause()

    ct = CoreThread()
    ct.start()
    comps = Components(bridge, cfg, ct)
    reslog = ResourceLogger((cfg.get("resources") or {}).get("log_interval_s", 60))
    reslog.start()

    shut = threading.Event()

    def shutdown() -> None:
        if shut.is_set():
            return
        shut.set()
        log.info("shutting down")
        reslog.stop()
        comps.stop_all()
        ct.stop()
        try:
            import resources

            resources.shutdown()
        except Exception:
            pass
        datalock.release()                 # last: nothing writes to data\ after this

    bridge.quit_requested.connect(app.quit)
    app.aboutToQuit.connect(shutdown)
    comps.start_all()
    if _is_paused():                        # a pause from before the restart: the mascot connects inside start_all,
        bridge.paused_changed.emit(True)    # so it missed the signal that load_persisted_pause could send
        bridge.state_changed.emit("sleeping")
    reslog.guard = make_resource_guard(cfg, bridge, comps.mascot, reslog.interval)
    _model_check_thread()
    log.info("Zynx is up")
    try:
        return app.exec()
    finally:
        shutdown()


def run_headless() -> int:
    """Core loop with a NullBridge and a stdin chat REPL. No Qt, no voice, no phone."""
    import tools

    bridge = bus.NullBridge()
    bus.set_bridge(bridge)
    failed = tools.load_all()
    print(f"tools registered: {len(tools.REGISTRY)}" + (f" (failed: {', '.join(failed)})" if failed else ""))
    restore_pause()

    ct = CoreThread()
    ct.start()
    bridge.state_changed.connect(lambda s: print(f"  [{s}]"))
    bridge.say.connect(lambda t: print(f"  [say] {t}"))

    def ask(req: dict) -> None:            # no UI here: the person at the keyboard answers
        def prompt() -> None:
            print(f"\n  APPROVAL NEEDED: {req.get('summary')}")
            try:
                ans = input("  approve? [y/N] ").strip().lower() == "y"
            except EOFError:
                ans = False
            safety.resolve_approval(req["id"], ans, via="mascot")

        threading.Thread(target=prompt, daemon=True).start()

    bridge.ask_approval.connect(ask)

    def choose(req: dict) -> None:         # "which file do you mean?": a choice carries no authority, Enter = none
        def prompt() -> None:
            print(f"\n  {req.get('summary')}")
            opts = req.get("options", [])
            for i, name in enumerate(opts, 1):
                print(f"    {i}. {name}")
            try:
                raw = input("  choose [number, Enter = none] ").strip()
            except EOFError:
                raw = ""
            idx = int(raw) - 1 if raw.isdigit() and 1 <= int(raw) <= len(opts) else None
            bus.resolve_choice(req["id"], idx, via="repl")

        threading.Thread(target=prompt, daemon=True).start()

    bridge.ask_choice.connect(choose)

    print("Zynx headless. Type a command. /stop = kill switch, /quit = exit.")
    try:
        while True:
            try:
                line = input("zynx> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line in ("/quit", "/exit"):
                break
            if line == "/stop":
                try:
                    bus.pause_and_cancel("repl")
                    print("paused (clear it from the PC tray; the REPL cannot)")
                except Exception as e:
                    print(f"/stop failed: {type(e).__name__}")
                continue
            done = threading.Event()

            async def reply(text: str, files: list, _done: threading.Event = done) -> None:
                print(text)
                for f in files:
                    print(f"  [file] {f}")
                _done.set()

            bus.submit_task(Task(line, "chat", reply=reply))
            while not done.wait(0.5):
                if ct.thread is not None and not ct.thread.is_alive():
                    print("core loop died")
                    return 1
    finally:
        ct.stop()
        datalock.release()
    return 0


def run_check() -> int:
    """Import every component and print which are present, broken or stubbed."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    names = ("bus", "config", "secrets_store", "tools", "safety", "audit", "router", "resources", "guardrails",
             "brain", "scheduler", "telegram_bot", "mascot", "voice", "tts", "hotkey", "autostart")
    print("components:")
    for name in names:
        try:
            mod = importlib.import_module(name)
            stub = " (STUB)" if (getattr(mod, "__doc__", "") or "").lstrip().startswith("STUB") else ""
            print(f"  {name:14} ok{stub}")
        except ModuleNotFoundError as e:
            print(f"  {name:14} {'missing' if e.name == name else f'BROKEN (needs {e.name})'}")
        except Exception as e:
            print(f"  {name:14} BROKEN: {type(e).__name__}: {e}")

    import tools

    failed = tools.load_all()
    groups: dict[str, int] = {}
    for spec in tools.REGISTRY.values():
        groups[spec.group] = groups.get(spec.group, 0) + 1
    print(f"tools: {len(tools.REGISTRY)} registered " + ", ".join(f"{g}={n}" for g, n in sorted(groups.items())))
    if failed:
        print(f"  tool modules that failed to import: {', '.join(failed)}")

    import secrets_store

    for s in secrets_store.KNOWN:
        print(f"secret {s}: {'set' if secrets_store.has_secret(s) else 'NOT set'}")
    try:
        import brain

        up, has = brain.local_model_status()
        print(f"ollama: {'running' if up else 'not running'}, model {brain._model('local')}: {'installed' if has else 'not installed'}")
    except Exception as e:
        print(f"ollama: check failed ({type(e).__name__})")
    import resources

    print("resource guard:", resources.local_ok())
    return 0


def migrate_legacy_data() -> None:
    """Rename pre-rename data files (jarvis.db -> zynx.db) before anything opens a database. Idempotent, never fatal."""
    try:
        config.migrate_legacy_names()
    except Exception:
        log.exception("legacy data-file migration failed; continuing")


def restore_pause() -> None:
    """A /stop (or the kill switch) from before a restart or reboot still holds: data/paused.json is read once, here,
    after the tools are loaded and before any task can run. Only the tray's Resume (at the PC) clears it."""
    try:
        safety.load_persisted_pause()
    except Exception:
        log.exception("could not read the saved pause; starting un-paused")


def cap_blas_threads() -> None:
    """Numpy's BLAS reserves a buffer per CPU thread: +362 MB of committed memory on this 12-thread CPU for 10 MB
    actually used (measured 2026-11-01, `import numpy`: +362 MB -> +8 MB with one thread). Zynx does no large matrix
    work (onnxruntime has its own thread pool), so one BLAS thread costs nothing. It must be set before numpy loads,
    and nothing imported by this module loads numpy; tts and voice do, later."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def take_data_lock() -> bool:
    """One Zynx per data folder: the GUI and --headless both write zynx.db and the hash-chained
    audit log, and two writers break the chain. False (with the reason printed) when another Zynx holds the lock."""
    try:
        datalock.acquire("zynx")
        return True
    except datalock.DataLockError as exc:
        log.error("%s", exc)
        if sys.stderr is not None:
            print(f"{exc}.", file=sys.stderr)
        return False


def main(argv: Optional[list[str]] = None) -> int:
    crashlog.install()                     # first: even a crash while starting up leaves a trace in logs/crash.log
    cap_blas_threads()
    ap = argparse.ArgumentParser(prog="main.py", description="Zynx, a free featherweight Windows sidekick")
    ap.add_argument("--headless", action="store_true", help="core loop + stdin chat REPL, no Qt")
    ap.add_argument("--check", action="store_true", help="import every component and report")
    ap.add_argument("--version", action="version", version=f"Zynx {__version__}")
    ns = ap.parse_args(argv)

    if ns.check:
        setup_logging(console=False)
        return run_check()
    if ns.headless:
        setup_logging(console=False)
        if not take_data_lock():
            return datalock.EXIT_CODE
        migrate_legacy_data()
        return run_headless()
    setup_logging()
    if not acquire_single_instance():
        log.info("Zynx is already running; exiting")
        return 0
    if not take_data_lock():               # before the rename and before anything opens the database or audit log
        return datalock.EXIT_CODE
    migrate_legacy_data()                  # only the instance that owns the mutex may rename the database
    return run_app()


if __name__ == "__main__":
    sys.exit(main())
