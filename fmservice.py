"""File memory service: plugs the content-aware file index (package ``filememory``) into the running app.

    start(cfg)   main.py, once the components are up: tell the indexer how to read the app's state, start it
    stop()       main.py, at shutdown: stop the indexer thread and close index.db

The indexer runs only when the PC is the owner's to spare (on AC, no task running, no full-screen app, not in focus
mode, not PAUSED, CPU quiet, owner idle). This module supplies the four facts the engine cannot know by itself. Each
probe is a cheap lookup done at the moment the gate is checked (every 30 s while asleep, between work units while
working), and a probe that fails counts as "do not run", never as "go".

Both calls are idempotent and never raise: a broken index must not stop Zynx from starting or quitting.
"""
from __future__ import annotations

import logging
import sys
import threading
from typing import Optional

log = logging.getLogger("zynx.fmservice")

_lock = threading.Lock()
_started = False


# ------------------------------------------------------------------ what the app is doing right now

def _task_running() -> bool:
    import bus

    return bus.core.current_task is not None


def _paused() -> bool:
    import safety

    return bool(safety.is_paused())


def _focus_mode() -> bool:
    """A focus session is on. If tools.focus was never loaded, nobody could have started one."""
    mod = sys.modules.get("tools.focus")
    if mod is None:
        return False
    return mod._state.get("until") is not None


def _full_screen() -> bool:
    """A full-screen app (a game, a video) is in front. Uses the mascot's check, which is already loaded in the app
    and tested; the headless REPL has no mascot and nothing to hide, so it counts as no."""
    mod = sys.modules.get("mascot")
    fn = getattr(mod, "foreground_is_fullscreen", None)
    return bool(fn()) if callable(fn) else False


def _report(ok: bool, detail: str = "") -> None:
    try:
        import health

        health.report("indexer", ok, detail)
    except Exception:
        pass


# ------------------------------------------------------------------ start and stop

def start(cfg: Optional[dict] = None) -> None:
    """Wire the probes and start the background indexer, only when ``filememory.enabled`` is true (the default).

    ``cfg`` is accepted for symmetry with the other components; the engine reads its own ``filememory`` block.
    """
    global _started
    with _lock:
        if _started:
            return
        try:
            from filememory import indexer, settings

            indexer.set_probes(task_running=_task_running, paused=_paused, focus_mode=_focus_mode,
                               full_screen=_full_screen)
            if not settings.enabled():
                log.info("file memory is off (filememory.enabled is false)")
                return
            import filememory

            filememory.get().start()
            _started = True
            _report(True)
            log.info("file memory indexer started")
        except Exception as e:
            log.exception("file memory could not start; find_files keeps searching by name")
            _report(False, f"{type(e).__name__} at start")


def stop() -> None:
    """Stop the indexer thread and close index.db. Safe to call when it never started."""
    global _started
    with _lock:
        was, _started = _started, False
        if not was:
            return
        try:
            import filememory

            filememory.get().stop()                       # joins the thread (3 s at most) and closes the database
        except Exception:
            log.exception("file memory did not stop cleanly")

