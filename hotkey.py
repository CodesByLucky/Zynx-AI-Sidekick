"""Global kill-switch hotkey (Ctrl+Alt+Shift+K).

    start()   spawn a thread with a Win32 message loop, RegisterHotKey, call bus.pause_and_cancel("hotkey")
    stop()    PostThreadMessage(WM_QUIT) and unregister cleanly

RegisterHotKey ties the hotkey to the thread that registered it, so that same thread owns the message
loop and does the UnregisterHotKey. If another program already holds the key we log once and carry on
(the tray "Pause" and Telegram /stop still work).
"""
from __future__ import annotations

import ctypes
import logging
import sys
import threading
from ctypes import wintypes
from typing import Callable, Optional

import bus

log = logging.getLogger("zynx.hotkey")

MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_NOREPEAT = 0x0001, 0x0002, 0x0004, 0x4000
VK_K = 0x4B
WM_HOTKEY, WM_QUIT = 0x0312, 0x0012
HOTKEY_ID = 0x4A41                      # arbitrary, unique within this thread

_thread: Optional[threading.Thread] = None
_thread_id = 0
_active = False
_lock = threading.Lock()


def _fire() -> None:
    """The hotkey was pressed: same body as Telegram /stop and the tray Pause."""
    log.warning("kill switch pressed (hotkey)")
    try:
        bus.pause_and_cancel("hotkey")
    except Exception:
        log.exception("pause_and_cancel failed from the hotkey")
        try:
            bus.cancel_current()                       # at least stop the running task
        except Exception:
            pass
    try:
        import tts

        tts.stop_speaking()
    except Exception:
        pass


def _run(ready: threading.Event, on_hotkey: Callable[[], None]) -> None:
    global _thread_id, _active
    u32 = ctypes.WinDLL("user32", use_last_error=True)
    k32 = ctypes.WinDLL("kernel32")
    u32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    u32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    u32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    _thread_id = k32.GetCurrentThreadId()
    msg = wintypes.MSG()
    u32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)  # force this thread's message queue to exist
    registered = bool(u32.RegisterHotKey(None, HOTKEY_ID, MOD_CONTROL | MOD_ALT | MOD_SHIFT | MOD_NOREPEAT, VK_K))
    if not registered:
        log.warning("global hotkey Ctrl+Alt+Shift+K is unavailable (error %d, probably taken by another "
                    "program); use the tray Pause or Telegram /stop instead", ctypes.get_last_error())
        _active = False
        ready.set()
        return
    _active = True
    ready.set()
    try:
        while True:
            r = u32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if r <= 0:                                  # 0 = WM_QUIT, -1 = error
                break
            if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
                try:
                    on_hotkey()
                except Exception:
                    log.exception("hotkey handler failed")
    finally:
        u32.UnregisterHotKey(None, HOTKEY_ID)
        _active = False


def start(on_hotkey: Optional[Callable[[], None]] = None) -> None:
    """Register Ctrl+Alt+Shift+K. `on_hotkey` is for tests; the default pauses the bot."""
    global _thread
    if sys.platform != "win32":
        log.info("hotkey is Windows-only; skipped")
        return
    with _lock:
        if _thread is not None and _thread.is_alive():
            return
        ready = threading.Event()
        _thread = threading.Thread(target=_run, args=(ready, on_hotkey or _fire), name="zynx-hotkey", daemon=True)
        _thread.start()
        if not ready.wait(3.0):
            log.warning("hotkey thread did not start in time")


def stop() -> None:
    global _thread
    with _lock:
        t = _thread
        if t is None:
            return
        if t.is_alive() and _thread_id:
            ctypes.WinDLL("user32").PostThreadMessageW(_thread_id, WM_QUIT, 0, 0)
        t.join(timeout=2.0)
        _thread = None


def is_active() -> bool:
    return _active


def _simulate_press() -> bool:
    """Test hook: post a WM_HOTKEY to the hotkey thread (what Windows does when the keys are pressed)."""
    if not _thread_id or not _active:
        return False
    return bool(ctypes.WinDLL("user32").PostThreadMessageW(_thread_id, WM_HOTKEY, HOTKEY_ID, 0))
