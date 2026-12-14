"""System tools: volume, mute, brightness, lock, sleep, battery, status, processes, time.


Windows-native and AI-free: pycaw for the volume endpoint, screen_brightness_control, user32 /
powrprof through ctypes, psutil for status. Every hardware call fails gracefully with a plain
sentence (no traceback) when the device does not support it.
"""
from __future__ import annotations

import contextlib
import ctypes
import logging
import threading
from datetime import datetime
from typing import Any, Iterator

import psutil

from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.system")

_SLEEP_DELAY_S = 2.0       # let the approval card, reply and audit line finish before suspending


@contextlib.contextmanager
def _endpoint_volume() -> Iterator[Any]:
    """The default speakers' IAudioEndpointVolume (COM is initialised for this worker thread)."""
    import comtypes
    from pycaw.pycaw import AudioUtilities

    comtypes.CoInitialize()
    yield AudioUtilities.GetSpeakers().EndpointVolume


def _clamp_level(level: Any) -> int | None:
    if isinstance(level, bool) or not isinstance(level, (int, float)):
        return None
    return int(level) if 0 <= level <= 100 else None


@tool("set_volume", tier=Tier.SAFE, group="system", params={"level": "Volume 0-100"})
def set_volume(level: int) -> ToolResult:
    """Set the speaker volume (0-100)."""
    lv = _clamp_level(level)
    if lv is None:
        return ToolResult(False, "Volume must be a number from 0 to 100.")
    try:
        with _endpoint_volume() as vol:
            vol.SetMasterVolumeLevelScalar(lv / 100.0, None)
            if lv > 0 and vol.GetMute():
                vol.SetMute(0, None)
    except Exception:
        log.warning("set_volume failed", exc_info=True)
        return ToolResult(False, "I couldn't change the volume (no audio device available).")
    return ToolResult(True, f"Volume set to {lv}%.")


@tool("set_mute", tier=Tier.SAFE, group="system", params={"muted": "true to mute, false to unmute"})
def set_mute(muted: bool = True) -> ToolResult:
    """Mute or unmute the speakers."""
    try:
        with _endpoint_volume() as vol:
            vol.SetMute(1 if muted else 0, None)
    except Exception:
        log.warning("set_mute failed", exc_info=True)
        return ToolResult(False, "I couldn't change the mute state (no audio device available).")
    return ToolResult(True, "Muted." if muted else "Unmuted.")


@tool("set_brightness", tier=Tier.SAFE, group="system", params={"level": "Brightness 0-100"})
def set_brightness(level: int) -> ToolResult:
    """Set the screen brightness (0-100)."""
    lv = _clamp_level(level)
    if lv is None:
        return ToolResult(False, "Brightness must be a number from 0 to 100.")
    try:
        import screen_brightness_control as sbc

        sbc.set_brightness(lv)
    except Exception:
        log.warning("set_brightness failed", exc_info=True)
        return ToolResult(False, "This display doesn't support brightness control.")
    return ToolResult(True, f"Brightness set to {lv}%.")


def _lock_workstation() -> bool:
    return bool(ctypes.windll.user32.LockWorkStation())


@tool("lock_pc", tier=Tier.SAFE, group="system")
def lock_pc() -> ToolResult:
    """Lock the PC."""
    try:
        ok = _lock_workstation()
    except Exception:
        log.warning("lock failed", exc_info=True)
        ok = False
    return ToolResult(ok, "Locked." if ok else "I couldn't lock the PC.")


def _suspend_now() -> None:
    # SetSuspendState(Hibernate=False, ForceCritical=False, DisableWakeEvent=False) = sleep
    ctypes.windll.powrprof.SetSuspendState(0, 0, 0)


@tool("sleep_pc", tier=Tier.CONFIRM, group="system", remote_blocked=True)
def sleep_pc() -> ToolResult:
    """Put the PC to sleep."""
    t = threading.Timer(_SLEEP_DELAY_S, _suspend_now)
    t.daemon = True
    t.start()
    return ToolResult(True, f"Going to sleep in {_SLEEP_DELAY_S:.0f} seconds.")


def _battery_text() -> str:
    b = psutil.sensors_battery()
    if b is None:
        return "no battery (desktop PC)"
    state = "plugged in" if b.power_plugged else "on battery"
    left = ""
    if not b.power_plugged and b.secsleft not in (None, psutil.POWER_TIME_UNKNOWN, psutil.POWER_TIME_UNLIMITED) and b.secsleft > 0:
        h, m = divmod(int(b.secsleft) // 60, 60)
        left = f", about {h}h {m:02d}m left" if h else f", about {m} min left"
    return f"{b.percent:.0f}% ({state}{left})"


@tool("battery_status", tier=Tier.SAFE, group="system")
def battery_status() -> ToolResult:
    """Battery percentage and charging state."""
    return ToolResult(True, f"Battery: {_battery_text()}.")


@tool("system_status", tier=Tier.SAFE, group="system")
def system_status() -> ToolResult:
    """CPU, RAM and battery in one line."""
    cpu = psutil.cpu_percent(interval=0.3)
    mem = psutil.virtual_memory()
    gb = 1024 ** 3
    return ToolResult(True, f"CPU {cpu:.0f}%, RAM {mem.used / gb:.1f} of {mem.total / gb:.1f} GB ({mem.percent:.0f}%), "
                            f"battery {_battery_text()}.")


@tool("top_processes", tier=Tier.SAFE, group="system", params={"n": "How many to list (1-15)"})
def top_processes(n: int = 5) -> ToolResult:
    """The apps using the most memory right now."""
    n = max(1, min(15, int(n)))
    by_name: dict[str, int] = {}
    for p in psutil.process_iter(["name", "memory_info"]):
        try:
            mi = p.info.get("memory_info")
            if mi is not None:
                nm = (p.info.get("name") or "?")
                nm = nm[:-4] if nm.lower().endswith(".exe") else nm
                by_name[nm] = by_name.get(nm, 0) + mi.rss
        except Exception:
            continue
    top = sorted(by_name.items(), key=lambda kv: kv[1], reverse=True)[:n]
    if not top:
        return ToolResult(False, "I couldn't read the process list.")
    gb = 1024 ** 3
    mb = 1024 ** 2
    text = ", ".join(f"{name} {rss / gb:.1f} GB" if rss >= gb else f"{name} {rss / mb:.0f} MB" for name, rss in top)
    return ToolResult(True, f"Using the most memory: {text}.")


@tool("get_time", tier=Tier.SAFE, group="system")
def get_time() -> ToolResult:
    """The current local time and date."""
    now = datetime.now().astimezone()
    return ToolResult(True, f"It's {now.strftime('%I:%M %p').lstrip('0')} on {now.strftime('%A %d %B %Y')}.")
