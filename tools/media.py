"""Media key tools.

Virtual media keys through ``keybd_event``: Windows hands them to the app it lists as the current media session
(Spotify, VLC, a browser tab), so no per-app API is needed. But the key is a blind toggle, and an app that never
registered with Windows (Brave with hardware media key handling off) ignores it. So play/pause listens first:
which apps are making sound (the Windows audio session meters, pycaw), then presses the key only when it does what
was asked ("pause" never starts playback), then listens again and says honestly whether it worked.
"""
from __future__ import annotations

import ctypes
import logging
import os
import time
from typing import Callable, Optional

from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.media")

VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_PLAY_PAUSE = 0xB3
KEYEVENTF_KEYUP = 0x0002

AUDIBLE_PEAK = 0.002            # an app whose output peak (0..1) goes above this is making sound
LISTEN_S = 0.3                  # one look: long enough to ride over a short gap between words or notes
SETTLE_S = 1.5                  # how long a pause or play may take before it is heard
# Chromium browsers only pass media keys to a tab when this flag is on (Brave ships with it off)
_BROWSER_FLAG = {"brave.exe": "brave", "chrome.exe": "chrome", "msedge.exe": "edge", "opera.exe": "opera",
                 "vivaldi.exe": "vivaldi"}


def _user32():
    return ctypes.windll.user32


def _press(vk: int) -> None:
    u = _user32()
    u.keybd_event(vk, 0, 0, 0)
    u.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)


def _send(vk: int, done: str) -> ToolResult:
    try:
        _press(vk)
    except Exception:
        log.warning("media key failed", exc_info=True)
        return ToolResult(False, "I couldn't send the media key.")
    return ToolResult(True, done)


def _audible_apps(window_s: float = LISTEN_S) -> Optional[set[str]]:
    """Process names (not Zynx itself) that made sound during the next window_s seconds; None if unknown."""
    try:
        import comtypes
        from pycaw.pycaw import AudioUtilities, IAudioMeterInformation

        comtypes.CoInitialize()
        me = os.getpid()
        heard: set[str] = set()
        end = time.monotonic() + window_s
        while True:
            for s in AudioUtilities.GetAllSessions():
                if s.Process is None or s.ProcessId == me:
                    continue
                if s._ctl.QueryInterface(IAudioMeterInformation).GetPeakValue() > AUDIBLE_PEAK:
                    heard.add(s.Process.name().lower())
            if time.monotonic() >= end:
                return heard
            time.sleep(0.05)
    except Exception:
        log.debug("could not read the audio session meters", exc_info=True)
        return None


def _wait_until(done: Callable[[set[str]], bool]) -> Optional[set[str]]:
    """Listen until done(apps making sound) or SETTLE_S has passed; the last reading."""
    deadline = time.monotonic() + SETTLE_S
    while True:
        heard = _audible_apps()
        if heard is None or done(heard) or time.monotonic() >= deadline:
            return heard


def _app_name(exe: str) -> str:
    return {"msedge.exe": "Edge", "vlc.exe": "VLC"}.get(exe, exe.removesuffix(".exe").capitalize())


def _names(apps: set[str]) -> str:
    return " and ".join(_app_name(a) for a in sorted(apps))


def _ignored_key(apps: set[str]) -> str:
    """Why the pause key did nothing, for the apps still playing."""
    for exe in sorted(apps):
        flag = _BROWSER_FLAG.get(exe)
        if flag:
            return (f"I pressed pause, but {_app_name(exe)} is still playing: it ignores media keys until "
                    f"{flag}://flags/#hardware-media-key-handling is set to Enabled (then restart it).")
    return f"I pressed pause, but {_names(apps)} is still playing: it doesn't accept media keys."


@tool("media_play_pause", tier=Tier.SAFE, group="media",
      params={"action": "pause, play, or toggle (the default: pause if something is playing, else play)"})
def media_play_pause(action: str = "toggle") -> ToolResult:
    """Pause or resume whatever is playing (music, a video in the browser)."""
    action = str(action or "toggle").strip().lower()
    if action not in ("pause", "play", "toggle"):
        return ToolResult(False, "action must be pause, play or toggle.")
    before = _audible_apps()
    if before is None:                                     # no meters: the old blind toggle, worded honestly
        return _send(VK_MEDIA_PLAY_PAUSE, "Sent the play/pause key.")
    if action == "toggle":
        action = "pause" if before else "play"
    if action == "pause" and not before:
        return ToolResult(True, "Nothing is playing.")    # the key would START playback instead
    if action == "play" and before:
        return ToolResult(True, f"{_names(before)} is already playing.")
    sent = _send(VK_MEDIA_PLAY_PAUSE, "")
    if not sent.ok:
        return sent
    if action == "pause":
        after = _wait_until(lambda heard: not heard & before)
        if after is None:
            return ToolResult(True, "Sent the pause key.")
        if not after & before:
            return ToolResult(True, f"Paused {_names(before)}.")
        return ToolResult(False, _ignored_key(after & before))
    after = _wait_until(bool)
    if after is None:
        return ToolResult(True, "Sent the play key.")
    if after:
        return ToolResult(True, f"Playing ({_names(after)}).")
    return ToolResult(True, "I pressed play, but nothing has started playing yet.")


@tool("media_next", tier=Tier.SAFE, group="media")
def media_next() -> ToolResult:
    """Skip to the next track."""
    return _send(VK_MEDIA_NEXT_TRACK, "Next track.")


@tool("media_prev", tier=Tier.SAFE, group="media")
def media_prev() -> ToolResult:
    """Go back to the previous track."""
    return _send(VK_MEDIA_PREV_TRACK, "Previous track.")
