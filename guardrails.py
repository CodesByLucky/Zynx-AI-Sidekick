"""Runtime guardrails that act instead of only logging.

* ResourceGuard          PDF p.28 resource guardrails, rows 1-2. main.ResourceLogger calls check() once per
                         resources.log_interval_s (60 s) on its own thread, right after the resources.log line.
    - idle RSS over resources.idle_ram_mb_limit (400 MB) -> unload the speech-to-text model early
      (voice.unload_stt). Only when voice.py already holds a loaded model; this never imports voice and never
      touches the microphone.
    - idle CPU over resources.idle_cpu_pct_limit (3 %) as a 10-minute average -> mascot animation at 5 fps; back to
      mascot.fps once the average is under half the limit. CPU is this process's share of the WHOLE machine (as in
      the README budget table), not of one core like the proc_cpu column of logs/resources.log.
    "Idle" = no task running (bus.core.current_task is None) and no busy mascot state (listening, thinking, working,
    speaking, needs_approval, remote_task) now or since the previous check. Each change is logged once.
* tell_phone_if_away()   PDF p.7 outputs. A voice/chat/scheduler task that finishes while the owner is away (no
                         keyboard or mouse input for away_minutes) also reaches the phone, through bus.notify. A private
                         route sends only a neutral pointer (no request, no result); other results go in full, capped.
                         Never files. Nothing goes out while paused or when no phone channel is running.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from collections import deque
from typing import Any, Callable, Optional

import bus
import config

log = logging.getLogger("zynx.guardrails")

# ------------------------------------------------------------------ resource guard

LOW_FPS = 5.0                   # PDF p.28: the mascot's rate while idle CPU is over the limit
CPU_WINDOW_S = 600.0            # the 10-minute average
RESTORE_FRACTION = 0.5          # 10 -> 5 fps can at most halve what the animation costs, so restoring only under half
                                # the limit means our own change can never undo itself (no flapping)
STALE_BUSY_S = 300.0            # a busy state nothing has updated for this long, with no task running, is a missed "idle"
BUSY_STATES = frozenset({"listening", "thinking", "working", "speaking", "needs_approval", "remote_task"})


def _section(cfg: Any, name: str) -> dict:
    value = cfg.get(name) if isinstance(cfg, dict) else None
    return value if isinstance(value, dict) else {}


def _num(section: dict, key: str, default: float) -> float:
    """section.get(key, default) as a float; a bad value falls back to the default (logged)."""
    try:
        return float(section.get(key, default))
    except (TypeError, ValueError):
        log.warning("config value %s is not a number; using %s", key, default)
        return float(default)


class Activity:
    """Was the app busy since the last look? on_state is connected to bridge.state_changed (any thread)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._state = "idle"
        self._since = clock()
        self._busy_seen = False

    def on_state(self, state: str) -> None:
        with self._lock:
            self._state, self._since = str(state), self._clock()
            if self._state in BUSY_STATES:
                self._busy_seen = True

    def quiet(self) -> bool:
        """True when no task runs and the mascot was not busy now or since the previous call."""
        with self._lock:
            busy_now = self._state in BUSY_STATES and self._clock() - self._since < STALE_BUSY_S
            busy = busy_now or self._busy_seen
            self._busy_seen = False
        return not busy and bus.core.current_task is None


def process_sampler() -> Callable[[], tuple[float, float]]:
    """sample() -> (RSS in MB, CPU % of the whole machine since the previous sample) for this process.
    Uses its own psutil.Process, so resources.log_resources' readings are not disturbed."""
    import psutil

    proc = psutil.Process()
    proc.cpu_percent(None)                      # prime: the first reading is always 0
    cores = psutil.cpu_count() or 1

    def sample() -> tuple[float, float]:
        return proc.memory_info().rss / 2**20, proc.cpu_percent(None) / cores

    return sample


def stt_loaded(voice: Any) -> bool:
    """Does voice.py hold a loaded Whisper model? Reads its shared engine; never creates one."""
    probe = getattr(voice, "stt_loaded", None)
    if callable(probe):
        return bool(probe())
    return bool(getattr(getattr(voice, "_stt", None), "loaded", False))


class ResourceGuard:
    """Acts on this process's RAM and CPU once per check() (ResourceLogger's thread).

    Never touches Qt itself: ``set_fps`` must be safe to call from any thread (main.qt_caller queues it to the
    Qt main thread). ``set_fps`` None (no mascot) turns the CPU rule off."""

    def __init__(self, cfg: dict, interval_s: float = 60.0, *, set_fps: Optional[Callable[[float], None]] = None,
                 sample: Optional[Callable[[], tuple[float, float]]] = None,
                 voice: Callable[[], Any] = lambda: sys.modules.get("voice"),
                 activity: Optional[Activity] = None, clock: Callable[[], float] = time.monotonic) -> None:
        res = _section(cfg, "resources")
        self.ram_limit_mb = _num(res, "idle_ram_mb_limit", 400)
        self.cpu_limit_pct = _num(res, "idle_cpu_pct_limit", 3)
        self.normal_fps = _num(_section(cfg, "mascot"), "fps", 10)
        self.samples_needed = max(2, round(CPU_WINDOW_S / max(5.0, float(interval_s))))
        self.activity = activity or Activity(clock)
        self._set_fps = set_fps
        self._sample = sample or process_sampler()
        self._voice = voice
        self._clock = clock
        self._cpu: deque[tuple[float, float]] = deque()      # (time, cpu %) of idle samples only
        self.ram_over = False
        self.fps_lowered = False

    def check(self) -> None:
        rss_mb, cpu_pct = self._sample()
        quiet = self.activity.quiet()
        self._check_ram(rss_mb, quiet)
        self._check_cpu(self._clock(), cpu_pct, quiet)

    # -- RAM: unload speech-to-text early
    def _check_ram(self, rss_mb: float, quiet: bool) -> None:
        if not quiet:
            return                                         # a running task may use what it needs
        over = rss_mb > self.ram_limit_mb
        if over and self._unload_stt():
            log.warning("idle RAM %.0f MB is over the %.0f MB limit: unloaded the speech-to-text model early",
                        rss_mb, self.ram_limit_mb)
        elif over and not self.ram_over:
            log.warning("idle RAM %.0f MB is over the %.0f MB limit; the speech-to-text model is not loaded, "
                        "so there is nothing to unload", rss_mb, self.ram_limit_mb)
        elif not over and self.ram_over:
            log.info("idle RAM is back under the %.0f MB limit (%.0f MB)", self.ram_limit_mb, rss_mb)
        self.ram_over = over

    def _unload_stt(self) -> bool:
        """Free Whisper if it is loaded. If a voice note is being transcribed right now, this waits for it
        (voice's own lock) and then unloads."""
        voice = self._voice()
        if voice is None or not stt_loaded(voice):
            return False
        voice.unload_stt()
        return True

    # -- CPU: lower the mascot's frame rate
    def _check_cpu(self, now: float, cpu_pct: float, quiet: bool) -> None:
        if self._set_fps is None or self.normal_fps <= LOW_FPS:
            return
        if quiet:
            self._cpu.append((now, cpu_pct))
        while self._cpu and now - self._cpu[0][0] >= CPU_WINDOW_S:
            self._cpu.popleft()
        if len(self._cpu) < self.samples_needed:
            return                                         # not yet 10 idle minutes in a row
        avg = sum(c for _, c in self._cpu) / len(self._cpu)
        if not self.fps_lowered and avg > self.cpu_limit_pct:
            self._apply_fps(LOW_FPS, True, f"idle CPU averaged {avg:.1f}% over 10 minutes "
                                           f"(limit {self.cpu_limit_pct:g}%)")
        elif self.fps_lowered and avg < self.cpu_limit_pct * RESTORE_FRACTION:
            self._apply_fps(self.normal_fps, False, f"idle CPU averaged {avg:.1f}% over 10 minutes "
                                                    f"(under {self.cpu_limit_pct * RESTORE_FRACTION:g}%)")

    def _apply_fps(self, fps: float, lowered: bool, why: str) -> None:
        self._set_fps(fps)
        self.fps_lowered = lowered
        self._cpu.clear()                                  # judge the new rate on 10 fresh minutes
        log.info("%s: mascot animation %s %g fps", why, "lowered to" if lowered else "back to", fps)


# ------------------------------------------------------------------ away: finished tasks reach the phone

LOCAL_SOURCES = ("voice", "chat", "scheduler")   # telegram tasks already got their reply on the phone
PHONE_MAX_CHARS = 1500
REQUEST_CHARS = 60


def _request(text: str) -> str:
    """The first REQUEST_CHARS characters of the request, on one line."""
    one = " ".join(str(text or "").split()).rstrip(" .!?")
    return one if len(one) <= REQUEST_CHARS else one[:REQUEST_CHARS].rstrip() + "..."


PRIVATE_DONE = "A private task finished. The result is on the PC."
PRIVATE_FAILED = "A private task failed. Details are in the PC log."


def away_text(request: str, reply: str, *, private: bool, error: bool = False) -> str:
    """What the phone gets. A private route never sends its result, nor its request: "note: ..." or "what did I
    write about ..." is the private text itself, and Telegram is not end-to-end encrypted."""
    if private:
        return PRIVATE_FAILED if error else PRIVATE_DONE
    req = _request(request) or "your request"
    if error:
        return f"Failed: {req}. Details are in the PC log."
    result = (reply or "").strip()
    if not result:
        return f"Done: {req}."
    body = f"Done: {req}\n{result}"
    return body if len(body) <= PHONE_MAX_CHARS else body[:PHONE_MAX_CHARS - 3].rstrip() + "..."


def phone_ready() -> bool:
    """A phone channel is running: an owner id is set and telegram_bot registered its hooks (that needs the token)."""
    try:
        return config.owner_id() != 0 and bus.services.send_text is not None
    except Exception:
        return False


def _paused() -> bool:
    """safety.is_paused(), failing closed: if it cannot be read, nothing goes out."""
    try:
        import safety

        return bool(safety.is_paused())
    except Exception:
        log.exception("safety.is_paused() failed; sending nothing to the phone")
        return True


def _owner_away() -> bool:
    try:
        return bool(bus.user_is_away(float(config.load_config().get("away_minutes", 10))))
    except Exception:
        log.debug("presence check failed; treating the owner as present", exc_info=True)
        return False


def tell_phone_if_away(source: str, request: str, reply: str, *, private: bool, error: bool = False) -> bool:
    """A local task finished: if the owner is away, tell the phone (and the toast) too. True if a notice went out.

    speak=False (the reply was already spoken or shown) and phone="always" (presence was just checked here)."""
    if source not in LOCAL_SOURCES or not phone_ready() or _paused() or not _owner_away():
        return False
    bus.notify(away_text(request, reply, private=private, error=error), "Zynx", speak=False, phone="always")
    log.info("owner is away: sent a %s to the phone", "pointer to a private result" if private else "task result")
    return True
