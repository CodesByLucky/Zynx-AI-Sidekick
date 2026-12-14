"""Text to speech.

ONE thread owns the speech engines (pyttsx3/SAPI5 COM objects must only be touched from the thread that
created them) and reads utterances from a queue.Queue. Every other thread only touches the queue and a
couple of flags:

    start(bridge)      spawn the thread, connect bridge.say -> speak (backend from config `tts:`)
    speak(text)        queue an utterance (any thread)
    stop_speaking()    drain the queue and cut the current utterance at once (any thread; the wake word,
                       the mascot "stop" action and the hotkey call it)
    set_quiet(bool)    fullscreen / focus mode: nothing is spoken, current speech is cut
    shutdown()         stop the thread
    unload_voice()     free the piper voice now (it also unloads itself after tts.unload_after_s idle)
    last_latency()     timings of the most recent utterance (also logged for every utterance)

Backends (config `tts.backend`, default "piper"):
  kokoro the most human-sounding voice (kokoro-onnx, Apache-2.0; `tts.kokoro_voice`, default af_heart;
         `tts.kokoro_speed`) from data/models/kokoro/. About real time on this CPU, so a long first sentence is
         cut at a comma (shorten_first) and speech starts after a short clause. Runs through the same streaming,
         stop and unload path as piper. Missing files: falls back to piper, then SAPI.
  piper  a natural neural voice (piper-tts, GPL-3.0: fine for personal use) from
         data/models/piper/<tts.piper_voice>.onnx (+ .onnx.json; fetch with scripts/get_voices.py). Loaded on
         the first reply, unloaded after `tts.unload_after_s` idle so idle RAM stays low. Text is spoken sentence
         by sentence: the first sentence plays while the next one is synthesised. Audio goes to a callback
         sounddevice stream; stop_speaking() silences it within one audio block, from any thread.
  sapi   the built-in Windows voices through pyttsx3, driven with startLoop(False) + iterate() so stop
         requests run on the owner thread. ALWAYS the fallback: a missing piper voice file, or any piper
         error (load, synthesis, audio device), switches to SAPI with one log line.
         A load or synthesis error is permanent for the run (the model is broken). An AUDIO DEVICE error (headset
         unplugged, device changed after resume) only moves THAT reply to SAPI: the next reply tries the neural
         voice again, with a growing pause if the device keeps failing (DEVICE_RETRY_S).

Reply latency is logged for every utterance: time from speak() to the first audio sample handed to the
sound device, plus the synthesis time (the plan's L2 "reply latency still logged").
State signals: "speaking" when an utterance starts, "idle" once the queue has drained.
Failing soft: if no engine can start, log once and speak() becomes a no-op (it still sends "idle").
"""
from __future__ import annotations

import gc
import logging
import queue
import re
import threading
import time
from collections import deque
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

log = logging.getLogger("zynx.tts")


def _health(component: str, ok: bool, detail: str = "") -> None:
    """Tell the health registry (/status, tray tooltip) how a component is. Best effort: never raises."""
    try:
        import health

        health.report(component, ok, detail)
    except Exception:
        pass

SPEAK_CHARS = 200          # speak at most about this much; the full text stays in the chat
DEDUPE_S = 1.0             # identical text twice within this window is spoken once
IDLE_AFTER_DROP_S = 0.5    # a dropped utterance (quiet mode, duplicate, no engine) still ends "speaking"
FINISH_TIMEOUT_MIN_S = 12.0
DEFAULT_BACKEND = "piper"
DEFAULT_PIPER_VOICE = "en_US-hfc_female-medium"
DEFAULT_UNLOAD_AFTER_S = 300.0
DEFAULT_RATE_WPM = 175.0   # piper's natural pace; rate_wpm scales piper's length_scale around it
DEFAULT_KOKORO_VOICE = "af_heart"
KOKORO_MODEL_FILE = "kokoro-v1.0.int8.onnx"
KOKORO_VOICES_FILE = "voices-v1.0.bin"
KOKORO_FIRST_CHARS = 60    # kokoro is ~real time here: a long first sentence is cut at a comma so speech starts sooner
POLL_S = 0.02              # how often the owner thread checks for stop while audio plays
# After a device failure the neural voice is tried again on the next reply. If the device keeps failing, wait this
# many seconds (after the 1st, 2nd, 3rd, 4th-or-later failure in a row) before the next try; replies in between use SAPI.
DEVICE_RETRY_S = (0.0, 15.0, 60.0, 180.0)

_URL_RE = re.compile(r"(?:https?://|www\.)[^\s,;)]*[^\s,;).!?]")
_MD_RE = re.compile(r"[*_`#~]+")
_SEP_RE = re.compile(r"[>|]+")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_SPLIT_RE = re.compile(r"(?<=[.!?;:])\s+(?=\S)|\s*\n+\s*")


def speakable(text: str, limit: int = SPEAK_CHARS) -> str:
    """Clean markdown/urls and cut long text to its first sentences (about `limit` chars)."""
    t = _URL_RE.sub("a link", str(text or ""))
    t = _SEP_RE.sub(" ", _MD_RE.sub("", t))
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) <= limit + 20:
        return t
    out = ""
    for sent in _SENT_RE.split(t):
        if out and len(out) + 1 + len(sent) > limit:
            break
        out = f"{out} {sent}".strip()
        if len(out) >= limit:
            break
    if len(out) > limit + 20:                      # one giant sentence: cut at a word boundary
        out = out[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "."
    return out


def split_sentences(text: str, min_chars: int = 12) -> list[str]:
    """Split for streaming: the first sentence is synthesised (and heard) before the rest is made.

    Fragments shorter than `min_chars` are joined to the next one ("Done." + "Volume 30." stays one
    breath), except the very first, which stays short so it starts quickly."""
    parts = [p.strip() for p in _SPLIT_RE.split(str(text or "")) if p and p.strip()]
    out: list[str] = []
    for p in parts:
        if out and len(out) > 1 and len(out[-1]) < min_chars:
            out[-1] = f"{out[-1]} {p}"
        elif out and len(out) == 1 and len(out[0]) < min_chars and len(p) < min_chars:
            out[0] = f"{out[0]} {p}"
        else:
            out.append(p)
    return out


def shorten_first(parts: list[str], max_chars: int) -> list[str]:
    """Cut a first part longer than max_chars at its first comma past 15 characters (a slow voice then starts
    speaking after a short clause instead of a whole sentence). Unchanged when there is no such comma."""
    if not parts or max_chars <= 0 or len(parts[0]) <= max_chars:
        return parts
    i = parts[0].find(", ", 15)
    if i < 0 or i > max_chars:
        return parts
    return [parts[0][:i + 1], parts[0][i + 2:]] + parts[1:]


# ---------------------------------------------------------------------------------------------- audio out

class AudioPlayer:
    """Gapless, callback-driven playback of int16 mono chunks; cut() silences it at once from any thread.

    The sound device pulls audio in its own thread through _callback, so the owner thread can synthesise the
    next sentence while this one plays. The output stream is opened on the first write and closed by close()."""

    def __init__(self, sample_rate: int, stream_factory: Optional[Callable[..., Any]] = None) -> None:
        self.sample_rate = int(sample_rate)
        self._factory = stream_factory or _default_stream_factory
        self._lock = threading.Lock()
        self._buf: deque[np.ndarray] = deque()
        self._pos = 0
        self._finished = False
        self._cut = False
        self._done = threading.Event()
        self._stream: Any = None
        self._ratio = 1.0                       # resampling when the device refuses the voice's rate
        self.first_audio_at: Optional[float] = None
        self.samples_written = 0
        self.samples_played = 0                 # handed to the device so far (the device pulls them)

    @property
    def cut_requested(self) -> bool:
        return self._cut

    def queued_chunks(self) -> int:
        """Chunks written but not yet fully handed to the device (the one playing counts)."""
        with self._lock:
            return len(self._buf)

    def write(self, pcm: np.ndarray) -> None:
        pcm = np.asarray(pcm, dtype=np.int16).reshape(-1)
        if self._stream is None:
            self._open()
        if self._ratio != 1.0 and pcm.size:
            n = max(1, int(round(pcm.size * self._ratio)))
            pcm = np.interp(np.linspace(0, pcm.size - 1, n), np.arange(pcm.size), pcm).astype(np.int16)
        with self._lock:
            if self._cut:
                return
            self._buf.append(pcm)
            self.samples_written += pcm.size
            self._done.clear()

    def _open(self) -> None:
        try:
            self._stream = self._factory(self.sample_rate, self._callback)
        except Exception as first:
            rate = _device_default_rate()
            if not rate or int(rate) == self.sample_rate:
                raise
            log.info("audio device refused %d Hz (%s); resampling to %d Hz", self.sample_rate, first, rate)
            self._ratio = float(rate) / self.sample_rate
            self._stream = self._factory(int(rate), self._callback)
        self._stream.start()

    def device_lost(self) -> bool:
        """True when the output stream stopped by itself while audio was still due (headphones unplugged, device
        reset): PortAudio ends the stream and the callback is never called again. A stream without an `active`
        flag (a test fake) is never reported lost."""
        st = self._stream
        if st is None or self._cut:
            return False
        try:
            return getattr(st, "active", True) is False
        except Exception:
            return True

    def finish(self) -> None:
        """No more audio is coming: wait() returns True once the buffer has been played out."""
        with self._lock:
            self._finished = True
            if not self._buf:
                self._done.set()

    def wait(self, timeout: float) -> bool:
        return self._done.wait(timeout)

    def cut(self) -> None:
        """Thread-safe: drop everything; the next audio block the device asks for is silence."""
        with self._lock:
            self._cut = True
            self._buf.clear()
            self._pos = 0
            self._done.set()

    def close(self) -> None:
        st, self._stream = self._stream, None
        if st is None:
            return
        try:
            if self._cut:
                st.abort()                       # drop what the device still has queued
            else:
                st.stop()                        # let the last block play out
        except Exception:
            log.debug("audio stream stop failed", exc_info=True)
        try:
            st.close()
        except Exception:
            pass

    def _callback(self, outdata: Any, frames: int, time_info: Any = None, status: Any = None) -> None:
        out = outdata[:, 0] if getattr(outdata, "ndim", 1) == 2 else outdata
        n = 0
        with self._lock:
            if not self._cut:
                while n < frames and self._buf:
                    head = self._buf[0]
                    take = min(frames - n, head.size - self._pos)
                    out[n:n + take] = head[self._pos:self._pos + take]
                    n += take
                    self._pos += take
                    if self._pos >= head.size:
                        self._buf.popleft()
                        self._pos = 0
                self.samples_played += n
                if n and self.first_audio_at is None:
                    self.first_audio_at = time.monotonic()
            out[n:] = 0
            if self._cut or (self._finished and not self._buf):
                self._done.set()


def _default_stream_factory(sample_rate: int, callback: Callable[..., None]) -> Any:
    import sounddevice as sd

    return sd.OutputStream(samplerate=sample_rate, channels=1, dtype="int16", callback=callback, latency="low")


def _device_default_rate() -> Optional[float]:
    try:
        import sounddevice as sd

        return float(sd.query_devices(kind="output")["default_samplerate"])
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------- piper voice

class PiperVoice:
    """A Piper voice: synthesize(sentence) -> int16 mono at sample_rate. Built lazily by the TTS thread."""

    def __init__(self, model_path: Path, length_scale: Optional[float] = None, threads: int = 4) -> None:
        import json

        import onnxruntime as ort
        from piper import PiperVoice as _Voice
        from piper.config import PiperConfig, SynthesisConfig

        with open(f"{model_path}.json", "r", encoding="utf-8") as f:
            cfg = PiperConfig.from_dict(json.load(f))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False          # lower resident memory between replies
        self._voice = _Voice(config=cfg, session=ort.InferenceSession(str(model_path), sess_options=opts,
                                                                      providers=["CPUExecutionProvider"]))
        self._syn = SynthesisConfig(length_scale=length_scale)
        self.sample_rate = int(cfg.sample_rate)
        self.name = Path(model_path).stem

    def synthesize(self, text: str) -> np.ndarray:
        parts = [c.audio_int16_array for c in self._voice.synthesize(text, self._syn)]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)

    def close(self) -> None:
        self._voice = None


class KokoroVoice:
    """A Kokoro voice (kokoro-onnx, Apache-2.0): synthesize(sentence) -> int16 mono at 24 kHz. Built lazily by the
    TTS thread from data/models/kokoro/ (the int8 model: ~0.8x real time on a 6-core laptop CPU, +205 MB; the
    full-precision one is barely faster and needs +430 MB)."""

    def __init__(self, model_path: Path, voice: str = "af_heart", speed: float = 1.0, threads: int = 4) -> None:
        import onnxruntime as ort
        from kokoro_onnx import SAMPLE_RATE, Kokoro

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False          # lower resident memory between replies
        session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._k = Kokoro.from_session(session, str(Path(model_path).parent / KOKORO_VOICES_FILE))
        if voice not in self._k.get_voices():
            raise ValueError(f"unknown Kokoro voice {voice!r}")
        self._voice, self._speed = voice, float(speed)
        self._lang = "en-gb" if voice[:1] == "b" else "en-us"   # replies are English, whatever the voice's origin
        self.sample_rate = int(SAMPLE_RATE)
        self.name = voice

    def synthesize(self, text: str) -> np.ndarray:
        audio, _ = self._k.create(text, voice=self._voice, speed=self._speed, lang=self._lang)
        return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)

    def close(self) -> None:
        self._k = None


def kokoro_files(models_dir: Optional[Path] = None) -> tuple[Path, Path]:
    """(model, voices) under data/models/kokoro/."""
    d = models_dir or _root() / "data" / "models" / "kokoro"
    return d / KOKORO_MODEL_FILE, d / KOKORO_VOICES_FILE


def piper_voice_path(name: str, voices_dir: Optional[Path] = None) -> Path:
    """`tts.piper_voice` -> the .onnx file: a bare voice name lives in data/models/piper/."""
    p = Path(str(name).strip())
    if p.suffix.lower() == ".onnx" or p.is_absolute() or len(p.parts) > 1:
        if not p.is_absolute():
            p = _root() / p
        return p
    return (voices_dir or _root() / "data" / "models" / "piper") / f"{p.name}.onnx"


def _root() -> Path:
    try:
        import config

        return config.ROOT
    except Exception:
        return Path(__file__).resolve().parent


def _rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------------------------- the speaker

class _Speaker:
    """All the state of the TTS subsystem. One module-level instance; tests build their own."""

    def __init__(self, engine_factory: Optional[Callable[[], Any]] = None, *, backend: str = "sapi",
                 piper_path: Optional[Path] = None, piper_factory: Optional[Callable[[Path], Any]] = None,
                 player_factory: Optional[Callable[[int], Any]] = None,
                 unload_after_s: float = DEFAULT_UNLOAD_AFTER_S) -> None:
        self._engine_factory = engine_factory or _default_engine_factory
        self._custom_engine = engine_factory is not None
        self._backend = backend
        self._piper_path = piper_path
        self._piper_factory = piper_factory or (lambda p: PiperVoice(p))
        self._player_factory = player_factory or (lambda sr: AudioPlayer(sr))
        self._unload_after_s = float(unload_after_s)
        self._q: "queue.Queue[tuple[int, str, float]]" = queue.Queue()
        self._lock = threading.Lock()
        self._gen = 0                                  # bumped by stop_speaking(); stale items are dropped
        self._shutdown = threading.Event()
        self._ready = threading.Event()                # engine chosen / created (or failed)
        self._thread: Optional[threading.Thread] = None
        self._bridge: Any = None
        self._ok = False
        self._quiet = False
        self._last_text = ""
        self._last_at = 0.0
        self._pending = 0                              # queued or being spoken (guarded by _lock)
        self._idle_timer: Optional[threading.Timer] = None
        self.thread_ident: Optional[int] = None
        self._kokoro_factory: Optional[Callable[[Path], Any]] = None   # set by configure() for backend "kokoro"
        self._kokoro_files: Optional[tuple[Path, Path]] = None
        self._neural = "piper"                         # which neural voice the _piper slot holds: piper | kokoro
        self._first_chars = 0                          # shorten_first() limit for the neural voice (0 = off)
        self._preload = False                          # tts.preload: load the neural voice at start
        # owner-thread state
        self._use_piper = False
        self._piper: Any = None                        # the loaded voice (None = not loaded)
        self._piper_last_used = 0.0
        self._unload_requested = False
        self._device_failures = 0                      # audio-device failures in a row (reset by a reply that plays)
        self._neural_retry_at = 0.0                    # monotonic time before which replies go straight to SAPI
        self._health_last: Optional[tuple[bool, str]] = None
        self._player: Any = None                       # the AudioPlayer currently playing (cut from any thread)
        self._sapi: Any = None
        self._finished: Optional[threading.Event] = None
        self._started_at: Optional[float] = None
        self._last_latency: dict[str, Any] = {}
        self.piper_loads = 0

    # ------------------------------------------------------------ configuration

    def configure(self, cfg: Optional[dict]) -> None:
        """Apply config `tts:` (backend, piper_voice, rate_wpm, unload_after_s, length_scale). Before start()."""
        t = dict((cfg or {}).get("tts") or {})
        self._backend = str(t.get("backend") or DEFAULT_BACKEND).strip().lower()
        rate = float(t.get("rate_wpm") or DEFAULT_RATE_WPM)
        self._unload_after_s = float(t.get("unload_after_s", DEFAULT_UNLOAD_AFTER_S))
        self._preload = t.get("preload", False) is True
        self._piper_path = piper_voice_path(str(t.get("piper_voice") or DEFAULT_PIPER_VOICE))
        ls = t.get("length_scale")
        length_scale = float(ls) if ls else min(1.6, max(0.6, DEFAULT_RATE_WPM / max(rate, 60.0)))
        self._piper_factory = lambda p: PiperVoice(p, length_scale)
        if self._backend == "kokoro":
            voice = str(t.get("kokoro_voice") or DEFAULT_KOKORO_VOICE).strip()
            speed = min(1.5, max(0.6, float(t.get("kokoro_speed") or 1.0)))
            self._kokoro_files = kokoro_files()
            self._kokoro_factory = lambda p: KokoroVoice(p, voice, speed)
        if not self._custom_engine:
            self._engine_factory = partial(_default_engine_factory, int(rate))

    @property
    def backend(self) -> str:
        """The backend in use right now: "kokoro", "piper", "sapi" or "none"."""
        if self._use_piper:
            return self._neural
        return "sapi" if self._ok else "none"

    def _choose_neural(self) -> None:
        """Owner thread, at start: kokoro (if chosen and its files are there), else piper, else nothing (SAPI)."""
        if self._backend == "kokoro":
            files = self._kokoro_files
            if files is not None and self._kokoro_factory is not None and all(f.is_file() for f in files):
                self._piper_path, self._piper_factory = files[0], self._kokoro_factory
                self._neural, self._first_chars = "kokoro", KOKORO_FIRST_CHARS
                self._use_piper = self._ok = True
                log.info("text to speech: kokoro voice (%s)", "loading now" if self._preload else "loads on the first reply")
                return
            log.warning("kokoro model not found in data/models/kokoro; trying the piper voice")
        if self._backend in ("piper", "kokoro"):
            p = self._piper_path
            if p is not None and p.is_file() and Path(f"{p}.json").is_file():
                self._use_piper = self._ok = True
                log.info("text to speech: piper voice %s (loads on the first reply)", p.stem)
            else:
                name = p.name if p is not None else "(none)"
                log.warning("piper voice %s not found in data/models/piper; using the Windows voice (SAPI). "
                            "Get it with scripts/get_voices.py", name)

    # ------------------------------------------------------------ public (any thread)

    def start(self, bridge: Any) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._bridge = bridge
        self._shutdown.clear()
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="zynx-tts", daemon=True)
        self._thread.start()
        try:
            bridge.say.connect(self.speak)
        except Exception:
            log.exception("could not connect bridge.say to tts.speak")

    def speak(self, text: str) -> None:
        t0 = time.monotonic()
        if self._quiet or self._thread is None or not self._thread.is_alive():
            self._owe_idle()
            return
        clean = speakable(text)
        if not clean:
            self._owe_idle()
            return
        with self._lock:
            dup = clean == self._last_text and t0 - self._last_at < DEDUPE_S
            if not dup:
                self._last_text, self._last_at = clean, t0
                self._q.put((self._gen, clean, t0))
                self._pending += 1
        if dup:                                         # core + reply fn both emitted the same line
            self._owe_idle()

    def stop_speaking(self) -> None:
        with self._lock:
            self._gen += 1
            self._pending = max(0, self._pending - self._drain())
            self._last_text = ""
        player = self._player
        if player is not None:
            player.cut()                                # silent within one audio block, whatever the owner is doing

    def unload_voice(self) -> None:
        """Ask the owner thread to free the piper voice (it reloads on the next reply)."""
        self._unload_requested = True

    def last_latency(self) -> dict[str, Any]:
        return dict(self._last_latency)

    def _owe_idle(self) -> None:
        """Something was asked to be spoken but nothing will be (quiet mode, duplicate, no engine). The core
        has probably just set the mascot to "speaking" and waits for our "idle", so send it shortly, unless
        real speech is still pending (that will send its own)."""
        with self._lock:
            if self._idle_timer is not None:
                return
            t = threading.Timer(IDLE_AFTER_DROP_S, self._idle_check)
            t.daemon = True
            self._idle_timer = t
        t.start()

    def _idle_check(self) -> None:
        with self._lock:
            self._idle_timer = None
            busy = self._pending > 0
        if not busy and not self._shutdown.is_set():
            self._emit_state("idle")

    def set_quiet(self, quiet: bool) -> None:
        """Fullscreen apps: replies become toasts, so nothing is spoken. Cuts current speech."""
        self._quiet = bool(quiet)
        if quiet:
            self.stop_speaking()

    def shutdown(self) -> None:
        self._shutdown.set()
        self.stop_speaking()
        self._q.put((-1, "", 0.0))                      # wake the thread
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=3.0)
        self._thread = None
        try:
            if self._bridge is not None:
                self._bridge.say.disconnect(self.speak)
        except Exception:
            pass

    def wait_ready(self, timeout: float = 5.0) -> bool:
        return self._ready.wait(timeout) and self._ok

    # ------------------------------------------------------------ owner thread

    def _drain(self) -> int:
        """Drop everything queued (caller holds the lock). Returns how many real utterances were dropped."""
        n = 0
        try:
            while True:
                item = self._q.get_nowait()
                if item[0] >= 0:                         # the shutdown wake-up sentinel is not an utterance
                    n += 1
        except queue.Empty:
            pass
        return n

    def _done_one(self) -> bool:
        """The worker finished with one dequeued utterance. True if nothing else is pending."""
        with self._lock:
            self._pending = max(0, self._pending - 1)
            return self._pending == 0

    def _emit_state(self, state: str) -> None:
        try:
            if self._bridge is not None:
                self._bridge.state_changed.emit(state)
        except Exception:
            log.exception("state emit failed")

    def _run(self) -> None:
        self.thread_ident = threading.get_ident()
        com_inited = _com_init()
        try:
            try:
                self._choose_neural()
                if not self._use_piper and not self._ensure_sapi():
                    return
            finally:
                self._ready.set()
            self._loop()
        finally:
            self._unload_piper("shutdown")
            try:
                if self._sapi is not None:
                    self._sapi.endLoop()
            except Exception:
                pass
            if com_inited:
                _com_uninit()

    def _ensure_sapi(self) -> bool:
        """Create the pyttsx3 engine on this thread (once). False if it cannot start."""
        if self._sapi is not None:
            return True
        try:
            engine = self._engine_factory()
            finished = threading.Event()
            engine.connect("started-utterance", lambda name=None: self._mark_started())
            engine.connect("finished-utterance", lambda name=None, completed=True: finished.set())
            engine.startLoop(False)
        except Exception:
            log.exception("text to speech is unavailable (pyttsx3 failed to start); replies stay silent")
            return False
        self._sapi, self._finished, self._ok = engine, finished, True
        return True

    def _mark_started(self) -> None:
        if self._started_at is None:
            self._started_at = time.monotonic()

    def _loop(self) -> None:
        announced = False                                # we emitted "speaking" and owe an "idle"
        if self._preload and self._use_piper:
            self._preload_neural()
        while not self._shutdown.is_set():
            try:
                gen, text, t0 = self._q.get(timeout=0.25)
            except queue.Empty:
                if announced:
                    announced = False
                    self._emit_state("idle")
                self._maybe_unload()
                continue
            if gen < 0:
                continue                                 # shutdown wake-up sentinel
            if gen != self._gen or not text or self._shutdown.is_set():
                self._done_one()                         # stale (stopped before we got to it)
                continue
            if not announced:
                announced = True
                self._emit_state("speaking")
            outcome = self._speak_one(gen, text, t0)
            drained = self._done_one()
            if outcome == "stopped":
                announced = False                        # interrupted: whoever interrupted owns the state
            elif drained and announced:
                announced = False
                self._emit_state("idle")

    def _speak_one(self, gen: int, text: str, t0: float) -> str:
        """Speak one utterance on the owner thread. Returns "done", "stopped" or "error"."""
        if gen != self._gen:
            return "stopped"                             # stopped between dequeue and say
        if self._use_piper and time.monotonic() >= self._neural_retry_at:
            try:
                outcome = self._speak_piper(gen, text, t0)
                if outcome == "done":
                    self._device_failures = 0
                    self._report_backend(self._neural)
                return outcome
            except _PiperFailed as exc:
                if exc.device:
                    self._device_failed(exc.cause)       # this reply only: the next one tries the neural voice again
                else:
                    self._piper_failed(exc.cause)        # the model itself is broken: SAPI for the rest of the run
                if gen != self._gen:
                    return "stopped"
                text = exc.remaining if exc.device else (exc.remaining or text)
                if not text:
                    return "error"                       # the device died after the last sentence had been played
        if not self._ensure_sapi():                      # also after a failed preload: SAPI may not exist yet
            return "error"
        outcome = self._speak_sapi(gen, text, t0)
        if outcome == "done":
            self._report_backend("sapi", "audio device error" if self._use_piper else "")
        return outcome

    # piper ----------------------------------------------------------------------------------------
    def _load_neural(self, text: str) -> float:
        """Load the neural voice into the _piper slot (owner thread). Returns the load time in ms."""
        t_load = time.monotonic()
        rss0 = _rss_mb()
        try:
            self._piper = self._piper_factory(self._piper_path)
        except Exception as exc:
            raise _PiperFailed(exc, text) from exc
        self.piper_loads += 1
        load_ms = (time.monotonic() - t_load) * 1000
        log.info("%s voice %s loaded in %.0f ms (+%.0f MB)", self._neural, getattr(self._piper, "name", "?"),
                 load_ms, _rss_mb() - rss0)
        return load_ms

    def _preload_neural(self) -> None:
        """`tts.preload`: load (and warm up) the voice at start, so the first reply does not wait for it. It still
        unloads after tts.unload_after_s idle like any loaded voice."""
        try:
            self._load_neural("")
            self._piper.synthesize("Hi.")              # first-run costs (phonemizer, graph) paid now, unheard
        except _PiperFailed as exc:
            self._piper_failed(exc.cause)
        except Exception as exc:
            self._piper_failed(exc)
        self._piper_last_used = time.monotonic()

    def _speak_piper(self, gen: int, text: str, t0: float) -> str:
        load_ms = 0.0
        if self._piper is None:
            load_ms = self._load_neural(text)
        voice = self._piper
        sentences = shorten_first(split_sentences(text) or [text], self._first_chars)
        player = self._player_factory(int(voice.sample_rate))
        self._player = player
        synth_ms: list[float] = []
        played = 0
        ends: list[int] = []                             # samples written after each sentence (to find what was heard)
        outcome = "done"

        def raise_if_device_lost() -> None:
            """Unplugged mid-reply: the stream ended and nothing will ever play the queued audio. SAPI is handed the
            sentences that were not heard yet (written after the last played sample, or not written at all)."""
            if not player.device_lost():
                return
            heard = player.samples_played
            unheard = [s for s, e in zip(sentences, ends) if e > heard] + sentences[len(ends):]
            player.cut()
            raise _PiperFailed(OSError("audio output stopped"), " ".join(unheard), device=True)

        try:
            for s in sentences:
                while player.queued_chunks() > 1:        # stay one sentence ahead of what is playing
                    if gen != self._gen or self._shutdown.is_set():
                        break
                    raise_if_device_lost()
                    time.sleep(POLL_S)
                if gen != self._gen or self._shutdown.is_set():
                    player.cut()
                    return (outcome := "stopped")
                ts = time.monotonic()
                try:
                    pcm = voice.synthesize(s)
                except Exception as exc:
                    raise _PiperFailed(exc, " ".join(sentences[played:])) from exc
                synth_ms.append((time.monotonic() - ts) * 1000)
                if gen != self._gen or self._shutdown.is_set():
                    player.cut()
                    return (outcome := "stopped")
                try:
                    player.write(pcm)
                except Exception as exc:                 # opening or writing to the audio device failed
                    player.cut()
                    raise _PiperFailed(exc, " ".join(sentences[played:]), device=True) from exc
                played += 1
                ends.append(player.samples_written)
            player.finish()
            audio_s = player.samples_written / max(1, player.sample_rate)
            deadline = time.monotonic() + audio_s / max(getattr(player, "_ratio", 1.0), 1e-3) + 3.0
            while not player.wait(POLL_S):
                if gen != self._gen or self._shutdown.is_set():
                    player.cut()
                    return (outcome := "stopped")
                raise_if_device_lost()
                if time.monotonic() > deadline:
                    log.warning("tts audio did not finish in time; cutting it")
                    player.cut()
                    return (outcome := "error")
            return outcome
        except _PiperFailed as failed:
            if failed.device:
                outcome = "error"                        # nothing more can be played; do not wait for it
            raise
        finally:
            if outcome == "done" and not player.cut_requested:
                self._play_out(player, gen)              # e.g. before SAPI continues a failed reply
            self._player = None
            try:
                player.close()
            except Exception:
                log.debug("player close failed", exc_info=True)
            self._piper_last_used = time.monotonic()
            self._record_latency(self._neural, t0, player.first_audio_at, synth_ms, load_ms, len(sentences),
                                 player.samples_written / max(1, player.sample_rate), outcome)

    def _play_out(self, player: Any, gen: int) -> None:
        """Let audio that is already queued finish (bounded), unless a stop arrives."""
        player.finish()
        end = time.monotonic() + player.samples_written / max(1, player.sample_rate) + 1.0
        while not player.wait(POLL_S) and time.monotonic() < end:
            if gen != self._gen or self._shutdown.is_set():
                player.cut()
                return

    def _piper_failed(self, exc: BaseException) -> None:
        log.warning("%s text to speech failed (%s: %s); using the Windows voice (SAPI) from now on",
                    self._neural, type(exc).__name__, exc)
        self._use_piper = False
        self._unload_piper("failure")
        self._report_backend("sapi")

    def _device_failed(self, exc: BaseException) -> None:
        """The audio device failed (not the model): SAPI speaks this reply, the neural voice keeps its place and is
        tried again on the next one, after a pause that grows while the device keeps failing."""
        self._device_failures += 1
        pause = DEVICE_RETRY_S[min(self._device_failures, len(DEVICE_RETRY_S)) - 1]
        self._neural_retry_at = time.monotonic() + pause
        log.warning("%s audio device failed (%s: %s); this reply uses the Windows voice (SAPI)%s", self._neural,
                    type(exc).__name__, exc,
                    f", the {self._neural} voice is tried again in {pause:.0f}s" if pause else
                    f", the next reply tries the {self._neural} voice again")
        self._report_backend("sapi", "audio device error")

    def _report_backend(self, used: str, why: str = "") -> None:
        """Health: ok while the configured voice is the one speaking, failed (a fallback) while another one is. Told
        to the registry only when it changes."""
        wanted = self._backend if self._backend in ("kokoro", "piper", "sapi") else "sapi"
        ok = used == wanted
        detail = used if ok else f"using {used} instead of {wanted}" + (f" ({why})" if why else "")
        if self._health_last == (ok, detail):
            return
        self._health_last = (ok, detail)
        _health("tts", ok, detail)

    def _unload_piper(self, why: str) -> None:
        if self._piper is None:
            return
        try:
            self._piper.close()
        except Exception:
            pass
        self._piper = None
        gc.collect()
        if why == "idle":
            log.info("%s voice unloaded after %.0fs idle", self._neural, time.monotonic() - self._piper_last_used)

    def _maybe_unload(self) -> None:
        if self._piper is None:
            self._unload_requested = False
            return
        if self._unload_requested or time.monotonic() - self._piper_last_used >= self._unload_after_s:
            self._unload_requested = False
            self._unload_piper("idle")

    # sapi -----------------------------------------------------------------------------------------
    def _speak_sapi(self, gen: int, text: str, t0: float) -> str:
        engine, finished = self._sapi, self._finished
        assert engine is not None and finished is not None
        finished.clear()
        self._started_at = None
        t_say = time.monotonic()
        try:
            engine.say(text)
        except Exception:
            log.exception("tts say failed")
            return "error"
        outcome = "done"
        deadline = time.monotonic() + max(FINISH_TIMEOUT_MIN_S, len(text) * 0.15 + 8.0)
        try:
            while not finished.is_set() and not self._shutdown.is_set():
                if gen != self._gen:                     # stop_speaking() was called after this was queued
                    self._do_stop(engine, finished)
                    return (outcome := "stopped")
                try:
                    engine.iterate()                     # pumps COM events -> finished-utterance
                except Exception:
                    log.exception("tts iterate failed")
                    return (outcome := "error")
                if time.monotonic() > deadline:
                    log.warning("tts utterance did not finish in time; cutting it")
                    self._do_stop(engine, finished)
                    return (outcome := "error")
                time.sleep(0.03)
            return outcome
        finally:
            first = self._started_at if self._started_at is not None else t_say
            self._record_latency("sapi", t0, first, [], 0.0, 1, 0.0, outcome)

    def _do_stop(self, engine: Any, finished: threading.Event) -> None:
        """Cut the current utterance (owner thread only)."""
        try:
            finished.clear()
            engine.stop()
            end = time.monotonic() + 0.6
            while not finished.is_set() and time.monotonic() < end:
                engine.iterate()
                time.sleep(0.02)
        except Exception:
            log.exception("tts stop failed")

    # latency --------------------------------------------------------------------------------------
    def _record_latency(self, backend: str, t0: float, first_at: Optional[float], synth_ms: list[float],
                        load_ms: float, sentences: int, audio_s: float, outcome: str) -> None:
        first_ms = (first_at - t0) * 1000 if first_at is not None else None
        rec = {"backend": backend, "first_audio_ms": None if first_ms is None else round(first_ms, 1),
               "load_ms": round(load_ms, 1), "first_synth_ms": round(synth_ms[0], 1) if synth_ms else None,
               "synth_ms": round(sum(synth_ms), 1), "sentences": sentences, "audio_s": round(audio_s, 2),
               "outcome": outcome}
        self._last_latency = rec
        if backend in ("piper", "kokoro"):
            log.info("tts %s: first audio %s ms after speak() (load %.0f ms, first sentence synth %s ms), "
                     "%d sentence(s), synth %.0f ms for %.1f s of audio, %s", backend,
                     "-" if first_ms is None else f"{first_ms:.0f}", load_ms,
                     "-" if not synth_ms else f"{synth_ms[0]:.0f}", sentences, sum(synth_ms), audio_s, outcome)
        else:
            log.info("tts sapi: first audio %s ms after speak(), %s", "-" if first_ms is None else f"{first_ms:.0f}",
                     outcome)


class _PiperFailed(Exception):
    """The neural voice failed on this reply. `device` = the audio device did (retry the voice next reply), not the
    model (SAPI for good). `remaining` is the text still to be spoken by the fallback."""

    def __init__(self, cause: BaseException, remaining: str, device: bool = False) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.remaining = remaining
        self.device = device


def _default_engine_factory(rate: int = 190) -> Any:
    import pyttsx3

    engine = pyttsx3.init()
    try:
        engine.setProperty("rate", rate)
    except Exception:
        pass
    return engine


def _com_init() -> bool:
    try:
        import pythoncom

        pythoncom.CoInitialize()
        return True
    except Exception:
        return False


def _com_uninit() -> None:
    try:
        import pythoncom

        pythoncom.CoUninitialize()
    except Exception:
        pass


# ---------------------------------------------------------------- module API (contract)

_speaker = _Speaker()


def _load_cfg() -> dict:
    try:
        import config

        return config.load_config()
    except Exception:
        log.debug("config unavailable; tts uses its defaults", exc_info=True)
        return {}


def start(bridge: Any) -> None:
    if _speaker._thread is None or not _speaker._thread.is_alive():
        _speaker.configure(_load_cfg())
    _speaker.start(bridge)


def speak(text: str) -> None:
    _speaker.speak(text)


def stop_speaking() -> None:
    _speaker.stop_speaking()


def set_quiet(quiet: bool) -> None:
    _speaker.set_quiet(quiet)


def shutdown() -> None:
    _speaker.shutdown()


def unload_voice() -> None:
    _speaker.unload_voice()


def last_latency() -> dict[str, Any]:
    return _speaker.last_latency()


def backend() -> str:
    return _speaker.backend
