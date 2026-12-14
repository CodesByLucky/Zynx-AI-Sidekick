"""Voice: wake word -> VAD endpointing -> speech to text -> Task.

    start(bridge, cfg)            spawn the voice thread (returns immediately, fails soft)
    set_muted(bool)               pause / resume the wake word (mic stream is closed while muted)
    shutdown()                    stop the thread, unload the STT model
    transcribe_file(path) -> str  faster-whisper on a file (Telegram voice notes), same model as live STT
    unload_stt()                  free the Whisper model now (resource guard)

Pipeline (all on the voice thread, never on Qt or asyncio):
  sounddevice.InputStream (16 kHz mono int16, 1,280-sample = 80 ms frames)
    -> openWakeWord (ONNX). The custom "hey zynx" model is `voice.wakeword_model` (a path relative to the
       project root, default assets/wakeword/<voice.wakeword>.onnx); a missing or broken file falls back to
       the pretrained "hey_jarvis" with one log line. `voice.also_accept_hey_jarvis` loads both (more CPU).
       WakeGate: voice.patience frames in a row with score >= voice.threshold
    -> tts.stop_speaking(), state "listening", chime
    -> record until Silero VAD (onnxruntime directly, NO torch) sees voice.silence_ms of silence
       or voice.max_command_s
    -> state "thinking", faster-whisper (lazy, int8, CPU) -> bus.submit_task(Task(text, "voice"))

Audio is only ever held in memory and is zeroed right after transcription: no recording or temp
audio file is written anywhere. Everything fails soft: no microphone or no model means one log
line and the rest of Zynx keeps running.
"""
from __future__ import annotations

import gc
import json
import logging
import math
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence, Union

import numpy as np

import bus

log = logging.getLogger("zynx.voice")


def _health(component: str, ok: bool, detail: str = "") -> None:
    """Tell the health registry (/status, tray tooltip) how a component is. Best effort: never raises."""
    try:
        import health

        health.report(component, ok, detail)
    except Exception:
        pass


SAMPLE_RATE = 16000
FRAME = 1280            # 80 ms, what openWakeWord wants
FRAME_S = FRAME / SAMPLE_RATE
VAD_CHUNK = 480         # 30 ms, what Silero VAD is fed
VAD_CHUNK_MS = 30.0
LOW_BATTERY_PCT = 20
BATTERY_CHECK_S = 30.0
WAKE_COOLDOWN_S = 1.0
CHIME_SKIP_FRAMES = 2   # drop the first 160 ms after the wake word so the chime is not recorded
SPOKEN_MAX_CHARS = 300  # replies longer than this are chat-only (matches main.py's MAX_SPOKEN_CHARS)

# Self-healing (review M4). The voice thread reads the mic with a blocking call, so a watchdog on its own thread
# watches how old the last frame is. It sleeps until the moment a stall could be due (about every 5 s while all is
# well, once per 30 s while there is nothing to watch), so it costs nothing.
MIC_STALL_S = 5.0          # no frame this long while listening: the stream is dead, abort it so the thread reopens
MIC_RESTART_S = 9.0        # still nothing after that: the thread is stuck inside the driver, replace it
FRAME_ERROR_WINDOW_S = 60.0
FRAME_ERROR_LIMIT = 5      # this many loop errors inside the window: close the stream and open a fresh one
ERROR_TOAST_EVERY_S = 600.0

FALLBACK_WAKEWORD = "hey_jarvis"   # openWakeWord's pretrained model: used when the custom model is missing/broken
FALLBACK_THRESHOLD = 0.5
WAKEWORD_DIR = "assets/wakeword"   # relative to config.ROOT
# Shortest gap between two wakes in VoiceEngine: the chime frames, a command needs >= 90 ms of speech and then
# silence_ms (650 ms default) of silence, then WAKE_COOLDOWN_S. Offline evaluation (count_wakes) uses it.
MIN_WAKE_GAP_FRAMES = math.ceil((CHIME_SKIP_FRAMES * FRAME_S + 0.09 + 0.65 + WAKE_COOLDOWN_S) / FRAME_S)

# Whisper invents these on near-silence; they are never real commands.
_HALLUCINATIONS = {
    "you", "thank you", "thanks", "thanks for watching", "thank you for watching", "bye", "bye bye",
    "the", "uh", "um", "hmm", "mm", "mhm", "huh", "oh", "ah", "blank audio", "music", "silence",
}
_NOISE_MARKERS = re.compile(r"[\[\(\*][^\]\)\*]{0,40}[\]\)\*]")
# A transcript may start with the wake phrase: "hey zynx" (custom model) or "hey jarvis" (the pretrained
# fallback). Whisper writes "zynx" as it sounds ("Zinks", "Zinx", "Zincs", "Jinx", "Sinks"...): after a "hey"
# those spellings are stripped too; on their own only the unambiguous ones are.
_ZYNX_HEARD = r"(?:zynx|zynks|zinks|zinx|zincs|zinc|zink|jinx|jinks|sinks|syncs|zings|zeenks)"
_WAKE_PREFIX = re.compile(
    r"^\s*(?:(?:(?:hey|hi|hello|ok|okay|hay)[\s,.]+)" + _ZYNX_HEARD + r"|(?:(?:hey|hi|hello|ok|okay)[\s,]+)?"
    r"(?:jarvis|zynx|zynks|zinks|zinx))\b['’]?s?[\s,.:;!?-]*", re.IGNORECASE)


# ---------------------------------------------------------------- transcript cleanup

def clean_transcript(text: str) -> str:
    """Strip noise markers and the wake phrase; return "" for empty or garbage transcripts."""
    t = _NOISE_MARKERS.sub(" ", text or "")
    t = _WAKE_PREFIX.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    letters = re.sub(r"[^A-Za-z0-9]", "", t)
    if len(letters) < 2:
        return ""
    if re.sub(r"[^a-z ]", "", t.lower()).strip() in _HALLUCINATIONS:
        return ""
    return t


# ---------------------------------------------------------------- VAD

def _silero_path() -> Optional[Path]:
    cands = []
    try:
        import config

        cands.append(config.DATA_DIR / "models" / "silero_vad.onnx")
    except Exception:
        pass
    try:
        import openwakeword

        cands.append(Path(openwakeword.__file__).resolve().parent / "resources" / "models" / "silero_vad.onnx")
    except Exception:
        pass
    for p in cands:
        if p.exists():
            return p
    return None


class SileroVad:
    """Silero VAD ONNX run with onnxruntime directly (the silero-vad pip package pulls PyTorch).

    Uses the v3/v4-style model shipped with openWakeWord: inputs input/sr/h/c, 30 ms (480 sample)
    chunks at 16 kHz. Returns a speech probability per chunk."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        import onnxruntime as ort

        path = model_path or _silero_path()
        if path is None:
            raise FileNotFoundError("silero_vad.onnx not found")
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        names = {i.name for i in self._sess.get_inputs()}
        if not {"input", "sr", "h", "c"} <= names:
            raise ValueError(f"unsupported Silero VAD model inputs: {sorted(names)}")
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def prob(self, chunk: np.ndarray) -> float:
        x = (np.asarray(chunk, dtype=np.float32) / 32768.0)[None, :]
        out, self._h, self._c = self._sess.run(None, {"input": x, "h": self._h, "c": self._c, "sr": self._sr})
        return float(out[0][0])


class RmsVad:
    """Fallback endpointing when Silero cannot load: a loudness threshold over a slow noise floor."""

    def __init__(self, min_rms: float = 350.0) -> None:
        self._min = min_rms
        self.reset()

    def reset(self) -> None:
        self._noise: Optional[float] = None

    def prob(self, chunk: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(np.asarray(chunk, dtype=np.float32)))))
        if self._noise is None:
            self._noise = min(rms, self._min)
        thr = max(self._min, 2.5 * self._noise)
        if rms < thr:
            self._noise = 0.95 * self._noise + 0.05 * rms
            return 0.0
        return 1.0


def make_vad() -> Any:
    try:
        return SileroVad()
    except Exception as exc:
        log.warning("Silero VAD unavailable (%s); using a loudness threshold instead", exc)
        return RmsVad()


class Endpointer:
    """End-of-speech logic, independent of any model so it can be tested on synthetic arrays."""

    def __init__(self, silence_ms: float = 650, max_ms: float = 10000, no_speech_ms: float = 4000,
                 start_ms: float = 90, min_speech_ms: float = 150) -> None:
        self.silence_limit = float(silence_ms)
        self.max_ms = float(max_ms)
        self.no_speech_ms = float(no_speech_ms)
        self.start_ms = float(start_ms)
        self.min_speech_ms = float(min_speech_ms)
        self.elapsed = 0.0
        self.speech_ms = 0.0
        self.silence_ms = 0.0
        self._run_ms = 0.0
        self.started = False

    def feed(self, is_speech: bool, chunk_ms: float = VAD_CHUNK_MS) -> Optional[str]:
        """Returns None while recording, else why it ended: "end" | "max" | "no_speech"."""
        self.elapsed += chunk_ms
        if is_speech:
            self._run_ms += chunk_ms
            self.speech_ms += chunk_ms
            if self._run_ms >= self.start_ms:
                self.started = True
            if self.started:
                self.silence_ms = 0.0
        else:
            self._run_ms = 0.0
            if self.started:
                self.silence_ms += chunk_ms
        if self.started and self.silence_ms >= self.silence_limit:
            return "end"
        if self.elapsed >= self.max_ms:
            return "max" if self.started else "no_speech"
        if not self.started and self.elapsed >= self.no_speech_ms:
            return "no_speech"
        return None

    @property
    def has_speech(self) -> bool:
        return self.started and self.speech_ms >= self.min_speech_ms


# ---------------------------------------------------------------- speech to text

MAX_FILE_S = 600        # a voice note longer than this is cut (memory: 10 min = 38 MB as float32)


def decode_audio_file(path: str | Path) -> np.ndarray:
    """Decode any audio file (wav, Telegram ogg/opus, mp3...) to float32 mono 16 kHz.

    faster-whisper's own decode_audio calls av.open(metadata_errors=...), which the installed
    PyAV 19 rejects, so path input never reaches the model that way. We decode here (PyAV first,
    stdlib wave for plain .wav as a fallback) and always hand Whisper an array."""
    p = str(path)
    try:
        import av

        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        parts: list[np.ndarray] = []
        total = 0
        with av.open(p, mode="r") as container:
            for frame in container.decode(audio=0):
                for out in resampler.resample(frame):
                    arr = out.to_ndarray().reshape(-1)
                    parts.append(arr)
                    total += arr.size
                if total > MAX_FILE_S * SAMPLE_RATE:
                    log.warning("audio file longer than %ds; using the first part only", MAX_FILE_S)
                    break
            else:
                for out in resampler.resample(None):
                    parts.append(out.to_ndarray().reshape(-1))
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(parts).astype(np.float32) / 32768.0
    except Exception as exc:
        if not p.lower().endswith(".wav"):
            raise
        log.info("PyAV could not read %s (%s); trying the wave module", Path(p).name, exc)
    import wave

    with wave.open(p, "rb") as w:
        rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if width != 2:
            raise ValueError(f"unsupported wav sample width {width}")
        data = np.frombuffer(w.readframes(min(w.getnframes(), MAX_FILE_S * rate)), dtype=np.int16)
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    x = data.astype(np.float32) / 32768.0
    if rate != SAMPLE_RATE and x.size:
        n = int(x.size * SAMPLE_RATE / rate)
        x = np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)
    return x


class SttEngine:
    """faster-whisper wrapper: loads on first use, unloads after `unload_after_s` idle."""

    def __init__(self, model_name: str = "base.en", unload_after_s: float = 180.0,
                 model_factory: Optional[Callable[[str, int], Any]] = None, language: Optional[str] = "auto",
                 cpu_threads: int = 4) -> None:
        self.model_name = model_name
        self.unload_after_s = float(unload_after_s)
        self._factory = model_factory or _default_whisper_factory
        self._threads = cpu_threads
        self._language = ("en" if model_name.endswith(".en") else None) if language == "auto" else language
        self._lock = threading.RLock()
        self._model: Any = None
        self._last_used = 0.0
        self._timer: Optional[threading.Timer] = None
        self.last_latency_s = 0.0
        self.loads = 0

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _ensure(self) -> Any:
        if self._model is None:
            t0 = time.monotonic()
            self._model = self._factory(self.model_name, self._threads)
            self.loads += 1
            log.info("STT model %s loaded in %.1fs", self.model_name, time.monotonic() - t0)
        return self._model

    def transcribe(self, audio: Any) -> str:
        """`audio` is a float32 16 kHz array or a path to any audio file. Returns raw text."""
        if isinstance(audio, (str, Path)):
            audio = decode_audio_file(audio)             # done outside the lock; can take a moment
        with self._lock:
            self._cancel_timer()
            try:
                model = self._ensure()
                t0 = time.monotonic()
                segments, _info = model.transcribe(
                    audio, language=self._language, beam_size=1, condition_on_previous_text=False,
                    vad_filter=False, without_timestamps=True)
                text = " ".join(str(seg.text).strip() for seg in segments).strip()
                self.last_latency_s = time.monotonic() - t0
                return text
            finally:
                self._last_used = time.monotonic()
                self._arm_timer(self.unload_after_s)

    def unload(self) -> None:
        with self._lock:
            self._cancel_timer()
            if self._model is not None:
                self._model = None
                gc.collect()
                log.info("STT model unloaded")

    # idle timer ---------------------------------------------------------------
    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _arm_timer(self, delay: float) -> None:
        if self._model is None:
            return
        self._timer = threading.Timer(max(0.01, delay), self._maybe_unload)
        self._timer.daemon = True
        self._timer.start()

    def _maybe_unload(self) -> None:
        if not self._lock.acquire(blocking=False):
            return                                   # busy transcribing; it re-arms itself when done
        try:
            idle = time.monotonic() - self._last_used
            if self._model is not None and idle >= self.unload_after_s - 0.05:
                self._model = None
                self._timer = None
                gc.collect()
                log.info("STT model unloaded after %.0fs idle", idle)
            elif self._model is not None:
                self._arm_timer(self.unload_after_s - idle)
        finally:
            self._lock.release()


def _default_whisper_factory(name: str, threads: int) -> Any:
    from faster_whisper import WhisperModel

    kw = dict(device="cpu", compute_type="int8", cpu_threads=threads)
    try:
        return WhisperModel(name, local_files_only=True, **kw)    # cached: no network round trip
    except Exception:
        log.info("STT model %s is not cached yet; downloading it once", name)
        return WhisperModel(name, **kw)


# ---------------------------------------------------------------- microphone + wake model

class MicStream:
    """Thin wrapper over sounddevice.InputStream: read() -> one 1-D int16 frame of 1,280 samples."""

    def __init__(self, device: Any = None) -> None:
        import sounddevice as sd

        self._st = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                                  blocksize=FRAME, device=device)
        self._st.start()

    def read(self) -> np.ndarray:
        data, _overflow = self._st.read(FRAME)
        return np.ascontiguousarray(data[:, 0])

    def close(self) -> None:
        try:
            self._st.stop()
        finally:
            self._st.close()

    def abort(self) -> None:
        """Drop the stream at once, from any thread (the watchdog's way to free a read() that never returns)."""
        self._st.abort()


def _slim_raw_buffer(model: Any) -> None:
    """openWakeWord keeps 10 s of raw audio in a deque and copies ALL of it into a Python list on
    every 80 ms frame (about half of its CPU). Only the last ~1,760 samples are ever read, so cap
    it at 0.5 s. reset() clears the deque in place, so the cap survives resets."""
    try:
        from collections import deque

        pre = model.preprocessor
        pre.raw_data_buffer = deque(pre.raw_data_buffer, maxlen=SAMPLE_RATE // 2)
    except Exception:
        log.debug("could not slim the openWakeWord buffer", exc_info=True)


def _light_import_openwakeword() -> None:
    """Import openwakeword without paying ~60-90 MB for scikit-learn / scipy / joblib.

    The package __init__ pulls in custom_verifier_model, which imports them at module level, but only
    its custom-verifier *training* code uses them (Zynx never does). We hand that one import cheap
    placeholder modules and remove them again straight after, so a later real `import sklearn`
    elsewhere is unaffected. Any problem falls back to the normal import."""
    import sys
    import types

    if "openwakeword" in sys.modules:
        return

    class _Placeholder(types.ModuleType):
        def __getattr__(self, attr: str) -> Any:
            if attr.startswith("__"):
                raise AttributeError(attr)
            return type(attr, (), {})                     # any name: a harmless empty class

    names = ("scipy", "sklearn", "sklearn.linear_model", "sklearn.pipeline", "sklearn.preprocessing")
    stubs = {n: _Placeholder(n) for n in names if n not in sys.modules}
    sys.modules.update(stubs)
    try:
        import openwakeword  # noqa: F401
    except Exception:
        for n in stubs:
            sys.modules.pop(n, None)
        for n in [m for m in sys.modules if m.split(".")[0] == "openwakeword"]:
            sys.modules.pop(n, None)
        log.info("light openwakeword import failed; doing the normal import", exc_info=True)
    finally:
        for n, s in stubs.items():
            if sys.modules.get(n) is s:
                del sys.modules[n]


def _default_model_factory(refs: Union[str, Sequence[str]]) -> Any:
    """openWakeWord Model for one or more wake word models: pretrained names ("hey_jarvis") or .onnx paths.

    A model loaded from a path is scored under its file stem ("hey_zynx.onnx" -> "hey_zynx")."""
    names = [refs] if isinstance(refs, str) else list(refs)
    _light_import_openwakeword()
    from openwakeword.model import Model

    try:
        model = Model(wakeword_models=list(names), inference_framework="onnx")
    except Exception as first:
        pretrained = [n for n in names if not n.lower().endswith(".onnx")]
        if not pretrained:                                # a custom file is broken: nothing to download
            raise
        log.info("wake word model %s not ready (%s); downloading it once", ", ".join(pretrained), first)
        import openwakeword.utils as owu

        owu.download_models(pretrained)
        model = Model(wakeword_models=list(names), inference_framework="onnx")
    _slim_raw_buffer(model)
    return model


def custom_model_path(vcfg: dict) -> Optional[Path]:
    """The custom wake word model file voice.py should load, or None for a pretrained openWakeWord name.

    `voice.wakeword_model` wins (absolute, or relative to the project root); otherwise a file
    assets/wakeword/<voice.wakeword>.onnx is used when the wake word is not a pretrained name."""
    root = _project_root()
    ref = str(vcfg.get("wakeword_model") or "").strip()
    if ref:
        p = Path(ref).expanduser()
        return p if p.is_absolute() else root / p
    name = str(vcfg.get("wakeword") or FALLBACK_WAKEWORD).strip()
    if name in _pretrained_names():
        return None
    return root / WAKEWORD_DIR / f"{Path(name).stem}.onnx"


def model_metadata(path: Path) -> dict:
    """The training sidecar next to a custom model (hey_zynx.onnx -> hey_zynx.json), or {}."""
    try:
        with open(path.with_suffix(".json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        return meta if isinstance(meta, dict) else {}
    except Exception:
        return {}


def _project_root() -> Path:
    try:
        import config

        return config.ROOT
    except Exception:
        return Path(__file__).resolve().parent


def _pretrained_names() -> set[str]:
    # The names openWakeWord 0.6 ships (its MODELS dict); kept literal so this check never imports it.
    return {"alexa", "hey_mycroft", "hey_jarvis", "hey_rhasspy", "timer", "weather"}


class WakeGate:
    """Turns per-frame wake scores into a wake: `patience` frames in a row with score >= `threshold`.

    The same object is used live (VoiceEngine) and offline (count_wakes, scripts/train_wakeword.py,
    scripts/tune_wakeword.py), so measured false-accept rates match what the app does."""

    def __init__(self, threshold: float = 0.5, patience: int = 1) -> None:
        self.threshold = float(threshold)
        self.patience = max(1, int(patience))
        self._run = 0

    def reset(self) -> None:
        self._run = 0

    def feed(self, score: float) -> bool:
        self._run = self._run + 1 if score >= self.threshold else 0
        return self._run >= self.patience


def count_wakes(scores: Iterable[float], threshold: float, patience: int = 1,
                gap_frames: int = MIN_WAKE_GAP_FRAMES) -> list[int]:
    """Frame indices where VoiceEngine would wake on this per-frame score stream.

    After a wake the engine is busy recording and cooling down for at least `gap_frames` frames, so scores
    in that span cannot start another wake."""
    gate = WakeGate(threshold, patience)
    wakes: list[int] = []
    busy_until = -1
    for i, s in enumerate(scores):
        if i <= busy_until:
            continue
        if gate.feed(float(s)):
            wakes.append(i)
            gate.reset()
            busy_until = i + gap_frames
    return wakes


def _default_chime() -> None:
    def beep() -> None:
        try:
            import winsound

            winsound.Beep(988, 55)
            winsound.Beep(1319, 70)
        except Exception:
            pass

    threading.Thread(target=beep, name="zynx-chime", daemon=True).start()


def _default_battery() -> Optional[tuple[float, bool]]:
    try:
        import psutil

        b = psutil.sensors_battery()
        if b is None:
            return None
        return float(b.percent), bool(b.power_plugged)
    except Exception:
        return None


def _default_stop_tts() -> None:
    try:
        import tts

        tts.stop_speaking()
    except Exception:
        log.debug("tts.stop_speaking unavailable", exc_info=True)


def _quiet_abort(stream: Any) -> None:
    """Abort a stream on behalf of the watchdog. It runs on a throwaway thread: a wedged driver can block this call
    as well, and the watchdog must stay free to replace the voice thread."""
    try:
        (getattr(stream, "abort", None) or stream.close)()
    except Exception:
        log.debug("stream abort failed", exc_info=True)


def _quiet_close(stream: Any) -> None:
    try:
        if stream is not None:
            stream.close()
    except Exception:
        log.debug("stream close failed", exc_info=True)


# ---------------------------------------------------------------- the voice engine

class VoiceEngine:
    def __init__(self, bridge: Any, cfg: dict, *, stream_factory: Optional[Callable[[], Any]] = None,
                 model_factory: Optional[Callable[[str], Any]] = None,
                 vad_factory: Optional[Callable[[], Any]] = None, stt: Optional[SttEngine] = None,
                 submit: Optional[Callable[[Any], Any]] = None, chime: Optional[Callable[[], None]] = None,
                 battery_probe: Optional[Callable[[], Optional[tuple[float, bool]]]] = None,
                 stop_tts: Optional[Callable[[], None]] = None, retry_s: float = 20.0,
                 clock: Optional[Callable[[], float]] = None) -> None:
        v = dict((cfg or {}).get("voice") or {})
        self._vcfg = v
        self.bridge = bridge
        self.wakeword = str(v.get("wakeword", FALLBACK_WAKEWORD))
        self.threshold = float(v.get("threshold", FALLBACK_THRESHOLD))
        self.patience = max(1, int(v.get("patience", 1)))
        self.also_accept_hey_jarvis = bool(v.get("also_accept_hey_jarvis", False))
        self.model_ref: Union[str, list[str]] = self.wakeword   # what was handed to the model factory
        self._accept: list[str] = [self.wakeword]                # score keys that count as a wake
        self._gate = WakeGate(self.threshold, self.patience)
        self.silence_ms = float(v.get("silence_ms", 650))
        self.max_command_s = float(v.get("max_command_s", 10))
        self.no_speech_s = float(v.get("no_speech_s", 4.0))
        self.vad_threshold = float(v.get("vad_threshold", 0.5))
        self.chime_on = bool(v.get("chime", True))
        self.device = v.get("input_device")
        self.stt = stt or SttEngine(str(v.get("stt_model", "base.en")), float(v.get("stt_unload_after_s", 180)),
                                    language=v.get("language", "auto"))
        self._stream_factory = stream_factory or (lambda: MicStream(self.device))
        self._model_factory = model_factory or _default_model_factory
        self._vad_factory = vad_factory or make_vad
        self._submit = submit or bus.submit_task
        self._chime = chime or _default_chime
        self._battery_probe = battery_probe or _default_battery
        self._stop_tts = stop_tts or _default_stop_tts
        self._retry_s = retry_s
        self._muted = False
        self._battery_low = False
        self._stop = threading.Event()
        self._nudge = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._stream: Any = None
        self._model: Any = None
        self._vad: Any = None
        self._cooldown_until = 0.0
        self._last_battery_check = -1e9
        self._mic_warned = False
        self._opened_before = False
        self.last_score = 0.0
        self.wakes = 0
        # self-healing (see the MIC_* constants): `clock` is injectable so tests can age a stream without waiting
        self._clock = clock or time.monotonic
        self._last_frame_at = self._clock()      # when the voice thread last got a frame (or opened the stream)
        self._expect_frames = False              # True while the voice thread is about to block in stream.read()
        self._epoch = 0                          # bumped when the watchdog replaces a thread stuck in the driver
        self._aborted: Any = None                # the stream the watchdog has already told to abort
        self._opening_since: Optional[float] = None   # set while the stream factory runs
        self._watchdog: Optional[threading.Thread] = None
        self._wd_wake = threading.Event()
        self._loop_errors: deque[float] = deque()
        self._error_backoff_s = 0.05
        self._last_toast_at: Optional[float] = None
        self._mic_ok: Optional[bool] = None      # what the health registry was last told
        self.mic_restarts = 0                    # stalled streams the watchdog has dealt with
        self._search_followup_until = 0.0
        self._bot_paused = False
        self._followup_speaking = False
        self._followup_ready = threading.Event()
        self.bridge.state_changed.connect(self._followup_state)
        self.bridge.paused_changed.connect(self._followup_pause)

    def _clear_followup(self) -> None:
        self._search_followup_until = 0.0
        self._followup_speaking = False
        self._followup_ready.clear()

    def _followup_pause(self, paused: bool) -> None:
        self._bot_paused = paused
        if paused:
            self._clear_followup()

    def _followup_state(self, state: str) -> None:
        if not self._search_followup_until:
            return
        if state in ("sleeping", "error"):
            self._clear_followup()
        elif state == "speaking":
            self._followup_speaking = True
            self._followup_ready.clear()
        elif state == "idle" and self._followup_speaking:
            self._followup_ready.set()

    # ------------------------------------------------------------ public

    def start(self) -> None:
        """Start the voice thread and its mic watchdog (the watchdog only watches; it never opens a stream)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._wd_wake.clear()
        self._spawn_thread()
        if self._watchdog is None or not self._watchdog.is_alive():
            self._watchdog = threading.Thread(target=self._watchdog_loop, name="zynx-mic-watchdog", daemon=True)
            self._watchdog.start()

    def _spawn_thread(self, reuse_model: bool = False) -> None:
        self._thread = threading.Thread(target=self.run, args=(self._epoch, reuse_model), name="zynx-voice",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._clear_followup()
        self._stop.set()
        self._nudge.set()
        self._wd_wake.set()

    def shutdown(self) -> None:
        self.stop()
        for t in (self._thread, self._watchdog):
            if t is not None and t is not threading.current_thread():
                t.join(timeout=3.0)
        self._thread = self._watchdog = None
        self._close_stream()
        self.stt.unload()

    @property
    def muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        muted = bool(muted)
        if muted == self._muted:
            return
        self._muted = muted
        if muted:
            self._clear_followup()
        self._nudge.set()
        self._emit_signal("mic_muted_changed", muted)
        if muted:
            self._emit("sleeping")
        elif not self._battery_low:
            self._emit("idle")

    @property
    def paused(self) -> bool:
        return self._muted or self._battery_low or self._bot_paused

    # ------------------------------------------------------------ emit helpers

    def _emit(self, state: str) -> None:
        self._emit_signal("state_changed", state)

    def _emit_signal(self, name: str, *args: Any) -> None:
        try:
            getattr(self.bridge, name).emit(*args)
        except Exception:
            log.exception("bridge.%s emit failed", name)

    # ------------------------------------------------------------ main loop (voice thread)

    def load_wake_model(self) -> Any:
        """Load the configured wake word model; a missing or broken custom file falls back to hey_jarvis.

        Sets wakeword / threshold / patience / the accepted score keys to match what was loaded. Raises only
        when even the fallback cannot load."""
        path = custom_model_path(self._vcfg)
        if path is not None:
            why = ""
            if path.is_file():
                refs: list[str] = [str(path)] + ([FALLBACK_WAKEWORD] if self.also_accept_hey_jarvis else [])
                try:
                    model = self._model_factory(refs[0] if len(refs) == 1 else refs)
                    meta = model_metadata(path)
                    self.wakeword = path.stem
                    if "threshold" not in self._vcfg and "threshold" in meta:
                        self.threshold = float(meta["threshold"])
                    if "patience" not in self._vcfg and "patience" in meta:
                        self.patience = max(1, int(meta["patience"]))
                    self._set_model(model, refs if len(refs) > 1 else refs[0],
                                    [path.stem] + ([FALLBACK_WAKEWORD] if self.also_accept_hey_jarvis else []))
                    return model
                except Exception as exc:
                    why = f"failed to load ({type(exc).__name__}: {exc})"
            else:
                why = "not found"
            log.warning("custom wake word model %s %s; falling back to the pretrained %s", path.name, why,
                        FALLBACK_WAKEWORD)
            self.wakeword, self.threshold, self.patience = FALLBACK_WAKEWORD, FALLBACK_THRESHOLD, 1
        model = self._model_factory(self.wakeword)
        self._set_model(model, self.wakeword, [self.wakeword])
        return model

    def _set_model(self, model: Any, ref: Union[str, list[str]], accept: list[str]) -> None:
        self._model, self.model_ref, self._accept = model, ref, accept
        self._gate = WakeGate(self.threshold, self.patience)

    def run(self, epoch: Optional[int] = None, reuse_model: bool = False) -> None:
        """The voice loop. `epoch` / `reuse_model` are for the watchdog's replacement thread: a thread whose epoch
        is no longer current (it was stuck in the driver and has been replaced) leaves without touching anything."""
        epoch = self._epoch if epoch is None else epoch
        if not reuse_model:
            try:
                self.load_wake_model()
            except Exception as exc:
                log.warning("wake word model unavailable (%s); voice commands are disabled", exc)
                return
            log.info("voice ready: wake word %s, threshold %.2f, patience %d", " / ".join(self._accept),
                     self.threshold, self.patience)
        try:
            while not self._stop.is_set() and epoch == self._epoch:
                try:
                    self._step(epoch)
                except Exception as exc:                      # one bad frame must not end voice for good (M4)
                    self._on_loop_error(exc)
        except Exception:                                     # only if the error handler itself failed
            log.exception("voice thread crashed")
            _health("voice", False, "voice thread crashed")
        finally:
            if epoch == self._epoch:
                self._close_stream()

    def _step(self, epoch: int) -> None:
        """One turn of the loop: battery check, (re)open the stream if needed, one frame through the wake model."""
        self._check_battery()
        if self.paused:
            self._close_stream()
            self._nudge.wait(0.5)
            self._nudge.clear()
            return
        if self._stream is None and not self._open_stream():
            self._stop.wait(self._retry_s)
            return
        if self._search_followup_until and self._clock() >= self._search_followup_until:
            self._clear_followup()
        if self._followup_ready.is_set():
            self._followup_ready.clear()
            self._handle_wake()
            return
        frame = self._read_frame()
        if frame is None or epoch != self._epoch:
            return
        self._on_frame(frame)

    def _on_loop_error(self, exc: Exception) -> None:
        """An unexpected exception inside one turn (a model shape error, a bad frame). Log it, back off a little,
        and after FRAME_ERROR_LIMIT of them inside FRAME_ERROR_WINDOW_S open the microphone stream afresh."""
        now = self._clock()
        errs = self._loop_errors
        errs.append(now)
        while errs and now - errs[0] > FRAME_ERROR_WINDOW_S:
            errs.popleft()
        if len(errs) == 1:
            log.exception("voice loop error; carrying on")
            self._toast("Voice hit an error and is recovering. See the logs if it keeps happening.")
        else:
            log.warning("voice loop error #%d in the last %.0fs (%s: %s)", len(errs), FRAME_ERROR_WINDOW_S,
                        type(exc).__name__, exc)
        if len(errs) >= FRAME_ERROR_LIMIT:
            log.warning("%d voice errors in %.0fs; reopening the microphone", len(errs), FRAME_ERROR_WINDOW_S)
            errs.clear()
            self._close_stream()
            self._set_mic_ok(False, f"repeated errors ({type(exc).__name__}); reopening")
            try:
                self._model.reset()
            except Exception:
                pass
            return
        self._stop.wait(min(1.0, self._error_backoff_s * 2 ** (len(errs) - 1)))

    def _toast(self, text: str) -> None:
        """A toast at most once per ERROR_TOAST_EVERY_S, so a failure loop cannot spam the desktop."""
        now = self._clock()
        if self._last_toast_at is not None and now - self._last_toast_at < ERROR_TOAST_EVERY_S:
            return
        self._last_toast_at = now
        self._emit_signal("toast", "Zynx voice", text)

    def _set_mic_ok(self, ok: bool, detail: str = "") -> None:
        """Report to the health registry when the microphone flips between ok and failed (not once per frame)."""
        if self._mic_ok is ok:
            return
        self._mic_ok = ok
        _health("voice", ok, detail)

    def _on_frame(self, frame: np.ndarray) -> None:
        score = self._score(frame)
        self.last_score = score
        if self._gate.feed(score) and time.monotonic() >= self._cooldown_until:
            self._gate.reset()
            self._handle_wake()

    def _score(self, frame: np.ndarray) -> float:
        scores = self._model.predict(frame)
        if not scores:
            return 0.0
        mine = [float(scores[n]) for n in self._accept if n in scores]
        if mine:
            return max(mine)
        return float(max(scores.values()))

    def _open_stream(self) -> bool:
        epoch = self._epoch
        self._opening_since = self._clock()               # the watchdog also covers a factory that never returns
        try:
            stream = self._stream_factory()
            if epoch != self._epoch:                      # this thread was replaced while the driver hung
                _quiet_close(stream)
                return False
            self._stream = stream
            if self._mic_warned:
                log.info("microphone is back")
            self._mic_warned = False
            if self._opened_before:                       # audio gap (mute, battery, unplugged): drop stale features
                try:
                    self._model.reset()
                except Exception:
                    pass
            self._opened_before = True
            self._last_frame_at = self._clock()           # the watchdog's stall clock starts now
            self._expect_frames = True
            self._wd_wake.set()                           # the watchdog may be asleep with nothing to watch
            self._set_mic_ok(True)
            return True
        except Exception as exc:
            if epoch == self._epoch:
                self._stream = None
            if not self._mic_warned:
                log.warning("no usable microphone (%s); voice is off until one appears", exc)
                self._mic_warned = True
            self._set_mic_ok(False, "no usable microphone")
            return False
        finally:
            if epoch == self._epoch:
                self._opening_since = None

    def _close_stream(self, only: Any = None) -> None:
        """Close the current stream; with `only`, just that one and only if it is still the current one."""
        st = self._stream
        if only is not None and st is not only:
            return
        self._stream = None
        self._expect_frames = False
        if st is not None:
            try:
                st.close()
            except Exception:
                pass

    def _read_frame(self) -> Optional[np.ndarray]:
        """One 80 ms int16 frame, or None (stopping, or the stream broke and was closed)."""
        st = self._stream
        if self._stop.is_set() or st is None or self._superseded():
            return None
        try:
            frame = st.read()
        except Exception as exc:
            if not self._mic_warned:
                log.warning("microphone stream failed (%s); will retry", exc)
                self._mic_warned = True
            self._set_mic_ok(False, "microphone stream failed")
            self._close_stream(st)
            self._stop.wait(min(self._retry_s, 2.0))
            return None
        self._last_frame_at = self._clock()
        return np.asarray(frame, dtype=np.int16).reshape(-1)

    # ------------------------------------------------------------ mic watchdog (own thread)

    def check_mic(self) -> str:
        """One watchdog check. Returns "idle" (nothing to watch), "ok", "reopen" (no frame for MIC_STALL_S: the
        stream was told to abort, which makes the voice thread's read() raise so it reopens) or "restart" (still
        stuck MIC_RESTART_S after the last frame: the voice thread is replaced). Never opens a stream itself."""
        if self._stop.is_set():
            return "idle"
        opening = self._opening_since
        if opening is not None:                           # the driver is busy opening the stream
            if self._clock() - opening >= MIC_RESTART_S:
                return self._replace_thread(None, self._clock() - opening)
            return "opening"
        st = self._stream
        if st is None or not self._expect_frames or self.paused:
            return "idle"
        age = self._clock() - self._last_frame_at
        if age < MIC_STALL_S:
            return "ok"
        if age < MIC_RESTART_S:
            if self._aborted is not st:
                self._aborted = st
                self.mic_restarts += 1
                log.warning("no microphone audio for %.0fs; reopening the stream", age)
                self._set_mic_ok(False, "microphone stalled; reopening")
                threading.Thread(target=_quiet_abort, args=(st,), name="zynx-mic-abort", daemon=True).start()
            return "reopen"
        return self._replace_thread(st, age)

    def _superseded(self) -> bool:
        """True on a voice thread the watchdog has replaced (it is only alive because the driver let it go late):
        it must not read the new stream or finish a command."""
        t = self._thread
        return t is not None and t is not threading.current_thread()

    def _replace_thread(self, stuck: Any, age: float) -> str:
        """The abort did not free the voice thread (it is stuck inside the audio driver). Drop its stream, bump the
        epoch so that thread leaves quietly if it ever returns, and start a fresh one on the loaded model."""
        log.error("the voice thread is stuck in the audio driver (no frame for %.0fs); starting a new one", age)
        self._epoch += 1
        self._stream = None
        self._expect_frames = False
        self._aborted = None
        self._opening_since = None
        threading.Thread(target=_quiet_close, args=(stuck,), name="zynx-mic-close", daemon=True).start()
        self._spawn_thread(reuse_model=True)
        return "restart"

    def _watchdog_loop(self) -> None:
        while not self._stop.is_set():
            try:
                state = self.check_mic()
            except Exception:
                log.exception("mic watchdog error")
                state = "idle"
            if state == "ok":                             # sleep until a stall could first be due
                wait = max(0.25, MIC_STALL_S - (self._clock() - self._last_frame_at))
            elif state == "idle":
                wait = 30.0                               # _open_stream() wakes us when there is something to watch
            else:
                wait = 0.5                                # abort sent: watch for the thread freeing up, or not
            self._wd_wake.wait(wait)
            self._wd_wake.clear()

    def _check_battery(self) -> None:
        now = time.monotonic()
        if now - self._last_battery_check < BATTERY_CHECK_S:
            return
        self._last_battery_check = now
        info = self._battery_probe()
        low = bool(info is not None and info[0] < LOW_BATTERY_PCT and not info[1])
        if low != self._battery_low:
            self._battery_low = low
            log.info("battery %s: wake word %s", "low" if low else "ok", "paused" if low else "resumed")
            if not self._muted:
                self._emit("sleeping" if low else "idle")

    # ------------------------------------------------------------ one command

    def _handle_wake(self) -> None:
        audio: Optional[np.ndarray] = None
        completing_search = bool(self._search_followup_until and self._clock() < self._search_followup_until)
        self._clear_followup()
        self.wakes += 1
        try:
            self._stop_tts()                              # saying the wake word always interrupts
            self._emit("listening")
            if self.chime_on:
                try:
                    self._chime()
                except Exception:
                    log.debug("chime failed", exc_info=True)
            audio, why = self._record_command()
            if audio is None:
                log.info("no command (%s)", why)
                self._emit("sleeping" if self.paused else "idle")
                return
            self._emit("thinking")
            self._expect_frames = False                   # no frames are read while Whisper works; not a stall
            try:
                text = self._transcribe(audio)
            finally:
                self._expect_frames = self._stream is not None
                self._last_frame_at = self._clock()
            if not text:
                self._emit("idle")
                return
            if completing_search:
                if text.lower().strip(" .!?") in ("cancel", "never mind", "nevermind", "stop"):
                    self._emit("idle")
                    return
                text = "search for " + text
            self._submit_text(text)
        except Exception:
            log.exception("voice command failed")
            self._emit("error")
        finally:
            if audio is not None:
                audio[:] = 0                              # recordings are never kept
                del audio
            try:
                self._model.reset()
            except Exception:
                pass
            self._gate.reset()
            self._cooldown_until = time.monotonic() + WAKE_COOLDOWN_S

    def _record_command(self) -> tuple[Optional[np.ndarray], str]:
        if self._vad is None:
            self._vad = self._vad_factory()
        self._vad.reset()
        ep = Endpointer(self.silence_ms, self.max_command_s * 1000, self.no_speech_s * 1000)
        chunks: list[np.ndarray] = []
        pending = np.zeros(0, dtype=np.int16)
        skip = CHIME_SKIP_FRAMES if self.chime_on else 0
        reason: Optional[str] = None
        while reason is None:
            if self.paused:
                return None, "muted"
            frame = self._read_frame()
            if frame is None:
                if self._stop.is_set() or self._stream is None or self._superseded():
                    return None, "stopped"
                continue
            if skip > 0:
                skip -= 1
                continue
            chunks.append(frame)
            pending = np.concatenate((pending, frame))
            while reason is None and len(pending) >= VAD_CHUNK:
                chunk, pending = pending[:VAD_CHUNK], pending[VAD_CHUNK:]
                reason = ep.feed(self._vad.prob(chunk) >= self.vad_threshold)
        if not ep.has_speech:
            return None, reason or "no_speech"
        return np.concatenate(chunks), reason

    def _transcribe(self, audio: np.ndarray) -> str:
        x = audio.astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if 0.005 < peak < 0.3:
            x *= 0.6 / peak                              # quiet mic: bring it to a sensible level
        try:
            raw = self.stt.transcribe(x)
        finally:
            x[:] = 0
        text = clean_transcript(raw)
        log.info("heard %d chars in %.1fs (audio %.1fs)", len(text), self.stt.last_latency_s, audio.size / SAMPLE_RATE)
        return text

    def _submit_text(self, text: str) -> None:
        if re.fullmatch(r"(?:(?:web |google |internet )?search(?: the (?:web|internet))?(?: for)?|google|look up)[.!?]*",
                        text.strip(), re.IGNORECASE):
            self._search_followup_until = self._clock() + 30.0
            self._followup_speaking = False
            self._followup_ready.clear()
            prompt = "What would you like me to search for?"
            self._emit_signal("chat_message", "user", text)
            self._emit_signal("chat_message", "assistant", prompt)
            self._emit_signal("say", prompt)
            return
        task: Optional[bus.Task] = None

        async def reply(reply_text: str, files: Optional[list] = None) -> None:
            # The core mirrors voice tasks into the chat box (bridge.chat_message user + assistant) and, because
            # this callback exists, leaves the spoken reply to us. Short replies are spoken; long ones go to the
            # chat only, with a one-line spoken pointer (same convention as the core's own rule). A reply the
            # core marked to be heard in full (the morning brief) is spoken sentence by sentence.
            parts = task.speak_parts if task is not None else []
            if parts:
                for part in parts:
                    self._emit_signal("say", part)
            elif len(reply_text) <= SPOKEN_MAX_CHARS and reply_text.count(chr(10)) < 3:
                self._emit_signal("say", reply_text)
            else:
                self._emit_signal("say", "That's a long one, so I've put it in the chat.")

        try:
            task = bus.Task(text, "voice", reply=reply)
            self._submit(task)
        except RuntimeError as exc:                       # core loop not running yet
            log.warning("could not submit voice task: %s", exc)
            self._emit_signal("say", "I'm still starting up. Try again in a moment.")
            self._emit("error")


# ---------------------------------------------------------------- module API (contract)

_engine: Optional[VoiceEngine] = None
_stt: Optional[SttEngine] = None
_muted_pending = False
_stt_lock = threading.Lock()


def _get_stt(cfg: Optional[dict] = None) -> SttEngine:
    """The one shared STT engine (live commands and transcribe_file use the same model)."""
    global _stt
    with _stt_lock:
        if _stt is None:
            if cfg is None:
                try:
                    import config

                    cfg = config.load_config()
                except Exception:
                    cfg = {}
            v = (cfg or {}).get("voice") or {}
            _stt = SttEngine(str(v.get("stt_model", "base.en")), float(v.get("stt_unload_after_s", 180)),
                             language=v.get("language", "auto"))
        return _stt


def start(bridge: Any, cfg: dict) -> None:
    global _engine
    try:
        _engine = VoiceEngine(bridge, cfg, stt=_get_stt(cfg))
        if _muted_pending:
            _engine._muted = True
        _engine.start()
    except Exception:
        log.exception("voice failed to start; continuing without the microphone")


def set_muted(muted: bool) -> None:
    global _muted_pending
    _muted_pending = bool(muted)
    if _engine is not None:
        _engine.set_muted(muted)
    else:                                                  # voice not running: still tell the UI
        b = bus.get_bridge()
        try:
            b.mic_muted_changed.emit(bool(muted))
        except Exception:
            pass


def shutdown() -> None:
    global _engine
    eng, _engine = _engine, None
    if eng is not None:
        eng.shutdown()
    if _stt is not None:
        _stt.unload()


def unload_stt() -> None:
    if _stt is not None:
        _stt.unload()


def stt_loaded() -> bool:
    """True when the shared Whisper model is in memory (the resource guard reads this; it never loads it)."""
    return _stt is not None and _stt.loaded


def transcribe_file(path: str | Path, delete: bool = False) -> str:
    """Transcribe an audio file (any format PyAV reads, incl. Telegram .ogg/opus) and return the text.

    Returns "" for silence/garbage or on failure (logged). With delete=True the file is removed in a
    finally block, even when transcription fails."""
    p = Path(path)
    try:
        t0 = time.monotonic()
        raw = _get_stt().transcribe(str(p))
        text = clean_transcript(raw)
        log.info("transcribed %s: %d chars in %.1fs", p.name, len(text), time.monotonic() - t0)
        return text
    except Exception:
        log.exception("transcribe_file failed for %s", p.name)
        return ""
    finally:
        if delete:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                log.warning("could not delete %s", p.name)
