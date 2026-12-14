"""Tests for voice.py, tts.py, hotkey.py and autostart.py. No microphone or speakers needed:
audio, wake model, VAD, STT and the pyttsx3 engine are all faked."""
from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import autostart  # noqa: E402
import bus  # noqa: E402
import hotkey  # noqa: E402
import tts  # noqa: E402
import voice  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def wait_for(cond, timeout=5.0, step=0.01) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(step)
    return cond()


# ====================================================================== transcript cleanup

@pytest.mark.parametrize("raw,expected", [
    ("", ""), ("   ", ""), (".", ""), ("you", ""), ("Thank you.", ""), ("[BLANK_AUDIO]", ""), ("(music)", ""),
    ("Volume 20", "Volume 20"),
    ("Hey Jarvis, volume 30", "volume 30"),
    ("hey jarvis", ""), ("Jarvis.", ""),                              # the pretrained wake phrase is still "hey jarvis"
    ("Hey Zynx, volume 30", "volume 30"), ("Zynx.", ""),
    ("okay jarvis open notepad", "open notepad"),
    ("okay zynx open notepad", "open notepad"),
    ("[BLANK_AUDIO] open notepad", "open notepad"),
    # how Whisper writes "hey zynx" (said "hey zinks"): stripped after a "hey"
    ("Hey Zinks, volume 30", "volume 30"), ("Hey, Zinx. Open Notepad.", "Open Notepad."),
    ("Hey Jinx, what time is it?", "what time is it?"), ("Hey zincs! Mute", "Mute"),
    ("Hey Zinc's, pause the music", "pause the music"), ("Hay Zinks", ""), ("Zinks.", ""), ("Zynks, mute", "mute"),
    # ...but never a real command that merely starts with a similar word
    ("Sync my files", "Sync my files"), ("Jinx, you owe me a soda", "Jinx, you owe me a soda"),
    ("Sinks are full", "Sinks are full"), ("Hey Siri, set an alarm", "Hey Siri, set an alarm"),
])
def test_clean_transcript(raw, expected):
    assert voice.clean_transcript(raw) == expected


# ====================================================================== VAD end-of-speech logic

def _chunks(sig: np.ndarray):
    for i in range(0, len(sig) - voice.VAD_CHUNK + 1, voice.VAD_CHUNK):
        yield sig[i:i + voice.VAD_CHUNK]


def _tone(seconds: float, amp: float = 8000.0, hz: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * voice.SAMPLE_RATE)) / voice.SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.int16)


def _quiet(seconds: float) -> np.ndarray:
    rng = np.random.default_rng(1)
    return (rng.standard_normal(int(seconds * voice.SAMPLE_RATE)) * 40).astype(np.int16)


def _run_endpointer(sig, **kw):
    vad = voice.RmsVad()
    ep = voice.Endpointer(**kw)
    for n, c in enumerate(_chunks(sig), 1):
        r = ep.feed(vad.prob(c) >= 0.5)
        if r:
            return r, n * voice.VAD_CHUNK_MS, ep
    return None, 0.0, ep


def test_endpointer_ends_after_650ms_of_silence():
    sig = np.concatenate([_quiet(0.5), _tone(1.0), _quiet(2.0)])
    reason, at_ms, ep = _run_endpointer(sig, silence_ms=650)
    assert reason == "end"
    # speech ends at 1500 ms; end-of-speech is declared ~650 ms later (30 ms chunk granularity)
    assert 2100 <= at_ms <= 2250
    assert ep.has_speech


def test_endpointer_short_pause_does_not_end_command():
    sig = np.concatenate([_quiet(0.3), _tone(0.6), _quiet(0.4), _tone(0.6), _quiet(1.5)])
    reason, at_ms, _ = _run_endpointer(sig, silence_ms=650)
    assert reason == "end"
    assert at_ms > 1900          # waited through the 400 ms gap and the second phrase


def test_endpointer_no_speech_timeout():
    reason, at_ms, ep = _run_endpointer(_quiet(6.0), no_speech_ms=4000)
    assert reason == "no_speech" and 3900 <= at_ms <= 4100
    assert not ep.has_speech


def test_endpointer_max_command_length():
    reason, at_ms, ep = _run_endpointer(_tone(5.0), max_ms=2000)
    assert reason == "max" and 1950 <= at_ms <= 2050 and ep.has_speech


def test_endpointer_ignores_a_single_click():
    sig = np.concatenate([_quiet(0.5), _tone(0.03), _quiet(4.0)])
    reason, _, ep = _run_endpointer(sig, no_speech_ms=3000)
    assert reason == "no_speech" and not ep.started


def test_silero_vad_onnx_runs_without_torch():
    if voice._silero_path() is None:
        pytest.skip("silero_vad.onnx not downloaded")
    vad = voice.SileroVad()
    p = [vad.prob(c) for c in _chunks(np.zeros(voice.SAMPLE_RATE, dtype=np.int16))]
    assert all(0.0 <= x <= 1.0 for x in p) and max(p) < 0.5
    assert "torch" not in sys.modules


# ====================================================================== STT: lazy load / idle unload

class FakeSeg:
    def __init__(self, text):
        self.text = text


class FakeWhisper:
    instances = 0

    def __init__(self, name, threads):
        FakeWhisper.instances += 1
        self.name, self.threads, self.calls = name, threads, []
        self.text = " Volume twenty. "
        self.fail = False

    def transcribe(self, audio, **kw):
        self.calls.append((audio, kw))
        if self.fail:
            raise RuntimeError("model blew up")
        return iter([FakeSeg(self.text)]), None


def test_stt_lazy_load_and_idle_unload():
    FakeWhisper.instances = 0
    stt = voice.SttEngine("base.en", unload_after_s=0.25, model_factory=FakeWhisper)
    assert not stt.loaded and FakeWhisper.instances == 0                 # nothing loaded at construction
    x = np.zeros(16000, dtype=np.float32)
    assert stt.transcribe(x) == "Volume twenty."
    assert stt.loaded and FakeWhisper.instances == 1
    m = stt._model
    assert m.name == "base.en" and m.threads == 4
    kw = m.calls[0][1]
    assert kw["language"] == "en" and kw["beam_size"] == 1 and kw["condition_on_previous_text"] is False
    assert wait_for(lambda: not stt.loaded, timeout=3.0)                 # unloaded after idle
    stt.transcribe(x)                                                    # reload on demand
    assert stt.loaded and FakeWhisper.instances == 2 and stt.loads == 2
    stt.unload()
    assert not stt.loaded


def test_stt_use_resets_the_idle_clock():
    stt = voice.SttEngine("base.en", unload_after_s=0.4, model_factory=FakeWhisper)
    x = np.zeros(1600, dtype=np.float32)
    stt.transcribe(x)
    time.sleep(0.25)
    stt.transcribe(x)                                                    # keeps it alive
    time.sleep(0.25)
    assert stt.loaded                                                    # 0.25 s since last use < 0.4 s
    assert wait_for(lambda: not stt.loaded, timeout=3.0)


def test_stt_multilingual_model_autodetects_language():
    stt = voice.SttEngine("small", model_factory=FakeWhisper)
    stt.transcribe(np.zeros(1600, dtype=np.float32))
    assert stt._model.calls[0][1]["language"] is None
    stt.unload()


# ====================================================================== transcribe_file

def _write_wav(path: Path, seconds=1.0, rate=22050, channels=1, hz=440.0) -> Path:
    t = np.arange(int(seconds * rate)) / rate
    mono = (6000 * np.sin(2 * np.pi * hz * t)).astype(np.int16)
    data = np.repeat(mono[:, None], channels, axis=1).reshape(-1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())
    return path


@pytest.fixture()
def fake_stt(monkeypatch):
    FakeWhisper.instances = 0
    stt = voice.SttEngine("base.en", unload_after_s=60, model_factory=FakeWhisper)
    monkeypatch.setattr(voice, "_stt", stt)
    yield stt
    stt.unload()


def test_decode_audio_file_resamples_to_16k_mono(tmp_path):
    p = _write_wav(tmp_path / "a.wav", seconds=1.0, rate=22050, channels=2)
    x = voice.decode_audio_file(p)
    assert x.dtype == np.float32 and abs(len(x) - 16000) < 400
    assert 0.1 < float(np.abs(x).max()) < 0.4


def test_decode_audio_file_reads_telegram_style_opus_in_ogg(tmp_path):
    av = pytest.importorskip("av")
    pcm = (6000 * np.sin(2 * np.pi * 440 * np.arange(16000 * 1) / 16000)).astype(np.int16)
    out = tmp_path / "note.ogg"
    try:
        oc = av.open(str(out), "w", format="ogg")
        st = oc.add_stream("libopus", rate=48000)
        st.layout = "mono"
        rs = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=48000)
        fr = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        fr.sample_rate = 16000
        for f in rs.resample(fr) + rs.resample(None):
            for pkt in st.encode(f):
                oc.mux(pkt)
        for pkt in st.encode(None):
            oc.mux(pkt)
        oc.close()
    except Exception as exc:                                         # pragma: no cover
        pytest.skip(f"this PyAV build cannot encode opus: {exc}")
    x = voice.decode_audio_file(out)
    assert x.dtype == np.float32 and abs(len(x) / 16000 - 1.0) < 0.1 and float(np.abs(x).max()) > 0.1


def test_transcribe_file_on_a_generated_wav(tmp_path, fake_stt):
    p = _write_wav(tmp_path / "note.wav")
    assert voice.transcribe_file(p) == "Volume twenty."
    audio_arg = fake_stt._model.calls[0][0]
    assert isinstance(audio_arg, np.ndarray) and audio_arg.dtype == np.float32
    assert p.exists()                                                    # caller owns deletion by default


def test_transcribe_file_deletes_when_asked_even_on_error(tmp_path, fake_stt, caplog):
    p = _write_wav(tmp_path / "note.wav")
    assert voice.transcribe_file(p, delete=True) == "Volume twenty."
    assert not p.exists()
    p2 = _write_wav(tmp_path / "bad.wav")
    fake_stt.transcribe(np.zeros(1600, dtype=np.float32))                # load the fake model
    fake_stt._model.fail = True
    with caplog.at_level(logging.ERROR, logger="zynx.voice"):
        assert voice.transcribe_file(p2, delete=True) == ""              # fails soft, returns ""
    assert not p2.exists()                                               # still deleted
    assert any("transcribe_file failed" in r.getMessage() for r in caplog.records)


def test_transcribe_file_garbage_is_empty(tmp_path, fake_stt):
    p = _write_wav(tmp_path / "n.wav")
    fake_stt.transcribe(np.zeros(1600, dtype=np.float32))
    fake_stt._model.text = "Thank you."
    assert voice.transcribe_file(p) == ""


def test_transcribe_file_unreadable_file_fails_soft(tmp_path, fake_stt):
    p = tmp_path / "junk.ogg"
    p.write_bytes(b"not audio at all")
    assert voice.transcribe_file(p, delete=True) == ""
    assert not p.exists()


# ====================================================================== wake model loading tweaks

def test_slim_raw_buffer_caps_openwakeword_history_and_survives_clear():
    from collections import deque

    class Pre:
        raw_data_buffer = deque(range(100), maxlen=160000)

    class M:
        preprocessor = Pre()

    voice._slim_raw_buffer(M())
    buf = M.preprocessor.raw_data_buffer
    assert buf.maxlen == voice.SAMPLE_RATE // 2 and list(buf)[:3] == [0, 1, 2]
    buf.clear()                                                      # what openWakeWord's reset() does
    assert buf.maxlen == voice.SAMPLE_RATE // 2
    voice._slim_raw_buffer(object())                                 # unknown object: ignored, no exception


def test_light_import_skips_sklearn_and_scipy_and_leaves_no_stubs():
    import subprocess

    code = chr(10).join([
        "import sys; sys.path.insert(0, %r)" % str(ROOT),
        "import voice",
        "voice._light_import_openwakeword()",
        "import openwakeword",
        "assert hasattr(openwakeword, 'Model') and 'hey_jarvis' in openwakeword.MODELS",
        "assert 'sklearn' not in sys.modules and 'scipy' not in sys.modules, 'stubs left behind'",
        "assert 'torch' not in sys.modules",
        "import sklearn.linear_model",                       # a later real import still works
        "assert hasattr(sklearn.linear_model, 'LogisticRegression')",
        "print('ok')",
    ])
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout + out.stderr


def test_default_wake_model_factory_loads_hey_jarvis_onnx():
    if not (Path(voice.__file__).parent / ".venv").exists():
        pytest.skip("not the project venv")
    try:
        import openwakeword

        have = Path(openwakeword.__file__).parent / "resources" / "models" / "hey_jarvis_v0.1.onnx"
    except Exception:
        pytest.skip("openwakeword missing")
    if not have.exists():
        pytest.skip("hey_jarvis ONNX model not downloaded")
    m = voice._default_model_factory("hey_jarvis")
    eng = voice.VoiceEngine(bus.NullBridge(), {}, model_factory=lambda n: m)
    eng._model = m
    assert eng._score(np.zeros(voice.FRAME, dtype=np.int16)) < 0.5   # silence never wakes it
    assert m.preprocessor.raw_data_buffer.maxlen == voice.SAMPLE_RATE // 2


# ====================================================================== custom "hey zynx" model (plan L2)

class NamedModel:
    """openWakeWord stand-in that scores under fixed keys."""

    def __init__(self, scores):
        self.scores, self.resets = dict(scores), 0

    def predict(self, frame):
        return dict(self.scores)

    def reset(self):
        self.resets += 1


def _engine(vcfg, factory, **kw):
    return voice.VoiceEngine(bus.NullBridge(), {"voice": vcfg}, stream_factory=lambda: None, model_factory=factory,
                             vad_factory=FakeVad, stt=FakeStt(), battery_probe=lambda: None, **kw)


def test_custom_model_path_resolution(tmp_path):
    assert voice.custom_model_path({"wakeword_model": "assets/wakeword/hey_zynx.onnx"}) == \
        ROOT / "assets" / "wakeword" / "hey_zynx.onnx"                 # relative to the project root
    assert voice.custom_model_path({"wakeword_model": str(tmp_path / "m.onnx")}) == tmp_path / "m.onnx"
    assert voice.custom_model_path({"wakeword": "hey_zynx"}) == ROOT / "assets" / "wakeword" / "hey_zynx.onnx"
    assert voice.custom_model_path({"wakeword": "hey_jarvis"}) is None   # pretrained name: no file
    assert voice.custom_model_path({}) is None


def test_custom_model_loads_with_its_trained_settings(tmp_path):
    path = tmp_path / "hey_zynx.onnx"
    path.write_bytes(b"onnx")
    (tmp_path / "hey_zynx.json").write_text('{"threshold": 0.62, "patience": 2}', encoding="utf-8")
    seen = []
    m = NamedModel({"hey_zynx": 0.7})
    eng = _engine({"wakeword": "hey_zynx", "wakeword_model": str(path)}, lambda refs: seen.append(refs) or m)
    assert eng.load_wake_model() is m
    assert seen == [str(path)] and eng.wakeword == "hey_zynx" and eng._accept == ["hey_zynx"]
    assert (eng.threshold, eng.patience) == (0.62, 2)                  # from the sidecar json
    eng2 = _engine({"wakeword": "hey_zynx", "wakeword_model": str(path), "threshold": 0.5, "patience": 1},
                   lambda refs: m)
    eng2.load_wake_model()
    assert (eng2.threshold, eng2.patience) == (0.5, 1)                 # config wins over the json


def test_missing_custom_model_falls_back_to_hey_jarvis_with_one_log_line(tmp_path, caplog):
    seen = []
    with caplog.at_level(logging.INFO, logger="zynx.voice"):
        eng = _engine({"wakeword": "hey_zynx", "wakeword_model": str(tmp_path / "nope.onnx"), "threshold": 0.8},
                      lambda refs: seen.append(refs) or NamedModel({"hey_jarvis": 0.1}))
        eng.load_wake_model()
    assert seen == ["hey_jarvis"] and eng.wakeword == "hey_jarvis" and eng._accept == ["hey_jarvis"]
    assert eng.threshold == voice.FALLBACK_THRESHOLD and eng.patience == 1
    warns = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warns) == 1 and "nope.onnx not found" in warns[0] and "hey_jarvis" in warns[0]


def test_broken_custom_model_falls_back_to_hey_jarvis(tmp_path, caplog):
    path = tmp_path / "hey_zynx.onnx"
    path.write_bytes(b"not an onnx file")

    def factory(refs):
        if refs != "hey_jarvis":
            raise RuntimeError("INVALID_PROTOBUF")
        return NamedModel({"hey_jarvis": 0.2})

    with caplog.at_level(logging.WARNING, logger="zynx.voice"):
        eng = _engine({"wakeword": "hey_zynx", "wakeword_model": str(path)}, factory)
        eng.load_wake_model()
    assert eng.wakeword == "hey_jarvis"
    msgs = [r.getMessage() for r in caplog.records]
    assert len(msgs) == 1 and "failed to load" in msgs[0] and "INVALID_PROTOBUF" in msgs[0]


def test_real_broken_file_falls_back_through_the_default_factory(tmp_path, caplog):
    path = tmp_path / "hey_zynx.onnx"
    path.write_bytes(b"garbage")
    calls = []

    def factory(refs):
        calls.append(refs)
        if refs == "hey_jarvis":
            return NamedModel({"hey_jarvis": 0.0})
        return voice._default_model_factory(refs)                      # real openWakeWord on a garbage file

    with caplog.at_level(logging.WARNING, logger="zynx.voice"):
        eng = _engine({"wakeword": "hey_zynx", "wakeword_model": str(path)}, factory)
        eng.load_wake_model()
    assert calls == [str(path), "hey_jarvis"] and eng.wakeword == "hey_jarvis"


def test_also_accept_hey_jarvis_loads_both_and_takes_the_best_score(tmp_path):
    path = tmp_path / "hey_zynx.onnx"
    path.write_bytes(b"onnx")
    seen = []
    m = NamedModel({"hey_zynx": 0.1, "hey_jarvis": 0.9})
    eng = _engine({"wakeword": "hey_zynx", "wakeword_model": str(path), "also_accept_hey_jarvis": True},
                  lambda refs: seen.append(refs) or m)
    eng.load_wake_model()
    assert seen == [[str(path), "hey_jarvis"]] and eng._accept == ["hey_zynx", "hey_jarvis"]
    assert eng._score(np.zeros(voice.FRAME, np.int16)) == pytest.approx(0.9)
    m.scores = {"hey_zynx": 0.8, "hey_jarvis": 0.1}
    assert eng._score(np.zeros(voice.FRAME, np.int16)) == pytest.approx(0.8)
    one = _engine({"wakeword": "hey_zynx", "wakeword_model": str(path)}, lambda refs: m)
    one.load_wake_model()
    m.scores = {"hey_zynx": 0.2, "other": 0.99}
    assert one._score(np.zeros(voice.FRAME, np.int16)) == pytest.approx(0.2)   # other keys never wake it


@pytest.mark.needs_oww_models
def test_committed_hey_zynx_model_loads_and_silence_does_not_wake_it():
    path = ROOT / "assets" / "wakeword" / "hey_zynx.onnx"
    if not path.exists():
        pytest.skip("assets/wakeword/hey_zynx.onnx not trained yet")
    eng = voice.VoiceEngine(bus.NullBridge(), {"voice": {"wakeword": "hey_zynx",
                                                         "wakeword_model": "assets/wakeword/hey_zynx.onnx"}},
                            stream_factory=lambda: None, battery_probe=lambda: None)
    eng.load_wake_model()
    assert eng.wakeword == "hey_zynx" and eng._accept == ["hey_zynx"]
    rng = np.random.default_rng(0)
    for i in range(40):
        frame = np.zeros(voice.FRAME, np.int16) if i < 20 else (rng.standard_normal(voice.FRAME) * 300).astype(np.int16)
        assert eng._score(frame) < eng.threshold


def _clip_frames(path: Path, lead_s=1.5, tail_s=4.0):
    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    pcm = np.concatenate([np.zeros(int(lead_s * 16000), np.int16), x, np.zeros(int(tail_s * 16000), np.int16)])
    return [pcm[i:i + voice.FRAME] for i in range(0, pcm.size - voice.FRAME + 1, voice.FRAME)]


@pytest.mark.parametrize("sample,should_wake", [("sample_heldout_hey_zynx.wav", True),
                                                ("sample_heldout_hey_jinx.wav", False)])
@pytest.mark.needs_oww_models
def test_committed_model_through_the_real_voice_engine(sample, should_wake):
    """A held-out synthetic clip (a speaker never trained on) played through VoiceEngine with no microphone."""
    model_path = ROOT / "assets" / "wakeword" / "hey_zynx.onnx"
    clip = ROOT / "assets" / "wakeword" / sample
    if not (model_path.exists() and clip.exists()):
        pytest.skip("trained model or sample clip missing")
    frames = _clip_frames(clip)
    tasks = []
    eng = None

    class Mic:
        i = 0

        def read(self):
            if Mic.i >= len(frames):
                eng.stop()
                return np.zeros(voice.FRAME, np.int16)
            Mic.i += 1
            return frames[Mic.i - 1]

        def close(self):
            pass

    eng = voice.VoiceEngine(bus.NullBridge(), {"voice": {"wakeword": "hey_zynx", "chime": False,
                                                         "wakeword_model": "assets/wakeword/hey_zynx.onnx"}},
                            stream_factory=Mic, vad_factory=voice.RmsVad, stt=FakeStt(), submit=tasks.append,
                            battery_probe=lambda: None, stop_tts=lambda: None)
    eng.run()
    assert (eng.wakes > 0) == should_wake


def test_wake_gate_patience():
    g = voice.WakeGate(0.5, patience=2)
    assert [g.feed(s) for s in (0.9, 0.1, 0.9, 0.9, 0.9)] == [False, False, False, True, True]
    g.reset()
    assert g.feed(0.9) is False
    one = voice.WakeGate(0.5)
    assert one.feed(0.5) and not one.feed(0.49)


def test_count_wakes_respects_the_minimum_gap():
    s = [0.0] * 100
    for i in (10, 11, 20, 40, 41, 42):
        s[i] = 0.9
    assert voice.count_wakes(s, 0.5) == [10, 40]                       # 20 is inside the gap after 10
    assert voice.count_wakes(s, 0.5, gap_frames=0) == [10, 11, 20, 40, 41, 42]
    assert voice.count_wakes(s, 0.5, patience=3) == [42]
    assert voice.MIN_WAKE_GAP_FRAMES == 24


def test_pipeline_with_patience_needs_consecutive_frames():
    rig = Rig(silence(3) + wake() + silence(30))                        # one lone frame above threshold
    rig.engine._vcfg["patience"] = 2
    rig.engine.patience = 2
    rig.run()
    assert rig.engine.wakes == 0 and rig.tasks == []
    rig2 = Rig(silence(3) + wake() + wake() + silence(2) + speech(8) + silence(12))
    rig2.engine._vcfg["patience"] = 2
    rig2.engine.patience = 2
    rig2.run()
    assert rig2.engine.wakes == 1 and len(rig2.tasks) == 1


# ====================================================================== wake word pipeline (all fakes)

WAKE, SPEECH = 7, 6000


def silence(n):
    return [np.zeros(voice.FRAME, dtype=np.int16) for _ in range(n)]


def wake():
    return [np.full(voice.FRAME, WAKE, dtype=np.int16)]


def speech(n):
    return [np.full(voice.FRAME, SPEECH, dtype=np.int16) for _ in range(n)]


class FakeModel:
    def __init__(self):
        self.calls = 0
        self.resets = 0

    def predict(self, frame):
        self.calls += 1
        return {"hey_jarvis": 0.93 if int(frame[0]) == WAKE else 0.01}

    def reset(self):
        self.resets += 1


class FakeVad:
    def reset(self):
        pass

    def prob(self, chunk):
        return 1.0 if float(np.abs(chunk).mean()) > 1000 else 0.0


class FakeMic:
    def __init__(self, frames, on_exhausted):
        self.frames, self.i, self.closed, self.on_exhausted = list(frames), 0, False, on_exhausted

    def read(self):
        if self.i >= len(self.frames):
            self.on_exhausted()
            return np.zeros(voice.FRAME, dtype=np.int16)
        f = self.frames[self.i]
        self.i += 1
        return f

    def close(self):
        self.closed = True


class FakeStt:
    def __init__(self, text="volume thirty", fail=False):
        self.text, self.fail, self.seen, self.last_latency_s = text, fail, [], 0.0

    def transcribe(self, x):
        self.seen.append(x)
        if self.fail:
            raise RuntimeError("stt down")
        return self.text

    def unload(self):
        pass


class Rig:
    """A VoiceEngine wired to fakes, plus everything it emitted."""

    def __init__(self, frames, stt=None, **kw):
        self.bridge = bus.NullBridge()
        self.states, self.chat, self.says, self.muted_events, self.tasks = [], [], [], [], []
        self.bridge.state_changed.connect(self.states.append)
        self.bridge.chat_message.connect(lambda r, t: self.chat.append((r, t)))
        self.bridge.say.connect(self.says.append)
        self.bridge.mic_muted_changed.connect(self.muted_events.append)
        self.model = FakeModel()
        self.stt = stt or FakeStt()
        self.chimes, self.tts_stops = [], []
        self.mic = None
        self.frames = frames
        cfg = {"voice": {"wakeword": "hey_jarvis", "threshold": 0.5, "silence_ms": 650, "max_command_s": 10}}
        self.engine = voice.VoiceEngine(
            self.bridge, cfg, stream_factory=self._mic, model_factory=lambda name: self.model,
            vad_factory=FakeVad, stt=self.stt, submit=self.tasks.append,
            chime=lambda: self.chimes.append(1), battery_probe=kw.pop("battery_probe", lambda: None),
            stop_tts=lambda: self.tts_stops.append(1), retry_s=kw.pop("retry_s", 0.01), **kw)

    def _mic(self):
        self.mic = FakeMic(self.frames, self.engine.stop)
        return self.mic

    def run(self, timeout=10.0):
        guard = threading.Timer(timeout, self.engine.stop)
        guard.start()
        try:
            self.engine.run()
        finally:
            guard.cancel()
        return self


def test_pipeline_wake_record_transcribe_submit():
    rig = Rig(silence(5) + wake() + silence(2) + speech(8) + silence(12)).run()
    assert rig.states == ["listening", "thinking"]
    assert rig.tts_stops == [1]                              # the wake word interrupts speech
    assert rig.chimes == [1]
    assert len(rig.tasks) == 1
    t = rig.tasks[0]
    assert (t.text, t.source) == ("volume thirty", "voice") and t.reply is not None
    assert rig.chat == []                                    # the core mirrors voice tasks into the chat box
    assert rig.model.resets == 1                             # no re-trigger on the same utterance
    # the audio handed to STT was zeroed again: recordings are never kept
    assert len(rig.stt.seen) == 1 and not np.any(rig.stt.seen[0])


def test_search_followup_listens_after_speech_without_another_wake():
    rig = Rig(silence(3) + speech(8) + silence(12), stt=FakeStt("birthday card"))
    rig.engine._submit_text("search")
    assert rig.tasks == []
    assert rig.says == ["What would you like me to search for?"]
    rig.bridge.state_changed.emit("idle")
    assert not rig.engine._followup_ready.is_set()
    rig.bridge.state_changed.emit("speaking")
    assert not rig.engine._followup_ready.is_set()
    rig.bridge.state_changed.emit("idle")
    rig.run()
    assert [t.text for t in rig.tasks] == ["search for birthday card"]
    import router

    route = router.route(rig.tasks[0].text)
    assert route.tool == "web_search" and route.args == {"query": "birthday card"}


@pytest.mark.parametrize("answer", ["cancel", "never mind", "stop"])
def test_search_followup_can_be_cancelled(answer):
    rig = Rig(silence(3) + speech(8) + silence(12), stt=FakeStt(answer))
    rig.engine._submit_text("search for")
    rig.bridge.state_changed.emit("speaking")
    rig.bridge.state_changed.emit("idle")
    rig.run()
    assert rig.tasks == [] and not rig.engine._search_followup_until


@pytest.mark.parametrize("end", ["mute", "pause", "timeout", "silence"])
def test_search_followup_expires_and_respects_pause(end):
    now = [100.0]
    rig = Rig(silence(65), clock=lambda: now[0])
    rig.engine._submit_text("search")
    rig.bridge.state_changed.emit("speaking")
    rig.bridge.state_changed.emit("idle")
    if end == "mute":
        rig.engine.set_muted(True)
        rig.engine.set_muted(False)
    elif end == "pause":
        rig.bridge.paused_changed.emit(True)
        rig.bridge.paused_changed.emit(False)
    elif end == "timeout":
        now[0] += 31
    rig.run()
    assert rig.tasks == [] and not rig.engine._search_followup_until


def test_pipeline_recorded_audio_is_trimmed_to_the_command():
    rig = Rig(silence(3) + wake() + silence(2) + speech(8) + silence(12))
    rig.stt = FakeStt()
    seen_len = []
    orig = rig.stt.transcribe

    def spy(x):
        seen_len.append(len(x))
        return orig(x)

    rig.stt.transcribe = spy
    rig.engine.stt = rig.stt
    rig.run()
    # 8 speech frames + ~650 ms of trailing silence (rounded up to whole frames), chime frames dropped
    assert 8 * voice.FRAME <= seen_len[0] <= 8 * voice.FRAME + 12 * voice.FRAME


def test_pipeline_below_threshold_never_wakes():
    frames = silence(20)
    rig = Rig(frames).run()
    assert rig.states == [] and rig.tasks == [] and rig.model.calls >= 20


def test_pipeline_no_speech_after_wake_returns_to_idle():
    rig = Rig(wake() + silence(80)).run()
    assert rig.states == ["listening", "idle"] and rig.tasks == []


def test_pipeline_garbage_transcript_is_ignored():
    rig = Rig(wake() + silence(2) + speech(8) + silence(12), stt=FakeStt("Thank you.")).run()
    assert rig.states == ["listening", "thinking", "idle"] and rig.tasks == []


def test_pipeline_stt_error_is_soft_and_buffers_are_cleared(caplog):
    stt = FakeStt(fail=True)
    with caplog.at_level(logging.ERROR, logger="zynx.voice"):
        rig = Rig(wake() + silence(2) + speech(8) + silence(12), stt=stt).run()
    assert rig.states == ["listening", "thinking", "error"] and rig.tasks == []
    assert len(stt.seen) == 1 and not np.any(stt.seen[0])            # cleared even though STT raised
    assert rig.model.resets == 1


def test_pipeline_cooldown_ignores_double_trigger():
    rig = Rig(wake() + silence(2) + speech(6) + silence(12) + wake() + silence(10)).run()
    assert rig.engine.wakes == 1                                     # second wake inside the cooldown


def test_pipeline_leaves_no_audio_files_behind():
    tmp = Path(tempfile.gettempdir())
    before = {p.name for p in tmp.glob("*.wav")}
    data_tmp = ROOT / "data" / "tmp"
    before_data = {p.name for p in data_tmp.glob("*")} if data_tmp.exists() else set()
    Rig(wake() + silence(2) + speech(8) + silence(12)).run()
    assert {p.name for p in tmp.glob("*.wav")} == before
    assert ({p.name for p in data_tmp.glob("*")} if data_tmp.exists() else set()) == before_data


def test_pipeline_reply_speaks_short_replies_and_points_long_ones_to_the_chat():
    rig = Rig(wake() + silence(2) + speech(8) + silence(12)).run()
    asyncio.run(rig.tasks[0].reply("Done, volume 30", []))
    assert rig.says == ["Done, volume 30"]
    asyncio.run(rig.tasks[0].reply("word " * 100, []))               # 500 chars: chat only
    assert rig.says[-1] == "That's a long one, so I've put it in the chat." and len(rig.says) == 2
    asyncio.run(rig.tasks[0].reply(chr(10).join("abcd"), []))        # many lines: chat only too
    assert rig.says[-1].startswith("That's a long one")
    assert rig.chat == []                                            # chat mirroring is the core's job


def test_pipeline_reply_speaks_a_brief_the_core_marked_in_full_sentence_by_sentence():
    rig = Rig(wake() + silence(2) + speech(8) + silence(12)).run()
    task = rig.tasks[0]
    task.speak_parts = ["Good morning.", "Pune: 24C.", "Today: " + "x" * 300 + "."]
    asyncio.run(task.reply("Good morning. Pune: 24C. Today: ...", []))
    assert rig.says == task.speak_parts                              # no "long one" pointer


def test_pipeline_submit_failure_when_core_is_not_running():
    rig = Rig(wake() + silence(2) + speech(8) + silence(12))

    def boom(task):
        raise RuntimeError("core loop is not running")

    rig.engine._submit = boom
    rig.run()
    assert rig.states[-1] == "error" and any("starting up" in s for s in rig.says)


def test_muted_stops_processing_and_closes_the_mic():
    rig = Rig(silence(400))
    rig.engine._muted = True
    guard = threading.Timer(0.4, rig.engine.stop)
    guard.start()
    rig.engine.run()
    guard.cancel()
    assert rig.model.calls == 0 and rig.mic is None                  # never even opened the stream
    # live toggling
    rig2 = Rig(silence(100_000))
    t = threading.Thread(target=rig2.engine.run, daemon=True)
    t.start()
    assert wait_for(lambda: rig2.model.calls > 5)
    rig2.engine.set_muted(True)
    assert rig2.muted_events == [True] and rig2.states[-1] == "sleeping"
    assert wait_for(lambda: rig2.mic is not None and rig2.mic.closed)
    n = rig2.model.calls
    time.sleep(0.4)
    assert rig2.model.calls == n                                     # nothing processed while muted
    rig2.engine.set_muted(False)
    assert rig2.muted_events == [True, False] and rig2.states[-1] == "idle"
    assert wait_for(lambda: rig2.model.calls > n)
    assert rig2.model.resets == 1                                    # stale features dropped after the audio gap
    rig2.engine.stop()
    t.join(3)


def test_mute_during_recording_aborts_and_submits_nothing():
    rig = Rig(wake() + silence(2) + speech(3) + silence(500))
    orig = rig.engine._read_frame
    count = {"n": 0}

    def reader():
        count["n"] += 1
        if count["n"] == 8:
            rig.engine.set_muted(True)
        return orig()

    rig.engine._read_frame = reader
    rig.run(timeout=3)
    assert rig.tasks == [] and rig.states[0] == "listening" and "sleeping" in rig.states


def test_low_battery_pauses_the_wake_word_and_recovers(monkeypatch):
    monkeypatch.setattr(voice, "BATTERY_CHECK_S", 0.0)
    level = {"v": (12.0, False)}
    rig = Rig(silence(100_000), battery_probe=lambda: level["v"])
    t = threading.Thread(target=rig.engine.run, daemon=True)
    t.start()
    assert wait_for(lambda: "sleeping" in rig.states)
    assert rig.engine.paused
    time.sleep(0.3)
    n = rig.model.calls
    time.sleep(0.3)
    assert rig.model.calls == n                                      # wake word paused
    level["v"] = (12.0, True)                                        # plugged in again
    assert wait_for(lambda: rig.states[-1] == "idle" and not rig.engine.paused)
    assert wait_for(lambda: rig.model.calls > n)
    rig.engine.stop()
    t.join(3)


def test_no_battery_or_plugged_in_never_pauses():
    for probe in (lambda: None, lambda: (5.0, True), lambda: (80.0, False)):
        e = Rig([], battery_probe=probe).engine
        e._check_battery()
        assert not e.paused


def test_no_microphone_logs_once_and_start_returns(caplog):
    attempts = []

    def no_mic():
        attempts.append(1)
        raise OSError("no input device")

    bridge = bus.NullBridge()
    eng = voice.VoiceEngine(bridge, {}, stream_factory=no_mic, model_factory=lambda n: FakeModel(),
                            vad_factory=FakeVad, stt=FakeStt(), submit=lambda t: None, retry_s=0.02,
                            battery_probe=lambda: None)
    with caplog.at_level(logging.INFO, logger="zynx.voice"):
        t0 = time.monotonic()
        eng.start()
        assert time.monotonic() - t0 < 0.5                           # start() never blocks on audio
        assert wait_for(lambda: len(attempts) >= 4)                  # keeps retrying quietly
        eng.shutdown()
    warnings = [r for r in caplog.records if "no usable microphone" in r.getMessage()]
    assert len(warnings) == 1                                        # logged once, not per retry


def test_wake_model_missing_disables_voice_without_crashing(caplog):
    def bad(name):
        raise FileNotFoundError("hey_jarvis_v0.1.onnx")

    eng = voice.VoiceEngine(bus.NullBridge(), {}, stream_factory=lambda: None, model_factory=bad,
                            vad_factory=FakeVad, stt=FakeStt(), battery_probe=lambda: None)
    with caplog.at_level(logging.WARNING, logger="zynx.voice"):
        eng.run()                                                    # returns instead of raising
    assert any("wake word model unavailable" in r.getMessage() for r in caplog.records)


def test_mic_dropout_mid_run_recovers():
    bridge = bus.NullBridge()
    state = {"opens": 0}
    frames = silence(3)

    class Flaky(FakeMic):
        def read(self):
            if state["opens"] == 1 and self.i >= 2:
                raise OSError("device unplugged")
            return super().read()

    done = threading.Event()

    def factory():
        state["opens"] += 1
        if state["opens"] >= 2:
            done.set()
        return Flaky(frames if state["opens"] == 1 else silence(1000), lambda: None)

    eng = voice.VoiceEngine(bridge, {}, stream_factory=factory, model_factory=lambda n: FakeModel(),
                            vad_factory=FakeVad, stt=FakeStt(), battery_probe=lambda: None, retry_s=0.02)
    t = threading.Thread(target=eng.run, daemon=True)
    t.start()
    assert done.wait(5)                                              # reopened after the failure
    eng.stop()
    t.join(3)


# ---------------------------------------------------------------- self-healing: bad frames, mic watchdog, health (M4)

@pytest.fixture()
def health_calls(monkeypatch):
    """A stand-in for health.py: records every health.report(component, ok, detail)."""
    calls: list[tuple] = []
    fake = types.ModuleType("health")
    fake.report = lambda component, ok, detail="": calls.append((component, ok, detail))
    monkeypatch.setitem(sys.modules, "health", fake)
    return calls


def _flaky_predict(model, failing_calls):
    """Make FakeModel.predict raise on the given 1-based call numbers."""
    real = model.predict

    def predict(frame):
        if model.calls + 1 in failing_calls:
            model.calls += 1
            raise ValueError("bad frame shape")
        return real(frame)

    model.predict = predict


def test_one_bad_frame_does_not_kill_the_voice_loop(health_calls, caplog):
    rig = Rig(silence(3) + wake() + silence(2) + speech(8) + silence(12))
    _flaky_predict(rig.model, {2, 3})
    rig.engine._error_backoff_s = 0.001
    toasts = []
    rig.bridge.toast.connect(lambda title, text: toasts.append((title, text)))
    with caplog.at_level(logging.WARNING, logger="zynx.voice"):
        rig.run()
    assert len(rig.tasks) == 1 and rig.tasks[0].text == "volume thirty"          # the loop outlived both errors
    assert len(toasts) == 1 and toasts[0][0] == "Zynx voice"                      # told once, not per error
    assert sum("voice loop error" in r.getMessage() for r in caplog.records) == 2
    assert not any("voice thread crashed" in r.getMessage() for r in caplog.records)


def test_five_loop_errors_in_a_minute_reopen_the_microphone(health_calls):
    opens = []
    model = FakeModel()
    _flaky_predict(model, {1, 2, 3, 4, 5})

    def factory():
        opens.append(1)
        return FakeMic(silence(40), lambda: eng.stop())

    eng = voice.VoiceEngine(bus.NullBridge(), {}, stream_factory=factory, model_factory=lambda n: model,
                            vad_factory=FakeVad, stt=FakeStt(), battery_probe=lambda: None, retry_s=0.01)
    eng._error_backoff_s = 0.001
    guard = threading.Timer(10, eng.stop)
    guard.start()
    eng.run()
    guard.cancel()
    assert len(opens) >= 2                                                       # the stream was closed and reopened
    assert model.resets >= 1                                                     # stale features dropped on reopen
    assert ("voice", False, "repeated errors (ValueError); reopening") in health_calls
    assert health_calls[-1] == ("voice", True, "")                               # and it is back


def test_loop_errors_older_than_a_minute_do_not_add_up():
    now = [0.0]
    rig = Rig([], clock=lambda: now[0])
    e = rig.engine
    e._error_backoff_s = 0.0
    for t in (0, 20, 40, 100, 120, 140):                                         # never 5 inside any 60 s window
        now[0] = t
        e._on_loop_error(ValueError("x"))
    assert len(e._loop_errors) == 3 and rig.mic is None


def test_mic_health_is_reported_when_it_flips_not_on_every_attempt(health_calls):
    attempts = []

    def factory():
        attempts.append(1)
        if len(attempts) <= 3:
            raise OSError("no input device")
        return FakeMic(silence(5), lambda: None)

    eng = voice.VoiceEngine(bus.NullBridge(), {}, stream_factory=factory, model_factory=lambda n: FakeModel(),
                            vad_factory=FakeVad, stt=FakeStt(), battery_probe=lambda: None, retry_s=0.01)
    t = threading.Thread(target=eng.run, daemon=True)
    t.start()
    assert wait_for(lambda: len(attempts) >= 4 and ("voice", True, "") in health_calls)
    eng.stop()
    t.join(3)
    assert health_calls == [("voice", False, "no usable microphone"), ("voice", True, "")]


def _watch_engine(now, factory=None, **kw):
    """An engine whose clock the test controls; opening a stream is a test failure unless a factory is given."""
    def forbidden():
        raise AssertionError("the watchdog must never open a microphone stream")

    return voice.VoiceEngine(bus.NullBridge(), {}, stream_factory=factory or forbidden,
                             model_factory=lambda n: FakeModel(), vad_factory=FakeVad, stt=FakeStt(),
                             battery_probe=lambda: None, clock=lambda: now[0], **kw)


def test_watchdog_walks_through_ok_reopen_and_restart_with_a_fake_clock(health_calls, monkeypatch):
    now = [100.0]
    eng = _watch_engine(now)
    spawned = []
    monkeypatch.setattr(eng, "_spawn_thread", lambda reuse_model=False: spawned.append(reuse_model))
    mic = FakeMic([], lambda: None)
    eng._stream, eng._expect_frames, eng._last_frame_at = mic, True, 100.0
    now[0] = 104.9
    assert eng.check_mic() == "ok" and not mic.closed
    now[0] = 105.1                                                               # 5 s without a frame
    assert eng.check_mic() == "reopen"
    assert wait_for(lambda: mic.closed)                                          # told to abort (FakeMic: close)
    assert ("voice", False, "microphone stalled; reopening") in health_calls
    now[0] = 106.0
    assert eng.check_mic() == "reopen" and eng.mic_restarts == 1                 # asked once, not every tick
    now[0] = 109.5                                                               # still nothing: thread is stuck
    assert eng.check_mic() == "restart"
    assert eng._epoch == 1 and eng._stream is None and spawned == [True]
    assert eng.check_mic() == "idle"                                             # nothing to watch until a reopen


def test_watchdog_leaves_everything_that_is_not_listening_alone():
    now = [0.0]
    eng = _watch_engine(now)
    now[0] = 1000.0
    assert eng.check_mic() == "idle"                                             # no stream at all (never opened)
    eng._stream = FakeMic([], lambda: None)
    assert eng.check_mic() == "idle"                                             # stream, but no read is expected
    eng._expect_frames = True
    eng._muted = True
    assert eng.check_mic() == "idle"                                             # muted: not listening
    eng._muted = False
    eng._battery_low = True
    assert eng.check_mic() == "idle"                                             # battery pause: not listening
    eng._battery_low = False
    eng._stop.set()
    assert eng.check_mic() == "idle"
    assert not eng._stream.closed


def test_transcription_time_is_not_a_stall():
    now = [0.0]
    rig = Rig(wake() + silence(2) + speech(8) + silence(12), clock=lambda: now[0])
    seen = {}

    def slow_transcribe(x):
        seen["expect"] = rig.engine._expect_frames
        now[0] += 60.0                                                           # a minute inside Whisper
        seen["check"] = rig.engine.check_mic()
        return "volume thirty"

    rig.stt.transcribe = slow_transcribe
    rig.run()
    assert seen == {"expect": False, "check": "idle"} and len(rig.tasks) == 1


class _HangingMic:
    """Delivers `frames` frames, then read() blocks like a dead driver until abort() or close() frees it."""

    def __init__(self, frames=5, free_on=("abort", "close"), seq=None):
        self.frames, self.free_on, self.calls = frames, set(free_on), []
        self.seq = list(seq) if seq is not None else None          # exact frames to deliver before hanging
        self.freed = threading.Event()
        self.closed = False

    def read(self):
        if self.seq is not None and self.seq:
            return self.seq.pop(0)
        if self.seq is None and self.frames > 0:
            self.frames -= 1
            return np.zeros(voice.FRAME, dtype=np.int16)
        self.freed.wait(30)
        raise OSError("stream aborted")

    def abort(self):
        self.calls.append("abort")
        if "abort" in self.free_on:
            self.freed.set()

    def close(self):
        self.calls.append("close")
        self.closed = True
        if "close" in self.free_on:
            self.freed.set()


def _threaded_engine(factory):
    return voice.VoiceEngine(bus.NullBridge(), {}, stream_factory=factory, model_factory=lambda n: FakeModel(),
                             vad_factory=FakeVad, stt=FakeStt(), battery_probe=lambda: None, retry_s=0.01)


def test_a_frozen_stream_is_reopened_by_the_watchdog_within_10_seconds(monkeypatch, health_calls):
    """Roadmap N7: killing the voice thread's stream (test hook) reopens it. The real clock, shrunk limits."""
    monkeypatch.setattr(voice, "MIC_STALL_S", 0.3)
    monkeypatch.setattr(voice, "MIC_RESTART_S", 3.0)
    mics = []

    def factory():
        mic = _HangingMic() if not mics else FakeMic(silence(100_000), lambda: None)
        mics.append(mic)
        return mic

    eng = _threaded_engine(factory)
    t0 = time.monotonic()
    eng.start()
    try:
        assert wait_for(lambda: len(mics) >= 2, timeout=8)
        assert time.monotonic() - t0 < 5.0 and eng.mic_restarts == 1
        assert mics[0].calls[0] == "abort" and mics[0].closed                    # aborted first, then closed by the loop
        assert eng._epoch == 0                                                   # the same thread did the reopen
        n = eng._model.calls
        assert wait_for(lambda: eng._model.calls > n + 5)                        # frames flow again
        assert wait_for(lambda: health_calls and health_calls[-1] == ("voice", True, ""))
        assert ("voice", False, "microphone stalled; reopening") in health_calls
    finally:
        eng.shutdown()
    assert eng._watchdog is None


def test_a_thread_stuck_in_the_driver_is_replaced(monkeypatch):
    monkeypatch.setattr(voice, "MIC_STALL_S", 0.2)
    monkeypatch.setattr(voice, "MIC_RESTART_S", 0.7)
    mics = []

    def factory():
        mic = _HangingMic(free_on=()) if not mics else FakeMic(silence(100_000), lambda: None)   # abort frees nothing
        mics.append(mic)
        return mic

    eng = _threaded_engine(factory)
    eng.start()
    try:
        assert wait_for(lambda: eng._stream is not None)
        old = eng._thread
        assert wait_for(lambda: len(mics) >= 2, timeout=8)
        assert eng._epoch == 1 and eng._thread is not old and old.is_alive()      # the stuck thread is abandoned
        assert mics[0].calls[0] == "abort"
        assert wait_for(lambda: eng._model.calls > 10)                            # the new thread reuses the loaded model
        mics[0].freed.set()                                                       # the driver finally lets go
        old.join(5)
        assert not old.is_alive()                                                 # the old thread left quietly
        assert eng._stream is mics[1] and not mics[1].closed                      # without closing the new stream
        n = eng._model.calls
        assert wait_for(lambda: eng._model.calls > n + 5)
    finally:
        eng.shutdown()


def test_a_replaced_thread_stuck_mid_command_leaves_quietly_instead_of_spinning(monkeypatch):
    """The driver hangs while a command is being recorded, the thread is replaced, then the driver lets go: the old
    thread must end its command and exit, not read the new stream or spin."""
    monkeypatch.setattr(voice, "MIC_STALL_S", 0.2)
    monkeypatch.setattr(voice, "MIC_RESTART_S", 0.7)
    mics = []
    submitted = []
    readers = set()                                                              # threads that read the new stream

    class TaggedMic(FakeMic):
        def read(self):
            readers.add(threading.current_thread())
            return super().read()

    def factory():
        mic = (_HangingMic(free_on=(), seq=silence(2) + wake() + silence(1)) if not mics
               else TaggedMic(silence(100_000), lambda: None))
        mics.append(mic)
        return mic

    eng = _threaded_engine(factory)
    eng._submit = submitted.append
    eng.start()
    try:
        assert wait_for(lambda: eng.wakes == 1)                                  # the wake word fired, recording began
        old = eng._thread
        assert wait_for(lambda: eng._epoch == 1 and len(mics) >= 2, timeout=8)
        new_mic = mics[1]
        mics[0].freed.set()
        old.join(5)
        assert not old.is_alive()                                                # left; no busy loop on the new stream
        assert old not in readers                                                # and never read the new stream
        assert submitted == [] and eng.wakes == 1
        assert eng._stream is new_mic and not new_mic.closed
        assert wait_for(lambda: eng._model.calls > 20)
    finally:
        eng.shutdown()


def test_a_stream_factory_that_never_returns_is_replaced_too(monkeypatch):
    monkeypatch.setattr(voice, "MIC_RESTART_S", 0.5)
    gate = threading.Event()
    calls, late = [], []

    def factory():
        calls.append(1)
        if len(calls) == 1:
            gate.wait(30)                                                         # the driver hangs while opening
            mic = FakeMic(silence(10), lambda: None)
            late.append(mic)
            return mic
        return FakeMic(silence(100_000), lambda: None)

    eng = _threaded_engine(factory)
    eng.start()
    try:
        assert wait_for(lambda: eng._opening_since is not None)
        old = eng._thread
        assert wait_for(lambda: len(calls) >= 2, timeout=8)
        assert eng._epoch == 1 and eng._thread is not old
        gate.set()                                                                # the hung open finally returns
        assert wait_for(lambda: late and late[0].closed)                          # its stale stream is closed, not used
        old.join(5)
        assert not old.is_alive() and eng._stream is not late[0]
    finally:
        eng.shutdown()


def test_the_watchdog_thread_sleeps_when_there_is_nothing_to_watch():
    """Muted or no microphone: the watchdog does not poll (one check at start, then a long sleep)."""
    eng = _watch_engine([0.0])
    checks = []
    real = eng.check_mic
    eng.check_mic = lambda: (checks.append(1), real())[1]
    eng._watchdog = threading.Thread(target=eng._watchdog_loop, daemon=True)
    eng._watchdog.start()
    time.sleep(0.6)
    eng.stop()
    eng._watchdog.join(3)
    assert len(checks) <= 2 and not eng._watchdog.is_alive()


def test_module_start_fails_soft_and_set_muted_without_engine(monkeypatch):
    seen = []
    b = bus.NullBridge()
    b.mic_muted_changed.connect(seen.append)
    monkeypatch.setattr(bus, "_bridge", b)
    monkeypatch.setattr(voice, "_engine", None)
    voice.set_muted(True)                                            # no engine: still tells the UI
    assert seen == [True]
    voice.set_muted(False)

    def boom(*a, **k):
        raise RuntimeError("sounddevice exploded")

    monkeypatch.setattr(voice, "VoiceEngine", boom)
    voice.start(b, {"voice": {}})                                    # must not raise
    assert voice._engine is None
    voice.shutdown()


# ====================================================================== TTS (single owner thread)

class FakeTtsEngine:
    """Implements the slice of pyttsx3 that tts.py drives. Records which thread touched it."""

    def __init__(self, ticks=1):
        self.threads: set[int] = set()
        self.started: list[str] = []
        self.spoken: list[str] = []
        self.stopped = 0
        self.ticks = ticks
        self._cb = None
        self._pending = None
        self._n = 0

    def _t(self):
        self.threads.add(threading.get_ident())

    def connect(self, topic, cb):
        self._t()
        self._cb = cb

    def startLoop(self, use_driver=True):
        self._t()

    def say(self, text):
        self._t()
        self.started.append(text)
        self._pending, self._n = text, 0

    def iterate(self):
        self._t()
        if self._pending is not None:
            self._n += 1
            if self._n >= self.ticks:
                self.spoken.append(self._pending)
                self._pending = None
                self._cb(name=None, completed=True)

    def stop(self):
        self._t()
        self.stopped += 1
        if self._pending is not None:
            self._pending = None
            self._cb(name=None, completed=False)

    def endLoop(self):
        self._t()


@pytest.fixture()
def speaker():
    made = []

    def make(ticks=1):
        eng = FakeTtsEngine(ticks)
        bridge = bus.NullBridge()
        states = []
        bridge.state_changed.connect(states.append)
        sp = tts._Speaker(engine_factory=lambda: eng)
        sp.start(bridge)
        assert sp.wait_ready(3)
        made.append(sp)
        return sp, eng, bridge, states

    yield make
    for sp in made:
        sp.shutdown()


def test_tts_speaks_in_queue_order_on_one_owner_thread(speaker):
    sp, eng, bridge, states = speaker()
    for t in ("One.", "Two.", "Three.", "Four."):
        sp.speak(t)
    assert wait_for(lambda: len(eng.spoken) == 4)
    assert eng.spoken == ["One.", "Two.", "Three.", "Four."]
    assert eng.threads == {sp.thread_ident} and threading.get_ident() not in eng.threads


def test_tts_connected_to_bridge_say_and_state_signals(speaker):
    sp, eng, bridge, states = speaker()
    bridge.say.emit("Opened it")
    assert wait_for(lambda: states == ["speaking", "idle"])
    assert eng.spoken == ["Opened it"]


def test_tts_state_idle_only_after_queue_drains(speaker):
    sp, eng, bridge, states = speaker()
    for t in ("A one.", "B two.", "C three."):
        sp.speak(t)
    assert wait_for(lambda: states.count("idle") == 1)
    assert states == ["speaking", "idle"]                            # one speaking..idle span for the burst


def test_tts_speak_from_many_threads_is_safe(speaker):
    sp, eng, bridge, states = speaker()
    texts = {f"Thread {i} line {j}." for i in range(6) for j in range(4)}
    errors = []

    def worker(i):
        try:
            for j in range(4):
                sp.speak(f"Thread {i} line {j}.")
        except Exception as e:  # pragma: no cover
            errors.append(e)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert wait_for(lambda: len(eng.spoken) == len(texts), timeout=10)
    assert not errors and set(eng.spoken) == texts and len(eng.spoken) == len(texts)   # none lost or doubled
    assert eng.threads == {sp.thread_ident}


def test_tts_stop_speaking_drains_the_queue_and_cuts_the_current_line(speaker):
    sp, eng, bridge, states = speaker(ticks=1000)                    # each line would take ~30 s
    for i in range(5):
        sp.speak(f"A very long line number {i}.")
    assert wait_for(lambda: len(eng.started) == 1)
    sp.stop_speaking()
    assert wait_for(lambda: eng.stopped == 1)
    assert sp._q.empty()
    time.sleep(0.4)
    assert eng.started == ["A very long line number 0."] and eng.spoken == []
    assert states == ["speaking"]                                    # interrupter owns the state: no late "idle"
    assert eng.threads == {sp.thread_ident}                          # engine.stop() ran on the owner thread
    eng.ticks = 1
    sp.speak("Back to normal.")                                      # still usable after a stop
    assert wait_for(lambda: eng.spoken == ["Back to normal."])


def test_tts_stop_when_idle_is_harmless(speaker):
    sp, eng, bridge, states = speaker()
    sp.stop_speaking()
    sp.stop_speaking()
    sp.speak("Hello there")
    assert wait_for(lambda: eng.spoken == ["Hello there"])
    assert eng.stopped == 0


def test_tts_stop_from_many_threads_while_speaking(speaker):
    sp, eng, bridge, states = speaker(ticks=3)
    stop = threading.Event()

    def spam_speak():
        i = 0
        while not stop.is_set():
            sp.speak(f"line {i}")
            i += 1
            time.sleep(0.001)

    def spam_stop():
        while not stop.is_set():
            sp.stop_speaking()
            time.sleep(0.005)

    ts = [threading.Thread(target=f) for f in (spam_speak, spam_speak, spam_stop)]
    [t.start() for t in ts]
    time.sleep(0.6)
    stop.set()
    [t.join() for t in ts]
    sp.stop_speaking()
    assert eng.threads == {sp.thread_ident}
    sp.speak("final words")
    assert wait_for(lambda: "final words" in eng.spoken)


def test_tts_duplicate_within_a_second_is_spoken_once(speaker):
    sp, eng, bridge, states = speaker()
    sp.speak("Done, volume 30")
    sp.speak("Done, volume 30")                                      # core + reply fn both emit the same text
    assert wait_for(lambda: len(eng.spoken) >= 1)
    time.sleep(0.3)
    assert eng.spoken == ["Done, volume 30"]


def test_tts_quiet_mode_for_fullscreen(speaker):
    sp, eng, bridge, states = speaker()
    sp.set_quiet(True)
    sp.speak("You will not hear this")
    time.sleep(0.4)
    assert eng.spoken == []
    sp.set_quiet(False)
    sp.speak("Now you do")
    assert wait_for(lambda: eng.spoken == ["Now you do"])


def test_tts_engine_failure_is_soft(caplog):
    def broken():
        raise RuntimeError("no SAPI voices")

    sp = tts._Speaker(engine_factory=broken)
    with caplog.at_level(logging.ERROR, logger="zynx.tts"):
        sp.start(bus.NullBridge())
        assert not sp.wait_ready(3)
    sp.speak("hello")                                                # no-op, no exception
    sp.stop_speaking()
    sp.shutdown()
    assert any("unavailable" in r.getMessage() for r in caplog.records)


def test_tts_shutdown_stops_the_thread(speaker):
    sp, eng, bridge, states = speaker()
    t = sp._thread
    sp.shutdown()
    assert not t.is_alive()


def test_tts_dropped_utterance_still_ends_speaking_with_a_delayed_idle(speaker):
    """The core sets the mascot to "speaking" and waits for TTS to say "idle": a dropped line must not strand it."""
    sp, eng, bridge, states = speaker()
    sp.set_quiet(True)
    bridge.say.emit("Opened Notepad")                                # dropped: fullscreen quiet mode
    assert states == []                                              # not synchronously (the core's "speaking" comes after)
    assert wait_for(lambda: states == ["idle"], timeout=3)
    assert eng.spoken == []


def test_tts_duplicate_drop_does_not_send_idle_while_the_first_is_still_speaking(speaker):
    sp, eng, bridge, states = speaker(ticks=40)                     # ~1.2 s per line
    sp.speak("Same line twice")
    sp.speak("Same line twice")
    time.sleep(0.8)                                                  # longer than IDLE_AFTER_DROP_S
    assert states == ["speaking"]                                    # no early idle
    assert wait_for(lambda: states == ["speaking", "idle"], timeout=5)
    assert eng.spoken == ["Same line twice"]


def test_tts_without_an_engine_still_ends_speaking(caplog):
    def broken():
        raise RuntimeError("no SAPI voices")

    bridge = bus.NullBridge()
    states = []
    bridge.state_changed.connect(states.append)
    sp = tts._Speaker(engine_factory=broken)
    with caplog.at_level(logging.ERROR, logger="zynx.tts"):
        sp.start(bridge)
        assert not sp.wait_ready(3)
    assert wait_for(lambda: sp._thread is not None and not sp._thread.is_alive())
    sp.speak("hello")
    assert wait_for(lambda: states == ["idle"], timeout=3)
    sp.shutdown()


def test_speakable_truncates_long_text_to_first_sentences():
    long = "First sentence here. " + "Another sentence of filler words goes here. " * 30
    out = tts.speakable(long)
    assert out.startswith("First sentence here.") and len(out) <= tts.SPEAK_CHARS + 20
    assert out.endswith(".")
    assert tts.speakable("Short one.") == "Short one."
    assert tts.speakable("Hello **bold** and `code` see https://example.com/a/b.") == "Hello bold and code see a link."
    one_word = tts.speakable("x" * 900)
    assert len(one_word) <= tts.SPEAK_CHARS + 20
    assert tts.speakable("   ") == ""


# ====================================================================== hotkey

def test_hotkey_fire_calls_pause_and_cancel(monkeypatch):
    calls = []
    monkeypatch.setattr(bus, "pause_and_cancel", lambda reason: calls.append(reason))
    hotkey._fire()
    assert calls == ["hotkey"]


def test_hotkey_fire_still_cancels_when_safety_fails(monkeypatch):
    cancelled = []

    def boom(reason):
        raise NotImplementedError("safety stub")

    monkeypatch.setattr(bus, "pause_and_cancel", boom)
    monkeypatch.setattr(bus, "cancel_current", lambda: cancelled.append(1))
    hotkey._fire()                                                   # must not raise
    assert cancelled == [1]


def test_hotkey_register_message_loop_unregister_round_trip(monkeypatch):
    calls = []
    monkeypatch.setattr(bus, "pause_and_cancel", lambda reason: calls.append(reason))
    hotkey.start()
    try:
        if not hotkey.is_active():
            pytest.skip("Ctrl+Alt+Shift+K is held by another program here (soft failure path was exercised)")
        assert hotkey._simulate_press()                              # what Windows posts on the key press
        assert wait_for(lambda: calls == ["hotkey"])
    finally:
        hotkey.stop()
    assert not hotkey.is_active() and hotkey._thread is None
    hotkey.start()                                                   # key is free again => re-register works
    try:
        assert hotkey.is_active()
    finally:
        hotkey.stop()


def test_hotkey_taken_key_fails_soft(caplog):
    first = threading.Event()
    hotkey.start(on_hotkey=lambda: None)
    if not hotkey.is_active():
        pytest.skip("key not available")
    try:
        with caplog.at_level(logging.WARNING, logger="zynx.hotkey"):
            ready = threading.Event()
            saved = (hotkey._thread_id, hotkey._active)
            t = threading.Thread(target=hotkey._run, args=(ready, lambda: None), daemon=True)
            t.start()
            assert ready.wait(3)
            t.join(3)                                                # second registration thread exits at once
            hotkey._thread_id, hotkey._active = saved
        assert any("unavailable" in r.getMessage() for r in caplog.records)
    finally:
        hotkey.stop()
        first.set()


# ====================================================================== autostart

def test_autostart_creates_reads_and_removes_shortcut_in_a_temp_dir(tmp_path):
    real = autostart.shortcut_path()
    real_before = real.exists()
    lnk = autostart.install(tmp_path)
    assert lnk == tmp_path / "Zynx.lnk" and autostart.is_installed(tmp_path)
    tgt = autostart.read_target(tmp_path)
    assert tgt is not None
    exe, args = tgt
    assert exe.lower().endswith("pythonw.exe") and "main.py" in args and str(ROOT).lower() in args.lower()
    assert autostart.uninstall(tmp_path) is True
    assert not autostart.is_installed(tmp_path) and autostart.uninstall(tmp_path) is False
    assert real.exists() == real_before                              # the real Startup folder was never touched


def test_autostart_install_replaces_a_legacy_jarvis_shortcut(tmp_path):
    legacy = tmp_path / "Jarvis.lnk"
    legacy.write_bytes(b"old shortcut")
    other = tmp_path / "Other.lnk"
    other.write_bytes(b"not ours")
    lnk = autostart.install(tmp_path)
    assert lnk == tmp_path / "Zynx.lnk" and lnk.exists()
    assert not legacy.exists()                                       # the stale shortcut would start a second copy
    assert other.exists()                                            # nothing else in the Startup folder is touched
    assert autostart.install(tmp_path) == lnk and lnk.exists()       # idempotent with no legacy file left


def test_autostart_legacy_shortcut_survives_a_failed_install(tmp_path, monkeypatch):
    legacy = tmp_path / "Jarvis.lnk"
    legacy.write_bytes(b"old shortcut")

    def boom(*a, **k):
        raise OSError("no shortcut for you")

    monkeypatch.setattr(autostart, "_create_with_pywin32", boom)
    monkeypatch.setattr(autostart, "_create_with_vbscript", boom)
    with pytest.raises(OSError):
        autostart.install(tmp_path)
    assert legacy.exists()                                           # only removed once the new one exists


def test_autostart_uninstall_removes_both_names(tmp_path):
    (tmp_path / "Jarvis.lnk").write_bytes(b"old")
    assert autostart.uninstall(tmp_path) is True                     # a legacy shortcut alone still counts
    assert not (tmp_path / "Jarvis.lnk").exists()
    (tmp_path / "Jarvis.lnk").write_bytes(b"old")
    (tmp_path / "Zynx.lnk").write_bytes(b"new")
    assert autostart.uninstall(tmp_path) is True
    assert not (tmp_path / "Jarvis.lnk").exists() and not (tmp_path / "Zynx.lnk").exists()
    assert autostart.uninstall(tmp_path) is False


def test_autostart_vbscript_fallback(tmp_path):
    exe, args, cwd = autostart.target()
    script = autostart.vbs_script(tmp_path / "x.lnk", exe, args, cwd)
    assert "WScript.Shell" in script and "CreateShortcut" in script and exe in script
    assert '""' in script                                            # embedded quotes are VBScript-escaped
    autostart.install(tmp_path, force_vbs=True)
    assert autostart.is_installed(tmp_path)
    tgt = autostart.read_target(tmp_path)
    assert tgt is None or tgt[0].lower().endswith("pythonw.exe")


def test_autostart_startup_dir_is_the_user_startup_folder():
    assert str(autostart.startup_dir()).endswith(r"Microsoft\Windows\Start Menu\Programs\Startup")


def test_autostart_cli_status_is_read_only(capsys, monkeypatch):
    fake = FakeSchtasks(returncode=1)                                 # no scheduled task; and schtasks is never really run
    monkeypatch.setattr(autostart, "_run_schtasks", fake)
    before = autostart.is_installed()
    assert autostart.main(["--status"]) == 0
    assert "installed" in capsys.readouterr().out
    assert autostart.main(["--bogus"]) == 2
    assert autostart.is_installed() == before
    assert all(c[0] == "/Query" for c in fake.calls)                  # --status only ever asks


# ---------------------------------------------------------------- Task Scheduler task with restart on failure (M5)
# Nothing below installs anything: schtasks is replaced by FakeSchtasks and the Startup folder by tmp_path.

class FakeSchtasks:
    """Stands in for autostart._run_schtasks: records the arguments and the XML file given to /Create."""

    def __init__(self, returncode=0, stderr=""):
        self.returncode, self.stderr, self.calls, self.xml_bytes, self.xml_path = returncode, stderr, [], None, None

    def __call__(self, args):
        self.calls.append(list(args))
        if "/XML" in args:                                            # the file is temporary: read it now
            self.xml_path = Path(args[args.index("/XML") + 1])
            self.xml_bytes = self.xml_path.read_bytes()
        return subprocess.CompletedProcess(["schtasks.exe", *args], self.returncode, "", self.stderr)


@pytest.fixture()
def startup(tmp_path, monkeypatch):
    """A fake Startup folder, so nothing touches the real one."""
    d = tmp_path / "Startup"
    d.mkdir()
    monkeypatch.setattr(autostart, "startup_dir", lambda: d)
    return d


def _task_tree(xml: str):
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml.replace('encoding="UTF-16"', 'encoding="UTF-8"'))
    ns = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    return root, lambda path: root.find(path, ns)


def test_the_task_restarts_zynx_on_failure_every_minute_up_to_three_times():
    root, find = _task_tree(autostart.task_xml())
    assert find("t:Settings/t:RestartOnFailure/t:Interval").text == "PT1M"
    assert find("t:Settings/t:RestartOnFailure/t:Count").text == "3"
    assert find("t:Settings/t:ExecutionTimeLimit").text == "PT0S"          # never killed for running too long
    assert find("t:Settings/t:MultipleInstancesPolicy").text == "IgnoreNew"
    assert find("t:Settings/t:DisallowStartIfOnBatteries").text == "false"  # a laptop on battery still gets Zynx
    assert find("t:Settings/t:StopIfGoingOnBatteries").text == "false"
    assert find("t:Triggers/t:LogonTrigger") is not None
    assert find("t:Principals/t:Principal/t:RunLevel").text == "LeastPrivilege"   # no admin rights
    assert find("t:Principals/t:Principal/t:LogonType").text == "InteractiveToken"
    assert find("t:Triggers/t:LogonTrigger/t:UserId").text == find("t:Principals/t:Principal/t:UserId").text
    exe, args, cwd = autostart.target()
    assert find("t:Actions/t:Exec/t:Command").text == exe and exe.lower().endswith(("pythonw.exe", "python.exe"))
    assert find("t:Actions/t:Exec/t:Arguments").text == args and args.strip('"').endswith("main.py")
    assert find("t:Actions/t:Exec/t:WorkingDirectory").text == cwd == str(ROOT)
    assert autostart.TASK_RESTART_INTERVAL == "PT1M" and autostart.TASK_RESTART_COUNT == 3


def test_task_xml_escapes_the_user_name():
    _root, find = _task_tree(autostart.task_xml(user='PC\\a&b <c>'))
    assert find("t:Triggers/t:LogonTrigger/t:UserId").text == 'PC\\a&b <c>'


def test_building_the_task_xml_runs_nothing(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no process may be started just to build the task definition")

    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    assert "<RestartOnFailure>" in autostart.task_xml() and autostart.task_user()


def test_install_task_hands_schtasks_a_utf16_file_and_cleans_it_up():
    fake = FakeSchtasks()
    autostart.install_task(fake)
    assert fake.calls == [["/Create", "/TN", "Zynx", "/XML", str(fake.xml_path), "/F"]]
    assert fake.xml_bytes[:2] in (b"\xff\xfe", b"\xfe\xff")              # UTF-16 with a byte order mark
    assert fake.xml_bytes.decode("utf-16").replace(chr(13) + chr(10), chr(10)) == autostart.task_xml()   # text mode adds CRs
    assert not fake.xml_path.exists()                                    # the temporary file is gone


def test_install_task_failure_carries_schtasks_message():
    with pytest.raises(autostart.TaskError, match="ERROR: Access is denied."):
        autostart.install_task(FakeSchtasks(returncode=1, stderr="ERROR: Access is denied.\r\n"))

    def missing(args):
        raise FileNotFoundError("schtasks.exe")

    with pytest.raises(autostart.TaskError, match="FileNotFoundError"):
        autostart.install_task(missing)


def test_install_startup_replaces_the_startup_shortcuts_with_the_task(startup):
    (startup / autostart.SHORTCUT_NAME).write_bytes(b"lnk")
    (startup / autostart.LEGACY_SHORTCUT_NAME).write_bytes(b"old")
    fake = FakeSchtasks()
    msg = autostart.install_startup(fake)
    assert "scheduled task Zynx" in msg and "up to 3 times" in msg
    assert list(startup.iterdir()) == []                                  # Zynx starts once, not twice
    assert [c[0] for c in fake.calls] == ["/Create"]


def test_install_startup_falls_back_to_the_shortcut_when_the_task_cannot_be_made(startup):
    msg = autostart.install_startup(FakeSchtasks(returncode=1, stderr="ERROR: Access is denied.\r\n"))
    assert (startup / autostart.SHORTCUT_NAME).exists()                   # still starts at login
    assert "NOT restarted after a crash" in msg and "Access is denied" in msg


def test_cli_install_uninstall_and_status_with_the_task(startup, monkeypatch, capsys):
    fake = FakeSchtasks()
    monkeypatch.setattr(autostart, "_run_schtasks", fake)
    assert autostart.main(["--install"]) == 0
    assert "installed: scheduled task Zynx" in capsys.readouterr().out
    assert autostart.main(["--status"]) == 0
    assert "scheduled task Zynx (restarts after a crash: 3 tries, 1 minute apart)" in capsys.readouterr().out
    (startup / autostart.SHORTCUT_NAME).write_bytes(b"lnk")
    assert autostart.main(["--uninstall"]) == 0
    assert capsys.readouterr().out.strip() == "removed" and not (startup / autostart.SHORTCUT_NAME).exists()
    assert [c[0] for c in fake.calls] == ["/Create", "/Query", "/Delete"]
    assert ["/Delete", "/TN", "Zynx", "/F"] in fake.calls
    monkeypatch.setattr(autostart, "_run_schtasks", FakeSchtasks(returncode=1))
    assert autostart.main(["--uninstall"]) == 0
    assert capsys.readouterr().out.strip() == "was not installed"
