"""Tests for tts.py's piper backend and SAPI fallback. No speakers: the piper voice, the
sounddevice output stream and the pyttsx3 engine are fakes. The SAPI-only behaviour is covered in test_voice.py."""
from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bus  # noqa: E402
import tts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SR = 22050


def wait_for(cond, timeout=5.0, step=0.01) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(step)
    return cond()


# ====================================================================== fakes

class FakeVoice:
    """Stands in for tts.PiperVoice: 10 ms of audio per character, optional delays and failures."""

    loads = 0

    def __init__(self, path, delay_s=0.0, fail_on=None):
        FakeVoice.loads += 1
        self.path, self.sample_rate, self.name = path, SR, Path(path).stem
        self.delay_s, self.fail_on = delay_s, fail_on
        self.calls: list[tuple[str, float, int]] = []
        self.closed = False

    def synthesize(self, text):
        self.calls.append((text, time.monotonic(), threading.get_ident()))
        if self.fail_on and self.fail_on in text:
            raise RuntimeError("onnx exploded")
        if self.delay_s:
            time.sleep(self.delay_s)
        return np.full(int(len(text) * 0.01 * SR), 1000, dtype=np.int16)

    def close(self):
        self.closed = True


class FakeStream:
    """A sounddevice.OutputStream that pulls audio `speed` times faster than real time from a thread."""

    made: list["FakeStream"] = []

    def __init__(self, sample_rate, callback, speed=20.0, block=512, refuse_rates=()):
        if sample_rate in refuse_rates:
            raise RuntimeError(f"Invalid sample rate {sample_rate}")
        self.sample_rate, self.callback, self.speed, self.block = sample_rate, callback, speed, block
        self.played = 0                     # non-zero samples output
        self.zeros_after_audio = 0
        self.first_nonzero_at = None
        self.started = self.stopped = self.aborted = self.closed = False
        self._run = threading.Event()
        FakeStream.made.append(self)

    def start(self):
        self.started = True
        self._run.set()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        out = np.zeros((self.block, 1), dtype=np.int16)
        while self._run.is_set():
            self.callback(out, self.block, None, None)
            nz = int(np.count_nonzero(out))
            if nz and self.first_nonzero_at is None:
                self.first_nonzero_at = time.monotonic()
            self.played += nz
            time.sleep(self.block / self.sample_rate / self.speed)

    def stop(self):
        self.stopped = True
        self._run.clear()

    def abort(self):
        self.aborted = True
        self._run.clear()

    def close(self):
        self.closed = True
        self._run.clear()


class FakeSapi:
    """The slice of pyttsx3 tts.py drives, topic-aware (started- and finished-utterance)."""

    def __init__(self):
        self.cbs, self.spoken, self.threads = {}, [], set()
        self._pending = None

    def connect(self, topic, cb):
        self.cbs[topic] = cb

    def startLoop(self, use_driver=True):
        self.threads.add(threading.get_ident())

    def say(self, text):
        self.threads.add(threading.get_ident())
        self._pending = text
        if "started-utterance" in self.cbs:
            self.cbs["started-utterance"](name=None)

    def iterate(self):
        if self._pending is not None:
            self.spoken.append(self._pending)
            self._pending = None
            self.cbs["finished-utterance"](name=None, completed=True)

    def stop(self):
        self._pending = None
        self.cbs["finished-utterance"](name=None, completed=False)

    def endLoop(self):
        pass


@pytest.fixture()
def voice_file(tmp_path):
    p = tmp_path / "en_US-test-medium.onnx"
    p.write_bytes(b"onnx")
    Path(f"{p}.json").write_text("{}", encoding="utf-8")
    return p


@pytest.fixture()
def rig(voice_file):
    """Build a piper-backed _Speaker with fakes; yields a factory."""
    made = []

    def make(voice_kw=None, stream_kw=None, unload_after_s=60.0, piper_path=voice_file, sapi_ok=True,
             piper_factory=None):
        FakeVoice.loads = 0
        FakeStream.made.clear()
        voices, sapis = [], []

        def vf(path):
            v = FakeVoice(path, **(voice_kw or {}))
            voices.append(v)
            return v

        def sf():
            if not sapi_ok:
                raise RuntimeError("no SAPI voices")
            s = FakeSapi()
            sapis.append(s)
            return s

        def pf(sr):
            return tts.AudioPlayer(sr, stream_factory=lambda rate, cb: FakeStream(rate, cb, **(stream_kw or {})))

        bridge = bus.NullBridge()
        states = []
        bridge.state_changed.connect(states.append)
        sp = tts._Speaker(engine_factory=sf, backend="piper", piper_path=piper_path,
                          piper_factory=piper_factory or vf, player_factory=pf, unload_after_s=unload_after_s)
        sp.start(bridge)
        made.append(sp)
        return sp, voices, sapis, states

    yield make
    for sp in made:
        sp.shutdown()


# ====================================================================== sentence splitting

@pytest.mark.parametrize("text,expected", [
    ("Done, volume 30.", ["Done, volume 30."]),
    ("Done. Volume 30.", ["Done. Volume 30."]),                        # two tiny bits stay one breath
    ("Your next meeting is at three. I've set a reminder for ten minutes before.",
     ["Your next meeting is at three.", "I've set a reminder for ten minutes before."]),
    ("Okay. The weather in Pune is 31 degrees and sunny. Take water!",      # a short first bit starts sooner
     ["Okay.", "The weather in Pune is 31 degrees and sunny.", "Take water!"]),
    ("It is done. Ok. Now the next part of the reply.", ["It is done. Ok.", "Now the next part of the reply."]),
    ("All set for you now. Ok. Now the next part.", ["All set for you now.", "Ok. Now the next part."]),
    ("First line of it\nsecond line of it", ["First line of it", "second line of it"]),
    ("Hi\nthere", ["Hi there"]),
    ("", []), ("   ", []),
    ("Version 3.5 is out. Update now?", ["Version 3.5 is out.", "Update now?"]),
])
def test_split_sentences(text, expected):
    assert tts.split_sentences(text) == expected


def test_split_keeps_every_word():
    text = "One. Two three. Four five six. Seven eight nine ten. Eleven."
    assert " ".join(tts.split_sentences(text)).split() == text.split()


# ====================================================================== backend selection and fallback

def test_piper_is_used_when_the_voice_file_exists_and_sapi_is_never_built(rig):
    sp, voices, sapis, states = rig()
    assert sp.wait_ready(3) and sp.backend == "piper"
    assert voices == [] and sapis == []                               # lazy: nothing loaded at start
    sp.speak("Done, volume 30.")
    assert wait_for(lambda: states == ["speaking", "idle"])
    assert [c[0] for c in voices[0].calls] == ["Done, volume 30."]
    assert FakeStream.made[0].played > 0 and sapis == []
    assert all(c[2] == sp.thread_ident for c in voices[0].calls)       # synthesis on the TTS thread


def test_missing_voice_file_falls_back_to_sapi_with_one_log_line(rig, tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="zynx.tts"):
        sp, voices, sapis, states = rig(piper_path=tmp_path / "en_US-missing-medium.onnx")
        assert sp.wait_ready(3) and sp.backend == "sapi"
        sp.speak("Hello there")
        assert wait_for(lambda: sapis and sapis[0].spoken == ["Hello there"])
    assert voices == []
    warns = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warns) == 1 and "not found" in warns[0].getMessage()


def test_piper_load_failure_falls_back_to_sapi_once(rig, caplog):
    def broken(path):
        raise RuntimeError("bad model file")

    with caplog.at_level(logging.WARNING, logger="zynx.tts"):
        sp, voices, sapis, states = rig(piper_factory=broken)
        sp.speak("First reply.")
        assert wait_for(lambda: sapis and sapis[0].spoken == ["First reply."])
        sp.speak("Second reply.")
        assert wait_for(lambda: sapis[0].spoken == ["First reply.", "Second reply."])
    assert sp.backend == "sapi"
    fails = [r for r in caplog.records if "piper text to speech failed" in r.getMessage()]
    assert len(fails) == 1                                            # one log line, not one per reply


def test_piper_synth_failure_mid_reply_speaks_the_rest_with_sapi(rig):
    sp, voices, sapis, states = rig(voice_kw={"fail_on": "Second"})
    sp.speak("The first sentence is fine. Second sentence breaks the model.")
    assert wait_for(lambda: sapis and sapis[0].spoken == ["Second sentence breaks the model."])
    assert voices[0].closed and sp.backend == "sapi"
    assert FakeStream.made[0].played > 0                               # the first sentence was heard via piper


def test_audio_device_failure_falls_back_to_sapi(rig, monkeypatch):
    monkeypatch.setattr(tts, "_device_default_rate", lambda: 44100.0)
    sp, voices, sapis, states = rig(stream_kw={"refuse_rates": (SR, 44100, 48000)})
    sp.speak("Can you hear me?")
    assert wait_for(lambda: sapis and sapis[0].spoken == ["Can you hear me?"])


def test_device_refusing_the_voice_rate_gets_resampled_audio(rig, monkeypatch):
    monkeypatch.setattr(tts, "_device_default_rate", lambda: 48000.0)
    sp, voices, sapis, states = rig(stream_kw={"refuse_rates": (SR,)})
    sp.speak("Resample me please.")
    assert wait_for(lambda: states == ["speaking", "idle"])
    st = FakeStream.made[-1]
    assert st.sample_rate == 48000 and sapis == []
    expected = int(len("Resample me please.") * 0.01 * SR * 48000 / SR)
    assert abs(st.played - expected) < 50


def test_no_backend_at_all_still_ends_speaking(rig, tmp_path):
    sp, voices, sapis, states = rig(piper_path=tmp_path / "missing.onnx", sapi_ok=False)
    assert not sp.wait_ready(3) and sp.backend == "none"
    assert wait_for(lambda: not sp._thread.is_alive())
    sp.speak("hello")
    assert wait_for(lambda: states == ["idle"], timeout=3)


# ====================================================================== lazy load / unload

def test_voice_loads_on_first_reply_and_unloads_after_idle(rig, caplog):
    with caplog.at_level(logging.INFO, logger="zynx.tts"):
        sp, voices, sapis, states = rig(unload_after_s=0.4)
        assert FakeVoice.loads == 0
        sp.speak("One.")
        sp.speak("Two two.")
        assert wait_for(lambda: len(voices) == 1 and len(voices[0].calls) == 2)
        assert FakeVoice.loads == 1 and sp.piper_loads == 1           # loaded once for both
        assert wait_for(lambda: sp._piper is None, timeout=3)          # unloaded after 0.4 s idle
        assert voices[0].closed
        sp.speak("Three.")
        assert wait_for(lambda: len(voices) == 2 and voices[1].calls)  # reloaded on demand
    assert sp.piper_loads == 2
    assert any("unloaded after" in r.getMessage() for r in caplog.records)


def test_unload_voice_request_frees_it_now(rig):
    sp, voices, sapis, states = rig(unload_after_s=3600)
    sp.speak("Load it.")
    assert wait_for(lambda: states == ["speaking", "idle"])
    assert sp._piper is not None
    sp.unload_voice()
    assert wait_for(lambda: sp._piper is None, timeout=2)


# ====================================================================== interruption (wake word barge-in)

def test_stop_speaking_cuts_audio_at_once_and_drops_the_rest(rig):
    # real time playback (speed 1): the reply would take about 6 s
    sp, voices, sapis, states = rig(stream_kw={"speed": 1.0, "block": 256})
    long = ("This is the first long sentence of the reply. " * 3 + "And here is a second one that follows it. "
            "A third sentence that should never be synthesised at all.")
    sp.speak(long)
    sp.speak("A queued reply that must be dropped.")
    assert wait_for(lambda: FakeStream.made and FakeStream.made[0].played > 0)
    st = FakeStream.made[0]
    t_stop = time.monotonic()
    sp.stop_speaking()
    before = st.played
    time.sleep(0.15)
    assert st.played - before <= 2 * 256                               # silent within about one block
    assert time.monotonic() - t_stop < 1.0
    assert wait_for(lambda: st.aborted and st.closed)                 # device buffer dropped, not drained
    time.sleep(0.3)
    texts = [c[0] for c in voices[0].calls]
    assert "A third sentence that should never be synthesised at all." not in texts
    assert "A queued reply that must be dropped." not in texts
    assert states == ["speaking"]                                     # the interrupter owns the state
    sp.speak("Back again.")
    assert wait_for(lambda: voices[0].calls[-1][0] == "Back again.")


def test_quiet_mode_with_piper(rig):
    sp, voices, sapis, states = rig()
    sp.set_quiet(True)
    sp.speak("You will not hear this.")
    assert wait_for(lambda: states == ["idle"], timeout=3)
    assert voices == []                                               # not even loaded
    sp.set_quiet(False)
    sp.speak("Now you do.")
    assert wait_for(lambda: voices and voices[0].calls and voices[0].calls[0][0] == "Now you do.")


def test_stop_from_another_thread_while_synthesising(rig):
    sp, voices, sapis, states = rig(voice_kw={"delay_s": 0.3}, stream_kw={"speed": 1.0})
    sp.speak("Sentence number one is here. Sentence number two is here. Sentence number three is here.")
    assert wait_for(lambda: voices and len(voices[0].calls) >= 1)
    threading.Thread(target=sp.stop_speaking).start()
    time.sleep(0.8)
    assert len(voices[0].calls) <= 2                                  # stopped between sentences
    assert states == ["speaking"]


# ====================================================================== streaming + latency

def test_first_sentence_plays_while_the_next_is_synthesised(rig):
    sp, voices, sapis, states = rig(voice_kw={"delay_s": 0.25}, stream_kw={"speed": 1.0})
    sp.speak("Your next meeting is at three. I've set a reminder for ten minutes before.")
    assert wait_for(lambda: states == ["speaking", "idle"], timeout=8)
    calls = voices[0].calls
    assert [c[0] for c in calls] == ["Your next meeting is at three.", "I've set a reminder for ten minutes before."]
    st = FakeStream.made[0]
    assert st.first_nonzero_at is not None and st.first_nonzero_at < calls[1][1] + 0.25   # heard before #2 was done


def test_latency_is_logged_for_every_piper_utterance(rig, caplog):
    with caplog.at_level(logging.INFO, logger="zynx.tts"):
        sp, voices, sapis, states = rig(voice_kw={"delay_s": 0.05})
        sp.speak("Done, volume 30.")
        assert wait_for(lambda: states == ["speaking", "idle"])
    lat = sp.last_latency()
    assert lat["backend"] == "piper" and lat["sentences"] == 1 and lat["outcome"] == "done"
    assert lat["first_audio_ms"] is not None and lat["first_audio_ms"] >= lat["first_synth_ms"] >= 40
    assert lat["synth_ms"] >= 40 and lat["audio_s"] > 0
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("tts piper: first audio")]
    assert len(lines) == 1 and "synth" in lines[0]


def test_latency_is_logged_for_sapi_too(rig, tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="zynx.tts"):
        sp, voices, sapis, states = rig(piper_path=tmp_path / "nope.onnx")
        sp.speak("Hello there")
        assert wait_for(lambda: sp.last_latency().get("backend") == "sapi")
    assert sp.last_latency()["first_audio_ms"] is not None
    assert any(r.getMessage().startswith("tts sapi: first audio") for r in caplog.records)


# ====================================================================== AudioPlayer on its own

def test_audio_player_plays_in_order_and_cut_silences():
    p = tts.AudioPlayer(16000, stream_factory=lambda sr, cb: FakeStream(sr, cb, speed=1e9))
    p._stream = type("S", (), {"start": lambda s: None, "stop": lambda s: None, "abort": lambda s: None,
                               "close": lambda s: None})()          # drive the callback by hand
    p.write(np.arange(1, 6, dtype=np.int16))
    p.write(np.arange(6, 9, dtype=np.int16))
    out = np.zeros((4, 1), dtype=np.int16)
    p._callback(out, 4)
    assert out[:, 0].tolist() == [1, 2, 3, 4] and p.first_audio_at is not None
    p._callback(out, 4)
    assert out[:, 0].tolist() == [5, 6, 7, 8]
    p.finish()
    p._callback(out, 4)
    assert out[:, 0].tolist() == [0, 0, 0, 0] and p.wait(0.1)
    p2 = tts.AudioPlayer(16000)
    p2._stream = p._stream
    p2.write(np.full(100, 7, dtype=np.int16))
    p2.cut()
    p2._callback(out, 4)
    assert not out.any() and p2.wait(0) and p2.cut_requested
    p2.write(np.full(10, 7, dtype=np.int16))                        # writes after a cut are dropped
    p2._callback(out, 4)
    assert not out.any()


# ====================================================================== config

def test_configure_reads_the_tts_section(tmp_path):
    sp = tts._Speaker()
    sp.configure({"tts": {"backend": "SAPI", "piper_voice": "en_GB-alba-medium", "rate_wpm": 200,
                          "unload_after_s": 120}})
    assert sp._backend == "sapi" and sp._unload_after_s == 120.0
    assert sp._piper_path == ROOT / "data" / "models" / "piper" / "en_GB-alba-medium.onnx"
    sp.configure({})
    assert sp._backend == "piper" and sp._piper_path.name == f"{tts.DEFAULT_PIPER_VOICE}.onnx"


def test_piper_voice_path_resolution(tmp_path):
    assert tts.piper_voice_path("en_US-amy-medium", tmp_path) == tmp_path / "en_US-amy-medium.onnx"
    assert tts.piper_voice_path("voices/x.onnx") == ROOT / "voices" / "x.onnx"
    absolute = tmp_path / "y.onnx"
    assert tts.piper_voice_path(str(absolute)) == absolute


def test_rate_maps_to_piper_length_scale(monkeypatch, tmp_path):
    seen = {}

    class V:
        def __init__(self, path, length_scale=None, threads=4):
            seen["ls"] = length_scale

    monkeypatch.setattr(tts, "PiperVoice", V)
    sp = tts._Speaker()
    sp.configure({"tts": {"rate_wpm": 140}})
    sp._piper_factory(tmp_path / "v.onnx")
    assert seen["ls"] == pytest.approx(175 / 140)
    sp.configure({"tts": {"rate_wpm": 175, "length_scale": 0.9}})
    sp._piper_factory(tmp_path / "v.onnx")
    assert seen["ls"] == 0.9


def test_module_start_uses_config(monkeypatch, voice_file):
    sp = tts._Speaker(engine_factory=FakeSapi, player_factory=lambda sr: tts.AudioPlayer(
        sr, stream_factory=lambda rate, cb: FakeStream(rate, cb)))
    monkeypatch.setattr(tts, "_speaker", sp)
    monkeypatch.setattr(tts, "_load_cfg", lambda: {"tts": {"backend": "piper", "piper_voice": str(voice_file)}})
    sp._piper_factory = lambda p: FakeVoice(p)
    real_configure = sp.configure

    def configure(cfg):
        real_configure(cfg)
        sp._piper_factory = lambda p: FakeVoice(p)               # keep the fake after config is applied

    monkeypatch.setattr(sp, "configure", configure)
    tts.start(bus.NullBridge())
    try:
        assert sp.wait_ready(3) and tts.backend() == "piper"
        tts.speak("Configured.")
        assert wait_for(lambda: tts.last_latency().get("backend") == "piper")
    finally:
        tts.shutdown()


# ====================================================================== kokoro (the more human voice)

@pytest.mark.parametrize("parts,expected", [
    (["Short one.", "Next."], ["Short one.", "Next."]),
    (["You have no meetings today, so the whole afternoon is free for the project.", "Enjoy."],
     ["You have no meetings today,", "so the whole afternoon is free for the project.", "Enjoy."]),
    (["A long first sentence that keeps going on and on without a pause, until right here"],  # comma past 60
     ["A long first sentence that keeps going on and on without a pause, until right here"]),
    (["Well, this one has an early comma before fifteen characters and then runs on and on."],
     ["Well, this one has an early comma before fifteen characters and then runs on and on."]),
    ([], []),
])
def test_shorten_first_cuts_a_long_first_sentence_at_a_comma(parts, expected):
    assert tts.shorten_first(parts, 60) == expected
    assert " ".join(tts.shorten_first(parts, 60)) == " ".join(parts)                  # never loses a word


def _kokoro_speaker(tmp_path, files_exist=True, piper_path=None):
    model, voices = tmp_path / tts.KOKORO_MODEL_FILE, tmp_path / tts.KOKORO_VOICES_FILE
    if files_exist:
        model.write_bytes(b"onnx")
        voices.write_bytes(b"bin")
    made = []
    FakeStream.made.clear()                                    # streams from earlier tests are not ours

    def kf(path):
        v = FakeVoice(path)
        made.append(v)
        return v

    sp = tts._Speaker(engine_factory=FakeSapi, backend="kokoro", piper_path=piper_path, piper_factory=FakeVoice,
                      player_factory=lambda sr: tts.AudioPlayer(sr, stream_factory=lambda rate, cb: FakeStream(rate, cb)))
    sp._kokoro_files, sp._kokoro_factory = (model, voices), kf
    return sp, made


def test_kokoro_is_used_when_its_files_exist_and_starts_after_a_short_clause(tmp_path):
    sp, made = _kokoro_speaker(tmp_path)
    sp.start(bus.NullBridge())
    try:
        assert sp.wait_ready(3) and sp.backend == "kokoro" and made == []           # lazy, like piper
        sp.speak("You have no meetings today, so the whole afternoon is free for the project. Enjoy it.")
        assert wait_for(lambda: sp.last_latency().get("outcome") == "done")
        assert [c[0] for c in made[0].calls] == ["You have no meetings today,",
                                                 "so the whole afternoon is free for the project.", "Enjoy it."]
        assert sp.last_latency()["backend"] == "kokoro"
    finally:
        sp.shutdown()


def test_missing_kokoro_files_fall_back_to_piper_then_sapi(tmp_path, voice_file, caplog):
    with caplog.at_level(logging.WARNING, logger="zynx.tts"):
        sp, made = _kokoro_speaker(tmp_path, files_exist=False, piper_path=voice_file)
        sp.start(bus.NullBridge())
        try:
            assert sp.wait_ready(3) and sp.backend == "piper" and made == []
        finally:
            sp.shutdown()
        sp2, _ = _kokoro_speaker(tmp_path / "none", files_exist=False, piper_path=tmp_path / "missing.onnx")
        sp2.start(bus.NullBridge())
        try:
            assert sp2.wait_ready(3) and sp2.backend == "sapi"
        finally:
            sp2.shutdown()
    assert any("kokoro model not found" in r.getMessage() for r in caplog.records)


def test_preload_loads_and_warms_the_voice_at_start_so_the_first_reply_does_not_wait(tmp_path):
    sp, made = _kokoro_speaker(tmp_path)
    sp._preload = True
    sp.start(bus.NullBridge())
    try:
        assert wait_for(lambda: made and made[0].calls)                                  # loaded with no speak()
        assert [c[0] for c in made[0].calls] == ["Hi."]                                  # the unheard warm-up
        assert FakeStream.made == [] or all(s.played == 0 for s in FakeStream.made)      # nothing was played
        sp.speak("Volume is at twenty percent.")
        assert wait_for(lambda: sp.last_latency().get("outcome") == "done")
        assert len(made) == 1 and sp.last_latency()["load_ms"] == 0.0                     # no second load
    finally:
        sp.shutdown()


def test_a_failed_preload_falls_back_to_sapi_quietly(tmp_path, caplog):
    sp, _ = _kokoro_speaker(tmp_path)
    sp._preload = True
    sp._kokoro_factory = lambda p: (_ for _ in ()).throw(RuntimeError("bad model"))
    with caplog.at_level(logging.WARNING, logger="zynx.tts"):
        sp.start(bus.NullBridge())
        try:
            assert wait_for(lambda: sp.backend == "sapi")
            sp.speak("Still talking.")
            assert wait_for(lambda: sp.last_latency().get("backend") == "sapi")
        finally:
            sp.shutdown()
    assert any("kokoro text to speech failed" in r.getMessage() for r in caplog.records)


def test_configure_reads_the_kokoro_settings(monkeypatch, tmp_path):
    seen = {}

    class K:
        def __init__(self, path, voice="af_heart", speed=1.0, threads=4):
            seen.update(path=path, voice=voice, speed=speed)

    monkeypatch.setattr(tts, "KokoroVoice", K)
    sp = tts._Speaker()
    sp.configure({"tts": {"backend": "kokoro", "kokoro_voice": "jf_alpha", "kokoro_speed": 9}})
    assert sp._backend == "kokoro" and sp._kokoro_files[0].name == tts.KOKORO_MODEL_FILE
    sp._kokoro_factory(sp._kokoro_files[0])
    assert seen["voice"] == "jf_alpha" and seen["speed"] == 1.5                       # speed is clamped
    sp.configure({"tts": {"backend": "piper"}})
    assert sp._backend == "piper"


def test_real_kokoro_voice_synthesises_if_downloaded():
    model, voices = tts.kokoro_files()
    if not (model.exists() and voices.exists()):
        pytest.skip("kokoro model not downloaded (data/models/kokoro)")
    v = tts.KokoroVoice(model, tts.DEFAULT_KOKORO_VOICE)
    try:
        pcm = v.synthesize("Done.")
        assert v.sample_rate == 24000 and pcm.dtype == np.int16 and 0.2 * v.sample_rate < pcm.size < 3 * v.sample_rate
        assert int(np.abs(pcm.astype(np.int32)).max()) > 1000
        with pytest.raises(ValueError):
            tts.KokoroVoice(model, "zz_nobody")
    finally:
        v.close()


# ====================================================================== the real piper voice (if downloaded)

def test_real_piper_voice_synthesises_if_downloaded():
    path = ROOT / "data" / "models" / "piper" / f"{tts.DEFAULT_PIPER_VOICE}.onnx"
    if not (path.exists() and Path(f"{path}.json").exists()):
        pytest.skip("default piper voice not downloaded (scripts/get_voices.py)")
    v = tts.PiperVoice(path)
    try:
        pcm = v.synthesize("Done.")
        assert pcm.dtype == np.int16 and 0.2 * v.sample_rate < pcm.size < 3 * v.sample_rate
        assert int(np.abs(pcm.astype(np.int32)).max()) > 1000
    finally:
        v.close()


# ====================================================================== audio device errors: SAPI once, then the neural voice again (M9)

@pytest.fixture(autouse=True)
def _no_real_audio_device_query(monkeypatch):
    """AudioPlayer asks sounddevice for the default rate after a failed open; never query the real hardware."""
    monkeypatch.setattr(tts, "_device_default_rate", lambda: None)


@pytest.fixture()
def health_calls(monkeypatch):
    """A stand-in for health.py: records every health.report(component, ok, detail)."""
    import types

    calls: list[tuple] = []
    fake = types.ModuleType("health")
    fake.report = lambda component, ok, detail="": calls.append((component, ok, detail))
    monkeypatch.setitem(sys.modules, "health", fake)
    return calls


class LosableStream(FakeStream):
    """A FakeStream with sounddevice's `active` flag; lose() is the headset being unplugged mid-reply."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.active = True

    def lose(self):
        self.active = False
        self._run.clear()                       # PortAudio stops calling the callback


def _device_speaker(tmp_path, device_up, voice_kw=None):
    """A kokoro speaker whose output device is up or down according to `device_up()` each time a stream opens."""
    streams: list[LosableStream] = []
    opens: list[int] = []

    def stream_factory(rate, cb):
        opens.append(1)
        if not device_up():
            raise OSError("Error opening OutputStream: device unavailable")
        st = LosableStream(rate, cb, **(voice_kw or {}))
        streams.append(st)
        return st

    sp, made = _kokoro_speaker(tmp_path)
    sp._player_factory = lambda sr: tts.AudioPlayer(sr, stream_factory=stream_factory)
    sapis: list[FakeSapi] = []
    sp._engine_factory = lambda: sapis.append(FakeSapi()) or sapis[-1]
    return sp, made, opens, streams, sapis


def test_device_error_falls_back_for_that_reply_and_kokoro_comes_back_on_the_next(tmp_path, health_calls, caplog):
    """Roadmap N7: unplugging headphones mid-reply falls back once, and the next reply is Kokoro again."""
    device = {"up": False}
    sp, made, opens, _streams, sapis = _device_speaker(tmp_path, lambda: device["up"])
    with caplog.at_level(logging.INFO, logger="zynx.tts"):
        sp.start(bus.NullBridge())
        try:
            assert sp.wait_ready(3) and sp.backend == "kokoro"
            sp.speak("Your headset just dropped off.")
            assert wait_for(lambda: sapis and sapis[0].spoken == ["Your headset just dropped off."])
            assert sp.backend == "kokoro" and sp._use_piper                      # the neural voice keeps its place
            assert made and not made[0].closed                                   # and stays loaded
            device["up"] = True                                                  # headset back
            sp.speak("Now it is back again.")
            assert wait_for(lambda: sp.last_latency().get("backend") == "kokoro"
                            and sp.last_latency().get("outcome") == "done")
            assert sapis[0].spoken == ["Your headset just dropped off."]         # SAPI did not speak the second reply
            assert [c[0] for c in made[0].calls][-1] == "Now it is back again."
        finally:
            sp.shutdown()
    assert sp._device_failures == 0 and len(made) == 1                           # no reload, failure count reset
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert sum("audio device failed" in m for m in msgs) == 1 and "next reply tries the kokoro voice again" in msgs[0]
    assert not any("from now on" in m for m in msgs)                             # not the permanent downgrade message
    assert health_calls == [("tts", False, "using sapi instead of kokoro (audio device error)"),
                            ("tts", True, "kokoro")]


def test_a_device_that_keeps_failing_is_not_retried_every_reply(tmp_path):
    device = {"up": False}
    sp, made, opens, _streams, sapis = _device_speaker(tmp_path, lambda: device["up"])
    sp.start(bus.NullBridge())
    try:
        assert sp.wait_ready(3)
        sp.speak("First failure.")                                               # failure 1: retry at once
        assert wait_for(lambda: sapis and sapis[0].spoken == ["First failure."])
        assert sp._neural_retry_at <= time.monotonic()
        sp.speak("Second failure.")                                              # failure 2: pause 15 s
        assert wait_for(lambda: sapis[0].spoken[-1] == "Second failure.")
        assert len(opens) == 2 and sp._device_failures == 2
        assert sp._neural_retry_at > time.monotonic() + 10
        sp.speak("Third reply, no attempt.")                                     # inside the pause: straight to SAPI
        assert wait_for(lambda: sapis[0].spoken[-1] == "Third reply, no attempt.")
        assert len(opens) == 2                                                   # the device was not touched
        device["up"] = True
        sp._neural_retry_at = 0.0                                                # the pause is over
        sp.speak("Fourth reply is neural.")
        assert wait_for(lambda: sp.last_latency().get("backend") == "kokoro" and sp._device_failures == 0)
        assert sapis[0].spoken[-1] == "Third reply, no attempt."
    finally:
        sp.shutdown()


def test_unplugging_the_headset_mid_reply_speaks_only_the_unheard_sentences_with_sapi(tmp_path, health_calls):
    sp, made, opens, streams, sapis = _device_speaker(tmp_path, lambda: True, voice_kw={"speed": 1.0, "block": 256})
    sp.start(bus.NullBridge())
    try:
        assert sp.wait_ready(3)
        sp.speak("The first sentence is quite long here. The second sentence is as well. And a third one follows it.")
        assert wait_for(lambda: streams and streams[0].played > 9500)           # sentence 1 (8,400 samples) is over, sentence 2 plays
        streams[0].lose()                                                        # unplugged
        assert wait_for(lambda: sapis and sapis[0].spoken, timeout=8)
        said = sapis[0].spoken[0]
        assert "first sentence" not in said and "third one" in said              # what was heard is not repeated
        assert sp._use_piper and sp.last_latency()["outcome"] == "error"
        assert health_calls[0][:2] == ("tts", False)
        sp.speak("Reply after the unplug.")                                      # a new stream is made: neural again
        assert wait_for(lambda: len(streams) >= 2 and sp.last_latency().get("outcome") == "done"
                        and sp.last_latency().get("backend") == "kokoro")
    finally:
        sp.shutdown()


def test_a_dead_stream_cannot_hang_the_synthesis_loop(tmp_path):
    """The device is lost while later sentences are still being made: the loop must notice, not wait forever."""
    sp, made, opens, streams, sapis = _device_speaker(tmp_path, lambda: True, voice_kw={"speed": 1.0, "block": 256})
    sp.start(bus.NullBridge())
    try:
        sp.speak("One sentence of some length here. Two sentences of some length here. "
                 "Three sentences of some length here. Four sentences of some length here.")
        assert wait_for(lambda: streams and streams[0].played > 500)
        streams[0].lose()
        assert wait_for(lambda: sapis and sapis[0].spoken, timeout=8)
        assert "Four sentences" in sapis[0].spoken[0]
    finally:
        sp.shutdown()


def test_a_broken_model_is_still_downgraded_for_good(tmp_path, health_calls):
    sp, made = _kokoro_speaker(tmp_path)
    sapis = []
    sp._engine_factory = lambda: sapis.append(FakeSapi()) or sapis[-1]
    sp._kokoro_factory = lambda p: (_ for _ in ()).throw(RuntimeError("bad model"))
    sp.start(bus.NullBridge())
    try:
        assert sp.wait_ready(3)
        sp.speak("First reply.")
        assert wait_for(lambda: sapis and sapis[0].spoken == ["First reply."])
        assert not sp._use_piper and sp.backend == "sapi"                        # permanent: the model failed to load
        assert health_calls == [("tts", False, "using sapi instead of kokoro")]
    finally:
        sp.shutdown()


def test_health_says_ok_for_the_configured_voice_and_only_when_it_changes(tmp_path, health_calls):
    sp, made = _kokoro_speaker(tmp_path)
    sp.start(bus.NullBridge())
    try:
        for i in range(3):
            text = f"Reply number {i} for the health check."
            sp.speak(text)
            assert wait_for(lambda text=text: sp.last_latency().get("outcome") == "done" and
                            made and made[0].calls[-1][0] == text)
            time.sleep(0.05)
    finally:
        sp.shutdown()
    assert health_calls == [("tts", True, "kokoro")]                             # one report, not one per reply


def test_audio_player_reports_a_lost_device_and_counts_played_samples():
    class S:
        active = True

        def start(self): pass

        def stop(self): pass

        def abort(self): pass

        def close(self): pass

    p = tts.AudioPlayer(16000, stream_factory=lambda sr, cb: S())
    assert p.device_lost() is False                                              # no stream yet
    p.write(np.arange(1, 9, dtype=np.int16))
    assert p.device_lost() is False and p.samples_played == 0
    out = np.zeros((6, 1), dtype=np.int16)
    p._callback(out, 6)
    assert p.samples_played == 6
    p._stream.active = False
    assert p.device_lost() is True
    p.cut()
    assert p.device_lost() is False                                              # a deliberate cut is not a loss
