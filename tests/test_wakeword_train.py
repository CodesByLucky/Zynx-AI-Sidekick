"""Tests for the wake word tooling: scripts/train_wakeword.py, record_wakeword.py,
tune_wakeword.py and get_voices.py. Everything runs on small synthetic data: no microphone, no network,
no Piper synthesis (except one phonemizer check that skips when the voice is not downloaded)."""
from __future__ import annotations

import importlib.util
import io
import itertools
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import voice  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tw = _load("train_wakeword")
rw = _load("record_wakeword")
tune = _load("tune_wakeword")
gv = _load("get_voices")

SR = 16000


def tone(seconds: float, amp: float = 0.3, hz: float = 300.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


# ====================================================================== audio utilities

def test_trim_silence_keeps_the_sound_and_a_margin():
    x = np.concatenate([np.zeros(SR // 2, np.float32), tone(0.5), np.zeros(SR, np.float32)])
    y = tw.trim_silence(x)
    assert 0.5 * SR <= y.size <= 0.5 * SR + 2 * int(0.03 * SR) + 320
    assert tw.trim_silence(np.zeros(1000, np.float32)).size == 0


def test_resample_and_int16_round_trip():
    x = tone(1.0)
    y = tw.resample(x, 22050, 16000)
    assert abs(y.size - int(x.size * 16000 / 22050)) <= 1
    pcm = tw.to_int16(np.array([0.0, 1.0, -1.0, 2.0], np.float32))
    assert pcm.tolist() == [0, 32767, -32767, 32767]


def test_wav_read_write(tmp_path):
    p = tmp_path / "a.wav"
    tw.write_wav(p, tone(0.25))
    x = tw.read_wav(p)
    assert x.dtype == np.float32 and x.size == int(0.25 * SR) and 0.25 < np.abs(x).max() < 0.35


# ====================================================================== noise makers + augmentation

def test_noise_makers_have_unit_rms_and_rir_is_normalised():
    rng = np.random.default_rng(0)
    for x in (tw.colored_noise(rng, 8000, 0), tw.colored_noise(rng, 8000, 1), tw.colored_noise(rng, 8000, 2),
              tw.hum(rng, 8000), tw.music_like(rng, 16000)):
        assert x.dtype == np.float32 and abs(tw.rms(x) - 1.0) < 1e-3 and np.isfinite(x).all()
    rir = tw.synthetic_rir(rng)
    assert rir[0] > 0 and abs(float(np.sum(rir.astype(np.float64) ** 2)) - 1.0) < 1e-3


def test_noise_window_levels():
    rng = np.random.default_rng(1)
    for _ in range(12):
        x = tw.noise_window(rng)
        assert x.size == tw.CLIP and np.abs(x).max() <= 10 ** (-3 / 20) + 1e-6


def test_place_puts_the_phrase_at_the_end_of_the_window():
    aug = tw.Augmenter(np.random.default_rng(2))
    clip = tone(0.8)
    for _ in range(20):
        canvas, end = aug.place(clip, tw.CLIP, "end")
        assert canvas.size == tw.CLIP
        assert tw.CLIP - int(0.2 * SR) <= end <= tw.CLIP           # ends 0-200 ms before the window end
        assert np.allclose(canvas[end - clip.size:end], clip)
    canvas, end = aug.place(tone(3.0), tw.CLIP, "end")             # longer than the window: keep its END
    assert canvas.size == tw.CLIP
    _, end = aug.place(clip, 3 * SR, "at", pre=SR)
    assert end == SR + clip.size


def test_augmenter_output_level_and_shape():
    rng = np.random.default_rng(3)
    aug = tw.Augmenter(rng, backgrounds=[tone(2.0, hz=500)], rooms=[tone(3.0, hz=120)])
    for _ in range(10):
        y = aug(tone(0.7))
        assert y.size == tw.CLIP and np.isfinite(y).all()
        assert 10 ** (-33 / 20) <= np.abs(y).max() <= 10 ** (-1 / 20)
    y, end = aug.stream(tone(0.7), pre_s=1.0, post_s=0.5)
    assert y.size >= int(2.0 * SR) and end <= y.size


def test_split_speakers_is_disjoint_and_complete():
    s = tw.split_speakers(904, seed=1)
    a, b, c = set(s["train"]), set(s["val"]), set(s["test"])
    assert not (a & b or a & c or b & c) and len(a | b | c) == 904
    assert len(c) == round(904 * 0.2) and len(b) == round(904 * 0.1)
    assert (tw.split_speakers(904, seed=1)["test"] == s["test"]).all()   # reproducible


def test_synth_jobs_cycle_texts_and_speakers():
    jobs = tw.synth_jobs(["a", "b", "c"], [5, 6], 12, np.random.default_rng(0))
    assert len(jobs) == 12 and {j[0] for j in jobs} == {"a", "b", "c"} and {j[1] for j in jobs} == {5, 6}
    assert all(0.8 <= j[2] <= 1.35 for j in jobs)


def test_clipset_round_trip(tmp_path):
    cs = tw.ClipSet.build([tone(0.1), tone(0.2)], ["x", "y"], [1, 2])
    cs.save(tmp_path / "c.npz")
    back = tw.ClipSet.load(tmp_path / "c.npz")
    assert len(back) == 2 and list(back.text) == ["x", "y"] and back.clip(1).size == int(0.2 * SR)


def test_confusables_never_sound_like_the_wake_phrase():
    assert tw.phoneme_core([["h", "ˈ", "e", "ɪ", " ", "z", "ˈ", "ɪ", "ŋ", "k", "s", "!"]]) == "heɪzɪŋks"
    texts = tw.confusable_texts()
    assert "hey jinx" in texts and "hey zinc" in texts and "okay google" in texts and len(texts) > 200
    assert not any(t in tw.POSITIVE_TEXTS for t in texts)
    voice_path = tw.PIPER_DIR / f"{tw.TRAIN_VOICE}.onnx"
    if not voice_path.exists():
        pytest.skip("piper training voice not downloaded")
    from piper.phonemize_espeak import EspeakPhonemizer, ESPEAK_DATA_DIR

    ph = EspeakPhonemizer(ESPEAK_DATA_DIR)
    pos = {tw.phoneme_core(ph.phonemize("en-us", t)) for t in tw.POSITIVE_TEXTS if not t.startswith("[[")}
    assert pos == {"heɪzɪŋks"}                                       # every spelling variant sounds the same
    assert tw.phoneme_core(ph.phonemize("en-us", "hey zinc")) not in pos


# ====================================================================== features

def test_windows_shapes():
    s = np.arange(40 * 96, dtype=np.float32).reshape(40, 96)
    w = tw.windows(s)
    assert w.shape == (25, 16, 96) and np.array_equal(w[3], s[3:19])
    assert tw.windows(s, stride=4).shape == (7, 16, 96)
    assert tw.windows(s[:10]).shape == (0, 16, 96)


@pytest.mark.needs_oww_models
def test_embedder_gives_16_frames_per_2s_clip():
    emb = tw.Embedder(ncpu=1)
    clips = (np.random.default_rng(0).standard_normal((3, tw.CLIP)) * 2000).astype(np.int16)
    f = emb.fixed(clips)
    assert f.shape == (3, 16, 96) and f.dtype == np.float16
    s = emb.stream(clips[0])
    assert s.shape == (16, 96)
    assert np.allclose(s, f[0].astype(np.float32), atol=0.05)          # offline batch == offline stream
    out = tw.embed_generated(emb, lambda k: np.zeros(tw.CLIP, np.float32) + 0.01 * k, 5, chunk=2)
    assert out.shape == (5, 16, 96)


# ====================================================================== classifier + ONNX export

def _toy(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    X = rng.standard_normal((n, 16, 96)).astype(np.float32)
    y = (rng.random(n) < 0.5).astype(np.float32)
    X[y == 1, 8:, 5] += 1.5                                            # the "wake word" lives in the last frames
    X[y == 1, 8:, 9] -= 1.5
    return X.astype(np.float16), y


def test_mlp_learns_and_onnx_matches_numpy(tmp_path):
    rng = np.random.default_rng(0)
    X, y = _toy(3000, rng)
    m = tw.Mlp(hidden=16, seed=0)
    m.fit_scaler(X)
    pools = {"pos": tw.Pool(X[y == 1], 1, 0.5), "neg": tw.Pool(X[y == 0], 0, 0.5)}
    losses = tw.train_mlp(m, pools, steps=300, batch=128, lr=3e-3, log_every=0, neg_weight=(1.0, 1.0))
    assert np.mean(losses[-30:]) < 0.5 * np.mean(losses[:30])
    Xt, yt = _toy(600, np.random.default_rng(1))
    p = m.predict(Xt)
    assert ((p >= 0.5) == (yt == 1)).mean() > 0.95
    m.shift = tw.logit(0.8)                                            # calibration: raw 0.8 -> exported 0.5
    size = m.to_onnx(tmp_path / "hey_zynx.onnx")
    assert size < 200_000
    import onnxruntime as ort

    sess = ort.InferenceSession(str(tmp_path / "hey_zynx.onnx"), providers=["CPUExecutionProvider"])
    assert sess.get_inputs()[0].shape == [1, 16, 96] and sess.get_outputs()[0].shape == [1, 1]
    for i in range(20):
        got = sess.run(None, {"input": Xt[i:i + 1].astype(np.float32)})[0][0, 0]
        assert abs(float(got) - float(m.predict(Xt[i:i + 1])[0])) < 1e-4
    # the exported model, calibrated: raw score 0.8 is now exactly 0.5
    m.shift = 0.0
    raw = m.predict(Xt[:50])
    m.shift = tw.logit(0.8)
    cal = m.predict(Xt[:50])
    assert ((raw >= 0.8) == (cal >= 0.5)).all()


@pytest.mark.needs_oww_models
def test_exported_model_loads_in_openwakeword_like_voice_py(tmp_path):
    m = tw.Mlp(hidden=8, seed=0)
    m.p["W3"][:] = 0.0
    m.p["b3"][:] = -20.0                                               # never fires
    path = tmp_path / "hey_zynx.onnx"
    m.to_onnx(path)
    check = tw.check_openwakeword_loads(path)
    assert check["loads"] and check["score_key"] == "hey_zynx" and check["max_score_on_silence"] < 0.01


def test_stream_scores_equal_window_predictions():
    rng = np.random.default_rng(0)
    m = tw.Mlp(hidden=8, seed=1)
    s = rng.standard_normal((60, 96)).astype(np.float32)
    got = tw.stream_scores(m, s, chunk=7)
    assert got.shape == (45,)
    assert np.allclose(got, m.predict(np.ascontiguousarray(tw.windows(s))), atol=1e-6)


# ====================================================================== false accepts per hour + thresholds

def test_fa_events_use_the_live_gate_and_gap():
    s = np.zeros(200, np.float32)
    s[[10, 11, 12]] = 0.9                                              # one burst -> one wake
    s[[20]] = 0.9                                                      # inside the gap after it -> ignored
    s[[100]] = 0.9
    assert tw.fa_events([s], 0.5, patience=1) == 2
    assert tw.fa_events([s], 0.5, patience=2) == 1                     # only the 3-frame burst lasts 2 frames
    assert tw.fa_events([s], 0.95, patience=1) == 0


def test_threshold_for_fa_finds_the_lowest_safe_threshold():
    rng = np.random.default_rng(0)
    blocks = [rng.random(5000).astype(np.float32) * 0.6 for _ in range(4)]
    blocks[0][100] = 0.93                                              # one loud false trigger
    hours = 4 * 5000 * voice.FRAME_S / 3600
    t = tw.threshold_for_fa(blocks, hours, target_per_hour=1.0, patience=1)
    assert 0.6 <= t <= 0.94
    assert tw.fa_events(blocks, t, 1) / hours <= 1.0
    assert tw.threshold_for_fa(blocks, hours, 1e9, 1) <= 0.06          # anything goes -> lowest grid value


def test_validation_blocks_alternate_and_cover():
    val = np.zeros((7500 * 5 + 10, 96), np.float32)
    a, b = tw.validation_blocks(val)
    assert len(a) == 3 and len(b) == 3 and a[0] == (0, 7500) and b[0] == (7500, 15000)
    covered = sorted(a + b)
    assert covered[0][0] == 0 and covered[-1][1] == val.shape[0]
    assert all(x[1] == y[0] for x, y in zip(covered, covered[1:]))


# ====================================================================== downloads (mocked)

class FakeResponse:
    def __init__(self, content: bytes, status: int = 206) -> None:
        self.content, self.status_code = content, status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class RangeSession:
    """Serves an in-memory .npy file to Range requests."""

    def __init__(self, data: bytes) -> None:
        self.data, self.calls = data, []

    def get(self, url, headers=None, timeout=None, **kw):
        a, b = headers["Range"].split("=")[1].split("-")
        self.calls.append((int(a), int(b)))
        return FakeResponse(self.data[int(a):int(b) + 1])


def test_parse_header_and_fetch_acav_slices(tmp_path):
    arr = np.arange(40 * 16 * 96, dtype=np.float16).reshape(40, 16, 96)
    buf = io.BytesIO()
    np.save(buf, arr)
    raw = buf.getvalue()
    shape, dtype, at = tw.parse_npy_header(raw[:1024])
    assert shape == (40, 16, 96) and dtype == np.float16 and at == len(raw) - arr.nbytes
    sess = RangeSession(raw)
    out = tw.fetch_acav_slices(tmp_path / "acav.npy", n_slices=2, rows=4, session=sess, url="x")
    got = np.load(out)
    assert got.shape == (8, 16, 96)
    assert np.array_equal(got[:4], arr[8:12]) and np.array_equal(got[4:], arr[28:32])   # evenly spaced slices
    assert len(sess.calls) == 3                                        # header + 2 ranges, never the whole file
    tw.fetch_acav_slices(tmp_path / "acav.npy", session=None)          # cached: no network at all


def test_fetch_acav_refuses_an_unexpected_layout(tmp_path):
    buf = io.BytesIO()
    np.save(buf, np.zeros((4, 8), np.float32))
    with pytest.raises(ValueError):
        tw.fetch_acav_slices(tmp_path / "x.npy", session=RangeSession(buf.getvalue()), url="x")


class HeadSession:
    def __init__(self, size: int, body: bytes = b"") -> None:
        self.size, self.body, self.gets = size, body, 0

    def head(self, url, allow_redirects=True, timeout=None):
        r = FakeResponse(b"", 200)
        r.headers = {"content-length": str(self.size)}
        return r

    def get(self, url, stream=False, allow_redirects=True, timeout=None):
        self.gets += 1
        body = self.body

        class R:
            status_code = 200

            def raise_for_status(self):
                pass

            def iter_content(self, n):
                for i in range(0, len(body), 3):
                    yield body[i:i + 3]

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return R()


def test_get_voices_names_urls_and_size_checks(tmp_path):
    urls = gv.voice_urls("en_GB-alba-medium")
    assert urls["en_GB-alba-medium.onnx"].endswith("/en/en_GB/alba/medium/en_GB-alba-medium.onnx")
    assert urls["en_GB-alba-medium.onnx.json"].endswith(".onnx.json")
    with pytest.raises(gv.VoiceError):
        gv.parse_voice("alba")
    with pytest.raises(gv.VoiceError):                                 # too big: refused before downloading
        gv.download_file("u", tmp_path / "big.onnx", max_bytes=10, session=HeadSession(1000))
    assert not (tmp_path / "big.onnx").exists()
    s = HeadSession(10, b"0123456789")
    p = gv.download_file("u", tmp_path / "ok.onnx", max_bytes=100, session=s)
    assert p.read_bytes() == b"0123456789" and not (tmp_path / "ok.onnx.part").exists()
    gv.download_file("u", tmp_path / "ok.onnx", max_bytes=100, session=s)
    assert s.gets == 1                                                 # complete file: not downloaded again
    with pytest.raises(gv.VoiceError):                                 # truncated download is not kept
        gv.download_file("u", tmp_path / "short.onnx", max_bytes=100, session=HeadSession(20, b"abc"))
    assert not (tmp_path / "short.onnx").exists()


def test_compare_voices_writes_samples(tmp_path):
    (tmp_path / "en_US-x-medium.onnx").write_bytes(b"1234")

    class V:
        sample_rate = 22050

        def __init__(self, path):
            pass

        def synthesize(self, text):
            return np.full(len(text) * 100, 500, dtype=np.int16)

        def close(self):
            pass

    rows = gv.compare_voices(["en_US-x-medium"], tmp_path, tmp_path / "samples", factory=V, runs=1)
    assert rows[0]["voice"] == "en_US-x-medium" and rows[0]["short_audio_s"] > 0
    with wave.open(str(tmp_path / "samples" / "en_US-x-medium.wav")) as w:
        assert w.getframerate() == 22050 and w.getnframes() > 0


# ====================================================================== verify through voice.VoiceEngine

def _const_model(tmp_path: Path, logit_bias: float) -> Path:
    m = tw.Mlp(hidden=4, seed=0)
    for k in ("W1", "W2", "W3"):
        m.p[k][:] = 0
    m.p["b3"][:] = logit_bias
    path = tmp_path / "hey_zynx.onnx"
    m.to_onnx(path)
    return path


@pytest.mark.needs_oww_models
def test_verify_with_voice_engine_counts_wakes(tmp_path):
    clip, cmd = tone(0.8), tone(1.0, hz=200)
    always = _const_model(tmp_path, 10.0)
    assert tw.verify_with_voice_engine(always, [clip, clip], [cmd, cmd], gap_s=2.0) == [1, 1]
    never = _const_model(tmp_path, -10.0)
    assert tw.verify_with_voice_engine(never, [clip], [cmd], gap_s=2.0) == [0]


def test_recipe_quick_is_small():
    q = tw.Recipe.quick()
    assert q.n_pos_train < 100 and q.steps < 1000 and q.acav_slices == 1
    assert set(tw.Recipe().fractions) >= {"pos", "acav", "conf", "sent", "noise", "hard"}


# ====================================================================== record_wakeword (no microphone)

def take(lead_s=0.4, speech_s=0.7, tail_s=0.8, amp=8000, noise=60, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int((lead_s + speech_s + tail_s) * SR)
    x = rng.standard_normal(n) * noise
    a = int(lead_s * SR)
    t = np.arange(int(speech_s * SR)) / SR
    x[a:a + t.size] += amp * np.sin(2 * np.pi * 220 * t) * np.hanning(t.size) ** 0.2
    return np.clip(x, -32768, 32767).astype(np.int16)


def test_check_take_accepts_a_good_take_and_explains_bad_ones():
    assert rw.check_take(take())[0]
    cases = {
        "too quiet": take(amp=300, noise=20),
        "clipped": np.clip(take(amp=60000), -32768, 32767).astype(np.int16),
        "no speech": (np.random.default_rng(0).standard_normal(40000) * 900).astype(np.int16),
        "very short": take(speech_s=0.12),
        "long": take(speech_s=2.3, tail_s=0.3),
        "before the beep": take(lead_s=0.0),
        "still talking": take(lead_s=1.6, speech_s=0.85, tail_s=0.0),
        "too short": take()[:4000],
    }
    for words, audio in cases.items():
        ok, why = rw.check_take(audio)
        assert not ok and words in why, (words, why)


def test_trim_take_and_next_index(tmp_path):
    x = take()
    y = rw.trim_take(x)
    assert int(0.7 * SR) <= y.size <= int((0.7 + 0.6) * SR)
    assert rw.next_index(tmp_path / "missing", "hey_zynx") == 1
    (tmp_path / "hey_zynx_007.wav").write_bytes(b"")
    (tmp_path / "hey_zynx_notes.txt").write_bytes(b"")
    assert rw.next_index(tmp_path, "hey_zynx") == 8


def test_record_takes_retries_bad_takes_and_saves_good_ones(tmp_path):
    seq = [take(amp=200, noise=10), take(seed=1), take(seed=2), take(lead_s=0.0), take(lead_s=0.0),
           take(lead_s=0.0)]
    said, beeps = [], []
    saved = rw.record_takes(3, tmp_path, rec=lambda s: seq.pop(0), say=said.append, beep=lambda: beeps.append(1),
                            retries=3, pause_s=0)
    assert [p.name for p in saved] == ["hey_zynx_001.wav", "hey_zynx_002.wav"]   # third take failed 3 times
    assert len(beeps) == 6 and any("skipping" in s for s in said)
    with wave.open(str(saved[0])) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2
    more = rw.record_takes(1, tmp_path, rec=lambda s: take(seed=5), say=lambda s: None, beep=lambda: None, pause_s=0)
    assert more[0].name == "hey_zynx_003.wav"                         # never overwrites earlier takes


def test_record_room_chunks(tmp_path):
    asked = []

    def rec(seconds):
        asked.append(seconds)
        return np.zeros(int(seconds * SR), np.int16)

    msgs = []
    saved = rw.record_room(150, tmp_path, rec=rec, say=msgs.append, chunk_s=60)
    assert asked == [60, 60, 30] and [p.name for p in saved] == ["room_001.wav", "room_002.wav", "room_003.wav"]
    assert any("muted" in m for m in msgs)                            # pure digital silence is pointed out


# ====================================================================== tune_wakeword (no microphone)

def test_tally_and_recommend():
    s = np.zeros(45000, np.float32)                                    # one hour of frames
    s[1000] = 0.55
    s[9000] = 0.65
    s[20000:20003] = 0.75
    counts = tune.tally(s, thresholds=(0.3, 0.5, 0.6, 0.7, 0.8), patience=1)
    assert counts == {0.3: 3, 0.5: 3, 0.6: 2, 0.7: 1, 0.8: 0}
    assert tune.recommend(counts, hours=1.0, default=0.5, target_per_hour=1.0) == 0.85
    quiet = {0.3: 0, 0.5: 0, 0.6: 0}
    assert tune.recommend(quiet, hours=1.0, default=0.5) == 0.5      # never below the trained default
    assert tune.recommend({0.5: 9, 0.9: 4}, hours=1.0) == 0.9         # nothing passes: the highest one
    assert tune.tally(s, thresholds=(0.7,), patience=2) == {0.7: 1}


def test_listen_scores_frames_without_keeping_audio():
    frames = iter([np.full(voice.FRAME, i, np.int16) for i in range(100)])
    seen = []
    progress = []
    out = tune.listen(frames, lambda f: float(f[0]) / 100, seconds=40 * voice.FRAME_S,
                      on_progress=lambda s, top: progress.append((round(s, 2), top)), progress_every_s=0.8)
    assert out.shape == (40,) and out[39] == pytest.approx(0.39)
    assert progress[0] == (0.8, pytest.approx(0.09))
    assert not seen


def test_listen_keeps_scores_on_ctrl_c():
    def frames():
        for _ in range(5):
            yield np.zeros(voice.FRAME, np.int16)
        raise KeyboardInterrupt

    out = tune.listen(frames(), lambda f: 0.1, seconds=60)
    assert out.shape == (5,)


def test_say_test_and_caught():
    per = int(round(tune.SAY_WINDOW_S / voice.FRAME_S))
    scores = iter([0.1] * per + [0.2] * (per - 1) + [0.95] + [0.3] * per)
    frames = itertools.repeat(np.zeros(voice.FRAME, np.int16))
    takes = tune.say_test(frames, lambda f: next(scores), 3, prompt=lambda s: None)
    assert [max(t) for t in takes] == [0.1, 0.95, 0.3]
    assert tune.caught(takes, 0.5) == 1 and tune.caught(takes, 0.25) == 2
    table = tune.format_table({0.5: 2, 0.9: 0}, hours=2.0, takes=takes)
    assert "1.00" in table and "1/3" in table


@pytest.mark.needs_oww_models
def test_build_engine_loads_the_configured_model_without_a_mic(monkeypatch, tmp_path):
    path = _const_model(tmp_path, -10.0)
    eng = tune.build_engine({"voice": {"wakeword": "hey_zynx", "wakeword_model": str(path)}})
    assert eng._accept == ["hey_zynx"] and eng._stream is None
    assert eng._score(np.zeros(voice.FRAME, np.int16)) < 0.01
