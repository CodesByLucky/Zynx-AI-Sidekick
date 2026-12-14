"""File memory P2: the in-process embedder (lazy load, one idle timer, thread safety, graceful absence) and the model
download script. The real model is used only where the file is present; nothing here ever downloads. """
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from filememory import embed  # noqa: E402
from filememory.embed import DIM, EmbedUnavailable, Embedder  # noqa: E402
from filememory_common import REAL_MODEL_DIR, needs_model  # noqa: E402


class FakeTimer:
    """Stands in for threading.Timer: records itself, fires only when the test says so."""

    live: list = []

    def __init__(self, interval, fn):
        self.interval, self.fn, self.cancelled, self.started, self.daemon = interval, fn, False, False, False

    def start(self):
        self.started = True
        FakeTimer.live.append(self)

    def cancel(self):
        self.cancelled = True

    @classmethod
    def pending(cls):
        return [t for t in cls.live if t.started and not t.cancelled]

    def fire(self):
        self.cancelled = True
        self.fn()


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class Stub(Embedder):
    """The real Embedder logic (timer, lock, availability) with the model replaced by a no-op."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.running = 0
        self.max_running = 0
        self.delay = 0.0

    def available(self):
        return True

    def _load(self):
        if self._session is None:
            self._session, self._tok = object(), object()
            self.loads += 1

    def _run(self, items, np):
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            if self.delay:
                time.sleep(self.delay)
            return np.ones((len(items), DIM), dtype=np.float32)
        finally:
            self.running -= 1


@pytest.fixture(autouse=True)
def _no_live_timers():
    FakeTimer.live = []
    yield
    FakeTimer.live = []


def stub(clock=None, idle=180.0):
    clock = clock or Clock()
    return Stub(Path("nowhere"), idle_s=idle, clock=clock, timer_factory=FakeTimer), clock


# ------------------------------------------------------------------ absence

def test_without_the_model_files_it_is_unavailable_and_says_so_cleanly(tmp_path):
    e = Embedder(tmp_path)
    assert not e.available() and not e.loaded
    with pytest.raises(EmbedUnavailable):
        e.embed(["hello"])
    assert e.embed([]).shape == (0, DIM)                       # nothing to do needs no model
    e.unload()                                                  # harmless when nothing is loaded


def test_a_model_file_that_will_not_load_is_not_retried_until_it_changes(tmp_path):
    (tmp_path / embed.MODEL.onnx_name).write_bytes(b"this is not an onnx model")
    (tmp_path / embed.MODEL.tokenizer_name).write_text("{}", encoding="utf-8")
    clock = Clock()
    e = Embedder(tmp_path, clock=clock, timer_factory=FakeTimer)
    if not embed._have_packages():
        pytest.skip("onnxruntime / tokenizers are not installed")
    assert e.available()                                       # the files are there; only loading shows they are bad
    with pytest.raises(EmbedUnavailable):
        e.embed(["x"])
    assert not e.available() and e.loads == 0                  # remembered: no second attempt while nothing changed
    clock.t += embed.LOAD_RETRY_S + 1
    assert e.available()                                       # a retry window later it may try again
    (tmp_path / embed.MODEL.onnx_name).write_bytes(b"a different broken file")
    clock.t -= embed.LOAD_RETRY_S + 1
    assert e.available()                                       # ... or at once, when the file was replaced
    assert not FakeTimer.pending()                             # a failed load arms no timer


def test_packages_missing_means_unavailable(tmp_path, monkeypatch):
    (tmp_path / embed.MODEL.onnx_name).write_bytes(b"x")
    (tmp_path / embed.MODEL.tokenizer_name).write_bytes(b"x")
    monkeypatch.setattr(embed, "_have_packages", lambda: False)
    assert not Embedder(tmp_path).available()


# ------------------------------------------------------------------ the idle timer

def test_loads_lazily_and_one_timer_unloads_it_after_three_idle_minutes():
    e, clock = stub()
    assert not e.loaded and not FakeTimer.pending()            # nothing happens until the first call
    e.embed(["a", "b"])
    assert e.loaded and e.loads == 1
    (timer,) = FakeTimer.pending()
    assert timer.interval == 180.0 and timer.daemon is True
    for _ in range(20):                                        # a busy minute: many calls, still ONE timer
        clock.t += 1
        e.embed(["more"])
    assert len(FakeTimer.pending()) == 1 and len(FakeTimer.live) == 1
    clock.t += 100                                             # the timer fires 120 s after the last call: not idle yet
    timer.fire()
    assert e.loaded
    (timer2,) = FakeTimer.pending()
    assert 79 < timer2.interval <= 80.1                        # it sleeps again for exactly what is left
    clock.t += 81
    timer2.fire()
    assert not e.loaded and not FakeTimer.pending()            # idle 181 s: gone
    e.embed(["again"])
    assert e.loaded and e.loads == 2 and len(FakeTimer.pending()) == 1


def test_unload_frees_the_model_and_cancels_the_timer():
    e, _ = stub()
    e.embed(["a"])
    (timer,) = FakeTimer.pending()
    e.unload()
    assert not e.loaded and timer.cancelled and not FakeTimer.pending()
    e.unload()
    e.close()
    assert not e.loaded


def test_a_timer_that_fires_after_unload_does_nothing_and_makes_no_new_timer():
    e, clock = stub()
    e.embed(["a"])
    (timer,) = FakeTimer.pending()
    e.unload()
    clock.t += 1000
    timer.fn()                                                 # a late callback (it was already running when cancelled)
    assert not e.loaded and not FakeTimer.pending()


def test_the_real_timer_unloads_without_any_polling_thread():
    e = Stub(Path("nowhere"), idle_s=0.2)                      # the real threading.Timer
    before = threading.active_count()
    e.embed(["a"])
    assert e.loaded and threading.active_count() == before + 1     # exactly one timer thread
    deadline = time.monotonic() + 3
    while e.loaded and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not e.loaded
    time.sleep(0.1)
    assert threading.active_count() == before                  # and it is gone again


# ------------------------------------------------------------------ threads

def test_calls_from_many_threads_are_serialised_and_never_unload_mid_call():
    e, clock = stub(idle=0.0)                                  # idle time zero: the timer would unload at every chance
    e.delay = 0.01
    errors: list[BaseException] = []

    def work():
        try:
            for _ in range(15):
                out = e.embed(["x", "y"])
                assert out.shape == (2, DIM)
        except BaseException as exc:                           # noqa: BLE001
            errors.append(exc)

    def fire_timers():
        for _ in range(60):
            for t in FakeTimer.pending():
                t.fire()
            time.sleep(0.003)

    threads = [threading.Thread(target=work) for _ in range(6)] + [threading.Thread(target=fire_timers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors and e.max_running == 1                   # one model call at a time, whoever asks


# ------------------------------------------------------------------ helpers

def test_pack_is_float16_768_bytes_and_cosine_survives_it():
    import numpy as np

    rng = np.random.default_rng(1)
    v = rng.normal(size=(2, DIM)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    blob = embed.pack(v[0])
    assert len(blob) == 768
    back = embed.unpack(blob).astype(np.float32)
    assert abs(float(back @ v[0]) - float(v[0] @ v[0])) < 2e-3
    assert abs(float(back @ v[1]) - float(v[0] @ v[1])) < 2e-3


@pytest.mark.parametrize("name,title", [("Offer_letter_Acme.pdf", "Offer letter Acme"), ("CV.pdf", "CV"),
                                        ("MyResume_final-2023.docx", "My Resume final 2023"),
                                        ("report (1).pdf", "report 1"), ("noext", "noext"), ("Résumé_v2.pdf", "Resume v2")])
def test_file_title_is_the_words_of_the_name(name, title):
    assert embed.file_title(name) == title


def test_the_model_spec_is_pinned_and_small():
    m = embed.MODEL
    assert m.id and m.onnx_sha256 and len(m.onnx_sha256) == 64 and len(m.tokenizer_sha256) == 64
    assert 20e6 < m.onnx_size < 60e6 and m.query_prefix.startswith("Represent this sentence")
    assert embed.DIM == 384 and embed.MAX_TOKENS == 256 and embed.IDLE_UNLOAD_S == 180.0


def test_importing_embed_loads_no_heavy_library():
    import subprocess

    code = ("import sys; sys.path.insert(0, %r); import filememory.embed; "
            "print(','.join(m for m in ('onnxruntime', 'tokenizers', 'numpy') if m in sys.modules))"
            % str(Path(__file__).resolve().parents[1]))
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "", out.stdout + out.stderr


# ------------------------------------------------------------------ the download script (no network)

def test_get_embedder_verifies_size_and_sha256_without_downloading(tmp_path):
    import get_embedder as g

    assert g.verify(tmp_path) == [f"{embed.MODEL.onnx_name}: missing", f"{embed.MODEL.tokenizer_name}: missing"]
    (tmp_path / embed.MODEL.onnx_name).write_bytes(b"short")
    (tmp_path / embed.MODEL.tokenizer_name).write_bytes(b"x" * embed.MODEL.tokenizer_size)
    problems = g.verify(tmp_path)
    assert any("5 bytes" in p for p in problems) and any("SHA-256" in p for p in problems)
    assert g.sha256_of(tmp_path / embed.MODEL.onnx_name) == __import__("hashlib").sha256(b"short").hexdigest()


def test_get_embedder_does_nothing_when_the_files_are_already_right(tmp_path, monkeypatch, capsys):
    import get_embedder as g

    monkeypatch.setattr(g, "verify", lambda dest, spec=embed.MODEL: [])
    monkeypatch.setattr(g, "hub_hashes", lambda spec: pytest.fail("must not touch the network when the files verify"))
    assert g.download(tmp_path) == tmp_path
    assert "already here and verified" in capsys.readouterr().out


def test_get_embedder_refuses_a_size_that_differs_from_the_pinned_one(tmp_path, monkeypatch):
    import get_embedder as g

    monkeypatch.setattr(g, "hub_hashes", lambda spec: {spec.onnx_remote: (embed.MODEL.onnx_size + 1, None),
                                                       spec.tokenizer_remote: (embed.MODEL.tokenizer_size, None)})
    with pytest.raises(g.EmbedderDownloadError):
        g.download(tmp_path)
    assert not list(tmp_path.glob("*.onnx"))


# ------------------------------------------------------------------ the real model (skipped when it is not downloaded)

@pytest.fixture(scope="module")
def real():
    e = Embedder(REAL_MODEL_DIR)
    yield e
    e.unload()


@needs_model
def test_real_vectors_are_unit_length_float32_and_deterministic(real):
    import numpy as np

    v = real.embed(["We are pleased to offer you a place.", "Electricity bill for March"])
    assert v.shape == (2, DIM) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)
    same = real.embed(["We are pleased to offer you a place.", "Electricity bill for March"])
    assert float((same * v).sum()) == pytest.approx(2.0, abs=1e-5)             # the same call twice: the same numbers
    alone = real.embed(["We are pleased to offer you a place."])
    # int8 activations are scaled per call, so batching shifts the numbers a little (0.996 or better), never the meaning
    assert float(alone[0] @ v[0]) > 0.99


@needs_model
def test_real_model_knows_an_internship_is_about_an_offer_not_a_bill(real):
    q = real.embed(["the doc about my internship"], is_query=True)[0]
    offer, bill = real.embed(["We offer you a three month placement as a trainee with a monthly stipend of Rs 25,000.",
                              "Electricity bill: units consumed 312 kWh, amount payable Rs 2,188."])
    assert float(q @ offer) > float(q @ bill) + 0.1


@needs_model
def test_real_query_and_passage_conventions_differ(real):
    as_query = real.embed(["internship letter"], is_query=True)[0]
    as_passage = real.embed(["internship letter"], is_query=False)[0]
    assert 0.5 < float(as_query @ as_passage) < 0.999            # the instruction prefix really changes the query vector


@needs_model
def test_real_long_text_is_cut_at_256_tokens_and_empty_text_is_fine(real):
    import numpy as np

    long = "word " * 5000
    v = real.embed([long, "", "   "])
    assert v.shape == (3, DIM) and np.isfinite(v).all() and np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-3)
    assert max(len(e.ids) for e in real._tok.encode_batch([long])) <= embed.MAX_TOKENS


@needs_model
def test_real_model_unloads_by_itself_and_gives_the_memory_back():
    e = Embedder(REAL_MODEL_DIR, idle_s=0.4)
    try:
        before = embed.rss_mb()
        e.embed(["warm up the model"])
        assert e.loaded and e.last_load_ms > 0
        loaded = embed.rss_mb()
        deadline = time.monotonic() + 5
        while e.loaded and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not e.loaded
        assert embed.rss_mb() < loaded - 15 and loaded > before           # the model's memory really went back
    finally:
        e.unload()


@needs_model
def test_real_tokenizer_tells_random_letters_from_words(real):
    real.embed(["load the tokenizer"])
    assert real.letters_per_piece("jhzfwyhcsjqpkxojtcdqnfyk") < 2.1
    assert real.letters_per_piece("qzxwv kjhgf plmnb rtyuo") < 2.1
    for ok in ("the doc about my internship", "paper showing my grades", "what I pay for the flat", "appendicectomy", "kubernetes"):
        assert real.letters_per_piece(ok) > 2.1, ok
    real.unload()
    assert real.letters_per_piece("anything") is None                          # nothing loaded: no answer
