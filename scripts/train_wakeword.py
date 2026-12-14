"""Train the custom "hey zynx" wake word (said "hey zinks") for openWakeWord, locally.

    .venv\\Scripts\\python scripts\\train_wakeword.py               # everything, about 20-30 min on an i5-10500H
    .venv\\Scripts\\python scripts\\train_wakeword.py --personal    # also learn from your own recordings
    .venv\\Scripts\\python scripts\\train_wakeword.py --stage train # redo one stage; earlier stages are cached

The plan's L2 step trains in openWakeWord's Colab notebook. This does the same thing on this PC, without
PyTorch, so it is reproducible:

  download  openWakeWord's published negative features from Hugging Face (davidscripka/openwakeword_features):
            the ~10.7 h false-positive validation stream (185 MB) and a few slices of the 2,000 h ACAV100M
            training features (HTTP range requests, ~25 MB each, never the 17 GB file), plus the
            multi-speaker Piper voice en_US-libritts_r-medium (904 speakers) used to synthesise speech.
  synth     "hey zynx" in spelling/phoneme variants from many speakers, speeds and noise settings
            (speakers are split train / val / test, test speakers are never trained on); confusable phrases
            ("hey jinx", "hey zinc", "hey sinks", "hey siri", "okay google"...) and ordinary sentences from the
            same speakers. A few clips are transcribed with faster-whisper as a pronunciation check.
  features  augmentation (gain, background babble / noise / hum / music-like signals, simple synthetic room
            reverb, mic EQ, mild distortion, speed/pitch, time shift with the phrase at the END of the 2 s window
            as openWakeWord expects), then openWakeWord's own frozen melspectrogram + embedding ONNX models:
            every example becomes 16 x 96 embedding frames, exactly what a wake word model sees live.
  train     a small numpy MLP (1536 -> hidden -> hidden -> 1) with class-balanced batches and hard-negative
            mining. The threshold is chosen on half of the validation stream (interleaved 10-min blocks), and
            the output is shifted so that this threshold becomes 0.5. Recall is measured on held-out speakers
            (and on 5 different Piper voices never used in training); false accepts per hour on the OTHER half
            of the validation stream, streamed frame by frame through voice.count_wakes (the exact WakeGate
            logic and minimum gap voice.py uses live).
  export    assets/wakeword/hey_zynx.onnx (input [1, 16, 96], output [1, 1] in 0..1; openWakeWord loads it
            with Model(wakeword_models=[path], inference_framework="onnx")) and hey_zynx.json (metrics,
            threshold, data recipe, versions, licences).
  verify    held-out "hey zynx" clips and confusables are played, with no microphone, through the real
            voice.VoiceEngine code path (openWakeWord streaming, WakeGate, cooldown); wakes are counted.

--personal adds data/wakeword/positive/*.wav (your own "hey zynx" takes, weighted) and data/wakeword/room/*.wav
(your room's sound: background for augmentation, negatives, and a held-out room false-accept check). Record them
with scripts/record_wakeword.py. Everything downloaded or generated stays in data/models/wakeword/ (gitignored).
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import math
import platform
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
import voice  # noqa: E402  (WakeGate / count_wakes: the exact gate the app uses)

log = logging.getLogger("zynx.train_wakeword")

SR = 16000
WIN = 16                       # embedding frames per model input (1.28 s of features, ~2 s of audio)
EMB = 96
CLIP = 32000                   # 2.0 s of audio -> exactly 16 embedding frames
FRAME_S = voice.FRAME_S        # one embedding frame per 80 ms
MODEL_NAME = "hey_zynx"
WORK_DIR = config.DATA_DIR / "models" / "wakeword"
PIPER_DIR = config.DATA_DIR / "models" / "piper"
PERSONAL_DIR = config.DATA_DIR / "wakeword"
OUT_DIR = config.ASSETS_DIR / "wakeword"

TRAIN_VOICE = "en_US-libritts_r-medium"
EXTRA_TEST_VOICES = ("en_US-hfc_female-medium", "en_US-amy-medium", "en_GB-alba-medium", "en_US-ryan-medium",
                     "en_US-lessac-medium")
FEATURES_URL = "https://huggingface.co/datasets/davidscripka/openwakeword_features/resolve/main"
VALIDATION_FILE = "validation_set_features.npy"
VALIDATION_BYTES = 184_836_608
ACAV_FILE = "openwakeword_features_ACAV100M_2000_hrs_16bit.npy"
ACAV_HEADER = 128
ACAV_SHAPE = (5_625_000, 16, 96)
VAL_BLOCK_FRAMES = 7500        # 10 min blocks, alternately assigned to the tuning half (A) and the test half (B)

LICENCES = {
    "openwakeword_features (validation set, ACAV100M slices)": "CC BY-NC-SA 4.0 (personal, non-commercial use)",
    "piper voice en_US-libritts_r-medium (LibriTTS-R)": "CC BY 4.0",
    "piper-tts": "GPL-3.0 (used as a tool; not shipped in the model)",
    "openWakeWord melspectrogram + embedding models": "Apache-2.0 (Google speech_embedding)",
    "extra test voices": "hfc_female CC BY-NC-SA 4.0, amy see mimic3-voices, alba CC BY 4.0, "
                         "ryan CC BY-NC-SA 4.0, lessac Blizzard 2013 licence",
    "this model": "personal, non-commercial use (trained on CC BY-NC-SA features)",
}

# ---------------------------------------------------------------------------------------------- texts

# All of these phonemise to "heɪ zˈɪŋks"; punctuation changes the prosody. Raw [[phonemes]] add accents.
POSITIVE_TEXTS = (
    "hey zynx", "hey zinks", "hey zinx", "hay zinks", "hey, zinks", "hey zinks!", "hey zinks.", "Hey, Zynx!",
    "hey zinks?", "hey... zinks",
    "[[hˈeɪ zˈɪŋks]]", "[[hˈe zˈɪŋks]]", "[[hˈeː zˈɪŋks]]", "[[hˌeɪ zˈɪŋks]]", "[[hˈɛ zˈɪŋks]]",
    "[[heɪ zˈɪŋks]]", "[[hˈeɪ zˈɪŋkz]]", "[[hˈeɪ, zˈɪŋks]]",
)

CONFUSABLE_TEXTS = (
    "hey jinx", "hey zinc", "hey sinks", "hey links", "hey six", "hey sync", "hey thinks", "hey zach", "hey siri",
    "hey jarvis", "okay google", "hey google", "alexa", "hey", "hey!", "hey there", "zinc", "jinx", "sinks", "links",
    "hey kids", "hey things", "hey jeans", "hey sins", "hey zing", "hey zip", "hey zen", "hey sphinx", "hey minx",
    "hey lynx", "hey winks", "hey pinks", "hey inks", "hey rinks", "hey kinks", "hey jinks", "hey jake", "hey zeke",
    "hey sam", "hey max", "hey alex", "hey rex", "hey stinks", "hey drinks", "hey blinks", "hey thanks",
    "hey banks", "hey tanks", "hey kings", "hey wings", "hey zoom", "hey sis", "hey zack", "say zinc", "hey zebra",
    "they sink", "hey, sync it", "hey cortana", "hey mycroft", "hey buddy", "hey you", "hey man", "hey guys",
    "hey, I think so", "hey six links", "a zinc sink", "hey jinx!", "hey, sinks.", "hey, links?", "hey, six!",
    "hey zinnia", "hey sings", "hey skinks", "hey zigs", "hey jigs", "hey this", "hey sis, thanks",
    "these links", "his inks", "the sphinx", "hey, mix it", "hey fix it", "hey kicks", "okay, thanks",
    "high six", "hey, think", "hey thinkers", "hey zinger", "hey singer",
)

COMMANDS = (
    "volume thirty", "open chrome", "what time is it", "set a timer for ten minutes", "what's the weather today",
    "lock the computer", "mute", "next song", "pause the music", "remind me to call mom at six",
    "what's on my calendar today", "find my resume", "open the latest download", "battery status",
    "what's eating my RAM", "brightness sixty", "send me the latest screenshot", "search best python course",
    "focus fifty minutes", "night mode on", "add milk to my shopping list", "what's on my to do list",
    "message Rahul on WhatsApp running late", "summarise this PDF", "close notepad", "switch to VS Code",
    "what's running", "play", "previous song", "go to sleep", "unmute", "volume up", "stop", "morning brief",
)

SENTENCES = (
    "I think so too.", "The kitchen sink is leaking again.", "Please sync my files before the meeting.",
    "Zinc is good for your immune system.", "Can you send me the links?", "The lynx is a wild cat.",
    "He winked at me from across the room.", "She jinxed it by talking about it.", "That really stinks.",
    "Let's get drinks after work.", "Six o'clock is fine with me.", "The ink is not dry yet.",
    "It sinks straight to the bottom.", "Think about it for a minute.", "The Sphinx is in Egypt.",
    "These things happen all the time.", "Thanks a lot for your help.", "We need to sync the calendars.",
    "Hey, how are you doing today?", "Hey there, long time no see.", "Is it going to rain tomorrow?",
    "I left my keys on the table.", "The train was twenty minutes late.", "Could you pass the salt please?",
    "My phone battery is almost dead.", "We should paint the kitchen blue.", "The kids are playing outside.",
    "I need to buy some groceries.", "What do you want for dinner tonight?", "The movie starts at nine.",
    "Turn left at the next signal.", "She is reading a book about history.", "The meeting has been moved to Monday.",
    "I can't find my glasses anywhere.", "The coffee is too hot to drink.", "Did you watch the match yesterday?",
    "Our flight leaves early in the morning.", "Please close the window, it's cold.", "He plays the guitar very well.",
    "The printer is out of paper again.", "Let me check my schedule first.", "The bus stop is around the corner.",
    "I'll call you back in five minutes.", "The dog barked at the mailman.", "This soup needs more salt.",
    "We are going to the beach this weekend.", "The traffic was terrible this morning.",
    "Can you help me move this table?", "I forgot to water the plants.", "The baby is finally asleep.",
    "Jinx, you owe me a soda.", "The zinc roof was shining in the sun.", "Click the second link on the page.",
    "He thinks the plan will work.", "The ship sinks slowly into the sea.", "Six links in a chain.",
    "The kings and queens of England.", "Birds flap their wings.", "Let's play a game of chess.",
    "Do you have any plans for the holidays?", "My laptop is running very slowly today.",
    "Okay Google, what's the weather?", "Hey Siri, set an alarm.", "Alexa, play some music.",
    "The answer is forty two.", "I would like a cup of tea please.", "Open the door for the guests.",
    "Remember to bring your umbrella.", "The price of onions went up again.", "We watched the sunset from the hill.",
    "The teacher asked us to read chapter six.", "Please speak a little louder.", "The library closes at eight.",
    "I'm thinking of learning to cook.", "There's a strange noise in the engine.", "Sing a song for me.",
    "The football match was really exciting.", "He took the stairs instead of the lift.",
    "Hey, can you hear me now?", "Hey, wait for me!", "Hey, that's mine!", "Hey everyone, dinner is ready.",
    "The sink is full of dirty dishes.", "Is the internet working for you?", "Turn off the lights when you leave.",
    "Excuse me, where is the station?", "I have a doctor's appointment on Friday.", "The rice is almost cooked.",
)

# Words used to build more "hey X" confusables and filler sentences from templates.
_HEY_WORDS = ("jinx", "zinc", "sinks", "links", "six", "sync", "thinks", "things", "kings", "wings", "inks",
              "pinks", "winks", "minx", "sphinx", "stinks", "drinks", "blinks", "jeans", "zen", "zip", "zoo", "max",
              "rex", "jack", "zeke", "jake", "sis", "kids", "siri", "jarvis", "google", "alexa", "cortana", "man",
              "buddy", "bingo", "ringo", "zigzag", "zillow", "zinger", "singer", "sync up", "zinc oxide")
_GREETINGS = ("hey", "hi", "hello", "okay", "yo", "hay", "say", "hey hey", "oh hey")


def confusable_texts() -> list[str]:
    out = list(CONFUSABLE_TEXTS)
    for g in _GREETINGS:
        for w in _HEY_WORDS:
            out.append(f"{g} {w}")
    return sorted(set(out))


def sentence_texts() -> list[str]:
    return sorted(set(SENTENCES) | set(COMMANDS) | {c + "." for c in COMMANDS})


def phoneme_core(phonemes: Sequence[Sequence[str]]) -> str:
    """Phonemes without stress marks, punctuation and spaces: what two texts must not share with the positive."""
    flat = "".join("".join(p) for p in phonemes)
    return "".join(c for c in flat if c not in "ˈˌ ,.!?;:-'\"…()")


# ---------------------------------------------------------------------------------------------- audio utils

def resample(x: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    from scipy.signal import resample_poly

    g = math.gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def trim_silence(x: np.ndarray, rel: float = 0.03, margin_s: float = 0.03) -> np.ndarray:
    """Cut leading/trailing near-silence (frames under `rel` of the loudest 10 ms frame)."""
    if x.size == 0:
        return x
    hop = SR // 100
    n = x.size // hop
    if n == 0:
        return x
    env = np.sqrt(np.mean(np.square(x[:n * hop].reshape(n, hop).astype(np.float32)), axis=1))
    peak = float(env.max())
    if peak <= 0:
        return x[:0]
    on = np.nonzero(env >= rel * peak)[0]
    m = int(margin_s * SR)
    a = max(0, on[0] * hop - m)
    b = min(x.size, (on[-1] + 1) * hop + m)
    return x[a:b]


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64))))) if x.size else 0.0


def read_wav(path: Path) -> np.ndarray:
    """Mono float32 16 kHz from a PCM16 wav (any rate / channel count)."""
    with wave.open(str(path), "rb") as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if width != 2:
            raise ValueError(f"{path.name}: only 16-bit PCM wav is supported")
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return resample(data.astype(np.float32) / 32768.0, sr)


def write_wav(path: Path, x: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = x if x.dtype == np.int16 else to_int16(x)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


# ---------------------------------------------------------------------------------------------- noise makers

def colored_noise(rng: np.random.Generator, n: int, beta: float) -> np.ndarray:
    """1/f^beta noise: 0 white, 1 pink, 2 brown. Unit RMS."""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1] if n > 1 else 1.0
    spec = spec / np.power(f, beta / 2.0)
    x = np.fft.irfft(spec, n)
    return (x / (rms(x) + 1e-9)).astype(np.float32)


def hum(rng: np.random.Generator, n: int) -> np.ndarray:
    """Fan / mains hum: a few low harmonics plus brown noise."""
    t = np.arange(n) / SR
    base = rng.choice([50.0, 60.0, 100.0, 120.0]) * rng.uniform(0.98, 1.02)
    x = sum(rng.uniform(0.2, 1.0) * np.sin(2 * np.pi * base * k * t + rng.uniform(0, 6.3)) for k in (1, 2, 3))
    x = x + 0.5 * colored_noise(rng, n, 2.0)
    return (x / (rms(x) + 1e-9)).astype(np.float32)


def music_like(rng: np.random.Generator, n: int) -> np.ndarray:
    """Notes with harmonics and envelopes over a beat, with noise-burst percussion. Unit RMS."""
    out = np.zeros(n, dtype=np.float32)
    bpm = rng.uniform(70, 150)
    beat = int(SR * 60 / bpm)
    pos = 0
    scale = 220.0 * 2 ** (np.array([0, 2, 4, 5, 7, 9, 11, 12]) / 12)
    while pos < n:
        length = int(beat * rng.choice([0.5, 1, 1, 2]))
        seg = np.arange(min(length, n - pos)) / SR
        for _ in range(rng.integers(1, 4)):
            f0 = rng.choice(scale) * rng.choice([0.5, 1, 2])
            note = sum((0.6 ** k) * np.sin(2 * np.pi * f0 * (k + 1) * seg) for k in range(4))
            env = np.exp(-seg * rng.uniform(1.5, 6.0))
            out[pos:pos + seg.size] += (note * env).astype(np.float32)
        if rng.random() < 0.6:                                   # drum hit
            d = min(int(0.06 * SR), n - pos)
            out[pos:pos + d] += (rng.standard_normal(d) * np.exp(-np.arange(d) / (0.012 * SR)) * 2).astype(np.float32)
        pos += length
    return out / (rms(out) + 1e-9)


def synthetic_rir(rng: np.random.Generator) -> np.ndarray:
    """A simple room impulse response: direct path + exponentially decaying noise tail (RT60 0.15-0.8 s)."""
    rt60 = rng.uniform(0.15, 0.8)
    n = int(SR * min(1.0, rt60 * 1.2))
    t = np.arange(n) / SR
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    pre = int(rng.uniform(0.002, 0.02) * SR)                     # first reflections arrive a little later
    tail[:pre] = 0
    rir = tail * rng.uniform(0.2, 0.8)
    rir[0] = 1.0
    return (rir / np.sqrt(np.sum(rir ** 2))).astype(np.float32)


# ---------------------------------------------------------------------------------------------- augmentation

@dataclass
class AugConfig:
    snr_db: tuple[float, float] = (5.0, 30.0)     # speech-to-background ratio
    p_background: float = 0.8
    p_reverb: float = 0.45
    p_eq: float = 0.5
    p_distort: float = 0.1
    p_speed: float = 0.3
    peak_dbfs: tuple[float, float] = (-32.0, -2.0)
    end_jitter_s: tuple[float, float] = (0.0, 0.2)


class Augmenter:
    """Places a clip in a fixed-length window and makes it sound like a real room and microphone."""

    def __init__(self, rng: np.random.Generator, backgrounds: Sequence[np.ndarray] = (),
                 rooms: Sequence[np.ndarray] = (), cfg: Optional[AugConfig] = None) -> None:
        from scipy.signal import butter

        self.rng = rng
        self.backgrounds = [b for b in backgrounds if b.size >= SR // 2]
        self.rooms = [r for r in rooms if r.size >= SR // 2]
        self.cfg = cfg or AugConfig()
        self._filters = []
        for lo in (60, 120, 200, 300):
            for hi in (3400, 4500, 6000, 7600):
                self._filters.append(butter(2, [lo, hi], btype="bandpass", fs=SR, output="sos"))

    # one clip ------------------------------------------------------------------------------------------
    def colour(self, x: np.ndarray) -> np.ndarray:
        """Speed/pitch, mic EQ, distortion and reverb on the dry clip."""
        from scipy.signal import fftconvolve, sosfilt

        r, c = self.rng, self.cfg
        if r.random() < c.p_speed:
            f = r.uniform(0.9, 1.1)
            n = max(1, int(x.size / f))
            x = np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)
        if r.random() < c.p_eq:
            x = sosfilt(self._filters[r.integers(len(self._filters))], x).astype(np.float32)
        if r.random() < c.p_distort:
            k = r.uniform(1.0, 4.0)
            x = (np.tanh(k * x / (np.abs(x).max() + 1e-9)) / np.tanh(k)).astype(np.float32)
        if r.random() < c.p_reverb:
            y = fftconvolve(x, synthetic_rir(r))[: x.size + SR // 4]
            x = (y * (np.abs(x).max() / (np.abs(y).max() + 1e-9))).astype(np.float32)
        return x

    def background(self, n: int) -> np.ndarray:
        r = self.rng
        kinds = ["white", "pink", "brown", "hum", "music"]
        if self.backgrounds:
            kinds += ["babble"] * 4
        if self.rooms:
            kinds += ["room"] * 5
        kind = kinds[r.integers(len(kinds))]
        if kind == "babble":
            parts = []
            for _ in range(r.integers(1, 4)):
                parts.append(self._crop(self.backgrounds[r.integers(len(self.backgrounds))], n) * r.uniform(0.4, 1.0))
            x = np.sum(parts, axis=0)
        elif kind == "room":
            x = self._crop(self.rooms[r.integers(len(self.rooms))], n)
        elif kind == "hum":
            x = hum(r, n)
        elif kind == "music":
            x = music_like(r, n)
        else:
            x = colored_noise(r, n, {"white": 0.0, "pink": 1.0, "brown": 2.0}[kind])
        return (x / (rms(x) + 1e-9)).astype(np.float32)

    def _crop(self, x: np.ndarray, n: int) -> np.ndarray:
        if x.size >= n:
            a = self.rng.integers(0, x.size - n + 1)
            return x[a:a + n].astype(np.float32)
        reps = int(math.ceil(n / x.size))
        return np.tile(x, reps)[:n].astype(np.float32)

    def place(self, x: np.ndarray, total: int, where: str = "end", pre: int = 0) -> tuple[np.ndarray, int]:
        """Put x in a `total`-sample canvas. "end": the clip ends 0-200 ms before the window end (openWakeWord's
        convention), "random": anywhere. Returns (canvas, sample index where the clip ends)."""
        canvas = np.zeros(total, dtype=np.float32)
        if x.size > total:
            x = x[-total:]
        if where == "end":
            jit = int(self.rng.uniform(*self.cfg.end_jitter_s) * SR)
            end = total - jit
        elif where == "at":
            end = min(total, pre + x.size)
        else:
            end = int(self.rng.integers(x.size, total + 1))
        start = max(0, end - x.size)
        canvas[start:end] = x[x.size - (end - start):]
        return canvas, end

    def mix(self, canvas: np.ndarray, speech_rms: float) -> np.ndarray:
        r, c = self.rng, self.cfg
        y = canvas
        if r.random() < c.p_background:
            snr = r.uniform(*c.snr_db)
            ref = speech_rms if speech_rms > 0 else 0.05
            y = y + self.background(y.size) * (ref / (10 ** (snr / 20)))
        peak = float(np.abs(y).max())
        if peak <= 0:
            return y
        target = 10 ** (r.uniform(*c.peak_dbfs) / 20)
        return (y * (target / peak)).astype(np.float32)

    def __call__(self, x: np.ndarray, total: int = CLIP, where: str = "end") -> np.ndarray:
        x = self.colour(x)
        canvas, _end = self.place(x, total, where)
        return self.mix(canvas, rms(x[np.abs(x) > 0.02 * (np.abs(x).max() + 1e-9)]) if x.size else 0.0)

    def stream(self, x: np.ndarray, pre_s: float = 1.5, post_s: float = 1.2) -> tuple[np.ndarray, int]:
        """A clip with background before and after it (a live-like stream). Returns (audio, end sample)."""
        x = self.colour(x)
        pre, post = int(pre_s * SR), int(post_s * SR)
        canvas, end = self.place(x, pre + x.size + post, "at", pre=pre)
        active = x[np.abs(x) > 0.02 * (np.abs(x).max() + 1e-9)] if x.size else x
        return self.mix(canvas, rms(active)), end


def noise_window(rng: np.random.Generator, n: int = CLIP) -> np.ndarray:
    """A negative window with no speech at all: silence, noise, hum or music at a random level."""
    kind = rng.integers(6)
    if kind == 0:
        x = rng.standard_normal(n).astype(np.float32) * 0.001
    elif kind == 1:
        x = colored_noise(rng, n, rng.choice([0.0, 1.0, 2.0]))
    elif kind == 2:
        x = hum(rng, n)
    elif kind == 3:
        x = music_like(rng, n)
    elif kind == 4:                                               # clicks and knocks
        x = colored_noise(rng, n, 1.0) * 0.05
        for _ in range(rng.integers(1, 6)):
            p = rng.integers(0, n - 800)
            x[p:p + 800] += rng.standard_normal(800).astype(np.float32) * np.exp(-np.arange(800) / 120.0) * 3
    else:
        x = music_like(rng, n) + colored_noise(rng, n, 1.0) * rng.uniform(0.1, 1.0)
    peak = float(np.abs(x).max()) + 1e-9
    return (x * (10 ** (rng.uniform(-50, -3) / 20) / peak)).astype(np.float32)


# ---------------------------------------------------------------------------------------------- speakers

def split_speakers(n: int, seed: int, val_frac: float = 0.1, test_frac: float = 0.2) -> dict[str, np.ndarray]:
    """Disjoint train / val / test speaker ids (test speakers never appear in training)."""
    ids = np.random.default_rng(seed).permutation(n)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    return {"test": np.sort(ids[:n_test]), "val": np.sort(ids[n_test:n_test + n_val]),
            "train": np.sort(ids[n_test + n_val:])}


# ---------------------------------------------------------------------------------------------- piper synthesis

class PiperSynth:
    """One Piper voice, safe to call from a few threads (onnxruntime sessions are thread-safe)."""

    def __init__(self, model_path: Path, threads: int = 2) -> None:
        import onnxruntime as ort
        from piper import PiperVoice
        from piper.config import PiperConfig

        with open(f"{model_path}.json", "r", encoding="utf-8") as f:
            cfg = PiperConfig.from_dict(json.load(f))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.voice = PiperVoice(config=cfg, session=ort.InferenceSession(str(model_path), sess_options=opts,
                                                                         providers=["CPUExecutionProvider"]))
        self.sample_rate = cfg.sample_rate
        self.num_speakers = cfg.num_speakers

    def phonemes(self, text: str) -> list[list[str]]:
        return self.voice.phonemize(text)

    def __call__(self, text: str, speaker: Optional[int] = None, length_scale: float = 1.0,
                 noise_scale: float = 0.5, noise_w: float = 0.6) -> np.ndarray:
        from piper.config import SynthesisConfig

        syn = SynthesisConfig(speaker_id=speaker if self.num_speakers > 1 else None, length_scale=length_scale,
                              noise_scale=noise_scale, noise_w_scale=noise_w)
        parts = [c.audio_float_array for c in self.voice.synthesize(text, syn)]
        x = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        return trim_silence(resample(x, self.sample_rate))


@dataclass
class ClipSet:
    """Variable-length int16 clips stored back to back."""
    audio: np.ndarray
    offsets: np.ndarray
    text: np.ndarray
    speaker: np.ndarray

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def clip(self, i: int) -> np.ndarray:
        return self.audio[self.offsets[i]:self.offsets[i + 1]].astype(np.float32) / 32768.0

    @staticmethod
    def build(clips: list[np.ndarray], texts: list[str], speakers: list[int]) -> "ClipSet":
        offs = np.zeros(len(clips) + 1, dtype=np.int64)
        offs[1:] = np.cumsum([c.size for c in clips])
        audio = np.concatenate([to_int16(c) for c in clips]) if clips else np.zeros(0, dtype=np.int16)
        return ClipSet(audio, offs, np.array(texts), np.array(speakers, dtype=np.int32))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, audio=self.audio, offsets=self.offsets, text=self.text, speaker=self.speaker)

    @staticmethod
    def load(path: Path) -> "ClipSet":
        d = np.load(path)
        return ClipSet(d["audio"], d["offsets"], d["text"], d["speaker"])


def synth_jobs(texts: Sequence[str], speakers: Sequence[int], n: int, rng: np.random.Generator,
               length_scale: tuple[float, float] = (0.8, 1.35)) -> list[tuple[str, int, float, float, float]]:
    """n (text, speaker, length_scale, noise_scale, noise_w) jobs cycling through texts and speakers."""
    jobs = []
    tx = rng.permutation(len(texts))
    sp = rng.permutation(len(speakers))
    for i in range(n):
        jobs.append((texts[tx[i % len(texts)]], int(speakers[sp[i % len(speakers)]]),
                     float(rng.uniform(*length_scale)), float(rng.uniform(0.3, 0.8)), float(rng.uniform(0.3, 0.9))))
        if (i + 1) % len(texts) == 0:
            tx = rng.permutation(len(texts))
    return jobs


def run_synth(synth: PiperSynth, jobs: list[tuple[str, int, float, float, float]], workers: int = 3,
              min_s: float = 0.25, max_s: float = 6.0) -> ClipSet:
    def one(job: tuple[str, int, float, float, float]) -> Optional[np.ndarray]:
        text, spk, ls, ns, nw = job
        try:
            x = synth(text, spk, ls, ns, nw)
        except Exception as exc:
            log.debug("synth failed for %r: %s", text, exc)
            return None
        return x if min_s * SR <= x.size <= max_s * SR else None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(one, jobs))
    keep = [(x, j) for x, j in zip(out, jobs) if x is not None]
    return ClipSet.build([x for x, _ in keep], [j[0] for _, j in keep], [j[1] for _, j in keep])


# ---------------------------------------------------------------------------------------------- features

class Embedder:
    """openWakeWord's frozen melspectrogram + speech-embedding ONNX models (the live feature extractor)."""

    def __init__(self, ncpu: int = 4) -> None:
        from openwakeword.utils import AudioFeatures

        self.ncpu = ncpu
        self.af = AudioFeatures(inference_framework="onnx", ncpu=ncpu)

    def fixed(self, clips: np.ndarray, batch: int = 128) -> np.ndarray:
        """(N, 32000) int16 -> (N, 16, 96) float16."""
        out = np.empty((clips.shape[0], WIN, EMB), dtype=np.float16)
        for i in range(0, clips.shape[0], batch):
            out[i:i + batch] = self.af.embed_clips(clips[i:i + batch], batch_size=batch, ncpu=self.ncpu)
        return out

    def stream(self, x: np.ndarray) -> np.ndarray:
        """1-D int16 audio of any length >= 2 s -> (frames, 96) float32 embedding stream."""
        if x.size < CLIP:
            x = np.concatenate([np.zeros(CLIP - x.size, dtype=np.int16), x])
        return np.asarray(self.af._get_embeddings(x), dtype=np.float32).reshape(-1, EMB)


def embed_generated(emb: Embedder, make: Callable[[int], np.ndarray], n: int, chunk: int = 256) -> np.ndarray:
    """Embed n generated 2 s clips (make(k) -> float32 audio) in chunks, so audio never piles up in RAM."""
    out = np.empty((n, WIN, EMB), dtype=np.float16)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        batch = np.stack([to_int16(make(k)) for k in range(a, b)])
        out[a:b] = emb.fixed(batch)
    return out


def windows(stream: np.ndarray, stride: int = 1) -> np.ndarray:
    """(T, 96) -> (n, 16, 96) sliding windows (a view when stride == 1)."""
    if stream.shape[0] < WIN:
        return np.zeros((0, WIN, EMB), dtype=stream.dtype)
    v = np.lib.stride_tricks.sliding_window_view(stream, WIN, axis=0)    # (T-15, 96, 16)
    return np.swapaxes(v, 1, 2)[::stride]


# ---------------------------------------------------------------------------------------------- the classifier

class Mlp:
    """Flatten(16x96) -> standardise -> Dense+ReLU -> Dense+ReLU -> Dense -> sigmoid, trained with Adam in numpy."""

    def __init__(self, hidden: int = 64, seed: int = 0, n_in: int = WIN * EMB) -> None:
        r = np.random.default_rng(seed)
        self.n_in, self.hidden = n_in, hidden
        self.mu = np.zeros(n_in, dtype=np.float32)
        self.sd = np.ones(n_in, dtype=np.float32)
        self.p = {
            "W1": (r.standard_normal((n_in, hidden)) * math.sqrt(2 / n_in)).astype(np.float32),
            "b1": np.zeros(hidden, dtype=np.float32),
            "W2": (r.standard_normal((hidden, hidden)) * math.sqrt(2 / hidden)).astype(np.float32),
            "b2": np.zeros(hidden, dtype=np.float32),
            "W3": (r.standard_normal((hidden, 1)) * math.sqrt(1 / hidden)).astype(np.float32),
            "b3": np.zeros(1, dtype=np.float32),
        }
        self.shift = 0.0                     # subtracted from the final logit (threshold calibration)
        self._m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self._t = 0

    def fit_scaler(self, X: np.ndarray) -> None:
        X = X.reshape(X.shape[0], -1).astype(np.float32)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-3

    def _prep(self, X: np.ndarray) -> np.ndarray:
        return (X.reshape(X.shape[0], -1).astype(np.float32) - self.mu) / self.sd

    def logits(self, X: np.ndarray, batch: int = 8192) -> np.ndarray:
        out = np.empty(X.shape[0], dtype=np.float32)
        p = self.p
        for i in range(0, X.shape[0], batch):
            h = np.maximum(self._prep(X[i:i + batch]) @ p["W1"] + p["b1"], 0)
            h = np.maximum(h @ p["W2"] + p["b2"], 0)
            out[i:i + batch] = (h @ p["W3"] + p["b3"])[:, 0] - self.shift
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        z = self.logits(X)
        return (1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))).astype(np.float32)

    def step(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, lr: float, rng: np.random.Generator,
             weight_decay: float = 1e-4, dropout: float = 0.2, input_noise: float = 0.1) -> float:
        p = self.p
        x = self._prep(X)
        if input_noise > 0:
            x = x + rng.standard_normal(x.shape, dtype=np.float32) * np.float32(input_noise)
        a1 = x @ p["W1"] + p["b1"]
        h1 = np.maximum(a1, 0)
        mask = (rng.random(h1.shape) >= dropout).astype(np.float32) / (1 - dropout) if dropout > 0 else 1.0
        h1d = h1 * mask
        a2 = h1d @ p["W2"] + p["b2"]
        h2 = np.maximum(a2, 0)
        z = (h2 @ p["W3"] + p["b3"])[:, 0]
        # weighted binary cross-entropy on logits (stable form)
        loss = float(np.sum(w * (np.logaddexp(0, z) - y * z)) / np.sum(w))
        dz = (w * (1 / (1 + np.exp(-np.clip(z, -60, 60))) - w * y) / np.sum(w))[:, None].astype(np.float32)
        g = {"W3": h2.T @ dz, "b3": dz.sum(0)}
        dh2 = (dz @ p["W3"].T) * (a2 > 0)
        g["W2"], g["b2"] = h1d.T @ dh2, dh2.sum(0)
        dh1 = (dh2 @ p["W2"].T) * mask * (a1 > 0)
        g["W1"], g["b1"] = x.T @ dh1, dh1.sum(0)
        self._t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in p:
            self._m[k] = b1 * self._m[k] + (1 - b1) * g[k]
            self._v[k] = b2 * self._v[k] + (1 - b2) * g[k] * g[k]
            mh = self._m[k] / (1 - b1 ** self._t)
            vh = self._v[k] / (1 - b2 ** self._t)
            p[k] -= (lr * (mh / (np.sqrt(vh) + eps) + (weight_decay * p[k] if k.startswith("W") else 0))).astype(np.float32)
        return loss

    # ONNX -------------------------------------------------------------------------------------------------
    def to_onnx(self, path: Path, name: str = MODEL_NAME) -> int:
        """Write an openWakeWord-compatible model: input [1, 16, 96] float32 -> output [1, 1] score in 0..1.

        The standardisation is folded into the first layer and the calibration shift into the last bias."""
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        W1 = (self.p["W1"] / self.sd[:, None]).astype(np.float32)
        b1 = (self.p["b1"] - (self.mu / self.sd) @ self.p["W1"]).astype(np.float32)
        b3 = (self.p["b3"] - self.shift).astype(np.float32)
        inits = [numpy_helper.from_array(W1, "W1"), numpy_helper.from_array(b1, "b1"),
                 numpy_helper.from_array(self.p["W2"], "W2"), numpy_helper.from_array(self.p["b2"], "b2"),
                 numpy_helper.from_array(self.p["W3"], "W3"), numpy_helper.from_array(b3, "b3"),
                 numpy_helper.from_array(np.array([1, WIN * EMB], dtype=np.int64), "flat_shape")]
        nodes = [
            helper.make_node("Reshape", ["input", "flat_shape"], ["flat"]),
            helper.make_node("Gemm", ["flat", "W1", "b1"], ["a1"]),
            helper.make_node("Relu", ["a1"], ["h1"]),
            helper.make_node("Gemm", ["h1", "W2", "b2"], ["a2"]),
            helper.make_node("Relu", ["a2"], ["h2"]),
            helper.make_node("Gemm", ["h2", "W3", "b3"], ["z"]),
            helper.make_node("Sigmoid", ["z"], [name]),
        ]
        graph = helper.make_graph(nodes, name,
                                  [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, WIN, EMB])],
                                  [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 1])], inits)
        model = helper.make_model(graph, producer_name="zynx-train-wakeword",
                                  opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        onnx.checker.check_model(model)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = model.SerializeToString()
        path.write_bytes(data)
        return len(data)

    def state(self) -> dict[str, np.ndarray]:
        d = {k: v for k, v in self.p.items()}
        d.update(mu=self.mu, sd=self.sd, shift=np.array([self.shift], dtype=np.float32))
        return d


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


@dataclass
class Pool:
    X: np.ndarray                    # (n, 16, 96) float16
    label: int
    frac: float                      # share of each batch drawn from this pool
    weight: float = 1.0              # extra loss weight for its examples


def train_mlp(model: Mlp, pools: dict[str, Pool], steps: int, batch: int = 512, lr: float = 1e-3,
              seed: int = 0, neg_weight: tuple[float, float] = (1.0, 8.0), log_every: int = 1000,
              warmup: int = 200) -> list[float]:
    """Class-balanced minibatches: each pool contributes `frac` of every batch. The negative loss weight
    ramps from neg_weight[0] to neg_weight[1] (pushes false accepts down as training goes on)."""
    rng = np.random.default_rng(seed)
    live = {k: p for k, p in pools.items() if p.X.shape[0] > 0 and p.frac > 0}
    total = sum(p.frac for p in live.values())
    counts = {k: max(1, int(round(batch * p.frac / total))) for k, p in live.items()}
    losses = []
    t0 = time.monotonic()
    for s in range(steps):
        xs, ys, ws = [], [], []
        nw = neg_weight[0] + (neg_weight[1] - neg_weight[0]) * s / max(1, steps - 1)
        for k, p in live.items():
            idx = rng.integers(0, p.X.shape[0], counts[k])
            xs.append(p.X[idx])
            ys.append(np.full(counts[k], p.label, dtype=np.float32))
            ws.append(np.full(counts[k], p.weight * (1.0 if p.label else nw), dtype=np.float32))
        lr_s = lr * min(1.0, (s + 1) / warmup) * (0.5 * (1 + math.cos(math.pi * s / steps)) * 0.95 + 0.05)
        losses.append(model.step(np.concatenate(xs), np.concatenate(ys), np.concatenate(ws), lr_s, rng))
        if log_every and (s + 1) % log_every == 0:
            log.info("  step %d/%d loss %.4f (neg weight %.1f, %.0fs)", s + 1, steps,
                     float(np.mean(losses[-log_every:])), nw, time.monotonic() - t0)
    return losses


# ---------------------------------------------------------------------------------------------- evaluation

def stream_scores(model: Mlp, stream: np.ndarray, chunk: int = 8192) -> np.ndarray:
    """Per-frame scores over a (T, 96) embedding stream: score i uses frames i..i+15, like the live model."""
    n = stream.shape[0] - WIN + 1
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    out = np.empty(n, dtype=np.float32)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        out[a:b] = model.predict(np.ascontiguousarray(windows(stream[a:b + WIN - 1])))
    return out


def fa_events(score_blocks: Iterable[np.ndarray], threshold: float, patience: int) -> int:
    return sum(len(voice.count_wakes(s, threshold, patience)) for s in score_blocks)


def detected(scores: np.ndarray, threshold: float, patience: int) -> bool:
    return len(voice.count_wakes(scores, threshold, patience)) > 0


def threshold_for_fa(score_blocks: list[np.ndarray], hours: float, target_per_hour: float, patience: int,
                     grid: Optional[np.ndarray] = None) -> float:
    """The lowest threshold whose false-accept rate on these blocks is <= target (more recall = lower).

    False accepts only fall as the threshold rises, so this is a binary search over the grid."""
    g = np.sort(grid if grid is not None else np.unique(np.concatenate([np.linspace(0.05, 0.95, 91),
                                                                         1 - np.logspace(-1.3, -6, 60)])))
    lo, hi = 0, len(g) - 1
    if fa_events(score_blocks, float(g[hi]), patience) / hours > target_per_hour:
        return float(g[hi])
    while lo < hi:
        mid = (lo + hi) // 2
        if fa_events(score_blocks, float(g[mid]), patience) / hours <= target_per_hour:
            hi = mid
        else:
            lo = mid + 1
    return float(g[lo])


def validation_blocks(val: np.ndarray, block: int = VAL_BLOCK_FRAMES) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Alternate 10-minute blocks into A (threshold tuning) and B (held-out measurement)."""
    a, b = [], []
    for i, s in enumerate(range(0, val.shape[0], block)):
        (a if i % 2 == 0 else b).append((s, min(val.shape[0], s + block)))
    return a, b


# ---------------------------------------------------------------------------------------------- download

def _http() -> Any:
    import requests

    s = requests.Session()
    s.headers["User-Agent"] = "zynx-train-wakeword/1"
    return s


def parse_npy_header(raw: bytes) -> tuple[tuple[int, ...], np.dtype, int]:
    """(shape, dtype, data offset) from the first bytes of a .npy file."""
    f = io.BytesIO(raw)
    major, _minor = np.lib.format.read_magic(f)
    if major == 1:
        shape, _fortran, dtype = np.lib.format.read_array_header_1_0(f)
    else:
        shape, _fortran, dtype = np.lib.format.read_array_header_2_0(f)
    return tuple(shape), np.dtype(dtype), f.tell()


def fetch_acav_slices(dest: Path, n_slices: int = 6, rows: int = 8192, session: Any = None,
                      url: str = f"{FEATURES_URL}/{ACAV_FILE}") -> Path:
    """Download `n_slices` evenly spaced blocks of `rows` windows from the 17 GB ACAV100M feature file using
    HTTP range requests. Saves (n_slices*rows, 16, 96) float16 to dest."""
    if dest.exists():
        return dest
    s = session or _http()
    r = s.get(url, headers={"Range": "bytes=0-1023"}, timeout=60)
    r.raise_for_status()
    shape, dtype, data_at = parse_npy_header(r.content)
    if len(shape) != 3 or shape[1:] != (WIN, EMB) or dtype != np.float16:
        raise ValueError(f"unexpected ACAV feature file layout {shape} {dtype}")
    row_bytes = WIN * EMB * 2
    out = np.empty((n_slices * rows, WIN, EMB), dtype=np.float16)
    for i in range(n_slices):
        start = int(shape[0] * (i + 0.5) / n_slices) - rows // 2
        a = data_at + start * row_bytes
        b = a + rows * row_bytes - 1
        rr = s.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=300)
        rr.raise_for_status()
        if rr.status_code != 206 or len(rr.content) != rows * row_bytes:
            raise ValueError(f"range request {i} returned {rr.status_code} with {len(rr.content)} bytes")
        out[i * rows:(i + 1) * rows] = np.frombuffer(rr.content, dtype=np.float16).reshape(rows, WIN, EMB)
        log.info("  ACAV slice %d/%d (%d MB)", i + 1, n_slices, len(rr.content) // 1_000_000)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part.npy")
    np.save(tmp, out)
    tmp.replace(dest)
    return dest


# ---------------------------------------------------------------------------------------------- recipe

@dataclass
class Recipe:
    seed: int = 1234
    n_pos_train: int = 3000
    n_pos_val: int = 300
    n_pos_test: int = 600
    n_extra_voice: int = 40               # per extra (never trained) Piper voice, positives and confusables
    n_conf_train: int = 3600
    n_conf_test: int = 600
    n_sent_train: int = 1400
    n_sent_test: int = 250
    pos_rounds: int = 3                   # augmented copies of each training positive
    conf_rounds: int = 2
    n_noise: int = 3000
    acav_slices: int = 6
    acav_rows: int = 8192
    hidden: int = 64
    steps: int = 8000
    steps_finetune: int = 4000
    batch: int = 512
    lr: float = 1e-3
    neg_weight: tuple[float, float] = (1.0, 10.0)
    target_fa_per_hour_tune: float = 0.3  # chosen on validation half A (margin under the 1/h goal)
    patience_options: tuple[int, ...] = (1, 2, 3)
    personal_rounds: int = 25
    personal_weight: float = 2.0
    synth_workers: int = 3
    embed_cpus: int = 4
    fractions: dict[str, float] = field(default_factory=lambda: {
        "pos": 0.30, "pos_personal": 0.10, "acav": 0.24, "conf": 0.16, "sent": 0.08, "noise": 0.04,
        "hard": 0.10, "room": 0.06})

    @staticmethod
    def quick() -> "Recipe":
        return Recipe(n_pos_train=60, n_pos_val=16, n_pos_test=16, n_extra_voice=4, n_conf_train=60, n_conf_test=16,
                      n_sent_train=30, n_sent_test=8, pos_rounds=1, conf_rounds=1, n_noise=40, acav_slices=1,
                      acav_rows=512, hidden=16, steps=200, steps_finetune=100, batch=128)


# ---------------------------------------------------------------------------------------------- pipeline

class Pipeline:
    def __init__(self, recipe: Recipe, work: Path = WORK_DIR, out: Path = OUT_DIR, personal: bool = False,
                 extra_voices: Sequence[str] = EXTRA_TEST_VOICES, cache: Path = WORK_DIR) -> None:
        self.r = recipe
        self.work = Path(work)                 # generated audio, features, intermediate model
        self.cache = Path(cache)               # downloads (shared between runs)
        self.out = Path(out)
        self.personal = personal
        self.extra_voices = [v for v in extra_voices if (PIPER_DIR / f"{v}.onnx").exists()]
        self.work.mkdir(parents=True, exist_ok=True)

    # paths ------------------------------------------------------------------------------------------------
    def p(self, name: str) -> Path:
        return self.work / name

    # stage: download -----------------------------------------------------------------------------------
    def download(self) -> None:
        import get_voices

        log.info("download: Piper voice %s", TRAIN_VOICE)
        get_voices.download_voice(TRAIN_VOICE, PIPER_DIR, max_mb=100)
        val = self.cache / VALIDATION_FILE
        log.info("download: validation features (%.0f MB)", VALIDATION_BYTES / 1e6)
        get_voices.download_file(f"{FEATURES_URL}/{VALIDATION_FILE}", val, max_bytes=200e6)
        log.info("download: %d ACAV100M feature slices x %d windows", self.r.acav_slices, self.r.acav_rows)
        fetch_acav_slices(self.cache / f"acav_{self.r.acav_slices}x{self.r.acav_rows}.npy", self.r.acav_slices,
                          self.r.acav_rows)

    # stage: synth --------------------------------------------------------------------------------------
    def synth(self) -> None:
        r = self.r
        rng = np.random.default_rng(r.seed)
        t0 = time.monotonic()
        synth = PiperSynth(PIPER_DIR / f"{TRAIN_VOICE}.onnx")
        spk = split_speakers(synth.num_speakers, r.seed)
        pos_core = {phoneme_core(synth.phonemes(t)) for t in POSITIVE_TEXTS}
        confs = [t for t in confusable_texts() if phoneme_core(synth.phonemes(t)) not in pos_core]
        sents = sentence_texts()
        log.info("synth: %d positive variants, %d confusables, %d sentences; speakers train/val/test %d/%d/%d",
                 len(POSITIVE_TEXTS), len(confs), len(sents), len(spk["train"]), len(spk["val"]), len(spk["test"]))
        plan = {
            "pos_train": (POSITIVE_TEXTS, spk["train"], r.n_pos_train, (0.8, 1.35)),
            "pos_val": (POSITIVE_TEXTS, spk["val"], r.n_pos_val, (0.8, 1.35)),
            "pos_test": (POSITIVE_TEXTS, spk["test"], r.n_pos_test, (0.8, 1.35)),
            "conf_train": (confs, spk["train"], r.n_conf_train, (0.8, 1.35)),
            "conf_test": (confs, spk["test"], r.n_conf_test, (0.8, 1.35)),
            "sent_train": (sents, spk["train"], r.n_sent_train, (0.85, 1.25)),
            "sent_test": (sents, spk["test"], r.n_sent_test, (0.85, 1.25)),
        }
        for name, (texts, speakers, n, ls) in plan.items():
            path = self.p(f"synth_{name}.npz")
            if path.exists():
                continue
            cs = run_synth(synth, synth_jobs(texts, speakers, n, rng, ls), r.synth_workers)
            cs.save(path)
            log.info("  %s: %d clips, %.0f s of audio (%.0fs so far)", name, len(cs), cs.audio.size / SR,
                     time.monotonic() - t0)
        del synth
        for v in self.extra_voices:                     # different voice models: never seen in training
            path = self.p(f"synth_extra_{v}.npz")
            if path.exists():
                continue
            s2 = PiperSynth(PIPER_DIR / f"{v}.onnx")
            jobs = synth_jobs(POSITIVE_TEXTS, [0], r.n_extra_voice, rng) + synth_jobs(confs, [0], r.n_extra_voice, rng)
            cs = run_synth(s2, jobs, r.synth_workers)
            cs.save(path)
            log.info("  extra voice %s: %d clips", v, len(cs))
            del s2
        log.info("synth done in %.0fs", time.monotonic() - t0)

    def pronunciation_check(self, n: int = 12) -> list[str]:
        """Transcribe a few clean training positives with faster-whisper: they should read like "hey zinks"."""
        from faster_whisper import WhisperModel

        cs = ClipSet.load(self.p("synth_pos_test.npz"))
        m = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
        out = []
        for i in np.linspace(0, len(cs) - 1, min(n, len(cs))).astype(int):
            x = np.concatenate([np.zeros(SR // 4, np.float32), cs.clip(int(i)), np.zeros(SR // 2, np.float32)])
            segs, _ = m.transcribe(x, language="en", beam_size=1, without_timestamps=True,
                                   condition_on_previous_text=False)
            out.append(f"{cs.text[i]} (speaker {cs.speaker[i]}) -> {' '.join(s.text.strip() for s in segs)}")
        del m
        return out

    # stage: features -----------------------------------------------------------------------------------
    def _backgrounds(self, rng: np.random.Generator) -> list[np.ndarray]:
        """Babble sources: training sentences (train speakers only), concatenated in random pairs."""
        cs = ClipSet.load(self.p("synth_sent_train.npz"))
        idx = rng.permutation(len(cs))[:300]
        return [np.concatenate([cs.clip(int(i)), cs.clip(int(j))]) for i, j in zip(idx[::2], idx[1::2])]

    def _personal(self) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """(train takes, test takes, train room audio, test room audio) from data/wakeword/."""
        takes = [trim_silence(read_wav(p)) for p in sorted((PERSONAL_DIR / "positive").glob("*.wav"))]
        rooms = [read_wav(p) for p in sorted((PERSONAL_DIR / "room").glob("*.wav"))]
        test_takes = takes[4::5]                         # every 5th take is held out
        train_takes = [t for i, t in enumerate(takes) if i % 5 != 4]
        room_train, room_test = [], []
        for x in rooms:
            cut = int(x.size * 0.75)
            room_train.append(x[:cut])
            room_test.append(x[cut:])
        return train_takes, test_takes, room_train, room_test

    def features(self) -> None:
        r = self.r
        rng = np.random.default_rng(r.seed + 1)
        emb = Embedder(r.embed_cpus)
        rooms_train: list[np.ndarray] = []
        rooms_test: list[np.ndarray] = []
        takes_train: list[np.ndarray] = []
        takes_test: list[np.ndarray] = []
        if self.personal:
            takes_train, takes_test, rooms_train, rooms_test = self._personal()
            log.info("features: personal data: %d training takes, %d held-out takes, %.0f s of room audio",
                     len(takes_train), len(takes_test), sum(x.size for x in rooms_train + rooms_test) / SR)
        aug = Augmenter(rng, self._backgrounds(rng), rooms_train)
        t0 = time.monotonic()

        def fixed_set(cs: ClipSet, rounds: int, where_random: float = 0.0, a: Optional[Augmenter] = None) -> np.ndarray:
            a = a or aug

            def make(k: int) -> np.ndarray:
                where = "random" if rng.random() < where_random else "end"
                return a(cs.clip(k % len(cs)), CLIP, where)

            return embed_generated(emb, make, rounds * len(cs))

        def stream_set(clips: Iterable[np.ndarray], a: Augmenter) -> tuple[np.ndarray, np.ndarray]:
            """Live-like streams (background, clip, background) -> concatenated (T,96) + offsets per clip."""
            feats, offs = [], [0]
            for x in clips:
                y, _end = a.stream(x)
                f = emb.stream(to_int16(y)).astype(np.float16)
                feats.append(f)
                offs.append(offs[-1] + f.shape[0])
            return (np.concatenate(feats) if feats else np.zeros((0, EMB), np.float16)), np.array(offs)

        jobs: list[tuple[str, Callable[[], Any]]] = []
        if not self.p("feat_pos_train.npy").exists():
            jobs.append(("feat_pos_train.npy", lambda: fixed_set(ClipSet.load(self.p("synth_pos_train.npz")), r.pos_rounds)))
        if not self.p("feat_conf_train.npy").exists():
            jobs.append(("feat_conf_train.npy",
                         lambda: fixed_set(ClipSet.load(self.p("synth_conf_train.npz")), r.conf_rounds, 0.3)))
        if not self.p("feat_sent_train.npy").exists():
            def sent() -> np.ndarray:
                cs = ClipSet.load(self.p("synth_sent_train.npz"))
                ws = []
                for i in range(len(cs)):
                    y, _ = aug.stream(cs.clip(i), pre_s=rng.uniform(0.2, 1.0), post_s=rng.uniform(0.2, 1.0))
                    ws.append(windows(emb.stream(to_int16(y)), stride=2).astype(np.float16))
                return np.concatenate(ws)
            jobs.append(("feat_sent_train.npy", sent))
        if not self.p("feat_noise.npy").exists():
            jobs.append(("feat_noise.npy", lambda: embed_generated(emb, lambda _k: noise_window(rng), r.n_noise)))
        for name, fn in jobs:
            arr = fn()
            np.save(self.p(name), arr)
            log.info("  %s: %s (%.0fs)", name, arr.shape, time.monotonic() - t0)
            del arr

        # held-out streams for clip-level evaluation (two conditions: quiet room and noisy room)
        quiet = Augmenter(rng, aug.backgrounds, rooms_test, AugConfig(snr_db=(20, 35), p_reverb=0.3, p_distort=0.0,
                                                                     peak_dbfs=(-26, -3)))
        noisy = Augmenter(rng, aug.backgrounds, rooms_test, AugConfig(snr_db=(5, 12), p_background=1.0, p_reverb=0.5,
                                                                     peak_dbfs=(-26, -3)))
        sets = {"pos_val": ("synth_pos_val.npz", [quiet, noisy]), "pos_test": ("synth_pos_test.npz", [quiet, noisy]),
                "conf_test": ("synth_conf_test.npz", [quiet, noisy]), "sent_test": ("synth_sent_test.npz", [quiet])}
        for v in self.extra_voices:
            sets[f"extra_{v}"] = (f"synth_extra_{v}.npz", [quiet])
        for name, (src, augs) in sets.items():
            for a, cond in zip(augs, ("quiet", "noisy")):
                path = self.p(f"stream_{name}_{cond}.npz")
                if path.exists():
                    continue
                cs = ClipSet.load(self.p(src))
                f, offs = stream_set((cs.clip(i) for i in range(len(cs))), a)
                np.savez(path, feats=f, offsets=offs, text=cs.text)
                log.info("  %s: %d streams (%.0fs)", path.name, len(cs), time.monotonic() - t0)

        if self.personal:
            if takes_train:
                pa = Augmenter(rng, aug.backgrounds, rooms_train, AugConfig(snr_db=(8, 35)))
                np.save(self.p("feat_pos_personal.npy"),
                        embed_generated(emb, lambda k: pa(takes_train[k % len(takes_train)], CLIP, "end"),
                                        r.personal_rounds * len(takes_train)))
            if takes_test:
                f, offs = stream_set(takes_test, quiet)
                np.savez(self.p("stream_personal_test_quiet.npz"), feats=f, offsets=offs,
                         text=np.array(["personal"] * len(takes_test)))
            if rooms_train:
                ws = [windows(emb.stream(to_int16(x)), stride=2).astype(np.float16) for x in rooms_train]
                np.save(self.p("feat_room.npy"), np.concatenate(ws))
            if rooms_test:
                np.save(self.p("stream_room_test.npy"), np.concatenate([emb.stream(to_int16(x)) for x in rooms_test]))
        else:
            for stale in ("feat_pos_personal.npy", "feat_room.npy", "stream_room_test.npy",
                          "stream_personal_test_quiet.npz"):
                self.p(stale).unlink(missing_ok=True)
        log.info("features done in %.0fs", time.monotonic() - t0)

    # stage: train + evaluate -----------------------------------------------------------------------------
    def _pools(self) -> dict[str, Pool]:
        r = self.r
        f = r.fractions
        acav = np.load(self.cache / f"acav_{r.acav_slices}x{r.acav_rows}.npy", mmap_mode="r")
        pools = {
            "pos": Pool(np.load(self.p("feat_pos_train.npy")), 1, f["pos"]),
            "acav": Pool(np.asarray(acav), 0, f["acav"]),
            "conf": Pool(np.load(self.p("feat_conf_train.npy")), 0, f["conf"]),
            "sent": Pool(np.load(self.p("feat_sent_train.npy")), 0, f["sent"]),
            "noise": Pool(np.load(self.p("feat_noise.npy")), 0, f["noise"]),
        }
        if self.personal and self.p("feat_pos_personal.npy").exists():
            pools["pos_personal"] = Pool(np.load(self.p("feat_pos_personal.npy")), 1, f["pos_personal"], r.personal_weight)
        if self.personal and self.p("feat_room.npy").exists():
            pools["room"] = Pool(np.load(self.p("feat_room.npy")), 0, f["room"])
        return pools

    def _streams(self, name: str) -> list[np.ndarray]:
        path = self.p(f"stream_{name}.npz")
        if not path.exists():
            return []
        d = np.load(path)
        f, offs = d["feats"].astype(np.float32), d["offsets"]
        return [f[offs[i]:offs[i + 1]] for i in range(len(offs) - 1)]

    def train(self) -> Mlp:
        r = self.r
        t0 = time.monotonic()
        pools = self._pools()
        log.info("train: pools %s", {k: p.X.shape[0] for k, p in pools.items()})
        model = Mlp(r.hidden, r.seed)
        rng = np.random.default_rng(r.seed + 2)
        sample = np.concatenate([p.X[rng.integers(0, p.X.shape[0], 4000)] for p in pools.values()])
        model.fit_scaler(sample)
        del sample
        train_mlp(model, pools, r.steps, r.batch, r.lr, r.seed, r.neg_weight)
        # hard-negative mining: the negatives the first model scores highest get their own pool
        hard = []
        for k in ("acav", "conf", "sent", "noise", "room"):
            if k in pools:
                s = model.predict(pools[k].X)
                top = np.argsort(-s)[: max(1, int(0.05 * s.size))]
                top = top[s[top] > 0.05]
                hard.append(np.asarray(pools[k].X[np.sort(top)]))
                log.info("  hard negatives from %s: %d (max score %.3f)", k, top.size, float(s.max()) if s.size else 0)
        pools["hard"] = Pool(np.concatenate(hard) if hard else np.zeros((0, WIN, EMB), np.float16), 0,
                             r.fractions["hard"], 2.0)
        train_mlp(model, pools, r.steps_finetune, r.batch, r.lr * 0.3, r.seed + 7,
                  (r.neg_weight[1], r.neg_weight[1] * 1.5))
        np.savez(self.p("mlp_raw.npz"), **model.state())
        log.info("train done in %.0fs", time.monotonic() - t0)
        return model

    def evaluate(self, model: Mlp) -> dict[str, Any]:
        """Choose patience + threshold on validation half A and positive *val* speakers; then measure on test."""
        r = self.r
        t0 = time.monotonic()
        val = np.load(self.cache / VALIDATION_FILE, mmap_mode="r")
        blocks_a, blocks_b = validation_blocks(val)
        hours_a = sum(b - a for a, b in blocks_a) * FRAME_S / 3600
        hours_b = sum(b - a for a, b in blocks_b) * FRAME_S / 3600
        sa = [stream_scores(model, np.asarray(val[a:b], dtype=np.float32)) for a, b in blocks_a]
        pos_val = [stream_scores(model, s) for s in self._streams("pos_val_quiet") + self._streams("pos_val_noisy")]
        options = []
        for pat in r.patience_options:
            thr = threshold_for_fa(sa, hours_a, r.target_fa_per_hour_tune, pat)
            rec = float(np.mean([detected(s, thr, pat) for s in pos_val])) if pos_val else 0.0
            options.append((rec, -pat, thr, pat))
            log.info("  patience %d: threshold %.4f on A -> val recall %.3f", pat, thr, rec)
        rec, _neg, thr, pat = max(options)
        # calibrate: the chosen threshold becomes 0.5 in the exported model
        model.shift = logit(thr)
        live_thr = 0.5
        res: dict[str, Any] = {"raw_threshold": round(thr, 6), "threshold": live_thr, "patience": pat,
                               "min_wake_gap_frames": voice.MIN_WAKE_GAP_FRAMES}
        sb_cal = [stream_scores(model, np.asarray(val[a:b], dtype=np.float32)) for a, b in blocks_b]
        sa_cal = [stream_scores(model, np.asarray(val[a:b], dtype=np.float32)) for a, b in blocks_a]
        ev_b = fa_events(sb_cal, live_thr, pat)
        ev_a = fa_events(sa_cal, live_thr, pat)
        res["false_accepts"] = {
            "heldout_validation_B": {"hours": round(hours_b, 2), "events": ev_b, "per_hour": round(ev_b / hours_b, 3)},
            "tuning_validation_A": {"hours": round(hours_a, 2), "events": ev_a, "per_hour": round(ev_a / hours_a, 3)},
        }
        # per-threshold table on B (for tune_wakeword-style decisions)
        table = {}
        for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            table[str(t)] = round(fa_events(sb_cal, t, pat) / hours_b, 3)
        res["false_accepts_per_hour_B_by_threshold"] = table

        def rate(name: str) -> Optional[dict[str, Any]]:
            ss = self._streams(name)
            if not ss:
                return None
            hits = [detected(stream_scores(model, s), live_thr, pat) for s in ss]
            return {"n": len(hits), "rate": round(float(np.mean(hits)), 4)}

        res["recall"] = {k: v for k, v in {
            "heldout_speakers_quiet": rate("pos_test_quiet"), "heldout_speakers_noisy": rate("pos_test_noisy"),
            "val_speakers_quiet": rate("pos_val_quiet"), "val_speakers_noisy": rate("pos_val_noisy"),
            "personal_heldout_takes": rate("personal_test_quiet"),
        }.items() if v is not None}
        extra = {}
        for v in self.extra_voices:
            ss = self._streams(f"extra_{v}_quiet")
            d = np.load(self.p(f"stream_extra_{v}_quiet.npz"))
            texts = list(d["text"])
            pos_hits = [detected(stream_scores(model, s), live_thr, pat) for s, t in zip(ss, texts) if t in POSITIVE_TEXTS]
            neg_hits = [detected(stream_scores(model, s), live_thr, pat) for s, t in zip(ss, texts) if t not in POSITIVE_TEXTS]
            extra[v] = {"recall": round(float(np.mean(pos_hits)), 3) if pos_hits else None,
                        "confusable_accept_rate": round(float(np.mean(neg_hits)), 3) if neg_hits else None,
                        "n_pos": len(pos_hits), "n_conf": len(neg_hits)}
        res["unseen_voices_quiet"] = extra
        if extra:
            res["recall"]["unseen_voices_quiet_mean"] = round(float(np.mean([e["recall"] for e in extra.values()
                                                                             if e["recall"] is not None])), 4)
        conf = {}
        for cond in ("quiet", "noisy"):
            path = self.p(f"stream_conf_test_{cond}.npz")
            if not path.exists():
                continue
            d = np.load(path)
            texts = list(d["text"])
            ss = self._streams(f"conf_test_{cond}")
            hits = [detected(stream_scores(model, s), live_thr, pat) for s in ss]
            per: dict[str, list[bool]] = {}
            for t, h in zip(texts, hits):
                per.setdefault(t, []).append(h)
            worst = sorted(((float(np.mean(v)), t, len(v)) for t, v in per.items()), reverse=True)[:8]
            conf[cond] = {"n": len(hits), "accept_rate": round(float(np.mean(hits)), 4),
                          "worst": [{"text": t, "accept_rate": round(m, 3), "n": n} for m, t, n in worst if m > 0]}
        res["confusables_heldout_speakers"] = conf
        ss = self._streams("sent_test_quiet")
        if ss:
            hrs = sum(s.shape[0] for s in ss) * FRAME_S / 3600
            ev = sum(len(voice.count_wakes(stream_scores(model, s), live_thr, pat)) for s in ss)
            res["false_accepts"]["heldout_synthetic_sentences"] = {"hours": round(hrs, 3), "events": ev}
        if self.p("stream_room_test.npy").exists():
            rs = np.load(self.p("stream_room_test.npy"))
            hrs = rs.shape[0] * FRAME_S / 3600
            ev = len(voice.count_wakes(stream_scores(model, rs), live_thr, pat))
            res["false_accepts"]["personal_room_heldout"] = {"hours": round(hrs, 3), "events": ev}
        log.info("evaluate done in %.0fs", time.monotonic() - t0)
        return res

    # stage: export -------------------------------------------------------------------------------------
    def export(self, model: Mlp, metrics: dict[str, Any], extra: Optional[dict[str, Any]] = None) -> Path:
        onnx_path = self.out / f"{MODEL_NAME}.onnx"
        size = model.to_onnx(onnx_path)
        check = check_openwakeword_loads(onnx_path)
        meta = {
            "name": MODEL_NAME,
            "phrase": "hey zynx (said \"hey zinks\")",
            "created": time.strftime("%Y-%m-%d %H:%M"),
            "threshold": metrics["threshold"],
            "patience": metrics["patience"],
            "model_bytes": size,
            "input": [1, WIN, EMB],
            "architecture": f"flatten {WIN}x{EMB} -> standardise -> dense {model.hidden} relu -> dense {model.hidden} "
                            "relu -> dense 1 -> sigmoid (threshold calibrated to 0.5)",
            "metrics": metrics,
            "openwakeword_load_check": check,
            "recipe": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self.r).items()},
            "data": {
                "train_voice": f"{TRAIN_VOICE} (Piper, {904} speakers; speakers split train/val/test, test never trained)",
                "unseen_test_voices": list(self.extra_voices),
                "positive_texts": list(POSITIVE_TEXTS),
                "confusable_examples": list(CONFUSABLE_TEXTS),
                "negatives": "confusable phrases, ordinary sentences and commands, synthetic noise / hum / music / "
                             f"silence, {self.r.acav_slices * self.r.acav_rows} ACAV100M feature windows, hard-negative mining",
                "augmentation": "gain, babble / colored noise / hum / music-like background, synthetic room reverb, "
                                "mic band-pass EQ, mild tanh distortion, +-10% speed, phrase END placed 0-200 ms "
                                "before the 2 s window end",
                "false_accept_measurement": "openwakeword_features validation_set_features.npy (~10.7 h: DiPCo, "
                                            "Santa Barbara corpus, MUSDB). 10-min blocks alternate between half A "
                                            "(threshold tuning) and half B (held-out measurement); streamed with "
                                            "voice.count_wakes (WakeGate + minimum wake gap).",
                "personal_recordings": self.personal,
            },
            "licences": LICENCES,
            "versions": versions(),
        }
        if extra:
            meta.update(extra)
        (self.out / f"{MODEL_NAME}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        log.info("exported %s (%d bytes)", onnx_path, size)
        return onnx_path


def check_openwakeword_loads(path: Path) -> dict[str, Any]:
    """Load the model exactly like voice.py does and score silence."""
    m = voice._default_model_factory(str(path))
    scores = [m.predict(np.zeros(voice.FRAME, dtype=np.int16)) for _ in range(30)]
    key = Path(path).stem
    return {"loads": True, "score_key": key, "max_score_on_silence": round(float(max(s[key] for s in scores)), 5)}


def versions() -> dict[str, str]:
    import importlib.metadata as md

    out = {"python": platform.python_version()}
    for pkg in ("openwakeword", "onnx", "onnxruntime", "numpy", "scipy", "piper-tts", "faster-whisper"):
        try:
            out[pkg] = md.version(pkg)
        except Exception:
            out[pkg] = "?"
    return out


# ---------------------------------------------------------------------------------------------- verify via voice.py

def verify_with_voice_engine(model_path: Path, clips: Sequence[np.ndarray], commands: Sequence[np.ndarray],
                             cfg_voice: Optional[dict] = None, gap_s: float = 4.5) -> list[int]:
    """Play each clip (+ a spoken command) through the real VoiceEngine with no microphone; return wakes per clip.

    The engine runs its own code path: openWakeWord streaming on 80 ms frames, WakeGate, chime skip,
    endpointing (RMS VAD), cooldown. STT and task submission are stubbed."""
    import bus

    v = {"wakeword": Path(model_path).stem, "wakeword_model": str(model_path), "chime": False}
    v.update(cfg_voice or {})
    results = []
    model = voice._default_model_factory(str(model_path))
    for clip, cmd in zip(clips, commands):
        audio = np.concatenate([np.zeros(int(1.5 * SR), np.float32), clip, np.zeros(int(0.25 * SR), np.float32), cmd,
                                np.zeros(int(gap_s * SR), np.float32)])
        pcm = to_int16(audio)
        frames = [pcm[i:i + voice.FRAME] for i in range(0, pcm.size - voice.FRAME + 1, voice.FRAME)]
        submitted: list[Any] = []

        class Mic:
            def __init__(self) -> None:
                self.i = 0

            def read(self) -> np.ndarray:
                if self.i >= len(frames):              # noqa: B023 - each Mic is used up within its own iteration
                    eng.stop()                         # noqa: B023
                    return np.zeros(voice.FRAME, dtype=np.int16)
                f = frames[self.i]                     # noqa: B023
                self.i += 1
                return f

            def close(self) -> None:
                pass

        class Stt:
            last_latency_s = 0.0

            def transcribe(self, x: np.ndarray) -> str:
                return "volume thirty"

            def unload(self) -> None:
                pass

        model.reset()
        eng = voice.VoiceEngine(bus.NullBridge(), {"voice": v}, stream_factory=Mic, model_factory=lambda refs: model,
                                vad_factory=voice.RmsVad, stt=Stt(), submit=submitted.append, chime=lambda: None,
                                battery_probe=lambda: None, stop_tts=lambda: None)
        eng.run()
        results.append(eng.wakes)
    return results


# ---------------------------------------------------------------------------------------------- CLI

def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "download", "synth", "features", "train", "verify"], default="all")
    ap.add_argument("--personal", action="store_true", help="add your recordings from data/wakeword/ (weighted)")
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test run (minutes, not a usable model)")
    ap.add_argument("--work", default=str(WORK_DIR))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--no-pronunciation-check", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    recipe = Recipe.quick() if args.quick else Recipe()
    recipe.seed = args.seed
    if args.personal:
        n_takes = len(list((PERSONAL_DIR / "positive").glob("*.wav")))
        if n_takes < 5:
            print(f"--personal needs your recordings: found {n_takes} takes in {PERSONAL_DIR / 'positive'}. "
                  "Run scripts/record_wakeword.py first.")
            return 2
    pipe = Pipeline(recipe, Path(args.work), Path(args.out), args.personal)
    t0 = time.monotonic()
    st = args.stage
    if st in ("all", "download"):
        pipe.download()
    if st in ("all", "synth"):
        pipe.synth()
        if not args.no_pronunciation_check:
            for line in pipe.pronunciation_check():
                log.info("  whisper heard: %s", line)
    if st in ("all", "features"):
        pipe.features()
    if st in ("all", "train"):
        model = pipe.train()
        metrics = pipe.evaluate(model)
        metrics["train_seconds_total"] = round(time.monotonic() - t0)
        path = pipe.export(model, metrics)
        print(json.dumps(metrics, indent=2))
        print(f"model: {path}")
    if st in ("all", "verify"):
        path = Path(args.out) / f"{MODEL_NAME}.onnx"
        pos = ClipSet.load(pipe.p("synth_pos_test.npz"))
        conf = ClipSet.load(pipe.p("synth_conf_test.npz"))
        sent = ClipSet.load(pipe.p("synth_sent_test.npz"))
        n = min(40, len(pos), len(conf))
        cmds = [sent.clip(i % len(sent)) for i in range(n)]
        pw = verify_with_voice_engine(path, [pos.clip(i) for i in range(n)], cmds)
        cw = verify_with_voice_engine(path, [conf.clip(i) for i in range(n)], cmds)
        out = {"positives_woke": int(sum(1 for w in pw if w > 0)), "positives": n,
               "confusables_woke": int(sum(1 for w in cw if w > 0)), "confusables": n,
               "confusable_texts_that_woke": sorted({str(conf.text[i]) for i, w in enumerate(cw) if w > 0})}
        print("verify through voice.VoiceEngine:", json.dumps(out))
        meta_path = Path(args.out) / f"{MODEL_NAME}.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["voice_engine_check"] = out
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("total %.0fs", time.monotonic() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
