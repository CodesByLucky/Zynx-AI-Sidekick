"""Record your own "hey zynx" takes and some room sound, to personalise the wake word. Run it yourself:
it uses the microphone (nothing else in Zynx records to disk).

    .venv\\Scripts\\python scripts\\record_wakeword.py                # 30 takes, then 2 minutes of room sound
    .venv\\Scripts\\python scripts\\record_wakeword.py --takes 40 --room-s 180
    .venv\\Scripts\\python scripts\\record_wakeword.py --room-only    # just the room sound

Then retrain with them:  .venv\\Scripts\\python scripts\\train_wakeword.py --personal

Say "hey zynx" the way you will really say it ("hey zinks"): mostly normal, some quiet, some fast, a few from
across the room, a few while music or a fan is on. For the room part, leave the room as it usually is (fan,
typing, TV in the next room) and do not say the wake word.

Files: data/wakeword/positive/hey_zynx_NNN.wav and data/wakeword/room/room_NNN.wav (16 kHz mono 16-bit).
They stay on this PC (data/wakeword/ is never committed); delete the folder whenever you like.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import wave
from pathlib import Path
from typing import Callable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402

SR = 16000
TAKE_S = 2.5
PERSONAL_DIR = config.DATA_DIR / "wakeword"
POS_PREFIX = "hey_zynx"
ROOM_PREFIX = "room"
ROOM_CHUNK_S = 60.0
MIN_PEAK = 600            # about -35 dBFS: quieter than this is a muted or far-away mic
CLIP_LEVEL = 32000
TIPS = ("normal voice", "a bit quieter", "a bit faster", "slower", "from further away", "louder",
        "like you're busy", "normal voice", "turned away from the mic", "half-whisper")

Recorder = Callable[[float], np.ndarray]


def default_recorder(seconds: float) -> np.ndarray:
    """Record mono int16 at 16 kHz from the default microphone (blocking)."""
    import sounddevice as sd

    data = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="int16")
    sd.wait()
    return np.asarray(data, dtype=np.int16).reshape(-1)


def default_beep() -> None:
    try:
        import winsound

        winsound.Beep(880, 120)
    except Exception:
        pass


def speech_span(audio: np.ndarray, frame: int = 160, rel: float = 0.12) -> Optional[tuple[int, int]]:
    """(start, end) sample of the loud part of a take, or None if there is none.

    A 10 ms frame counts as speech when its RMS is above `rel` of the loudest frame and clearly above the
    quietest 10% (the noise floor)."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = x.size // frame
    if n == 0:
        return None
    env = np.sqrt(np.mean(np.square(x[:n * frame].reshape(n, frame)), axis=1))
    floor = float(np.percentile(env, 10))
    peak = float(env.max())
    if peak < max(4 * floor, 60.0):
        return None
    on = np.nonzero(env >= max(rel * peak, 3 * floor))[0]
    if on.size == 0:
        return None
    return int(on[0] * frame), int((on[-1] + 1) * frame)


def check_take(audio: np.ndarray) -> tuple[bool, str]:
    """Is this a usable "hey zynx" take? (ok, reason shown to the user)."""
    x = np.asarray(audio, dtype=np.int16).reshape(-1)
    if x.size < int(0.5 * SR):
        return False, "the recording is too short"
    peak = int(np.abs(x.astype(np.int32)).max())
    if peak < MIN_PEAK:
        return False, "too quiet: is the microphone muted, or are you far away? Try again a bit louder"
    if np.mean(np.abs(x.astype(np.int32)) >= CLIP_LEVEL) > 0.002:
        return False, "too loud (clipped): move back from the microphone a little"
    span = speech_span(x)
    if span is None:
        return False, "no speech heard"
    a, b = span
    dur = (b - a) / SR
    if dur < 0.3:
        return False, f"that was very short ({dur:.1f} s): say the whole phrase \"hey zynx\""
    if dur > 2.0:
        return False, f"that was long ({dur:.1f} s): say just \"hey zynx\", nothing else"
    if a < int(0.05 * SR):
        return False, "you started before the beep finished: wait for the beep"
    if b > x.size - int(0.1 * SR):
        return False, "you were still talking when the recording ended: start right after the beep"
    return True, f"ok ({dur:.1f} s)"


def trim_take(audio: np.ndarray, pad_s: float = 0.25) -> np.ndarray:
    """Keep the spoken part plus `pad_s` of the room on both sides."""
    x = np.asarray(audio, dtype=np.int16).reshape(-1)
    span = speech_span(x)
    if span is None:
        return x
    pad = int(pad_s * SR)
    return x[max(0, span[0] - pad):min(x.size, span[1] + pad)]


def next_index(folder: Path, prefix: str) -> int:
    """1 + the highest NNN of existing <prefix>_NNN.wav files (so new takes never overwrite old ones)."""
    best = 0
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)\.wav$")
    if folder.exists():
        for p in folder.iterdir():
            m = pat.match(p.name)
            if m:
                best = max(best, int(m.group(1)))
    return best + 1


def save_wav(path: Path, audio: np.ndarray, sr: int = SR) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.asarray(audio, dtype=np.int16).tobytes())
    return path


def record_takes(n: int, folder: Path, rec: Recorder = default_recorder, say: Callable[[str], None] = print,
                 beep: Callable[[], None] = default_beep, retries: int = 3, pause_s: float = 0.6) -> list[Path]:
    """Record n good takes (each retried up to `retries` times when unusable). Returns the saved files."""
    saved: list[Path] = []
    idx = next_index(folder, POS_PREFIX)
    for i in range(n):
        tip = TIPS[i % len(TIPS)]
        for attempt in range(retries):
            say(f"[{i + 1}/{n}] after the beep, say \"hey zynx\" ({tip})")
            beep()
            audio = rec(TAKE_S)
            ok, why = check_take(audio)
            if ok:
                saved.append(save_wav(folder / f"{POS_PREFIX}_{idx:03d}.wav", trim_take(audio)))
                idx += 1
                say(f"    {why}")
                break
            say(f"    not saved: {why}" + ("" if attempt + 1 < retries else " (skipping this one)"))
        if pause_s:
            time.sleep(pause_s)
    return saved


def record_room(seconds: float, folder: Path, rec: Recorder = default_recorder,
                say: Callable[[str], None] = print, chunk_s: float = ROOM_CHUNK_S) -> list[Path]:
    """Record `seconds` of normal room sound in chunks of `chunk_s` (one file each)."""
    saved: list[Path] = []
    idx = next_index(folder, ROOM_PREFIX)
    left = float(seconds)
    while left > 0.5:
        part = min(chunk_s, left)
        say(f"    recording room sound: {seconds - left:.0f}/{seconds:.0f} s")
        audio = np.asarray(rec(part), dtype=np.int16).reshape(-1)
        if audio.size and int(np.abs(audio.astype(np.int32)).max()) == 0:
            say("    the microphone gave pure digital silence: it may be muted. Saved anyway.")
        saved.append(save_wav(folder / f"{ROOM_PREFIX}_{idx:03d}.wav", audio))
        idx += 1
        left -= part
    return saved


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--takes", type=int, default=30, help="how many good \"hey zynx\" takes to record")
    ap.add_argument("--room-s", type=float, default=120.0, help="seconds of normal room sound")
    ap.add_argument("--room-only", action="store_true")
    ap.add_argument("--dir", default=str(PERSONAL_DIR))
    args = ap.parse_args(argv)
    base = Path(args.dir)
    print(__doc__.split("\n\n")[0])
    print(f"\nRecordings go to {base}. Mute Zynx's microphone first (tray menu) so it does not wake up.")
    try:
        input("Press Enter to start (Ctrl+C to stop at any time)... ")
        if not args.room_only:
            got = record_takes(args.takes, base / "positive")
            print(f"\nSaved {len(got)} takes.")
        if args.room_s > 0:
            input(f"\nNow {args.room_s:.0f} s of normal room sound: don't say the wake word. Press Enter to start... ")
            got_room = record_room(args.room_s, base / "room")
            print(f"Saved {len(got_room)} room file(s).")
    except KeyboardInterrupt:
        print("\nStopped. Everything recorded so far is saved.")
    print("\nNext: .venv\\Scripts\\python scripts\\train_wakeword.py --personal")
    return 0


if __name__ == "__main__":
    sys.exit(main())
