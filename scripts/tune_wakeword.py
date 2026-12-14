"""Tune the wake word threshold on your own room (plan L2: "tune the threshold on an hour of your room noise").
Run it yourself: it listens to the microphone. No audio is kept; only one score per 80 ms frame.

    .venv\\Scripts\\python scripts\\tune_wakeword.py --minutes 60            # leave the room as it normally is
    .venv\\Scripts\\python scripts\\tune_wakeword.py --minutes 60 --say 10   # then say "hey zynx" 10 times

It loads the wake word model exactly as Zynx does (config.yaml `voice:`; the custom hey_zynx model, or the
hey_jarvis fallback), scores every frame, and counts how often Zynx WOULD have woken up at each threshold
(same WakeGate + minimum gap as voice.py). The goal is under 1 false wake per hour. It then recommends a
`voice.threshold`: the trained default (0.5) unless your room needs a higher one. With --say it also shows
how many of your "hey zynx" were caught at each threshold, so you can see the trade-off. Close Zynx first
(or mute its mic) so it does not answer while this runs.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import voice  # noqa: E402

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
DEFAULT_TARGET_PER_HOUR = 1.0
MARGIN = 0.05
SAY_WINDOW_S = 3.0

Scorer = Callable[[np.ndarray], float]


def tally(scores: Sequence[float], thresholds: Sequence[float] = THRESHOLDS, patience: int = 1) -> dict[float, int]:
    """Would-be wakes per threshold on this score stream (voice.count_wakes: the live gate logic)."""
    s = np.asarray(scores, dtype=np.float32)
    return {float(t): len(voice.count_wakes(s, float(t), patience)) for t in thresholds}


def recommend(counts: dict[float, int], hours: float, default: float = 0.5,
              target_per_hour: float = DEFAULT_TARGET_PER_HOUR, margin: float = MARGIN) -> float:
    """The threshold to put in config: the trained default, raised if this room needs it.

    The lowest threshold whose false-wake rate here is under the target, plus a small margin; never below the
    default (that was chosen on ~5 h of varied audio, a quiet hour here does not justify going lower)."""
    hours = max(hours, 1e-6)
    ok = [t for t in sorted(counts) if counts[t] / hours < target_per_hour]
    if not ok:
        return round(max(counts) if counts else default, 2)
    need = ok[0] + (margin if counts[ok[0]] > 0 or ok[0] > min(counts) else 0.0)
    return round(min(0.97, max(default, need)), 2)


def listen(frames: Iterator[np.ndarray], scorer: Scorer, seconds: float,
           on_progress: Optional[Callable[[float, float], None]] = None, progress_every_s: float = 60.0) -> np.ndarray:
    """Score frames for `seconds` of audio; returns the per-frame scores (no audio is kept).

    on_progress(seconds_done, highest_score_so_far) is called every `progress_every_s`."""
    n = int(round(seconds / voice.FRAME_S))
    out = np.zeros(n, dtype=np.float32)
    every = max(1, int(progress_every_s / voice.FRAME_S))
    i = 0
    try:
        for frame in frames:
            if i >= n:
                break
            out[i] = scorer(np.asarray(frame, dtype=np.int16).reshape(-1))
            i += 1
            if on_progress is not None and i % every == 0:
                on_progress(i * voice.FRAME_S, float(out[:i].max()))
    except KeyboardInterrupt:                     # Ctrl+C: keep what was scored so far
        pass
    return out[:i]


def say_test(frames: Iterator[np.ndarray], scorer: Scorer, n: int, prompt: Callable[[str], None] = print,
             window_s: float = SAY_WINDOW_S) -> list[list[float]]:
    """Ask for "hey zynx" n times; return the scores of the window after each prompt."""
    per = int(round(window_s / voice.FRAME_S))
    takes = []
    for k in range(n):
        prompt(f"[{k + 1}/{n}] say \"hey zynx\" now")
        s = []
        for _ in range(per):
            s.append(scorer(np.asarray(next(frames), dtype=np.int16).reshape(-1)))
        takes.append(s)
        prompt(f"    best score {max(s):.2f}")
    return takes


def caught(takes: list[list[float]], threshold: float, patience: int = 1) -> int:
    return sum(1 for s in takes if voice.count_wakes(s, threshold, patience, gap_frames=0))


def format_table(counts: dict[float, int], hours: float, takes: Optional[list[list[float]]] = None,
                 patience: int = 1) -> str:
    lines = ["threshold   false wakes   per hour" + ("   caught" if takes else "")]
    for t in sorted(counts):
        row = f"   {t:4.2f}      {counts[t]:6d}     {counts[t] / max(hours, 1e-6):7.2f}"
        if takes:
            row += f"   {caught(takes, t, patience):3d}/{len(takes)}"
        lines.append(row)
    return "\n".join(lines)


def build_engine(cfg: dict) -> Any:
    """A VoiceEngine with the configured wake word model loaded (no thread, no microphone)."""
    import bus

    eng = voice.VoiceEngine(bus.NullBridge(), cfg, stream_factory=lambda: None, battery_probe=lambda: None)
    eng.load_wake_model()
    return eng


def mic_frames(device: Any = None) -> Iterator[np.ndarray]:
    mic = voice.MicStream(device)
    try:
        while True:
            yield mic.read()
    finally:
        mic.close()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=60.0, help="how long to listen to the room")
    ap.add_argument("--say", type=int, default=0, help="afterwards, say \"hey zynx\" this many times")
    ap.add_argument("--target", type=float, default=DEFAULT_TARGET_PER_HOUR, help="max false wakes per hour")
    args = ap.parse_args(argv)
    cfg = config.load_config()
    eng = build_engine(cfg)
    print(f"model: {' / '.join(eng._accept)}  (current threshold {eng.threshold:.2f}, patience {eng.patience})")
    print(f"Listening to the room for {args.minutes:.0f} min. Don't say the wake word. Ctrl+C ends early.")
    frames = mic_frames((cfg.get("voice") or {}).get("input_device"))
    t0 = time.monotonic()
    scores = listen(frames, eng._score, args.minutes * 60,
                    on_progress=lambda sec, top: print(f"  {sec / 60:5.1f} min, highest score so far {top:.2f}"))
    hours = scores.size * voice.FRAME_S / 3600
    if scores.size == 0:
        print("no audio was scored")
        return 1
    counts = tally(scores, patience=eng.patience)
    takes = say_test(frames, eng._score, args.say) if args.say > 0 else None
    print(f"\nlistened {hours * 60:.1f} min ({time.monotonic() - t0:.0f} s), highest score {float(scores.max()):.2f}")
    print(format_table(counts, hours, takes, eng.patience))
    rec = recommend(counts, hours, default=0.5, target_per_hour=args.target)
    print(f"\nrecommended: voice.threshold = {rec}")
    if takes is not None:
        print(f"at {rec}: {caught(takes, rec, eng.patience)}/{len(takes)} of your \"hey zynx\" were caught")
    print("Put it in config.yaml under voice: (threshold: ...) and restart Zynx.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
