"""Download Piper TTS voices (.onnx + .onnx.json) from the official rhasspy/piper-voices repo.

    .venv\\Scripts\\python scripts\\get_voices.py en_US-hfc_female-medium
    .venv\\Scripts\\python scripts\\get_voices.py en_US-amy-medium en_GB-alba-medium --max-mb 130
    .venv\\Scripts\\python scripts\\get_voices.py --list

Files land in data/models/piper/ (gitignored). The size of every file is checked with a HEAD request
BEFORE downloading (refused above --max-mb), the download goes to a .part file that is only renamed
once the byte count matches, and an existing complete file is never downloaded twice. Voice licences
differ per voice: each voice's MODEL_CARD (also downloaded, it is tiny) names its dataset and licence.
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Any, Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402

log = logging.getLogger("zynx.get_voices")

REPO_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
VOICES_JSON_URL = f"{REPO_URL}/voices.json"
VOICE_RE = re.compile(r"^(?P<family>[a-z]{2,3})_(?P<region>[A-Z]{2})-(?P<name>[A-Za-z0-9_]+)-(?P<quality>x_low|low|medium|high)$")
PIPER_DIR = config.DATA_DIR / "models" / "piper"
DEFAULT_MAX_MB = 150.0
CHUNK = 1 << 20
SAMPLES_DIR = PIPER_DIR / "samples"
SAMPLE_SHORT = "Done, volume 30."
SAMPLE_TWO = "Your next meeting is at three. I've set a reminder for ten minutes before."
SAMPLE_TEXT = "Hi, I'm Zynx. " + SAMPLE_TWO + " " + SAMPLE_SHORT


class VoiceError(Exception):
    pass


def parse_voice(voice: str) -> dict[str, str]:
    """'en_US-amy-medium' -> {family: en, region: US, name: amy, quality: medium, code: en_US}."""
    m = VOICE_RE.match(voice.strip())
    if not m:
        raise VoiceError(f"not a Piper voice name: {voice!r} (expected something like en_US-amy-medium)")
    d = m.groupdict()
    d["code"] = f"{d['family']}_{d['region']}"
    return d


def voice_urls(voice: str) -> dict[str, str]:
    """Remote URLs of a voice's files, keyed by the local file name."""
    v = parse_voice(voice)
    base = f"{REPO_URL}/{v['family']}/{v['code']}/{v['name']}/{v['quality']}"
    return {f"{voice}.onnx": f"{base}/{voice}.onnx",
            f"{voice}.onnx.json": f"{base}/{voice}.onnx.json",
            f"{voice}.MODEL_CARD": f"{base}/MODEL_CARD"}


def _session() -> Any:
    import requests

    s = requests.Session()
    s.headers["User-Agent"] = "zynx-get-voices/1"
    return s


def remote_size(url: str, session: Any = None) -> Optional[int]:
    """File size in bytes from a HEAD request (follows the Hugging Face redirect), or None if unknown."""
    s = session or _session()
    r = s.head(url, allow_redirects=True, timeout=30)
    if r.status_code == 404:
        raise VoiceError(f"not found: {url}")
    r.raise_for_status()
    for h in ("x-linked-size", "content-length"):
        val = r.headers.get(h)
        if val and val.isdigit():
            return int(val)
    return None


def download_file(url: str, dest: Path, max_bytes: float, session: Any = None,
                  progress: Optional[Callable[[int, Optional[int]], None]] = None) -> Path:
    """Download url -> dest with a size check before and after. Skips a complete existing file."""
    s = session or _session()
    size = remote_size(url, s)
    if size is not None and size > max_bytes:
        raise VoiceError(f"{dest.name} is {size / 1e6:.1f} MB, over the {max_bytes / 1e6:.0f} MB limit")
    if dest.exists() and size is not None and dest.stat().st_size == size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    got = 0
    try:
        with s.get(url, stream=True, allow_redirects=True, timeout=60) as r:
            r.raise_for_status()
            with open(part, "wb") as f:
                for chunk in r.iter_content(CHUNK):
                    got += len(chunk)
                    if got > max_bytes:
                        raise VoiceError(f"{dest.name} grew past the {max_bytes / 1e6:.0f} MB limit; stopped")
                    f.write(chunk)
                    if progress is not None:
                        progress(got, size)
        if size is not None and got != size:
            raise VoiceError(f"{dest.name}: got {got} bytes, expected {size}")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return dest


def download_voice(voice: str, dest_dir: Path = PIPER_DIR, max_mb: float = DEFAULT_MAX_MB, session: Any = None,
                   progress: Optional[Callable[[int, Optional[int]], None]] = None) -> Path:
    """Download one voice; returns the local .onnx path. The MODEL_CARD is optional (a missing one is ignored)."""
    s = session or _session()
    urls = voice_urls(voice)
    out: Optional[Path] = None
    for local, url in urls.items():
        try:
            p = download_file(url, Path(dest_dir) / local, max_mb * 1e6, s, progress if local.endswith(".onnx") else None)
        except VoiceError:
            if local.endswith("MODEL_CARD"):
                continue
            raise
        if local.endswith(".onnx"):
            out = p
    assert out is not None
    return out


def list_voices(lang: str = "en", session: Any = None) -> list[str]:
    s = session or _session()
    r = s.get(VOICES_JSON_URL, timeout=60)
    r.raise_for_status()
    return sorted(k for k in r.json() if k.startswith(lang))


def downloaded_voices(folder: Path = PIPER_DIR) -> list[str]:
    """Voices with both the .onnx and .onnx.json present (multi-speaker training voices excluded)."""
    out = []
    for p in sorted(Path(folder).glob("*.onnx")):
        if Path(f"{p}.json").exists() and "libritts" not in p.stem:
            out.append(p.stem)
    return out


def compare_voices(voices: list[str], folder: Path = PIPER_DIR, out_dir: Optional[Path] = None,
                   factory: Optional[Callable[[Path], Any]] = None, runs: int = 3) -> list[dict[str, Any]]:
    """Load each voice, time a short and a two-sentence reply, write a sample wav. One voice in memory at a time."""
    import gc
    import time
    import wave

    import numpy as np

    out_dir = Path(out_dir or SAMPLES_DIR)
    if factory is None:
        import tts

        factory = tts.PiperVoice
    rows = []
    for v in voices:
        path = Path(folder) / f"{v}.onnx"
        rss0 = _rss_mb()
        t0 = time.perf_counter()
        voice = factory(path)
        load_ms = (time.perf_counter() - t0) * 1000
        voice.synthesize("Warm up.")
        rss1 = _rss_mb()

        def best(text: str) -> tuple[float, float]:
            ts, dur = [], 0.0
            for _ in range(runs):
                t = time.perf_counter()
                pcm = voice.synthesize(text)              # noqa: B023,F821 - best() runs before `del voice`
                ts.append((time.perf_counter() - t) * 1000)
                dur = pcm.size / voice.sample_rate        # noqa: B023,F821
            return min(ts), dur

        short_ms, short_s = best(SAMPLE_SHORT)
        two_first_ms, _ = best(SAMPLE_TWO.split(". ")[0] + ".")
        two_ms, two_s = best(SAMPLE_TWO)
        pcm = np.concatenate([voice.synthesize(t) for t in (SAMPLE_TEXT,)])
        out_dir.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_dir / f"{v}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(voice.sample_rate)
            w.writeframes(np.asarray(pcm, dtype=np.int16).tobytes())
        rows.append({"voice": v, "mb": round(path.stat().st_size / 1e6, 1), "load_ms": round(load_ms),
                     "rss_added_mb": round(rss1 - rss0), "short_synth_ms": round(short_ms), "short_audio_s": round(short_s, 2),
                     "two_sentence_first_ms": round(two_first_ms), "two_sentence_all_ms": round(two_ms),
                     "two_sentence_audio_s": round(two_s, 2), "rtf": round(two_ms / 1000 / max(two_s, 1e-3), 3)})
        voice.close()
        del voice
        gc.collect()
    return rows


def _rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return 0.0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("voices", nargs="*", help="voice names such as en_US-hfc_female-medium")
    ap.add_argument("--dest", default=str(PIPER_DIR), help="target folder (default data/models/piper)")
    ap.add_argument("--max-mb", type=float, default=DEFAULT_MAX_MB, help="refuse any file bigger than this")
    ap.add_argument("--list", action="store_true", help="list the English voices in the repo")
    ap.add_argument("--samples", action="store_true", help="compare downloaded voices and write sample wavs")
    args = ap.parse_args(argv)
    if args.samples:
        import json

        names = args.voices or downloaded_voices(Path(args.dest))
        for row in compare_voices(names, Path(args.dest)):
            print(json.dumps(row))
        print(f"samples in {SAMPLES_DIR}")
        return 0
    if args.list:
        for v in list_voices():
            print(v)
        return 0
    if not args.voices:
        ap.print_help()
        return 2
    rc = 0
    for voice in args.voices:
        last = {"mb": -10}

        def show(got: int, size: Optional[int]) -> None:
            if got / 1e6 - last["mb"] >= 10 or (size and got == size):   # noqa: B023 - only called in this iteration
                last["mb"] = got / 1e6                                     # noqa: B023
                total = f"/{size / 1e6:.1f}" if size else ""
                print(f"  {voice}: {got / 1e6:.1f}{total} MB", flush=True)  # noqa: B023

        try:
            path = download_voice(voice, Path(args.dest), args.max_mb, progress=show)
            print(f"ok {path} ({path.stat().st_size / 1e6:.1f} MB)")
        except Exception as exc:
            print(f"FAILED {voice}: {exc}")
            rc = 1
    return rc


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())
