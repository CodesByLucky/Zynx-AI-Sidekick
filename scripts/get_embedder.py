"""Download the file-memory embedding model (bge-small-en-v1.5, ONNX int8, about 34 MB) once.

    .venv\\Scripts\\python scripts\\get_embedder.py            # download and verify
    .venv\\Scripts\\python scripts\\get_embedder.py --check    # verify what is there, download nothing
    .venv\\Scripts\\python scripts\\get_embedder.py --force    # download again

Files land in data/models/embed/ (gitignored). Source: Hugging Face ``Xenova/bge-small-en-v1.5`` (the ONNX export of
BAAI/bge-small-en-v1.5, MIT licence). Every file is checked for its exact size and SHA-256 against the values pinned in
``filememory/embed.py``; for the model the Hub's own LFS hash is compared too. The SHA-256 of what you have is printed, so
you can compare it by eye. Nothing is downloaded when the right files are already there. Nothing secret is involved: the
model is public and no token is used or needed.

Without this file file memory still works (names + text search); it only loses finding files by meaning.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from filememory import embed  # noqa: E402

DEST = config.DATA_DIR / "models" / "embed"
MAX_MB = 60.0


class EmbedderDownloadError(Exception):
    pass


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _files(spec: embed.ModelSpec) -> list[tuple[str, str, int, str]]:
    """(remote name, local name, size, sha256) for each file of the model."""
    return [(spec.onnx_remote, spec.onnx_name, spec.onnx_size, spec.onnx_sha256),
            (spec.tokenizer_remote, spec.tokenizer_name, spec.tokenizer_size, spec.tokenizer_sha256)]


def verify(dest: Path, spec: embed.ModelSpec = embed.MODEL) -> list[str]:
    """Problems with the files in ``dest`` (an empty list means all good). Prints nothing."""
    problems = []
    for _, local, size, digest in _files(spec):
        p = dest / local
        if not p.is_file():
            problems.append(f"{local}: missing")
            continue
        if p.stat().st_size != size:
            problems.append(f"{local}: {p.stat().st_size} bytes, expected {size}")
        elif digest and sha256_of(p) != digest:
            problems.append(f"{local}: SHA-256 does not match the pinned value")
    return problems


def hub_hashes(spec: embed.ModelSpec) -> dict[str, tuple[Optional[int], Optional[str]]]:
    """{remote file: (size, LFS sha256)} as the Hub lists them (a small non-LFS file has no hash there)."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(spec.repo, files_metadata=True)
    out: dict[str, tuple[Optional[int], Optional[str]]] = {}
    for s in info.siblings or []:
        out[s.rfilename] = (s.size, s.lfs.sha256 if getattr(s, "lfs", None) else None)
    return out


def download(dest: Path = DEST, spec: embed.ModelSpec = embed.MODEL, *, force: bool = False,
             max_mb: float = MAX_MB) -> Path:
    from huggingface_hub import hf_hub_download

    dest.mkdir(parents=True, exist_ok=True)
    if not force and not verify(dest, spec):
        print(f"already here and verified: {dest}")
        return dest
    listing = hub_hashes(spec)
    staging = dest / ".download"
    try:
        for remote, local, size, digest in _files(spec):
            hub_size, hub_sha = listing.get(remote, (None, None))
            if hub_size is None:
                raise EmbedderDownloadError(f"{remote} is not in {spec.repo}")
            if hub_size > max_mb * 1e6:
                raise EmbedderDownloadError(f"{remote} is {hub_size / 1e6:.1f} MB, over the {max_mb:.0f} MB limit")
            if hub_size != size:
                raise EmbedderDownloadError(f"{remote}: the Hub lists {hub_size} bytes, this Zynx expects {size}")
            target = dest / local
            if not force and target.is_file() and target.stat().st_size == size and (not digest or sha256_of(target) == digest):
                print(f"ok (kept) {local}")
                continue
            print(f"downloading {remote} ({size / 1e6:.1f} MB) ...", flush=True)
            got = Path(hf_hub_download(spec.repo, remote, local_dir=str(staging)))
            if got.stat().st_size != size:
                raise EmbedderDownloadError(f"{remote}: got {got.stat().st_size} bytes, expected {size}")
            actual = sha256_of(got)
            if hub_sha and actual != hub_sha:
                raise EmbedderDownloadError(f"{remote}: SHA-256 {actual} differs from the Hub's {hub_sha}")
            if digest and actual != digest:
                raise EmbedderDownloadError(f"{remote}: SHA-256 {actual} differs from the pinned {digest}")
            part = target.with_name(target.name + ".part")
            shutil.copyfile(got, part)
            part.replace(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return dest


def report(dest: Path, spec: embed.ModelSpec = embed.MODEL) -> int:
    rc = 0
    for _, local, size, digest in _files(spec):
        p = dest / local
        if not p.is_file():
            print(f"MISSING {p}")
            rc = 1
            continue
        actual = sha256_of(p)
        state = "pinned value matches" if digest and actual == digest else ("NOT PINNED YET" if not digest else "MISMATCH")
        if state == "MISMATCH" or p.stat().st_size != size:
            rc = 1
        print(f"{local}: {p.stat().st_size} bytes ({p.stat().st_size / 1e6:.1f} MB), sha256 {actual} [{state}]")
    print(f"licence: {spec.licence}; model id: {spec.id}")
    return rc


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=str(DEST), help="target folder (default data/models/embed)")
    ap.add_argument("--check", action="store_true", help="only verify the files that are there")
    ap.add_argument("--force", action="store_true", help="download again even if the files verify")
    args = ap.parse_args(argv)
    dest = Path(args.dest)
    if not args.check:
        try:
            download(dest, force=args.force)
        except Exception as e:
            print(f"FAILED: {e}")
            return 1
    return report(dest)


if __name__ == "__main__":
    sys.exit(main())
