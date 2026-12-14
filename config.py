"""Config loader and path constants.

Everything imports paths from here so nothing hard-codes a location.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
NOTES_DIR = DATA_DIR / "notes"
TMP_DIR = DATA_DIR / "tmp"
LOGS_DIR = ROOT / "logs"
ASSETS_DIR = ROOT / "assets"
MASCOT_DIR = ASSETS_DIR / "mascot"
CONFIG_PATH = ROOT / "config.yaml"
EXAMPLE_CONFIG_PATH = ROOT / "config.example.yaml"

DB_NAME = "zynx.db"
LEGACY_DB_NAME = "jarvis.db"   # pre-rename SQLite file: only ever a migration source, see migrate_legacy_names()

log = logging.getLogger("zynx.config")

_cache: dict[str, Any] | None = None


def load_config(reload: bool = False) -> dict[str, Any]:
    global _cache
    if _cache is None or reload:
        path = CONFIG_PATH if CONFIG_PATH.is_file() else EXAMPLE_CONFIG_PATH
        with open(path, "r", encoding="utf-8") as f:
            _cache = yaml.safe_load(f) or {}
    return _cache


def _resolve_all(entries: list[str]) -> list[Path]:
    return [Path(e).expanduser().resolve() for e in entries]


def allowed_folders() -> list[Path]:
    """Canonical absolute folders tools may read or write under."""
    return _resolve_all(load_config().get("allowed_folders", []))


def share_folders() -> list[Path]:
    """Canonical absolute folders files may be sent to the phone from."""
    return _resolve_all(load_config().get("share_folders", []))


def owner_id() -> int:
    return int(load_config().get("owner_telegram_id", 0) or 0)


def migrate_legacy_names(data_dir: Path | str | None = None) -> list[str]:
    """Rename the pre-rename SQLite file (``jarvis.db`` plus ``-wal``/``-shm``) to ``zynx.db``. Idempotent.

    Does nothing if there is no legacy file. Never overwrites an existing ``zynx.db`` (the legacy file is
    then left alone and a warning is logged). If any rename fails, the ones already done are put back so
    a database is never split from its write-ahead log. Call it before anything opens a database.
    Returns the list of "old -> new" renames it performed (empty when nothing was needed).
    """
    folder = Path(DATA_DIR if data_dir is None else data_dir)
    old_db, new_db = folder / LEGACY_DB_NAME, folder / DB_NAME
    if not old_db.exists():
        return []
    if new_db.exists():
        log.warning("both %s and %s exist; leaving the legacy file untouched", LEGACY_DB_NAME, DB_NAME)
        return []
    done: list[tuple[Path, Path]] = []
    try:
        for suffix in ("", "-wal", "-shm"):
            src, dst = folder / (LEGACY_DB_NAME + suffix), folder / (DB_NAME + suffix)
            if src.exists() and not dst.exists():
                src.rename(dst)
                done.append((src, dst))
    except OSError as e:
        for src, dst in reversed(done):
            try:
                dst.rename(src)
            except OSError:
                pass
        log.warning("could not rename %s to %s (%s); will retry on the next start", LEGACY_DB_NAME, DB_NAME, type(e).__name__)
        return []
    moved = [f"{src.name} -> {dst.name}" for src, dst in done]
    log.info("migrated the database to the new name: %s", ", ".join(moved))
    return moved
