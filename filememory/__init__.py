"""Content-aware file memory for Zynx: find a file by what it says, not only by its name.

``import filememory`` is nearly free: nothing heavy loads until ``get()`` is called, and pypdf / openpyxl load only when a
document of that kind is read. See ``docs/ROADMAP.md`` ("Content-aware file memory") for the design; this package is
phases P0 (smarter names), P1 (text index) and P2 (meaning: embeddings, learned aliases). The pieces:

    names     query normaliser, synonyms, kind words        (pure)
    catalog   the folder walk, projects, secret and offline rules
    extract   text out of pdf / docx / pptx / xlsx / txt / md / csv, with caps and redaction
    store     index.db (SQLite, contentless FTS5, float16 vectors, migrations, purge)
    embed     the in-process ONNX sentence embedder (lazy, thread-safe, unloads itself when idle)
    indexer   the gated background thread (text pass, then the meaning pass)
    search    ranking, exact copies, snippets, cloud lines
    memory    ``FileMemory``, the facade
"""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from filememory.memory import FileMemory

__all__ = ["get", "reset_for_tests"]

_lock = threading.Lock()
_instance: Optional["FileMemory"] = None


def get() -> "FileMemory":
    """The shared ``FileMemory``. Its database is ``<config.DATA_DIR>/index.db``, resolved on each call, so a test that
    points ``DATA_DIR`` at a temporary folder gets its own instance."""
    global _instance
    import config
    from pathlib import Path

    target = Path(config.DATA_DIR) / "index.db"
    with _lock:
        if _instance is None or _instance.path != target:
            old, _instance = _instance, None
            if old is not None:
                old.stop()
            from filememory.memory import FileMemory

            _instance = FileMemory(config.DATA_DIR)
        return _instance


def reset_for_tests() -> None:
    """Stop the indexer, close the database and forget the singleton."""
    global _instance
    with _lock:
        old, _instance = _instance, None
    if old is not None:
        old.stop()
