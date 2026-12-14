"""Reading the ``filememory`` block of config.yaml (never edited here) and turning it into folders.

Defaults: ``{enabled: true, roots: ["~/Documents", "~/Downloads"], exclude: [], ac_only: true, scan_minutes: 15}``.
Every reader uses ``.get(key, default)``, so a missing or odd value never breaks startup. Roots are always intersected
with ``config.allowed_folders()`` and never include the Zynx folder.

``roots()`` resolves real paths (about 1.4 ms) and a search asks for it several times, so the answer is remembered for
``ROOTS_TTL_S`` seconds. The memo is keyed by the raw settings it was made from (the roots list, the allowed folders, the
Zynx folder, the home folder): a changed setting is seen at once, and only a change on disk itself (a folder turned into a
link, say) can take up to the TTL to be noticed. ``clear_cache()`` forgets it now.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger("zynx.filememory")

DEFAULT_ROOTS = ["~/Documents", "~/Downloads"]
ROOTS_TTL_S = 5.0
_roots_memo: Optional[tuple[tuple, float, list[Path]]] = None


def clear_cache() -> None:
    """Forget the remembered ``roots()`` (a test, or a caller that has just changed a folder on disk)."""
    global _roots_memo
    _roots_memo = None


def cfg() -> dict[str, Any]:
    import config

    block = config.load_config().get("filememory", {})
    return block if isinstance(block, dict) else {}


def enabled() -> bool:
    return cfg().get("enabled", True) is not False


def ac_only() -> bool:
    return cfg().get("ac_only", True) is not False


def scan_minutes() -> float:
    try:
        return max(1.0, float(cfg().get("scan_minutes", 15)))
    except (TypeError, ValueError):
        return 15.0


def _resolve(entry: Any) -> Path | None:
    try:
        return Path(str(entry)).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def protected() -> list[Path]:
    """Folders that are never listed or opened: the Zynx folder (it holds data/, the audit log and this index)."""
    import config

    p = _resolve(config.ROOT)
    return [p] if p is not None else []


def _roots_key() -> tuple:
    import config

    try:
        allowed = repr(config.load_config().get("allowed_folders", []))
    except Exception:
        allowed = "?"
    return (repr(cfg().get("roots", DEFAULT_ROOTS)), allowed, str(config.ROOT), os.path.expanduser("~"))


def roots() -> list[Path]:
    """The folders to remember: ``filememory.roots`` inside the allowed folders, outside the Zynx folder."""
    global _roots_memo
    key = _roots_key()
    now = time.monotonic()
    memo = _roots_memo
    if memo is not None and memo[0] == key and now - memo[1] < ROOTS_TTL_S:
        return list(memo[2])
    out = _compute_roots()
    _roots_memo = (key, now, out)
    return list(out)


def _compute_roots() -> list[Path]:
    import config

    allowed = [Path(a) for a in config.allowed_folders()]
    prot = protected()
    value = cfg().get("roots", DEFAULT_ROOTS)
    out: list[Path] = []
    for entry in value if isinstance(value, (list, tuple)) else DEFAULT_ROOTS:
        p = _resolve(entry)
        if p is None or p in out:
            continue
        if any(p.is_relative_to(x) for x in prot):
            continue
        if any(p.is_relative_to(a) for a in allowed):
            out.append(p)
    return out


def exclude_paths() -> list[str]:
    """Folders from ``filememory.exclude`` (canonical strings)."""
    value = cfg().get("exclude", [])
    out = []
    for entry in value if isinstance(value, (list, tuple)) else []:
        p = _resolve(entry)
        if p is not None:
            out.append(str(p))
    return out
