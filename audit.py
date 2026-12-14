"""Hash-chained audit log.

One JSON line per action in ``data/audit.jsonl``::

    ts, source, sender_id, tool, args, tier, shown_to_user, decision,
    result_summary, tainted, prev_hash, hash

``hash = sha256(prev_hash + canonical_json(line without hash))``. Editing, deleting or
re-ordering any line breaks the chain and ``verify()`` names the first bad line. A small
``audit.head`` anchor (line count + last hash) additionally catches deleted *tail* lines.

Secrets are never logged: argument values under secret-looking keys and anything shaped
like an API key / bot token is replaced before the line is written. Long values are cut.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config

log = logging.getLogger("zynx.audit")

GENESIS = "0" * 64
FIELDS = (
    "ts", "source", "sender_id", "tool", "args", "tier", "shown_to_user",
    "decision", "result_summary", "tainted", "prev_hash", "hash",
)

MAX_STR = 300          # one string value inside args
MAX_SUMMARY = 400      # result_summary / shown_to_user
MAX_ITEMS = 20         # list / dict entries kept
MAX_DEPTH = 4

_lock = threading.Lock()
_cache: dict[str, Any] = {"path": None, "size": -1, "hash": GENESIS, "n": 0}

# ------------------------------------------------------------------ redaction

_SECRET_KEY = re.compile(
    r"(token|secret|passw(or)?d|passwd|api[_-]?key|apikey|authorization|bearer|cookie|credential|private[_-]?key)",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"(gsk_[A-Za-z0-9]{16,}"                        # Groq
    r"|sk-[A-Za-z0-9_\-]{16,}"                      # OpenAI-style
    r"|gh[pousr]_[A-Za-z0-9]{20,}"                  # GitHub
    r"|AKIA[0-9A-Z]{16}"                            # AWS access key id
    r"|\b\d{6,12}:[A-Za-z0-9_\-]{30,}"              # Telegram bot token
    r"|(?i:bearer)\s+[A-Za-z0-9._\-]{16,})"
)
REDACTED = "[redacted]"


def _clean_str(s: str, limit: int) -> str:
    s = _SECRET_VALUE.sub(REDACTED, s)
    if len(s) > limit:
        s = s[:limit] + f"...[+{len(s) - limit} chars]"
    return s


def sanitize(value: Any, _depth: int = 0, _key: str = "") -> Any:
    """JSON-safe, secret-free, size-bounded copy of ``value``."""
    if _key and _SECRET_KEY.search(_key):
        return REDACTED
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else str(value)
    if isinstance(value, str):
        return _clean_str(value, MAX_STR)
    if _depth >= MAX_DEPTH:
        return _clean_str(repr(value), 80)
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for i, (k, v) in enumerate(value.items()):
            if i >= MAX_ITEMS:
                out["..."] = f"+{len(value) - MAX_ITEMS} keys"
                break
            ks = _clean_str(str(k), 60)
            out[ks] = sanitize(v, _depth + 1, str(k))
        return out
    if isinstance(value, (list, tuple, set, frozenset)):
        seq = list(value)
        out_l = [sanitize(v, _depth + 1) for v in seq[:MAX_ITEMS]]
        if len(seq) > MAX_ITEMS:
            out_l.append(f"...[+{len(seq) - MAX_ITEMS} items]")
        return out_l
    return _clean_str(repr(value), 80)


# ------------------------------------------------------------------ paths

def audit_path() -> Path:
    return Path(config.DATA_DIR) / "audit.jsonl"


def _head_path() -> Path:
    return Path(config.DATA_DIR) / "audit.head"


def canonical_json(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_hash(prev_hash: str, line_without_hash: dict) -> str:
    return hashlib.sha256((prev_hash + canonical_json(line_without_hash)).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ internals

def _last_state(path: Path) -> tuple[str, int]:
    """(last hash, line count) of the file on disk, GENESIS/0 when absent or empty."""
    if not path.exists():
        return GENESIS, 0
    last = GENESIS
    n = 0
    with open(path, "rb") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            n += 1
            try:
                last = json.loads(raw.decode("utf-8")).get("hash", last)
            except Exception:
                # A corrupt tail line: keep chaining from the previous good hash; verify() flags it.
                log.warning("audit: unreadable line %d while locating the chain head", n)
    return last, n


def _write_head(n: int, h: str) -> None:
    head = _head_path()
    tmp = head.with_suffix(".head.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:       # no fsync: a stale anchor is tolerated, a missing line is not
            f.write(json.dumps({"n": n, "hash": h}))
        os.replace(tmp, head)
    except OSError:
        log.exception("audit: could not write the head anchor")


def healthy() -> bool:
    """True when the log can be opened for append (safety refuses to run tools otherwise)."""
    try:
        path = audit_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "ab"):
            pass
        return True
    except OSError:
        return False


# ------------------------------------------------------------------ public API

def append(entry: dict) -> dict:
    """Append one chained line and fsync. Thread-safe. Returns the line as written."""
    line: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "source": _clean_str(str(entry.get("source", "") or ""), 40),
        "sender_id": entry.get("sender_id") if isinstance(entry.get("sender_id"), int) else None,
        "tool": _clean_str(str(entry.get("tool", "") or ""), 80),
        "args": sanitize(entry.get("args", {})),
        "tier": _clean_str(str(entry.get("tier", "") or ""), 20),
        "shown_to_user": _clean_str(str(entry.get("shown_to_user", "") or ""), MAX_SUMMARY),
        "decision": _clean_str(str(entry.get("decision", "") or ""), 40),
        "result_summary": _clean_str(str(entry.get("result_summary", "") or ""), MAX_SUMMARY),
        "tainted": bool(entry.get("tainted", False)),
    }
    path = audit_path()
    key = str(path)
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        size = path.stat().st_size if path.exists() else 0
        if _cache["path"] != key or _cache["size"] != size:
            _cache["hash"], _cache["n"] = _last_state(path)
        prev = _cache["hash"]
        line["prev_hash"] = prev
        line["hash"] = compute_hash(prev, {k: v for k, v in line.items() if k != "hash"})
        data = (json.dumps(line, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
        with open(path, "ab") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        _cache.update(path=key, size=size + len(data), hash=line["hash"], n=_cache["n"] + 1)
        _write_head(_cache["n"], line["hash"])
    return line


def tail(n: int) -> list[dict]:
    """The last ``n`` parsed lines (oldest first). Unparseable lines come back as {'_bad': raw}."""
    path = audit_path()
    if n <= 0 or not path.exists():
        return []
    with _lock:
        with open(path, "rb") as f:
            rows = deque((r for r in f if r.strip()), maxlen=n)
    out: list[dict] = []
    for raw in rows:
        try:
            out.append(json.loads(raw.decode("utf-8")))
        except Exception:
            out.append({"_bad": raw[:80].decode("utf-8", "replace")})
    return out


def verify() -> tuple[bool, str]:
    """(True, 'ok') or (False, 'line N: why'). N is 1-based; the first bad line wins."""
    path = audit_path()
    with _lock:
        if not path.exists():
            return True, "ok"
        with open(path, "rb") as f:
            raw_lines = f.read().split(b"\n")
    if raw_lines and raw_lines[-1] == b"":
        raw_lines.pop()
    prev = GENESIS
    hashes: list[str] = []
    for i, raw in enumerate(raw_lines, start=1):
        if not raw.strip():
            return False, f"line {i}: blank line (a line was removed or the file was edited)"
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            return False, f"line {i}: not valid JSON (edited or truncated)"
        if not isinstance(obj, dict) or set(obj) != set(FIELDS):
            return False, f"line {i}: wrong set of fields (edited)"
        if obj["prev_hash"] != prev:
            return False, f"line {i}: prev_hash does not match the line before it (deleted or reordered)"
        claimed = obj["hash"]
        body = {k: v for k, v in obj.items() if k != "hash"}
        if compute_hash(prev, body) != claimed:
            return False, f"line {i}: hash mismatch (edited)"
        prev = claimed
        hashes.append(claimed)
    head = _head_path()
    if head.exists():
        try:
            anchor = json.loads(head.read_text(encoding="utf-8"))
            n, h = int(anchor["n"]), str(anchor["hash"])
        except Exception:
            return False, "audit.head is unreadable (edited)"
        if n > len(hashes):
            return False, f"line {len(hashes) + 1}: log is shorter than the anchor says ({n} lines): tail deleted"
        if n >= 1 and hashes[n - 1] != h:
            return False, f"line {n}: anchor hash does not match (line replaced)"
    return True, "ok"
