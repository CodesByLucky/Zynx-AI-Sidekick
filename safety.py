"""The safety gate.

Every tool call from every channel (voice, chat, Telegram, scheduler, the rule fast path)
goes through ``execute()``. Decision order (PDF Diagram D):

    PAUSED -> sender -> tool registered -> offered to this task (ctx.allowed_tools) and open to a private
    task -> argument schema -> canonical paths in the allow-list
    -> base tier -> modifiers (remote+data-revealing, remote+remote_blocked, tainted+outbound/
    mutating/mutates_data, bulk) -> approval (single use, 5 min) or run -> one hash-chained audit line.

The tier table is the tool registry (``tools.REGISTRY``), written in code by the tool authors.
Nothing the model sends can reach it: the model only supplies a name and arguments, arguments are
validated against the schema (unknown keys are refused) and the tier is looked up here, never read
from the arguments.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import os
import re
import secrets
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import audit
import bus
import config
import tools
from bus import TaskContext
from tools import Tier, ToolResult, ToolSpec

log = logging.getLogger("zynx.safety")

__all__ = [
    "execute", "resolve_approval", "set_paused", "clear_paused", "is_paused", "load_persisted_pause",
    "pause_reason", "pause_file", "audit_refusal", "private_refusal", "pending_approvals", "check_path",
]

TOOL_TIMEOUT_S = 90.0
MAX_PENDING = 20
MAX_STR_ARG = 20000
MAX_LIST_ARG = 1000
MAX_PATH_ARG = 1024
DEST_ARGS = frozenset({"dst", "dest", "destination", "target"})   # write targets (not removed)
_DEFAULT_LIMITS = {"files_to_phone_per_hour": 10, "file_moves_per_task": 20, "bulk_threshold": 20,
                   "remote_file_ops_per_task": 3}

# Names that must never run, even if some module registers them by mistake.
_NEVER_TOOLS = frozenset({
    "run_powershell", "run_shell", "run_command", "run_cmd", "exec", "execute", "shell", "cmd", "eval",
    "delete_file", "permanent_delete", "empty_recycle_bin", "edit_config", "write_config", "edit_safety",
    "read_keyring", "get_secret", "install_software", "registry_edit", "set_registry",
})
_NEVER_PATTERN = re.compile(r"(powershell|pwsh|keyring|secret|registry|shell_exec|rm_rf)", re.IGNORECASE)
_TOOL_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

# A private task (its data stays on the PC) may never use these groups, whatever the model asks for: web search
# leaks the query to a search engine, the agent browser types into live web pages.
PRIVATE_BLOCKED_GROUPS = frozenset({"browser", "webctl"})
# Outbound tools flagged private=True (email_send, whatsapp_message, add_contact) exist FOR private tasks: "reply to
# this mail", "WhatsApp Mom". They are Confirm tier (or approval-gated once tainted) and the card shows the whole
# text, so they stay usable. Set False to refuse every outbound tool in a private task.
PRIVATE_ALLOW_PRIVATE_OUTBOUND = True
PAUSE_FILE = "paused.json"                     # in config.DATA_DIR: the kill switch that survives a restart

# ------------------------------------------------------------------ module state

_state_lock = threading.RLock()
_paused = False
_pause_reason = ""
_tls = threading.local()                       # .in_tool is True on tool worker threads
_pending: dict[str, "_Pending"] = {}
_phone_sends: deque = deque()                  # epoch seconds of files sent to the phone (global)


def _now() -> float:
    """Wall clock. Tests replace this to simulate expiry."""
    return time.time()


# ------------------------------------------------------------------ kill switch

def is_paused() -> bool:
    with _state_lock:
        return _paused


def _emit(signal: str, *args: Any) -> None:
    try:
        getattr(bus.get_bridge(), signal).emit(*args)
    except Exception:
        log.exception("could not emit %s", signal)


def _audit(entry: dict) -> Optional[dict]:
    """Append an audit line. Never raises (callers decide what a failed write means)."""
    for attempt in (1, 2):
        try:
            return audit.append(entry)
        except Exception:
            log.exception("audit write failed (attempt %d)", attempt)
    return None


def set_paused(paused: bool, reason: str = "") -> None:
    """Thread-safe kill switch. True is allowed from anywhere. False is NOT: only clear_paused('local')."""
    global _paused, _pause_reason
    if not paused:
        _audit({"source": "", "tool": "set_paused", "args": {"paused": False}, "tier": "blocked",
                "decision": "refused", "result_summary": "set_paused(False) refused; resume only via clear_paused('local')"})
        log.warning("set_paused(False) refused")
        return
    with _state_lock:
        changed = not _paused
        _paused = True
        _pause_reason = str(reason)[:200]
        saved = _write_pause_file(_pause_reason)       # under the lock, so a racing resume cannot leave a stale file
    _deny_all_pending("paused")
    _audit({"source": "", "tool": "set_paused", "args": {"reason": str(reason)[:200]}, "tier": "safe",
            "decision": "paused",
            "result_summary": f"PAUSED: {str(reason)[:200]}" + ("" if saved else " (the pause file could not be saved)")})
    if changed:
        _emit("paused_changed", True)
    log.warning("PAUSED: %s", reason)


def clear_paused(via: str) -> bool:
    """Clear PAUSED. Accepts via == 'local' only (tray / hotkey), and never from inside a tool.

    This is also the only thing that deletes data/paused.json, so a pause set from the phone survives a restart."""
    global _paused, _pause_reason
    if via != "local" or getattr(_tls, "in_tool", False):
        _audit({"source": str(via)[:40] if isinstance(via, str) else "", "tool": "clear_paused",
                "args": {"via": via if isinstance(via, str) else repr(via)}, "tier": "blocked",
                "decision": "refused", "result_summary": "only the local UI may resume"})
        log.warning("clear_paused refused (via=%r)", via)
        return False
    with _state_lock:
        was = _paused
        _paused = False
        _pause_reason = ""
        _phone_sends.clear()
        removed = _remove_pause_file()
    _audit({"source": "local", "tool": "clear_paused", "args": {"via": "local"}, "tier": "safe",
            "decision": "resumed",
            "result_summary": "resumed at the PC" + ("" if removed else " (the pause file could not be removed)")})
    if was:
        _emit("paused_changed", False)
    return True


def pause_reason() -> str:
    """Why Zynx is paused ("" when it is not). For the tray tooltip and the /status text."""
    with _state_lock:
        return _pause_reason if _paused else ""


# ---- the pause that survives a restart (docs/REVIEW.md M2): /stop from a lost phone must hold through a reboot

def pause_file() -> Path:
    """data/paused.json. Resolved at call time, so a test with a temporary DATA_DIR gets its own file. It sits
    inside the zynx folder, which no tool may read, write, move or delete (see _protected_roots)."""
    return Path(config.DATA_DIR) / PAUSE_FILE


def _write_pause_file(reason: str) -> bool:
    """Write the pause file atomically (temp file in the same folder, fsync, os.replace). Never raises."""
    path = pause_file()
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps({"paused": True, "reason": reason, "at": _now()}))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return True
    except Exception:
        log.exception("could not save %s: the pause will not survive a restart", PAUSE_FILE)
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


def _remove_pause_file() -> bool:
    """Delete the pause file. A missing file is fine. Never raises."""
    try:
        pause_file().unlink()
        return True
    except FileNotFoundError:
        return True
    except Exception:
        log.exception("could not remove %s: Zynx will start paused next time", PAUSE_FILE)
        return False


def load_persisted_pause() -> bool:
    """Start-up check (main.py calls it once, after the bridge exists and before any channel starts).

    If data/paused.json exists, Zynx starts PAUSED, with the old reason, and the pause is audited. A file that
    cannot be read or understood counts as paused too (fail closed). Does not write the file again, and does not
    touch it when it is absent. Returns True when it paused."""
    global _paused, _pause_reason
    path = pause_file()
    old = ""
    try:
        with open(path, "rb") as f:
            raw = f.read(4096)
    except FileNotFoundError:
        return False
    except Exception:                       # a folder in its place, no permission, a locked file: still paused
        log.exception("%s could not be read; starting paused", PAUSE_FILE)
        old = "the pause file could not be read"
    else:
        try:
            data = json.loads(raw.decode("utf-8"))
            old = str(data.get("reason") or "") if isinstance(data, dict) else ""
            old = _neutral(old, 160) if old else "no reason saved"
        except Exception:
            log.warning("%s is corrupt; starting paused", PAUSE_FILE)
            old = "the pause file is damaged"
    reason = f"paused before the last restart: {old}"[:200]
    with _state_lock:
        changed = not _paused
        _paused = True
        _pause_reason = reason
    _deny_all_pending("paused")
    _audit({"source": "", "tool": "load_persisted_pause", "args": {"reason": reason}, "tier": "safe",
            "decision": "paused", "result_summary": f"PAUSED at start-up: {reason}"})
    if changed and bus.get_bridge() is not None:
        _emit("paused_changed", True)
    log.warning("PAUSED at start-up: %s", reason)
    return True


# ------------------------------------------------------------------ paths

class _Refused(Exception):
    """A refusal with a short, static, user-safe reason."""


_RESERVED = frozenset({"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
                       *(f"lpt{i}" for i in range(1, 10))})
_BAD_PATH_CHARS = frozenset('<>"|?*')


def _system_roots() -> list[Path]:
    roots: list[Path] = []
    for var in ("SystemRoot", "windir", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "ProgramData"):
        val = os.environ.get(var)
        if val:
            roots.append(Path(val))
    drive = os.environ.get("SystemDrive", "C:") + "\\"
    for sub in ("$Recycle.Bin", "System Volume Information", "Recovery"):
        roots.append(Path(drive) / sub)
    if not any(r.name.lower() == "windows" for r in roots):
        roots.append(Path(drive) / "Windows")
    return roots


def _protected_roots() -> list[Path]:
    """Folders no tool may touch: the zynx folder itself and the system folders."""
    out: list[Path] = []
    for p in [Path(config.ROOT), *_system_roots()]:
        try:
            out.append(p.resolve())
        except OSError:
            out.append(p)
    return out


def _scope_roots(scope: str) -> list[Path]:
    if scope == "share":
        return [Path(p) for p in config.share_folders()]
    if scope == "allowed":
        return [Path(p) for p in config.allowed_folders()]
    raise _Refused("unknown path scope")             # fail closed on a typo in a tool registration


def _canonical(raw: Any, scope: str, *, mutating: bool, dest: bool) -> Path:
    """Canonical absolute Path for a tool path argument, or raise _Refused.

    Absolute paths are resolved (``..``, symlinks and junctions followed). Relative paths are
    accepted only when their first component names an allowed folder (``Documents\\Bills\\a.pdf``),
    which is how the cloud model sees paths. Both are then checked against the allow-list.
    """
    if not isinstance(raw, str):
        raise _Refused("path must be text")
    s = raw.strip()
    if not s:
        raise _Refused("empty path")
    if len(s) > MAX_PATH_ARG:
        raise _Refused("path too long")
    if any(ord(c) < 32 for c in s):
        raise _Refused("control characters in path")
    if s[0] in "\\/":
        raise _Refused("rooted, UNC and device paths are not accepted")
    if any(c in _BAD_PATH_CHARS for c in s):
        raise _Refused("invalid characters in path")
    if s[0] == "~":
        if len(s) > 1 and s[1] not in "\\/":
            raise _Refused("only ~ for the current user is accepted")
        s = os.path.expanduser(s)
    if ":" in s and not (len(s) >= 3 and s[0].isalpha() and s[1] == ":" and s[2] in "\\/" and ":" not in s[2:]):
        raise _Refused("drive-relative paths and alternate data streams are not accepted")
    parts = [p for p in re.split(r"[\\/]+", s) if p]
    for p in parts:
        if p in (".", ".."):
            continue
        if p.endswith((" ", ".")):
            raise _Refused("path components may not end in a dot or space")
        if p.split(".")[0].lower() in _RESERVED:
            raise _Refused("reserved device name in path")

    roots = _scope_roots(scope)
    tmp_dir = Path(config.TMP_DIR)
    pth = Path(s)
    try:
        if pth.drive and pth.is_absolute():
            resolved = pth.resolve()
        elif not pth.drive and not pth.root:
            first = parts[0].casefold()
            base: Optional[Path] = None
            for r in roots:
                if r.name.casefold() == first:
                    base = r.parent
                    break
            if base is None and scope == "share" and len(parts) >= 2 \
                    and parts[0].casefold() == "data" and parts[1].casefold() == "tmp":
                base = Path(config.ROOT)
            if base is None:
                raise _Refused("give a full path, or one starting with an allowed folder name such as Documents\\...")
            resolved = (base / pth).resolve()
        else:
            raise _Refused("unsupported path form")
    except (OSError, RuntimeError, ValueError) as e:
        raise _Refused(f"path could not be resolved ({type(e).__name__})") from None

    if str(resolved).startswith("\\\\"):
        raise _Refused("UNC and device paths are not accepted")

    try:
        tmp_resolved = tmp_dir.resolve()
    except OSError:
        tmp_resolved = tmp_dir
    # Files Zynx itself produced (zips, screenshots) may be SENT, never changed or deleted.
    carve_out = scope == "share" and not mutating and resolved.is_relative_to(tmp_resolved)

    for pr in _protected_roots():
        if resolved.is_relative_to(pr) and not carve_out:
            raise _Refused("the zynx and system folders are off limits")
        if mutating and not dest and pr.is_relative_to(resolved):
            raise _Refused("that would affect the zynx or system folders")
    if not carve_out and not any(resolved.is_relative_to(r) for r in roots):
        raise _Refused("path is outside the allowed folders")
    if mutating and not dest and any(resolved == r for r in roots):
        raise _Refused("an allowed folder itself cannot be moved or deleted")
    return resolved


def check_path(raw: str, scope: str = "allowed", mutating: bool = False) -> Optional[Path]:
    """Public helper (UI, tests): canonical Path if allowed, else None."""
    try:
        return _canonical(raw, scope, mutating=mutating, dest=False)
    except _Refused:
        return None


def _drop_blank_optional_paths(spec: ToolSpec, args: dict) -> dict[str, Any]:
    """A small model fills every parameter, so an optional folder arrives as ``folder=""`` meaning "not given". Drop such
    an arg so the tool uses its own default instead of the whole call being refused as an "empty path".

    Only a blank/whitespace STRING, only for a path arg whose tool function has a default for it, and never on a tool
    that changes files or for a write target. A required path ("move_file(src='')", "open_file(path='')") is NOT touched:
    it still reaches ``_canonical`` and is refused. The audit line and approval card keep the raw params as sent
    (``call.raw_args`` is not changed)."""
    blank = [p for p in spec.path_args if isinstance(args.get(p), str) and not args[p].strip()]
    if not blank or spec.mutates_files:
        return args
    try:
        params = inspect.signature(spec.fn).parameters
    except (TypeError, ValueError):
        return args                                   # cannot tell what is optional: fail closed, keep the blank (refused)
    out = dict(args)
    for p in blank:
        sig = params.get(p)
        if p not in DEST_ARGS and sig is not None and sig.default is not inspect.Parameter.empty:
            del out[p]
    return out


def _canonicalise_args(spec: ToolSpec, args: dict) -> dict[str, Any]:
    """Map path-arg name -> Path (or list of Path). Raises _Refused."""
    out: dict[str, Any] = {}
    for pname in spec.path_args:
        v = args.get(pname)
        if v is None:
            continue
        dest = pname in DEST_ARGS
        try:
            if isinstance(v, list):
                out[pname] = [_canonical(x, spec.path_scope, mutating=spec.mutates_files, dest=dest) for x in v]
            else:
                out[pname] = _canonical(v, spec.path_scope, mutating=spec.mutates_files, dest=dest)
        except _Refused as e:
            raise _Refused(f"{pname}: {e}") from None
    return out


# ------------------------------------------------------------------ argument validation

def _validate_args(spec: ToolSpec, args: Any) -> dict[str, Any]:
    if not isinstance(args, dict):
        raise _Refused("arguments must be an object")
    try:
        if len(json.dumps(args, default=str)) > 200_000:
            raise _Refused("arguments are too large")
    except (TypeError, ValueError, RecursionError):
        raise _Refused("arguments are not plain data") from None
    params = spec.schema["function"]["parameters"]
    props: dict = params.get("properties", {})
    required: list = params.get("required", [])
    for k in args:
        if not isinstance(k, str):
            raise _Refused("argument names must be text")
    unknown = sorted(k for k in args if k not in props)
    if unknown:
        raise _Refused(f"unknown argument(s): {', '.join(k[:30] for k in unknown[:5])}")
    missing = [k for k in required if args.get(k) is None]
    if missing:
        raise _Refused(f"missing argument(s): {', '.join(missing)}")
    clean: dict[str, Any] = {}
    for k, v in args.items():
        if v is None:
            continue                       # optional argument left out
        t = props[k].get("type", "string")
        if t == "string":
            if not isinstance(v, str):
                raise _Refused(f"{k} must be text")
            if len(v) > MAX_STR_ARG or "\x00" in v:
                raise _Refused(f"{k} is too long or has invalid characters")
        elif t == "integer":
            if isinstance(v, bool):
                raise _Refused(f"{k} must be a whole number")
            if isinstance(v, float) and math.isfinite(v) and v == int(v):
                v = int(v)
            if not isinstance(v, int):
                raise _Refused(f"{k} must be a whole number")
        elif t == "number":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise _Refused(f"{k} must be a number")
        elif t == "boolean":
            if not isinstance(v, bool):
                raise _Refused(f"{k} must be true or false")
        elif t == "array":
            if not isinstance(v, list) or len(v) > MAX_LIST_ARG:
                raise _Refused(f"{k} must be a list")
            for item in v:
                if not isinstance(item, (str, int, float, bool)) or (isinstance(item, str) and "\x00" in item):
                    raise _Refused(f"{k} must be a list of plain values")
        elif t == "object":
            if not isinstance(v, dict):
                raise _Refused(f"{k} must be an object")
        else:                              # unknown schema type: fail closed
            raise _Refused(f"{k} has an unsupported type")
        clean[k] = v
    return clean


# ------------------------------------------------------------------ approval text

def _neutral(s: str, limit: int) -> str:
    """Make text safe to show in an approval: no control / bidi / invisible characters, bounded."""
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cf", "Zl", "Zp") or (cat == "Zs" and ch != " "):
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    t = "".join(out)
    if len(t) > limit:
        t = t[:limit] + f"...(+{len(t) - limit} chars)"
    return t


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def _neutral_path(s: str, limit: int = 260) -> str:
    """Like _neutral but keeps BOTH ends of a long path: the file name at the end is what matters."""
    t = _neutral(s, 10 ** 6)
    if len(t) <= limit:
        return t
    return t[:80] + f"...(+{len(t) - limit} chars)..." + t[-(limit - 80):]


SHOW_CHARS = 240
# Text that leaves the PC (a mail body, form values, a WhatsApp message) is shown on the card in full: the owner
# never approves words they could not read. A longer value is refused before anyone is asked.
OUTBOUND_SHOW_CHARS = 3000


def _fmt(v: Any, path: bool = False, limit: int = SHOW_CHARS) -> str:
    if isinstance(v, str):
        body = _neutral_path(v) if path else _neutral(v, limit)
        return '"' + body.replace('"', '\\"') + '"'
    return _neutral(json.dumps(v, ensure_ascii=False, default=str), limit)


def _too_long_to_show(raw: dict, canon: dict[str, Any], limit: int) -> Optional[str]:
    """Name of the first non-path argument that would be cut on the approval card, else None."""
    for k, v in raw.items():
        if k in canon:
            continue
        text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
        if len(_neutral(text, len(text) * 6 + 1)) > limit:      # escapes can grow a char to \uXXXX
            return str(k)
    return None


def _summary(name: str, raw: dict, canon: dict[str, Any], limit: int = SHOW_CHARS) -> str:
    """The exact text a human approves: raw tool name and raw args, plus where each path really points."""
    bits = []
    for k, v in raw.items():
        c = canon.get(k)
        shown = _fmt(v, path=c is not None, limit=limit)
        if isinstance(c, Path) and str(c) != v:
            shown += f' (resolves to "{_neutral_path(str(c))}")'
        elif isinstance(c, list):
            shown += " (resolves to " + ", ".join(f'"{_neutral_path(str(p), 160)}"' for p in c[:5]) + ")"
        bits.append(f"{k}={shown}")
    for k, c in canon.items():
        paths = c if isinstance(c, list) else [c]
        for p in paths[:5]:
            try:
                if p.is_file():
                    bits.append(f"size={_human(p.stat().st_size)}" if len(canon) == 1 else f"size({k})={_human(p.stat().st_size)}")
            except OSError:
                pass
    return f"{_neutral(name, 64)}({', '.join(bits)})"


# ------------------------------------------------------------------ approvals

@dataclass
class _Pending:
    id: str
    req: dict
    future: "asyncio.Future[str]"
    loop: asyncio.AbstractEventLoop
    expires_at: float
    paths: dict = field(default_factory=dict)


def _deliver(p: _Pending, decision: str) -> None:
    def _set() -> None:
        if not p.future.done():
            p.future.set_result(decision)

    try:
        p.loop.call_soon_threadsafe(_set)
    except RuntimeError:                   # loop already closed
        pass


def _deny_all_pending(decision: str) -> None:
    with _state_lock:
        items = list(_pending.values())
        _pending.clear()
    for p in items:
        _deliver(p, decision)


def pending_approvals() -> list[dict]:
    """Live ApprovalRequest dicts (e.g. to re-send to a phone that reconnected)."""
    with _state_lock:
        return [dict(p.req) for p in _pending.values() if p.expires_at > _now()]


def resolve_approval(approval_id: str, approved: bool, via: str, sender_id: int | None = None) -> bool:
    """Thread-safe, single use. via 'mascot' (or 'local') = the user at the PC; 'phone' needs the owner id.

    Anything but ``approved is True`` is a denial. A refused sender does NOT consume the approval.
    """
    aid = str(approval_id)[:16]
    if via not in ("mascot", "local", "phone"):
        _audit({"tool": "resolve_approval", "args": {"id": aid, "via": repr(via)[:40]}, "tier": "blocked",
                "decision": "refused", "result_summary": "unknown approval channel"})
        return False
    if via == "phone":
        owner = config.owner_id()
        try:
            same = sender_id is not None and int(sender_id) == owner
        except (TypeError, ValueError):
            same = False
        if owner <= 0 or not same:
            _audit({"source": "telegram", "sender_id": sender_id if isinstance(sender_id, int) else None,
                    "tool": "resolve_approval", "args": {"id": aid, "via": "phone"}, "tier": "blocked",
                    "decision": "refused", "result_summary": "approval from a sender that is not the owner"})
            return False
    with _state_lock:
        p = _pending.pop(aid, None)
        if p is None:
            known = False
        else:
            known = True
            expired = _now() >= p.expires_at
    if not known:
        _audit({"tool": "resolve_approval", "args": {"id": aid, "via": via}, "tier": "blocked",
                "decision": "refused", "result_summary": "unknown, already used or expired approval id"})
        return False
    if expired:
        _deliver(p, "expired")
        return False
    _deliver(p, "approved" if approved is True else "denied")
    return True


def _approval_hooks(aid: str, decision: str) -> None:
    """Tell the UI and the phone that an approval is finished (blocking hooks: call off the loop)."""
    _emit("approval_done", aid, decision)
    hook = bus.services.approval_closed
    if hook is not None:
        try:
            hook(aid, decision)
        except Exception:
            log.exception("approval_closed hook failed")


async def _ask_approval(call: "_Call", canon: dict[str, Any], summary: str) -> str:
    """Build the request from the RAW name and args, show it, wait. Returns approved/denied/expired/paused."""
    cfg = config.load_config()
    expire_s = float(cfg.get("approvals", {}).get("expire_s", 300))
    loop = asyncio.get_running_loop()
    with _state_lock:
        if len(_pending) >= MAX_PENDING:
            return "denied"
        aid = secrets.token_hex(4)
        while aid in _pending:
            aid = secrets.token_hex(4)
        expires_at = _now() + expire_s
        req = {"id": aid, "tool": call.name, "args": json.loads(json.dumps(call.raw_args, default=str)),
               "summary": summary, "source": call.ctx.source, "expires_at": expires_at}
        fut: asyncio.Future = loop.create_future()
        p = _Pending(aid, req, fut, loop, expires_at, canon)
        _pending[aid] = p
    call.shown = summary
    _emit("ask_approval", req)
    _emit("state_changed", "needs_approval")
    try:
        away = False
        try:
            away = bool(bus.user_is_away(float(cfg.get("away_minutes", 10))))
        except Exception:
            log.debug("presence check failed", exc_info=True)
        hook = bus.services.send_approval_to_phone
        if hook is not None and (call.ctx.is_remote or away):
            try:
                await asyncio.to_thread(hook, dict(req))
            except Exception:
                log.exception("send_approval_to_phone failed")
        done, _ = await asyncio.wait({fut}, timeout=expire_s)
        if done:
            decision = fut.result()
        else:                                   # timed out: expire it unless a resolver just took it
            with _state_lock:
                still_there = _pending.pop(aid, None) is not None
            decision = "expired" if still_there else await fut
    except asyncio.CancelledError:
        with _state_lock:
            _pending.pop(aid, None)
        fut.cancel()
        await asyncio.to_thread(_approval_hooks, aid, "denied")
        _audit({"source": call.ctx.source, "sender_id": call.ctx.sender_id, "tool": call.name,
                "args": call.raw_args, "tier": "confirm", "shown_to_user": summary, "decision": "denied",
                "result_summary": "task cancelled while waiting for approval", "tainted": call.ctx.tainted})
        raise
    finally:
        with _state_lock:
            _pending.pop(aid, None)
    await asyncio.to_thread(_approval_hooks, aid, "denied" if decision == "paused" else decision)
    _emit("state_changed", "working")
    return decision


# ------------------------------------------------------------------ rate limits

def _limits() -> dict:
    out = dict(_DEFAULT_LIMITS)
    try:
        out.update({k: v for k, v in (config.load_config().get("rate_limits") or {}).items() if k in out})
    except Exception:
        log.exception("could not read rate_limits")
    return out


def _bulk_len(spec: ToolSpec, args: dict) -> int:
    if spec.bulk_arg and isinstance(args.get(spec.bulk_arg), list):
        return len(args[spec.bulk_arg])
    return 0


def _rate_exceeded(spec: ToolSpec, args: dict, ctx: TaskContext, *, record: bool) -> Optional[str]:
    """Name of the exceeded limit, else None. With record=True a passing call is counted atomically."""
    lim = _limits()
    # a file, screenshot or file link leaves the PC for the phone. Only the phone group's tools: opening a web
    # page is outbound and data-revealing too, but it must not use up (and then pause on) the phone's budget.
    sends = bool(spec.outbound and spec.data_revealing and spec.group == "phone")
    with _state_lock:
        if sends:
            now = _now()
            while _phone_sends and _phone_sends[0] <= now - 3600:
                _phone_sends.popleft()
            if len(_phone_sends) >= int(lim["files_to_phone_per_hour"]):
                return "files_to_phone_per_hour"
        n = 0
        used = 0
        if spec.mutates_files:
            n = max(1, _bulk_len(spec, args))
            used = int(ctx.counters.get("file_moves", 0))
            if used + n > int(lim["file_moves_per_task"]):
                return "file_moves_per_task"
        if record:
            if sends:
                _phone_sends.append(_now())
            if spec.mutates_files:
                ctx.counters["file_moves"] = used + n
    return None


# ------------------------------------------------------------------ execute

@dataclass
class _Call:
    name: str
    raw_args: Any
    ctx: TaskContext
    tier: str = "unknown"
    shown: str = ""


def _result_refusal(decision: str, message: str, error: Optional[str] = None, local: Any = None) -> ToolResult:
    return ToolResult(ok=False, cloud_view=message, local_view=local, decision=decision, error=error or message)


def _finish(call: "_Call", decision: str, summary: str, result: ToolResult) -> ToolResult:
    """One audit line per call, then hand the result back."""
    line = _audit({
        "source": getattr(call.ctx, "source", ""), "sender_id": getattr(call.ctx, "sender_id", None),
        "tool": call.name, "args": call.raw_args, "tier": call.tier, "shown_to_user": call.shown,
        "decision": decision, "result_summary": summary, "tainted": getattr(call.ctx, "tainted", False),
    })
    if line is None:
        log.error("AUDIT LINE LOST for %s (%s)", call.name, decision)
    return result


def private_refusal(spec: ToolSpec) -> Optional[str]:
    """Why a private task may not use this tool, or None. Group names come from the tool registrations."""
    if spec.group in PRIVATE_BLOCKED_GROUPS:
        return f"group {spec.group} (web) is closed to private tasks"
    if spec.outbound and not (PRIVATE_ALLOW_PRIVATE_OUTBOUND and spec.private):
        return "tools that send data out of the PC are closed to private tasks"
    return None


def audit_refusal(name: Any, args: Any, ctx: TaskContext, reason: str) -> None:
    """One audit line for a call that was stopped BEFORE safety.execute (the brain's "not offered" check),
    so a refused attempt is as visible as any other. Never raises."""
    try:
        call = _Call(name=name if isinstance(name, str) else repr(name)[:80], raw_args=args if args is not None else {},
                     ctx=ctx)
        spec = tools.get(call.name) if _TOOL_NAME.fullmatch(call.name) else None
        call.tier = str(getattr(spec.tier, "value", spec.tier)) if spec is not None else "unknown"
        _finish(call, "refused", str(reason)[:200], _result_refusal("refused", "Refused."))
    except Exception:
        log.exception("could not audit a refused call")


def _clip(s: Any, n: int = 2000) -> str:
    s = s if isinstance(s, str) else str(s)
    return s if len(s) <= n else s[:n] + "..."


def _run_in_worker(spec: ToolSpec, call_args: dict) -> Any:
    _tls.in_tool = True
    try:
        return spec.fn(**call_args)
    finally:
        _tls.in_tool = False


async def _run(call: "_Call", spec: ToolSpec, call_args: dict, approved_via: str = "") -> ToolResult:
    if spec.taints:
        call.ctx.tainted = True            # set BEFORE running: even a cancelled read counts
    src_token = bus.tool_source.set(call.ctx.source)    # to_thread copies the context, so the tool can tell where the task came from
    try:
        res = await asyncio.wait_for(asyncio.to_thread(_run_in_worker, spec, call_args), timeout=TOOL_TIMEOUT_S)
        if not isinstance(res, ToolResult):
            raise TypeError("tool returned no ToolResult")
        out = ToolResult(ok=bool(res.ok), cloud_view=_clip(res.cloud_view), local_view=res.local_view,
                         decision="ran", error=res.error, files=list(res.files or []))
        verdict = ("OK: " if out.ok else "FAILED: ") + out.cloud_view
        decision = "ran"
    except asyncio.TimeoutError:
        out = ToolResult(False, f"{call.name} timed out.", decision="error", error="timeout")
        verdict, decision = "ERROR: timed out", "error"
    except asyncio.CancelledError:
        # /stop or the hotkey cancelled the task. The worker thread cannot be killed and may still finish,
        # so say so in the audit log instead of leaving a gap.
        _finish(call, "paused" if is_paused() else "error",
                "task cancelled while the tool was running (its thread may still finish)",
                _result_refusal("error", "cancelled"))
        raise
    except Exception as e:                 # never leak a traceback to the model
        log.exception("tool %s failed", call.name)
        etype = type(e).__name__
        out = ToolResult(False, f"{call.name} failed ({etype}).", local_view=f"{call.name} failed: {etype}: {str(e)[:300]}",
                         decision="error", error=etype)
        verdict, decision = f"ERROR: {etype}", "error"
    finally:
        bus.tool_source.reset(src_token)
    prefix = f"approved via {approved_via}; " if approved_via else ""
    return _finish(call, decision, prefix + verdict, out)


async def execute(name: str, args: dict, ctx: TaskContext) -> ToolResult:
    """The ONLY way any tool runs. Decides the tier, asks approval, runs, audits."""
    call = _Call(name=name if isinstance(name, str) else repr(name)[:80], raw_args=args, ctx=ctx)
    if not isinstance(ctx, TaskContext):
        return _finish(call, "refused", "no task context", _result_refusal("refused", "Refused: no task context."))
    try:
        return await _decide_and_run(call)
    except asyncio.CancelledError:
        raise
    except Exception as e:                 # fail closed: an internal error never runs the tool
        log.exception("safety gate error")
        return _finish(call, "error", f"internal safety error ({type(e).__name__}); nothing ran",
                       _result_refusal("error", "Internal safety error; nothing was run."))


async def _decide_and_run(call: "_Call") -> ToolResult:
    ctx = call.ctx
    name = call.name

    # 1. PAUSED
    if is_paused():
        return _finish(call, "paused", "bot is paused", _result_refusal("paused", "I'm paused. Resume from the PC."))

    # 2. who is asking
    if ctx.source not in bus.SOURCES:
        return _finish(call, "refused", "unknown task source",
                       _result_refusal("refused", "Refused: unknown task source."))
    if ctx.is_remote:
        owner = config.owner_id()
        if owner <= 0 or ctx.sender_id is None or ctx.sender_id != owner:
            return _finish(call, "refused", "remote sender is not the owner",
                           _result_refusal("refused", "Refused: unknown sender."))

    # 3. registered, and not on the never list
    spec = tools.get(name) if _TOOL_NAME.fullmatch(name) else None
    if spec is None:
        return _finish(call, "refused", "tool is not registered",
                       _result_refusal("refused", "Refused: there is no such tool."))
    if name in _NEVER_TOOLS or _NEVER_PATTERN.search(name):
        call.tier = "blocked"
        return _finish(call, "refused", "tool name is on the never-run list",
                       _result_refusal("refused", "Refused: that action is blocked."))
    try:
        base = Tier(spec.tier)
    except ValueError:
        return _finish(call, "refused", "tool has an invalid tier",
                       _result_refusal("refused", "Refused: that action is blocked."))
    call.tier = base.value

    # 3b. hard capability limits. The model may only use what it was offered this turn (the brain sets
    # ctx.allowed_tools; the rule fast path leaves it None), and a private task never reaches the web.
    allowed = ctx.allowed_tools
    if allowed is not None and not (isinstance(allowed, (set, frozenset, tuple, list)) and name in allowed):
        return _finish(call, "refused", "tool was not offered for this request",
                       _result_refusal("refused", "Refused: that tool is not available for this request."))
    if ctx.private:
        why = private_refusal(spec)
        if why:
            return _finish(call, "refused", f"private task: {why}",
                           _result_refusal("refused", "Refused: a private task can't use that tool."))

    # 4. arguments match the schema exactly
    try:
        clean = _validate_args(spec, call.raw_args)
    except _Refused as e:
        return _finish(call, "refused", f"bad arguments: {e}", _result_refusal("refused", f"Refused: bad arguments ({e})."))

    # 5. paths: canonical and inside the allow-list ("folder": "" on an optional folder means "not given")
    clean = _drop_blank_optional_paths(spec, clean)
    try:
        canon = _canonicalise_args(spec, clean)
    except _Refused as e:
        return _finish(call, "refused", f"path refused: {e}", _result_refusal("refused", f"Refused: {e}."))
    call_args = dict(clean)
    for k, v in canon.items():
        call_args[k] = [str(p) for p in v] if isinstance(v, list) else str(v)

    # 6. base tier and modifiers
    if base == Tier.BLOCKED:
        return _finish(call, "refused", "blocked tier", _result_refusal("refused", "Refused: that action is blocked."))
    need_confirm = base == Tier.CONFIRM
    reasons: list[str] = []
    bulk_n = _bulk_len(spec, call_args)
    over_bulk = bool(spec.bulk_arg) and bulk_n > int(_limits()["bulk_threshold"])
    if ctx.is_remote:
        if base == Tier.SAFE and spec.data_revealing:
            need_confirm = True
            reasons.append("remote+data-revealing")
        if base == Tier.CONFIRM and spec.remote_blocked:
            call.tier = "blocked"
            return _finish(call, "refused", "confirm-tier action blocked from the phone",
                           _result_refusal("refused", "Refused: that can only be done from the PC."))
        if over_bulk and spec.mutates_files:
            call.tier = "blocked"
            return _finish(call, "refused", f"bulk file operation ({bulk_n} items) blocked from the phone",
                           _result_refusal("refused", "Refused: bulk file changes can only be done from the PC."))
        # A loop of single-file calls is a bulk operation too: only a few file changes per phone task, each
        # one individually approved. Refused up front (no approval card, no pause) once the task is over.
        if spec.mutates_files:
            cap = int(_limits()["remote_file_ops_per_task"])
            done = int(ctx.counters.get("file_moves", 0))
            if done + max(1, bulk_n) > cap:
                call.tier = "blocked"
                return _finish(call, "refused",
                               f"remote file changes per task limit ({cap}) reached: {done} done, {max(1, bulk_n)} requested",
                               _result_refusal("refused", "Refused: bulk file changes can only be done from the PC."))
    if ctx.tainted and (spec.outbound or spec.mutates_files):
        need_confirm = True
        reasons.append("tainted+outbound/mutating")
    elif ctx.tainted and spec.mutates_data:
        # a poisoned page or mail must not silently cancel alarms, tick off to-dos or plant events and notes
        need_confirm = True
        reasons.append("tainted+mutates_data")
    if over_bulk:
        need_confirm = True
        reasons.append(f"bulk({bulk_n})")
    if need_confirm:
        call.tier = "confirm"

    # 7. audit must be writable (fail closed), and rate limits (checked again when it runs)
    if not audit.healthy():
        log.error("audit log is not writable; refusing to run %s", name)
        return _result_refusal("refused", "Refused: the audit log is unavailable, so nothing can run.")
    over = _rate_exceeded(spec, call_args, ctx, record=False)
    if over:
        return await _trip(call, over)

    # 8. approval or run
    if not need_confirm:
        over = _rate_exceeded(spec, call_args, ctx, record=True)
        if over:
            return await _trip(call, over)
        return await _run(call, spec, call_args)

    limit = OUTBOUND_SHOW_CHARS if spec.outbound else SHOW_CHARS
    if spec.outbound:
        long_arg = _too_long_to_show(call.raw_args, canon, limit)
        if long_arg:
            return _finish(call, "refused", f"{long_arg} is longer than an approval card can show ({limit} chars)",
                           _result_refusal("refused", f"Refused: {long_arg} is too long to show you in full for "
                                                      f"approval (over {limit} characters). Make it shorter."))
    summary = _summary(name, call.raw_args, canon, limit)
    decision = await _ask_approval(call, canon, summary)
    why = ",".join(reasons)
    if decision == "denied":
        return _finish(call, "denied", f"denied by user [{why}]", _result_refusal("denied", "Denied. I didn't do it."))
    if decision == "expired":
        return _finish(call, "expired", f"approval expired [{why}]",
                       _result_refusal("expired", "That approval expired, so I didn't do it."))
    if decision == "paused" or is_paused():
        return _finish(call, "paused", "paused while waiting for approval",
                       _result_refusal("paused", "I'm paused. Resume from the PC."))
    if decision != "approved":
        return _finish(call, "denied", f"unexpected approval outcome {decision!r}",
                       _result_refusal("denied", "Denied. I didn't do it."))

    # 9. re-check everything now that approval came back
    try:
        again = _canonicalise_args(spec, clean)
    except _Refused as e:
        return _finish(call, "refused", f"path refused after approval: {e}", _result_refusal("refused", f"Refused: {e}."))
    if again != canon:
        return _finish(call, "refused", "path changed between approval and execution",
                       _result_refusal("refused", "Refused: the path changed after you approved it."))
    if not audit.healthy():
        return _result_refusal("refused", "Refused: the audit log is unavailable, so nothing can run.")
    over = _rate_exceeded(spec, call_args, ctx, record=True)
    if over:
        return await _trip(call, over)
    return await _run(call, spec, call_args, approved_via="user" + (f" [{why}]" if why else ""))


async def _trip(call: "_Call", limit: str) -> ToolResult:
    """A rate limit was exceeded: pause everything and tell the owner (never silently continue)."""
    set_paused(True, f"rate limit exceeded: {limit}")
    text = f"Rate limit hit ({limit.replace('_', ' ')}). I paused myself. Resume from the PC."
    try:
        await asyncio.to_thread(bus.notify, text, "Zynx paused", phone="always")
    except Exception:
        log.exception("notify failed")
    _emit("state_changed", "sleeping")
    return _finish(call, "paused", f"rate limit exceeded: {limit}", _result_refusal("paused", text))
