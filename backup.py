"""Nightly backup of the data that cannot be rebuilt (roadmap N9, review M11).

One timestamped zip in ``%LOCALAPPDATA%\\Zynx\\backups`` (outside every allowed folder, so no tool can read it),
the newest 14 kept. It holds:

  * ``zynx.db`` and ``jobs.sqlite``, each copied with SQLite's online backup API into memory (never a raw
    file copy of a live database, and no plaintext copy ever touches the disk),
  * ``notes/``, ``contacts.json``, ``memory.md``,
  * ``audit.jsonl`` + ``audit.head`` read together under the audit lock, so the pair is consistent,
  * ``index_aliases.json``: the learned ``aliases`` table of ``index.db`` (the rest of the file index can be
    rebuilt), only when ``index.db`` exists,
  * ``MANIFEST.json``: names and counts only.

Never included: secrets (they live in the Windows keyring, not on disk), ``browser_profile`` (cookies),
``models``, ``tmp``, ``logs``. Missing files are skipped silently. Nothing here logs file contents or sends
anything anywhere.

``restore`` unpacks a backup into an EMPTY scratch folder (never the live ``data`` folder), checks the audit
chain and both databases there, and leaves putting files back to the owner (see scripts/restore_backup.py).
"""
from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Optional

import config
import health

log = logging.getLogger("zynx.backup")

KEEP = 14                               # newest zips kept
JOB_ID = "nightly_backup"               # fixed id: registering again replaces the job instead of adding one
JOB_REF = "backup:scheduled_backup"     # import path stored in jobs.sqlite, like scheduler:fire_reminder
JOB_HOUR, JOB_MINUTE = 3, 0
NIGHTLY_MIN_AGE_H = 20                  # the 03:00 job skips if a catch-up backup ran in the last 20 hours

NAME_RE = re.compile(r"zynx-backup-(\d{8}-\d{6})(?:-(\d+))?\.zip")      # the only files this module ever deletes
PART_RE = re.compile(r"zynx-backup-\d{8}-\d{6}(?:-\d+)?\.zip\.part")
DB_FILES = (config.DB_NAME, "jobs.sqlite")
PLAIN_FILES = ("contacts.json", "memory.md")
AUDIT_FILES = ("audit.jsonl", "audit.head")
ALIASES_FILE = "index_aliases.json"
MANIFEST = "MANIFEST.json"
NOTES_DIR = "notes"
RESTORE_NAMES = frozenset(DB_FILES + PLAIN_FILES + AUDIT_FILES + (ALIASES_FILE, MANIFEST))

MAX_NOTE_BYTES = 100 * 1024 * 1024      # one note file bigger than this is skipped (and listed as a problem)
MAX_RESTORE_BYTES = 2 * 1024 ** 3       # refuse a "backup" that would unpack to more than this (zip bomb)

_run_lock = threading.Lock()


class BackupError(RuntimeError):
    """A backup or restore that cannot continue. The message never contains file contents."""


# ------------------------------------------------------------------ paths

def default_dest() -> Path:
    """``%LOCALAPPDATA%\\Zynx\\backups``, resolved from the environment at call time (tests set it)."""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "Zynx" / "backups"


def _is_inside(path: Path, folder: Path) -> bool:
    try:
        path.relative_to(folder)
        return True
    except ValueError:
        return False


def _warn_if_tool_readable(dest: Path) -> None:
    """The backup folder must stay outside allowed_folders: that is what keeps every tool away from the zips."""
    try:
        real = dest.resolve()
        for folder in config.allowed_folders():
            if _is_inside(real, folder):
                log.warning("backup folder %s is inside an allowed folder; tools could read the zips", dest)
                return
    except Exception:
        pass


def list_backups(dest_dir: Optional[Path] = None) -> list[Path]:
    """Our backup zips in ``dest_dir``, newest first. Only names that match our own pattern count."""
    dest = Path(dest_dir) if dest_dir else default_dest()
    found: list[tuple[tuple[str, int], Path]] = []
    try:
        entries = list(dest.iterdir())
    except OSError:
        return []
    for p in entries:
        m = NAME_RE.fullmatch(p.name)
        if m and p.is_file() and not p.is_symlink():
            found.append(((m.group(1), int(m.group(2) or 0)), p))
    found.sort(key=lambda kv: kv[0], reverse=True)
    return [p for _, p in found]


def newest_backup(dest_dir: Optional[Path] = None) -> Optional[Path]:
    items = list_backups(dest_dir)
    return items[0] if items else None


def _prune(dest: Path, keep: int = KEEP) -> int:
    """Delete our own old zips beyond ``keep`` (and stale half-written ones). Nothing else is ever touched."""
    removed = 0
    for p in list_backups(dest)[keep:]:
        if p.parent.resolve() != dest.resolve():
            continue
        try:
            p.unlink()
            removed += 1
        except OSError as e:
            log.warning("could not remove old backup %s (%s)", p.name, type(e).__name__)
    try:
        for p in dest.iterdir():
            if PART_RE.fullmatch(p.name) and p.is_file() and time.time() - p.stat().st_mtime > 3600:
                p.unlink()
    except OSError:
        pass
    return removed


# ------------------------------------------------------------------ what goes into the zip

def _sqlite_snapshot(path: Path) -> Optional[bytes]:
    """A consistent copy of a live SQLite file via the online backup API, as bytes (None if the file is absent)."""
    if not path.is_file():
        return None
    src = dst = None
    try:
        src = sqlite3.connect(str(path), timeout=10)
        dst = sqlite3.connect(":memory:")
        src.backup(dst)
        return dst.serialize()
    finally:
        for con in (dst, src):
            if con is not None:
                try:
                    con.close()
                except sqlite3.Error:
                    pass


def _read_audit_pair(data: Path) -> tuple[Optional[bytes], Optional[bytes]]:
    """audit.jsonl and audit.head as one consistent pair.

    ``audit.append`` writes the line and the head while holding its lock, so holding the same lock here means
    we never see a half-written line or a head that is ahead of the log. A partial last line (a crash) is cut.
    """
    import audit

    lock = getattr(audit, "_lock", None)

    def read() -> tuple[Optional[bytes], Optional[bytes]]:
        out: list[Optional[bytes]] = []
        for name in AUDIT_FILES:
            p = data / name
            try:
                out.append(p.read_bytes() if p.is_file() else None)
            except OSError:
                out.append(None)
        return out[0], out[1]

    if lock is not None:
        with lock:
            log_bytes, head_bytes = read()
    else:
        log_bytes, head_bytes = read()
    if log_bytes and not log_bytes.endswith(b"\n"):
        log_bytes = log_bytes[: log_bytes.rfind(b"\n") + 1]
    return log_bytes, head_bytes


def _aliases_json(index_db: Path) -> Optional[bytes]:
    """The learned aliases of the file index as JSON; None if index.db or its aliases table does not exist."""
    if not index_db.is_file():
        return None
    con = None
    try:
        con = sqlite3.connect(f"{index_db.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
        cur = con.execute("SELECT phrase, blob, picks, last_used FROM aliases")
        cols = [c[0] for c in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    except sqlite3.Error as e:
        log.debug("index.db aliases not exported (%s)", type(e).__name__)      # no table yet, or locked: skip
        return None
    finally:
        if con is not None:
            con.close()
    return json.dumps({"table": "aliases", "rows": rows}, ensure_ascii=False).encode("utf-8")


def _add_notes(zf: zipfile.ZipFile, notes: Path, included: list[str], problems: list[str]) -> int:
    count = 0
    if not notes.is_dir():
        return 0
    for p in sorted(notes.rglob("*")):
        try:
            if p.is_symlink() or not p.is_file():
                continue
            if p.stat().st_size > MAX_NOTE_BYTES:
                problems.append(f"{p.name}: too large, skipped")
                continue
            arc = PurePosixPath(NOTES_DIR, *p.relative_to(notes).parts).as_posix()
            zf.write(p, arc)
            count += 1
        except OSError as e:
            problems.append(f"{p.name}: {type(e).__name__}")        # a note changing under us: report, carry on
    if count:
        included.append(f"{NOTES_DIR}/ ({count} files)")
    return count


def _unique_target(dest: Path, now: datetime) -> Path:
    stamp = now.strftime("%Y%m%d-%H%M%S")
    n = 0
    while True:
        name = f"zynx-backup-{stamp}.zip" if n == 0 else f"zynx-backup-{stamp}-{n}.zip"
        target = dest / name
        if not target.exists() and not target.with_name(name + ".part").exists():
            return target
        n += 1


def run_backup(dest_dir: Optional[Path] = None, *, data_dir: Optional[Path] = None) -> Path:
    """Write one backup zip and return its path. Quick (small files), low CPU, safe to call from any thread.

    ``dest_dir`` defaults to ``%LOCALAPPDATA%\\Zynx\\backups``; ``data_dir`` to ``config.DATA_DIR`` (tests pass
    temporary folders for both). A file that cannot be read is listed in the manifest, reported to the health
    registry as a failure of ``backup``, and the rest is still backed up.
    """
    with _run_lock:
        data = Path(data_dir) if data_dir is not None else Path(config.DATA_DIR)
        dest = Path(dest_dir) if dest_dir is not None else default_dest()
        dest.mkdir(parents=True, exist_ok=True)
        _warn_if_tool_readable(dest)
        started = time.monotonic()
        final = _unique_target(dest, datetime.now())
        part = final.with_name(final.name + ".part")
        included: list[str] = []
        problems: list[str] = []
        try:
            with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                for name in DB_FILES:
                    try:
                        blob = _sqlite_snapshot(data / name)
                    except sqlite3.Error as e:
                        problems.append(f"{name}: {type(e).__name__}")
                        continue
                    if blob is not None:
                        zf.writestr(name, blob)
                        included.append(name)
                for name in PLAIN_FILES:
                    p = data / name
                    try:
                        if p.is_file():
                            zf.write(p, name)
                            included.append(name)
                    except OSError as e:
                        problems.append(f"{name}: {type(e).__name__}")
                log_bytes, head_bytes = _read_audit_pair(data)
                for name, blob in zip(AUDIT_FILES, (log_bytes, head_bytes)):
                    if blob is not None:
                        zf.writestr(name, blob)
                        included.append(name)
                _add_notes(zf, data / NOTES_DIR, included, problems)
                aliases = _aliases_json(data / "index.db")
                if aliases is not None:
                    zf.writestr(ALIASES_FILE, aliases)
                    included.append(ALIASES_FILE)
                manifest = {
                    "app": "zynx", "format": 1, "created": datetime.now().isoformat(timespec="seconds"),
                    "included": included, "problems": problems,
                }
                zf.writestr(MANIFEST, json.dumps(manifest, indent=1))
            os.replace(part, final)
        except BaseException:
            try:
                part.unlink()
            except OSError:
                pass
            raise
        removed = _prune(dest)
        log.info("backup written: %s (%d entries, %.1f KB, %.1f s, %d old removed)",
                 final.name, len(included), final.stat().st_size / 1024, time.monotonic() - started, removed)
        if problems:
            health.report("backup", False, "; ".join(problems))
        else:
            health.report("backup", True)
        return final


def maybe_run(max_age_hours: float = 24, dest_dir: Optional[Path] = None, *,
              data_dir: Optional[Path] = None) -> Optional[Path]:
    """Back up only if the newest backup is older than ``max_age_hours`` (or there is none).

    Call it once shortly after start so a PC that was asleep at 03:00 still gets its backup. Returns the new
    zip's path, or None when it was not needed, another backup is running, or it failed (failures are logged
    and reported to ``health`` as ``backup``, never raised: a backup must not take the app down).
    """
    try:
        newest = newest_backup(dest_dir)
        if newest is not None and time.time() - newest.stat().st_mtime < max_age_hours * 3600:
            return None
        if _run_lock.locked():
            return None
        return run_backup(dest_dir, data_dir=data_dir)
    except Exception as e:
        log.warning("backup failed: %s", type(e).__name__)
        health.report("backup", False, f"backup failed: {type(e).__name__}")
        return None


def scheduled_backup() -> None:
    """The 03:00 job body. A module-level function, so jobs.sqlite stores it by import path and it survives
    restarts (same idea as ``scheduler.fire_reminder``)."""
    maybe_run(NIGHTLY_MIN_AGE_H)


def register(scheduler_module: Any = None) -> bool:
    """Add the daily 03:00 job through scheduler.py. Idempotent (fixed id, replace-existing). Never raises."""
    try:
        if scheduler_module is None:
            import scheduler as scheduler_module
        scheduler_module.schedule_daily(JOB_ID, JOB_REF, JOB_HOUR, JOB_MINUTE, name="Nightly backup")
        return True
    except Exception as e:
        log.warning("could not register the nightly backup job: %s", type(e).__name__)
        return False


# ------------------------------------------------------------------ verify + restore

def verify_audit_dir(data_dir: Path) -> tuple[bool, str]:
    """``audit.verify()`` for any folder: (True, 'ok') or (False, 'line N: why').

    Same rules as ``audit.verify`` and it reuses audit's own constants and hash function, so the two cannot
    drift apart silently (tests/test_backup.py cross-checks them). ``audit.verify`` itself always reads the
    live ``config.DATA_DIR`` and must not be pointed elsewhere while the app can still append to the log.
    """
    import audit

    folder = Path(data_dir)
    log_path, head_path = folder / "audit.jsonl", folder / "audit.head"
    if not log_path.exists():
        return True, "ok"
    raw_lines = log_path.read_bytes().split(b"\n")
    if raw_lines and raw_lines[-1] == b"":
        raw_lines.pop()
    prev = audit.GENESIS
    hashes: list[str] = []
    for i, raw in enumerate(raw_lines, start=1):
        if not raw.strip():
            return False, f"line {i}: blank line (a line was removed or the file was edited)"
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception:
            return False, f"line {i}: not valid JSON (edited or truncated)"
        if not isinstance(obj, dict) or set(obj) != set(audit.FIELDS):
            return False, f"line {i}: wrong set of fields (edited)"
        if obj["prev_hash"] != prev:
            return False, f"line {i}: prev_hash does not match the line before it (deleted or reordered)"
        body = {k: v for k, v in obj.items() if k != "hash"}
        if audit.compute_hash(prev, body) != obj["hash"]:
            return False, f"line {i}: hash mismatch (edited)"
        prev = obj["hash"]
        hashes.append(prev)
    if head_path.exists():
        try:
            anchor = json.loads(head_path.read_text(encoding="utf-8"))
            n, h = int(anchor["n"]), str(anchor["hash"])
        except Exception:
            return False, "audit.head is unreadable (edited)"
        if n > len(hashes):
            return False, f"line {len(hashes) + 1}: log is shorter than the anchor says ({n} lines): tail deleted"
        if n >= 1 and hashes[n - 1] != h:
            return False, f"line {n}: anchor hash does not match (line replaced)"
    return True, "ok"


def _quick_check(db: Path) -> str:
    """'ok' or a short reason, for a restored SQLite file (opened read-only)."""
    if not db.is_file():
        return "absent"
    con = None
    try:
        con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
        row = con.execute("PRAGMA quick_check").fetchone()
        return "ok" if row and row[0] == "ok" else "damaged"
    except sqlite3.Error as e:
        return f"unreadable ({type(e).__name__})"
    finally:
        if con is not None:
            con.close()


@dataclass
class RestoreResult:
    target: Path
    files: list[str] = field(default_factory=list)
    audit_ok: bool = True
    audit_message: str = "ok"
    db_checks: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.audit_ok and all(v in ("ok", "absent") for v in self.db_checks.values())


def _safe_member(name: str) -> str:
    """The normalised relative path of a zip entry, or BackupError. Only names we ourselves write are accepted."""
    norm = name.replace("\\", "/")
    parts = PurePosixPath(norm).parts
    if (not parts or norm.startswith("/") or ":" in norm or any(p in ("", ".", "..") for p in parts)):
        raise BackupError("the zip holds an unsafe path; not unpacking")
    rel = "/".join(parts)
    if rel in RESTORE_NAMES or (parts[0] == NOTES_DIR and len(parts) > 1):
        return rel
    raise BackupError("the zip holds an entry this app never writes; not unpacking")


def restore(zip_path: Path | str, target_dir: Path | str) -> RestoreResult:
    """Unpack a backup into ``target_dir`` and verify it there. Never touches the live data folder.

    Refuses when ``target_dir`` is the live ``data`` folder or inside it (or contains it), or exists and is not
    empty, so a restore can never overwrite anything. The zip is checked entry by entry before anything is
    written (no absolute paths, no "..", only names this module writes, a size cap). Afterwards the audit
    chain (same rules as scripts/verify_audit.py) and a quick_check of both databases run on the copy.
    """
    zp = Path(zip_path)
    if not zp.is_file():
        raise BackupError("backup zip not found")
    target = Path(target_dir).resolve()
    live = Path(config.DATA_DIR).resolve()
    if target == live or _is_inside(target, live) or _is_inside(live, target):
        raise BackupError("refusing to restore into (or around) the live data folder; pick a new empty folder")
    if target.exists():
        if not target.is_dir():
            raise BackupError("the target is not a folder")
        if any(target.iterdir()):
            raise BackupError("the target folder is not empty; pick a new empty folder")
    try:
        zf = zipfile.ZipFile(zp)
    except (zipfile.BadZipFile, OSError) as e:
        raise BackupError(f"not a readable zip ({type(e).__name__})") from None
    with zf:
        plan: list[tuple[zipfile.ZipInfo, str]] = []
        seen: set[str] = set()
        total = 0
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = _safe_member(info.filename)
            if rel in seen:
                raise BackupError("the zip lists the same file twice; not unpacking")
            seen.add(rel)
            total += info.file_size
            plan.append((info, rel))
        if total > MAX_RESTORE_BYTES:
            raise BackupError("the zip would unpack to an unreasonable size; not unpacking")
        target.mkdir(parents=True, exist_ok=True)
        result = RestoreResult(target=target)
        for info, rel in plan:
            out = (target / rel).resolve()
            if not _is_inside(out, target):
                raise BackupError("the zip holds an unsafe path; not unpacking")
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(out, "wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
            result.files.append(rel)
    result.audit_ok, result.audit_message = verify_audit_dir(target)
    for name in DB_FILES:
        result.db_checks[name] = _quick_check(target / name)
    log.info("restored %d files into a scratch folder; audit %s", len(result.files), "ok" if result.audit_ok else "BAD")
    return result
