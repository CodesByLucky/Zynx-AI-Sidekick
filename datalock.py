"""One writer for data/ (review H4, roadmap N2).

    datalock.acquire(name="zynx") -> LockHandle   take the lock or raise DataLockError("Zynx is running; ...")
    datalock.release()                            give it up (the OS also does it when the process dies)
    datalock.acquire_or_exit(name)                for entry points: print + log the message, exit code 3

Every process that opens data/ for writing (the GUI, `main.py --headless`, scripts/live_feature_check.py) takes this
lock first. Two processes sharing data/audit.jsonl break the hash chain, and a second scheduler on jobs.sqlite fires
every reminder twice.

The lock is an exclusive, non-blocking byte lock (msvcrt.locking, i.e. LockFile) on byte 0 of
<config.DATA_DIR>/.zynx.lock. Windows drops it the moment the owning process ends, however it ends (crash, kill,
power loss of the session), so a stale lock file never blocks a start. The owner's pid and name are written
after that byte; a second process reads them for its message. The directory is resolved at call time, so a test with
a temporary DATA_DIR gets its own lock.
"""
from __future__ import annotations

import atexit
import errno
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Optional

try:
    import msvcrt
except ImportError:                                   # not Windows: the same contract through flock (tests, CI)
    msvcrt = None                                     # type: ignore[assignment]

log = logging.getLogger("zynx.datalock")

LOCK_NAME = ".zynx.lock"
BUSY_MESSAGE = "Zynx is running; stop it first"
EXIT_CODE = 3                                         # what an entry point exits with when the lock is taken
_LOCK_BYTE = b"L"                                     # byte 0 is the locked byte; the owner text starts at offset 1
_BUSY_ERRNOS = {errno.EACCES, errno.EAGAIN, errno.EBUSY, errno.EDEADLK}
_BUSY_WINERRORS = {32, 33}                            # ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION


class DataLockError(RuntimeError):
    """Another process holds the data lock. `pid` / `owner` say who, when the lock file could be read."""

    def __init__(self, pid: Optional[int] = None, owner: str = "") -> None:
        super().__init__(BUSY_MESSAGE + (f" (pid {pid})" if pid else ""))
        self.pid = pid
        self.owner = owner


def lock_path() -> Path:
    """<DATA_DIR>/.zynx.lock for the DATA_DIR in force right now."""
    import config

    return Path(config.DATA_DIR) / LOCK_NAME


def _lock_byte(fd: int) -> None:
    os.lseek(fd, 0, os.SEEK_SET)
    if msvcrt is not None:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)        # raises OSError when another handle holds the byte
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_byte(fd: int) -> None:
    os.lseek(fd, 0, os.SEEK_SET)
    if msvcrt is not None:
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


def _is_busy(exc: OSError) -> bool:
    return exc.errno in _BUSY_ERRNOS or getattr(exc, "winerror", None) in _BUSY_WINERRORS


def read_owner(path: Optional[Path] = None) -> tuple[Optional[int], str]:
    """(pid, name) written by the process that holds the lock, or (None, "") when unreadable."""
    try:
        with open(path or lock_path(), "rb") as f:
            f.seek(1)
            text = f.read(200).decode("utf-8", "replace").split()
    except OSError:
        return None, ""
    if not text or not text[0].isdigit():
        return None, ""
    return int(text[0]), " ".join(text[1:])


class LockHandle:
    """A held data lock. `release()` is idempotent; it is also a context manager."""

    def __init__(self, path: Path, fd: int, name: str) -> None:
        self.path = path
        self.name = name
        self.pid = os.getpid()
        self._fd: Optional[int] = fd

    @property
    def held(self) -> bool:
        return self._fd is not None

    def release(self) -> None:
        with _mutex:
            fd, self._fd = self._fd, None
            if fd is None:
                return
            for key in [k for k, v in _held.items() if v is self]:
                del _held[key]
            try:
                _unlock_byte(fd)
            except OSError:
                pass                                   # closing the handle drops the lock anyway
            try:
                os.close(fd)
            except OSError:
                pass
        log.info("data lock released (%s)", self.name)

    def __enter__(self) -> "LockHandle":
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()

    def __repr__(self) -> str:
        return f"<LockHandle {self.path} pid={self.pid} {'held' if self.held else 'released'}>"


_mutex = threading.RLock()
_held: dict[str, LockHandle] = {}                      # normalised lock path -> handle (one per DATA_DIR in this process)
_atexit_registered = False


def acquire(name: str = "zynx") -> LockHandle:
    """Take the data lock for the current DATA_DIR. Idempotent in one process: a second call returns the same handle.

    Raises DataLockError (message "Zynx is running; stop it first") when another process holds it. Any other
    problem (a data directory that cannot be written) raises the OSError as it is."""
    global _atexit_registered
    path = lock_path()
    key = os.path.normcase(str(path.resolve()))
    with _mutex:
        held = _held.get(key)
        if held is not None and held.held:
            return held
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)  # not inheritable (PEP 446)
        try:
            _lock_byte(fd)
        except OSError as exc:
            os.close(fd)
            if not _is_busy(exc):
                raise
            pid, owner = read_owner(path)
            raise DataLockError(pid, owner) from None
        try:
            info = _LOCK_BYTE + f" {os.getpid()} {name}\n".encode("utf-8")
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, info)
            os.ftruncate(fd, len(info))               # an older owner's longer text must not linger
        except OSError:
            log.debug("could not write the owner into %s", path, exc_info=True)   # the lock itself is held; fine
        handle = LockHandle(path, fd, name)
        _held[key] = handle
        if not _atexit_registered:
            atexit.register(release)
            _atexit_registered = True
        log.info("data lock taken (%s, pid %d): %s", name, os.getpid(), path)
        return handle


def release() -> None:
    """Release every lock this process holds (normally just one)."""
    with _mutex:
        handles = list(_held.values())
    for h in handles:
        h.release()


def acquire_or_exit(name: str = "zynx") -> LockHandle:
    """For entry points: the handle, or tell the user why and `sys.exit(EXIT_CODE)`.

    Once logging is set up the reason goes to the log (the file under pythonw, the console in a terminal); before
    that it goes to stderr, so it is shown exactly once either way."""
    try:
        return acquire(name)
    except DataLockError as exc:
        if logging.getLogger().handlers:
            log.warning("%s: %s", name, exc)
        elif sys.stderr is not None:                   # pythonw has no stderr
            print(f"{exc}.", file=sys.stderr)
        raise SystemExit(EXIT_CODE) from None
