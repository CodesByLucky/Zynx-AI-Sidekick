"""One-time download links for files too big for Telegram (PDF p.18 and p.24, weekend L4).

How a big file reaches the phone::

    share_link (Confirm tier, through safety.execute) -> fileserver.create_link(path) -> link sent by Telegram
    phone browser (same tailnet) -> https://<pc>.<tailnet>.ts.net/f/<token>/<name>
        -> tailscale serve (HTTPS, tailnet only, never funnel) -> this server on 127.0.0.1:<fileserver.port>

Deliberate deviation from the PDF: the stdlib ``http.server.ThreadingHTTPServer`` instead of FastAPI. No new
dependency, nothing is loaded or bound until the first link, near-zero idle RAM, and the whole surface is two
methods on one URL shape, so a framework would add weight and attack surface for nothing.

Rules (docs/CONTRACTS.md, Phase 4, and the PDF p.27 "outbound-only networking" guardrail):
  * Binds 127.0.0.1 only. There is no setting for the host, so it can never listen on 0.0.0.0, the Wi-Fi or
    the LAN; Tailscale reaches it through ``tailscale serve``. Started lazily by the first link, stopped as
    soon as no link is live and no transfer is running. ``shutdown()`` is for main (safe if never started).
  * Only GET and HEAD of ``/f/<token>/<file name>``. Everything else is a bare 404: no listing, no error
    page, no ``Server`` banner, no detail.
  * Streams in CHUNK-sized reads (a 500 MB file is never read into memory) and serves single byte ranges
    (206) so an interrupted download on a flaky phone connection resumes instead of starting over.
  * Tokens are ``secrets.token_urlsafe(32)`` (256 bits). Only a SHA-256 of a token is kept, every lookup
    compares against every live link with ``hmac.compare_digest``, and a token never appears in the audit
    log, the app log or a repr.
  * At download time the file is checked again: same canonical path (no symlink/junction swap), still in a
    share folder, same size, modified time and file identity as when the link was made. Otherwise refused,
    and the link dies.
  * One audit line per request outcome: downloaded / partial / expired / refused.

Single use, precisely (it has to work with resumable and parallel Range downloads):
  * A link accepts NEW requests until EITHER every byte of the file has been delivered at least once (the
    union of the byte ranges written to the connection covers the whole file) OR it expires
    (``fileserver.link_minutes`` after it was made), whichever comes first. Then it is dead for good.
  * So a dropped download may resume (``Range: bytes=N-``) and a download manager may fetch slices in
    parallel, but once the whole file has gone out nobody can fetch it again. A link-preview fetcher or a
    browser that reads only the first bytes does not use the link up.
  * HEAD requests and refused requests deliver nothing and never use a link up.
  * A transfer that STARTED while the link was live may finish after expiry (500 MB over mobile data can
    take longer than 10 minutes); new requests and resumes after expiry are refused. A transfer is cut after
    MAX_TRANSFER_S regardless, and ``shutdown()`` cuts every transfer.
  * Bytes count as delivered once written to the socket. If the very last bytes are then lost in flight,
    the phone's retry is refused and the user makes a new link: the price of never letting a fully
    delivered link be replayed.
"""
from __future__ import annotations

import email.utils
import errno
import hashlib
import hmac
import logging
import math
import os
import re
import secrets
import socket
import socketserver
import stat
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, BinaryIO, Optional
from urllib.parse import quote, unquote

import audit
import config

log = logging.getLogger("zynx.fileserver")

HOST = "127.0.0.1"                 # the only address this server ever binds (PDF p.27)
DEFAULT_PORT = 8765
CHUNK = 256 * 1024                 # bytes per read/send: memory per transfer stays at about this size
TOKEN_BYTES = 32                   # secrets.token_urlsafe(32) -> 43 URL-safe characters, 256 bits
MAX_CONNECTIONS = 16               # concurrent connections; more are closed at once
SOCKET_TIMEOUT_S = 30.0            # per socket operation: a stalled phone does not hold a thread forever
MAX_TRANSFER_S = 2 * 3600.0        # hard cap on one response
POLL_S = 0.25                      # serve_forever poll interval (only while a link is live)
DEAD_KEEP = 64                     # recently dead links remembered, to log "expired" vs "unknown"

_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{32,128}")
_RANGE_RE = re.compile(r"bytes=(\d{0,19})-(\d{0,19})", re.IGNORECASE)
_COMMON_HEADERS = (
    ("Cache-Control", "no-store"),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("Content-Security-Policy", "default-src 'none'; sandbox"),
    ("X-Robots-Tag", "noindex, nofollow"),
    ("Connection", "close"),
)


class LinkError(Exception):
    """A user-facing reason why no link was made. Never contains a token."""


class _Refuse(Exception):
    """A download is refused. The message goes to the audit line only (never the client, never the token)."""


class _Unsatisfiable(Exception):
    """A Range header that asks for bytes the file does not have (416)."""


def _now() -> float:
    """Wall clock for link expiry. Tests replace it with a fake clock."""
    return time.time()


def _open_for_read(path: Path) -> BinaryIO:
    """Open a file for streaming. Unbuffered, so every read() is one bounded OS read. Tests wrap it."""
    return open(path, "rb", buffering=0)


# ------------------------------------------------------------------ link records

@dataclass(frozen=True)
class NewLink:
    """What create_link hands back. ``url_path`` holds the secret token and is kept out of repr()."""

    url_path: str = field(repr=False)   # "/f/<token>/<quoted file name>": append to fileserver.public_url
    name: str
    size: int
    minutes: float
    expires_at: float
    link_id: str                        # short and NOT secret: for logs and audit lines


@dataclass(eq=False)
class _Link:
    link_id: str
    token_hash: bytes = field(repr=False)
    path: Path = Path()
    name: str = ""
    size: int = 0
    mtime_ns: int = 0
    ino: int = 0
    dev: int = 0
    expires_at: float = 0.0
    delivered: list = field(default_factory=list)   # merged half-open byte spans written to clients
    inflight: int = 0
    alive: bool = True


@dataclass(frozen=True)
class _Dead:
    token_hash: bytes = field(repr=False)
    reason: str = ""                    # used | expired | refused | revoked
    link_id: str = ""
    name: str = ""


@dataclass(frozen=True)
class _Settings:
    port: int
    minutes: float
    max_links: int


# ------------------------------------------------------------------ module state

_lock = threading.Lock()          # link table and counters; taken by request threads
_lifecycle = threading.Lock()     # orders server start/stop; never taken by request threads
_links: dict[str, _Link] = {}     # link_id -> live link
_dead: deque = deque(maxlen=DEAD_KEEP)
_inflight = 0                     # responses currently streaming (all links)
_generation = 0                   # bumped by shutdown(): running transfers stop at their next chunk
_server: Optional["_Server"] = None
_timer: Optional[threading.Timer] = None


def _settings() -> _Settings:
    try:
        fs = config.load_config().get("fileserver") or {}
    except Exception:
        log.exception("could not read the fileserver settings; using defaults")
        fs = {}
    if not isinstance(fs, dict):
        fs = {}

    def num(key: str, default: float, lo: float, hi: float) -> float:
        try:
            v = float(fs.get(key, default))
        except (TypeError, ValueError):
            v = float(default)
        if not math.isfinite(v):
            v = float(default)
        return min(max(v, lo), hi)

    # port 0 = an ephemeral port (tests only: tailscale serve needs the fixed port it was pointed at)
    return _Settings(port=int(num("port", DEFAULT_PORT, 0, 65535)),
                     minutes=num("link_minutes", 10, 1, 120),
                     max_links=int(num("max_active_links", 5, 1, 50)))


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("ascii", "replace")).digest()


# ------------------------------------------------------------------ where files may come from

def _resolve(p: Any) -> Optional[Path]:
    try:
        return Path(p).resolve(strict=True)
    except (OSError, RuntimeError, ValueError, TypeError):
        return None


def _may_share(p: Path) -> bool:
    """Same scope as send_file_to_phone: a share folder outside the zynx folder, or zynx's own data/tmp output."""
    try:
        tmp = Path(config.TMP_DIR).resolve()
        root = Path(config.ROOT).resolve()
        shares = config.share_folders()
    except (OSError, RuntimeError, ValueError):
        return False
    if p.is_relative_to(tmp):
        return True
    if p.is_relative_to(root):
        return False
    return any(p.is_relative_to(s) for s in shares)


def _identity(f: BinaryIO) -> tuple[int, int, int, int]:
    """(size, mtime_ns, inode, device) of an OPEN file, so the check and the bytes sent are the same file."""
    st = os.fstat(f.fileno())
    if not stat.S_ISREG(st.st_mode):
        raise _Refuse("not a regular file")
    return st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev


def _open_checked(link: _Link) -> BinaryIO:
    """Open the link's file for sending, or raise _Refuse when anything changed since the link was made."""
    now_path = _resolve(link.path)
    if now_path is None:
        raise _Refuse("the file is gone")
    if now_path != link.path:
        raise _Refuse("the path now leads somewhere else (link or junction swapped in)")
    if not _may_share(now_path):
        raise _Refuse("the file is no longer in a share folder")
    try:
        f = _open_for_read(now_path)
    except OSError as e:
        raise _Refuse(f"the file could not be opened ({type(e).__name__})") from None
    try:
        size, mtime_ns, ino, dev = _identity(f)
        if size != link.size or mtime_ns != link.mtime_ns:
            raise _Refuse("the file changed after the link was made")
        if link.ino and ino and (ino, dev) != (link.ino, link.dev):
            raise _Refuse("the file was replaced by another file")
        if _resolve(link.path) != link.path:          # swapped between the first check and the open
            raise _Refuse("the path now leads somewhere else (link or junction swapped in)")
    except _Refuse:
        f.close()
        raise
    except OSError as e:
        f.close()
        raise _Refuse(f"the file could not be checked ({type(e).__name__})") from None
    return f


# ------------------------------------------------------------------ public API

def create_link(path: str | os.PathLike) -> NewLink:
    """Make a one-time link for one file. Starts the server if needed. Raises LinkError with a user message."""
    p = _resolve(path)
    if p is None:
        raise LinkError("That file doesn't exist.")
    if not p.is_file():
        raise LinkError("That isn't a file I can share.")
    if not _may_share(p):
        raise LinkError("That file isn't in a folder I'm allowed to share from.")
    try:
        with _open_for_read(p) as f:
            size, mtime_ns, ino, dev = _identity(f)
    except _Refuse:
        raise LinkError("That isn't a file I can share.") from None
    except OSError as e:
        raise LinkError(f"I couldn't open that file ({type(e).__name__}).") from None
    s = _settings()
    token = secrets.token_urlsafe(TOKEN_BYTES)
    with _lifecycle:
        with _lock:
            _expire_locked(_now())
            live = len(_links)
        if live >= s.max_links:
            raise LinkError(f"There are already {live} live download links (the limit is {s.max_links}). "
                            "Wait until one is used or expires.")
        _ensure_server(s.port)                        # raises LinkError if the port is busy
        link_id = secrets.token_hex(4)
        while link_id in _links:
            link_id = secrets.token_hex(4)
        expires_at = _now() + s.minutes * 60.0
        link = _Link(link_id=link_id, token_hash=_digest(token), path=p, name=p.name, size=size,
                     mtime_ns=mtime_ns, ino=ino, dev=dev, expires_at=expires_at)
        with _lock:
            _links[link_id] = link
            _arm_timer_locked()
    log.info("one-time link %s made for %s (%d bytes, %g min)", link_id, p.name, size, s.minutes)
    return NewLink(url_path=f"/f/{token}/{quote(p.name, safe='')}", name=p.name, size=size,
                   minutes=s.minutes, expires_at=expires_at, link_id=link_id)


def active_links() -> int:
    """Live (unexpired, not used up) links."""
    with _lock:
        _expire_locked(_now())
        return len(_links)


def is_running() -> bool:
    return _server is not None


def bound_address() -> Optional[tuple[str, int]]:
    """(host, port) the server is listening on, or None when it is stopped."""
    srv = _server
    if srv is None:
        return None
    host, port = srv.server_address[:2]
    return str(host), int(port)


def shutdown() -> None:
    """Revoke every link, cut running transfers and stop the server. For main; safe if never started."""
    global _server, _timer, _generation, _inflight
    with _lifecycle:
        with _lock:
            for link in list(_links.values()):
                _kill_locked(link, "revoked")
            _generation += 1                  # running transfers stop and no longer count as in flight
            _inflight = 0
            if _timer is not None:
                _timer.cancel()
                _timer = None
            srv = _server
        if srv is not None:
            srv.cut_connections()             # unblock any send waiting on a slow or silent phone
            _stop(srv)
            with _lock:
                _server = None


# ------------------------------------------------------------------ lifecycle

def _ensure_server(port: int) -> None:
    """Caller holds _lifecycle."""
    global _server
    if _server is not None:
        return
    try:
        srv = _Server(port)
    except OSError as e:
        raise LinkError(_port_error(port, e)) from None
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": POLL_S},
                     name="zynx-linkserver", daemon=True).start()
    _server = srv
    host, real_port = srv.server_address[:2]
    log.info("link server listening on %s:%d", host, real_port)


def _port_error(port: int, e: OSError) -> str:
    code = getattr(e, "winerror", None) or e.errno
    if code in (10048, errno.EADDRINUSE):
        why = "another program is already using it"
    elif code in (10013, errno.EACCES):
        why = "Windows has reserved or blocked it"
    else:
        why = type(e).__name__
    return (f"The link server can't use port {port} on 127.0.0.1 ({why}). Set another fileserver.port in "
            "config.yaml, then run scripts\\setup_tailscale.py again so Tailscale points at it.")


def _stop(srv: "_Server") -> None:
    try:
        srv.shutdown()                      # waits for serve_forever to return (at most POLL_S)
    finally:
        srv.server_close()
    log.info("link server stopped")


def _kill_locked(link: _Link, reason: str) -> None:
    if link.alive:
        link.alive = False
        _links.pop(link.link_id, None)
        _dead.append(_Dead(link.token_hash, reason, link.link_id, link.name))
        log.info("one-time link %s is closed (%s)", link.link_id, reason)


def _expire_locked(now: float) -> None:
    for link in list(_links.values()):
        if now >= link.expires_at:
            _kill_locked(link, "expired")


def _arm_timer_locked() -> None:
    """Wake up at the next expiry so the server stops on time even if nobody ever downloads."""
    global _timer
    if _timer is not None:
        _timer.cancel()
        _timer = None
    if not _links:
        return
    delay = min(l.expires_at for l in _links.values()) - _now() + 0.5
    _timer = threading.Timer(min(max(delay, 0.5), 3600.0), _reap)
    _timer.daemon = True
    _timer.start()


def _reap() -> None:
    """Expire old links; stop the server when no link is live and nothing is streaming."""
    global _server, _timer
    with _lifecycle:
        with _lock:
            _expire_locked(_now())
            idle = not _links and _inflight == 0
            srv = _server if idle else None
            if idle:
                if _timer is not None:
                    _timer.cancel()
                    _timer = None
            else:
                _arm_timer_locked()
        if srv is not None:
            _stop(srv)
            with _lock:
                if _server is srv:            # is_running() stays True until the port is really closed
                    _server = None


def _reap_soon() -> None:
    """Never stop the server from a request thread itself: hand it to a short-lived thread."""
    threading.Thread(target=_reap, name="zynx-linkserver-reap", daemon=True).start()


# ------------------------------------------------------------------ HTTP

class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False         # SO_REUSEADDR on Windows would let us share a port already in use
    request_queue_size = 16

    def __init__(self, port: int) -> None:
        self._slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        self._conns: set = set()
        self._conns_lock = threading.Lock()
        super().__init__((HOST, port), _Handler)

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):    # Windows: nobody else may bind this port while we hold it
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)      # skips HTTPServer's reverse-DNS getfqdn() lookup
        self.server_name, self.server_port = str(self.server_address[0]), int(self.server_address[1])

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)            # too many connections: drop this one
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        with self._conns_lock:
            self._conns.add(request)
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._conns_lock:
                self._conns.discard(request)
            self._slots.release()

    def cut_connections(self) -> None:
        """Shut every open connection down, so a send blocked on a silent client returns at once."""
        with self._conns_lock:
            conns = list(self._conns)
        for c in conns:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def handle_error(self, request: Any, client_address: Any) -> None:
        log.debug("link server: a connection failed", exc_info=True)     # never a traceback on stderr


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = SOCKET_TIMEOUT_S
    server_version = ""
    sys_version = ""

    def version_string(self) -> str:
        return ""

    def send_response(self, code: int, message: Optional[str] = None) -> None:
        """Status line and Date only: no Server banner, no version."""
        self.send_response_only(code, message)
        self.send_header("Date", self.date_time_string())

    def send_error(self, code: int, message: Optional[str] = None, explain: Optional[str] = None) -> None:
        """Every error is a bare status without a body. An unsupported method looks like an unknown path."""
        code = int(code)
        if code in (HTTPStatus.NOT_IMPLEMENTED, HTTPStatus.METHOD_NOT_ALLOWED):
            code = 404
        _audit_line("refused", f"bad request (HTTP {code})", _client_meta(self))
        self.reply_empty(code)

    def reply_empty(self, code: int, extra: tuple = ()) -> None:
        self.close_connection = True
        try:
            self.send_response(code)
            for k, v in extra:
                self.send_header(k, v)
            for k, v in _COMMON_HEADERS:
                self.send_header(k, v)
            self.send_header("Content-Length", "0")
            self.end_headers()
        except OSError:
            pass

    # The request line holds the token: the default handlers print it to stderr. Never log it.
    def log_request(self, code: Any = "-", size: Any = "-") -> None:
        pass

    def log_error(self, format: str, *args: Any) -> None:
        log.debug("link server: request error")

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        _serve(self, head=False)

    def do_HEAD(self) -> None:
        _serve(self, head=True)


def _safe_text(s: Any, n: int) -> str:
    return re.sub(r"[^\x21-\x7e]", "", str(s or ""))[:n]


def _client_meta(h: BaseHTTPRequestHandler) -> dict:
    """Who asked, for the audit line. tailscale serve adds the tailnet IP and login (informational only)."""
    headers = getattr(h, "headers", None)
    xff = headers.get("X-Forwarded-For", "") if headers is not None else ""
    who = headers.get("Tailscale-User-Login", "") if headers is not None else ""
    addr = h.client_address[0] if getattr(h, "client_address", None) else ""
    return {"client": _safe_text(str(xff).split(",")[0].strip() or addr, 45), "user": _safe_text(who, 80)}


def _audit_line(decision: str, summary: str, meta: dict, *, link_id: str = "", name: str = "",
                rng: str = "") -> None:
    try:
        audit.append({"source": "fileserver", "tool": "share_link_download",
                      "args": {"link": link_id, "file": name, "range": rng, **meta},
                      "tier": "", "decision": decision, "result_summary": summary})
    except Exception:
        log.exception("link server: audit write failed")


def _parse_target(raw: str) -> Optional[tuple[str, str]]:
    """(token, file name) from '/f/<token>/<name>' or None. Nothing in the URL ever names a path on disk."""
    if not isinstance(raw, str) or not raw.startswith("/f/"):
        return None
    path = raw.split("?", 1)[0].split("#", 1)[0]
    parts = path.split("/")
    if len(parts) != 4 or parts[0] != "" or parts[1] != "f":
        return None
    token, enc_name = parts[2], parts[3]
    if not _TOKEN_RE.fullmatch(token) or not enc_name:
        return None
    try:
        name = unquote(enc_name, errors="strict")
    except UnicodeDecodeError:
        return None
    if any(c in name for c in "/\\\x00"):
        return None
    return token, name


def _find_locked(digest: bytes) -> Optional[_Link]:
    found = None
    for link in list(_links.values()):            # no early exit: every live link is compared
        if hmac.compare_digest(link.token_hash, digest):
            found = link
    return found


def _find_dead_locked(digest: bytes) -> Optional[_Dead]:
    found = None
    for d in list(_dead):
        if hmac.compare_digest(d.token_hash, digest):
            found = d
    return found


def _etag(link: _Link) -> str:
    return f'"{link.size:x}-{link.mtime_ns:x}"'


def _last_modified(link: _Link) -> str:
    return email.utils.formatdate(link.mtime_ns / 1e9, usegmt=True)


def _parse_range(raw: str, size: int) -> Optional[tuple[int, int]]:
    """One byte range as (first, last) inclusive; None = serve the whole file; _Unsatisfiable -> 416."""
    spec = re.sub(r"\s+", "", raw)
    if "," in spec:                                   # multiple ranges: allowed to ignore (RFC 9110 14.2)
        return None
    m = _RANGE_RE.fullmatch(spec)
    if not m:
        return None
    a, b = m.groups()
    if not a and not b:
        return None
    if not a:                                         # suffix: the last N bytes
        n = int(b)
        if n == 0 or size == 0:
            raise _Unsatisfiable
        return max(0, size - n), size - 1
    first = int(a)
    if first >= size:
        raise _Unsatisfiable
    last = int(b) if b else size - 1
    if last < first:
        return None
    return first, min(last, size - 1)


def _wanted_range(h: BaseHTTPRequestHandler, link: _Link) -> Optional[tuple[int, int]]:
    raw = h.headers.get("Range")
    if not raw:
        return None
    if_range = h.headers.get("If-Range")
    if if_range is not None and if_range.strip() not in (_etag(link), _last_modified(link)):
        return None                                   # the client's copy is of another version: send it all
    return _parse_range(raw, link.size)


def _disposition(name: str) -> str:
    fallback = "".join(c if 32 <= ord(c) < 127 and c not in '"\\' else "_" for c in name) or "download"
    return f"attachment; filename=\"{fallback}\"; filename*=UTF-8''{quote(name, safe='')}"


def _merge(spans: list, a: int, b: int) -> list:
    out: list = []
    for s, e in sorted([*spans, (a, b)]):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _record(link: _Link, start: int, sent: int, complete: bool) -> bool:
    """Add what was written to the link's coverage. True (and the link dies) once the whole file went out."""
    with _lock:
        if sent > 0:
            link.delivered = _merge(link.delivered, start, start + sent)
        whole = link.delivered == [(0, link.size)] or (link.size == 0 and complete)
        if whole:
            _kill_locked(link, "used")
    return whole


def _stream(h: BaseHTTPRequestHandler, f: BinaryIO, start: int, length: int) -> tuple[int, bool, str]:
    """Send ``length`` bytes from ``start``, one CHUNK at a time. Returns (bytes sent, complete, why not)."""
    gen = _generation
    deadline = time.monotonic() + MAX_TRANSFER_S
    sent = 0
    try:
        if start:
            f.seek(start)
        while sent < length:
            if gen != _generation:
                return sent, False, "the link server was shut down"
            if time.monotonic() > deadline:
                return sent, False, "the transfer took too long"
            chunk = f.read(min(CHUNK, length - sent))
            if not chunk:
                return sent, False, "the file got shorter while sending"
            h.wfile.write(chunk)
            sent += len(chunk)
    except OSError as e:
        if gen != _generation:
            return sent, False, "the link server was shut down"
        return sent, False, f"the connection closed ({type(e).__name__})"
    return sent, True, ""


def _serve(h: _Handler, head: bool) -> None:
    global _inflight
    h.close_connection = True
    meta = _client_meta(h)
    if h.request_version not in ("HTTP/1.0", "HTTP/1.1"):       # HTTP/0.9 has no headers: answer nothing
        _audit_line("refused", f"unsupported protocol {_safe_text(h.request_version, 12)}", meta)
        return
    parsed = _parse_target(h.path)
    if parsed is None:
        _audit_line("refused", "not a link address", meta)
        h.reply_empty(404)
        return
    token, url_name = parsed
    digest = _digest(token)
    dead: Optional[_Dead] = None
    with _lock:
        gen = _generation
        link = _find_locked(digest)
        if link is not None and _now() >= link.expires_at:
            _kill_locked(link, "expired")
            link = None
        if link is None:
            dead = _find_dead_locked(digest)
        else:
            link.inflight += 1
            _inflight += 1
    if link is None:
        if dead is None:
            _audit_line("refused", "unknown link", meta)
        elif dead.reason == "expired":
            _audit_line("expired", "link expired", meta, link_id=dead.link_id, name=dead.name)
        else:
            _audit_line("refused", f"link already closed ({dead.reason})", meta, link_id=dead.link_id, name=dead.name)
        h.reply_empty(404)
        with _lock:
            idle = not _links and _inflight == 0
        if idle and _server is not None:
            _reap_soon()
        return
    try:
        _serve_link(h, head, link, url_name, meta)
    finally:
        with _lock:
            link.inflight -= 1
            if gen == _generation:            # shutdown() already zeroed the count of older transfers
                _inflight -= 1
            idle = not _links and _inflight == 0
        if idle:
            _reap_soon()


def _serve_link(h: _Handler, head: bool, link: _Link, url_name: str, meta: dict) -> None:
    ident = {"link_id": link.link_id, "name": link.name}
    if url_name != link.name:
        _audit_line("refused", "wrong file name in the link address", meta, **ident)
        h.reply_empty(404)
        return
    if not audit.healthy():
        log.error("link server: the audit log is not writable, so nothing is sent")
        h.reply_empty(503)
        return
    try:
        f = _open_checked(link)
    except _Refuse as e:
        with _lock:
            _kill_locked(link, "refused")
        _audit_line("refused", f"{e}; the link is cancelled", meta, **ident)
        h.reply_empty(404)
        return
    with f:
        try:
            rng = _wanted_range(h, link)
        except _Unsatisfiable:
            _audit_line("refused", "range not satisfiable", meta, rng=_safe_text(h.headers.get("Range"), 40), **ident)
            h.reply_empty(416, (("Content-Range", f"bytes */{link.size}"),))
            return
        start, end = rng if rng else (0, link.size - 1)
        length = max(0, end - start + 1)
        rtxt = f"{start}-{end}" if length else "empty"
        try:
            h.send_response(206 if rng else 200)
            h.send_header("Content-Type", "application/octet-stream")
            h.send_header("Content-Length", str(length))
            h.send_header("Content-Disposition", _disposition(link.name))
            h.send_header("Accept-Ranges", "bytes")
            h.send_header("ETag", _etag(link))
            h.send_header("Last-Modified", _last_modified(link))
            if rng:
                h.send_header("Content-Range", f"bytes {start}-{end}/{link.size}")
            for k, v in _COMMON_HEADERS:
                h.send_header(k, v)
            h.end_headers()
        except OSError:
            _audit_line("partial", "the client went away before any file bytes were sent", meta, rng=rtxt, **ident)
            return
        if head:
            _audit_line("partial", "HEAD: headers only, no file bytes", meta, rng=rtxt, **ident)
            return
        sent, complete, why = _stream(h, f, start, length)
    whole = _record(link, start, sent, complete)
    how = "complete" if complete else f"interrupted after {sent} bytes: {why}"
    if whole:
        _audit_line("downloaded", f"sent {sent} of {length} bytes ({how}); whole file delivered, link used up",
                    meta, rng=rtxt, **ident)
    else:
        _audit_line("partial", f"sent {sent} of {length} bytes ({how}); the link stays open for the rest",
                    meta, rng=rtxt, **ident)
