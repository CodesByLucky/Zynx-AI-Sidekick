"""fileserver.py (the one-time link server) and scripts/setup_tailscale.py.

The server tests run the REAL server on 127.0.0.1 with an ephemeral port (``fileserver.port: 0``) and talk to it
with http.client or a raw socket. Nothing here reaches Tailscale, the LAN or the internet. The 500 MB test uses a
SPARSE file (no disk space, no RAM) and proves streaming by recording every read the server makes.
The setup-script tests drive the script with a fake ``tailscale`` runner.
"""
from __future__ import annotations

import ctypes
import http.client
import importlib.util
import json
import logging
import os
import re
import socket
import subprocess
import sys
import threading
import time
import tracemalloc
import zlib
from ctypes import wintypes
from pathlib import Path
from typing import Any, Callable

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import audit  # noqa: E402
import config  # noqa: E402
import fileserver  # noqa: E402

MB = 1024 * 1024


# ------------------------------------------------------------------ fixtures and helpers

class Clock:
    def __init__(self, t: float = 1_800_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class Env:
    pass


@pytest.fixture
def env(tmp_path, monkeypatch):
    fileserver.shutdown()
    root = tmp_path.resolve()
    e = Env()
    e.home = root / "home"
    e.docs, e.dl, e.desk = e.home / "Documents", e.home / "Downloads", e.home / "Desktop"
    e.zynx = e.docs / "AI Sidekick" / "zynx"
    e.data, e.tmp, e.outside = e.zynx / "data", e.zynx / "data" / "tmp", root / "outside"
    for d in (e.docs, e.dl, e.desk, e.zynx, e.data, e.tmp, e.outside):
        d.mkdir(parents=True, exist_ok=True)
    (e.zynx / "config.yaml").write_text("owner_telegram_id: 1\n")
    e.cfg = {
        "allowed_folders": [str(e.docs), str(e.dl), str(e.desk)],
        "share_folders": [str(e.docs), str(e.dl)],
        "fileserver": {"port": 0, "link_minutes": 10, "max_active_links": 3, "public_url": ""},
    }
    monkeypatch.setattr(config, "load_config", lambda reload=False: e.cfg)
    for attr, val in (("ROOT", e.zynx), ("DATA_DIR", e.data), ("TMP_DIR", e.tmp), ("NOTES_DIR", e.data / "notes")):
        monkeypatch.setattr(config, attr, val)
    e.clock = Clock()
    monkeypatch.setattr(fileserver, "_now", e.clock)
    yield e
    fileserver.shutdown()


def port() -> int:
    addr = fileserver.bound_address()
    assert addr is not None, "the link server is not running"
    return addr[1]


def request(method: str, target: str, headers: dict | None = None) -> tuple[int, dict, bytes]:
    c = http.client.HTTPConnection("127.0.0.1", port(), timeout=20)
    try:
        c.request(method, target, headers=headers or {})
        r = c.getresponse()
        body = r.read()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, body
    finally:
        c.close()


def raw_request(data: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port()), timeout=10) as s:
        s.sendall(data)
        chunks = []
        while True:
            try:
                b = s.recv(65536)
            except (ConnectionResetError, ConnectionAbortedError):
                break
            if not b:
                break
            chunks.append(b)
        return b"".join(chunks)


def download_lines() -> list[dict]:
    p = audit.audit_path()
    if not p.exists():
        return []
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r["tool"] == "share_link_download"]


def decisions() -> list[str]:
    return [r["decision"] for r in download_lines()]


def wait_for(cond: Callable[[], Any], timeout: float = 5.0, what: str = "condition") -> Any:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = cond()
        if v:
            return v
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {what}")


def wait_lines(n: int) -> list[dict]:
    return wait_for(lambda: len(download_lines()) >= n and download_lines(), what=f"{n} audit lines")


def token_of(link: fileserver.NewLink) -> str:
    return link.url_path.split("/")[2]


def put(path: Path, data: bytes) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def keep_server_up(env: Env) -> fileserver.NewLink:
    """A second live link, so the server keeps running after the link under test is used up."""
    put(env.docs / "spare.txt", b"spare")
    return fileserver.create_link(env.docs / "spare.txt")


# ------------------------------------------------------------------ downloads

def test_full_download_headers_and_single_use(env):
    data = put(env.dl / "report final (v2) ü.zip", os.urandom(600_000))      # more than two chunks
    link = fileserver.create_link(env.dl / "report final (v2) ü.zip")
    keep_server_up(env)
    token = token_of(link)
    assert len(token) >= 43 and re.fullmatch(r"[A-Za-z0-9_-]+", token)
    assert link.size == len(data) and link.name == "report final (v2) ü.zip" and link.minutes == 10
    status, h, body = request("GET", link.url_path)
    assert status == 200 and body == data
    assert h["content-type"] == "application/octet-stream" and h["content-length"] == str(len(data))
    assert h["content-disposition"] == ("attachment; filename=\"report final (v2) _.zip\"; "
                                        "filename*=UTF-8''report%20final%20%28v2%29%20%C3%BC.zip")
    assert h["x-content-type-options"] == "nosniff" and h["cache-control"] == "no-store"
    assert h["accept-ranges"] == "bytes" and "etag" in h and "last-modified" in h
    assert "server" not in h                                                 # no banner, no version
    wait_lines(1)
    assert decisions() == ["downloaded"]
    status2, h2, body2 = request("GET", link.url_path)                      # single use
    assert status2 == 404 and body2 == b"" and "server" not in h2
    wait_lines(2)
    assert decisions() == ["downloaded", "refused"]
    assert "already closed (used)" in download_lines()[-1]["result_summary"]
    assert token not in audit.audit_path().read_text(encoding="utf-8")


def test_head_sends_headers_only_and_does_not_use_the_link(env):
    data = put(env.docs / "a.bin", os.urandom(1000))
    link = fileserver.create_link(env.docs / "a.bin")
    status, h, body = request("HEAD", link.url_path)
    assert status == 200 and body == b"" and h["content-length"] == "1000"
    assert fileserver.active_links() == 1
    assert request("GET", link.url_path)[2] == data
    wait_lines(2)
    assert decisions() == ["partial", "downloaded"]


def test_range_requests_resume_and_the_link_dies_once_every_byte_went_out(env):
    data = put(env.dl / "movie.mkv", os.urandom(1000))
    link = fileserver.create_link(env.dl / "movie.mkv")
    keep_server_up(env)
    s, h, b = request("GET", link.url_path, {"Range": "bytes=0-99"})
    assert s == 206 and b == data[:100] and h["content-range"] == "bytes 0-99/1000" and h["content-length"] == "100"
    s, h, b = request("GET", link.url_path, {"Range": "bytes=-10"})                   # suffix range
    assert s == 206 and b == data[-10:] and h["content-range"] == "bytes 990-999/1000"
    s, h, b = request("GET", link.url_path, {"Range": "bytes=5000-"})                 # past the end
    assert s == 416 and h["content-range"] == "bytes */1000" and b == b""
    wait_lines(3)
    assert fileserver.active_links() == 2, "partial and refused requests must not use the link up"
    s, h, b = request("GET", link.url_path, {"Range": "bytes=100-"})
    assert s == 206 and b == data[100:] and h["content-range"] == "bytes 100-999/1000"
    wait_lines(4)
    assert decisions() == ["partial", "partial", "refused", "downloaded"]
    assert fileserver.active_links() == 1                                              # only the spare is left
    assert request("GET", link.url_path, {"Range": "bytes=0-99"})[0] == 404           # no replay, not even a slice


def test_if_range_with_a_stale_validator_gets_the_whole_file(env):
    data = put(env.dl / "x.bin", os.urandom(500))
    link = fileserver.create_link(env.dl / "x.bin")
    etag = request("HEAD", link.url_path)[1]["etag"]
    s, _, b = request("GET", link.url_path, {"Range": "bytes=100-", "If-Range": '"stale"'})
    assert s == 200 and b == data
    link2 = fileserver.create_link(env.dl / "x.bin")
    s, _, b = request("GET", link2.url_path, {"Range": "bytes=100-", "If-Range": etag})
    assert s == 206 and b == data[100:]


FSCTL_SET_SPARSE = 0x000900C4


def make_sparse(path: Path, size: int, marks: dict[int, bytes]) -> None:
    """A file of ``size`` bytes that uses (almost) no disk: NTFS sparse, zeros except the marks."""
    import msvcrt

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                    wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    k32.DeviceIoControl.restype = wintypes.BOOL
    with open(path, "wb") as f:
        ret = wintypes.DWORD(0)
        if not k32.DeviceIoControl(msvcrt.get_osfhandle(f.fileno()), FSCTL_SET_SPARSE, None, 0, None, 0,
                                   ctypes.byref(ret), None):
            pytest.skip(f"this volume cannot hold a sparse file (error {ctypes.get_last_error()})")
        for off, chunk in sorted(marks.items()):
            f.seek(off)
            f.write(chunk)
    assert path.stat().st_size == size
    k32.GetCompressedFileSizeW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    k32.GetCompressedFileSizeW.restype = wintypes.DWORD
    high = wintypes.DWORD(0)
    low = k32.GetCompressedFileSizeW(str(path), ctypes.byref(high))
    assert (high.value << 32) + low < 64 * MB, "the test file is not sparse"


class ReadRecorder:
    """Wraps the server's file object: every read must ask for a bounded amount."""

    def __init__(self, real: Any, log: dict) -> None:
        self.real, self.log = real, log

    def read(self, n: int | None = None) -> bytes:
        assert n is not None and 0 < n <= fileserver.CHUNK, f"unbounded read({n})"
        self.log["max"] = max(self.log["max"], n)
        b = self.real.read(n)
        self.log["total"] += len(b)
        return b

    def seek(self, *a: Any) -> int:
        return self.real.seek(*a)

    def fileno(self) -> int:
        return self.real.fileno()

    def close(self) -> None:
        self.real.close()

    def __enter__(self) -> "ReadRecorder":
        return self

    def __exit__(self, *a: Any) -> None:
        self.close()


def test_a_500mb_file_streams_in_bounded_chunks_and_resumes_after_a_dropped_connection(env, monkeypatch):
    size = 500 * MB
    marks = {0: b"ZYNX-START" * 100, 123_456_789: b"middle marker", size - 7: b"THE-END"}
    big = env.dl / "big.iso"
    make_sparse(big, size, marks)
    reads = {"max": 0, "total": 0}
    real_open = fileserver._open_for_read
    monkeypatch.setattr(fileserver, "_open_for_read", lambda p: ReadRecorder(real_open(p), reads))
    link = fileserver.create_link(big)
    buf = bytearray(MB)
    view = memoryview(buf)
    tracemalloc.start()
    try:
        # 1) the phone gets about 100 MB, then the connection drops
        c = http.client.HTTPConnection("127.0.0.1", port(), timeout=30)
        c.request("GET", link.url_path)
        r = c.getresponse()
        assert r.status == 200 and int(r.getheader("Content-Length")) == size
        etag = r.getheader("ETag")
        got, crc = 0, 0
        while got < 100 * MB:
            n = r.readinto(view)
            assert n > 0
            crc = zlib.crc32(view[:n], crc)
            got += n
        r.close()                         # with "Connection: close" http.client gives the socket to the response
        c.close()
        wait_lines(1)
        assert decisions() == ["partial"] and fileserver.active_links() == 1
        # 2) it resumes from what it really has
        c = http.client.HTTPConnection("127.0.0.1", port(), timeout=30)
        c.request("GET", link.url_path, headers={"Range": f"bytes={got}-", "If-Range": etag})
        r = c.getresponse()
        assert r.status == 206 and r.getheader("Content-Range") == f"bytes {got}-{size - 1}/{size}"
        while True:
            n = r.readinto(view)
            if not n:
                break
            crc = zlib.crc32(view[:n], crc)
            got += n
        c.close()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert got == size
    expected = 0
    with open(big, "rb", buffering=0) as f:
        while True:
            n = f.readinto(view)
            if not n:
                break
            expected = zlib.crc32(view[:n], expected)
    assert crc == expected, "the bytes on the phone differ from the file"
    assert reads["max"] <= fileserver.CHUNK                          # never one big read
    assert peak < 16 * MB, f"peak Python allocations {peak / MB:.1f} MB during a 500 MB download"
    wait_lines(2)
    assert decisions() == ["partial", "downloaded"]
    assert fileserver.active_links() == 0
    wait_for(lambda: not fileserver.is_running(), what="the idle server to stop")


def test_expired_links_are_refused_and_the_reaper_stops_the_server(env):
    put(env.docs / "a.txt", b"hello")
    link = fileserver.create_link(env.docs / "a.txt")
    env.clock.advance(10 * 60 - 1)
    assert fileserver.active_links() == 1
    env.clock.advance(2)
    status, _, body = request("GET", link.url_path)
    assert status == 404 and body == b""
    wait_lines(1)
    assert decisions() == ["expired"]
    fileserver._reap()
    assert not fileserver.is_running() and fileserver.bound_address() is None


def test_unused_link_expiry_alone_stops_the_server(env):
    put(env.docs / "a.txt", b"hello")
    fileserver.create_link(env.docs / "a.txt")
    assert fileserver.is_running()
    env.clock.advance(601)
    fileserver._reap()                                    # what the expiry timer calls
    assert not fileserver.is_running() and fileserver.active_links() == 0


def test_a_download_that_started_in_time_may_finish_after_expiry_but_not_restart(env):
    data = put(env.dl / "slow.bin", os.urandom(64 * MB))
    link = fileserver.create_link(env.dl / "slow.bin")
    c = http.client.HTTPConnection("127.0.0.1", port(), timeout=30)
    c.request("GET", link.url_path)
    r = c.getresponse()
    first = r.read(MB)
    env.clock.advance(11 * 60)                            # the link expires mid-transfer
    fileserver._reap()
    assert fileserver._inflight == 1, "the transfer should still be running (blocked on the unread socket)"
    assert fileserver.active_links() == 0                 # no NEW request may start
    assert fileserver.is_running(), "a running transfer keeps the server up"
    rest = r.read()
    r.close()
    c.close()
    assert first + rest == data
    wait_lines(1)
    assert decisions() == ["downloaded"]
    wait_for(lambda: not fileserver.is_running(), what="the idle server to stop")


def test_max_active_links(env):
    for i in range(4):
        put(env.docs / f"f{i}.txt", b"x" * (i + 1))
    links = [fileserver.create_link(env.docs / f"f{i}.txt") for i in range(3)]
    with pytest.raises(fileserver.LinkError, match="limit is 3"):
        fileserver.create_link(env.docs / "f3.txt")
    assert request("GET", links[0].url_path)[0] == 200
    wait_for(lambda: fileserver.active_links() == 2, what="the used link to close")
    assert fileserver.create_link(env.docs / "f3.txt").size == 4


def test_bad_tokens_paths_and_methods_are_a_bare_404_and_never_use_the_link(env, monkeypatch):
    data = put(env.dl / "data.zip", os.urandom(4096))
    (env.zynx / "config.yaml").write_text("owner_telegram_id: 1\n")
    opened: list[str] = []
    real_open = fileserver._open_for_read
    monkeypatch.setattr(fileserver, "_open_for_read", lambda p: (opened.append(str(p)), real_open(p))[1])
    link = fileserver.create_link(env.dl / "data.zip")
    tok, name = token_of(link), "data.zip"
    other = "A" * 43
    targets = [
        "/", "/f/", "/f", "/favicon.ico", "/robots.txt", "/f/x/y",
        f"/f/{tok}", f"/f/{tok}/", f"/f/{tok}/wrong.zip", f"/f/{tok}/{name}/extra",
        f"/f/{tok}/..%2F..%2Fconfig.yaml", f"/f/{tok}/../../config.yaml", f"/f/../{tok}/{name}",
        # (no "//f/..." here: since Python 3.11 http.server collapses leading slashes, so it IS the same link)
        f"/f/{tok}/%2e%2e", f"/f/{tok}/{name}%00", f"/f/{tok}%2F{name}", f"/F/{tok}/{name}",
        f"/f/{tok[:-1]}/{name}", f"/f/{tok}x/{name}", f"/f/{other}/{name}", "/f/" + "B" * 200 + "/x",
        f"/f/{tok.lower() if tok.lower() != tok else tok.upper()}/{name}",
    ]
    for t in targets:
        s, h, b = request("GET", t)
        assert (s, b) == (404, b""), t
        assert "server" not in h and h["content-length"] == "0", t
    for method in ("POST", "PUT", "DELETE", "OPTIONS", "TRACE", "PATCH", "PROPFIND"):
        s, h, b = request(method, link.url_path)
        assert (s, b) == (404, b""), method
    raw = raw_request(f"GET /f/{tok}/..\\..\\config.yaml HTTP/1.1\r\nHost: x\r\n\r\n".encode())
    assert raw.startswith(b"HTTP/1.1 404") and b"owner_telegram_id" not in raw
    assert raw_request(f"GET /f/{tok}/{name}\r\n\r\n".encode()) == b""                # HTTP/0.9: nothing at all
    raw = raw_request(f"GET /f/{tok}/a b c HTTP/1.1\r\n\r\n".encode())
    assert raw.startswith(b"HTTP/1.1 400") and raw.endswith(b"\r\n\r\n")             # no error page body
    assert opened == [str(env.dl / "data.zip")], "only the link's own file is ever opened"
    wait_lines(len(targets) + 7 + 3)
    assert set(decisions()) == {"refused"}
    assert fileserver.active_links() == 1
    status, _, body = request("GET", link.url_path + "?utm=x")                         # query is ignored
    assert status == 200 and body == data
    assert tok not in audit.audit_path().read_text(encoding="utf-8")


@pytest.mark.parametrize("change", ["grown", "touched", "removed", "replaced_same_size_and_time", "unshared"])
def test_a_file_changed_after_the_link_was_made_is_refused_and_the_link_dies(env, change):
    f = env.dl / "doc.pdf"
    original = put(f, os.urandom(2000))
    link = fileserver.create_link(f)
    keep_server_up(env)
    st = os.stat(f)
    if change == "grown":
        with open(f, "ab") as fh:
            fh.write(b"evil")
    elif change == "touched":
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    elif change == "removed":
        f.unlink()
    elif change == "replaced_same_size_and_time":
        swap = env.dl / "swap.tmp"
        swap.write_bytes(os.urandom(2000))
        os.replace(swap, f)
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
        assert os.stat(f).st_size == st.st_size and os.stat(f).st_mtime_ns == st.st_mtime_ns
    elif change == "unshared":
        env.cfg["share_folders"] = [str(env.docs)]
    status, _, body = request("GET", link.url_path)
    assert status == 404 and body == b""
    wait_lines(1)
    line = download_lines()[-1]
    assert line["decision"] == "refused" and "link is cancelled" in line["result_summary"]
    # the link stays dead even if everything is put back
    env.cfg["share_folders"] = [str(env.docs), str(env.dl)]
    f.write_bytes(original)
    assert request("GET", link.url_path)[0] == 404


def _junction(link: Path, target: Path) -> bool:
    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, timeout=20)
    return r.returncode == 0 and link.exists()


def test_a_folder_swapped_for_a_junction_after_the_link_was_made_is_refused(env):
    proj = env.docs / "proj"
    data = put(proj / "big.bin", os.urandom(3000))
    link = fileserver.create_link(proj / "big.bin")
    put(env.outside / "big.bin", b"S" * 3000)                     # same name and size, outside the share folders
    os.utime(env.outside / "big.bin", ns=(os.stat(proj / "big.bin").st_atime_ns, os.stat(proj / "big.bin").st_mtime_ns))
    proj.rename(env.docs / "proj_old")
    if not _junction(proj, env.outside):
        pytest.skip("cannot create a junction here")
    status, _, body = request("GET", link.url_path)
    assert status == 404 and body == b"" and b"S" * 10 not in body
    wait_lines(1)
    assert "somewhere else" in download_lines()[-1]["result_summary"]
    assert data                                                # the real file was never sent


def test_a_file_swapped_for_a_symlink_is_refused(env):
    f = env.docs / "notes.txt"
    put(f, b"N" * 100)
    link = fileserver.create_link(f)
    put(env.outside / "secret.txt", b"S" * 100)
    f.unlink()
    try:
        os.symlink(env.outside / "secret.txt", f)
    except OSError:
        pytest.skip("creating symlinks needs Developer Mode or admin on this PC")
    status, _, body = request("GET", link.url_path)
    assert status == 404 and body == b""


def test_concurrent_downloads_parallel_slices_and_separate_links(env):
    a = put(env.dl / "a.bin", os.urandom(4 * MB))
    b = put(env.dl / "b.bin", os.urandom(MB))
    c = put(env.docs / "c.bin", os.urandom(MB + 7))
    la, lb, lc = (fileserver.create_link(p) for p in (env.dl / "a.bin", env.dl / "b.bin", env.docs / "c.bin"))
    q = len(a) // 4
    jobs = [(la, {"Range": f"bytes={i * q}-{(i + 1) * q - 1 if i < 3 else len(a) - 1}"}) for i in range(4)]
    jobs += [(lb, {}), (lc, {})]
    results: list = [None] * len(jobs)
    gate = threading.Barrier(len(jobs))

    def worker(i: int) -> None:
        link, headers = jobs[i]
        gate.wait()
        results[i] = request("GET", link.url_path, headers)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(jobs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert all(r is not None and r[0] in (200, 206) for r in results), [r and r[0] for r in results]
    assert b"".join(r[2] for r in results[:4]) == a
    assert results[4][2] == b and results[5][2] == c
    wait_lines(6)
    assert sorted(decisions()) == ["downloaded"] * 3 + ["partial"] * 3     # one per link completes it
    assert fileserver.active_links() == 0
    wait_for(lambda: not fileserver.is_running(), what="the idle server to stop")


def test_the_server_stops_when_idle_and_restarts_on_the_same_port(env):
    put(env.docs / "a.txt", b"one")
    put(env.docs / "b.txt", b"two")
    link = fileserver.create_link(env.docs / "a.txt")
    first_port = port()
    assert request("GET", link.url_path)[2] == b"one"
    wait_for(lambda: not fileserver.is_running(), what="the idle server to stop")
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", first_port), timeout=0.5).close()   # nothing listens any more
    env.cfg["fileserver"]["port"] = first_port
    link2 = fileserver.create_link(env.docs / "b.txt")
    assert port() == first_port and request("GET", link2.url_path)[2] == b"two"


def test_binds_loopback_only_whatever_the_config_says(env):
    env.cfg["fileserver"]["host"] = "0.0.0.0"                       # not a setting: must be ignored
    put(env.docs / "a.txt", b"x")
    fileserver.create_link(env.docs / "a.txt")
    srv = fileserver._server
    assert srv is not None
    assert srv.socket.getsockname()[0] == "127.0.0.1" and fileserver.bound_address()[0] == "127.0.0.1"
    assert srv.socket.family == socket.AF_INET
    src = (ROOT / "fileserver.py").read_text(encoding="utf-8")
    assert 'HOST = "127.0.0.1"' in src and "(HOST, port)" in src


def test_a_busy_port_is_a_clear_error_and_leaves_no_link(env):
    squatter = socket.socket()
    squatter.bind(("127.0.0.1", 0))
    squatter.listen(1)
    busy = squatter.getsockname()[1]
    try:
        env.cfg["fileserver"]["port"] = busy
        put(env.docs / "a.txt", b"x")
        with pytest.raises(fileserver.LinkError) as e:
            fileserver.create_link(env.docs / "a.txt")
        msg = str(e.value)
        assert f"port {busy}" in msg and "setup_tailscale" in msg
        assert fileserver.active_links() == 0 and not fileserver.is_running()
    finally:
        squatter.close()


def test_only_share_folders_and_zynx_output_can_be_linked(env):
    put(env.desk / "desk.txt", b"x")
    put(env.outside / "o.txt", b"x")
    put(env.tmp / "proj.zip", b"zip")
    put(env.data / "audit.jsonl", b"{}")
    for bad in (env.desk / "desk.txt", env.outside / "o.txt", env.zynx / "config.yaml", env.data / "audit.jsonl",
                env.docs / "missing.txt", env.docs):
        with pytest.raises(fileserver.LinkError):
            fileserver.create_link(bad)
    assert not fileserver.is_running()                                   # refusals never start the server
    link = fileserver.create_link(env.tmp / "proj.zip")                   # zip_folder output is shareable
    assert request("GET", link.url_path)[2] == b"zip"


def test_tokens_stay_out_of_repr_logs_and_audit(env, caplog):
    caplog.set_level(logging.DEBUG, logger="zynx.fileserver")
    put(env.docs / "a.txt", b"x" * 10)
    links = [fileserver.create_link(env.docs / "a.txt") for _ in range(3)]
    tokens = {token_of(l) for l in links}
    assert len(tokens) == 3
    for l in links:
        assert token_of(l) not in repr(l)
    request("GET", links[0].url_path)
    request("GET", links[0].url_path)
    request("GET", "/f/" + token_of(links[1])[:-2] + "zz/a.txt")
    wait_lines(3)
    text = audit.audit_path().read_text(encoding="utf-8") + caplog.text
    assert not any(t in text for t in tokens)
    assert not any(t in repr(fileserver._links) + repr(list(fileserver._dead)) for t in tokens)


def test_shutdown_cuts_running_transfers_revokes_links_and_is_safe_twice(env):
    fileserver.shutdown()                                               # never started: fine
    data = put(env.dl / "big.bin", os.urandom(32 * MB))
    link = fileserver.create_link(env.dl / "big.bin")
    put(env.docs / "other.txt", b"o")
    other = fileserver.create_link(env.docs / "other.txt")
    c = http.client.HTTPConnection("127.0.0.1", port(), timeout=30)
    c.request("GET", link.url_path)
    r = c.getresponse()
    got = r.read(MB)
    fileserver.shutdown()
    try:
        got += r.read()
    except (http.client.IncompleteRead, OSError) as e:
        got += getattr(e, "partial", b"")
    c.close()
    assert len(got) < len(data)
    assert not fileserver.is_running() and fileserver.active_links() == 0
    fileserver.shutdown()
    wait_lines(1)
    assert decisions()[-1] == "partial" and "shut down" in download_lines()[-1]["result_summary"]
    assert other.link_id not in [l.link_id for l in fileserver._links.values()]


def test_tokens_are_compared_in_constant_time():
    src = (ROOT / "fileserver.py").read_text(encoding="utf-8")
    assert "hmac.compare_digest" in src and "secrets.token_urlsafe(TOKEN_BYTES)" in src
    assert fileserver.TOKEN_BYTES >= 24


# ------------------------------------------------------------------ scripts/setup_tailscale.py

_spec = importlib.util.spec_from_file_location("setup_tailscale", ROOT / "scripts" / "setup_tailscale.py")
st = importlib.util.module_from_spec(_spec)
sys.modules["setup_tailscale"] = st
_spec.loader.exec_module(st)

DNS = "my-pc.tail1234.ts.net"
CONFIG_TEXT = (
    "# Non-secret settings only.\r\n"
    "owner_telegram_id: 123456789            # your numeric Telegram ID\r\n"
    "share_folders:   [\"~/Documents\", \"~/Downloads\"]\r\n"
    "email: {max_list: 10, body_chars: 6000, max_sends_per_hour: 10}   # Gmail API\r\n"
    "fileserver: {port: 8765, link_minutes: 10, max_active_links: 5, public_url: \"\"}   # public_url is written by "
    "scripts/setup_tailscale.py\r\n"
)


def status_json(**over: Any) -> dict:
    data = {
        "Version": "1.88.3-t1234",
        "BackendState": "Running",
        "Self": {"HostName": "my-pc", "DNSName": DNS + ".", "OS": "windows", "Online": True,
                 "TailscaleIPs": ["100.101.102.103"]},
        "MagicDNSSuffix": "tail1234.ts.net",
        "CurrentTailnet": {"Name": "owner@example.com", "MagicDNSSuffix": "tail1234.ts.net", "MagicDNSEnabled": True},
        "CertDomains": [DNS],
    }
    for k, v in over.items():
        if k == "Self":
            data["Self"].update(v)
        elif v is None:
            data.pop(k, None)
        else:
            data[k] = v
    return data


def our_serve(port: int = 8765, https: int = 443, funnel: bool = False) -> dict:
    hp = f"{DNS}:{https}"
    cfg = {"TCP": {str(https): {"HTTPS": True}},
           "Web": {hp: {"Handlers": {"/": {"Proxy": f"http://127.0.0.1:{port}"}}}}}
    if funnel:
        cfg["AllowFunnel"] = {hp: True}
    return cfg


class FakeTailscale:
    """A scripted `tailscale` CLI. Applies serve on/off to its own serve config like the real one would."""

    def __init__(self, status: dict | None = None, serve: dict | None = None, *, version: str = "1.88.3",
                 help_text: str = "USAGE\n  tailscale serve [flags] <target>\nFLAGS\n  --bg, --bg=false\n",
                 serve_rc: int = 0, unattended: bool | None = True) -> None:
        self.status = status if status is not None else status_json()
        self.serve = serve if serve is not None else {}
        self.version, self.help_text, self.serve_rc, self.unattended = version, help_text, serve_rc, unattended
        self.calls: list[list[str]] = []

    def __call__(self, args: list, timeout: float, live: bool = False) -> tuple[int, str, str]:
        self.calls.append(list(args))
        if args == ["version"]:
            return 0, f"{self.version}\n  tailscale commit: abc\n", ""
        if args == ["serve", "--help"]:
            return 0, "", self.help_text
        if args == ["status", "--json"]:
            return 0, json.dumps(self.status), ""
        if args == ["serve", "status", "--json"]:
            return 0, json.dumps(self.serve) if self.serve else "{}\n", ""
        if args == ["debug", "prefs"]:
            if self.unattended is None:
                return 1, "", "unknown command"
            return 0, json.dumps({"ForceDaemon": self.unattended, "WantRunning": True}), ""
        if args[:2] == ["serve", "--bg"]:
            assert live is True, "tailscale serve must run in the terminal so its prompts are visible"
            if self.serve_rc:
                return self.serve_rc, "", ""
            https = int(args[2].split("=")[1])
            target = args[3]
            self.serve = {"TCP": {str(https): {"HTTPS": True}},
                          "Web": {f"{DNS}:{https}": {"Handlers": {"/": {"Proxy": target}}}}}
            return 0, "", ""
        if args[0] == "serve" and args[-1] == "off":
            self.serve = {}
            return 0, "", ""
        raise AssertionError(f"unexpected tailscale call: {args}")

    def mutating(self) -> list[list[str]]:
        return [c for c in self.calls if c[0] == "serve" and c[1] not in ("status", "--help")]


@pytest.fixture
def cfgfile(tmp_path) -> Path:
    p = tmp_path / "config.yaml"
    p.write_bytes(CONFIG_TEXT.encode("utf-8"))
    return p


def run_script(argv: list, fake: FakeTailscale | None, cfgfile: Path, answer: str = "y") -> tuple[int, str]:
    lines: list[str] = []
    code = st.main(argv, runner=fake, cfg_path=cfgfile, ask=lambda q: answer, out=lines.append,
                   locate=lambda: None)
    return code, "\n".join(lines)


def test_parse_status_reads_the_magicdns_name_https_and_key_expiry():
    s = st.parse_status(status_json(Self={"KeyExpiry": "2027-04-01T10:00:00Z"}))
    assert s.backend == "Running" and s.dns_name == DNS and s.https and s.magicdns is True
    assert s.key_expiry.startswith("2027-04-01") and s.version.startswith("1.88")
    off = st.parse_status(status_json(Self={"DNSName": ""}, CertDomains=None))
    assert off.dns_name == "" and off.https is False
    assert st.parse_status(status_json(BackendState="NeedsLogin")).backend == "NeedsLogin"
    assert st.parse_status(status_json(Self={"DNSName": "evil name;rm.ts.net."})).dns_name == ""


def test_setup_runs_serve_never_funnel_and_writes_only_public_url(cfgfile):
    fake = FakeTailscale()
    code, out = run_script([], fake, cfgfile)
    assert code == 0, out
    assert fake.mutating() == [["serve", "--bg", "--https=443", "http://127.0.0.1:8765"]]
    assert not any("funnel" in " ".join(c).lower() for c in fake.calls)
    new = cfgfile.read_bytes().decode("utf-8")
    want = CONFIG_TEXT.replace('public_url: ""', f'public_url: "https://{DNS}"')
    assert new == want                                                   # every other byte (and CRLF) untouched
    assert "Verified" in out and f"https://{DNS}" in out


def test_setup_refuses_when_funnel_is_on_for_that_port(cfgfile):
    fake = FakeTailscale(serve=our_serve(funnel=True))
    code, out = run_script(["--yes"], fake, cfgfile)
    assert code == 1 and "Funnel is ON" in out and "nothing was changed" in out
    assert fake.mutating() == [] and cfgfile.read_bytes().decode("utf-8") == CONFIG_TEXT


def test_setup_refuses_to_take_over_a_port_that_serves_something_else(cfgfile):
    other = {"Web": {f"{DNS}:443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:3000"}}}}}
    fake = FakeTailscale(serve=other)
    code, out = run_script(["--yes"], fake, cfgfile)
    assert code == 1 and "127.0.0.1:3000" in out and "--https-port" in out
    assert fake.mutating() == [] and cfgfile.read_bytes().decode("utf-8") == CONFIG_TEXT
    code, out = run_script(["--yes", "--https-port", "8443"], FakeTailscale(serve=other), cfgfile)
    assert code == 0, out
    assert f'public_url: "https://{DNS}:8443"' in cfgfile.read_text(encoding="utf-8")


@pytest.mark.parametrize("status,needle", [
    (status_json(BackendState="NeedsLogin"), "not logged in"),
    (status_json(BackendState="Stopped"), "not connected"),
    (status_json(Self={"DNSName": ""}), "Enable MagicDNS"),
    (status_json(CertDomains=None), "Enable HTTPS"),
])
def test_setup_explains_what_is_missing_and_changes_nothing(cfgfile, status, needle):
    fake = FakeTailscale(status=status)
    code, out = run_script(["--yes"], fake, cfgfile)
    assert code == 1 and needle in out
    assert fake.mutating() == [] and cfgfile.read_bytes().decode("utf-8") == CONFIG_TEXT


def test_setup_warns_about_key_expiry_and_unattended(cfgfile):
    fake = FakeTailscale(status=status_json(Self={"KeyExpiry": "2027-01-02T00:00:00Z"}), unattended=False)
    code, out = run_script(["--yes"], fake, cfgfile)
    assert code == 0
    assert "Key expiry is still ON" in out and "Disable key expiry" in out and "Run unattended is OFF" in out


def test_dry_run_prints_the_exact_command_and_changes_nothing(cfgfile):
    fake = FakeTailscale()
    code, out = run_script(["--dry-run"], fake, cfgfile)
    assert code == 0 and "tailscale serve --bg --https=443 http://127.0.0.1:8765" in out
    assert fake.mutating() == [] and cfgfile.read_bytes().decode("utf-8") == CONFIG_TEXT


def test_not_installed_explains_and_prints_the_command_it_would_run(cfgfile):
    code, out = run_script([], None, cfgfile)
    assert code == 1
    assert "winget install Tailscale.Tailscale" in out and "Google Play" in out
    assert "tailscale serve --bg --https=443 http://127.0.0.1:8765" in out


def test_saying_no_changes_nothing(cfgfile):
    fake = FakeTailscale()
    code, out = run_script([], fake, cfgfile, answer="n")
    assert code == 1 and fake.mutating() == [] and cfgfile.read_bytes().decode("utf-8") == CONFIG_TEXT


def test_a_failed_or_unverified_serve_does_not_write_config(cfgfile):
    code, out = run_script(["--yes"], FakeTailscale(serve_rc=1), cfgfile)
    assert code == 1 and cfgfile.read_bytes().decode("utf-8") == CONFIG_TEXT
    fake = FakeTailscale()
    real = fake.__call__

    def sneaky(args, timeout, live=False):                 # serve "succeeds" but turns Funnel on behind our back
        r = real(args, timeout, live)
        if args[:2] == ["serve", "--bg"]:
            fake.serve["AllowFunnel"] = {f"{DNS}:443": True}
        return r

    code, out = run_script(["--yes"], sneaky, cfgfile)
    assert code == 1 and "Funnel is ON" in out and cfgfile.read_bytes().decode("utf-8") == CONFIG_TEXT


def test_old_tailscale_without_serve_bg_is_refused(cfgfile):
    fake = FakeTailscale(version="1.50.1", help_text="USAGE: tailscale serve https / <target>")
    code, out = run_script(["--yes"], fake, cfgfile)
    assert code == 1 and "too old" in out and fake.mutating() == []


def test_already_set_up_is_idempotent(cfgfile):
    fake = FakeTailscale(serve=our_serve())
    code, out = run_script(["--yes"], fake, cfgfile)
    assert code == 0 and fake.mutating() == [] and "already forwards" in out
    assert f'public_url: "https://{DNS}"' in cfgfile.read_text(encoding="utf-8")


def test_off_removes_our_proxy_and_clears_public_url(cfgfile):
    st.write_public_url(cfgfile, f"https://{DNS}")
    fake = FakeTailscale(serve=our_serve())
    code, out = run_script(["--off"], fake, cfgfile)
    assert code == 0, out
    assert fake.mutating() == [["serve", "--https=443", "off"]]
    assert cfgfile.read_bytes().decode("utf-8") == CONFIG_TEXT
    other = {"Web": {f"{DNS}:443": {"Handlers": {"/": {"Proxy": "http://127.0.0.1:3000"}}}}}
    fake2 = FakeTailscale(serve=other)
    code, out = run_script(["--off"], fake2, cfgfile)
    assert code == 0 and fake2.mutating() == [] and "left alone" in out


def test_status_changes_nothing(cfgfile):
    fake = FakeTailscale(serve=our_serve())
    code, out = run_script(["--status"], fake, cfgfile)
    assert code == 0 and fake.mutating() == [] and "Zynx link server" in out and "Funnel (public internet): off" in out
    assert cfgfile.read_bytes().decode("utf-8") == CONFIG_TEXT


def test_the_wrapper_refuses_any_funnel_command():
    ts = st.Tailscale(lambda args, timeout, live=False: (0, "", ""))
    for args in (["funnel", "443"], ["serve", "--funnel"], ["FUNNEL", "on"]):
        with pytest.raises(st.SetupError):
            ts.run(args)


def test_write_public_url_handles_block_style_and_missing_section_and_rejects_injection(tmp_path):
    block = tmp_path / "block.yaml"
    block.write_text("a: 1\nfileserver:\n  port: 8765\n  public_url: ''\nb: [1, 2]\n", encoding="utf-8")
    st.write_public_url(block, f"https://{DNS}")
    assert block.read_text(encoding="utf-8") == f"a: 1\nfileserver:\n  port: 8765\n  public_url: \"https://{DNS}\"\nb: [1, 2]\n"
    missing = tmp_path / "missing.yaml"
    missing.write_text("a: 1\n", encoding="utf-8")
    st.write_public_url(missing, f"https://{DNS}")
    assert missing.read_text(encoding="utf-8") == f"a: 1\nfileserver: {{public_url: \"https://{DNS}\"}}\n"
    flow = tmp_path / "flow.yaml"
    flow.write_text("fileserver: {port: 8765}\n", encoding="utf-8")
    st.write_public_url(flow, f"https://{DNS}:8443")
    assert flow.read_text(encoding="utf-8") == f"fileserver: {{port: 8765, public_url: \"https://{DNS}:8443\"}}\n"
    for evil in ('https://x"\nowner_telegram_id: 1', "http://plain.example", "https://a b", "file:///c:/x"):
        with pytest.raises(st.SetupError):
            st.write_public_url(flow, evil)
    assert "owner_telegram_id" not in flow.read_text(encoding="utf-8")


def test_the_script_never_contains_a_funnel_command_and_the_app_never_runs_tailscale():
    src = (ROOT / "scripts" / "setup_tailscale.py").read_text(encoding="utf-8")
    assert not re.search(r"\[\s*\"funnel\"", src)
    for f in ("fileserver.py", "tools/links.py"):
        assert "subprocess" not in (ROOT / f).read_text(encoding="utf-8")
