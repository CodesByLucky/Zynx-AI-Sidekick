"""Tests for datalock.py: one process at a time writes data/ (review H4, roadmap N2).

The second process is real: a child Python started with subprocess (tests may use subprocess; tool modules may
not). Every test uses a temporary DATA_DIR and never touches the owner's data/."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import datalock  # noqa: E402

# The child takes the lock for the DATA_DIR in argv[1], says "LOCKED", then holds it until its stdin closes.
# argv[2] picks how it asks: "raise" (print BUSY and exit 7) or "exit" (acquire_or_exit, exit code 3).
CHILD = """
import sys
from pathlib import Path
sys.path.insert(0, {root!r})
import config, datalock
config.DATA_DIR = Path(sys.argv[1])
mode = sys.argv[2]
if mode == "exit":
    datalock.acquire_or_exit("child")
else:
    try:
        datalock.acquire("child")
    except datalock.DataLockError as exc:
        print("BUSY", exc, exc.pid, exc.owner, flush=True)
        sys.exit(7)
import os
print("LOCKED", os.getpid(), flush=True)
sys.stdin.readline()
""".format(root=str(ROOT))


def _kill(p: subprocess.Popen) -> None:
    """Kill the child for real (the launcher process and the interpreter it started)."""
    import psutil

    for pid in (getattr(p, "real_pid", 0), p.pid):
        try:
            psutil.Process(pid).kill()
        except psutil.Error:
            pass


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    """A temporary DATA_DIR; every lock this process took is dropped afterwards (an open lock file pins the folder)."""
    d = tmp_path / "data"
    monkeypatch.setattr(config, "DATA_DIR", d)
    yield d
    datalock.release()


@pytest.fixture()
def child(data_dir):
    """Start children that take the lock on data_dir; all are killed at the end."""
    started: list[subprocess.Popen] = []

    def start(mode: str = "raise", wait_locked: bool = True) -> subprocess.Popen:
        p = subprocess.Popen([sys.executable, "-c", CHILD, str(data_dir), mode], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(ROOT))
        started.append(p)
        p.real_pid = 0                      # a venv's python.exe is a launcher: the child's own pid comes from the child
        if wait_locked:
            word, _, pid = p.stdout.readline().strip().partition(" ")
            assert word == "LOCKED"
            p.real_pid = int(pid)
        return p

    yield start
    for p in started:
        _kill(p)
        p.communicate()


def test_acquire_takes_the_lock_writes_the_owner_and_is_idempotent(data_dir):
    h = datalock.acquire("unit")
    assert h.held and h.path == data_dir / ".zynx.lock" and h.pid == os.getpid()
    assert datalock.read_owner() == (os.getpid(), "unit")
    assert datalock.acquire("other name") is h                          # same process: the same handle
    assert datalock.acquire() is h
    datalock.release()
    assert not h.held
    datalock.release()                                                  # releasing twice is harmless
    h.release()


def test_release_then_acquire_again_and_context_manager(data_dir):
    with datalock.acquire("first") as h:
        assert h.held
    assert not h.held
    h2 = datalock.acquire("second")
    assert h2 is not h and h2.held and datalock.read_owner() == (os.getpid(), "second")


def test_the_data_dir_is_resolved_at_call_time(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    try:
        monkeypatch.setattr(config, "DATA_DIR", a)
        ha = datalock.acquire("a")
        monkeypatch.setattr(config, "DATA_DIR", b)                      # a different data folder: its own lock
        hb = datalock.acquire("b")
        assert ha is not hb and ha.path.parent == a and hb.path.parent == b and ha.held and hb.held
        monkeypatch.setattr(config, "DATA_DIR", a)
        assert datalock.acquire() is ha
    finally:
        datalock.release()


def test_a_missing_data_dir_is_created(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "does" / "not" / "exist")
    try:
        assert datalock.acquire().path.is_file()
    finally:
        datalock.release()


def test_a_second_process_is_refused_with_the_owner_pid(data_dir, child):
    p = child()
    with pytest.raises(datalock.DataLockError, match="Zynx is running; stop it first") as e:
        datalock.acquire("second")
    assert e.value.pid == p.real_pid and e.value.owner == "child" and f"pid {p.real_pid}" in str(e.value)
    assert not any(h.held for h in datalock._held.values())            # nothing half-taken
    p.stdin.close()
    assert p.wait(10) == 0


def test_the_lock_is_free_again_when_the_owner_process_is_killed(data_dir, child):
    p = child()
    with pytest.raises(datalock.DataLockError):
        datalock.acquire()
    _kill(p)                                                            # no clean release: a crash
    p.wait(10)
    h = datalock.acquire("after the crash")
    assert h.held and datalock.read_owner() == (os.getpid(), "after the crash")   # stale owner text is gone


def test_a_child_is_refused_while_this_process_holds_the_lock(data_dir, child):
    datalock.acquire("parent")
    p = child("raise", wait_locked=False)
    out, _err = p.communicate("\n", timeout=15)
    assert p.returncode == 7
    assert out.startswith("BUSY Zynx is running; stop it first") and f"{os.getpid()} parent" in out
    datalock.release()
    p2 = child()                                                        # free again: the child now gets it
    assert p2.poll() is None
    p2.stdin.close()
    assert p2.wait(10) == 0


def test_acquire_or_exit_prints_the_message_and_exits_with_code_3(data_dir):
    datalock.acquire("parent")
    r = subprocess.run([sys.executable, "-c", CHILD, str(data_dir), "exit"], capture_output=True, text=True,
                       input="\n", timeout=30, cwd=str(ROOT))
    assert r.returncode == datalock.EXIT_CODE == 3
    assert r.stderr.strip().startswith("Zynx is running; stop it first")
    assert "LOCKED" not in r.stdout


def test_acquire_or_exit_in_process(data_dir):
    assert datalock.acquire_or_exit("x") is datalock.acquire()


def test_read_owner_of_a_missing_or_empty_file(tmp_path):
    assert datalock.read_owner(tmp_path / "nothing") == (None, "")
    f = tmp_path / "empty.lock"
    f.write_bytes(b"L")
    assert datalock.read_owner(f) == (None, "")
    f.write_bytes(b"L not-a-pid x\n")
    assert datalock.read_owner(f) == (None, "")


def test_lock_file_is_not_inherited_by_child_processes(data_dir):
    """A child must not keep the lock alive after the owner is gone (PEP 446: os.open handles are non-inheritable)."""
    h = datalock.acquire("owner")
    assert os.get_inheritable(h._fd) is False


def test_acquire_or_exit_logs_instead_of_printing_once_logging_is_set_up(data_dir, child, caplog, capsys):
    child()
    with caplog.at_level("WARNING", logger="zynx.datalock"):
        with pytest.raises(SystemExit) as e:
            datalock.acquire_or_exit("main")
    assert e.value.code == 3
    assert any("Zynx is running; stop it first" in r.getMessage() for r in caplog.records)
    assert capsys.readouterr().err == ""                                # not shown twice


def test_headless_app_refuses_to_run_while_the_data_lock_is_held(data_dir):
    """The public entry point refuses a second writer before starting any components."""
    datalock.acquire("the running app")
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import config\n"
        f"config.DATA_DIR = Path({str(data_dir)!r})\n"
        "config.LOGS_DIR = config.DATA_DIR.parent / 'logs'\n"
        "import main\n"
        "sys.exit(main.main(['--headless']))\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=str(ROOT))
    assert r.returncode == 3, r.stdout + r.stderr
    assert "Zynx is running; stop it first" in r.stderr
    assert "Zynx headless" not in r.stdout
