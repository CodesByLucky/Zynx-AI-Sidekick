"""Shared fixtures for the tool tests (no tests in here).

``no_real_os`` is autouse in every ``test_tools_*.py``: any un-mocked call that would touch the real
machine (launch an app, open the browser, use ctypes.windll for volume / lock / sleep / media keys)
raises ``RealOSCall``, a BaseException, so no broad ``except Exception`` can hide it.
"""
from __future__ import annotations

import ctypes
import os
import sys
import webbrowser
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bus  # noqa: E402
import config  # noqa: E402
import safety  # noqa: E402


class RealOSCall(BaseException):
    """A test reached for the real OS. Mock it."""


def _boom(name: str):
    def f(*a, **k):
        raise RealOSCall(f"un-mocked real OS call in a test: {name}")

    return f


class _WindllGuard:
    def __getattr__(self, name: str):
        raise RealOSCall(f"un-mocked ctypes.windll.{name} in a test")


@pytest.fixture(autouse=True)
def no_real_os(monkeypatch):
    monkeypatch.setattr(os, "startfile", _boom("os.startfile"), raising=False)
    monkeypatch.setattr(webbrowser, "open", _boom("webbrowser.open"))
    monkeypatch.setattr(webbrowser, "open_new_tab", _boom("webbrowser.open_new_tab"))
    monkeypatch.setattr(ctypes, "windll", _WindllGuard(), raising=False)
    yield


class Tree:
    """A throw-away Documents / Downloads layout with the zynx folder INSIDE Documents (like the real one)."""

    def __init__(self, root: Path):
        self.root = root
        self.home = root / "home"
        self.docs = self.home / "Documents"
        self.dl = self.home / "Downloads"
        self.desk = self.home / "Desktop"
        self.zynx = self.docs / "AI Sidekick" / "zynx"
        self.data = self.zynx / "data"
        self.tmp = self.data / "tmp"
        self.notes = self.data / "notes"
        self.outside = root / "outside"
        for d in (self.docs, self.dl, self.desk, self.zynx, self.data, self.tmp, self.outside):
            d.mkdir(parents=True, exist_ok=True)
        (self.zynx / "config.yaml").write_text("owner_telegram_id: 1\n")
        self.cfg = {
            "owner_telegram_id": 4242,
            "allowed_folders": [str(self.docs), str(self.dl), str(self.desk)],
            "share_folders": [str(self.docs), str(self.dl)],
            "approvals": {"expire_s": 300},
            "rate_limits": {"files_to_phone_per_hour": 10, "file_moves_per_task": 20,
                            "model_steps_per_task": 6, "bulk_threshold": 20},
            "away_minutes": 10,
            "weather": {"default_city": "Pune"},
        }


@pytest.fixture
def tree(tmp_path, monkeypatch) -> Tree:
    t = Tree(tmp_path.resolve())
    monkeypatch.setattr(config, "load_config", lambda reload=False: t.cfg)
    monkeypatch.setattr(config, "ROOT", t.zynx)
    monkeypatch.setattr(config, "DATA_DIR", t.data)
    monkeypatch.setattr(config, "TMP_DIR", t.tmp)
    monkeypatch.setattr(config, "NOTES_DIR", t.notes)
    monkeypatch.setattr(bus, "_bridge", bus.NullBridge())
    monkeypatch.setattr(bus, "user_is_away", lambda minutes: False)
    with safety._state_lock:
        safety._paused = False
        safety._pending.clear()
        safety._phone_sends.clear()
    yield t
    with safety._state_lock:
        safety._paused = False
        safety._pending.clear()
        safety._phone_sends.clear()


def make_junction(link: Path, target: Path) -> bool:
    import subprocess

    try:
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, timeout=20)
    except Exception:
        return False
    return r.returncode == 0 and link.exists()
