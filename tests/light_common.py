"""Shared helpers for the light-helper tests (clipboard, documents, focus, night, contacts, panels).

Not a test module. ``qapp`` gives a real QApplication on Qt's offscreen platform (tests/conftest.py sets it),
``run_in_thread`` runs a tool on a worker thread while the main thread pumps Qt events (that is how tools run
in the real app), and ``probe`` sends a call through the REAL safety gate and resolves any approval card.
"""
from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bus  # noqa: E402
import safety  # noqa: E402

OWNER = 4242                                       # tests/test_tools_common.py's tree fixture uses this owner id


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
    app.processEvents()


def ctx(source: str = "chat", sender: Optional[int] = None, tainted: bool = False) -> bus.TaskContext:
    c = bus.TaskContext(source=source, sender_id=sender)
    c.tainted = tainted
    return c


def phone_ctx(tainted: bool = False) -> bus.TaskContext:
    return ctx("telegram", OWNER, tainted)


def run_in_thread(fn: Callable[[], Any], app: Any, timeout: float = 5.0) -> Any:
    """Call fn on a worker thread, pumping the Qt event loop here, like a tool running under safety.execute."""
    out: dict = {}

    def target() -> None:
        try:
            out["r"] = fn()
        except BaseException as e:               # noqa: BLE001 - re-raised below
            out["e"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    end = time.time() + timeout
    while t.is_alive() and time.time() < end:
        app.processEvents()
        time.sleep(0.005)
    t.join(0.2)
    if t.is_alive():
        raise AssertionError("the worker thread did not finish")
    if "e" in out:
        raise out["e"]
    return out.get("r")


async def probe(name: str, args: dict, c: bus.TaskContext, *, approve: bool = False, via: str = "mascot",
                sender: Optional[int] = None):
    """Run a call through the real gate. Returns (ToolResult, approval request dict or None).

    If an approval card appears it is answered with ``approve`` (so a test never hangs for 5 minutes)."""
    cards: list = []
    bus.get_bridge().ask_approval.connect(cards.append)
    task = asyncio.create_task(safety.execute(name, args, c))
    for _ in range(300):
        if cards or task.done():
            break
        await asyncio.sleep(0.01)
    if cards:
        assert safety.resolve_approval(cards[0]["id"], approve, via, sender)
    res = await asyncio.wait_for(task, 15)
    return res, (cards[0] if cards else None)
