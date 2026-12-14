"""Smoke tests for the contract files (bus, tools registry, config, secrets_store)."""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import bus  # noqa: E402
import config  # noqa: E402
import tools  # noqa: E402
from tools import Tier, ToolResult, tool  # noqa: E402


def test_config_loads_and_expands_folders():
    cfg = config.load_config()
    assert cfg["brain"]["local"]["model"] == "llama3.2:3b"
    assert all(p.is_absolute() for p in config.allowed_folders())
    assert config.owner_id() == 0 or config.owner_id() > 0


def test_task_context_and_source_validation():
    t = bus.Task("hello", "telegram", sender_id=5)
    assert t.ctx.is_remote and not t.ctx.tainted and t.ctx.sender_id == 5
    assert not bus.Task("hi", "voice").ctx.is_remote
    with pytest.raises(ValueError):
        bus.Task("x", "email")


def test_tool_decorator_builds_schema_and_tiers():
    group = "contracts_test_only_group"  # unique: the registry is global and other suites register tools too

    @tool("contracts_demo", tier=Tier.SAFE, group=group, params={"level": "0-100"})
    def contracts_demo(level: int, label: Optional[str] = None, dry_run: bool = False) -> ToolResult:
        """Demo tool."""
        return ToolResult(True, "ok")

    try:
        spec = tools.get("contracts_demo")
        fn = spec.schema["function"]
        assert fn["parameters"]["required"] == ["level"]
        assert fn["parameters"]["properties"]["level"] == {"type": "integer", "description": "0-100"}
        assert fn["parameters"]["properties"]["label"]["type"] == "string"
        assert "dry_run" not in fn["parameters"]["properties"]
        assert tools.schemas([group]) == [spec.schema]
        with pytest.raises(ValueError):
            tool("contracts_demo", tier=Tier.SAFE, group=group)(lambda: None)
    finally:
        tools.REGISTRY.pop("contracts_demo", None)


def test_privacy_split():
    r = ToolResult(True, "resume_final.pdf, 212 KB", local_view="full text here")
    assert r.for_backend(cloud=True) == "resume_final.pdf, 212 KB"
    assert r.for_backend(cloud=False) == "full text here"
    assert ToolResult(True, "only cloud").for_backend(cloud=False) == "only cloud"


def test_load_all_skips_missing_modules():
    assert tools.load_all() == []  # nothing failed; absent modules are simply skipped


def test_null_bridge_signals():
    b = bus.NullBridge()
    seen = []
    b.state_changed.connect(seen.append)
    b.state_changed.emit("thinking")
    assert seen == ["thinking"]


def test_qt_bridge_signals_exist():
    from PySide6.QtCore import QCoreApplication

    app = QCoreApplication.instance() or QCoreApplication([])
    b = bus.Bridge()
    seen = []
    b.say.connect(seen.append)
    b.say.emit("hi")
    assert seen == ["hi"]
    del app


def test_submit_task_thread_safe():
    async def scenario():
        bus.core.loop = asyncio.get_running_loop()
        bus.core.queue = asyncio.Queue()
        fut = bus.submit_task(bus.Task("ping", "chat"))
        await asyncio.wrap_future(fut)
        got = await asyncio.wait_for(bus.core.queue.get(), 1)
        assert got.text == "ping"

    asyncio.run(scenario())


def test_notify_reaches_notifiers_and_survives_errors():
    calls = []
    bus.register_notifier(lambda title, text, opts: calls.append((title, text, opts["phone"])))
    bus.register_notifier(lambda *a: 1 / 0)
    bus.notify("water time", title="Reminder")
    assert calls[-1] == ("Reminder", "water time", "auto")


def test_user_idle_seconds_is_sane():
    assert 0 <= bus.user_idle_seconds() < 10 * 365 * 86400


def test_safety_keeps_the_pinned_signatures():
    """Other components call these by name; the real safety.py must keep the contract."""
    import inspect

    import safety

    assert inspect.iscoroutinefunction(safety.execute)
    assert list(inspect.signature(safety.execute).parameters) == ["name", "args", "ctx"]
    assert list(inspect.signature(safety.resolve_approval).parameters) == [
        "approval_id", "approved", "via", "sender_id"]
    assert list(inspect.signature(safety.set_paused).parameters) == ["paused", "reason"]
    assert list(inspect.signature(safety.clear_paused).parameters) == ["via"]
    assert list(inspect.signature(safety.is_paused).parameters) == []


def test_task_context_capability_limits_default_to_no_limit():
    """allowed_tools None = the rule fast path (no limit); private False. Only the brain sets them."""
    ctx = bus.TaskContext(source="chat")
    assert ctx.allowed_tools is None and ctx.private is False
    t = bus.Task("hi", "voice")
    assert t.ctx.allowed_tools is None and t.ctx.private is False
    assert bus.TaskContext(source="chat", sender_id=1, task_id="x", tainted=True, counters={"a": 1}).private is False


def test_tool_spec_mutates_data_defaults_false_and_the_decorator_passes_it_on():
    group = "contracts_test_only_group_md"

    @tool("contracts_md_on", tier=Tier.SAFE, group=group, mutates_data=True)
    def contracts_md_on() -> ToolResult:
        return ToolResult(True, "ok")

    @tool("contracts_md_off", tier=Tier.SAFE, group=group)
    def contracts_md_off() -> ToolResult:
        return ToolResult(True, "ok")

    try:
        assert tools.get("contracts_md_on").mutates_data is True
        assert tools.get("contracts_md_off").mutates_data is False
    finally:
        tools.REGISTRY.pop("contracts_md_on", None)
        tools.REGISTRY.pop("contracts_md_off", None)


def test_safety_exposes_the_persistent_kill_switch_api():
    import inspect

    import safety

    assert list(inspect.signature(safety.load_persisted_pause).parameters) == []
    assert list(inspect.signature(safety.pause_reason).parameters) == []
    assert list(inspect.signature(safety.audit_refusal).parameters) == ["name", "args", "ctx", "reason"]
    assert safety.PAUSE_FILE == "paused.json"
