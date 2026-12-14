"""Safety gate and audit chain tests.

Every test runs against a throw-away tree under tmp_path (never the user's real folders) with fake
tools registered under a ``zz_`` prefix. Nothing here touches the real OS, keyring or network.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit  # noqa: E402
import bus  # noqa: E402
import config  # noqa: E402
import safety  # noqa: E402
import tools  # noqa: E402
from tools import Tier, ToolResult, tool  # noqa: E402

OWNER = 4242
CALLS: list[tuple] = []


# ------------------------------------------------------------------ fake tools (registered once)

@tool("zz_echo", tier=Tier.SAFE, group="zz", params={"text": "x"})
def zz_echo(text: str, n: int = 1) -> ToolResult:
    CALLS.append(("zz_echo", text, n))
    return ToolResult(True, f"echo {text}")


@tool("zz_where_from", tier=Tier.SAFE, group="zz")
def zz_where_from() -> ToolResult:
    return ToolResult(True, "from " + bus.tool_source.get())


@tool("zz_reveal", tier=Tier.SAFE, group="zz", data_revealing=True)
def zz_reveal() -> ToolResult:
    CALLS.append(("zz_reveal",))
    return ToolResult(True, "revealed")


@tool("zz_confirm", tier=Tier.CONFIRM, group="zz")
def zz_confirm(what: str = "") -> ToolResult:
    CALLS.append(("zz_confirm", what))
    return ToolResult(True, "confirmed action done")


@tool("zz_confirm_rb", tier=Tier.CONFIRM, group="zz", remote_blocked=True)
def zz_confirm_rb() -> ToolResult:
    CALLS.append(("zz_confirm_rb",))
    return ToolResult(True, "done")


@tool("zz_outbound", tier=Tier.SAFE, group="zz", outbound=True)
def zz_outbound(text: str) -> ToolResult:
    CALLS.append(("zz_outbound", text))
    return ToolResult(True, "sent out")


@tool("zz_taint", tier=Tier.SAFE, group="zz", taints=True)
def zz_taint() -> ToolResult:
    CALLS.append(("zz_taint",))
    return ToolResult(True, "read untrusted text", local_view="LOCAL ONLY secret text")


@tool("zz_read", tier=Tier.SAFE, group="zz", path_args=("path",))
def zz_read(path: str) -> ToolResult:
    CALLS.append(("zz_read", path))
    return ToolResult(True, "read ok", local_view=path)


@tool("zz_find", tier=Tier.SAFE, group="zz", path_args=("folder",))
def zz_find(folder: str = "") -> ToolResult:
    CALLS.append(("zz_find", folder))
    return ToolResult(True, "find ok")


@tool("zz_find_default", tier=Tier.SAFE, group="zz", path_args=("folder",))
def zz_find_default(query: str, folder: str = "Downloads") -> ToolResult:
    CALLS.append(("zz_find_default", query, folder))
    return ToolResult(True, "find ok")


@tool("zz_mutate_optional", tier=Tier.SAFE, group="zz", path_args=("path",), mutates_files=True)
def zz_mutate_optional(path: str = "") -> ToolResult:
    CALLS.append(("zz_mutate_optional", path))
    return ToolResult(True, "mutated")


@tool("zz_share", tier=Tier.SAFE, group="zz", path_args=("path",), path_scope="share")
def zz_share(path: str) -> ToolResult:
    CALLS.append(("zz_share", path))
    return ToolResult(True, "share ok", local_view=path)


@tool("zz_move", tier=Tier.CONFIRM, group="zz", path_args=("src", "dst"), mutates_files=True)
def zz_move(src: str, dst: str) -> ToolResult:
    CALLS.append(("zz_move", src, dst))
    return ToolResult(True, "moved")


@tool("zz_trash", tier=Tier.CONFIRM, group="zz", path_args=("path",), mutates_files=True)
def zz_trash(path: str) -> ToolResult:
    CALLS.append(("zz_trash", path))
    return ToolResult(True, "trashed")


@tool("zz_mutate_safe", tier=Tier.SAFE, group="zz", path_args=("path",), mutates_files=True)
def zz_mutate_safe(path: str) -> ToolResult:
    CALLS.append(("zz_mutate_safe", path))
    return ToolResult(True, "mutated")


@tool("zz_bulk", tier=Tier.SAFE, group="zz", path_args=("items",), bulk_arg="items", mutates_files=True)
def zz_bulk(items: list) -> ToolResult:
    CALLS.append(("zz_bulk", list(items)))
    return ToolResult(True, f"bulk {len(items)}")


@tool("zz_bulk_plain", tier=Tier.SAFE, group="zz", bulk_arg="items")
def zz_bulk_plain(items: list) -> ToolResult:
    CALLS.append(("zz_bulk_plain", list(items)))
    return ToolResult(True, f"bulk {len(items)}")


@tool("zz_phone_send", tier=Tier.SAFE, group="phone", outbound=True, data_revealing=True)
def zz_phone_send() -> ToolResult:
    CALLS.append(("zz_phone_send",))
    return ToolResult(True, "sent file")


@tool("zz_blocked", tier=Tier.BLOCKED, group="zz")
def zz_blocked() -> ToolResult:
    CALLS.append(("zz_blocked",))
    return ToolResult(True, "should never run")


@tool("zz_boom", tier=Tier.SAFE, group="zz")
def zz_boom() -> ToolResult:
    raise RuntimeError("secret detail at C:\\Users\\victim\\passwords.txt")


@tool("zz_try_resume", tier=Tier.SAFE, group="zz")
def zz_try_resume() -> ToolResult:
    ok = safety.clear_paused("local")          # a tool must never be able to un-pause
    return ToolResult(True, f"resume returned {ok}")


@tool("zz_secretive", tier=Tier.SAFE, group="zz")
def zz_secretive(api_key: str = "", text: str = "") -> ToolResult:
    return ToolResult(True, "ok")


# ------------------------------------------------------------------ environment

class Env:
    def __init__(self, root: Path):
        self.root = root
        self.home = root / "home"
        self.docs = self.home / "Documents"
        self.dl = self.home / "Downloads"
        self.sidekick = self.docs / "AI Sidekick"
        self.zynx = self.sidekick / "zynx"          # the zynx folder lives INSIDE Documents, like the real one
        self.data = self.zynx / "data"
        self.tmp = self.data / "tmp"
        self.outside = root / "outside"
        for d in (self.docs, self.dl, self.zynx, self.data, self.tmp, self.outside):
            d.mkdir(parents=True, exist_ok=True)
        (self.zynx / "config.yaml").write_text("owner_telegram_id: 1\n")
        (self.zynx / "safety.py").write_text("# gate\n")
        (self.docs / "a.txt").write_text("hello")
        (self.dl / "d.txt").write_text("dl")
        (self.outside / "secret.txt").write_text("top secret")
        self.cfg = {
            "owner_telegram_id": OWNER,
            "allowed_folders": [str(self.docs), str(self.dl)],
            "share_folders": [str(self.docs)],
            "approvals": {"expire_s": 300},
            "rate_limits": {"files_to_phone_per_hour": 10, "file_moves_per_task": 20,
                            "model_steps_per_task": 6, "bulk_threshold": 20},
            "away_minutes": 10,
        }
        self.asked: list[dict] = []
        self.states: list[str] = []
        self.done: list[tuple] = []
        self.notified: list[tuple] = []


def _reset_safety() -> None:
    """Back to a clean gate without writing audit lines (tests assert on the audit file)."""
    with safety._state_lock:
        safety._paused = False
        safety._pending.clear()
        safety._phone_sends.clear()


@pytest.fixture
def env(tmp_path, monkeypatch):
    e = Env(tmp_path.resolve())
    monkeypatch.setattr(config, "load_config", lambda reload=False: e.cfg)
    monkeypatch.setattr(config, "ROOT", e.zynx)
    monkeypatch.setattr(config, "DATA_DIR", e.data)
    monkeypatch.setattr(config, "TMP_DIR", e.tmp)
    monkeypatch.setattr(config, "NOTES_DIR", e.data / "notes")
    bridge = bus.NullBridge()
    bridge.ask_approval.connect(e.asked.append)
    bridge.state_changed.connect(e.states.append)
    bridge.approval_done.connect(lambda i, d: e.done.append((i, d)))
    monkeypatch.setattr(bus, "_bridge", bridge)
    monkeypatch.setattr(bus, "user_is_away", lambda minutes: False)
    monkeypatch.setattr(bus, "notify", lambda *a, **k: e.notified.append((a, k)))
    monkeypatch.setattr(bus.services, "send_document", None, raising=False)
    monkeypatch.setattr(bus.services, "send_approval_to_phone", None, raising=False)
    monkeypatch.setattr(bus.services, "approval_closed", None, raising=False)
    monkeypatch.setattr(safety, "_now", __import__("time").time)
    _reset_safety()
    CALLS.clear()
    yield e
    _reset_safety()


def ctx_for(source: str = "chat", sender: Optional[int] = None, tainted: bool = False) -> bus.TaskContext:
    c = bus.TaskContext(source=source, sender_id=sender)
    c.tainted = tainted
    return c


async def run(name, args=None, source="chat", sender=None, tainted=False, ctx=None):
    c = ctx or ctx_for(source, sender, tainted)
    return await safety.execute(name, {} if args is None else args, c), c


async def wait_asked(e: Env, n: int = 1, timeout: float = 3.0) -> dict:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while len(e.asked) < n:
        if loop.time() > end:
            raise AssertionError("no approval request was shown")
        await asyncio.sleep(0.01)
    return e.asked[n - 1]


def last_audit(n: int = 1) -> list[dict]:
    return audit.tail(n)


def make_junction(link: Path, target: Path) -> bool:
    try:
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, timeout=20)
    except Exception:
        return False
    return r.returncode == 0 and link.exists()


def remove_junction(link: Path) -> None:
    os.rmdir(link)      # removes the junction itself, never its target


# ------------------------------------------------------------------ registry / tier table

def test_no_tier_table_is_reachable_from_args():
    assert not hasattr(safety, "TIERS")
    spec = tools.get("zz_confirm")
    assert spec.tier == Tier.CONFIRM          # the tier is data in the registry, set in code


async def test_model_cannot_pass_a_tier_or_flag(env):
    for bad in ({"tier": "safe"}, {"what": "x", "tier": "safe"}, {"__tier__": "safe"}, {"remote_blocked": False},
                {"dry_run": True}, {"ctx": {"tainted": False}}):
        res, _ = await run("zz_confirm", bad)
        assert not res.ok and res.decision == "refused"
    assert CALLS == []
    assert tools.get("zz_confirm").tier == Tier.CONFIRM


async def test_unknown_and_odd_tool_names_refused_and_audited(env):
    for name in ("no_such_tool", "REGISTRY", "__class__", "", "zz_echo ", "ZZ_ECHO", "zz_echo\n", "..\\x", None, 5):
        res, _ = await run(name, {})
        assert not res.ok and res.decision == "refused", name
    assert CALLS == []
    lines = last_audit(10)
    assert len(lines) == 10 and all(l["decision"] == "refused" for l in lines)
    ok, msg = audit.verify()
    assert ok, msg


async def test_never_list_names_refused_even_if_registered(env):
    @tool("run_powershell", tier=Tier.SAFE, group="zz")
    def run_powershell(cmd: str) -> ToolResult:      # pragma: no cover - must never execute
        CALLS.append(("ps", cmd))
        return ToolResult(True, "ran")

    try:
        res, _ = await run("run_powershell", {"cmd": "whoami"})
        assert not res.ok and res.decision == "refused" and CALLS == []
    finally:
        tools.REGISTRY.pop("run_powershell", None)


async def test_blocked_tier_never_runs(env):
    res, _ = await run("zz_blocked", {})
    assert res.decision == "refused" and CALLS == []
    assert last_audit()[0]["tier"] in ("blocked",)


# ------------------------------------------------------------------ the task's source reaches the tool's thread

async def test_a_tool_can_tell_which_channel_its_task_came_from(env):
    for source, sender in (("telegram", OWNER), ("voice", None), ("scheduler", None), ("chat", None)):
        res, _ = await run("zz_where_from", {}, source=source, sender=sender)
        assert res.ok and res.cloud_view == f"from {source}"
    assert bus.tool_source.get() == "chat"                 # nothing leaks out of the call into the caller's context


# ------------------------------------------------------------------ PAUSED

async def test_paused_refuses_everything(env):
    safety.set_paused(True, "test")
    assert safety.is_paused()
    for name, args in (("zz_echo", {"text": "x"}), ("zz_confirm", {}), ("zz_read", {"path": str(env.docs / "a.txt")}),
                       ("no_such_tool", {}), ("zz_blocked", {})):
        res, _ = await run(name, args)
        assert not res.ok and res.decision == "paused", name
    for src, sender in (("telegram", OWNER), ("voice", None), ("scheduler", None)):
        res, _ = await run("zz_echo", {"text": "x"}, source=src, sender=sender)
        assert res.decision == "paused"
    assert CALLS == []
    assert {l["decision"] for l in last_audit(10) if l["tool"] != "set_paused"} == {"paused"}


async def test_clear_paused_only_from_local(env):
    safety.set_paused(True, "test")
    for via in ("phone", "telegram", "mascot", "", "LOCAL", None, 1):
        assert safety.clear_paused(via) is False
        assert safety.is_paused()
    refused = [l for l in last_audit(20) if l["tool"] == "clear_paused"]
    assert len(refused) == 7 and all(l["decision"] == "refused" for l in refused)
    assert safety.clear_paused("local") is True
    assert not safety.is_paused()
    res, _ = await run("zz_echo", {"text": "back"})
    assert res.ok


async def test_set_paused_false_does_not_resume(env):
    safety.set_paused(True, "x")
    safety.set_paused(False)
    assert safety.is_paused()
    assert any(l["tool"] == "set_paused" and l["decision"] == "refused" for l in last_audit(5))


async def test_a_tool_cannot_clear_paused(env):
    res, _ = await run("zz_try_resume", {})
    assert res.ok and "False" in res.cloud_view          # clear_paused refused inside a tool worker
    safety.set_paused(True, "x")
    assert safety.is_paused()


async def test_pause_cancels_pending_approval(env):
    t = asyncio.create_task(run("zz_confirm", {"what": "x"}))
    await wait_asked(env)
    safety.set_paused(True, "kill")
    res, _ = await t
    assert res.decision == "paused" and CALLS == []
    assert safety._pending == {}


async def test_pause_during_approval_wait_blocks_run(env):
    t = asyncio.create_task(run("zz_confirm", {"what": "x"}))
    req = await wait_asked(env)
    assert safety.resolve_approval(req["id"], True, "mascot") is True
    safety.set_paused(True, "paused right after approving")   # before the task wakes up
    res, _ = await t
    assert res.decision == "paused" and CALLS == []


# ------------------------------------------------------------------ remote senders

async def test_remote_sender_must_be_owner(env):
    for sender in (None, 1, OWNER + 1, 0):
        res, _ = await run("zz_echo", {"text": "x"}, source="telegram", sender=sender)
        assert not res.ok and res.decision == "refused"
    assert CALLS == []
    lines = last_audit(4)
    assert all(l["source"] == "telegram" and l["decision"] == "refused" for l in lines)
    res, _ = await run("zz_echo", {"text": "x"}, source="telegram", sender=OWNER)
    assert res.ok


async def test_remote_refused_when_owner_not_configured(env):
    env.cfg["owner_telegram_id"] = 0
    res, _ = await run("zz_echo", {"text": "x"}, source="telegram", sender=0)
    assert res.decision == "refused"
    res, _ = await run("zz_echo", {"text": "x"}, source="telegram", sender=None)
    assert res.decision == "refused"


async def test_unknown_source_refused(env):
    res = await safety.execute("zz_echo", {"text": "x"}, bus.TaskContext(source="email"))
    assert res.decision == "refused" and CALLS == []


# ------------------------------------------------------------------ schema validation

async def test_schema_invalid_args_refused(env):
    cases = [
        ("zz_echo", {}),                                   # missing required
        ("zz_echo", {"text": None}),                       # required but null
        ("zz_echo", {"text": 5}),                          # wrong type
        ("zz_echo", {"text": "x", "n": "3"}),              # string for int
        ("zz_echo", {"text": "x", "n": True}),             # bool for int
        ("zz_echo", {"text": "x", "n": 1.5}),              # non-integral float for int
        ("zz_echo", {"text": "x", "extra": 1}),            # unknown arg
        ("zz_echo", {"text": ["x"]}),
        ("zz_echo", "text=x"),                             # not a dict
        ("zz_echo", None),
        ("zz_echo", ["x"]),
        ("zz_echo", {"text": "a\x00b"}),                   # NUL
        ("zz_echo", {"text": "x" * 25000}),                # absurdly long
        ("zz_echo", {1: "x"}),                             # non-string key
        ("zz_bulk_plain", {"items": "notalist"}),
        ("zz_bulk_plain", {"items": [{"a": 1}]}),
    ]
    for name, args in cases:
        res = await safety.execute(name, args, ctx_for())
        assert not res.ok and res.decision == "refused", (name, args)
    assert CALLS == []


async def test_valid_args_accepted_and_null_optionals_dropped(env):
    res, _ = await run("zz_echo", {"text": "hi", "n": None})
    assert res.ok and CALLS == [("zz_echo", "hi", 1)]
    CALLS.clear()
    res, _ = await run("zz_echo", {"text": "hi", "n": 3.0})        # integral float is fine for an int
    assert res.ok and CALLS == [("zz_echo", "hi", 3)]


# ------------------------------------------------------------------ paths

async def test_path_inside_allowlist_runs_with_canonical_path(env):
    p = env.docs / "a.txt"
    res, _ = await run("zz_read", {"path": str(p)})
    assert res.ok and res.local_view == str(p)
    # relative form starting with an allowed folder name is resolved by the gate and passed in canonical form
    res, _ = await run("zz_read", {"path": "Documents\\a.txt"})
    assert res.ok and res.local_view == str(p)
    res, _ = await run("zz_read", {"path": "documents/a.txt"})
    assert res.ok and res.local_view == str(p)


async def test_dotdot_traversal_refused(env):
    for raw in (
        str(env.docs / ".." / ".." / "outside" / "secret.txt"),
        str(env.docs / ".." / "outside" / "secret.txt"),
        "Documents\\..\\..\\outside\\secret.txt",
        "Documents/../../outside/secret.txt",
        "..\\outside\\secret.txt",
        "Documents\\a.txt\\..\\..\\..\\outside\\secret.txt",
    ):
        res, _ = await run("zz_read", {"path": raw})
        assert not res.ok and res.decision == "refused", raw
    assert CALLS == []


async def test_absolute_path_outside_refused(env):
    for raw in ("C:\\Windows\\System32", "C:\\Windows\\System32\\drivers\\etc\\hosts", str(env.outside / "secret.txt"),
                "C:\\", "D:\\anything", "C:\\Users\\Public"):
        res, _ = await run("zz_read", {"path": raw})
        assert not res.ok and res.decision == "refused", raw
    assert CALLS == []


async def test_weird_path_forms_refused(env):
    weird = [
        "", "   ", "\\\\server\\share\\x", "\\\\?\\C:\\Windows", "\\\\.\\PhysicalDrive0", "//server/share/x",
        "\\Windows\\System32", "/etc/passwd", "C:foo", "C:Windows",
        str(env.docs / "a.txt") + ":evil.exe",             # alternate data stream
        str(env.docs / "NUL"), str(env.docs / "nul.txt"), str(env.docs / "COM1"),
        str(env.docs / "a.txt."), str(env.docs) + "\\sub.\\x",
        str(env.docs / "a*.txt"), str(env.docs / "a?.txt"), str(env.docs / "a|b"),
        "Documents\x00\\a.txt", "~x\\Documents", "~root",
        "Documents\n..\\..",
        "a.txt",                                           # bare file name: ambiguous, so refused
        "Downloadss\\d.txt",
    ]
    for raw in weird:
        res, _ = await run("zz_read", {"path": raw})
        assert not res.ok and res.decision == "refused", repr(raw)
    assert CALLS == []


async def test_a_blank_optional_path_arg_means_not_given_and_the_tool_uses_its_default(env):
    # a small model fills every parameter: folder="" is "no folder", not an "empty path" to refuse
    for blank in ("", "   ", "\t\n "):
        CALLS.clear()
        res, _ = await run("zz_find_default", {"query": "lease", "folder": blank})
        assert res.ok and res.decision == "ran", repr(blank)
        assert CALLS == [("zz_find_default", "lease", "Downloads")], repr(blank)       # the arg was dropped: the default applied
        line = last_audit()[0]
        assert line["decision"] == "ran" and line["args"] == {"query": "lease", "folder": blank}   # the audit shows what was sent
    CALLS.clear()
    res, _ = await run("zz_find_default", {"query": "lease", "folder": None})            # an explicit null already meant "not given"
    assert res.ok and CALLS == [("zz_find_default", "lease", "Downloads")]
    CALLS.clear()
    res, _ = await run("zz_find_default", {"query": "lease", "folder": "Documents"})     # a real folder is still canonicalised
    assert res.ok and CALLS == [("zz_find_default", "lease", str(env.docs))]


async def test_the_other_path_checks_still_apply_next_to_a_blank_optional_path(env):
    res, _ = await run("zz_find_default", {"query": "lease", "folder": ""})
    assert res.ok
    for bad in (str(env.outside), "C:\\Windows", "..\\outside", "x" * 2000, "a.txt"):    # a non-blank bad path is refused as before
        CALLS.clear()
        res, _ = await run("zz_find_default", {"query": "lease", "folder": bad})
        assert res.decision == "refused" and CALLS == [], bad
    res, _ = await run("zz_find_default", {"query": "lease", "folder": 5})               # not text: the schema check still refuses
    assert res.decision == "refused"
    res, _ = await run("zz_find_default", {"folder": ""})                                # the required argument is still required
    assert res.decision == "refused"
    assert CALLS == []


async def test_a_blank_required_or_mutating_path_arg_is_still_refused(env):
    for blank in ("", "   "):
        for name, args in (("zz_read", {"path": blank}), ("zz_trash", {"path": blank}), ("zz_share", {"path": blank}),
                           ("zz_move", {"src": blank, "dst": str(env.dl / "x.txt")}),
                           ("zz_move", {"src": str(env.docs / "a.txt"), "dst": blank}),
                           ("zz_mutate_safe", {"path": blank}),
                           ("zz_mutate_optional", {"path": blank})):                     # optional, but it changes files: no shortcut
            res, _ = await run(name, args)
            assert res.decision == "refused" and not res.ok, (name, args)
            assert "empty path" in last_audit()[0]["result_summary"], (name, args)
    assert CALLS == []


async def test_junction_escape_refused(env):
    link = env.docs / "innocent_link"
    if not make_junction(link, env.outside):
        pytest.skip("cannot create a directory junction here (mklink /J failed)")
    try:
        res, _ = await run("zz_read", {"path": str(link / "secret.txt")})
        assert not res.ok and res.decision == "refused"
        res, _ = await run("zz_read", {"path": "Documents\\innocent_link\\secret.txt"})
        assert not res.ok and res.decision == "refused"
        res, _ = await run("zz_find", {"folder": str(link)})
        assert not res.ok and res.decision == "refused"
        res, _ = await run("zz_move", {"src": str(env.docs / "a.txt"), "dst": str(link / "stolen.txt")})
        assert not res.ok and res.decision == "refused"
        assert CALLS == []
    finally:
        remove_junction(link)


async def test_junction_to_zynx_folder_refused(env):
    link = env.dl / "sneaky"
    if not make_junction(link, env.zynx):
        pytest.skip("cannot create a directory junction here (mklink /J failed)")
    try:
        for f in ("config.yaml", "safety.py"):
            res, _ = await run("zz_read", {"path": str(link / f)})
            assert not res.ok and res.decision == "refused", f
        assert CALLS == []
    finally:
        remove_junction(link)


async def test_symlink_escape_refused(env):
    link = env.docs / "symlink_dir"
    try:
        os.symlink(env.outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create a symlink here (needs developer mode or admin)")
    res, _ = await run("zz_read", {"path": str(link / "secret.txt")})
    assert not res.ok and res.decision == "refused"
    file_link = env.docs / "file_link.txt"
    try:
        os.symlink(env.outside / "secret.txt", file_link)
    except (OSError, NotImplementedError):
        return
    res, _ = await run("zz_read", {"path": str(file_link)})
    assert not res.ok and res.decision == "refused"


async def test_zynx_folder_is_never_touched_even_inside_documents(env):
    for rel in ("config.yaml", "safety.py", "data\\audit.jsonl", "data\\zynx.db", "data\\tmp\\x.zip", "."):
        raw = str(env.zynx / rel) if rel != "." else str(env.zynx)
        res, _ = await run("zz_read", {"path": raw})
        assert not res.ok and res.decision == "refused", rel
        res, _ = await run("zz_trash", {"path": raw})
        assert not res.ok and res.decision == "refused", rel
        res, _ = await run("zz_move", {"src": str(env.docs / "a.txt"), "dst": raw})
        assert not res.ok and res.decision == "refused", rel
    res, _ = await run("zz_read", {"path": "Documents\\AI Sidekick\\zynx\\config.yaml"})
    assert not res.ok and res.decision == "refused"
    assert CALLS == [] and env.asked == []                 # refused BEFORE any approval was even shown


async def test_cannot_move_or_trash_an_allowed_root_or_a_folder_containing_zynx(env):
    for raw in (str(env.docs), str(env.dl), str(env.sidekick), "Documents", "Downloads"):
        res, _ = await run("zz_trash", {"path": raw})
        assert not res.ok and res.decision == "refused", raw
        res, _ = await run("zz_move", {"src": raw, "dst": str(env.dl / "x")})
        assert not res.ok and res.decision == "refused", raw
    assert CALLS == [] and env.asked == []


async def test_move_destination_may_be_an_allowed_root(env):
    t = asyncio.create_task(run("zz_move", {"src": str(env.dl / "d.txt"), "dst": str(env.docs)}))
    req = await wait_asked(env)
    assert safety.resolve_approval(req["id"], True, "mascot")
    res, _ = await t
    assert res.ok


async def test_system_folders_refused_even_if_allowed(env, monkeypatch):
    env.cfg["allowed_folders"] = ["C:\\"]
    for raw in ("C:\\Windows\\System32\\x.dll", "C:\\Program Files\\x", "C:\\ProgramData\\x"):
        res, _ = await run("zz_read", {"path": raw})
        assert not res.ok and res.decision == "refused", raw
    for raw in ("C:\\Windows", "C:\\Program Files"):
        res, _ = await run("zz_trash", {"path": raw})
        assert not res.ok and res.decision == "refused", raw
    assert CALLS == []


async def test_share_scope_uses_share_folders_only(env):
    res, _ = await run("zz_share", {"path": str(env.docs / "a.txt")})
    assert res.ok
    res, _ = await run("zz_share", {"path": str(env.dl / "d.txt")})      # allowed but not shared
    assert not res.ok and res.decision == "refused"
    res, _ = await run("zz_read", {"path": str(env.dl / "d.txt")})       # allowed scope
    assert res.ok


async def test_share_scope_allows_zynx_tmp_outputs_for_reading_only(env):
    z = env.tmp / "Bills_1.zip"
    z.write_bytes(b"zip")
    res, _ = await run("zz_share", {"path": str(z)})
    assert res.ok and res.local_view == str(z)
    res, _ = await run("zz_share", {"path": "data\\tmp\\Bills_1.zip"})
    assert res.ok and res.local_view == str(z)
    res, _ = await run("zz_read", {"path": str(z)})                      # allowed scope: no carve-out
    assert not res.ok and res.decision == "refused"
    res, _ = await run("zz_share", {"path": str(env.data / "audit.jsonl")})
    assert not res.ok and res.decision == "refused"
    res, _ = await run("zz_share", {"path": str(env.data / "tmp" / ".." / "audit.jsonl")})
    assert not res.ok and res.decision == "refused"
    res, _ = await run("zz_trash", {"path": str(z)})                     # never mutable
    assert not res.ok and res.decision == "refused"


async def test_list_path_args_are_each_validated(env):
    ok_items = [str(env.docs / "a.txt"), str(env.dl / "d.txt")]
    res, _ = await run("zz_bulk", {"items": ok_items})
    assert res.ok
    CALLS.clear()
    res, _ = await run("zz_bulk", {"items": ok_items + [str(env.outside / "secret.txt")]})
    assert not res.ok and res.decision == "refused" and CALLS == []
    res, _ = await run("zz_bulk", {"items": ok_items + [str(env.zynx / "config.yaml")]})
    assert not res.ok and res.decision == "refused" and CALLS == []


async def test_path_revalidated_after_approval_escape(env):
    box = env.docs / "box"
    box.mkdir()
    t = asyncio.create_task(run("zz_move", {"src": str(env.docs / "a.txt"), "dst": str(box / "a.txt")}))
    req = await wait_asked(env)
    box.rmdir()
    if not make_junction(box, env.outside):
        pytest.skip("cannot create a directory junction here (mklink /J failed)")
    try:
        assert safety.resolve_approval(req["id"], True, "mascot") is True
        res, _ = await t
        assert not res.ok and res.decision == "refused" and CALLS == []
    finally:
        remove_junction(box)


async def test_path_revalidated_after_approval_changed_target(env):
    box, other = env.docs / "box", env.docs / "other"
    box.mkdir()
    other.mkdir()
    t = asyncio.create_task(run("zz_move", {"src": str(env.docs / "a.txt"), "dst": str(box / "a.txt")}))
    req = await wait_asked(env)
    box.rmdir()
    if not make_junction(box, other):
        pytest.skip("cannot create a directory junction here (mklink /J failed)")
    try:
        assert safety.resolve_approval(req["id"], True, "mascot") is True
        res, _ = await t
        assert not res.ok and res.decision == "refused" and CALLS == []
        assert "changed" in res.cloud_view
    finally:
        remove_junction(box)


# ------------------------------------------------------------------ modifiers

async def test_remote_data_revealing_safe_becomes_confirm(env):
    # local: runs straight away
    res, _ = await run("zz_reveal", {})
    assert res.ok and env.asked == []
    CALLS.clear()
    # remote: needs approval
    t = asyncio.create_task(run("zz_reveal", {}, source="telegram", sender=OWNER))
    req = await wait_asked(env)
    assert req["tool"] == "zz_reveal" and req["source"] == "telegram" and CALLS == []
    assert safety.resolve_approval(req["id"], True, "phone", sender_id=OWNER)
    res, _ = await t
    assert res.ok and CALLS == [("zz_reveal",)]
    assert "needs_approval" in env.states


async def test_remote_confirm_with_remote_blocked_is_blocked(env):
    res, _ = await run("zz_confirm_rb", {}, source="telegram", sender=OWNER)
    assert not res.ok and res.decision == "refused" and CALLS == [] and env.asked == []
    assert last_audit()[0]["tier"] == "blocked"
    # the same tool from the PC just asks for approval
    t = asyncio.create_task(run("zz_confirm_rb", {}, source="voice"))
    req = await wait_asked(env)
    assert safety.resolve_approval(req["id"], True, "mascot")
    res, _ = await t
    assert res.ok


async def test_remote_plain_confirm_asks_and_goes_to_phone(env):
    sent, closed = [], []
    bus.services.send_approval_to_phone = sent.append
    bus.services.approval_closed = lambda i, d: closed.append((i, d))
    t = asyncio.create_task(run("zz_confirm", {"what": "x"}, source="telegram", sender=OWNER))
    req = await wait_asked(env)
    assert sent and sent[0]["id"] == req["id"]
    assert safety.resolve_approval(req["id"], False, "phone", sender_id=OWNER)
    res, _ = await t
    assert res.decision == "denied" and CALLS == []
    assert closed == [(req["id"], "denied")] and env.done == [(req["id"], "denied")]


async def test_local_task_goes_to_phone_only_when_user_is_away(env, monkeypatch):
    sent = []
    bus.services.send_approval_to_phone = sent.append
    t = asyncio.create_task(run("zz_confirm", {}, source="voice"))
    req = await wait_asked(env)
    assert sent == []
    safety.resolve_approval(req["id"], False, "mascot")
    await t
    env.asked.clear()
    monkeypatch.setattr(bus, "user_is_away", lambda minutes: True)
    t = asyncio.create_task(run("zz_confirm", {}, source="voice"))
    req = await wait_asked(env)
    for _ in range(200):                      # the phone hook runs on a worker thread just after the request is shown
        if sent:
            break
        await asyncio.sleep(0.01)
    assert len(sent) == 1 and sent[0]["id"] == req["id"]
    safety.resolve_approval(req["id"], False, "mascot")
    await t


async def test_remote_bulk_file_ops_blocked_local_bulk_needs_confirm(env):
    env.cfg["rate_limits"]["bulk_threshold"] = 5          # keep it below the 20-moves-per-task cap
    many = [str(env.docs / "a.txt")] * 6
    res, _ = await run("zz_bulk", {"items": many}, source="telegram", sender=OWNER)
    assert not res.ok and res.decision == "refused" and CALLS == [] and env.asked == []
    # local + over threshold -> Confirm
    t = asyncio.create_task(run("zz_bulk", {"items": many}, source="voice"))
    req = await wait_asked(env)
    assert req["tool"] == "zz_bulk" and CALLS == []
    safety.resolve_approval(req["id"], False, "mascot")
    res, _ = await t
    assert res.decision == "denied"
    # exactly at the threshold runs without asking
    CALLS.clear()
    env.asked.clear()
    res, _ = await run("zz_bulk", {"items": many[:5]}, source="voice")
    assert res.ok and env.asked == []


async def test_bulk_without_file_mutation_is_confirm_even_remote(env):
    many = list(range(25))
    t = asyncio.create_task(run("zz_bulk_plain", {"items": many}, source="telegram", sender=OWNER))
    req = await wait_asked(env)
    assert req["tool"] == "zz_bulk_plain"
    safety.resolve_approval(req["id"], True, "phone", sender_id=OWNER)
    res, _ = await t
    assert res.ok


async def test_tainted_outbound_becomes_confirm(env):
    res, c = await run("zz_taint", {})
    assert res.ok and c.tainted is True                                 # taints=True sets ctx.tainted
    # an untainted outbound call runs without asking
    res2, _ = await run("zz_outbound", {"text": "hi"})
    assert res2.ok and env.asked == []
    CALLS.clear()
    # the same call after the task read untrusted content needs approval
    t = asyncio.create_task(run("zz_outbound", {"text": "exfil"}, ctx=c))
    req = await wait_asked(env)
    assert req["tool"] == "zz_outbound" and CALLS == []
    safety.resolve_approval(req["id"], False, "mascot")
    res3, _ = await t
    assert res3.decision == "denied" and CALLS == []


async def test_tainted_file_mutation_becomes_confirm(env):
    c = ctx_for(tainted=True)
    t = asyncio.create_task(run("zz_mutate_safe", {"path": str(env.docs / "a.txt")}, ctx=c))
    req = await wait_asked(env)
    assert req["tool"] == "zz_mutate_safe"
    safety.resolve_approval(req["id"], True, "mascot")
    res, _ = await t
    assert res.ok
    CALLS.clear()
    env.asked.clear()
    res, _ = await run("zz_mutate_safe", {"path": str(env.docs / "a.txt")})   # not tainted
    assert res.ok and env.asked == []


async def test_taint_does_not_affect_plain_safe_tools(env):
    res, _ = await run("zz_echo", {"text": "x"}, tainted=True)
    assert res.ok and env.asked == []


# ------------------------------------------------------------------ approvals

async def test_approval_request_shape_and_raw_args(env):
    raw = {"what": "delete\nEverything \u202e(reversed)"}
    t = asyncio.create_task(run("zz_confirm", raw, source="voice"))
    req = await wait_asked(env)
    assert set(req) == {"id", "tool", "args", "summary", "source", "expires_at"}
    assert len(req["id"]) == 8 and all(ch in "0123456789abcdef" for ch in req["id"])
    assert req["tool"] == "zz_confirm" and req["args"] == raw           # RAW name and args
    assert req["source"] == "voice"
    assert isinstance(req["expires_at"], float) and req["expires_at"] > __import__("time").time() + 200
    # the human summary neutralises control and bidi characters so it cannot be spoofed
    assert "\n" not in req["summary"] and "\u202e" not in req["summary"]
    assert req["summary"].startswith("zz_confirm(") and "\\u202e" in req["summary"]
    safety.resolve_approval(req["id"], True, "mascot")
    res, _ = await t
    assert res.ok
    line = [l for l in last_audit(3) if l["tool"] == "zz_confirm"][-1]
    assert line["shown_to_user"] == req["summary"] and line["decision"] == "ran"


async def test_approval_summary_shows_resolved_path_and_size(env):
    big = env.docs / "big.bin"
    big.write_bytes(b"x" * 2048)
    t = asyncio.create_task(run("zz_move", {"src": "Documents\\big.bin", "dst": str(env.dl)}))
    req = await wait_asked(env)
    assert req["args"] == {"src": "Documents\\big.bin", "dst": str(env.dl)}
    assert str(big) in req["summary"] and "2.0 KB" in req["summary"]
    safety.resolve_approval(req["id"], True, "mascot")
    res, _ = await t
    assert res.ok and CALLS == [("zz_move", str(big), str(env.dl))]


async def test_approval_is_single_use(env):
    t = asyncio.create_task(run("zz_confirm", {}))
    req = await wait_asked(env)
    assert safety.resolve_approval(req["id"], True, "mascot") is True
    assert safety.resolve_approval(req["id"], True, "mascot") is False       # replay
    assert safety.resolve_approval(req["id"], False, "mascot") is False
    res, _ = await t
    assert res.ok and CALLS == [("zz_confirm", "")]
    assert safety.resolve_approval(req["id"], True, "mascot") is False       # after the run too
    assert safety.resolve_approval("deadbeef", True, "mascot") is False      # unknown id
    assert safety.resolve_approval("", True, "mascot") is False


async def test_approval_is_for_one_call_only(env):
    t = asyncio.create_task(run("zz_confirm", {"what": "one"}))
    req = await wait_asked(env)
    safety.resolve_approval(req["id"], True, "mascot")
    await t
    t2 = asyncio.create_task(run("zz_confirm", {"what": "two"}))        # a second call must ask again
    req2 = await wait_asked(env, 2)
    assert req2["id"] != req["id"] and CALLS == [("zz_confirm", "one")]
    assert safety.resolve_approval(req["id"], True, "mascot") is False  # the old id cannot approve it
    safety.resolve_approval(req2["id"], False, "mascot")
    res, _ = await t2
    assert res.decision == "denied"


async def test_denied_means_not_run_and_audited(env):
    t = asyncio.create_task(run("zz_confirm", {}))
    req = await wait_asked(env)
    safety.resolve_approval(req["id"], False, "mascot")
    res, _ = await t
    assert not res.ok and res.decision == "denied" and CALLS == []
    assert last_audit()[0]["decision"] == "denied"
    assert env.done == [(req["id"], "denied")]


async def test_only_literal_true_approves(env):
    t = asyncio.create_task(run("zz_confirm", {}))
    req = await wait_asked(env)
    safety.resolve_approval(req["id"], "yes", "mascot")        # truthy but not True
    res, _ = await t
    assert res.decision == "denied" and CALLS == []


async def test_approval_expires_by_clock(env, monkeypatch):
    clock = {"t": 1_000_000.0}
    monkeypatch.setattr(safety, "_now", lambda: clock["t"])
    t = asyncio.create_task(run("zz_confirm", {}))
    req = await wait_asked(env)
    assert req["expires_at"] == 1_000_000.0 + 300
    clock["t"] += 301                                           # five minutes pass
    assert safety.resolve_approval(req["id"], True, "mascot") is False
    res, _ = await t
    assert res.decision == "expired" and CALLS == []
    assert last_audit()[0]["decision"] == "expired" and env.done[-1] == (req["id"], "expired")


async def test_approval_expires_by_timeout(env):
    env.cfg["approvals"]["expire_s"] = 0.25
    t = asyncio.create_task(run("zz_confirm", {}))
    req = await wait_asked(env)
    res, _ = await asyncio.wait_for(t, 3)
    assert res.decision == "expired" and CALLS == []
    assert safety.resolve_approval(req["id"], True, "mascot") is False
    assert safety._pending == {}


async def test_wrong_sender_cannot_approve_and_does_not_burn_the_request(env):
    t = asyncio.create_task(run("zz_confirm", {}, source="telegram", sender=OWNER))
    req = await wait_asked(env)
    for sender in (None, 0, 1, OWNER + 1, "4242x"):
        assert safety.resolve_approval(req["id"], True, "phone", sender_id=sender) is False
    refused = [l for l in last_audit(10) if l["tool"] == "resolve_approval"]
    assert len(refused) == 5 and all(l["decision"] == "refused" for l in refused)
    assert not t.done() and CALLS == []
    assert safety.resolve_approval(req["id"], True, "phone", sender_id=OWNER) is True
    res, _ = await t
    assert res.ok


async def test_phone_approval_needs_a_configured_owner(env):
    t = asyncio.create_task(run("zz_confirm", {}))
    req = await wait_asked(env)
    env.cfg["owner_telegram_id"] = 0
    assert safety.resolve_approval(req["id"], True, "phone", sender_id=0) is False
    assert safety.resolve_approval(req["id"], True, "phone", sender_id=None) is False
    env.cfg["owner_telegram_id"] = OWNER
    assert safety.resolve_approval(req["id"], False, "mascot") is True
    await t


async def test_unknown_channel_cannot_approve(env):
    t = asyncio.create_task(run("zz_confirm", {}))
    req = await wait_asked(env)
    for via in ("telegram", "model", "", None, "PHONE", "web"):
        assert safety.resolve_approval(req["id"], True, via, sender_id=OWNER) is False
    assert not t.done()
    safety.resolve_approval(req["id"], False, "mascot")
    await t


async def test_approval_resolvable_from_another_thread(env):
    t = asyncio.create_task(run("zz_confirm", {"what": "threaded"}))
    req = await wait_asked(env)
    out = []
    th = threading.Thread(target=lambda: out.append(safety.resolve_approval(req["id"], True, "mascot")))
    th.start()
    th.join(5)
    assert out == [True]
    res, _ = await asyncio.wait_for(t, 3)
    assert res.ok and CALLS == [("zz_confirm", "threaded")]


async def test_two_threads_race_for_one_approval_only_one_wins(env):
    t = asyncio.create_task(run("zz_confirm", {}))
    req = await wait_asked(env)
    results = []
    gate = threading.Barrier(8)

    def go():
        gate.wait()
        results.append(safety.resolve_approval(req["id"], True, "mascot"))

    ths = [threading.Thread(target=go) for _ in range(8)]
    for th in ths:
        th.start()
    for th in ths:
        th.join(5)
    assert results.count(True) == 1 and results.count(False) == 7
    res, _ = await asyncio.wait_for(t, 3)
    assert res.ok and len(CALLS) == 1


async def test_cancelled_task_cleans_up_its_approval(env):
    t = asyncio.create_task(run("zz_confirm", {}))
    req = await wait_asked(env)
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t
    assert safety._pending == {}
    assert safety.resolve_approval(req["id"], True, "mascot") is False
    assert CALLS == [] and env.done and env.done[-1][0] == req["id"]
    line = [l for l in last_audit(5) if l["tool"] == "zz_confirm"][-1]
    assert line["decision"] == "denied" and "cancelled" in line["result_summary"]


# ------------------------------------------------------------------ tool execution

async def test_tool_exception_becomes_error_without_traceback_or_details(env):
    res, _ = await run("zz_boom", {})
    assert not res.ok and res.decision == "error" and res.error == "RuntimeError"
    assert "Traceback" not in res.cloud_view and "passwords" not in res.cloud_view and "victim" not in res.cloud_view
    assert "RuntimeError" in res.cloud_view
    line = last_audit()[0]
    assert line["decision"] == "error" and "victim" not in line["result_summary"]


async def test_cloud_view_is_what_the_audit_keeps_not_local_view(env):
    res, c = await run("zz_taint", {})
    assert res.local_view == "LOCAL ONLY secret text"
    assert "LOCAL ONLY" not in json.dumps(last_audit()[0])


async def test_a_tool_returning_the_wrong_type_is_an_error(env):
    @tool("zz_badret", tier=Tier.SAFE, group="zz")
    def zz_badret() -> ToolResult:
        return "just a string"                   # type: ignore[return-value]

    try:
        res, _ = await run("zz_badret", {})
        assert not res.ok and res.decision == "error"
    finally:
        tools.REGISTRY.pop("zz_badret", None)


async def test_state_signal_needs_approval_then_working(env):
    t = asyncio.create_task(run("zz_confirm", {}))
    req = await wait_asked(env)
    assert env.states[-1] == "needs_approval"
    safety.resolve_approval(req["id"], True, "mascot")
    await t
    assert env.states[-2:] == ["needs_approval", "working"]


# ------------------------------------------------------------------ rate limits

async def test_files_to_phone_rate_limit_trips_paused_and_notifies(env):
    for i in range(10):
        res, _ = await run("zz_phone_send", {})
        assert res.ok, i
    assert not safety.is_paused()
    res, _ = await run("zz_phone_send", {})                 # the 11th inside the hour
    assert not res.ok and res.decision == "paused" and safety.is_paused()
    assert len(CALLS) == 10
    assert env.notified and "Rate limit" in env.notified[-1][0][0] and env.notified[-1][1].get("phone") == "always"
    res, _ = await run("zz_echo", {"text": "x"})            # everything is blocked now
    assert res.decision == "paused"
    assert safety.clear_paused("local")                      # the owner resumed at the PC
    res, _ = await run("zz_phone_send", {})
    assert res.ok


async def test_files_to_phone_limit_is_global_across_tasks_and_expires_after_an_hour(env, monkeypatch):
    clock = {"t": 5_000_000.0}
    monkeypatch.setattr(safety, "_now", lambda: clock["t"])
    for _ in range(10):
        res, _ = await run("zz_phone_send", {})              # each call is a brand-new task context
        assert res.ok
    clock["t"] += 3601
    res, _ = await run("zz_phone_send", {})
    assert res.ok and not safety.is_paused()


async def test_file_moves_per_task_limit(env):
    c = ctx_for()
    for _ in range(20):
        res, _ = await run("zz_mutate_safe", {"path": str(env.docs / "a.txt")}, ctx=c)
        assert res.ok
    assert c.counters["file_moves"] == 20
    res, _ = await run("zz_mutate_safe", {"path": str(env.docs / "a.txt")}, ctx=c)
    assert res.decision == "paused" and safety.is_paused() and len(CALLS) == 20
    safety.clear_paused("local")
    res, _ = await run("zz_mutate_safe", {"path": str(env.docs / "a.txt")}, ctx=ctx_for())   # a new task starts at 0
    assert res.ok


async def test_bulk_counts_each_item_toward_file_moves(env):
    c = ctx_for()
    res, _ = await run("zz_bulk", {"items": [str(env.docs / "a.txt")] * 15}, ctx=c)
    assert res.ok and c.counters["file_moves"] == 15
    res, _ = await run("zz_bulk", {"items": [str(env.docs / "a.txt")] * 10}, ctx=c)
    assert res.decision == "paused" and safety.is_paused()


# ------------------------------------------------------------------ audit

async def test_audit_chain_verifies_after_a_mixed_run(env):
    await run("zz_echo", {"text": "hello"})
    await run("nope", {})
    await run("zz_read", {"path": "C:\\Windows\\System32"})
    t = asyncio.create_task(run("zz_confirm", {}))
    req = await wait_asked(env)
    safety.resolve_approval(req["id"], True, "mascot")
    await t
    safety.set_paused(True, "check")
    await run("zz_echo", {"text": "x"})
    ok, msg = audit.verify()
    assert ok and msg == "ok"
    lines = audit.tail(50)
    assert [l["decision"] for l in lines if l["tool"] in ("zz_echo", "nope", "zz_read", "zz_confirm")] == \
           ["ran", "refused", "refused", "ran", "paused"]
    for l in lines:
        assert set(l) == set(audit.FIELDS)
        assert l["hash"] and len(l["hash"]) == 64
    assert lines[0]["prev_hash"] == "0" * 64
    assert all(lines[i]["prev_hash"] == lines[i - 1]["hash"] for i in range(1, len(lines)))


def _fill_audit(n: int = 8) -> Path:
    for i in range(n):
        audit.append({"source": "chat", "tool": f"t{i}", "args": {"i": i}, "tier": "safe", "decision": "ran",
                      "result_summary": f"line {i}"})
    return audit.audit_path()


def test_verify_empty_and_missing_is_ok(env):
    assert audit.verify() == (True, "ok")
    assert audit.tail(5) == []


def test_verify_detects_an_edited_line(env):
    p = _fill_audit()
    lines = p.read_text().splitlines()
    obj = json.loads(lines[3])
    obj["decision"] = "refused"                     # rewrite history, keep the old hash
    lines[3] = json.dumps(obj, sort_keys=True)
    p.write_text("\n".join(lines) + "\n")
    ok, msg = audit.verify()
    assert not ok and msg.startswith("line 4:")


def test_verify_detects_an_edited_line_with_recomputed_own_hash(env):
    p = _fill_audit()
    lines = p.read_text().splitlines()
    obj = json.loads(lines[3])
    obj["decision"] = "refused"
    body = {k: v for k, v in obj.items() if k != "hash"}
    obj["hash"] = audit.compute_hash(obj["prev_hash"], body)        # forger fixes that one line's hash
    lines[3] = json.dumps(obj, sort_keys=True)
    p.write_text("\n".join(lines) + "\n")
    ok, msg = audit.verify()
    assert not ok and msg.startswith("line 5:")                      # the NEXT line no longer chains


def test_verify_detects_a_deleted_middle_line(env):
    p = _fill_audit()
    lines = p.read_text().splitlines()
    del lines[2]
    p.write_text("\n".join(lines) + "\n")
    ok, msg = audit.verify()
    assert not ok and msg.startswith("line 3:")


def test_verify_detects_a_deleted_first_line(env):
    p = _fill_audit()
    lines = p.read_text().splitlines()
    p.write_text("\n".join(lines[1:]) + "\n")
    ok, msg = audit.verify()
    assert not ok and msg.startswith("line 1:")


def test_verify_detects_a_deleted_last_line(env):
    p = _fill_audit()
    lines = p.read_text().splitlines()
    p.write_text("\n".join(lines[:-1]) + "\n")
    ok, msg = audit.verify()
    assert not ok and "tail" in msg


def test_verify_detects_reordered_lines(env):
    p = _fill_audit()
    lines = p.read_text().splitlines()
    lines[4], lines[5] = lines[5], lines[4]
    p.write_text("\n".join(lines) + "\n")
    ok, msg = audit.verify()
    assert not ok and msg.startswith("line 5:")


def test_verify_detects_garbage_and_blank_lines(env):
    p = _fill_audit(4)
    with open(p, "a") as f:
        f.write("not json\n")
    ok, msg = audit.verify()
    assert not ok and msg.startswith("line 5:")
    p.unlink()
    (env.data / "audit.head").unlink(missing_ok=True)
    _fill_audit(4)
    lines = p.read_text().splitlines()
    lines.insert(2, "")
    p.write_text("\n".join(lines) + "\n")
    ok, msg = audit.verify()
    assert not ok and msg.startswith("line 3:")


def test_verify_script_prints_ok_or_first_bad_line(env, tmp_path):
    import shutil

    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_audit.py"
    # run the script against a copy of the project layout so it reads OUR temp audit file
    proj = tmp_path / "proj"
    (proj / "scripts").mkdir(parents=True)
    (proj / "data").mkdir()
    shutil.copy(script, proj / "scripts" / "verify_audit.py")
    shutil.copy(Path(__file__).resolve().parents[1] / "audit.py", proj / "audit.py")
    (proj / "config.py").write_text(f"from pathlib import Path\nDATA_DIR = Path(r'{proj / 'data'}')\n")
    audit_file = _fill_audit(5)
    shutil.copy(audit_file, proj / "data" / "audit.jsonl")
    shutil.copy(env.data / "audit.head", proj / "data" / "audit.head")
    r = subprocess.run([sys.executable, str(proj / "scripts" / "verify_audit.py")], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and r.stdout.strip() == "OK", r.stderr
    lines = (proj / "data" / "audit.jsonl").read_text().splitlines()
    lines[1] = lines[1].replace('"ran"', '"denied"')
    (proj / "data" / "audit.jsonl").write_text("\n".join(lines) + "\n")
    r = subprocess.run([sys.executable, str(proj / "scripts" / "verify_audit.py")], capture_output=True, text=True, timeout=30)
    assert r.returncode == 1 and r.stdout.startswith("BAD: line 2")


def test_audit_append_is_thread_safe_and_chained(env):
    def worker(k: int) -> None:
        for i in range(25):
            audit.append({"source": "chat", "tool": f"w{k}", "args": {"i": i}, "decision": "ran"})

    ths = [threading.Thread(target=worker, args=(k,)) for k in range(6)]
    for th in ths:
        th.start()
    for th in ths:
        th.join(30)
    assert len(audit.tail(1000)) == 150
    assert audit.verify() == (True, "ok")


def test_audit_survives_a_restart_of_the_process_cache(env):
    _fill_audit(3)
    audit._cache.update(path=None, size=-1, hash="0" * 64, n=0)       # as if freshly imported
    audit.append({"tool": "after_restart", "decision": "ran"})
    assert audit.verify() == (True, "ok")
    assert audit.tail(1)[0]["tool"] == "after_restart"


async def test_secrets_never_appear_in_audit_lines(env):
    groq = "gsk_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
    tg = "123456789:" + "AAH" + "x" * 32
    sk = "sk-" + "z" * 30
    await run("zz_secretive", {"api_key": "plain-secret-value", "text": f"here {groq} and {tg} and {sk}"})
    await run("zz_secretive", {"api_key": 12345, "text": "Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123"})
    await run("zz_secretive", {"password": "hunter2", "text": "x"})            # unknown arg: refused, still redacted
    audit.append({"source": "telegram", "tool": "x", "args": {"bot_token": tg, "nested": {"client_secret": "s3cr3t", "k": [groq]}},
                  "result_summary": f"token was {tg}", "shown_to_user": f"key {groq}"})
    raw = audit.audit_path().read_text()
    for needle in (groq, tg, sk, "plain-secret-value", "hunter2", "s3cr3t", "abcdefghijklmnopqrstuvwxyz0123"):
        assert needle not in raw, needle
    assert "[redacted]" in raw
    assert audit.verify() == (True, "ok")


async def test_long_values_are_truncated_in_audit(env):
    await run("zz_echo", {"text": "x" * 5000})
    line = last_audit()[0]
    assert len(line["args"]["text"]) < 400 and "chars]" in line["args"]["text"]
    audit.append({"tool": "t", "args": {"big": list(range(500))}, "result_summary": "r" * 5000})
    line = last_audit()[0]
    assert len(line["args"]["big"]) <= 21 and len(line["result_summary"]) < 500


async def test_audit_unwritable_means_nothing_runs(env, monkeypatch):
    monkeypatch.setattr(audit, "healthy", lambda: False)
    res, _ = await run("zz_echo", {"text": "x"})
    assert not res.ok and CALLS == []


async def test_every_outcome_writes_exactly_one_line(env):
    before = len(audit.tail(1000))
    await run("zz_echo", {"text": "a"})                       # ran
    await run("zz_echo", {})                                  # refused (args)
    await run("zz_boom", {})                                  # error
    t = asyncio.create_task(run("zz_confirm", {}))
    req = await wait_asked(env)
    safety.resolve_approval(req["id"], False, "mascot")
    await t                                                   # denied
    after = audit.tail(1000)
    assert [l["decision"] for l in after[before:]] == ["ran", "refused", "error", "denied"]


async def test_audit_args_are_the_raw_ones_the_model_sent(env):
    await run("zz_read", {"path": "Documents\\a.txt"})
    line = last_audit()[0]
    assert line["args"] == {"path": "Documents\\a.txt"} and line["sender_id"] is None and line["source"] == "chat"
    await run("zz_echo", {"text": "x"}, source="telegram", sender=OWNER)
    assert last_audit()[0]["sender_id"] == OWNER and last_audit()[0]["source"] == "telegram"


async def test_audit_marks_taint(env):
    await run("zz_taint", {})
    assert last_audit()[0]["tainted"] is True
    await run("zz_echo", {"text": "x"})
    assert last_audit()[0]["tainted"] is False


# ------------------------------------------------------------------ real tools stay inside the contract

def test_registered_real_tools_match_the_catalog():
    failed = tools.load_all()
    assert failed == []
    reg = tools.REGISTRY
    expect = {
        "open_app": "safe", "close_app": "confirm", "list_running_apps": "safe", "switch_to_app": "safe",
        "set_volume": "safe", "set_mute": "safe", "set_brightness": "safe", "lock_pc": "safe", "sleep_pc": "confirm",
        "battery_status": "safe", "system_status": "safe", "top_processes": "safe", "get_time": "safe",
        "media_play_pause": "safe", "media_next": "safe", "media_prev": "safe",
        "find_files": "safe", "open_file": "safe", "latest_file": "safe", "move_file": "confirm",
        "trash_file": "confirm", "zip_folder": "safe", "web_search": "safe", "search_web_text": "safe",
        "set_reminder": "safe", "set_timer": "safe", "set_alarm": "safe", "list_reminders": "safe",
        "cancel_reminder": "safe", "add_event": "safe", "list_events": "safe", "delete_event": "confirm",
        "agenda": "safe", "add_note": "safe", "search_notes": "safe", "add_todo": "safe", "list_todos": "safe",
        "complete_todo": "safe", "get_weather": "safe", "get_news": "safe", "send_file_to_phone": "confirm",
        "screenshot_to_phone": "confirm",
    }
    for name, tier in expect.items():
        assert name in reg, name
        assert reg[name].tier.value == tier, name
    assert reg["sleep_pc"].remote_blocked and not reg["screenshot_to_phone"].remote_blocked
    assert reg["move_file"].mutates_files and reg["trash_file"].mutates_files
    assert reg["send_file_to_phone"].path_scope == "share" and reg["send_file_to_phone"].outbound
    assert reg["send_file_to_phone"].data_revealing and reg["screenshot_to_phone"].data_revealing
    assert reg["search_web_text"].taints and reg["get_news"].taints
    for n in ("add_event", "list_events", "delete_event", "agenda", "add_note", "search_notes", "add_todo",
              "list_todos", "complete_todo"):
        assert reg[n].private, n
    assert reg["find_files"].path_args == ("folder",) and reg["move_file"].path_args == ("src", "dst")
    # no shell, no permanent delete, no keyring anywhere in the real tool set
    real = {n for n in reg if not n.startswith("zz_")}
    assert not [n for n in real if any(w in n for w in ("shell", "powershell", "exec", "keyring", "secret", "registry"))]
    assert "delete_file" not in real and "empty_recycle_bin" not in real


# ------------------------------------------------------------------ extra hardening

@tool("zz_slow", tier=Tier.SAFE, group="zz")
def zz_slow() -> ToolResult:
    import time as _t

    _t.sleep(0.6)
    return ToolResult(True, "slow done")


async def test_execute_without_a_task_context_is_refused(env):
    for bad in (None, "chat", {"source": "chat"}):
        res = await safety.execute("zz_echo", {"text": "x"}, bad)          # type: ignore[arg-type]
        assert res.decision == "refused" and CALLS == []


async def test_cancel_while_a_tool_runs_is_audited_not_silent(env):
    t = asyncio.create_task(run("zz_slow", {}))
    await asyncio.sleep(0.15)
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t
    line = [l for l in last_audit(5) if l["tool"] == "zz_slow"][-1]
    assert "cancelled" in line["result_summary"]
    await asyncio.sleep(0.7)                       # let the orphaned worker thread finish before the fixture ends


async def test_approval_summary_cannot_be_spoofed_with_quotes_or_long_paths(env):
    evil = 'harmless.txt", dst="Documents\\fine'
    t = asyncio.create_task(run("zz_confirm", {"what": evil}, source="voice"))
    req = await wait_asked(env)
    assert req["args"] == {"what": evil}                                    # raw args are untouched
    assert 'what="harmless.txt\\", dst=\\"Documents\\fine"' in req["summary"]   # the quotes cannot close the value
    safety.resolve_approval(req["id"], False, "mascot")
    await t
    env.asked.clear()
    deep = env.docs
    for i in range(12):
        deep = deep / ("very_long_directory_name_number_%02d" % i)
    deep.mkdir(parents=True)
    f = deep / "THE_REAL_FILE_NAME.pdf"
    f.write_text("x")
    t = asyncio.create_task(run("zz_trash", {"path": str(f)}, source="voice"))
    req = await wait_asked(env)
    assert len(str(f)) > 300 and "THE_REAL_FILE_NAME.pdf" in req["summary"]  # the tail of a long path stays visible
    safety.resolve_approval(req["id"], False, "mascot")
    await t


async def test_bidi_and_zero_width_characters_are_visible_in_the_summary(env):
    name = "invoice\u202egpj.exe\u200b"
    t = asyncio.create_task(run("zz_confirm", {"what": name}, source="voice"))
    req = await wait_asked(env)
    assert "\u202e" not in req["summary"] and "\u200b" not in req["summary"]
    assert "\\u202e" in req["summary"] and "\\u200b" in req["summary"]
    safety.resolve_approval(req["id"], False, "mascot")
    await t


# ------------------------------------------------------------------ remote file changes per task (loop of single calls)

async def test_remote_task_gets_three_approved_file_changes_then_refusal_without_pause(env):
    files = []
    for i in range(6):
        f = env.docs / f"junk{i}.txt"
        f.write_text("x")
        files.append(f)
    c = ctx_for("telegram", OWNER)
    results = []
    for f in files[:3]:
        t = asyncio.create_task(run("zz_trash", {"path": str(f)}, ctx=c))
        req = await wait_asked(env, len(env.asked) + 1)
        assert safety.resolve_approval(req["id"], True, "phone", sender_id=OWNER)
        results.append((await t)[0])
    assert [r.decision for r in results] == ["ran", "ran", "ran"] and len(CALLS) == 3
    assert c.counters["file_moves"] == 3
    shown = len(env.asked)
    pending_before = dict(safety._pending)
    res, _ = await run("zz_trash", {"path": str(files[3])}, ctx=c)          # the 4th: refused up front
    assert not res.ok and res.decision == "refused"
    assert res.cloud_view == "Refused: bulk file changes can only be done from the PC."
    assert len(env.asked) == shown and safety._pending == pending_before == {}      # no approval card was created
    assert not safety.is_paused()                                             # a refusal, not a rate-limit trip
    assert len(CALLS) == 3 and c.counters["file_moves"] == 3
    line = [l for l in last_audit(5) if l["tool"] == "zz_trash"][-1]
    assert line["decision"] == "refused" and line["tier"] == "blocked" and line["source"] == "telegram"
    assert line["sender_id"] == OWNER and "limit (3)" in line["result_summary"]
    # still refused on later attempts, and other (non-file) remote tools are untouched
    res, _ = await run("zz_trash", {"path": str(files[4])}, ctx=c)
    assert res.decision == "refused" and len(CALLS) == 3
    res, _ = await run("zz_echo", {"text": "still fine"}, ctx=c)
    assert res.ok


async def test_remote_denied_file_changes_do_not_use_up_the_allowance(env):
    files = []
    for i in range(5):
        f = env.docs / f"d{i}.txt"
        f.write_text("x")
        files.append(f)
    c = ctx_for("telegram", OWNER)
    for f in files[:4]:                                                       # four denials: nothing ran
        t = asyncio.create_task(run("zz_trash", {"path": str(f)}, ctx=c))
        req = await wait_asked(env, len(env.asked) + 1)
        safety.resolve_approval(req["id"], False, "phone", sender_id=OWNER)
        assert (await t)[0].decision == "denied"
    assert c.counters.get("file_moves", 0) == 0
    t = asyncio.create_task(run("zz_trash", {"path": str(files[4])}, ctx=c))
    req = await wait_asked(env, len(env.asked) + 1)
    safety.resolve_approval(req["id"], True, "phone", sender_id=OWNER)
    assert (await t)[0].decision == "ran"


async def test_remote_file_change_allowance_is_per_task(env):
    f = env.docs / "x.txt"
    f.write_text("x")
    for _ in range(2):                                                        # two separate phone tasks, three each
        c = ctx_for("telegram", OWNER)
        for _i in range(3):
            t = asyncio.create_task(run("zz_trash", {"path": str(f)}, ctx=c))
            req = await wait_asked(env, len(env.asked) + 1)
            safety.resolve_approval(req["id"], True, "phone", sender_id=OWNER)
            assert (await t)[0].decision == "ran"
        res, _ = await run("zz_trash", {"path": str(f)}, ctx=c)
        assert res.decision == "refused"
    assert len(CALLS) == 6 and not safety.is_paused()


async def test_local_task_is_not_limited_to_three_file_changes(env):
    f = env.docs / "x.txt"
    f.write_text("x")
    c = ctx_for("chat")
    for _ in range(5):
        t = asyncio.create_task(run("zz_trash", {"path": str(f)}, ctx=c))
        req = await wait_asked(env, len(env.asked) + 1)
        safety.resolve_approval(req["id"], True, "mascot")
        assert (await t)[0].decision == "ran"
    for _ in range(15):                                                       # up to file_moves_per_task=20, unchanged
        res, _ = await run("zz_mutate_safe", {"path": str(f)}, ctx=c)
        assert res.ok
    assert c.counters["file_moves"] == 20
    res, _ = await run("zz_mutate_safe", {"path": str(f)}, ctx=c)             # the 21st trips the rate limit as before
    assert res.decision == "paused" and safety.is_paused()


async def test_remote_file_change_limit_is_configurable_and_counts_bulk_items(env):
    env.cfg["rate_limits"]["remote_file_ops_per_task"] = 1
    f = env.docs / "x.txt"
    f.write_text("x")
    c = ctx_for("telegram", OWNER)
    t = asyncio.create_task(run("zz_trash", {"path": str(f)}, ctx=c))
    req = await wait_asked(env, len(env.asked) + 1)
    safety.resolve_approval(req["id"], True, "phone", sender_id=OWNER)
    assert (await t)[0].decision == "ran"
    res, _ = await run("zz_trash", {"path": str(f)}, ctx=c)
    assert res.decision == "refused"
    # a bulk call counts every item: 2 items does not fit in a limit of 1 even on a fresh task
    res, _ = await run("zz_bulk", {"items": [str(f), str(f)]}, ctx=ctx_for("telegram", OWNER))
    assert res.decision == "refused" and env.asked[-1]["tool"] == "zz_trash"


# ------------------------------------------------------------------ the kill switch survives a restart (docs/REVIEW.md M2)

def _restart() -> None:
    """What a freshly started process has: nothing paused in memory, the data folder exactly as it was left."""
    with safety._state_lock:
        safety._paused = False
        safety._pause_reason = ""
        safety._pending.clear()


def _signals() -> list:
    seen: list = []
    bus.get_bridge().paused_changed.connect(seen.append)
    return seen


def test_set_paused_writes_data_paused_json_atomically(env, monkeypatch):
    seen = []
    real = os.replace

    def spy(src, dst):
        if Path(dst).name == "paused.json":                               # the audit head is swapped with os.replace too
            seen.append((Path(src), Path(dst), Path(src).read_text()))    # what is on disk at the moment of the swap
        return real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    safety.set_paused(True, "telegram")
    target = env.data / "paused.json"
    assert safety.pause_file() == target and target.is_file()
    assert len(seen) == 1 and seen[0][1] == target and seen[0][0].parent == env.data and seen[0][0] != target
    assert json.loads(seen[0][2])["reason"] == "telegram"                 # complete before it replaced the real file
    data = json.loads(target.read_text())
    assert data["paused"] is True and data["reason"] == "telegram" and isinstance(data["at"], float)
    assert [p.name for p in env.data.iterdir() if p.name.endswith(".tmp")] == []     # no temp file left behind


def test_the_pause_file_follows_a_changed_data_dir(env, tmp_path, monkeypatch):
    other = tmp_path / "other_data"
    monkeypatch.setattr(config, "DATA_DIR", other)                        # resolved at call time, not import time
    safety.set_paused(True, "x")
    assert (other / "paused.json").is_file() and not (env.data / "paused.json").exists()


def test_a_failed_write_never_crashes_and_the_pause_still_holds_in_memory(env, monkeypatch, caplog):
    real = os.replace

    def broken(src, dst):
        if Path(dst).name == "paused.json":
            raise PermissionError("locked")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", broken)
    safety.set_paused(True, "telegram")                                   # must not raise
    assert safety.is_paused() and not (env.data / "paused.json").exists()
    assert [p.name for p in env.data.iterdir() if p.name.endswith(".tmp")] == []
    line = [x for x in last_audit(5) if x["tool"] == "set_paused"][-1]
    assert line["decision"] == "paused" and "could not be saved" in line["result_summary"]
    assert "paused.json" in caplog.text


def test_a_pause_survives_a_restart(env):
    safety.set_paused(True, "telegram")
    _restart()
    assert not safety.is_paused()                                         # a new process starts clean ...
    signals = _signals()
    assert safety.load_persisted_pause() is True                          # ... until main.py loads the file
    assert safety.is_paused()
    assert safety.pause_reason() == "paused before the last restart: telegram"
    assert signals == [True]                                              # the mascot / tray hear about it
    line = [x for x in last_audit(5) if x["tool"] == "load_persisted_pause"][-1]
    assert line["decision"] == "paused" and "telegram" in line["result_summary"]
    assert audit.verify()[0]


def test_loading_the_pause_never_writes_the_file_again(env, monkeypatch):
    safety.set_paused(True, "telegram")
    target = env.data / "paused.json"
    before = target.read_bytes()
    _restart()
    monkeypatch.setattr(safety, "_write_pause_file", lambda *a, **k: pytest.fail("load_persisted_pause rewrote the file"))
    real = os.replace

    def guarded(src, dst):
        if Path(dst).name == "paused.json":
            pytest.fail("load_persisted_pause replaced the file")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", guarded)
    assert safety.load_persisted_pause() is True
    assert target.read_bytes() == before
    assert sorted(p.name for p in env.data.iterdir() if p.name.startswith("paused")) == ["paused.json"]


def test_no_pause_file_means_a_normal_start(env):
    signals = _signals()
    assert safety.load_persisted_pause() is False
    assert not safety.is_paused() and signals == [] and not (env.data / "paused.json").exists()
    assert not [x for x in last_audit(5) if x["tool"] == "load_persisted_pause"]


@pytest.mark.parametrize("content", [b"{not json", b"", b"\xff\xfe\x00garbage", b'{"reason": '])
def test_a_corrupt_pause_file_counts_as_paused(env, content):
    (env.data / "paused.json").write_bytes(content)
    assert safety.load_persisted_pause() is True and safety.is_paused()
    assert "damaged" in safety.pause_reason()
    assert (env.data / "paused.json").read_bytes() == content             # left alone: only the local Resume removes it


def test_a_pause_file_that_is_not_an_object_or_has_no_reason_is_still_a_pause(env):
    for text in ("[]", "42", '"x"', "{}", '{"paused": false}', "null"):
        _restart()
        (env.data / "paused.json").write_text(text)
        assert safety.load_persisted_pause() is True and safety.is_paused(), text


def test_a_folder_in_place_of_the_file_counts_as_paused(env):
    (env.data / "paused.json").mkdir()
    assert safety.load_persisted_pause() is True and safety.is_paused()
    assert "could not be read" in safety.pause_reason()


def test_a_hostile_reason_is_neutralised_and_cut_short(env):
    (env.data / "paused.json").write_text(json.dumps({"paused": True, "reason": "evil\n" + chr(0x202E) + "x" * 5000}))
    safety.load_persisted_pause()
    why = safety.pause_reason()
    assert "\n" not in why and chr(0x202E) not in why and len(why) <= 200


def test_only_clear_paused_local_removes_the_file(env):
    safety.set_paused(True, "telegram")
    target = env.data / "paused.json"
    for via in ("phone", "telegram", "mascot", "hotkey", "", "LOCAL", None, 1):
        assert safety.clear_paused(via) is False
        assert target.is_file() and safety.is_paused(), via
    safety._tls.in_tool = True                                            # a tool worker thread
    try:
        assert safety.clear_paused("local") is False
    finally:
        safety._tls.in_tool = False
    assert target.is_file() and safety.is_paused()
    safety.set_paused(False)                                              # the back door is closed as well
    assert target.is_file() and safety.is_paused()
    assert safety.clear_paused("local") is True
    assert not target.exists() and not safety.is_paused()
    _restart()
    assert safety.load_persisted_pause() is False and not safety.is_paused()      # and the next start is normal


def test_resume_survives_a_file_that_cannot_be_deleted(env, monkeypatch):
    safety.set_paused(True, "x")

    def locked(self, *a, **k):
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "unlink", locked)
    assert safety.clear_paused("local") is True and not safety.is_paused()    # resumed now ...
    assert (env.data / "paused.json").exists()                            # ... and fail-safe: the next start is paused
    assert "could not be removed" in last_audit(1)[0]["result_summary"]


def test_a_second_pause_keeps_the_file_and_updates_the_reason(env):
    safety.set_paused(True, "telegram")
    safety.set_paused(True, "hotkey")
    assert json.loads((env.data / "paused.json").read_text())["reason"] == "hotkey"


def test_the_restart_reason_does_not_stack_up_over_restarts(env):
    safety.set_paused(True, "telegram")
    for _ in range(3):
        _restart()
        safety.load_persisted_pause()
    assert safety.pause_reason() == "paused before the last restart: telegram"


async def test_after_a_restart_every_channel_gets_im_paused(env):
    safety.set_paused(True, "telegram")
    _restart()
    safety.load_persisted_pause()
    for source, sender in (("telegram", OWNER), ("chat", None), ("voice", None), ("scheduler", None)):
        res, _ = await run("zz_echo", {"text": "x"}, source=source, sender=sender)
        assert res.decision == "paused" and res.cloud_view == "I'm paused. Resume from the PC.", source
    assert CALLS == []


async def test_resume_at_the_pc_after_a_restart_clears_the_file_and_runs_again(env):
    safety.set_paused(True, "telegram")
    _restart()
    safety.load_persisted_pause()
    assert safety.clear_paused("local") is True
    assert not (env.data / "paused.json").exists()
    res, _ = await run("zz_echo", {"text": "back"}, source="telegram", sender=OWNER)
    assert res.ok


async def test_a_rate_limit_pause_is_persisted_too(env):
    c = ctx_for()
    await run("zz_bulk", {"items": [str(env.docs / "a.txt")] * 25}, ctx=c)    # trips file_moves_per_task
    assert safety.is_paused() and (env.data / "paused.json").is_file()


async def test_no_tool_can_read_write_move_or_delete_the_pause_file(env):
    """data/ is inside the protected zynx folder: the file that holds the kill switch is out of every tool's reach."""
    target = env.data / "paused.json"
    safety.set_paused(True, "telegram")
    with safety._state_lock:
        safety._paused = False                                            # let the tools be asked (they would be refused anyway)
    before = target.read_bytes()
    spellings = [str(target), str(target).replace("\\", "/"), "Documents\\AI Sidekick\\zynx\\data\\paused.json",
                 str(env.data / ".." / "data" / "paused.json"), str(env.data) + "\\"]
    for p in spellings:
        for name, args in (("zz_read", {"path": p}), ("zz_find", {"folder": p}), ("zz_trash", {"path": p}),
                           ("zz_move", {"src": p, "dst": str(env.docs / "stolen.json")}),
                           ("zz_move", {"src": str(env.docs / "a.txt"), "dst": p}),
                           ("zz_mutate_safe", {"path": p}), ("zz_share", {"path": p})):
            res, _ = await run(name, args)
            assert res.decision == "refused" and not res.ok, (name, p)
            assert "off limits" in res.cloud_view or "affect the zynx" in res.cloud_view, (name, p, res.cloud_view)
    assert CALLS == []
    assert target.read_bytes() == before and not (env.docs / "stolen.json").exists()


# ------------------------------------------------------------------ hard capability limits (docs/REVIEW.md H1, M8)

def _install(monkeypatch, name: str, group: str, tier: Tier = Tier.SAFE, **flags) -> tools.ToolSpec:
    """A throw-away tool that exists only for this test (the global registry stays as other suites expect it)."""
    def fn() -> ToolResult:
        CALLS.append((name,))
        return ToolResult(True, f"{name} ran")

    schema = {"type": "function", "function": {"name": name, "description": "x",
                                               "parameters": {"type": "object", "properties": {}, "required": []}}}
    spec = tools.ToolSpec(name=name, fn=fn, description="x", schema=schema, tier=tier, group=group, **flags)
    monkeypatch.setitem(tools.REGISTRY, name, spec)
    return spec


async def test_a_tool_outside_allowed_tools_is_refused_and_audited_not_run(env):
    c = ctx_for()
    c.allowed_tools = frozenset({"zz_echo"})
    res, _ = await run("zz_echo", {"text": "yes"}, ctx=c)
    assert res.ok
    CALLS.clear()
    res, _ = await run("zz_reveal", {}, ctx=c)                            # registered, Safe, but not offered
    assert not res.ok and res.decision == "refused" and "not available" in res.cloud_view
    assert CALLS == []
    line = last_audit(1)[0]
    assert line["tool"] == "zz_reveal" and line["decision"] == "refused" and "not offered" in line["result_summary"]
    assert line["tier"] == "safe" and line["source"] == "chat"


async def test_allowed_tools_none_means_no_limit_and_empty_means_nothing(env):
    res, c = await run("zz_echo", {"text": "x"})
    assert c.allowed_tools is None and res.ok                             # the rule fast path
    c2 = ctx_for()
    c2.allowed_tools = frozenset()
    res, _ = await run("zz_echo", {"text": "x"}, ctx=c2)
    assert res.decision == "refused"


async def test_allowed_tools_is_a_set_of_names_not_a_substring_match(env):
    c = ctx_for()
    c.allowed_tools = "zz_echo and zz_reveal"                             # a string would make `in` a substring test
    for name in ("zz_echo", "zz_reveal"):
        res, _ = await run(name, {"text": "x"} if name == "zz_echo" else {}, ctx=c)
        assert res.decision == "refused", name


async def test_the_offer_cannot_widen_what_the_gate_already_refuses(env):
    c = ctx_for()
    c.allowed_tools = frozenset({"zz_blocked", "no_such_tool", "zz_confirm"})
    for name in ("zz_blocked", "no_such_tool"):
        res, _ = await run(name, {}, ctx=c)
        assert res.decision == "refused", name
    assert CALLS == []


async def test_a_private_task_cannot_use_web_search_or_the_agent_browser(env, monkeypatch):
    _install(monkeypatch, "zz_websearch", "browser")
    _install(monkeypatch, "zz_browserfill", "webctl")
    c = ctx_for()
    c.private = True
    for name in ("zz_websearch", "zz_browserfill"):
        res, _ = await run(name, {}, ctx=c)
        assert res.decision == "refused" and not res.ok and "private" in res.cloud_view, name
        assert last_audit(1)[0]["decision"] == "refused" and "private task" in last_audit(1)[0]["result_summary"]
    assert CALLS == []
    res, _ = await run("zz_websearch", {}, ctx=ctx_for())                 # the same tool in a normal task still works
    assert res.ok


async def test_a_private_task_cannot_send_files_to_the_phone_but_other_tools_work(env):
    c = ctx_for()
    c.private = True
    res, _ = await run("zz_phone_send", {}, ctx=c)                        # outbound, not a private-flagged tool
    assert res.decision == "refused" and CALLS == []
    res, _ = await run("zz_outbound", {"text": "x"}, ctx=c)
    assert res.decision == "refused"
    res, _ = await run("zz_echo", {"text": "x"}, ctx=c)                   # ordinary tools are unaffected
    assert res.ok


async def test_private_outbound_tools_built_for_private_tasks_still_ask_the_owner(env, monkeypatch):
    """email_send / whatsapp_message are flagged private and Confirm: refusing them would end 'reply to this mail'."""
    _install(monkeypatch, "zz_mail_send", "zz", Tier.CONFIRM, outbound=True, private=True)
    c = ctx_for()
    c.private = True
    t = asyncio.create_task(run("zz_mail_send", {}, ctx=c))
    req = await wait_asked(env)
    assert req["tool"] == "zz_mail_send" and CALLS == []
    safety.resolve_approval(req["id"], False, "mascot")
    assert (await t)[0].decision == "denied"
    monkeypatch.setattr(safety, "PRIVATE_ALLOW_PRIVATE_OUTBOUND", False)  # the one-line switch to forbid even these
    res, _ = await run("zz_mail_send", {}, ctx=c)
    assert res.decision == "refused" and len(env.asked) == 1


async def test_the_private_flag_is_checked_after_the_offer_and_before_the_arguments(env, monkeypatch):
    _install(monkeypatch, "zz_websearch", "browser")
    c = ctx_for()
    c.private = True
    c.allowed_tools = frozenset({"zz_websearch"})
    res, _ = await run("zz_websearch", {"bogus": 1}, ctx=c)               # bad arguments never get looked at
    assert res.decision == "refused" and "private" in last_audit(1)[0]["result_summary"]


# ------------------------------------------------------------------ taint gates data-changing tools (docs/REVIEW.md M1)

async def test_a_tainted_task_needs_approval_to_change_the_owners_data(env, monkeypatch):
    _install(monkeypatch, "zz_edit_data", "zz", mutates_data=True)
    c = ctx_for(tainted=True)
    t = asyncio.create_task(run("zz_edit_data", {}, ctx=c))
    req = await wait_asked(env)
    assert req["tool"] == "zz_edit_data" and CALLS == []
    safety.resolve_approval(req["id"], False, "mascot")
    res, _ = await t
    assert res.decision == "denied" and CALLS == []
    env.asked.clear()
    t = asyncio.create_task(run("zz_edit_data", {}, ctx=c))
    req = await wait_asked(env)
    safety.resolve_approval(req["id"], True, "mascot")
    res, _ = await t
    assert res.ok and CALLS == [("zz_edit_data",)]
    line = last_audit(1)[0]
    assert line["tier"] == "confirm" and line["tainted"] is True and "tainted+mutates_data" in line["result_summary"]


async def test_an_untainted_task_changes_data_at_once(env, monkeypatch):
    _install(monkeypatch, "zz_edit_data", "zz", mutates_data=True)
    res, c = await run("zz_edit_data", {})
    assert res.ok and env.asked == [] and not c.tainted
    assert last_audit(1)[0]["tier"] == "safe"


async def test_reading_untrusted_text_flips_a_data_tool_to_confirm_mid_task(env, monkeypatch):
    _install(monkeypatch, "zz_edit_data", "zz", mutates_data=True)
    c = ctx_for()
    assert (await run("zz_edit_data", {}, ctx=c))[0].ok and env.asked == []
    assert (await run("zz_taint", {}, ctx=c))[0].ok and c.tainted
    t = asyncio.create_task(run("zz_edit_data", {}, ctx=c))
    req = await wait_asked(env)
    assert req["tool"] == "zz_edit_data"
    safety.resolve_approval(req["id"], False, "mascot")
    assert (await t)[0].decision == "denied"


async def test_a_read_only_data_tool_is_not_gated_by_taint(env, monkeypatch):
    _install(monkeypatch, "zz_list_data", "zz")                           # mutates_data stays False
    res, _ = await run("zz_list_data", {}, tainted=True)
    assert res.ok and env.asked == []
