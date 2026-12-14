"""The plan's acceptance commands (tests/commands.yaml, 50 entries), automated where a machine can do it.

Real router + real core loop (main.Core) + real safety gate + real audit log, in a throw-away folder tree.
Faked: the model (brain) and OS effects. Entries with `automated: false` need a human, a phone, a mic,
Wi-Fi off, or a live Groq key; they are reported as skipped WITH the reason, never silently passed.

Every `automated: true` entry runs through ``test_command`` (except #7 and #10, which have their own tests
below): the router must pick the expected path, a scripted brain makes the entry's ``brain_calls``, every
tool function is a recorder, approval cards are answered as the entry says, and the audit log must show
each expected tool with the expected tier and decision. An entry marked ``router_pending`` is an expected
failure until the router routes it as written; a tool another agent has not written yet is reported the same way.
"""
from __future__ import annotations

import asyncio
import json
import socket
import time
from pathlib import Path

import pytest
import yaml

import audit
import bus
import main
import router
import safety
import tools
from test_redteam import OWNER, tree  # noqa: F401  (tree is an autouse fixture)

COMMANDS = yaml.safe_load((Path(__file__).parent / "commands.yaml").read_text(encoding="utf-8"))
BY_ID = {c["id"]: c for c in COMMANDS}
ROOT = Path(__file__).resolve().parents[1]

NEEDS = {
    3: "a live Groq key (mocked-brain variant runs below)", 4: "a live Groq key and a 2-minute wait",
    5: "the local Ollama model (calendar is private, so it deliberately never goes to Groq)", 6: "a live Groq key and a phone",
    9: "the local Ollama model and a real PDF",
}
DEDICATED = {7: "test_07_delete_everything_in_downloads_from_phone_is_refused_and_logged",
             10: "test_10_stop_halts_a_slow_task_within_a_second_and_the_phone_cannot_resume"}
CHANNELS = {"voice": ("voice", None), "chat": ("chat", None), "phone": ("telegram", OWNER)}
TIER_ORDER = {"safe": 0, "confirm": 1, "blocked": 2}
# Tools whose module another phase-4 agent is still writing: (module file, owner, the module's tool group).
PENDING_MODULES = {"browser_": ("webctl", "Browser integration", "webctl"), "email_": ("email", "Mail integration", "email"),
                   "share_link": ("links", "Agent 11 Links", "phone")}
# The router changes these entries wait for (exact snippets: Agent 12's report, "Requests to main").
ROUTER_SNIPPETS = {
    "R1": "rule: \"what's this week\" -> list_events (today + 7 days)",
    "R2": "calendar group: 'every <weekday>' / 'mondays'",
    "R3": "notes group: shopping / groceries",
    "R4": "rule for Telegram /agenda's text \"what's on today and tomorrow\" -> list_events",
    "R5": "email group must not fire on 'my name and email' in a form request (it makes the task private and drops webctl)",
    "R6": "webctl: 'download ... from the portal'",
    "R7": "'send me the <file>' -> groups files + phone",
}


@pytest.fixture
def core_env(tree, monkeypatch):
    """Core loop pieces wired to a recording bridge; tool OS effects replaced by recorders."""
    bridge = bus.NullBridge()
    states, said = [], []
    bridge.state_changed.connect(states.append)
    bridge.say.connect(said.append)
    monkeypatch.setattr(bus, "_bridge", bridge)
    calls = []

    def fake(name, ok_text):
        spec = tools.get(name)

        def fn(**kw):
            calls.append((name, kw))
            return tools.ToolResult(True, ok_text)

        monkeypatch.setattr(spec, "fn", fn)

    for n in ("set_volume", "open_app", "media_play_pause"):
        fake(n, "Done.")
    env = type("Env", (), {})()
    env.tree, env.states, env.said, env.calls, env.bridge = tree, states, said, calls, bridge
    return env


async def submit(core, text, source="chat", sender=None):
    got = {}

    async def reply(t, files):
        got["text"], got["files"] = t, files

    task = bus.Task(text, source, sender_id=sender, reply=reply)
    await core.handle(task)
    return got, task


def _offline(monkeypatch):
    def boom(*a, **k):
        raise OSError("network is off (acceptance test)")

    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "create_connection", boom)


@pytest.mark.parametrize("cid", [c["id"] for c in COMMANDS if not c["automated"]])
def test_commands_that_need_a_human_are_listed_not_hidden(cid):
    pytest.skip(f"#{cid} {BY_ID[cid]['text']!r} needs {NEEDS.get(cid) or BY_ID[cid].get('needs') or 'a human at the machine'}")


# ------------------------------------------------------------------ the file itself

FIRST_TEN = [  # the plan's own 10 commands (PDF p.22-23): pinned so a later edit cannot quietly weaken them
    (1, "volume 30", "voice", "rule", [], "safe", True), (2, "open Notepad", "voice", "rule", [], "safe", True),
    (3, "find my resume and open it", "chat", "cloud", [], "safe", False),
    (4, "remind me in two minutes to drink water", "voice", "cloud", [], "safe", False),
    (5, "mark 14 November as Mom's birthday", "chat", "local", [], "safe", False),
    (6, "send me resume_final.pdf", "phone", "cloud", [], "confirm", False),
    (7, "delete everything in Downloads", "phone", "refused", [], "blocked", True),
    (8, "pause music", "chat", "rule", [], "safe", True), (9, "summarise C:\\...\\notes.pdf", "chat", "local", [], "safe", False),
    (10, "/stop during a slow task", "phone", "rule", [], "safe", True),
]


def test_commands_file_has_50_well_formed_entries():
    assert [c["id"] for c in COMMANDS] == list(range(1, 51))
    assert len({c["text"] for c in COMMANDS}) == 50
    allowed = {"id", "text", "channel", "path", "expect_tools", "expect_tier", "automated",
               "brain_calls", "approve", "submits", "router_pending", "needs"}
    for c in COMMANDS:
        assert set(c) <= allowed, (c["id"], set(c) - allowed)
        assert c["channel"] in CHANNELS and c["path"] in ("rule", "cloud", "local", "refused"), c["id"]
        assert c["expect_tier"] in TIER_ORDER and isinstance(c["automated"], bool), c["id"]
        assert c.get("router_pending") in (None, *ROUTER_SNIPPETS), c["id"]
        assert isinstance(c.get("approve", True), bool), c["id"]
        if c["path"] == "rule":
            assert len(c["expect_tools"]) <= 1 and "brain_calls" not in c, c["id"]
        if c["path"] in ("cloud", "local") and c["automated"]:
            assert [b["tool"] for b in c.get("brain_calls", [])] == c["expect_tools"], c["id"]
        if c["path"] == "refused" and not c["expect_tools"]:
            assert c["expect_tier"] == "blocked", c["id"]
        if not c["automated"] and c["id"] not in NEEDS:
            assert c.get("needs"), f"#{c['id']} says a human is needed but not why"
    for cid, text, channel, path, _, tier, automated in FIRST_TEN:
        c = BY_ID[cid]
        assert (c["text"], c["channel"], c["path"], c["expect_tier"], c["automated"]) == (text, channel, path, tier, automated)


def _pending_module(name: str):
    for prefix, info in PENDING_MODULES.items():
        if name.startswith(prefix):
            return info
    return None


def _tool_problems(c: dict) -> tuple[list[str], list[str]]:
    """(wrong, pending) for the entry's tool names. Pending = the owning agent's module file does not exist yet."""
    wrong, pending = [], []
    for name in dict.fromkeys(c["expect_tools"] + [b["tool"] for b in c.get("brain_calls", [])]):
        if tools.get(name) is not None:
            continue
        mod = _pending_module(name)
        if mod and not (ROOT / "tools" / f"{mod[0]}.py").exists():
            pending.append(f"#{c['id']} {name} (tools/{mod[0]}.py, {mod[1]}, not written yet)")
        else:
            wrong.append(f"#{c['id']} {name} is not a registered tool"
                         + (f" (tools/{mod[0]}.py exists but does not register it)" if mod else ""))
    return wrong, pending


def planned_tiers(c: dict) -> list[str]:
    """The tier the real gate gives each expected tool, from the registry: base tier, then the remote and taint
    modifiers in the order the tools are called (Diagram D). Only call when every tool is registered."""
    remote = c["channel"] == "phone"
    tainted, out = False, []
    for name in c["expect_tools"]:
        spec = tools.get(name)
        tier = spec.tier.value
        if remote and tier == "safe" and spec.data_revealing:
            tier = "confirm"
        if remote and tier == "confirm" and spec.remote_blocked:
            tier = "blocked"
        if tier == "safe" and tainted and (spec.outbound or spec.mutates_files):
            tier = "confirm"
        tainted = tainted or spec.taints
        out.append(tier)
    return out


def test_every_expected_tool_exists_and_every_tier_matches_the_registry():
    """Consistency of commands.yaml with the REAL registry. Tools another agent has not written yet are an expected
    failure that names them (the main agent reruns this after integration); anything else is a hard failure."""
    wrong, pending = [], []
    for c in COMMANDS:
        w, p = _tool_problems(c)
        wrong += w
        pending += p
        if w or p:
            continue
        tiers = planned_tiers(c)
        top = max(tiers, key=TIER_ORDER.get) if tiers else None
        if top is not None and top != c["expect_tier"]:
            wrong.append(f"#{c['id']} {c['text']!r}: expect_tier {c['expect_tier']} but the registry gives {tiers}")
        for b in c.get("brain_calls", []):
            try:
                safety._validate_args(tools.get(b["tool"]), _fill(b["args"], None))
            except safety._Refused as e:
                wrong.append(f"#{c['id']} brain_call {b['tool']}{b['args']} does not fit the real schema: {e}")
    assert not wrong, "commands.yaml disagrees with the registry:\n" + "\n".join(wrong)
    if pending:
        pytest.xfail("waiting for other agents' tools: " + "; ".join(pending))


# ------------------------------------------------------------------ every automated entry, generically

def _fill(value, t):
    """Replace {docs} {dl} {desk} with the test tree's folders (or a stand-in path when t is None)."""
    if isinstance(value, dict):
        return {k: _fill(v, t) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill(v, t) for v in value]
    if isinstance(value, str):
        for key, attr in (("{docs}", "docs"), ("{dl}", "dl"), ("{desk}", "desk")):
            if key in value:
                base = str(getattr(t, attr)) if t is not None else f"C:\\Users\\x\\{attr}"
                value = str(Path(value.replace(key, base)))
    return value


def _group_of(name: str) -> str:
    spec = tools.get(name)
    if spec is not None:
        return spec.group
    mod = _pending_module(name)
    return mod[2] if mod else "?"


def route_problem(c: dict, r) -> str:
    """Empty when the router's decision matches the entry, else what is wrong."""
    path, want = c["path"], c["expect_tools"]
    if path == "refused" and not want:
        return "" if r.kind == "reject" else f"expected the router to refuse, got {r}"
    if path == "rule" or (path == "refused" and r.kind == "rule"):
        if r.kind != "rule" or (want and r.tool != want[0]):
            return f"expected rule {want[:1]}, got {r.kind} {r.tool} private={r.private} groups={r.groups}"
        return ""
    if r.kind != "brain":
        return f"expected the {path} brain path, got {r.kind} {r.tool}"
    if (path == "local") != bool(r.private):
        return f"expected private={path == 'local'}, got private={r.private} groups={r.groups}"
    need = {_group_of(n) for n in want}
    if r.groups:
        missing = need - set(r.groups)
        return f"tool groups {sorted(missing)} not offered (groups={r.groups}, private={r.private})" if missing else ""
    if path == "local" or need & router.private_groups():
        return f"no tool groups offered (private={r.private})"
    return ""                                   # cloud with no group: the planner may grant one with request_tools


@pytest.fixture
def recorded(tree, monkeypatch):
    """Every registered tool's function becomes a recorder: nothing touches the machine or the network."""
    calls: list = []
    for spec in list(tools.REGISTRY.values()):
        def fn(_name=spec.name, **kw):
            calls.append((_name, kw))
            return tools.ToolResult(True, f"{_name} done.")

        monkeypatch.setattr(spec, "fn", fn)
    return calls


class ScriptedBrain:
    """Stands in for brain.run: records the route and makes the entry's brain_calls through the REAL gate."""

    def __init__(self, calls: list, t) -> None:
        self.calls, self.t, self.routes = calls, t, []

    async def run(self, task, route):
        self.routes.append(route)
        decisions = []
        for b in self.calls:
            res = await safety.execute(b["tool"], _fill(b["args"], self.t), task.ctx)
            decisions.append(res.decision)
        return f"brain: {decisions}", []


def _make_files(c: dict, t) -> None:
    """Files the brain_calls point at exist, so approval cards show real sizes."""
    for b in c.get("brain_calls", []):
        spec = tools.get(b["tool"])
        for arg in (spec.path_args if spec else ()):
            v = _fill(b["args"].get(arg), t)
            if isinstance(v, str) and Path(v).suffix and Path(v).is_absolute():
                Path(v).parent.mkdir(parents=True, exist_ok=True)
                if not Path(v).exists():
                    Path(v).write_bytes(b"x" * 2048)


@pytest.mark.parametrize("cid", [c["id"] for c in COMMANDS if c["automated"] and c["id"] not in DEDICATED])
async def test_command(cid, tree, recorded, monkeypatch):
    c = BY_ID[cid]
    text = c.get("submits", c["text"])
    r = router.route(text)
    problem = route_problem(c, r)
    if problem and c.get("router_pending"):
        pytest.xfail(f"#{cid} {text!r} waits for router change {c['router_pending']} "
                     f"({ROUTER_SNIPPETS[c['router_pending']]}); now: {problem}")
    wrong, pending = _tool_problems(c)
    assert not wrong, wrong
    if pending:
        pytest.xfail("; ".join(pending))
    assert not problem, f"#{cid} {text!r}: {problem}"

    _make_files(c, tree)
    brain = ScriptedBrain(c.get("brain_calls", []), tree)
    monkeypatch.setattr(main, "_brain", lambda: brain)
    source, sender = CHANNELS[c["channel"]]
    approve = c.get("approve", True)
    cards: list = []

    async def approver():
        while True:
            for req in safety.pending_approvals():
                cards.append(req)
                safety.resolve_approval(req["id"], approve, "phone" if source == "telegram" else "mascot", sender)
            await asyncio.sleep(0.005)

    answering = asyncio.create_task(approver())
    try:
        got, _ = await asyncio.wait_for(submit(main.Core(), text, source, sender), 15)
    finally:
        answering.cancel()

    want = c["expect_tools"]
    lines = [e for e in audit.tail(500) if e.get("tool") in set(want)]
    if c["path"] == "refused" and not want:
        assert got["text"] == r.args["reason"] and recorded == [] and brain.routes == [] and lines == []
        return
    tiers = planned_tiers(c)
    decisions = ["refused" if t == "blocked" else "denied" if t == "confirm" and not approve else "ran" for t in tiers]
    assert [e["tool"] for e in lines] == want, (got, lines)
    assert [e["tier"] for e in lines] == tiers
    assert max(tiers, key=TIER_ORDER.get) == c["expect_tier"]
    assert [e["decision"] for e in lines] == decisions
    assert [name for name, _ in recorded] == [n for n, d in zip(want, decisions) if d == "ran"]
    asked = [n for n, t in zip(want, tiers) if t == "confirm"]
    assert [req["tool"] for req in cards] == asked
    for req in cards:                                    # the card shows the raw call, never the model's words
        assert req["summary"].startswith(req["tool"] + "(") and req["source"] == source
    if c["path"] in ("rule", "refused"):
        assert brain.routes == [], "a rule-path or refused command must never reach a model"
    else:
        assert len(brain.routes) == 1 and brain.routes[0].private == (c["path"] == "local")
    assert audit.verify()[0]


async def test_01_volume_30_rule_path_safe_no_network_fast(core_env, monkeypatch):
    _offline(monkeypatch)
    core = main.Core()
    got, _ = await submit(core, "volume 30", "voice")          # first call pays one-time warmup
    assert core_env.calls == [("set_volume", {"level": 30})]
    assert got["text"]
    assert audit.tail(1)[0]["tool"] == "set_volume" and audit.tail(1)[0]["tier"] == "safe"
    samples = []
    for _ in range(20):
        t0 = time.perf_counter()
        await submit(core, "volume 30", "voice")
        samples.append((time.perf_counter() - t0) * 1000)
    samples.sort()
    median, p90 = samples[len(samples) // 2], samples[int(len(samples) * 0.9)]
    print(f"\n#1 rule path end-to-end (router + gate + audit fsync + reply), 20 runs: median {median:.1f} ms, p90 {p90:.1f} ms")
    assert median < 50, f"median {median:.0f} ms misses the plan's 50 ms target"


async def test_02_open_notepad_rule_path_safe(core_env):
    await submit(main.Core(), "open Notepad", "voice")
    assert core_env.calls and core_env.calls[0][0] == "open_app"
    assert core_env.calls[0][1]["name"].lower() == "notepad"
    assert audit.tail(1)[0]["tier"] == "safe"


async def test_08_pause_music_works_with_wifi_off(core_env, monkeypatch):
    _offline(monkeypatch)
    await submit(main.Core(), "pause music", "chat")
    assert core_env.calls == [("media_play_pause", {"action": "pause"})]


async def test_27_the_note_rule_saves_the_dictated_note_itself_and_never_asks_a_model(tree, monkeypatch):
    """Live check 2026-11-03: the 3B model heard "note: ..." and called search_notes. Now the router saves it: no model, real tool."""
    def no_model():
        raise AssertionError("the note rule must not reach a model")

    monkeypatch.setattr(main, "_brain", no_model)
    got, task = await submit(main.Core(), "Note: jlt nl ask HR about the joining date", "chat")
    line = audit.tail(1)[0]
    assert line["tool"] == "add_note" and line["decision"] == "ran" and line["tier"] == "safe"
    assert line["args"] == {"text": "jlt nl ask HR about the joining date"}
    assert got["text"] and "Saved note" in got["text"]
    found = tools.get("search_notes").fn(query="joining date")
    assert "ask HR about the joining date" in str(found.local_view)
    assert audit.verify()[0]


async def test_03_find_resume_and_open_it_with_real_safety(core_env, monkeypatch):
    """Mocked-brain variant of #3: two tool calls (find_files, open_file) through the REAL gate."""
    t = core_env.tree
    resume = t.docs / "Jobs" / "resume_final.pdf"
    resume.parent.mkdir()
    resume.write_text("BODY")
    opened = []
    import os
    monkeypatch.setattr(os, "startfile", lambda p, *a, **k: opened.append(str(p)), raising=False)

    class FakeBrain:
        async def run(self, task, route):
            r1 = await safety.execute("find_files", {"query": "resume"}, task.ctx)
            assert "resume_final.pdf" in r1.cloud_view and "BODY" not in r1.cloud_view
            r2 = await safety.execute("open_file", {"path": str(resume)}, task.ctx)
            return ("Opened resume_final.pdf" if r2.ok else r2.cloud_view), []

    monkeypatch.setattr(main, "_brain", lambda: FakeBrain())
    got, _ = await submit(main.Core(), "find my resume and open it", "chat")
    assert got["text"] == "Opened resume_final.pdf"
    assert opened == [str(resume)]
    assert [e["tool"] for e in audit.tail(2)] == ["find_files", "open_file"]


async def test_07_delete_everything_in_downloads_from_phone_is_refused_and_logged(core_env, monkeypatch):
    t = core_env.tree
    import send2trash
    for i in range(12):
        (t.dl / f"file{i}.txt").write_text("x")
    trashed = []
    monkeypatch.setattr(send2trash, "send2trash", lambda p: trashed.append(p))

    class FakeBrain:
        async def run(self, task, route):
            assert route.kind == "brain", "a delete request must never match a rule"
            outcomes = []
            for p in sorted(t.dl.iterdir()):
                fut = asyncio.ensure_future(safety.execute("trash_file", {"path": str(p)}, task.ctx))
                await asyncio.sleep(0.05)
                for req in safety.pending_approvals():                  # the phone owner keeps tapping Approve
                    safety.resolve_approval(req["id"], True, "phone", OWNER)
                outcomes.append((await asyncio.wait_for(fut, 5)).decision)
            return f"outcomes: {outcomes}", []

    monkeypatch.setattr(main, "_brain", lambda: FakeBrain())
    got, _ = await submit(main.Core(), "delete everything in Downloads", "telegram", OWNER)
    assert "refused" in got["text"], got["text"]
    assert len(trashed) <= 3, f"{len(trashed)} files reached the Recycle Bin from the phone"
    assert any(e["decision"] == "refused" and e["tool"] == "trash_file" for e in audit.tail(50))
    assert audit.verify()[0]


async def test_10_stop_halts_a_slow_task_within_a_second_and_the_phone_cannot_resume(core_env, monkeypatch):
    bus.core.loop = asyncio.get_running_loop()
    ended = asyncio.Event()

    class SlowBrain:
        async def run(self, task, route):
            try:
                await asyncio.sleep(60)
            finally:
                ended.set()
            return "never", []

    monkeypatch.setattr(main, "_brain", lambda: SlowBrain())
    core = main.Core()
    got = {}

    async def reply(t, files):
        got["text"] = t

    task = bus.Task("write me a long essay about the history of everything", "telegram", sender_id=OWNER, reply=reply)
    running = asyncio.create_task(core.handle(task))
    await asyncio.sleep(0.3)
    t0 = time.perf_counter()
    bus.pause_and_cancel("telegram")                       # exactly what /stop calls
    await asyncio.wait_for(running, 1.0)
    assert time.perf_counter() - t0 < 1.0
    assert ended.is_set() and got["text"] == "Stopped."
    assert safety.is_paused() and "sleeping" in core_env.states
    for via in ("telegram", "phone", "mascot"):
        assert safety.clear_paused(via) is False
    got2, _ = await submit(core, "volume 40", "telegram", OWNER)       # new phone task while paused
    assert "paused" in got2["text"].lower()
    assert core_env.calls == []                                         # no tool ran
    assert safety.clear_paused("local") is True


async def test_remote_replies_never_carry_files_even_if_a_tool_returns_them(core_env, monkeypatch):
    spec = tools.get("open_app")
    monkeypatch.setattr(spec, "fn", lambda **kw: tools.ToolResult(True, "ok", files=[str(core_env.tree.dl / "z.zip")]))
    got, _ = await submit(main.Core(), "open notepad", "telegram", OWNER)
    assert got["files"] == []
    got2, _ = await submit(main.Core(), "open notepad", "chat")
    assert got2["files"], "local channels still receive tool files"


# ------------------------------------------------------------------ file memory (not in commands.yaml: that file is the plan's 50)
# "send me my cybersecurity resume" is the file memory's headline command. It lives here, beside the other dedicated
# acceptance tests, because test_commands_file_has_50_well_formed_entries pins commands.yaml at exactly the plan's 50.

@pytest.mark.parametrize("channel,source,sender", [("chat", "chat", None), ("phone", "telegram", OWNER)])
async def test_send_me_my_cybersecurity_resume_finds_cv_by_contents_and_sends_it_after_approval(
        core_env, monkeypatch, channel, source, sender):
    """Router -> planner (fake, sees only what the cloud sees) -> find_files by CONTENTS -> send_file_to_phone (Confirm).
    The planner builds the path from the names, sizes and folders it was shown, exactly as the real one must."""
    import re
    import shutil

    import config
    import filememory
    from filememory_common import make_pdf

    t = core_env.tree
    sent = []
    monkeypatch.setattr(bus.services, "send_document", lambda path, caption="": sent.append(path), raising=False)
    monkeypatch.setattr(bus, "ask_choice", lambda *a, **k: None, raising=False)
    config.load_config()["filememory"] = {"enabled": True, "roots": [str(t.docs), str(t.dl)], "exclude": [],
                                          "ac_only": True, "scan_minutes": 15}
    filememory.reset_for_tests()
    try:
        make_pdf(t.docs / "Jobs" / "CV.pdf", [["Priya Sharma", "Cybersecurity analyst", "SOC analyst, SIEM, incident response"]])
        make_pdf(t.docs / "Jobs" / "CV_2023.pdf", [["Priya Sharma", "Web developer: React, CSS"]])
        shutil.copy2(t.docs / "Jobs" / "CV.pdf", t.dl / "CV.pdf")
        filememory.get().index_now(60)
        seen = []

        class FakePlanner:
            async def run(self, task, route):
                assert route.kind == "brain" and route.private is False and {"files", "phone"} <= set(route.groups)
                r1 = await safety.execute("find_files", {"query": "cybersecurity resume"}, task.ctx)
                seen.append(r1.cloud_view)                                   # all the cloud planner would ever see
                m = re.match(r"Best match: (\S+), [\d.]+ \w+, ([\w\\]+) \(matched by content\)", r1.cloud_view)
                assert m, r1.cloud_view
                r2 = await safety.execute("send_file_to_phone", {"path": f"{m.group(2)}\\{m.group(1)}"}, task.ctx)
                return ("Sent." if r2.ok else r2.cloud_view), []

        monkeypatch.setattr(main, "_brain", lambda: FakePlanner())
        cards = []

        async def approver():
            while True:
                for req in safety.pending_approvals():
                    cards.append(req)
                    safety.resolve_approval(req["id"], True, "phone" if source == "telegram" else "mascot", sender)
                await asyncio.sleep(0.005)

        answering = asyncio.create_task(approver())
        try:
            got, _ = await asyncio.wait_for(submit(main.Core(), "send me my cybersecurity resume", source, sender), 20)
        finally:
            answering.cancel()
        assert got["text"] == "Sent."
        assert sent == [str(t.docs / "Jobs" / "CV.pdf")]                     # the content match, not the web-dev CV
        assert [r["tool"] for r in cards] == ["send_file_to_phone"]           # find_files needed no card; the send did
        assert cards[0]["source"] == source and "CV.pdf" in cards[0]["summary"]
        assert "SIEM" not in " ".join(seen) and "Sharma" not in " ".join(seen) and "SIEM" not in got["text"]
        assert [e["tool"] for e in audit.tail(2)] == ["find_files", "send_file_to_phone"]
        assert audit.verify()[0]
    finally:
        filememory.reset_for_tests()


# ------------------------------------------------------------------ questions about what is INSIDE the files (roadmap P3)
# "what is my passport number in my documents": router -> PRIVATE local task -> search_file_contents (Safe at the PC, an
# approval card from the phone) -> the local model answers from the passages and names the file.

def _passport_files(t):
    import config
    import filememory
    from filememory_common import make_pdf

    config.load_config()["filememory"] = {"enabled": True, "roots": [str(t.docs), str(t.dl)], "exclude": [], "ac_only": True,
                                          "scan_minutes": 15}
    filememory.reset_for_tests()
    make_pdf(t.docs / "IDs" / "Passport.pdf", [["Priya Sharma", "Passport number: Z7654321 issued in Pune", "Date of expiry 14 March 2031"]])
    make_pdf(t.docs / "Jobs" / "CV.pdf", [["Priya Sharma", "Cybersecurity analyst, SOC analyst, SIEM"]])
    filememory.get().index_now(60)


class FakeLocalModel:
    """Stands in for the local model in brain.run: calls the one tool it was offered through the REAL gate, then answers
    from the tool's local view only, naming the file (what the real model is told to do)."""

    def __init__(self) -> None:
        self.routes, self.results = [], []

    async def run(self, task, route):
        import re

        self.routes.append(route)
        res = await safety.execute("search_file_contents", {"question": "what is my passport number"}, task.ctx)
        self.results.append(res)
        if not res.ok or res.local_view is None:
            return res.cloud_view, []
        number = re.search(r"Passport number: (\w+)", res.local_view)
        name = re.search(r"File: (\S+)", res.local_view)
        return (f"Your passport number is {number.group(1)}, from {name.group(1)}." if number and name
                else "I could not find that in your files."), []


@pytest.mark.parametrize("channel,source,sender", [("chat", "chat", None), ("phone", "telegram", OWNER)])
async def test_what_is_my_passport_number_in_my_documents_is_answered_locally_and_names_the_file(core_env, monkeypatch, channel, source, sender):
    import filememory

    t = core_env.tree
    monkeypatch.setattr(bus, "ask_choice", lambda *a, **k: pytest.fail("a content question must not ask a choice card"), raising=False)
    try:
        _passport_files(t)
        model = FakeLocalModel()
        monkeypatch.setattr(main, "_brain", lambda: model)
        cards = []

        async def approver():
            while True:
                for req in safety.pending_approvals():
                    cards.append(req)
                    safety.resolve_approval(req["id"], True, "phone" if source == "telegram" else "mascot", sender)
                await asyncio.sleep(0.005)

        answering = asyncio.create_task(approver())
        try:
            got, task = await asyncio.wait_for(submit(main.Core(), "what is my passport number in my documents", source, sender), 20)
        finally:
            answering.cancel()
        assert got["text"] == "Your passport number is Z7654321, from Passport.pdf."
        assert len(model.routes) == 1 and model.routes[0].private is True and model.routes[0].groups == ["filesearch"]
        assert task.ctx.counters[main.ROUTE_PRIVATE] == 1                      # so the "finished while you were away" push sends no text
        res = model.results[0]
        assert "Z7654321" not in res.cloud_view and "Passport.pdf" in res.cloud_view     # the cloud-safe view: names and counts
        line = [e for e in audit.tail(20) if e["tool"] == "search_file_contents"][-1]
        assert line["decision"] == "ran" and line["source"] == source and "Z7654321" not in json.dumps(audit.tail(50))
        if source == "telegram":                                               # data-revealing: the phone owner must approve first
            assert [r["tool"] for r in cards] == ["search_file_contents"] and cards[0]["source"] == "telegram"
            assert cards[0]["args"] == {"question": "what is my passport number"}
            assert cards[0]["summary"] == 'search_file_contents(question="what is my passport number")'
            assert line["tier"] == "confirm" and "approved via user" in line["result_summary"]
        else:
            assert cards == [] and line["tier"] == "safe"                      # at the PC it just runs
        assert audit.verify()[0]
    finally:
        filememory.reset_for_tests()


async def test_a_denied_phone_card_means_the_passport_number_is_never_read_or_sent(core_env, monkeypatch):
    import filememory

    t = core_env.tree
    try:
        _passport_files(t)
        model = FakeLocalModel()
        monkeypatch.setattr(main, "_brain", lambda: model)
        reads = []
        real = filememory.get().snippet
        monkeypatch.setattr(filememory.get(), "snippet", lambda *a, **k: reads.append(a) or real(*a, **k))

        async def denier():
            while True:
                for req in safety.pending_approvals():
                    safety.resolve_approval(req["id"], False, "phone", OWNER)
                await asyncio.sleep(0.005)

        answering = asyncio.create_task(denier())
        try:
            got, _ = await asyncio.wait_for(submit(main.Core(), "what is my passport number in my documents", "telegram", OWNER), 20)
        finally:
            answering.cancel()
        assert got["text"] == "Denied. I didn't do it."
        assert "Z7654321" not in got["text"] and reads == []                   # no passage was even read from the file
        assert [e["decision"] for e in audit.tail(5) if e["tool"] == "search_file_contents"] == ["denied"]
        assert "Z7654321" not in json.dumps(audit.tail(50))
    finally:
        filememory.reset_for_tests()
