"""Tests for telegram_bot.py. No network, no real token: PTB's Bot methods are replaced by recorders
and updates are built from dicts (``Update.de_json``) and pushed through a real ``Application``."""
from __future__ import annotations

import ast
import asyncio
import itertools
import logging
import os
import ssl
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import telegram  # noqa: E402
from telegram import Update, User  # noqa: E402
from telegram.error import InvalidToken, NetworkError  # noqa: E402

import bus  # noqa: E402
import config  # noqa: E402
import secrets_store  # noqa: E402
import telegram_bot as tb  # noqa: E402

OWNER = 4242
STRANGER = 999
TOKEN = "123456789:AAFakeTokenForUnitTestsOnly00000000"
SUMMARY = 'send_file_to_phone(path="C:\\Users\\example_user\\Documents\\resume_final.pdf", size=31.2 MB)'
SOURCE = Path(tb.__file__).read_text(encoding="utf-8")
REAL_FILE_MEMORY_LINE = tb._file_memory_line      # the autouse fixture below swaps it out for every test


# ------------------------------------------------------------------ fakes


class Api:
    """Records every Bot API call the module makes."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.ids = itertools.count(500)
        self.fail: dict[str, list[Exception]] = {}
        self.send_gate: Optional[asyncio.Event] = None
        self.file_factory: Optional[Callable[[dict], Any]] = None

    def named(self, name: str) -> list[dict]:
        return [kw for n, kw in self.calls if n == name]

    def texts(self) -> list[str]:
        return [kw["text"] for kw in self.named("send_message")]

    def edits(self) -> list[dict]:
        return self.named("edit_message_text")


def _install_api(monkeypatch: pytest.MonkeyPatch, api: Api) -> None:
    def make(name: str, result: Callable[[dict], Any] = lambda kw: True):
        async def fake(self: Any, *a: Any, **kw: Any) -> Any:
            api.calls.append((name, kw))
            if name == "send_message" and api.send_gate is not None:
                await api.send_gate.wait()
            queued = api.fail.get(name)
            if queued:
                raise queued.pop(0)
            return result(kw)

        monkeypatch.setattr(telegram.Bot, name, fake)

    make("send_message", lambda kw: SimpleNamespace(message_id=next(api.ids), chat_id=kw.get("chat_id")))
    make("send_document", lambda kw: SimpleNamespace(message_id=next(api.ids)))
    make("send_chat_action")
    make("edit_message_text")
    make("answer_callback_query")
    make("delete_webhook")
    make("get_file", lambda kw: api.file_factory(kw) if api.file_factory else _FakeFile(b"OggS"))

    async def get_me(self: Any, *a: Any, **kw: Any) -> User:
        self._bot_user = User(id=777, first_name="Zynx", is_bot=True, username="zynx_test_bot")
        return self._bot_user

    monkeypatch.setattr(telegram.Bot, "get_me", get_me)


class _FakeFile:
    def __init__(self, data: bytes, size: Optional[int] = None, fail: Optional[Exception] = None) -> None:
        self.data, self.file_size, self.fail = data, size if size is not None else len(data), fail

    async def download_to_drive(self, custom_path: Any = None, **kw: Any) -> Path:
        Path(custom_path).write_bytes(self.data)
        if self.fail:
            raise self.fail
        return Path(custom_path)


def _make_audit() -> types.ModuleType:
    m = types.ModuleType("audit")
    m.entries = []  # type: ignore[attr-defined]
    m.append = lambda e: m.entries.append(e) or e  # type: ignore[attr-defined]
    m.tail = lambda n: m.entries[-n:]  # type: ignore[attr-defined]
    return m


def _make_safety() -> types.ModuleType:
    m = types.ModuleType("safety")
    m.paused_calls = []  # type: ignore[attr-defined]
    m.resolve_calls = []  # type: ignore[attr-defined]
    m.resolve_results = [True]  # type: ignore[attr-defined]

    def set_paused(paused: bool, reason: str = "") -> None:
        m.paused_calls.append((paused, reason))

    def resolve_approval(aid: str, approved: bool, via: str, sender_id: Optional[int] = None) -> bool:
        m.resolve_calls.append((aid, approved, via, sender_id))
        res = m.resolve_results
        return res.pop(0) if len(res) > 1 else res[0]

    def clear_paused(via: str) -> bool:
        raise AssertionError("telegram_bot must never clear PAUSED")

    m.set_paused = set_paused  # type: ignore[attr-defined]
    m.resolve_approval = resolve_approval  # type: ignore[attr-defined]
    m.clear_paused = clear_paused  # type: ignore[attr-defined]
    m.is_paused = lambda: bool(m.paused_calls and m.paused_calls[-1][0])  # type: ignore[attr-defined]
    return m


_FAST_SSL = ssl.create_default_context()


@pytest.fixture(autouse=True)
def _clean_module_state(monkeypatch: pytest.MonkeyPatch):
    # Building PTB's httpx clients loads certifi's bundle twice (about 0.65 s). Nothing here touches
    # the network, so a cheap SSL context keeps every test fast.
    monkeypatch.setattr("httpx._transports.default.create_ssl_context", lambda *a, **k: _FAST_SSL)
    for name, value in (
        ("_owner", 0), ("_app", None), ("_loop", None), ("_supervisor", None), ("_bridge", None),
        ("_notifier_registered", False), ("_RETRY_DELAY_S", 0.0), ("_ignore_global", [0.0, 0, 0]),
        ("_audit_pool", None),
    ):
        monkeypatch.setattr(tb, name, value)
    for name in tb._HOOKS:
        monkeypatch.setattr(bus.services, name, None)
    # other test files leave bus.core pointing at a loop that is already closed
    for name, value in (("loop", None), ("queue", None), ("current_task", None), ("current_text", "")):
        monkeypatch.setattr(bus.core, name, value)
    # /status asks filememory for a line; never let a test read the owner's real index
    monkeypatch.setattr(tb, "_file_memory_line", lambda: "")
    # a file choice is asked through the real bus here: no choice left over, none leaked to the next test
    monkeypatch.setattr(bus, "_choice", None)
    tb._ignore_state.clear()
    tb._throttle_state.clear()
    tb._approvals.clear()
    tb._choices.clear()
    notifiers = list(bus._notifiers)
    yield
    bus._notifiers[:] = notifiers
    bus._cancel_choice("cancelled")
    for rec in list(tb._approvals.values()):
        if rec.timer is not None:
            rec.timer.cancel()
    tb._approvals.clear()
    for crec in list(tb._choices.values()):
        if crec.timer is not None:
            crec.timer.cancel()
    tb._choices.clear()


class Env(SimpleNamespace):
    app: Any
    api: Api
    audit: types.ModuleType
    safety: types.ModuleType
    submitted: list
    seq: Any


@pytest.fixture
async def env(monkeypatch: pytest.MonkeyPatch):
    api = Api()
    _install_api(monkeypatch, api)
    audit, safety = _make_audit(), _make_safety()
    monkeypatch.setitem(sys.modules, "audit", audit)
    monkeypatch.setitem(sys.modules, "safety", safety)
    submitted: list = []
    monkeypatch.setattr(bus, "submit_task", lambda task: submitted.append(task))
    monkeypatch.setattr(tb, "_owner", OWNER)
    app = tb._build_application(TOKEN)
    tb._register_handlers(app)
    await app.initialize()
    monkeypatch.setattr(tb, "_app", app)
    monkeypatch.setattr(tb, "_loop", asyncio.get_running_loop())
    e = Env(app=app, api=api, audit=audit, safety=safety, submitted=submitted, seq=itertools.count(1))
    yield e
    await app.shutdown()


def msg(env: Env, text: Optional[str] = None, *, user: int = OWNER, chat: Optional[int] = None,
        chat_type: str = "private", extra: Optional[dict] = None) -> Update:
    chat_id = chat if chat is not None else (user if chat_type == "private" else -100123)
    chat_obj: dict = {"id": chat_id, "type": chat_type}
    if chat_type != "private":
        chat_obj["title"] = "group"
    m: dict = {
        "message_id": next(env.seq), "date": int(time.time()), "chat": chat_obj,
        "from": {"id": user, "is_bot": False, "first_name": "T"},
    }
    if text is not None:
        m["text"] = text
        if text.startswith("/"):
            m["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
    m.update(extra or {})
    return Update.de_json({"update_id": next(env.seq), "message": m}, env.app.bot)


def cb(env: Env, data: str, *, user: int = OWNER, message_id: int = 50, text: str = "Approval needed\n\nx") -> Update:
    chat_type = "private"
    d = {
        "update_id": next(env.seq),
        "callback_query": {
            "id": f"cbq{next(env.seq)}", "chat_instance": "ci", "data": data,
            "from": {"id": user, "is_bot": False, "first_name": "T"},
            "message": {"message_id": message_id, "date": int(time.time()), "text": text,
                        "chat": {"id": user, "type": chat_type}},
        },
    }
    return Update.de_json(d, env.app.bot)


def _plain(kw: dict) -> bool:
    """True when no parse mode was requested (PTB passes DefaultValue(None) for 'unset')."""
    pm = kw.get("parse_mode")
    return getattr(pm, "value", pm) is None


async def until(pred: Callable[[], bool], timeout: float = 3.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not reached in time")


async def send_approval(env: Env, aid: str = "ab12cd34", summary: str = SUMMARY, **extra: Any) -> None:
    req = {"id": aid, "tool": "send_file_to_phone", "args": {}, "summary": summary, "source": "telegram",
           "expires_at": time.time() + 300, **extra}
    before = len(env.api.named("send_message"))
    await asyncio.to_thread(tb._svc_send_approval, req)
    await until(lambda: len(env.api.named("send_message")) > before and tb._approvals.get(aid) is not None
                and tb._approvals[aid].message_id is not None)


# ------------------------------------------------------------------ allow-list


async def test_non_owner_message_ignored_audited_and_silent(env: Env):
    await env.app.process_update(msg(env, "hello bot", user=STRANGER))
    assert env.api.calls == []          # no reply, no typing action, nothing
    assert env.submitted == []
    assert len(env.audit.entries) == 1
    e = env.audit.entries[0]
    assert e["decision"] == "ignored_sender" and e["sender_id"] == STRANGER and e["source"] == "telegram"


async def test_non_owner_commands_do_nothing(env: Env):
    for cmd in ("/stop", "/status", "/agenda", "/screenshot", "/start", "/help"):
        env.audit.entries.clear()
        tb._ignore_state.clear()
        await env.app.process_update(msg(env, cmd, user=STRANGER))
        assert len(env.audit.entries) == 1, cmd
    assert env.api.calls == [] and env.submitted == []
    assert env.safety.paused_calls == []  # a stranger can never pause either


async def test_group_chat_message_ignored_even_from_owner(env: Env):
    await env.app.process_update(msg(env, "do something", user=OWNER, chat_type="group"))
    await env.app.process_update(msg(env, "/stop", user=OWNER, chat_type="supergroup"))
    assert env.api.calls == [] and env.submitted == [] and env.safety.paused_calls == []
    assert env.audit.entries and env.audit.entries[0]["decision"] == "ignored_sender"
    assert env.audit.entries[0]["args"]["chat_type"] in ("group", "supergroup")


async def test_stranger_in_group_ignored(env: Env):
    await env.app.process_update(msg(env, "hi", user=STRANGER, chat_type="group"))
    assert env.api.calls == [] and env.submitted == []
    assert env.audit.entries[0]["sender_id"] == STRANGER


async def test_ignored_log_is_coalesced_per_sender(env: Env):
    for _ in range(5):
        await env.app.process_update(msg(env, "spam", user=STRANGER))
    assert len(env.audit.entries) == 1  # one line per sender per window
    await env.app.process_update(msg(env, "other", user=STRANGER + 1))
    assert len(env.audit.entries) == 2  # a different sender is logged separately
    tb._ignore_state[STRANGER][0] -= tb.IGNORE_LOG_WINDOW_S + 1
    await env.app.process_update(msg(env, "again", user=STRANGER))
    assert len(env.audit.entries) == 3
    assert env.audit.entries[-1]["args"]["suppressed_since_last"] == 4


async def test_ignored_audit_is_capped_globally(env: Env):
    for i in range(tb.IGNORE_GLOBAL_PER_MIN + 10):
        await env.app.process_update(msg(env, "hi", user=STRANGER + i))
    assert len(env.audit.entries) == tb.IGNORE_GLOBAL_PER_MIN       # a flood of senders cannot fill the log
    assert env.api.calls == [] and env.submitted == []
    tb._ignore_global[0] -= 61
    await env.app.process_update(msg(env, "hi", user=STRANGER + 1000))
    assert len(env.audit.entries) == tb.IGNORE_GLOBAL_PER_MIN + 1
    assert env.audit.entries[-1]["args"]["suppressed_other_senders"] == 10


async def test_audit_never_blocks_the_loop_and_stop_overtakes_it(env: Env):
    threads: list = []
    entered, release = threading.Event(), threading.Event()

    def slow_append(entry: dict) -> dict:
        threads.append(threading.current_thread())
        entered.set()
        release.wait(10)                      # a slow fsync
        env.audit.entries.append(entry)
        return entry

    env.audit.append = slow_append
    stranger_job = asyncio.create_task(env.app.process_update(msg(env, "knock knock", user=STRANGER)))
    await until(entered.is_set)
    try:
        await asyncio.wait_for(env.app.process_update(msg(env, "/stop")), 2)    # not held up by the audit write
        assert env.safety.paused_calls == [(True, "telegram")]
        assert not stranger_job.done()
        assert threads[0] is not threading.current_thread()                    # written off the loop thread
    finally:
        release.set()
        await stranger_job
    assert env.audit.entries and env.audit.entries[0]["decision"] == "ignored_sender"


async def test_non_owner_callback_ignored(env: Env):
    await env.app.process_update(cb(env, "ap:ab12cd34", user=STRANGER))
    assert env.safety.resolve_calls == []
    assert env.api.calls == []  # not even an answerCallbackQuery
    assert env.audit.entries[0]["decision"] == "ignored_sender" and env.audit.entries[0]["sender_id"] == STRANGER


async def test_handlers_also_check_owner_internally(env: Env):
    # Call the callbacks directly, bypassing PTB's filters: the second check must still hold.
    ctx = SimpleNamespace(bot=env.app.bot, error=None)
    upd = msg(env, "/stop", user=STRANGER)
    for fn in (tb._cmd_stop, tb._cmd_status, tb._cmd_agenda, tb._cmd_screenshot, tb._cmd_help,
               tb._on_text, tb._on_voice, tb._on_unknown_command, tb._on_unsupported):
        tb._ignore_state.clear()
        await fn(upd, ctx)
    await tb._on_callback(cb(env, "ap:ab12cd34", user=STRANGER), ctx)
    assert env.api.calls == [] and env.submitted == [] and env.safety.paused_calls == []
    assert env.safety.resolve_calls == []


async def test_every_main_handler_rejects_non_owner_and_stop_is_first(env: Env):
    groups = env.app.handlers
    assert min(groups) == tb.GROUP_STOP < 0 and max(groups) == tb.GROUP_IGNORE
    assert [h.callback for h in groups[tb.GROUP_STOP]] == [tb._cmd_stop]
    assert [h.callback for h in groups[tb.GROUP_IGNORE]] == [tb._on_any_update]
    hostile = [
        msg(env, "hello", user=STRANGER), msg(env, "/stop", user=STRANGER), msg(env, "/status", user=STRANGER),
        msg(env, "hello", user=OWNER, chat_type="group"), msg(env, "/stop", user=OWNER, chat_type="group"),
        msg(env, None, user=STRANGER, extra={"voice": {"file_id": "f", "file_unique_id": "u", "duration": 1}}),
        cb(env, "ap:ab12cd34", user=STRANGER),
    ]
    for group, handlers in groups.items():
        if group == tb.GROUP_IGNORE:
            continue
        for h in handlers:
            for upd in hostile:
                assert not h.check_update(upd), (group, h, upd)
    # and the owner is accepted by the very same handlers
    assert any(h.check_update(msg(env, "/stop")) for h in groups[tb.GROUP_STOP])


async def test_updates_are_processed_concurrently_and_only_needed_types_requested(env: Env):
    assert env.app.update_processor.max_concurrent_updates > 1
    assert tb.ALLOWED_UPDATES == ["message", "callback_query"]


async def test_edited_message_from_owner_is_not_rerun(env: Env):
    d = {"update_id": 1, "edited_message": {"message_id": 1, "date": int(time.time()), "edit_date": int(time.time()),
         "chat": {"id": OWNER, "type": "private"}, "from": {"id": OWNER, "is_bot": False, "first_name": "T"},
         "text": "delete everything"}}
    await env.app.process_update(Update.de_json(d, env.app.bot))
    assert env.submitted == [] and env.api.calls == []


# ------------------------------------------------------------------ /stop


async def test_stop_calls_pause_and_cancel_with_telegram(env: Env, monkeypatch: pytest.MonkeyPatch):
    calls: list = []
    monkeypatch.setattr(bus, "pause_and_cancel", lambda reason: calls.append(reason))
    await env.app.process_update(msg(env, "/stop"))
    assert calls == ["telegram"]
    assert env.api.texts() == ["Paused. Only you at the PC can resume."]
    assert env.submitted == []  # never queued
    assert env.audit.entries == []  # safety.set_paused writes the audit line for a successful pause


async def test_stop_cancels_a_running_task_and_sets_paused(env: Env, monkeypatch: pytest.MonkeyPatch):
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(bus.core, "loop", loop)
    running = asyncio.create_task(asyncio.sleep(60))
    monkeypatch.setattr(bus.core, "current_task", running)
    await asyncio.sleep(0)
    await env.app.process_update(msg(env, "/stop"))   # real bus.pause_and_cancel -> fake safety
    assert env.safety.paused_calls == [(True, "telegram")]
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(running, 2)
    assert running.cancelled()


async def test_stop_is_handled_while_text_submit_is_blocked(env: Env, monkeypatch: pytest.MonkeyPatch):
    entered, release = threading.Event(), threading.Event()

    def blocking_submit(task: Any) -> None:
        entered.set()
        release.wait(10)
        env.submitted.append(task)

    monkeypatch.setattr(bus, "submit_task", blocking_submit)
    text_job = asyncio.create_task(env.app.process_update(msg(env, "run a slow thing")))
    await until(entered.is_set)
    try:
        await asyncio.wait_for(env.app.process_update(msg(env, "/stop")), 2)
        assert env.safety.paused_calls == [(True, "telegram")]
        assert not text_job.done()            # the blocked submit is still stuck, /stop did not wait for it
        assert "Paused. Only you at the PC can resume." in env.api.texts()
    finally:
        release.set()
        await text_job


async def test_stop_failure_is_reported_honestly(env: Env, monkeypatch: pytest.MonkeyPatch):
    def boom(reason: str) -> None:
        raise NotImplementedError("safety not ready")

    cancelled: list = []
    monkeypatch.setattr(bus, "pause_and_cancel", boom)
    monkeypatch.setattr(bus, "cancel_current", lambda: cancelled.append(True))
    await env.app.process_update(msg(env, "/stop"))
    text = env.api.texts()[0]
    assert "NOT paused" in text and not text.startswith("Paused")
    assert cancelled == [True]
    assert env.audit.entries[-1]["decision"] == "error"


async def test_stop_with_bot_name_suffix_is_still_the_kill_switch(env: Env):
    await env.app.process_update(msg(env, "/stop@zynx_test_bot"))
    assert env.safety.paused_calls == [(True, "telegram")]


async def test_stop_that_only_half_worked_still_says_paused(env: Env, monkeypatch: pytest.MonkeyPatch):
    def half(reason: str) -> None:
        env.safety.set_paused(True, reason)           # the flag got set ...
        raise RuntimeError("Event loop is closed")    # ... then cancelling the task blew up

    monkeypatch.setattr(bus, "pause_and_cancel", half)
    monkeypatch.setattr(bus, "cancel_current", lambda: (_ for _ in ()).throw(RuntimeError("still broken")))
    await env.app.process_update(msg(env, "/stop"))
    text = env.api.texts()[0]
    assert text.startswith("Paused. Only you at the PC can resume.") and "could not cancel" in text
    assert "NOT paused" not in text


# ------------------------------------------------------------------ text, commands, replies


async def test_plain_text_becomes_a_telegram_task(env: Env):
    await env.app.process_update(msg(env, "is my download finished?"))
    assert len(env.submitted) == 1
    t = env.submitted[0]
    assert isinstance(t, bus.Task)
    assert (t.text, t.source, t.sender_id) == ("is my download finished?", "telegram", OWNER)
    assert t.ctx.is_remote and callable(t.reply)
    assert [kw["action"] for kw in env.api.named("send_chat_action")] == ["typing"]
    await t.reply("it is done", [])
    assert env.api.texts()[-1] == "it is done"
    assert env.api.named("send_message")[-1]["chat_id"] == OWNER


async def test_agenda_and_screenshot_submit_fixed_tasks(env: Env):
    await env.app.process_update(msg(env, "/agenda"))
    await env.app.process_update(msg(env, "/screenshot"))
    assert [(t.text, t.source, t.sender_id) for t in env.submitted] == [
        ("what's on today and tomorrow", "telegram", OWNER),
        ("screenshot to phone", "telegram", OWNER),
    ]
    assert env.safety.resolve_calls == []  # approval is safety's job, never ours


async def test_unknown_commands_are_never_queued(env: Env):
    for cmd in ("/resume", "/allow_all", "/settings", "/unpause"):
        await env.app.process_update(msg(env, cmd))
    assert env.submitted == []
    assert all("Unknown command" in t for t in env.api.texts())


async def test_help_and_start(env: Env):
    await env.app.process_update(msg(env, "/start"))
    await env.app.process_update(msg(env, "/help"))
    assert env.api.texts() == [tb.HELP_TEXT, tb.HELP_TEXT]
    assert "resume" not in tb.HELP_TEXT.lower().replace("only you at the pc can resume", "")


async def test_unsupported_owner_message_gets_a_hint(env: Env):
    photo = {"photo": [{"file_id": "a", "file_unique_id": "b", "width": 1, "height": 1}]}
    await env.app.process_update(msg(env, None, extra=photo))
    assert env.submitted == [] and "only handle text and voice" in env.api.texts()[0]


async def test_core_not_running_gives_a_friendly_message(env: Env, monkeypatch: pytest.MonkeyPatch):
    def not_running(task: Any) -> None:
        raise RuntimeError("core loop is not running")

    monkeypatch.setattr(bus, "submit_task", not_running)
    await env.app.process_update(msg(env, "hello"))
    assert "still starting up" in env.api.texts()[0]


async def test_status_reports_everything_asked_for(env: Env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bus.core, "current_text", "zipping the project folder")
    for i in range(7):
        env.audit.append({"ts": f"2026-01-01T10:0{i}:00", "source": "voice", "tool": f"tool{i}", "decision": "ran"})
    await env.app.process_update(msg(env, "/status"))
    text = env.api.texts()[0]
    for needle in ("Battery", "CPU:", "RAM:", "Current task: zipping the project folder", "Last actions:"):
        assert needle in text
    assert "tool6" in text and "tool2" in text and "tool1" not in text   # exactly the last five
    assert "running" in text


async def test_status_survives_missing_audit_and_psutil(env: Env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "audit", None)
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setitem(sys.modules, "safety", None)
    text = await asyncio.to_thread(tb._status_text)
    assert "Current task: idle" in text and "psutil is not installed" in text and "State: unknown" in text


def test_split_text_is_lossless_and_within_4096():
    text = ("line of text number x\n" * 600) + "tail"
    chunks = tb.split_text(text)
    assert len(chunks) >= 3 and "".join(chunks) == text
    assert all(len(c) <= 4096 for c in chunks)
    blob = "x" * 10_000
    assert [len(c) for c in tb.split_text(blob)] == [4096, 4096, 1808]
    emoji = "\U0001F600" * 3000   # 2 UTF-16 units each: 6000 units
    chunks = tb.split_text(emoji)
    assert "".join(chunks) == emoji and all(tb._utf16_len(c) <= 4096 for c in chunks) and len(chunks) == 2
    assert tb.split_text("") == [] and tb.split_text("short") == ["short"]


async def test_reply_splits_long_text(env: Env):
    reply = tb._make_reply(OWNER)
    text = "".join(f"paragraph {i} " + "word " * 40 + "\n" for i in range(120))
    assert len(text) > 8192
    await reply(text, [])
    sent = env.api.texts()
    assert len(sent) >= 3 and all(len(t) <= 4096 for t in sent) and "".join(sent) == text
    assert all(_plain(kw) for kw in env.api.named("send_message"))


async def test_reply_with_empty_text_says_done(env: Env):
    await tb._make_reply(OWNER)("", [])
    assert env.api.texts() == ["Done."]


async def test_reply_sends_files_as_documents(env: Env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    share = tmp_path / "share"
    share.mkdir()
    ok_file = share / "report.pdf"
    ok_file.write_bytes(b"%PDF-1.4 hi")
    elsewhere = tmp_path / "private" / "secret.txt"
    elsewhere.parent.mkdir()
    elsewhere.write_text("secret")
    monkeypatch.setattr(config, "share_folders", lambda: [share.resolve()])
    await tb._make_reply(OWNER)("here you go", [str(ok_file), str(elsewhere)])
    docs = env.api.named("send_document")
    assert len(docs) == 1 and docs[0]["filename"] == "report.pdf" and docs[0]["document"] == b"%PDF-1.4 hi"
    assert docs[0]["chat_id"] == OWNER and docs[0]["disable_content_type_detection"] is True
    assert docs[0]["write_timeout"] >= 120          # big uploads need a long write timeout
    assert any("did not send secret.txt" in t and "outside the shared folders" in t for t in env.api.texts())
    assert env.api.named("send_photo") == []


async def test_reply_refuses_big_and_zynx_internal_files(env: Env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    big = tmp_path / "big.bin"
    with open(big, "wb") as f:
        f.truncate(tb.MAX_UPLOAD_BYTES + 1)
    monkeypatch.setattr(config, "share_folders", lambda: [tmp_path.resolve(), config.ROOT])
    await tb._make_reply(OWNER)("", [str(big), str(config.ROOT / "config.yaml"), str(config.DATA_DIR / "audit.jsonl")])
    assert env.api.named("send_document") == []
    assert len([t for t in env.api.texts() if t.startswith("I did not send")]) == 3


async def test_reply_failure_does_not_raise(env: Env):
    env.api.fail["send_message"] = [NetworkError("down")] * 5
    await tb._make_reply(OWNER)("hello", [])   # must swallow and log, never raise into the core loop


# ------------------------------------------------------------------ approvals


async def test_approval_message_shows_summary_verbatim_with_buttons(env: Env):
    await send_approval(env)
    sent = env.api.named("send_message")[-1]
    assert SUMMARY in sent["text"]                       # raw, never rephrased
    assert sent["chat_id"] == OWNER and _plain(sent)
    row = sent["reply_markup"].inline_keyboard[0]
    assert [b.callback_data for b in row] == ["ap:ab12cd34", "dn:ab12cd34"]
    assert "Approve" in row[0].text and "Deny" in row[1].text
    assert all(len(b.callback_data.encode()) <= 64 for b in row)


async def test_callback_data_limit_for_8_char_ids_and_oversized_ids_get_no_buttons(env: Env):
    for aid in ("a1b2c3d4", "Z" * 8, "_-_-_-_-", "00000000"):
        assert len(f"ap:{aid}".encode()) <= 64 and len(f"dn:{aid}".encode()) <= 64
    rec = tb._Approval(id="x" * 70, summary="s", expires_at=time.time() + 60, chat_id=OWNER)
    text, markup = tb._approval_message(rec, "telegram")
    assert markup is None and "at the PC" in text


async def test_overlong_summary_can_only_be_denied_from_the_phone(env: Env):
    long_summary = "move_file(src=" + "A" * 6000 + ")"
    await send_approval(env, summary=long_summary)
    sent = env.api.named("send_message")[-1]
    assert len(sent["text"]) <= 4096 and "TRUNCATED" in sent["text"]
    assert [b.callback_data for b in sent["reply_markup"].inline_keyboard[0]] == ["dn:ab12cd34"]


async def test_approve_tap_routes_to_safety_and_edits_message(env: Env):
    await send_approval(env)
    await env.app.process_update(cb(env, "ap:ab12cd34"))
    assert env.safety.resolve_calls == [("ab12cd34", True, "phone", OWNER)]
    assert len(env.api.named("answer_callback_query")) == 1
    edits = env.api.edits()
    assert len(edits) == 1
    assert "Approved" in edits[0]["text"] and SUMMARY in edits[0]["text"]
    assert edits[0]["reply_markup"].inline_keyboard == ()            # buttons removed
    assert edits[0]["message_id"] == tb._approvals["ab12cd34"].message_id


async def test_deny_tap_routes_to_safety(env: Env):
    await send_approval(env)
    await env.app.process_update(cb(env, "dn:ab12cd34"))
    assert env.safety.resolve_calls == [("ab12cd34", False, "phone", OWNER)]
    assert "Denied" in env.api.edits()[0]["text"]


async def test_second_tap_is_single_use_and_changes_nothing_visible(env: Env):
    env.safety.resolve_results[:] = [True, False]
    await send_approval(env)
    await env.app.process_update(cb(env, "ap:ab12cd34"))
    await env.app.process_update(cb(env, "ap:ab12cd34"))
    await env.app.process_update(cb(env, "dn:ab12cd34"))
    assert len(env.safety.resolve_calls) == 3
    assert len(env.api.edits()) == 1 and "Approved" in env.api.edits()[0]["text"]   # outcome is not overwritten


async def test_late_tap_never_hides_the_real_outcome(env: Env):
    env.safety.resolve_results[:] = [False]            # decided at the PC a moment ago
    await send_approval(env)
    await env.app.process_update(cb(env, "ap:ab12cd34"))
    assert env.api.edits() == []                       # the tap alone must not rewrite the prompt
    await asyncio.to_thread(tb._svc_approval_closed, "ab12cd34", "approved")
    await until(lambda: len(env.api.edits()) == 1)
    assert "Approved (at the PC)" in env.api.edits()[0]["text"]


async def test_tap_on_unknown_or_expired_approval_says_so(env: Env):
    env.safety.resolve_results[:] = [False]
    await env.app.process_update(cb(env, "ap:deadbeef", message_id=61, text="Approval needed\n\nold"))
    edits = env.api.edits()
    assert len(edits) == 1 and "Already handled or expired" in edits[0]["text"] and edits[0]["message_id"] == 61


async def test_malformed_callback_data_is_dropped(env: Env):
    for data in ("ap:", "xx:ab12cd34", "ap:" + "a" * 100, "ap:ab12 cd34", "ap:ab;rm", "approve"):
        await env.app.process_update(cb(env, data))
    assert env.safety.resolve_calls == [] and env.api.edits() == []


async def test_resolve_errors_do_not_claim_success(env: Env):
    def boom(*a: Any, **kw: Any) -> bool:
        raise NotImplementedError

    env.safety.resolve_approval = boom
    await send_approval(env)
    await env.app.process_update(cb(env, "ap:ab12cd34"))
    assert env.api.edits() == [] and any("Nothing was run" in t for t in env.api.texts())


async def test_approval_closed_elsewhere_edits_the_message(env: Env):
    await send_approval(env)
    await asyncio.to_thread(tb._svc_approval_closed, "ab12cd34", "approved")
    await until(lambda: len(env.api.edits()) == 1)
    assert "Approved (at the PC)" in env.api.edits()[0]["text"] and SUMMARY in env.api.edits()[0]["text"]
    env.safety.resolve_results[:] = [False]
    await env.app.process_update(cb(env, "ap:ab12cd34"))   # late tap on the same prompt
    assert len(env.api.edits()) == 1


async def test_phone_resolution_and_safety_hook_edit_only_once(env: Env):
    await send_approval(env)
    await env.app.process_update(cb(env, "dn:ab12cd34"))
    await asyncio.to_thread(tb._svc_approval_closed, "ab12cd34", "denied")   # safety also announces it
    await asyncio.sleep(0.05)
    assert len(env.api.edits()) == 1 and "Denied (from phone)" in env.api.edits()[0]["text"]


async def test_expired_approval_is_marked_and_timer_is_cleared(env: Env):
    await send_approval(env)
    rec = tb._approvals["ab12cd34"]
    assert rec.timer is not None                       # our own backup expiry is armed
    await asyncio.to_thread(tb._svc_approval_closed, "ab12cd34", "expired")
    await until(lambda: len(env.api.edits()) == 1)
    assert "Expired" in env.api.edits()[0]["text"] and rec.timer is None


async def test_closed_before_message_lands_still_edits_afterwards(env: Env):
    env.api.send_gate = asyncio.Event()
    req = {"id": "ab12cd34", "summary": SUMMARY, "source": "telegram", "expires_at": time.time() + 300}
    await asyncio.to_thread(tb._svc_send_approval, req)
    await until(lambda: len(env.api.named("send_message")) == 1)
    await asyncio.to_thread(tb._svc_approval_closed, "ab12cd34", "denied")   # decided at the PC already
    await asyncio.sleep(0.05)
    assert env.api.edits() == []
    env.api.send_gate.set()
    await until(lambda: len(env.api.edits()) == 1)
    assert "Denied" in env.api.edits()[0]["text"]


async def test_failed_approval_send_is_not_fatal(env: Env):
    env.api.fail["send_message"] = [NetworkError("down")] * 5
    req = {"id": "ab12cd34", "summary": SUMMARY, "source": "telegram", "expires_at": time.time() + 300}
    await asyncio.to_thread(tb._svc_send_approval, req)
    await until(lambda: "ab12cd34" not in tb._approvals)


async def test_stop_removes_buttons_from_open_prompts(env: Env):
    await send_approval(env)
    await tb.stop()
    assert len(env.api.edits()) == 1 and "Zynx stopped" in env.api.edits()[0]["text"]
    assert tb._app is None


# ------------------------------------------------------------------ send_document / send_text / notifier


def _file(tmp_path: Path, name: str = "report.pdf", data: bytes = b"hello pdf") -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


async def test_send_document_blocking_and_thread_safe(env: Env, tmp_path: Path):
    p = _file(tmp_path)
    await asyncio.to_thread(tb._svc_send_document, str(p), "the report")
    docs = env.api.named("send_document")
    assert len(docs) == 1 and docs[0]["caption"] == "the report" and docs[0]["filename"] == "report.pdf"
    assert docs[0]["document"] == b"hello pdf" and docs[0]["chat_id"] == OWNER


async def test_send_document_refuses_over_50_mb(env: Env, tmp_path: Path):
    big = tmp_path / "big.bin"
    with open(big, "wb") as f:
        f.truncate(50 * 1024 * 1024 + 1)
    with pytest.raises(tb.PhoneSendError, match="50 MB"):
        await asyncio.to_thread(tb._svc_send_document, str(big), "")
    assert env.api.named("send_document") == []


async def test_upload_rechecks_size_after_the_check(env: Env, tmp_path: Path):
    grown = tmp_path / "grown.bin"
    with open(grown, "wb") as f:
        f.truncate(tb.MAX_UPLOAD_BYTES + 5)               # pretend it grew after _check_sendable passed
    with pytest.raises(tb.PhoneSendError, match="grew"):
        await tb._upload(env.app.bot, OWNER, grown, "")
    assert env.api.named("send_document") == []


async def test_send_document_accepts_exactly_50_mb(env: Env, tmp_path: Path):
    edge = tmp_path / "edge.bin"
    with open(edge, "wb") as f:
        f.truncate(50 * 1024 * 1024)
    await asyncio.to_thread(tb._svc_send_document, str(edge), "")
    assert len(env.api.named("send_document")) == 1


async def test_send_document_refuses_bad_paths(env: Env, tmp_path: Path):
    empty = _file(tmp_path, "empty.txt", b"")
    for bad in (tmp_path / "missing.txt", empty, tmp_path, config.ROOT / "config.yaml",
                config.DATA_DIR / "audit.jsonl", config.ROOT / "telegram_bot.py"):
        with pytest.raises(tb.PhoneSendError):
            await asyncio.to_thread(tb._svc_send_document, str(bad), "")
    assert env.api.named("send_document") == []


async def test_send_document_allows_data_tmp(env: Env):
    p = config.TMP_DIR / f"test_{os.getpid()}_{time.time_ns()}.png"
    config.TMP_DIR.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x89PNG screenshot")
    try:
        await asyncio.to_thread(tb._svc_send_document, str(p), "screen")
    finally:
        p.unlink(missing_ok=True)
    assert len(env.api.named("send_document")) == 1


async def test_send_document_errors_become_phone_send_error(env: Env, tmp_path: Path):
    env.api.fail["send_document"] = [NetworkError("connection reset")] * 5
    with pytest.raises(tb.PhoneSendError):
        await asyncio.to_thread(tb._svc_send_document, str(_file(tmp_path)), "")


async def test_send_document_not_connected_and_not_on_loop_thread(env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    p = _file(tmp_path)
    with pytest.raises(RuntimeError, match="own event loop"):
        tb._svc_send_document(str(p), "")           # called on the loop thread: refuse instead of deadlocking
    monkeypatch.setattr(tb, "_app", None)
    with pytest.raises(tb.PhoneSendError, match="not connected"):
        await asyncio.to_thread(tb._svc_send_document, str(p), "")


async def test_send_text_blocks_until_sent(env: Env):
    await asyncio.to_thread(tb._svc_send_text, "hello from the PC")
    assert env.api.texts() == ["hello from the PC"]


async def test_notifier_modes(env: Env, monkeypatch: pytest.MonkeyPatch):
    away: list = []
    monkeypatch.setattr(bus, "user_is_away", lambda minutes: away.append(minutes) or away_state[0])
    away_state = [False]

    async def fire(opts: dict, title: str = "Reminder", text: str = "stretch") -> None:
        await asyncio.to_thread(tb._notifier, title, text, opts)
        await asyncio.sleep(0.08)

    await fire({"phone": "never"})
    await fire({"phone": "auto"})                       # present at the PC: stay quiet
    assert env.api.texts() == [] and away == [config.load_config()["away_minutes"]]
    await fire({"phone": "always"})
    assert env.api.texts() == ["Reminder\nstretch"]
    away_state[0] = True
    await fire({"phone": "auto"}, title="Zynx", text="battery low")   # away: goes to the phone
    assert env.api.texts()[-1] == "battery low"
    await fire({"phone": "bogus"})
    assert len(env.api.texts()) == 2
    monkeypatch.setattr(tb, "_app", None)               # channel stopped: silent
    await fire({"phone": "always"})
    assert len(env.api.texts()) == 2


# ------------------------------------------------------------------ voice notes


VOICE = {"voice": {"file_id": "f1", "file_unique_id": "u1", "duration": 3, "file_size": 5000}}


def _fake_voice(monkeypatch: pytest.MonkeyPatch, fn: Optional[Callable[[str], str]]) -> list:
    seen: list = []
    mod = types.ModuleType("voice")
    if fn is not None:
        def transcribe_file(path: str) -> str:
            seen.append(path)
            assert Path(path).exists() and Path(path).parent == config.TMP_DIR and path.endswith(".ogg")
            return fn(path)

        mod.transcribe_file = transcribe_file  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "voice", mod)
    return seen


@pytest.fixture
def tmp_voice_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    d = tmp_path / "tmp"
    monkeypatch.setattr(config, "TMP_DIR", d)
    return d


async def test_voice_note_is_transcribed_deleted_and_run_as_text(env: Env, monkeypatch: pytest.MonkeyPatch, tmp_voice_dir: Path):
    seen = _fake_voice(monkeypatch, lambda p: "  play some music  ")
    await env.app.process_update(msg(env, None, extra=VOICE))
    assert len(seen) == 1 and not Path(seen[0]).exists() and list(tmp_voice_dir.iterdir()) == []
    assert "I heard: play some music" in env.api.texts()
    assert [(t.text, t.source, t.sender_id) for t in env.submitted] == [("play some music", "telegram", OWNER)]


async def test_voice_temp_file_deleted_even_when_transcription_raises(env: Env, monkeypatch: pytest.MonkeyPatch, tmp_voice_dir: Path):
    def boom(path: str) -> str:
        raise RuntimeError("model exploded")

    seen = _fake_voice(monkeypatch, boom)
    await env.app.process_update(msg(env, None, extra=VOICE))
    assert len(seen) == 1 and not Path(seen[0]).exists() and list(tmp_voice_dir.iterdir()) == []
    assert env.submitted == [] and "could not transcribe" in env.api.texts()[-1]


async def test_voice_partial_download_is_deleted(env: Env, monkeypatch: pytest.MonkeyPatch, tmp_voice_dir: Path):
    _fake_voice(monkeypatch, lambda p: "never reached")
    env.api.file_factory = lambda kw: _FakeFile(b"half", fail=NetworkError("dropped"))
    await env.app.process_update(msg(env, None, extra=VOICE))
    assert list(tmp_voice_dir.iterdir()) == [] and env.submitted == []
    assert "could not download" in env.api.texts()[-1]


async def test_voice_not_available_yet(env: Env, monkeypatch: pytest.MonkeyPatch, tmp_voice_dir: Path):
    monkeypatch.setitem(sys.modules, "voice", None)                    # import fails
    await env.app.process_update(msg(env, None, extra=VOICE))
    _fake_voice(monkeypatch, None)                                      # module exists, no transcribe_file
    await env.app.process_update(msg(env, None, extra=VOICE))
    assert env.api.texts() == ["voice notes are not available yet"] * 2
    assert env.api.named("get_file") == [] and env.submitted == []


async def test_voice_over_20_mb_refused_before_download(env: Env, monkeypatch: pytest.MonkeyPatch, tmp_voice_dir: Path):
    _fake_voice(monkeypatch, lambda p: "x")
    big = {"voice": {"file_id": "f1", "file_unique_id": "u1", "duration": 900, "file_size": 21 * 1024 * 1024}}
    await env.app.process_update(msg(env, None, extra=big))
    assert env.api.named("get_file") == [] and "20 MB" in env.api.texts()[0]
    # and when Telegram only reveals the size from getFile
    env.api.file_factory = lambda kw: _FakeFile(b"x", size=25 * 1024 * 1024)
    small_claim = {"voice": {"file_id": "f2", "file_unique_id": "u2", "duration": 9}}
    await env.app.process_update(msg(env, None, extra=small_claim))
    assert env.submitted == [] and list(tmp_voice_dir.iterdir()) == []


async def test_silent_voice_note_is_not_queued(env: Env, monkeypatch: pytest.MonkeyPatch, tmp_voice_dir: Path):
    _fake_voice(monkeypatch, lambda p: "   ")
    await env.app.process_update(msg(env, None, extra=VOICE))
    assert env.submitted == [] and "could not make out" in env.api.texts()[-1]


async def test_voice_note_from_stranger_is_ignored(env: Env, monkeypatch: pytest.MonkeyPatch, tmp_voice_dir: Path):
    seen = _fake_voice(monkeypatch, lambda p: "open the pod bay doors")
    await env.app.process_update(msg(env, None, user=STRANGER, extra=VOICE))
    assert seen == [] and env.api.calls == [] and env.submitted == []


# ------------------------------------------------------------------ start / stop / logging


class FakeUpdater:
    def __init__(self, log: list) -> None:
        self.log, self.running = log, False

    async def start_polling(self, **kw: Any) -> None:
        self.log.append(("start_polling", kw))
        self.running = True

    async def stop(self) -> None:
        self.log.append(("updater.stop", {}))
        self.running = False


class FakeApp:
    def __init__(self, log: list, fail: Optional[Exception] = None) -> None:
        self.log, self.fail, self.running = log, fail, False
        self.updater = FakeUpdater(log)
        self.bot = SimpleNamespace(token=TOKEN)

    def add_handler(self, handler: Any, group: int = 0) -> None:
        self.log.append(("add_handler", group))

    def add_error_handler(self, cb: Callable) -> None:
        self.log.append(("add_error_handler", None))

    async def initialize(self) -> None:
        if self.fail:
            raise self.fail
        self.log.append(("initialize", None))

    async def start(self) -> None:
        self.log.append(("start", None))
        self.running = True

    async def stop(self) -> None:
        self.log.append(("stop", None))
        self.running = False

    async def shutdown(self) -> None:
        self.log.append(("shutdown", None))


def _tb_records(caplog: pytest.LogCaptureFixture, level: int = logging.WARNING) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == "zynx.telegram" and r.levelno >= level]


async def test_start_without_owner_id_returns_quietly(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    monkeypatch.setattr(config, "owner_id", lambda: 0)
    monkeypatch.setattr(secrets_store, "get_secret", lambda name: pytest.fail("must not read the token"))
    monkeypatch.setattr(tb, "_build_application", lambda token: pytest.fail("must not build an app"))
    with caplog.at_level(logging.DEBUG):
        await tb.start(None)
    recs = _tb_records(caplog)
    assert len(recs) == 1 and "disabled" in recs[0].getMessage() and recs[0].exc_info is None
    assert tb._app is None and tb._supervisor is None and bus.services.send_document is None


async def test_start_without_token_returns_quietly(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    monkeypatch.setattr(config, "owner_id", lambda: OWNER)

    def missing(name: str) -> str:
        raise secrets_store.MissingSecret("secret 'telegram_token' is not set")

    monkeypatch.setattr(secrets_store, "get_secret", missing)
    monkeypatch.setattr(tb, "_build_application", lambda token: pytest.fail("must not build an app"))
    with caplog.at_level(logging.DEBUG):
        await tb.start(None)
    recs = _tb_records(caplog)
    assert len(recs) == 1 and "disabled" in recs[0].getMessage() and recs[0].exc_info is None
    assert tb._app is None
    await tb.stop()   # stop() without a running channel is harmless


async def test_start_and_stop_sequence_with_hooks(monkeypatch: pytest.MonkeyPatch):
    log: list = []
    built: list = []
    monkeypatch.setattr(config, "owner_id", lambda: OWNER)
    monkeypatch.setattr(secrets_store, "get_secret", lambda name: TOKEN)
    monkeypatch.setattr(tb, "_build_application", lambda token: built.append(token) or FakeApp(log))
    await tb.start(None)
    names = [n for n, _ in log]
    assert built == [TOKEN]
    assert names.index("initialize") < names.index("start") < names.index("start_polling")
    poll_kw = dict(log)["start_polling"]
    assert poll_kw["timeout"] == 30 and poll_kw["drop_pending_updates"] is True
    assert poll_kw["allowed_updates"] == ["message", "callback_query"] and callable(poll_kw["error_callback"])
    for name, fn in tb._HOOKS.items():
        assert getattr(bus.services, name) is fn
    assert tb._notifier in bus._notifiers
    await tb.start(None)                                  # second start is ignored
    assert names.count("initialize") == 1
    await tb.stop()
    names = [n for n, _ in log]
    assert names[-3:] == ["updater.stop", "stop", "shutdown"]
    assert all(getattr(bus.services, n) is None for n in tb._HOOKS)
    await tb.stop()                                       # idempotent
    await asyncio.to_thread(tb._notifier, "t", "x", {"phone": "always"})   # stopped notifier stays silent


async def test_network_down_at_boot_retries_instead_of_crashing(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    log: list = []
    monkeypatch.setattr(config, "owner_id", lambda: OWNER)
    monkeypatch.setattr(secrets_store, "get_secret", lambda name: TOKEN)
    monkeypatch.setattr(tb, "_build_application", lambda token: FakeApp(log, fail=NetworkError("httpx.ConnectError: dns")))
    with caplog.at_level(logging.DEBUG):
        await tb.start(None)
        assert tb._supervisor is not None and not tb._supervisor.done()
        assert tb._app is None and bus.services.send_document is None
        await tb.stop()
    assert tb._supervisor is None
    assert [r for r in _tb_records(caplog) if r.exc_info] == []   # one line, no traceback
    assert ("shutdown", None) in log                              # the half-built app was cleaned up


async def test_rejected_token_disables_channel_without_leaking_it(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    log: list = []
    monkeypatch.setattr(config, "owner_id", lambda: OWNER)
    monkeypatch.setattr(secrets_store, "get_secret", lambda name: TOKEN)
    # PTB really does put the token into this exception's message.
    err = InvalidToken(f"The token `{TOKEN}` was rejected by the server.")
    monkeypatch.setattr(tb, "_build_application", lambda token: FakeApp(log, fail=err))
    toasts: list = []
    bridge = bus.NullBridge()
    bridge.toast.connect(lambda title, text: toasts.append(text))
    with caplog.at_level(logging.DEBUG):
        await tb.start(bridge)
    assert tb._app is None and tb._supervisor is None
    assert TOKEN not in caplog.text and all(TOKEN not in r.getMessage() for r in caplog.records)
    assert any("rejected the bot token" in r.getMessage() for r in _tb_records(caplog, logging.ERROR))
    assert toasts and TOKEN not in toasts[0]


async def test_real_ptb_rejects_token_without_logging_it(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    """Real Application/Bot.initialize: PTB itself puts the token into the InvalidToken text."""
    api = Api()
    _install_api(monkeypatch, api)

    async def unauthorized(self: Any, *a: Any, **kw: Any) -> Any:
        raise InvalidToken("Unauthorized")

    monkeypatch.setattr(telegram.Bot, "get_me", unauthorized)
    monkeypatch.setattr(config, "owner_id", lambda: OWNER)
    monkeypatch.setattr(secrets_store, "get_secret", lambda name: TOKEN)
    with caplog.at_level(logging.DEBUG):
        await tb.start(None)
    assert tb._app is None and tb._supervisor is None and bus.services.send_document is None
    assert TOKEN not in caplog.text and all(TOKEN not in (r.getMessage() + (r.exc_text or "")) for r in caplog.records)
    assert any("rejected the bot token" in r.getMessage() for r in _tb_records(caplog, logging.ERROR))


async def test_real_ptb_offline_at_boot_retries_then_stops_cleanly(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    api = Api()
    _install_api(monkeypatch, api)

    async def offline(self: Any, *a: Any, **kw: Any) -> Any:
        raise NetworkError("httpx.ConnectError: getaddrinfo failed")

    monkeypatch.setattr(telegram.Bot, "get_me", offline)
    monkeypatch.setattr(config, "owner_id", lambda: OWNER)
    monkeypatch.setattr(secrets_store, "get_secret", lambda name: TOKEN)
    with caplog.at_level(logging.DEBUG):
        await tb.start(None)
        assert tb._supervisor is not None and tb._app is None
        await tb.stop()
    assert tb._supervisor is None and TOKEN not in caplog.text
    assert [r for r in _tb_records(caplog) if r.exc_info] == []


async def test_handler_crash_is_contained_and_scrubbed(env: Env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    def explode() -> str:
        raise RuntimeError(f"unexpected {TOKEN}")

    monkeypatch.setattr(tb, "_status_text", explode)
    with caplog.at_level(logging.DEBUG):
        tb._install_log_redaction()
        await env.app.process_update(msg(env, "/status"))
    assert env.api.texts() == ["Something went wrong handling that. Details are in the PC log."]
    assert TOKEN not in caplog.text and any("handler error" in r.getMessage() for r in caplog.records)


async def test_unexpected_queue_error_is_reported_not_raised(env: Env, monkeypatch: pytest.MonkeyPatch):
    def broken(task: Any) -> None:
        raise ValueError("queue exploded")

    monkeypatch.setattr(bus, "submit_task", broken)
    await env.app.process_update(msg(env, "hello"))
    assert env.api.texts() == ["I could not queue that. Details are in the PC log."]


async def test_log_redaction_scrubs_tokens_and_mutes_httpx(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.DEBUG):
        tb._install_log_redaction()
        assert logging.getLogger("httpx").level >= logging.WARNING
        assert logging.getLogger("httpcore").level >= logging.WARNING
        logging.getLogger("some.lib").warning("POST https://api.telegram.org/bot%s/getUpdates failed", TOKEN)
        logging.getLogger("zynx.telegram").error("plain %s", f"token is {TOKEN}")
        try:
            raise InvalidToken(f"The token `{TOKEN}` was rejected by the server.")
        except InvalidToken:
            logging.getLogger("telegram.ext").exception("boom")
    assert TOKEN not in caplog.text
    for r in caplog.records:
        assert TOKEN not in r.getMessage() and TOKEN not in (r.exc_text or "")
    assert "<bot-token>" in caplog.text


async def test_full_polling_flow_with_real_application_never_logs_token(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    """start() -> real PTB polling (network patched) -> handlers -> stop(), at DEBUG, with /stop sent
    while a text task's submit is blocked. Also proves the token stays out of every log record."""
    api = Api()
    _install_api(monkeypatch, api)
    audit, safety = _make_audit(), _make_safety()
    monkeypatch.setitem(sys.modules, "audit", audit)
    monkeypatch.setitem(sys.modules, "safety", safety)
    monkeypatch.setattr(config, "owner_id", lambda: OWNER)
    monkeypatch.setattr(secrets_store, "get_secret", lambda name: TOKEN)
    entered, release = threading.Event(), threading.Event()

    def blocking_submit(task: Any) -> None:
        entered.set()
        release.wait(10)

    monkeypatch.setattr(bus, "submit_task", blocking_submit)
    bot_for_json = telegram.Bot(TOKEN)
    bot_for_json._bot_user = User(id=777, first_name="Zynx", is_bot=True, username="zynx_test_bot")
    seq = itertools.count(1)

    def mk(text: str, user: int = OWNER) -> Update:
        m = {"message_id": next(seq), "date": int(time.time()), "chat": {"id": user, "type": "private"},
             "from": {"id": user, "is_bot": False, "first_name": "T"}, "text": text}
        if text.startswith("/"):
            m["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
        return Update.de_json({"update_id": next(seq), "message": m}, bot_for_json)

    batches = [[mk("run something slow"), mk("/stop"), mk("hi there", user=STRANGER)]]
    polls: list = []

    async def get_updates(self: Any, *a: Any, **kw: Any) -> list:
        polls.append(kw)
        await asyncio.sleep(0.02)
        return batches.pop(0) if batches else []

    monkeypatch.setattr(telegram.Bot, "get_updates", get_updates)
    with caplog.at_level(logging.DEBUG):
        await tb.start(None)
        try:
            assert tb._app is not None and bus.services.send_approval_to_phone is tb._svc_send_approval
            await until(lambda: safety.paused_calls == [(True, "telegram")], 5)      # /stop got through
            assert entered.is_set() and "Paused. Only you at the PC can resume." in api.texts()
            await until(lambda: any(e["decision"] == "ignored_sender" for e in audit.entries), 5)
            assert polls and polls[0]["allowed_updates"] == ["message", "callback_query"]
            assert api.named("delete_webhook")[0]["drop_pending_updates"] is True
        finally:
            release.set()
            await tb.stop()
    assert TOKEN not in caplog.text
    assert all(TOKEN not in r.getMessage() for r in caplog.records)
    assert tb._app is None and bus.services.send_document is None


# ------------------------------------------------------------------ source-level rules


def test_module_never_references_the_resume_function():
    assert "clear_paused" not in SOURCE


def test_module_has_no_run_polling_shell_or_eval_and_lazy_imports():
    tree = ast.parse(SOURCE)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            assert name not in {"run_polling", "run_webhook", "system", "popen", "Popen", "eval", "exec", "check_output", "check_call"}, name
    top_level = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.add(node.module.split(".")[0])
    assert not top_level & {"safety", "audit", "voice", "subprocess", "os", "keyring"}
    assert "get_secret" in SOURCE and SOURCE.count("get_secret(") == 1   # the token is read exactly once


def test_no_command_can_change_settings_or_secrets():
    registered = set(__import__("re").findall(r'CommandHandler\(\s*(\[[^\]]*\]|"[^"]*")', SOURCE))
    flat = " ".join(registered)
    for word in ("resume", "unpause", "allow", "config", "secret", "token", "set", "shell", "exec", "run"):
        assert word not in flat, word
    assert "owner_telegram_id" not in SOURCE.replace("owner_telegram_id is 0", "")


# ------------------------------------------------------------------ health lines in /status (N8)


@pytest.fixture
def health_reg(monkeypatch: pytest.MonkeyPatch):
    import health

    health.reset()
    monkeypatch.setattr(tb, "_recovery_task", None)
    monkeypatch.setattr(tb, "_last_poll_error", 0.0)
    yield health
    health.reset()


async def test_status_lists_every_known_component_with_ok_or_failed(env: Env, health_reg: Any):
    health_reg.report("voice", False, "mic stream died")
    health_reg.report("tts", True)
    health_reg.report("zeta", True)
    await env.app.process_update(msg(env, "/status"))
    text = env.api.texts()[0]
    assert "Health:" in text and "- voice: failed, last error 0 min ago: mic stream died" in text
    assert "- tts: ok" in text and "- ollama: no report yet" in text and "- zeta: ok" in text
    known = [ln for ln in text.splitlines() if ln.startswith("- ")]
    assert [ln.split(":")[0] for ln in known[:7]] == ["- " + n for n in health_reg.KNOWN]
    assert env.submitted == []                                       # still answered before the task queue
    assert "Battery" in text and "Last actions:" in text             # the old content is still there


def test_health_lines_show_minutes_since_the_last_error(health_reg: Any, monkeypatch: pytest.MonkeyPatch):
    now = 50_000.0
    monkeypatch.setattr(health_reg, "_clock", lambda: now)
    health_reg.report("groq", False, "429 rate limited")
    health_reg.report("scheduler", False, "job x raised KeyError")
    monkeypatch.setattr(health_reg, "_clock", lambda: now + 60)
    health_reg.report("scheduler", True)                             # recovered, but the error is remembered
    lines = tb._health_lines(now=now + 125 * 60)
    assert "- groq: failed, last error 125 min ago: 429 rate limited" in lines
    assert "- scheduler: ok (last error 125 min ago)" in lines
    assert "- voice: no report yet" in lines


async def test_status_survives_a_broken_health_registry(env: Env, health_reg: Any, monkeypatch: pytest.MonkeyPatch):
    def broken() -> dict:
        raise RuntimeError("boom")

    monkeypatch.setattr(health_reg, "snapshot", broken)
    await env.app.process_update(msg(env, "/status"))
    text = env.api.texts()[0]
    assert "Health: unknown" in text and "Current task:" in text


async def test_polling_errors_mark_telegram_failed_then_it_recovers_when_they_stop(health_reg: Any, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(tb, "POLL_QUIET_S", 0.15)
    tb._polling_error(NetworkError("httpx.ConnectError: getaddrinfo failed"))
    assert health_reg.summary() == "telegram: polling: NetworkError"
    task = tb._recovery_task
    assert task is not None and not task.done()
    await asyncio.sleep(0.08)
    tb._polling_error(NetworkError("again"))                         # a newer error moves the deadline
    assert tb._recovery_task is task                                 # one watcher, not one per error
    await asyncio.sleep(0.1)
    assert health_reg.summary() != "all ok"
    await until(lambda: health_reg.summary() == "all ok")
    assert health_reg.snapshot()["telegram"]["last_error_at"] is not None


async def test_polling_error_without_a_loop_just_marks_failed(health_reg: Any):
    await asyncio.to_thread(tb._polling_error, NetworkError("x"))
    assert health_reg.summary().startswith("telegram: polling")
    assert tb._recovery_task is None


async def test_any_owner_update_proves_polling_works(env: Env, health_reg: Any):
    health_reg.report("telegram", False, "polling: NetworkError")
    await env.app.process_update(msg(env, "/help"))
    assert health_reg.snapshot()["telegram"]["ok"] is True


async def test_stop_cancels_the_recovery_watcher(health_reg: Any, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(tb, "POLL_QUIET_S", 30.0)
    tb._polling_error(NetworkError("x"))
    task = tb._recovery_task
    assert task is not None
    await tb.stop()
    await asyncio.sleep(0)
    assert task.cancelled() and tb._recovery_task is None


async def test_connect_results_are_reported_without_leaking_the_token(health_reg: Any, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "owner_id", lambda: OWNER)
    monkeypatch.setattr(secrets_store, "get_secret", lambda name: TOKEN)
    log: list = []
    monkeypatch.setattr(tb, "_build_application", lambda token: FakeApp(log))
    await tb.start(None)
    assert health_reg.snapshot()["telegram"]["ok"] is True
    await tb.stop()

    health_reg.reset()
    monkeypatch.setattr(tb, "_build_application", lambda token: FakeApp(log, fail=NetworkError("dns")))
    await tb.start(None)
    assert health_reg.summary() == "telegram: not reachable (NetworkError)"
    await tb.stop()

    health_reg.reset()
    err = InvalidToken(f"The token `{TOKEN}` was rejected by the server.")
    monkeypatch.setattr(tb, "_build_application", lambda token: FakeApp(log, fail=err))
    await tb.start(None)
    assert health_reg.summary() == "telegram: bot token rejected" and TOKEN not in health_reg.summary()


# ------------------------------------------------------------------ file choices (bus.ask_choice) on the phone

CID = "0123456789abcdef"
CHOICE_FILES = ["CV_cybersecurity.pdf", "CV_2023_web.pdf", "Resume_old.docx"]


@pytest.fixture
def choice_calls(monkeypatch: pytest.MonkeyPatch) -> list:
    """bus.resolve_choice replaced by a recorder (the real one is covered by tests/test_bus_choice.py)."""
    calls: list = []
    monkeypatch.setattr(bus, "resolve_choice", lambda cid, idx, via: calls.append((cid, idx, via)) or True)
    return calls


async def send_choice(env: Env, cid: str = CID, options: Optional[list] = None, **extra: Any) -> None:
    req = {"id": cid, "summary": "Which resume?", "options": list(options or CHOICE_FILES), "source": "telegram",
           "expires_at": time.time() + 60, **extra}
    before = len(env.api.named("send_message"))
    await asyncio.to_thread(tb._svc_send_choice, req)
    await until(lambda: len(env.api.named("send_message")) > before and tb._choices[cid].message_id is not None)


def tap(env: Env, data: str, *, user: int = OWNER, cid: str = CID) -> Update:
    rec = tb._choices.get(cid)
    return cb(env, data, user=user, message_id=rec.message_id if rec is not None and rec.message_id else 50)


async def test_choice_message_lists_the_files_with_one_numbered_button_each(env: Env):
    await send_choice(env)
    sent = env.api.named("send_message")[-1]
    assert sent["chat_id"] == OWNER and _plain(sent)
    for i, name in enumerate(CHOICE_FILES):
        assert f"{i + 1}. {name}" in sent["text"]                         # the whole list is in the message too
    assert "Which resume?" in sent["text"] and "approval" in sent["text"]   # it says sending still needs approval
    rows = sent["reply_markup"].inline_keyboard
    assert [r[0].callback_data for r in rows] == [f"ch:{CID}:0", f"ch:{CID}:1", f"ch:{CID}:2", f"ch:{CID}:n"]
    assert [r[0].text for r in rows[:3]] == [f"{i + 1}. {n}" for i, n in enumerate(CHOICE_FILES)]
    assert rows[3][0].text == "None of these"
    assert all(len(b.callback_data.encode()) <= 64 and tb._CHOICE_CB_RE.match(b.callback_data) for r in rows for b in r)


async def test_a_long_name_is_shortened_on_its_button_but_whole_in_the_message(env: Env):
    long_name = "A" * 90 + "_final_version.pdf"
    await send_choice(env, options=[long_name, "b.txt"])
    sent = env.api.named("send_message")[-1]
    label = sent["reply_markup"].inline_keyboard[0][0].text
    assert long_name in sent["text"] and len(label) <= len("1. ") + tb.MAX_CHOICE_BUTTON and label.endswith(".pdf")


async def test_tap_resolves_via_telegram_edits_the_message_and_is_answered_once(env: Env, choice_calls: list):
    await send_choice(env)
    await env.app.process_update(tap(env, f"ch:{CID}:1"))
    assert choice_calls == [(CID, 1, "telegram")]
    assert len(env.api.named("answer_callback_query")) == 1
    edits = env.api.edits()
    assert len(edits) == 1 and "Chosen: 2. CV_2023_web.pdf" in edits[0]["text"]
    assert edits[0]["reply_markup"].inline_keyboard == ()                 # the buttons are gone
    assert edits[0]["message_id"] == tb._choices[CID].message_id


async def test_none_of_these_resolves_none(env: Env, choice_calls: list):
    await send_choice(env)
    await env.app.process_update(tap(env, f"ch:{CID}:n"))
    assert choice_calls == [(CID, None, "telegram")]
    assert "None of these" in env.api.edits()[0]["text"]


async def test_a_second_tap_is_single_use_and_answers_expired(env: Env, choice_calls: list):
    await send_choice(env)
    await env.app.process_update(tap(env, f"ch:{CID}:0"))
    await env.app.process_update(tap(env, f"ch:{CID}:1"))
    await env.app.process_update(tap(env, f"ch:{CID}:n"))
    assert choice_calls == [(CID, 0, "telegram")]                         # only the first tap counted
    assert len(env.api.edits()) == 1 and "Chosen: 1." in env.api.edits()[0]["text"]
    answers = env.api.named("answer_callback_query")
    assert len(answers) == 3 and all("expired" in str(a.get("text", "")).lower() for a in answers[1:])


async def test_a_tap_from_a_stranger_or_a_group_is_ignored_and_changes_nothing(env: Env, choice_calls: list):
    await send_choice(env)
    await env.app.process_update(tap(env, f"ch:{CID}:0", user=STRANGER))
    assert choice_calls == [] and env.audit.entries[-1]["decision"] == "ignored_sender"
    assert env.api.named("answer_callback_query") == [] and env.api.edits() == []     # not even an answer
    group = Update.de_json({
        "update_id": next(env.seq),
        "callback_query": {
            "id": "cbqgroup", "chat_instance": "ci", "data": f"ch:{CID}:0",
            "from": {"id": OWNER, "is_bot": False, "first_name": "T"},
            "message": {"message_id": tb._choices[CID].message_id, "date": int(time.time()), "text": "x",
                        "chat": {"id": -100123, "type": "supergroup", "title": "g"}},
        },
    }, env.app.bot)
    tb._ignore_state.clear()
    await env.app.process_update(group)
    assert choice_calls == [] and env.api.named("answer_callback_query") == [] and env.api.edits() == []
    assert tb._choices[CID].closed is None                                # still open for the real owner
    await env.app.process_update(tap(env, f"ch:{CID}:2"))
    assert choice_calls == [(CID, 2, "telegram")]


async def test_the_choice_handler_checks_the_owner_itself(env: Env, choice_calls: list):
    await send_choice(env)
    ctx = SimpleNamespace(bot=env.app.bot, error=None)
    await tb._on_choice_callback(tap(env, f"ch:{CID}:0", user=STRANGER), ctx)    # called directly, past PTB's filter
    assert choice_calls == [] and env.api.named("answer_callback_query") == []
    handlers = [h for h in env.app.handlers[tb.GROUP_MAIN] if h.callback is tb._on_choice_callback]
    assert len(handlers) == 1
    assert not handlers[0].check_update(tap(env, f"ch:{CID}:0", user=STRANGER))
    assert handlers[0].check_update(tap(env, f"ch:{CID}:0"))
    assert not handlers[0].check_update(tap(env, "ap:ab12cd34"))           # approvals keep their own handler


@pytest.mark.parametrize("data", [f"ch:{'f' * 16}:0", f"ch:{CID}:3", f"ch:{CID}:4"])
async def test_stale_unknown_or_out_of_range_taps_get_expired_and_change_nothing(env: Env, choice_calls: list, data: str):
    await send_choice(env)                                                 # three options: 3 and 4 do not exist
    await env.app.process_update(tap(env, data))
    assert choice_calls == [] and env.api.edits() == []
    answers = env.api.named("answer_callback_query")
    assert len(answers) == 1 and "expired" in str(answers[0].get("text", "")).lower()
    assert tb._choices[CID].closed is None                                 # and the real choice is still open


async def test_a_tap_on_another_message_is_refused(env: Env, choice_calls: list):
    await send_choice(env)
    await env.app.process_update(cb(env, f"ch:{CID}:0", message_id=tb._choices[CID].message_id + 7))
    assert choice_calls == [] and env.api.edits() == [] and tb._choices[CID].closed is None


async def test_malformed_choice_callback_data_is_dropped(env: Env, choice_calls: list):
    await send_choice(env)
    for data in ("ch:", f"ch:{CID}", f"ch:{CID}:5", f"ch:{CID}:-1", f"ch:{CID.upper()}:0", f"ch:{CID}:0;x", "ch:zz:0"):
        await env.app.process_update(tap(env, data))
    assert choice_calls == [] and env.api.edits() == []


async def test_a_tap_after_the_core_gave_up_is_expired_and_edits_the_prompt(env: Env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bus, "resolve_choice", lambda cid, idx, via: False)     # timed out a moment ago
    await send_choice(env)
    await env.app.process_update(tap(env, f"ch:{CID}:0"))
    assert len(env.api.edits()) == 1 and "Expired" in env.api.edits()[0]["text"]
    assert "Chosen" not in env.api.edits()[0]["text"]


async def test_resolve_errors_do_not_claim_a_choice(env: Env, monkeypatch: pytest.MonkeyPatch):
    def boom(*a: Any) -> bool:
        raise RuntimeError("boom")

    monkeypatch.setattr(bus, "resolve_choice", boom)
    await send_choice(env)
    await env.app.process_update(tap(env, f"ch:{CID}:0"))
    assert "Chosen" not in env.api.edits()[0]["text"]


async def test_choice_closed_elsewhere_edits_the_message_once(env: Env, choice_calls: list):
    await send_choice(env)
    await asyncio.to_thread(tb._svc_choice_closed, CID, "timeout")
    await until(lambda: len(env.api.edits()) == 1)
    assert "Expired" in env.api.edits()[0]["text"] and tb._choices[CID].timer is None
    await asyncio.to_thread(tb._svc_choice_closed, CID, "timeout")        # a repeat does nothing
    await env.app.process_update(tap(env, f"ch:{CID}:0"))                  # nor does a late tap
    await asyncio.sleep(0.05)
    assert len(env.api.edits()) == 1 and choice_calls == []


async def test_a_phone_tap_and_the_bus_hook_edit_only_once(env: Env, choice_calls: list):
    await send_choice(env)
    await env.app.process_update(tap(env, f"ch:{CID}:0"))
    await asyncio.to_thread(tb._svc_choice_closed, CID, "picked")         # the bus announces the end as well
    await asyncio.sleep(0.05)
    assert len(env.api.edits()) == 1


async def test_ended_before_the_message_landed_still_edits_afterwards(env: Env):
    env.api.send_gate = asyncio.Event()
    req = {"id": CID, "summary": "Which?", "options": CHOICE_FILES, "source": "telegram", "expires_at": time.time() + 60}
    await asyncio.to_thread(tb._svc_send_choice, req)
    await until(lambda: len(env.api.named("send_message")) == 1)
    await asyncio.to_thread(tb._svc_choice_closed, CID, "paused")
    await asyncio.sleep(0.05)
    assert env.api.edits() == []
    env.api.send_gate.set()
    await until(lambda: len(env.api.edits()) == 1)
    assert "paused" in env.api.edits()[0]["text"]


async def test_the_expiry_timer_is_armed_as_a_backup(env: Env):
    await send_choice(env, expires_at=time.time() + 30)
    rec = tb._choices[CID]
    assert rec.timer is not None
    rec.timer.cancel()


async def test_a_failed_send_unblocks_the_waiting_tool(env: Env, choice_calls: list):
    env.api.fail["send_message"] = [NetworkError("down")] * 5
    req = {"id": CID, "summary": "Which?", "options": CHOICE_FILES, "source": "telegram", "expires_at": time.time() + 60}
    await asyncio.to_thread(tb._svc_send_choice, req)
    await until(lambda: CID not in tb._choices)
    assert choice_calls == [(CID, None, "telegram")]                       # the bus is told nobody can answer


async def test_the_phone_hook_refuses_what_it_cannot_show(env: Env):
    base = {"id": CID, "summary": "Which?", "options": CHOICE_FILES, "expires_at": time.time() + 60}
    with pytest.raises(tb.PhoneSendError):
        await asyncio.to_thread(tb._svc_send_choice, {**base, "source": "voice"})      # a PC choice never goes out
    with pytest.raises(tb.PhoneSendError):
        await asyncio.to_thread(tb._svc_send_choice, {**base, "source": "telegram", "id": "short"})
    with pytest.raises(tb.PhoneSendError):
        await asyncio.to_thread(tb._svc_send_choice, {**base, "source": "telegram", "options": []})
    with pytest.raises(tb.PhoneSendError):
        await asyncio.to_thread(tb._svc_send_choice, {"source": "telegram"})
    assert tb._choices == {} and env.api.named("send_message") == []


async def test_the_phone_hook_without_a_channel_raises_and_the_bus_answers_none_at_once(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bus.services, "send_choice_to_phone", tb._svc_send_choice)
    with pytest.raises(tb.PhoneSendError):
        tb._svc_send_choice({"id": CID, "options": ["a"], "source": "telegram"})
    t0 = time.monotonic()
    assert await asyncio.to_thread(bus.ask_choice, "Which?", CHOICE_FILES, source="telegram") is None
    assert time.monotonic() - t0 < 1


async def test_stop_removes_the_buttons_and_unblocks_the_tool(env: Env, choice_calls: list):
    await send_choice(env)
    await tb.stop()
    assert len(env.api.edits()) == 1 and "Zynx stopped" in env.api.edits()[0]["text"]
    assert choice_calls == [(CID, None, "telegram")]


async def test_end_to_end_through_the_real_bus_a_tap_gives_the_tool_its_index(env: Env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bus.services, "send_choice_to_phone", tb._svc_send_choice)
    monkeypatch.setattr(bus.services, "choice_closed", tb._svc_choice_closed)
    monkeypatch.setattr(bus, "_bridge", bus.NullBridge())                  # no PC card: a phone choice is phone only
    pc_cards: list = []
    bus.get_bridge().ask_choice.connect(pc_cards.append)
    job = asyncio.create_task(asyncio.to_thread(bus.ask_choice, "Which resume?", CHOICE_FILES, source="telegram"))
    await until(lambda: len(env.api.named("send_message")) == 1)
    rec = next(iter(tb._choices.values()))
    await until(lambda: rec.message_id is not None)
    await env.app.process_update(cb(env, f"ch:{rec.id}:2", message_id=rec.message_id))
    assert await asyncio.wait_for(job, 3) == 2
    assert pc_cards == []                                                  # never on both
    await asyncio.sleep(0.05)
    assert len(env.api.edits()) == 1 and "Chosen: 3. Resume_old.docx" in env.api.edits()[0]["text"]
    assert [e["decision"] for e in env.audit.entries if e.get("tool") == "ask_choice"] == ["offered", "picked"]


async def test_end_to_end_the_kill_switch_cancels_a_phone_choice(env: Env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bus.services, "send_choice_to_phone", tb._svc_send_choice)
    monkeypatch.setattr(bus.services, "choice_closed", tb._svc_choice_closed)
    job = asyncio.create_task(asyncio.to_thread(bus.ask_choice, "Which?", CHOICE_FILES, source="telegram"))
    await until(lambda: len(env.api.named("send_message")) == 1)
    rec = next(iter(tb._choices.values()))
    await until(lambda: rec.message_id is not None)
    await env.app.process_update(msg(env, "/stop"))                        # the real kill switch: bus.pause_and_cancel
    assert await asyncio.wait_for(job, 3) is None
    await until(lambda: len(env.api.edits()) == 1)
    assert "paused" in env.api.edits()[0]["text"].lower() and "nothing was chosen" in env.api.edits()[0]["text"]
    await env.app.process_update(cb(env, f"ch:{rec.id}:0", message_id=rec.message_id))   # a tap after the pause
    assert len(env.api.edits()) == 1


async def test_end_to_end_a_timeout_takes_the_buttons_away(env: Env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bus.services, "send_choice_to_phone", tb._svc_send_choice)
    monkeypatch.setattr(bus.services, "choice_closed", tb._svc_choice_closed)
    assert await asyncio.to_thread(bus.ask_choice, "Which?", CHOICE_FILES, source="telegram", timeout_s=0.2) is None
    await until(lambda: len(env.api.edits()) == 1)
    assert "Expired" in env.api.edits()[0]["text"]


def test_choice_code_adds_no_command_and_imports_filememory_lazily():
    tree = ast.parse(SOURCE)
    top_level = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.add(node.module.split(".")[0])
    assert "filememory" not in top_level                                    # imported only when /status runs
    assert SOURCE.count("resolve_choice(") == SOURCE.count('via="telegram")') >= 3     # always the phone channel


# ------------------------------------------------------------------ /status: file index line and the pause reason


def _fake_filememory(monkeypatch: pytest.MonkeyPatch, *, enabled: bool = True, line: Any = "File memory: 12 documents indexed.",
                     raises: Optional[Exception] = None) -> types.ModuleType:
    mem = SimpleNamespace(enabled=lambda: enabled)

    def status_line() -> str:
        if raises:
            raise raises
        return line

    mem.status_line = status_line
    mod = types.ModuleType("filememory")
    mod.get = lambda: mem  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "filememory", mod)
    monkeypatch.setattr(tb, "_file_memory_line", REAL_FILE_MEMORY_LINE)
    return mod


async def test_status_shows_the_file_memory_line_after_the_health_block(env: Env, monkeypatch: pytest.MonkeyPatch):
    _fake_filememory(monkeypatch)
    await env.app.process_update(msg(env, "/status"))
    lines = env.api.texts()[0].splitlines()
    assert "File memory: 12 documents indexed." in lines
    at = lines.index("File memory: 12 documents indexed.")
    last_health = max(i for i, ln in enumerate(lines) if ln.startswith("- ") and ": " in ln and i < at)
    assert last_health == at - 1 and lines[at + 1].startswith("Last actions")   # right after Health, before Last actions
    assert any(ln.startswith("Health:") for ln in lines[:at])


@pytest.mark.parametrize("kwargs", [{"enabled": False}, {"raises": RuntimeError("db locked")}, {"line": ""}, {"line": None}])
async def test_status_skips_the_file_memory_line_when_off_empty_or_raising(env: Env, monkeypatch: pytest.MonkeyPatch, kwargs: dict):
    _fake_filememory(monkeypatch, **kwargs)
    await env.app.process_update(msg(env, "/status"))
    text = env.api.texts()[0]
    assert "File memory" not in text and "Last actions" in text and "Health:" in text    # the rest of /status is intact


async def test_status_survives_filememory_missing_or_broken(env: Env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(tb, "_file_memory_line", REAL_FILE_MEMORY_LINE)
    monkeypatch.setitem(sys.modules, "filememory", None)                   # import fails
    assert await asyncio.to_thread(tb._file_memory_line) == ""
    broken = types.ModuleType("filememory")
    broken.get = lambda: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "filememory", broken)
    assert await asyncio.to_thread(tb._file_memory_line) == ""
    await env.app.process_update(msg(env, "/status"))
    assert "Last actions" in env.api.texts()[0]


async def test_status_line_is_one_short_plain_line(env: Env, monkeypatch: pytest.MonkeyPatch):
    _fake_filememory(monkeypatch, line="File memory:\n  12 documents\tindexed. " + "x" * 600)
    out = await asyncio.to_thread(tb._file_memory_line)
    assert "\n" not in out and "\t" not in out and len(out) <= 300 and out.startswith("File memory: 12 documents indexed.")


async def test_status_shows_why_zynx_is_paused(env: Env):
    env.safety.pause_reason = lambda: "telegram"                           # type: ignore[attr-defined]
    await env.app.process_update(msg(env, "/status"))
    assert "State: running" in env.api.texts()[-1] and "reason" not in env.api.texts()[-1]
    env.safety.paused_calls.append((True, "tray"))                         # the fake's is_paused() reads this
    env.safety.pause_reason = lambda: "tray\nsecond line"                  # type: ignore[attr-defined]
    await env.app.process_update(msg(env, "/status"))
    text = env.api.texts()[-1]
    assert "State: PAUSED (resume at the PC), reason: tray second line" in text


async def test_status_pause_reason_failures_do_not_break_it(env: Env):
    env.safety.paused_calls.append((True, "x"))
    env.safety.pause_reason = lambda: 1 / 0                                # type: ignore[attr-defined]
    await env.app.process_update(msg(env, "/status"))
    assert "State: PAUSED (resume at the PC)" in env.api.texts()[-1]       # no reason line, no crash
    del env.safety.pause_reason                                            # an older safety without the function
    await env.app.process_update(msg(env, "/status"))
    assert "State: PAUSED (resume at the PC)" in env.api.texts()[-1]
