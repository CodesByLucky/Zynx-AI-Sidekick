"""bus.ask_choice / bus.resolve_choice: the "which of these files?" question (a 1/2/3 answer that carries no authority).

No Qt, no network: a NullBridge stands in for the UI, the audit log and the pause file live in a temporary DATA_DIR,
and the blocking call runs in a real thread, the way a tool worker thread calls it.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audit  # noqa: E402
import bus  # noqa: E402
import config  # noqa: E402
import safety  # noqa: E402

FILES = ["CV_cybersecurity.pdf", "CV_2023_web.pdf", "Resume_old.docx"]


class Asker(threading.Thread):
    """Runs bus.ask_choice in a real thread and keeps what it returned."""

    def __init__(self, summary="Which resume?", options=None, **kw):
        super().__init__(daemon=True)
        self.args, self.kw = (summary, list(FILES) if options is None else options), kw
        self.result: object = "unset"
        self.took = 0.0

    def run(self) -> None:
        t0 = time.monotonic()
        self.result = bus.ask_choice(*self.args, **self.kw)
        self.took = time.monotonic() - t0


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)                 # audit.jsonl and paused.json stay in tmp
    bridge = bus.NullBridge()
    monkeypatch.setattr(bus, "_bridge", bridge)
    monkeypatch.setattr(bus, "_choice", None)
    for hook in ("send_choice_to_phone", "choice_closed"):
        monkeypatch.setattr(bus.services, hook, None)
    monkeypatch.setattr(safety, "_paused", False)                     # restored by monkeypatch when the test ends
    monkeypatch.setattr(safety, "_pause_reason", "")
    e = SimpleNamespace(bridge=bridge, asked=[], done=[], got_request=threading.Event(), tmp=tmp_path)

    def on_ask(req):
        e.asked.append(req)
        e.got_request.set()

    bridge.ask_choice.connect(on_ask)
    bridge.choice_done.connect(lambda cid, outcome: e.done.append((cid, outcome)))
    yield e
    bus._cancel_choice("cancelled")                                   # never leave a thread waiting behind a failed test


def start(env, **kw) -> Asker:
    t = Asker(**kw)
    t.start()
    assert env.got_request.wait(3), "the choice was never shown"
    return t


def audit_lines(env) -> list[dict]:
    return [ln for ln in audit.tail(50) if ln.get("tool") == "ask_choice"]


# ---------------------------------------------------------------- the happy path


def test_pick_returns_the_index_and_shows_the_request(env):
    t = start(env, source="voice")
    req = env.asked[0]
    assert set(req) == {"id", "summary", "options", "source", "expires_at"}
    assert req["options"] == FILES and req["source"] == "voice" and req["summary"] == "Which resume?"
    assert len(req["id"]) == 16 and int(req["id"], 16) >= 0                 # secrets.token_hex(8)
    assert 0 < req["expires_at"] - time.time() <= 60.5
    assert bus.resolve_choice(req["id"], 1, "mascot") is True
    t.join(3)
    assert t.result == 1
    assert env.done == [(req["id"], "picked")]                             # the card is told to go away
    assert bus._choice is None


def test_pick_writes_an_offered_and_an_answered_audit_line(env):
    t = start(env)
    bus.resolve_choice(env.asked[0]["id"], 2, "mascot")
    t.join(3)
    lines = audit_lines(env)
    assert [ln["decision"] for ln in lines] == ["offered", "picked"]
    assert "CV_cybersecurity.pdf" in lines[0]["shown_to_user"] and "1." in lines[0]["shown_to_user"]
    assert "option 3 picked via mascot" in lines[1]["result_summary"]
    assert lines[0]["args"]["id"] == lines[1]["args"]["id"] == env.asked[0]["id"]


def test_closing_the_card_is_a_none_answer(env):
    t = start(env)
    assert bus.resolve_choice(env.asked[0]["id"], None, "mascot") is True
    t.join(3)
    assert t.result is None and env.done == [(env.asked[0]["id"], "dismissed")]


def test_timeout_returns_none_and_frees_the_slot(env):
    t = Asker(timeout_s=0.15)
    t.start()
    t.join(3)
    assert t.result is None and 0.1 <= t.took < 2
    assert env.done and env.done[0][1] == "timeout"
    assert audit_lines(env)[-1]["decision"] == "timeout"
    assert bus.resolve_choice(env.asked[0]["id"], 0, "mascot") is False    # too late: it is gone
    env.got_request.clear()
    t2 = start(env)                                                        # and the next question is accepted
    bus.resolve_choice(env.asked[-1]["id"], 0, "mascot")
    t2.join(3)
    assert t2.result == 0


def test_the_wait_is_capped_below_the_tool_timeout(env):
    assert bus.MAX_CHOICE_TIMEOUT_S < safety.TOOL_TIMEOUT_S
    t = start(env, timeout_s=3600)
    assert env.asked[0]["expires_at"] - time.time() <= bus.MAX_CHOICE_TIMEOUT_S + 0.5
    bus.resolve_choice(env.asked[0]["id"], 0, "mascot")
    t.join(3)


# ---------------------------------------------------------------- cancel, pause, kill switch


def test_the_kill_switch_resolves_a_pending_choice_with_none(env):
    t = start(env)
    bus.pause_and_cancel("test")                                           # what /stop, the hotkey and the tray call
    t.join(3)
    assert t.result is None and t.took < 2
    assert env.done == [(env.asked[0]["id"], "paused")]
    assert safety.is_paused()
    assert bus.resolve_choice(env.asked[0]["id"], 0, "mascot") is False    # an answer after the pause changes nothing


def test_cancel_current_resolves_a_pending_choice_with_none(env):
    t = start(env)
    bus.cancel_current()
    t.join(3)
    assert t.result is None and env.done == [(env.asked[0]["id"], "cancelled")]


def test_a_choice_while_paused_is_refused_at_once_and_never_shown(env):
    safety.set_paused(True, "test")
    t0 = time.monotonic()
    assert bus.ask_choice("Which?", FILES) is None
    assert time.monotonic() - t0 < 1 and env.asked == []
    assert audit_lines(env)[-1]["decision"] == "refused"


def test_an_unreadable_pause_state_fails_closed(env, monkeypatch):
    monkeypatch.setattr(safety, "is_paused", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert bus.ask_choice("Which?", FILES) is None and env.asked == []


# ---------------------------------------------------------------- single use and bad input


def test_second_resolve_is_refused_and_does_not_change_the_answer(env):
    t = start(env)
    cid = env.asked[0]["id"]
    assert bus.resolve_choice(cid, 0, "mascot") is True
    assert bus.resolve_choice(cid, 1, "mascot") is False
    assert bus.resolve_choice(cid, None, "mascot") is False
    t.join(3)
    assert t.result == 0


@pytest.mark.parametrize("bad", [-1, 3, 99, True, False, 1.0, "1", [1]])
def test_a_bad_index_is_refused_and_the_choice_stays_open(env, bad):
    t = start(env)
    cid = env.asked[0]["id"]
    assert bus.resolve_choice(cid, bad, "mascot") is False
    assert t.is_alive() and bus._choice is not None
    assert bus.resolve_choice(cid, 2, "mascot") is True                    # the real answer still works
    t.join(3)
    assert t.result == 2


@pytest.mark.parametrize("cid", ["", "0" * 16, "nope", None, 123])
def test_a_bad_id_is_refused(env, cid):
    t = start(env)
    assert bus.resolve_choice(cid, 0, "mascot") is False
    assert bus.resolve_choice(env.asked[0]["id"], 0, "carrier-pigeon") is False     # unknown channel
    assert t.is_alive()
    bus.resolve_choice(env.asked[0]["id"], 0, "mascot")
    t.join(3)


def test_resolving_with_nothing_pending_is_false(env):
    assert bus.resolve_choice("a" * 16, 0, "mascot") is False


def test_a_second_pending_choice_returns_none_at_once_and_leaves_the_first_alone(env):
    t = start(env)
    t0 = time.monotonic()
    assert bus.ask_choice("Another?", ["a.txt", "b.txt"]) is None
    assert time.monotonic() - t0 < 1
    assert len(env.asked) == 1                                             # the second was never shown
    assert t.is_alive()
    bus.resolve_choice(env.asked[0]["id"], 1, "mascot")
    t.join(3)
    assert t.result == 1


def test_a_phone_tap_cannot_answer_a_pc_choice_and_the_pc_cannot_answer_a_phone_choice(env):
    t = start(env, source="voice")
    assert bus.resolve_choice(env.asked[0]["id"], 0, "telegram") is False
    assert t.is_alive()
    bus.resolve_choice(env.asked[0]["id"], 0, "mascot")
    t.join(3)

    sent = []
    bus.services.send_choice_to_phone = sent.append
    t2 = Asker(source="telegram")
    t2.start()
    deadline = time.monotonic() + 3
    while not sent and time.monotonic() < deadline:
        time.sleep(0.01)
    assert bus.resolve_choice(sent[0]["id"], 0, "mascot") is False
    assert bus.resolve_choice(sent[0]["id"], 0, "repl") is False
    assert t2.is_alive()
    assert bus.resolve_choice(sent[0]["id"], 2, "telegram") is True
    t2.join(3)
    assert t2.result == 2


# ---------------------------------------------------------------- where it is shown


def test_a_telegram_choice_goes_to_the_phone_only(env):
    sent, closed = [], []
    bus.services.send_choice_to_phone = sent.append
    bus.services.choice_closed = lambda cid, outcome: closed.append((cid, outcome))
    t = Asker(source="telegram")
    t.start()
    deadline = time.monotonic() + 3
    while not sent and time.monotonic() < deadline:
        time.sleep(0.01)
    assert sent and sent[0]["source"] == "telegram" and sent[0]["options"] == FILES
    assert env.asked == []                                                 # never on the PC as well
    bus.resolve_choice(sent[0]["id"], 0, "telegram")
    t.join(3)
    assert t.result == 0 and closed == [(sent[0]["id"], "picked")] and env.done == []


def test_a_pc_choice_never_goes_to_the_phone(env):
    sent = []
    bus.services.send_choice_to_phone = sent.append
    t = start(env, source="scheduler")
    assert sent == []
    bus.resolve_choice(env.asked[0]["id"], 0, "mascot")
    t.join(3)


def test_a_telegram_choice_without_a_phone_channel_returns_none_at_once(env):
    t0 = time.monotonic()
    assert bus.ask_choice("Which?", FILES, source="telegram") is None
    assert time.monotonic() - t0 < 1 and env.asked == [] and bus._choice is None


def test_no_ui_listening_returns_none_at_once(env, monkeypatch):
    monkeypatch.setattr(bus, "_bridge", bus.NullBridge())                  # nobody connected
    t0 = time.monotonic()
    assert bus.ask_choice("Which?", FILES) is None
    assert time.monotonic() - t0 < 1 and bus._choice is None
    assert audit_lines(env)[-1]["decision"] == "refused"


def test_a_ui_that_raises_does_not_wedge_the_slot(env):
    env.bridge.ask_choice._slots.clear()                                   # NullBridge swallows slot errors itself,
    env.bridge.ask_choice.connect(lambda req: 1 / 0)                       # so the call still waits; time it out
    assert bus.ask_choice("Which?", FILES, timeout_s=0.1) is None
    assert bus._choice is None


# ---------------------------------------------------------------- input cleaning


def test_options_are_cleaned_cut_and_limited(env):
    nasty = ["a\x00b\x1b[31m.pdf", "line1\nline2.pdf", "evil\u202egpj.exe", "x" * 500, "", "sixth", "seventh"]
    t = start(env, summary="Which\r\none?\x07", options=nasty)
    req = env.asked[0]
    assert req["summary"] == "Which one?"
    assert len(req["options"]) == bus.MAX_CHOICE_OPTIONS == 5              # the rest is dropped; indexes stay valid
    assert req["options"][0] == "ab[31m.pdf" and req["options"][1] == "line1 line2.pdf"
    assert "\u202e" not in req["options"][2] and req["options"][2] == "evilgpj.exe"
    assert len(req["options"][3]) == 120 and req["options"][3].endswith("...")
    assert req["options"][4] == "(no name)"
    assert all(ch.isprintable() for o in req["options"] for ch in o)
    bus.resolve_choice(req["id"], 4, "mascot")
    t.join(3)
    assert t.result == 4
    assert bus.resolve_choice(req["id"], 5, "mascot") is False


@pytest.mark.parametrize("opts", [[], (), "not a list", None, 5])
def test_no_options_means_no_question(env, opts):
    assert bus.ask_choice("Which?", opts) is None and env.asked == []


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), "soon", None])
def test_a_useless_timeout_means_no_question(env, timeout):
    assert bus.ask_choice("Which?", FILES, timeout_s=timeout) is None and env.asked == []


def test_an_unknown_source_is_treated_as_a_pc_source(env):
    t = start(env, source="carrier-pigeon")
    assert env.asked[0]["source"] == "chat"
    bus.resolve_choice(env.asked[0]["id"], 0, "mascot")
    t.join(3)


# ---------------------------------------------------------------- audit and threads


def test_an_audit_failure_never_breaks_the_choice(env, monkeypatch):
    def broken(entry):
        raise OSError("disk full")

    monkeypatch.setattr(audit, "append", broken)
    t = start(env)
    bus.resolve_choice(env.asked[0]["id"], 1, "mascot")
    t.join(3)
    assert t.result == 1


def test_a_missing_audit_module_never_breaks_the_choice(env, monkeypatch):
    monkeypatch.setitem(sys.modules, "audit", None)                        # import audit -> ImportError
    t = start(env)
    bus.resolve_choice(env.asked[0]["id"], 0, "mascot")
    t.join(3)
    assert t.result == 0


def test_audit_lines_hold_only_what_the_card_showed(env):
    t = start(env, options=["secret_plan.docx", "notes.txt"])
    bus.resolve_choice(env.asked[0]["id"], 0, "mascot")
    t.join(3)
    text = str([ln for ln in audit.tail(50) if ln.get("tool") == "ask_choice"])
    assert "secret_plan.docx" in text and "notes.txt" in text              # the names the owner saw
    assert str(env.tmp) not in text                                        # no folders, no contents


def test_many_threads_race_to_answer_and_exactly_one_wins(env):
    t = start(env)
    cid = env.asked[0]["id"]
    wins, gate = [], threading.Barrier(8)

    def racer(i):
        gate.wait()
        if bus.resolve_choice(cid, i % 3, "mascot"):
            wins.append(i % 3)

    racers = [threading.Thread(target=racer, args=(i,)) for i in range(8)]
    for r in racers:
        r.start()
    for r in racers:
        r.join(3)
    t.join(3)
    assert len(wins) == 1 and t.result == wins[0]


def test_resolve_races_the_timeout_without_a_double_answer(env):
    results = []
    for _ in range(20):
        env.asked.clear()
        env.got_request.clear()
        t = Asker(timeout_s=0.05)
        t.start()
        assert env.got_request.wait(3)
        time.sleep(0.04)                                                   # land right around the deadline
        results.append(bus.resolve_choice(env.asked[0]["id"], 1, "mascot"))
        t.join(3)
        assert t.result == (1 if results[-1] else None)                    # what resolve said is what the caller got
        assert bus._choice is None


def test_the_signals_exist_on_both_bridges():
    assert hasattr(bus.NullBridge(), "ask_choice") and hasattr(bus.NullBridge(), "choice_done")
    if bus._HAVE_QT:
        assert hasattr(bus.Bridge, "ask_choice") and hasattr(bus.Bridge, "choice_done")
