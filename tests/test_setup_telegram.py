"""scripts/setup_telegram.py: owner discovery must be spoof-proof and must never leak the bot token."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("setup_telegram", ROOT / "scripts" / "setup_telegram.py")
st = importlib.util.module_from_spec(spec)
sys.modules["setup_telegram"] = st
spec.loader.exec_module(st)

TOKEN = "123456789:AAFAKEFAKEFAKEFAKEFAKEFAKEFAKEFAKE_xyz"


def msg(uid, text, *, chat="private", sender=7, is_bot=False):
    return {"update_id": uid, "message": {"text": text, "chat": {"type": chat},
                                          "from": {"id": sender, "first_name": "Sender", "username": "u", "is_bot": is_bot}}}


class FakeTelegram:
    """Scripted getUpdates: the first call (drain) returns old stuff, later calls return queued batches."""

    def __init__(self, drain, batches):
        self.drain, self.batches, self.calls = drain, list(batches), []

    def __call__(self, method, **params):
        self.calls.append((method, params))
        assert method == "getUpdates"
        if params.get("timeout") == 0 and len(self.calls) == 1:
            return self.drain
        return self.batches.pop(0) if self.batches else []


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


def test_only_the_message_with_the_code_makes_an_owner():
    code = "9F3A1C"
    tg = FakeTelegram(
        drain=[msg(1, code, sender=666)],                                    # old message with the right text: ignored
        batches=[[msg(5, "hello", sender=666), msg(6, "9f3a1c", sender=777, chat="group"),
                  msg(7, code, sender=888, is_bot=True), msg(8, " 9f3a1c ", sender=42)]],
    )
    got = st.find_owner(tg, code, wait_s=50, clock=Clock())
    assert got == {"id": 42, "first_name": "Sender", "username": "u"}


def test_a_stranger_guessing_wrong_never_becomes_owner():
    tg = FakeTelegram(drain=[], batches=[[msg(2, "0000AA", sender=666)], [msg(3, "/start", sender=666)]])
    assert st.find_owner(tg, "9F3A1C", wait_s=10, clock=Clock()) is None


def test_codes_are_unpredictable():
    codes = {st.new_code() for _ in range(200)}
    assert len(codes) > 190 and all(len(c) == 6 for c in codes)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(st.time, "sleep", lambda s: None)


def test_network_errors_never_contain_the_token(monkeypatch):
    def boom(url, **kw):
        raise requests.ConnectionError(f"HTTPSConnectionPool: failed for url: {url}")

    monkeypatch.setattr(st.requests, "get", boom)
    with pytest.raises(st.SetupError) as e:
        st.api_call(TOKEN, "getMe")
    assert TOKEN not in str(e.value) and "AAFAKE" not in str(e.value)


def test_telegram_refusal_message_has_no_token(monkeypatch):
    class R:
        status_code = 401
        headers = {"content-type": "application/json"}
        content = b"{}"

        def json(self):
            return {"ok": False, "description": "Unauthorized"}

    monkeypatch.setattr(st.requests, "get", lambda url, **kw: R())
    with pytest.raises(st.SetupError, match="Unauthorized") as e:
        st.api_call(TOKEN, "getMe")
    assert TOKEN not in str(e.value)


def test_write_owner_id_edits_only_that_line(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("# note\nowner_telegram_id: 0            # comment\nguard: {a: 1}\n", encoding="utf-8")
    st.write_owner_id(p, 123456789)
    out = p.read_text(encoding="utf-8")
    assert "owner_telegram_id: 123456789" in out and "guard: {a: 1}" in out and "# note" in out
    p.write_text("no id here\n", encoding="utf-8")
    with pytest.raises(st.SetupError):
        st.write_owner_id(p, 5)


def test_the_script_never_prints_or_stores_the_token_anywhere():
    src = (ROOT / "scripts" / "setup_telegram.py").read_text(encoding="utf-8")
    assert "print(token" not in src and "print(f\"{token" not in src
    assert "set_secret(" not in src                        # it only reads the token


class Reply:
    def __init__(self, status=200, body=None, ctype="application/json", raw=b""):
        self.status_code, self._body, self.headers, self.content = status, body, {"content-type": ctype}, raw

    def json(self):
        if self._body is None:
            raise ValueError("not json")
        return self._body


def test_a_transient_unreadable_reply_is_retried_then_succeeds(monkeypatch):
    replies = [Reply(502, None, "text/html", b"<html>bad gateway</html>"), Reply(200, None, "text/html", b""),
               Reply(200, {"ok": True, "result": [1, 2]})]
    monkeypatch.setattr(st.requests, "get", lambda url, **kw: replies.pop(0))
    assert st.api_call(TOKEN, "getUpdates") == [1, 2] and replies == []


def test_persistent_failure_reports_status_not_token(monkeypatch):
    monkeypatch.setattr(st.requests, "get", lambda url, **kw: Reply(502, None, "text/html", b"x" * 40))
    with pytest.raises(st.SetupError) as e:
        st.api_call(TOKEN, "getUpdates", retries=3)
    msg = str(e.value)
    assert "HTTP 502" in msg and "text/html" in msg and "3 tries" in msg
    assert TOKEN not in msg and "AAFAKE" not in msg


def test_rate_limit_is_retried_and_a_real_refusal_is_not(monkeypatch):
    calls = []
    seq = [Reply(429, {"ok": False, "parameters": {"retry_after": 1}}), Reply(200, {"ok": True, "result": "fine"})]
    monkeypatch.setattr(st.requests, "get", lambda url, **kw: (calls.append(1), seq.pop(0))[1])
    assert st.api_call(TOKEN, "getMe") == "fine" and len(calls) == 2
    calls.clear()
    monkeypatch.setattr(st.requests, "get", lambda url, **kw: (calls.append(1), Reply(401, {"ok": False, "description": "Unauthorized"}))[1])
    with pytest.raises(st.SetupError, match="Unauthorized"):
        st.api_call(TOKEN, "getMe")
    assert len(calls) == 1                                    # a wrong token is final, not retried


def test_telegram_long_poll_timeout_never_becomes_a_zero_http_timeout(monkeypatch):
    """Regression: `timeout=0` (Telegram's long-poll wait) was passed to requests as the HTTP timeout,
    urllib3 raised ValueError, and the script reported it as 'unreadable answer'."""
    seen = []

    def fake_get(url, params=None, timeout=None, **kw):
        seen.append((dict(params), timeout))
        if timeout is not None and timeout <= 0:
            raise ValueError("Attempted to set connect timeout to 0")
        return Reply(200, {"ok": True, "result": []})

    monkeypatch.setattr(st.requests, "get", fake_get)
    for poll in (0, 5, 20):
        assert st.api_call(TOKEN, "getUpdates", timeout=poll) == []
    assert [p["timeout"] for p, _ in seen] == [0, 5, 20]          # Telegram still receives its own parameter
    assert all(t >= 20 and t >= p["timeout"] + 10 for p, t in seen)  # the HTTP wait always outlasts the long poll
    st.api_call(TOKEN, "getMe")
    assert seen[-1][1] > 0
