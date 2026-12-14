"""scripts/set_secrets.py must refuse the mistakes real users make at a hidden prompt."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("set_secrets", ROOT / "scripts" / "set_secrets.py")
ss = importlib.util.module_from_spec(spec)
sys.modules["set_secrets"] = ss
spec.loader.exec_module(ss)

GROQ = "gsk_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0U1v2W3x4"
TELEGRAM = "123456789:AAH_FakeFakeFakeFakeFakeFakeFakeFake-1"


@pytest.mark.parametrize("pasted", [
    r".\.venv\Scripts\python scripts\set_secrets.py",       # the real incident: clipboard held the command
    r"scripts\set_secrets.py", "python main.py", ".\\x", "two words",
])
def test_a_pasted_command_is_never_stored_as_a_secret(pasted):
    for name in ("groq", "telegram_token"):
        assert "command or a path" in ss.problem_with(name, ss.clean(pasted))


def test_swapped_and_wrong_service_keys_are_named():
    assert "Telegram bot token" in ss.problem_with("groq", TELEGRAM)
    assert "Groq key" in ss.problem_with("telegram_token", GROQ)
    assert "xAI" in ss.problem_with("groq", "xai-" + "a" * 60)
    assert ss.problem_with("groq", "") and ss.problem_with("telegram_token", "short")


def test_real_looking_values_pass():
    assert ss.problem_with("groq", GROQ) is None
    assert ss.problem_with("telegram_token", TELEGRAM) is None


def test_clean_strips_whitespace_and_one_pair_of_quotes():
    assert ss.clean(f'  "{GROQ}"  ') == GROQ
    assert ss.clean(f"'{TELEGRAM}'") == TELEGRAM
    assert ss.clean(f"x{GROQ}x") == f"x{GROQ}x"                      # not a matching pair around the value


def test_fingerprints_do_not_reveal_the_secret_part():
    fp = ss.fingerprint("groq", GROQ)
    assert GROQ[4:] not in fp and "gsk_" in fp and str(len(GROQ)) in fp
    fp2 = ss.fingerprint("telegram_token", TELEGRAM)
    assert TELEGRAM.split(":")[1] not in fp2 and "123456789" in fp2


def test_ask_secret_refuses_bad_input_and_stores_good_input(monkeypatch, capsys):
    stored = {}
    monkeypatch.setattr(ss, "set_secret", lambda n, v: stored.__setitem__(n, v))
    monkeypatch.setattr(ss, "stored_state", lambda n: "not set")
    for typed, expect_stored in ((r".\.venv\Scripts\python scripts\set_secrets.py", False), ("", False),
                                 (f'"{GROQ}"', True)):
        stored.clear()
        monkeypatch.setattr(ss.getpass, "getpass", lambda prompt, t=typed: t)
        ss.ask_secret("groq", "Groq API key")
        assert bool(stored) is expect_stored
    out = capsys.readouterr().out
    assert GROQ not in out and "NOT stored" in out and "stored groq" in out
