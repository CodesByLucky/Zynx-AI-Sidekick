"""Interactive, run by the user in their own terminal. Prompts are hidden (getpass).

    .venv\\Scripts\\python scripts\\set_secrets.py

Stores the Groq key and Telegram bot token in Windows Credential Manager and, optionally, writes your
numeric Telegram ID into config.yaml. Values are never echoed or logged. Because a hidden prompt shows
nothing when you paste, each value is checked and a safe fingerprint is shown (prefix and length), and a
value that does not look right is refused. Press Enter at a prompt to keep the existing value.

Tip: start this script FIRST, and only when the prompt is waiting copy the key from the website, then paste.
"""
from __future__ import annotations

import getpass
import re
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CONFIG_PATH  # noqa: E402
from secrets_store import has_secret, get_secret, set_secret  # noqa: E402

GROQ_RE = re.compile(r"gsk_[A-Za-z0-9]{20,}")
TELEGRAM_RE = re.compile(r"\d{6,12}:[A-Za-z0-9_-]{30,}")


def clean(value: str) -> str:
    """Trim whitespace and one pair of surrounding quotes (a common copy-paste artefact)."""
    v = value.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'`":
        v = v[1:-1].strip()
    return v


def problem_with(name: str, value: str) -> Optional[str]:
    """None if the value looks right for this secret, else a plain-English reason."""
    if not value:
        return "nothing was pasted"
    looks_like_command = any(ch in value for ch in ("\\", " ")) or value.endswith(".py") or value.startswith(".")
    if looks_like_command:
        return ("that is a command or a path, not a key. Your clipboard still held the command you ran; "
                "copy the key from the website after this prompt appears")
    if name == "groq":
        if GROQ_RE.fullmatch(value):
            return None
        if TELEGRAM_RE.fullmatch(value):
            return "that is a Telegram bot token, not a Groq key. Groq keys start with gsk_ (console.groq.com)"
        if value.startswith("xai-"):
            return "that is an xAI Grok key. This project uses Groq (console.groq.com); its keys start with gsk_"
        return "that does not look like a Groq key (they start with gsk_ and are about 56 characters)"
    if name == "telegram_token":
        if TELEGRAM_RE.fullmatch(value):
            return None
        if GROQ_RE.fullmatch(value):
            return "that is a Groq key, not a Telegram bot token. Bot tokens look like 123456789:ABC... (from @BotFather)"
        return "that does not look like a Telegram bot token (digits, a colon, then letters and digits)"
    return None


def fingerprint(name: str, value: str) -> str:
    """Safe to print: the public part of the value and its length, never the secret part."""
    if name == "groq":
        return f"starts with gsk_..., {len(value)} characters"
    return f"bot id {value.split(':', 1)[0]}, {len(value)} characters"


def stored_state(name: str) -> str:
    if not has_secret(name):
        return "not set"
    try:
        return "set" if problem_with(name, get_secret(name)) is None else "set but INVALID, enter a new one"
    except Exception:
        return "set but unreadable, enter a new one"


def ask_secret(name: str, label: str) -> None:
    value = clean(getpass.getpass(f"{label} ({stored_state(name)}; Enter to skip): "))
    if not value:
        return
    reason = problem_with(name, value)
    if reason:
        print(f"  NOT stored: {reason}.")
        return
    set_secret(name, value)
    print(f"  stored {name}: {fingerprint(name, value)}")


def main() -> None:
    ask_secret("groq", "Groq API key")
    ask_secret("telegram_token", "Telegram bot token")
    owner = input("Your numeric Telegram user ID (Enter to skip; scripts\\setup_telegram.py can find it for you): ").strip()
    if owner:
        if not owner.isdigit():
            print("  not a number, skipped")
        else:
            text = CONFIG_PATH.read_text(encoding="utf-8")
            text = re.sub(r"^owner_telegram_id:\s*\d+", f"owner_telegram_id: {owner}", text, flags=re.M)
            CONFIG_PATH.write_text(text, encoding="utf-8")
            print("  wrote owner_telegram_id to config.yaml")


if __name__ == "__main__":
    main()
