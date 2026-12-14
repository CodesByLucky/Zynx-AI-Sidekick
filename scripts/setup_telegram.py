"""Connect the Telegram bot to you. Run in YOUR terminal, after storing the bot token:

    .\\.venv\\Scripts\\python scripts\\set_secrets.py          (stores the token from @BotFather)
    .\\.venv\\Scripts\\python scripts\\setup_telegram.py

What it does, in order:
  1. Checks the stored token with Telegram (getMe) and prints the bot's @username.
  2. Prints a one-time code. You send that code to the bot from your phone. Only the message that
     contains the code counts, so a stranger who finds the bot first cannot become the owner.
  3. Shows who sent it and, if you agree, writes their numeric ID into config.yaml (owner_telegram_id).
  4. Sends you a confirmation message on the phone.

The token is never printed, and error messages never include the request URL (it contains the token).
"""
from __future__ import annotations

import re
import secrets
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests  # noqa: E402

from config import CONFIG_PATH  # noqa: E402
from secrets_store import MissingSecret, get_secret  # noqa: E402

API = "https://api.telegram.org/bot{token}/{method}"
WAIT_SECONDS = 180
TOKEN_SHAPE = re.compile(r"\d{6,12}:[A-Za-z0-9_-]{30,}")


class SetupError(Exception):
    """A user-facing failure. The message never contains the token or the request URL."""


def api_call(token: str, method: str, *, retries: int = 4, **params: Any) -> Any:
    """One Telegram Bot API call. Network blips, unreadable replies and 429s are retried a few times
    (home and mobile networks drop long-poll requests now and then); a real refusal is final.
    No message here ever contains the URL, because the URL contains the token.

    `params` go to Telegram untouched. In particular `timeout` is Telegram's long-poll wait for getUpdates
    (seconds), NOT the HTTP timeout: the HTTP timeout is derived from it so the two can never collide."""
    last = ""
    http_timeout = float(params.get("timeout") or 0) + 20
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(API.format(token=token, method=method), params=params, timeout=http_timeout)
        except requests.RequestException as e:
            last = f"network error ({type(e).__name__})"
        else:
            try:
                data = r.json()
            except ValueError:
                ctype = (r.headers.get("content-type") or "unknown").split(";")[0]
                last = f"unreadable reply (HTTP {r.status_code}, {ctype}, {len(r.content)} bytes)"
            else:
                if data.get("ok"):
                    return data["result"]
                if r.status_code == 429:
                    wait = int((data.get("parameters") or {}).get("retry_after", 2))
                    last = f"rate limited by Telegram (retry after {wait}s)"
                    time.sleep(min(max(wait, 1), 10))
                    continue
                raise SetupError(f"Telegram refused the request: {data.get('description', 'unknown error')}")
        if attempt < retries:
            time.sleep(1.5 * attempt)
    raise SetupError(f"no usable answer from Telegram after {retries} tries: {last}. "
                     "Check your internet, VPN or firewall, then run the script again")


def new_code() -> str:
    return secrets.token_hex(3).upper()                      # e.g. 9F3A1C: unguessable in the time window


def find_owner(call: Callable[..., Any], code: str, *, wait_s: float = WAIT_SECONDS,
               clock: Callable[[], float] = time.monotonic) -> Optional[dict]:
    """Wait for a private message whose text is exactly the code. Returns {id, first_name, username} or None."""
    deadline = clock() + wait_s
    offset = 0
    # Skip anything that was sent before we started, so an old message can never match.
    for upd in call("getUpdates", timeout=0):
        offset = max(offset, upd["update_id"] + 1)
    while clock() < deadline:
        for upd in call("getUpdates", offset=offset, timeout=20):
            offset = max(offset, upd["update_id"] + 1)
            msg = upd.get("message") or {}
            chat, sender = msg.get("chat") or {}, msg.get("from") or {}
            if chat.get("type") != "private" or sender.get("is_bot"):
                continue
            if (msg.get("text") or "").strip().upper() == code and isinstance(sender.get("id"), int):
                if offset:
                    call("getUpdates", offset=offset, timeout=0)    # acknowledge so nothing stale is replayed
                return {"id": sender["id"], "first_name": sender.get("first_name", ""),
                        "username": sender.get("username", "")}
    return None


def write_owner_id(path: Path, owner_id: int) -> None:
    text = path.read_text(encoding="utf-8")
    new, n = re.subn(r"^owner_telegram_id:\s*\d+", f"owner_telegram_id: {int(owner_id)}", text, count=1, flags=re.M)
    if n != 1:
        raise SetupError("config.yaml has no owner_telegram_id line to update.")
    path.write_text(new, encoding="utf-8")


def main() -> int:
    try:
        token = get_secret("telegram_token")
    except MissingSecret:
        print("No bot token is stored yet. Run scripts\\set_secrets.py first (token from @BotFather).")
        return 1
    if not TOKEN_SHAPE.fullmatch(token):
        print("The stored bot token does not look like a Telegram token (it should look like 123456789:ABC...).")
        print("Run scripts\\set_secrets.py again and paste the token from @BotFather at the prompt.")
        return 1

    def call(method: str, **params: Any) -> Any:
        return api_call(token, method, **params)

    try:
        me = call("getMe")
        print(f"Bot found: {me.get('first_name')} (@{me.get('username')})")
        code = new_code()
        print(f"\nOn your phone, open https://t.me/{me.get('username')} , press Start,")
        print(f"then send this exact message to the bot:   {code}")
        print(f"Waiting up to {WAIT_SECONDS // 60} minutes...")
        owner = find_owner(call, code)
        if owner is None:
            print("Timed out. Run the script again.")
            return 1
        who = f"{owner['first_name']} (@{owner['username']})" if owner["username"] else owner["first_name"]
        print(f"\nGot it. The code came from: {who}, numeric ID {owner['id']}")
        if input("Make this account the only one allowed to control Zynx? [y/N] ").strip().lower() != "y":
            print("Nothing was changed.")
            return 1
        write_owner_id(CONFIG_PATH, owner["id"])
        print("Saved owner_telegram_id to config.yaml.")
        call("sendMessage", chat_id=owner["id"],
             text="Zynx is connected. Only this account can control it. Start the app, then send /status.")
        print("Sent a confirmation message to your phone.")
    except SetupError as e:
        print(f"Setup stopped: {e}")
        return 1
    print("\nLast step in @BotFather (cannot be done from here): /mybots > your bot > Bot Settings >"
          "\n  Allow Groups? > Turn groups off.  Then start Zynx:  .\\.venv\\Scripts\\python main.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
