"""Connect Zynx to your Gmail. Run it in YOUR terminal; it opens Google's sign-in page in your browser.

    .\\.venv\\Scripts\\python scripts\\setup_gmail.py                 first setup, or sign in again
    .\\.venv\\Scripts\\python scripts\\setup_gmail.py --status        what is stored (never the values) + a read test
    .\\.venv\\Scripts\\python scripts\\setup_gmail.py --enable-send   also allow SENDING (a separate permission)
    .\\.venv\\Scripts\\python scripts\\setup_gmail.py --revoke        cancel Zynx's Gmail access at Google, forget it here

Two separate permissions, each with its own Google consent page and its own stored token:
  read  (gmail.readonly)  list, search and read mail. It can never send, change or delete anything.
  send  (gmail.send)      send mail, nothing else. Every single email still needs your Approve.

The OAuth client id and secret go into Windows Credential Manager as two fields (not the JSON file), and the
script offers to delete the downloaded file afterwards. No secret or token is ever printed.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gmail_client  # noqa: E402
from gmail_client import CLIENT_ID_RE, CLIENT_SECRET_RE, GmailError  # noqa: E402

MAX_JSON_BYTES = 64 * 1024
GOOGLE_AUTH_URIS = frozenset({"https://accounts.google.com/o/oauth2/auth", "https://accounts.google.com/o/oauth2/v2/auth"})
GOOGLE_TOKEN_URIS = frozenset({"https://oauth2.googleapis.com/token", "https://accounts.google.com/o/oauth2/token",
                               "https://www.googleapis.com/oauth2/v4/token"})
PERMISSIONS_PAGE = "https://myaccount.google.com/permissions"

GUIDE = """
Gmail for Zynx: free, about 10 minutes, once. Use a browser signed in to the Gmail account Zynx should read.

 1. Project:  https://console.cloud.google.com/  > project picker (top bar) > New project > name "Zynx" > Create.
    Make sure "Zynx" is the selected project in the top bar for the next steps.
 2. Gmail API:  https://console.cloud.google.com/apis/library/gmail.googleapis.com  > Enable.
 3. Consent screen:  Menu > APIs & Services > OAuth consent screen ("Google Auth Platform") > Get started.
    App name "Zynx", your Gmail as support email, Audience "External", your Gmail as contact > Create.
    Then Audience > Test users > Add users > your own Gmail address > Save.
    Data access / scopes: leave empty. This script asks for exactly two permissions itself, one at a time.
 4. Client:  Clients > Create client > Application type "Desktop app" > name "Zynx desktop" > Create >
    Download JSON. It lands in Downloads as client_secret_<...>.json. Keep that file private.
 5. IMPORTANT, the 7-day sign-out: while the app's publishing status is "Testing", Google expires Zynx's
    sign-in after 7 days and email stops working ("run setup again") until you rerun this script.
    To avoid it:  Audience > Publishing status > Publish app > Confirm   (status becomes "In production").
    For your own personal use you do NOT need Google's verification. When you sign in, Google shows
    "Google hasn't verified this app": that is expected because you are the developer. Click
    Advanced > "Go to Zynx (unsafe)" and continue.
    If you leave it in Testing, everything still works, but you must rerun this script every week.
"""

PRIVACY = """
How Zynx uses it:
  - Email text is summarised by the LOCAL model only. A cloud model (Groq) only ever sees counts like "3 unread emails".
  - Reading an email marks the task as untrusted: any later send, message or file change in it needs your Approve.
  - Every email Zynx sends shows you the raw recipients, subject and text first, and needs your Approve.
  - From the phone, even listing mail needs your Approve, and the answer travels through Telegram, which is not
    end-to-end encrypted.
  - Undo at any time:  .\\.venv\\Scripts\\python scripts\\setup_gmail.py --revoke   (or remove Zynx at
    https://myaccount.google.com/permissions).
"""


class SetupError(Exception):
    """A user-facing problem. The message never contains a secret."""


# ------------------------------------------------------------------ client JSON

def clean_path(text: str) -> Path:
    """A pasted path: trims spaces and the quotes Windows 'Copy as path' adds."""
    t = (text or "").strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1].strip()
    return Path(t).expanduser()


def find_client_json(folder: Path) -> Optional[Path]:
    """The newest client_secret*.json in a folder (Google's default download name), or None."""
    try:
        found = [p for p in folder.glob("client_secret*.json") if p.is_file()]
    except OSError:
        return None
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def load_client_json(path: Path) -> tuple[str, str]:
    """(client_id, client_secret) from a Desktop-app OAuth client file, or SetupError with a plain reason."""
    try:
        if not path.is_file():
            raise SetupError(f"There is no file at {path}.")
        if path.stat().st_size > MAX_JSON_BYTES:
            raise SetupError("That file is too big to be an OAuth client file.")
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except SetupError:
        raise
    except (OSError, UnicodeDecodeError, ValueError):
        raise SetupError("That file isn't a readable JSON file. Download it again: Clients > your Desktop "
                         "client > Download JSON.") from None
    if not isinstance(data, dict):
        raise SetupError("This doesn't look like an OAuth client file from Google Cloud.")
    if data.get("type") == "service_account":
        raise SetupError("That is a service-account key, not an OAuth client. Create a client of type 'Desktop app'.")
    if "installed" not in data:
        if "web" in data:
            raise SetupError("That client is a 'Web application'. Create a client of type 'Desktop app' instead "
                             "(Clients > Create client > Desktop app).")
        raise SetupError("This doesn't look like an OAuth client file from Google Cloud (expected a Desktop app client).")
    inst = data["installed"]
    if not isinstance(inst, dict):
        raise SetupError("This doesn't look like an OAuth client file from Google Cloud.")
    cid, csec = inst.get("client_id"), inst.get("client_secret")
    if not isinstance(cid, str) or not CLIENT_ID_RE.fullmatch(cid.strip()):
        raise SetupError("The client_id in that file doesn't look like a Google OAuth client id "
                         "(it should end in .apps.googleusercontent.com).")
    if not isinstance(csec, str) or not CLIENT_SECRET_RE.fullmatch(csec.strip()):
        raise SetupError("The client_secret in that file is missing or malformed. Download the JSON again.")
    for key, allowed in (("auth_uri", GOOGLE_AUTH_URIS), ("token_uri", GOOGLE_TOKEN_URIS)):
        v = inst.get(key)
        if v is not None and v not in allowed:
            raise SetupError(f"The file's {key} points somewhere other than Google, so I won't use it.")
    return cid.strip(), csec.strip()


# ------------------------------------------------------------------ prompts and status

def yes(prompt: str, default: bool = False) -> bool:
    ans = input(prompt).strip().lower()
    return default if not ans else ans in ("y", "yes")


def status_lines() -> list[str]:
    """What is stored, never the values."""
    st = gmail_client.status()
    word = {True: "stored", False: "not stored"}
    return ["Gmail for Zynx:",
            f"  OAuth client (id + secret): {word[st['client']]}",
            f"  Read permission:            {word[st['read']]}",
            f"  Send permission:            {word[st['send']]}"]


def read_test() -> str:
    try:
        n = gmail_client.unread_count()
    except GmailError as e:
        return f"Read test FAILED: {e}"
    return f"Read test OK: {n} unread email{'' if n == 1 else 's'} in the inbox."


def send_test() -> str:
    try:
        gmail_client.check_grant("send")
    except GmailError as e:
        return f"Send permission test FAILED: {e}"
    return "Send permission test OK (Google renewed it; nothing was sent)."


# ------------------------------------------------------------------ commands

def cmd_status() -> int:
    for line in status_lines():
        print(line)
    st = gmail_client.status()
    if not st["client"] or not st["read"]:
        print(f"\nNot set up yet. Run:  {gmail_client.SETUP}")
        return 1
    print(read_test())
    if st["send"]:
        print(send_test())
    else:
        print(f"Sending is off. To turn it on:  {gmail_client.SETUP} --enable-send")
    return 0


def _choose_client() -> Optional[Path]:
    """Store the OAuth client from a JSON file (or keep the stored one). Returns the file used, if any."""
    have = gmail_client.status()["client"]
    downloads = Path.home() / "Downloads"
    for _ in range(3):
        if have:
            raw = input("An OAuth client is already stored. Press Enter to keep it, or paste the path of a new "
                        "client JSON file: ")
        else:
            raw = input("Path of the client JSON file you downloaded (Enter = the newest client_secret*.json "
                        "in Downloads): ")
        if not raw.strip():
            if have:
                return None
            guess = find_client_json(downloads)
            if guess is None:
                print(f"  No client_secret*.json in {downloads}. Paste the full path instead.")
                continue
            if not yes(f"  Use {guess.name} from Downloads? [Y/n] ", default=True):
                continue
            path = guess
        else:
            path = clean_path(raw)
        try:
            cid, csec = load_client_json(path)
            gmail_client.save_client(cid, csec)
        except (SetupError, GmailError) as e:
            print(f"  Not stored: {e}")
            continue
        print("  Stored the client id and secret in Windows Credential Manager.")
        return path
    raise SetupError("No usable client file. Do steps 1-4 above, then run the script again.")


def _offer_delete(path: Optional[Path]) -> None:
    if path is None or not path.exists():
        return
    if yes(f"Delete the downloaded client file {path.name} now? Zynx keeps what it needs in Credential Manager. [Y/n] ",
           default=True):
        try:
            path.unlink()
            print("  Deleted it.")
        except OSError as e:
            print(f"  Couldn't delete it ({type(e).__name__}). Delete {path} yourself.")
    else:
        print("  Kept it. It holds your client secret: keep it private, or delete it later.")


def _authorize(grant: str) -> None:
    what = "READ your mail (read-only)" if grant == "read" else "SEND email (each one still needs your Approve)"
    print(f"\nAllow Zynx to {what}. Your browser opens Google's page now; sign in with the right Gmail account.")
    print("If Google says the app isn't verified: Advanced > Go to Zynx (unsafe). You are the developer.")
    gmail_client.authorize(grant)
    print(f"  Stored the {grant} permission in Windows Credential Manager.")


def cmd_setup() -> int:
    print(GUIDE)
    try:
        path = _choose_client()
        _authorize("read")
        print(read_test())
        if yes("\nAlso allow Zynx to SEND email? Every email still needs your Approve. "
               "(You can do this later with --enable-send.) [y/N] "):
            _authorize("send")
            print(send_test())
        else:
            print(f"Sending stays off. Turn it on later with:  {gmail_client.SETUP} --enable-send")
    except (SetupError, GmailError) as e:
        print(f"\nSetup stopped: {e}")
        return 1
    _offer_delete(path)
    print(PRIVACY)
    print("Reminder: if your Google Cloud app is still in 'Testing', this sign-in stops working after 7 days.\n"
          "Publish it (step 5 above) and you won't have to repeat this. Check any time with --status.")
    return 0


def cmd_enable_send() -> int:
    if not gmail_client.status()["client"]:
        print(f"Set up reading first:  {gmail_client.SETUP}")
        return 1
    try:
        _authorize("send")
    except GmailError as e:
        print(f"\nSending was not enabled: {e}")
        return 1
    print(send_test())
    return 0


def cmd_revoke() -> int:
    st = gmail_client.status()
    if not (st["read"] or st["send"] or st["client"]):
        print("Nothing is stored. Zynx has no Gmail access.")
        print(f"(To be sure, check {PERMISSIONS_PAGE})")
        return 0
    if not yes("This cancels Zynx's Gmail access at Google and deletes the stored sign-ins. Continue? [y/N] "):
        print("Nothing was changed.")
        return 1
    for grant in ("send", "read"):
        print(f"  {grant} permission: {gmail_client.revoke(grant)}; deleted here.")
    if st["client"] and yes("Also forget the OAuth client id and secret? [y/N] "):
        gmail_client.forget_client()
        print("  Forgot the client id and secret.")
    print(f"Done. To double-check, open {PERMISSIONS_PAGE} and make sure Zynx is no longer listed.")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Connect Zynx to Gmail (read, and optionally send).")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--status", action="store_true", help="show what is stored (never the values) and test reading")
    group.add_argument("--enable-send", action="store_true", help="add the separate permission to send email")
    group.add_argument("--revoke", action="store_true", help="revoke Zynx's Gmail access at Google and delete it here")
    args = ap.parse_args(argv)
    if args.status:
        return cmd_status()
    if args.enable_send:
        return cmd_enable_send()
    if args.revoke:
        return cmd_revoke()
    return cmd_setup()


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s: %(message)s")
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCancelled. Nothing more was changed.")
        raise SystemExit(1) from None
