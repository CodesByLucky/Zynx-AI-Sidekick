"""Contacts and WhatsApp. Light helper (PDF p.14: "message Rahul on WhatsApp: running late").

Contacts are a small JSON file, ``data/contacts.json`` (written atomically). ``whatsapp_message`` only
OPENS a pre-filled chat (``https://wa.me/<number>?text=...``) in the browser or the WhatsApp app: you
press Send yourself. Nothing is ever sent automatically and WhatsApp is never automated (PDF p.15:
a ban on a personal number costs far more than a button press). It is a Confirm-tier action and the
approval card shows the raw name and message.

The names and numbers are private: a cloud model only sees counts.
"""
from __future__ import annotations

import difflib
import json
import logging
import os
import re
import threading
import webbrowser
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import config
from tools import Tier, ToolResult, tool

log = logging.getLogger("zynx.tools.contacts")

MAX_CONTACTS = 500
MAX_NAME = 60
MAX_MESSAGE = 1000                           # keeps the wa.me link comfortably short
MIN_DIGITS, MAX_DIGITS = 8, 15               # E.164 allows up to 15 digits
_lock = threading.Lock()


def contacts_path() -> Path:
    return Path(config.DATA_DIR) / "contacts.json"


# ------------------------------------------------------------------ storage

def load() -> list[dict]:
    try:
        raw = json.loads(contacts_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        log.warning("contacts.json is unreadable; treating it as empty", exc_info=True)
        return []
    items = raw.get("contacts") if isinstance(raw, dict) else raw
    out = []
    for c in items if isinstance(items, list) else []:
        if isinstance(c, dict) and isinstance(c.get("name"), str) and isinstance(c.get("number"), str):
            out.append({"name": c["name"], "number": c["number"]})
    return out


def _save(contacts: list[dict]) -> None:
    """Write to a temp file in the same folder, then swap it in (an interrupted write never loses the old file)."""
    p = contacts_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps({"contacts": contacts}, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


# ------------------------------------------------------------------ validation and matching

def clean_name(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f]", " ", name or "")).strip()[:MAX_NAME]


def clean_number(number: str) -> Optional[str]:
    """``+<digits>`` (8-15 digits) from '+91 98765-43210' style input, or None when it is not a phone number."""
    s = (number or "").strip()
    plus = s.startswith("+")
    body = re.sub(r"[\s().\-]", "", s[1:] if plus else s)
    if not plus and body.startswith("00") and body[2:].isdigit():
        body = body[2:]                                  # 0091... is the international prefix, same as +91...
    if not body.isascii() or not body.isdigit() or not MIN_DIGITS <= len(body) <= MAX_DIGITS:
        return None
    return "+" + body


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.casefold()).strip()


def find_contact(query: str, contacts: Optional[list[dict]] = None) -> tuple[Optional[dict], list[dict]]:
    """(the one match, []) or (None, candidates). Case-insensitive; exact name, then whole word / prefix /
    substring, then a close spelling. A tie is never guessed: it returns the candidates."""
    items = load() if contacts is None else contacts
    q = _norm(query)
    if not q:
        return None, []
    exact = [c for c in items if _norm(c["name"]) == q]
    if len(exact) == 1:
        return exact[0], []
    if len(exact) > 1:
        return None, exact
    for min_len, hit in (
        (1, lambda n: q in n.split()),                   # a whole first/last name
        (2, lambda n: n.startswith(q)),
        (3, lambda n: q in n),
    ):
        if len(q) < min_len:
            continue
        found = [c for c in items if hit(_norm(c["name"]))]
        if len(found) == 1:
            return found[0], []
        if len(found) > 1:
            return None, found
    names = {_norm(c["name"]): c for c in items}
    pool = list(names) + [w for n in names for w in n.split()]
    close = {w for w in difflib.get_close_matches(q, pool, n=3, cutoff=0.75)}
    found = [c for n, c in names.items() if n in close or any(w in close for w in n.split())]
    if len(found) == 1:
        return found[0], []
    return None, found


def whatsapp_url(number: str, message: str) -> str:
    digits = re.sub(r"\D", "", number)
    return f"https://wa.me/{digits}?text={quote(message, safe='')}"


# ------------------------------------------------------------------ tools

# outbound: the saved number decides where a later WhatsApp message goes, so a tainted task (one that read a
# web page or a document) needs approval before it can plant or change a number behind a trusted name.
@tool("add_contact", tier=Tier.SAFE, group="contacts", private=True, outbound=True, mutates_data=True,
      params={"name": "Contact name", "number": "Phone number with country code, e.g. +91 98765 43210"})
def add_contact(name: str, number: str) -> ToolResult:
    """Save a contact (name and phone number) for WhatsApp messages."""
    nm = clean_name(name)
    if not nm:
        return ToolResult(False, "What is the contact's name?")
    num = clean_number(number)
    if num is None:
        return ToolResult(False, "That doesn't look like a phone number. Use digits with the country code, "
                                 f"like +91 98765 43210 ({MIN_DIGITS} to {MAX_DIGITS} digits).")
    with _lock:
        items = load()
        for c in items:
            if _norm(c["name"]) == _norm(nm):
                c["name"], c["number"] = nm, num
                verb = "Updated"
                break
        else:
            if len(items) >= MAX_CONTACTS:
                return ToolResult(False, f"The contact list is full ({MAX_CONTACTS}).")
            items.append({"name": nm, "number": num})
            verb = "Saved"
        _save(items)
    hint = "" if str(number).strip().startswith("+") else " (no country code was given; WhatsApp needs one, e.g. +91)"
    return ToolResult(True, f"{verb} a contact ({len(items)} in total).", local_view=f"{verb} {nm}: {num}{hint}")


@tool("list_contacts", tier=Tier.SAFE, group="contacts", private=True, data_revealing=True)
def list_contacts() -> ToolResult:
    """List the saved contacts."""
    items = load()
    if not items:
        return ToolResult(True, "0 contacts.", local_view="You have no contacts yet.")
    n = len(items)
    return ToolResult(True, f"{n} contact{'s' if n != 1 else ''}.",
                      local_view="\n".join(f"{c['name']}: {c['number']}" for c in sorted(items, key=lambda c: _norm(c["name"]))))


# Not data_revealing: it is Confirm-tier anyway, and outbound+data_revealing would count every chat
# against the files_to_phone_per_hour limit (that limit is for files and screenshots sent to the phone).
@tool("whatsapp_message", tier=Tier.CONFIRM, group="contacts", private=True, outbound=True,
      params={"name": "Contact name", "message": "The message text to pre-fill"})
def whatsapp_message(name: str, message: str) -> ToolResult:
    """Open a WhatsApp chat with a contact with the message typed in. You press Send yourself."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", (message or "").replace("\r\n", "\n")).strip()
    if not text:
        return ToolResult(False, "What should the message say?")
    if len(text) > MAX_MESSAGE:
        return ToolResult(False, f"That message is too long for a WhatsApp link ({MAX_MESSAGE} characters at most).")
    contact, candidates = find_contact(name)
    if contact is None:
        if candidates:
            names = ", ".join(sorted(c["name"] for c in candidates)[:8])
            return ToolResult(False, "More than one contact matches that name. Say which one.",
                              local_view=f"More than one contact matches \"{clean_name(name)}\": {names}.")
        return ToolResult(False, "I don't have a contact with that name. Add them first.",
                          local_view=f"No contact matches \"{clean_name(name)}\".")
    url = whatsapp_url(contact["number"], text)
    try:
        opened = webbrowser.open(url)
    except Exception:
        log.warning("could not open the WhatsApp link", exc_info=True)
        opened = False
    if not opened:
        return ToolResult(False, "I couldn't open WhatsApp.")
    return ToolResult(True, "Opened a WhatsApp chat with the message typed in. Press Send there yourself.",
                      local_view=f"Opened WhatsApp for {contact['name']} ({contact['number']}). Press Send yourself.")
