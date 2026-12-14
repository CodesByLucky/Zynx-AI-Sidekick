"""Contacts and WhatsApp (tools/contacts.py).

``webbrowser.open`` is always replaced (test_tools_common's no_real_os makes the real one raise), contacts.json
lives under tmp_path, and a socket guard proves nothing here touches the network.
"""
from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from light_common import ctx, phone_ctx, probe  # noqa: E402
from test_tools_common import no_real_os, tree  # noqa: E402,F401  (fixtures)

import tools  # noqa: E402
import tools.contacts as contacts  # noqa: E402

tools.load_all()


def call(_tool: str, **kw):
    return tools.get(_tool).fn(**kw)


@pytest.fixture(autouse=True)
def offline_and_recorded(tree, monkeypatch):
    """No network at all (loopback stays open: asyncio's own wake-up socket needs it), and webbrowser.open records."""
    real_connect, real_create = socket.socket.connect, socket.create_connection

    def is_local(address) -> bool:
        return isinstance(address, tuple) and address and address[0] in ("127.0.0.1", "::1", "localhost")

    def no_net(self, address, *a, **k):
        if is_local(address):
            return real_connect(self, address, *a, **k)
        raise OSError("network is off (contacts test)")

    def no_net_create(address, *a, **k):
        if is_local(address):
            return real_create(address, *a, **k)
        raise OSError("network is off (contacts test)")

    monkeypatch.setattr(socket.socket, "connect", no_net)
    monkeypatch.setattr(socket, "create_connection", no_net_create)
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", lambda url, *a, **k: opened.append(url) or True)
    return opened


@pytest.fixture
def opened(offline_and_recorded):
    return offline_and_recorded


def seed(*pairs):
    for n, num in pairs:
        assert call("add_contact", name=n, number=num).ok


# ------------------------------------------------------------------ flags

def test_flags_and_tiers():
    for n in ("add_contact", "list_contacts", "whatsapp_message"):
        s = tools.get(n)
        assert s.group == "contacts" and s.private is True and s.path_args == (), n
    assert tools.get("add_contact").tier.value == "safe" and tools.get("list_contacts").tier.value == "safe"
    assert tools.get("add_contact").outbound is True                 # tainted task => approval before planting a number
    w = tools.get("whatsapp_message")
    assert w.tier.value == "confirm" and w.outbound is True
    assert w.data_revealing is False                                 # must not eat the files_to_phone_per_hour budget
    assert [p for p in w.schema["function"]["parameters"]["properties"]] == ["name", "message"]


# ------------------------------------------------------------------ add_contact validation and storage

@pytest.mark.parametrize("raw,stored", [
    ("+91 98765-43210", "+919876543210"), ("+14155552671", "+14155552671"), ("(555) 123-4567", "+5551234567"),
    ("0091 9876543210", "+919876543210"), ("98765 43210", "+9876543210"), ("+44 (0)20 7946 0958", "+4402079460958"),
    ("  +91.98765.43210  ", "+919876543210"), ("12345678", "+12345678"), ("+123456789012345", "+123456789012345"),
])
def test_numbers_are_cleaned_to_plus_digits(raw, stored):
    assert contacts.clean_number(raw) == stored


@pytest.mark.parametrize("raw", ["", "+", "abc", "1234567", "+1234567890123456", "98765 abc 43", "++919876543210",
                                 "+91-98765-4321O", "9876543210; rm -rf", "٩٨٧٦٥٤٣٢١٠", "1.2e9999", "+91 98765 43210 ext 5"])
def test_bad_numbers_are_rejected_and_nothing_is_saved(raw, tree):
    r = call("add_contact", name="Rahul", number=raw)
    assert r.ok is False and "phone number" in r.cloud_view
    assert not (tree.data / "contacts.json").exists()


def test_a_name_is_required_and_cleaned(tree):
    assert call("add_contact", name="   ", number="+919876543210").ok is False
    assert call("add_contact", name="\x00\x07", number="+919876543210").ok is False
    assert call("add_contact", name="  Priya \t\n Sharma\x00 ", number="+919876543210").ok
    assert contacts.load() == [{"name": "Priya Sharma", "number": "+919876543210"}]
    call("add_contact", name="N" * 200, number="+919876543211")
    assert len(contacts.load()[-1]["name"]) == 60


def test_contacts_json_is_created_on_first_write_atomically_and_readable(tree):
    path = tree.data / "contacts.json"
    assert not path.exists() and call("list_contacts").ok
    assert not path.exists()                                       # reading never creates it
    r = call("add_contact", name="Rahul", number="+91 98765 43210")
    assert r.ok and path.exists() and list(tree.data.glob("contacts.json.tmp")) == []
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {"contacts": [{"name": "Rahul", "number": "+919876543210"}]}


def test_an_interrupted_write_never_loses_the_old_file(tree, monkeypatch):
    seed(("Rahul", "+919876543210"))
    before = (tree.data / "contacts.json").read_bytes()

    def boom(src, dst):
        raise OSError("disk went away")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(os, "replace", boom)
        with pytest.raises(OSError):
            call("add_contact", name="Asha", number="+919876543211")
    assert (tree.data / "contacts.json").read_bytes() == before


def test_same_name_updates_the_number_instead_of_duplicating(tree):
    seed(("Rahul", "+919876543210"))
    r = call("add_contact", name="rahul", number="+919999999999")
    assert r.ok and "Updated" in r.local_view and r.cloud_view == "Updated a contact (1 in total)."
    assert contacts.load() == [{"name": "rahul", "number": "+919999999999"}]


def test_no_country_code_is_stored_but_flagged_in_the_local_view(tree):
    r = call("add_contact", name="Local Guy", number="9876543210")
    assert r.ok and "+9876543210" in r.local_view and "country code" in r.local_view
    assert "country code" not in call("add_contact", name="Intl Guy", number="+919876543210").local_view


def test_the_contact_list_has_a_size_limit(tree, monkeypatch):
    monkeypatch.setattr(contacts, "MAX_CONTACTS", 2)
    seed(("A One", "+919876543210"), ("B Two", "+919876543211"))
    assert call("add_contact", name="C Three", number="+919876543212").ok is False
    assert call("add_contact", name="A One", number="+919876543299").ok                 # updating is still fine


def test_a_corrupt_or_odd_contacts_file_reads_as_empty_not_a_crash(tree):
    p = tree.data / "contacts.json"
    p.write_text("{not json", encoding="utf-8")
    assert contacts.load() == [] and call("list_contacts").ok
    p.write_text(json.dumps({"contacts": [{"name": "Ok", "number": "+919876543210"}, {"name": 5}, "junk", None]}), encoding="utf-8")
    assert contacts.load() == [{"name": "Ok", "number": "+919876543210"}]
    p.write_text(json.dumps([{"name": "Old Style", "number": "+919876543210"}]), encoding="utf-8")        # a bare list also works
    assert contacts.load()[0]["name"] == "Old Style"
    assert call("add_contact", name="New", number="+919876543211").ok and len(contacts.load()) == 2


# ------------------------------------------------------------------ list_contacts: the privacy split

def test_list_contacts_cloud_view_is_a_count_local_view_has_the_data(tree):
    assert call("list_contacts").cloud_view == "0 contacts."
    seed(("Rahul Sharma", "+919876543210"), ("Asha", "+14155552671"))
    r = call("list_contacts")
    assert r.cloud_view == "2 contacts."
    assert "Rahul" not in r.cloud_view and "98765" not in r.cloud_view
    assert r.local_view == "Asha: +14155552671\nRahul Sharma: +919876543210"
    assert call("list_contacts").for_backend(cloud=True) == "2 contacts."


def test_add_contact_cloud_view_has_no_name_or_number(tree):
    r = call("add_contact", name="Rahul Sharma", number="+919876543210")
    assert r.cloud_view == "Saved a contact (1 in total)."
    assert "Rahul" not in r.cloud_view and "9876" not in r.cloud_view
    assert "Rahul Sharma" in r.local_view and "+919876543210" in r.local_view


# ------------------------------------------------------------------ fuzzy lookup

BOOK = [{"name": "Rahul Sharma", "number": "+911"}, {"name": "Rahul Verma", "number": "+912"},
        {"name": "Priya Nair", "number": "+913"}, {"name": "Dr. Anil Kapoor", "number": "+914"},
        {"name": "Mom", "number": "+915"}, {"name": "Asha", "number": "+916"}]


def names(found):
    return sorted(c["name"] for c in found)


@pytest.mark.parametrize("query,expected", [
    ("Priya Nair", "Priya Nair"), ("PRIYA NAIR", "Priya Nair"), ("  priya   nair ", "Priya Nair"),      # exact, any case
    ("priya", "Priya Nair"), ("nair", "Priya Nair"),                                                   # one whole name
    ("pri", "Priya Nair"), ("kapoor", "Dr. Anil Kapoor"), ("anil", "Dr. Anil Kapoor"),
    ("mom", "Mom"), ("Asha", "Asha"), ("ash", "Asha"),                                                 # prefix
    ("apoo", "Dr. Anil Kapoor"),                                                                       # substring, 3+ letters
    ("priyaa", "Priya Nair"), ("kapor", "Dr. Anil Kapoor"), ("annil", "Dr. Anil Kapoor"),              # close spelling
])
def test_unique_matches_are_found(query, expected):
    c, cands = contacts.find_contact(query, BOOK)
    assert c is not None and c["name"] == expected and cands == []


@pytest.mark.parametrize("query", ["rahul", "sharma verma", "ra", "r"])
def test_ambiguous_or_too_short_queries_are_never_guessed(query):
    c, cands = contacts.find_contact(query, BOOK)
    assert c is None
    if query == "rahul":
        assert names(cands) == ["Rahul Sharma", "Rahul Verma"]


def test_exact_name_wins_over_longer_names_that_contain_it():
    book = BOOK + [{"name": "Rahul", "number": "+917"}]
    c, _ = contacts.find_contact("rahul", book)
    assert c["number"] == "+917"
    book = BOOK + [{"name": "rahul", "number": "+918"}, {"name": "RAHUL", "number": "+919"}]       # two exact twins: still no guess
    c, cands = contacts.find_contact("Rahul", book)
    assert c is None and len(cands) == 2


@pytest.mark.parametrize("query", ["", "   ", "zzzzzz", "bob", "completely unrelated name"])
def test_no_match(query):
    assert contacts.find_contact(query, BOOK) == (None, [])
    assert contacts.find_contact("anything", []) == (None, [])


# ------------------------------------------------------------------ the link

def test_wa_me_url_quotes_the_message_and_uses_digits_only():
    url = contacts.whatsapp_url("+91 98765-43210", "running late")
    assert url == "https://wa.me/919876543210?text=running%20late"
    nasty = "Hello & welcome? 100% sure #1\nnew line é नमस्ते a+b=c"
    url = contacts.whatsapp_url("+14155552671", nasty)
    assert url.startswith("https://wa.me/14155552671?text=") and " " not in url and "\n" not in url
    assert "%26" in url and "%3F" in url and "%25" in url and "%23" in url and "%0A" in url and "%2B" in url and "%3D" in url
    parts = urlsplit(url)
    assert parts.netloc == "wa.me" and parts.path == "/14155552671" and parts.fragment == ""
    assert parse_qs(parts.query)["text"] == [nasty]                # it decodes back to exactly what was typed


def test_an_injected_url_in_the_message_stays_inside_the_text_parameter():
    url = contacts.whatsapp_url("+14155552671", "hi&phone=999&text=other#frag https://evil.example")
    parts = urlsplit(url)
    assert list(parse_qs(parts.query)) == ["text"] and parts.fragment == "" and parts.netloc == "wa.me"


# ------------------------------------------------------------------ whatsapp_message

def test_opens_the_prefilled_chat_and_never_sends(tree, opened):
    seed(("Rahul Sharma", "+91 98765 43210"), ("Priya", "+14155552671"))
    r = call("whatsapp_message", name="rahul", message="running late")
    assert r.ok and opened == ["https://wa.me/919876543210?text=running%20late"]
    assert "Press Send" in r.cloud_view
    assert "Rahul" not in r.cloud_view and "98765" not in r.cloud_view and "running late" not in r.cloud_view
    assert "Rahul Sharma" in r.local_view and "+919876543210" in r.local_view


def test_the_user_always_presses_send_nothing_else_is_automated(tree, opened, monkeypatch):
    seed(("Rahul", "+919876543210"))
    import subprocess

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("whatsapp_message started a process"))
    monkeypatch.setattr(os, "startfile", lambda *a, **k: pytest.fail("whatsapp_message used startfile"), raising=False)
    monkeypatch.setattr(os, "system", lambda *a, **k: pytest.fail("whatsapp_message used os.system"))
    call("whatsapp_message", name="Rahul", message="hi")
    assert len(opened) == 1                                        # exactly one link, once, nothing more
    src = Path(contacts.__file__).read_text(encoding="utf-8")
    for banned in ("pyautogui", "keybd_event", "SendInput", "selenium", "playwright", "requests", "urlopen", "httpx", "socket", "subprocess"):
        assert banned not in src


def test_unknown_and_ambiguous_names_are_refused_without_opening_anything(tree, opened):
    seed(("Rahul Sharma", "+919876543210"), ("Rahul Verma", "+919876543211"))
    r = call("whatsapp_message", name="rahul", message="hi")
    assert r.ok is False and "More than one" in r.cloud_view and opened == []
    assert "Rahul Sharma" in r.local_view and "Rahul Verma" in r.local_view and "Rahul" not in r.cloud_view
    r = call("whatsapp_message", name="Bob", message="hi")
    assert r.ok is False and "don't have a contact" in r.cloud_view and opened == []
    assert call("whatsapp_message", name="Rahul Sharma", message="hi").ok and len(opened) == 1


def test_bad_messages_are_refused(tree, opened):
    seed(("Rahul", "+919876543210"))
    assert call("whatsapp_message", name="Rahul", message="").ok is False
    assert call("whatsapp_message", name="Rahul", message=" \x00\x07 ").ok is False
    assert call("whatsapp_message", name="Rahul", message="x" * 1001).ok is False
    assert opened == []
    assert call("whatsapp_message", name="Rahul", message="x" * 1000).ok and len(opened) == 1


def test_control_characters_are_removed_but_new_lines_survive(tree, opened):
    seed(("Rahul", "+919876543210"))
    call("whatsapp_message", name="Rahul", message="line one\x00\x07\r\nline two")
    assert parse_qs(urlsplit(opened[0]).query)["text"] == ["line one\nline two"]


def test_a_browser_that_will_not_open_is_reported(tree, monkeypatch):
    seed(("Rahul", "+919876543210"))
    monkeypatch.setattr("webbrowser.open", lambda *a, **k: False)
    assert call("whatsapp_message", name="Rahul", message="hi").ok is False

    def boom(*a, **k):
        raise RuntimeError("no browser")

    monkeypatch.setattr("webbrowser.open", boom)
    assert call("whatsapp_message", name="Rahul", message="hi").ok is False


# ------------------------------------------------------------------ through the real safety gate

async def test_gate_whatsapp_is_confirm_and_shows_the_raw_name_and_message(tree, opened):
    seed(("Rahul Sharma", "+919876543210"))
    res, card = await probe("whatsapp_message", {"name": "rahul", "message": "running late"}, ctx("voice"), approve=False)
    assert card is not None and card["tool"] == "whatsapp_message"
    assert card["summary"] == 'whatsapp_message(name="rahul", message="running late")'
    assert res.decision == "denied" and opened == []               # not approved: nothing opened

    res, card = await probe("whatsapp_message", {"name": "rahul", "message": "running late"}, ctx("voice"), approve=True)
    assert card is not None and res.ok and opened == ["https://wa.me/919876543210?text=running%20late"]


async def test_gate_whatsapp_from_the_phone_and_when_tainted_still_asks(tree, opened):
    seed(("Rahul", "+919876543210"))
    res, card = await probe("whatsapp_message", {"name": "Rahul", "message": "hi"}, phone_ctx(), approve=False, via="phone", sender=4242)
    assert card is not None and card["source"] == "telegram" and res.decision == "denied" and opened == []
    res, card = await probe("whatsapp_message", {"name": "Rahul", "message": "hi"}, ctx("chat", tainted=True), approve=False)
    assert card is not None and res.decision == "denied" and opened == []


async def test_gate_a_hidden_unicode_name_or_message_is_shown_escaped_in_the_approval(tree, opened):
    seed(("Rahul", "+919876543210"))
    res, card = await probe("whatsapp_message", {"name": "Rahul", "message": "pay now\u202e txt.exe"}, ctx("voice"), approve=False)
    assert card is not None and "\u202e" not in card["summary"] and "\\u202e" in card["summary"]


async def test_gate_contacts_tools_safe_and_cloud_never_sees_the_numbers(tree):
    res, card = await probe("add_contact", {"name": "Asha", "number": "+14155552671"}, ctx("voice"))
    assert card is None and res.ok and "Asha" not in res.cloud_view and "4155" not in res.cloud_view
    res, card = await probe("list_contacts", {}, ctx("voice"))
    assert card is None and res.cloud_view == "1 contact." and "Asha: +14155552671" in res.local_view
    # listing from the phone reveals data, so it needs approval there
    res, card = await probe("list_contacts", {}, phone_ctx(), approve=False, via="phone", sender=4242)
    assert card is not None and res.decision == "denied"
    res, card = await probe("add_contact", {"name": "X", "number": "nope"}, ctx("voice"))
    assert card is None and res.ok is False
    res, card = await probe("add_contact", {"name": "X", "number": "+14155552671", "email": "a@b.c"}, ctx("voice"))
    assert res.decision == "refused"
