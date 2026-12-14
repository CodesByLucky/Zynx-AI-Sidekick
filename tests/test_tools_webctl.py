"""Browser control (tools/webctl.py, weekend L3).

Three layers:
* pure policy pieces (URL / IP checks, click and fill refusals, the submit value match, snapshot parsing and
  rendering, file names, the Downloads folder, the agent profile) with plain data;
* the browser thread (lazy start, one job at a time, timeouts, idle close, shutdown) with a FAKE engine;
* a REAL headless Edge against local fixture pages served on 127.0.0.1 (the loopback block is lifted for
  exactly 127.0.0.1, only inside those tests). These include the plan's done criterion through the real
  ``safety.execute``: the bot fills a test form and waits for approval before submitting.
  They skip cleanly when no browser can start. No test ever opens a visible window (headless: true).
"""
from __future__ import annotations

import asyncio
import http.server
import ipaddress
import json
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from light_common import ctx  # noqa: E402
from test_tools_common import no_real_os, tree  # noqa: E402,F401  (fixtures)

import audit  # noqa: E402
import bus  # noqa: E402
import config  # noqa: E402
import safety  # noqa: E402
import tools  # noqa: E402
import tools.webctl as w  # noqa: E402

tools.load_all()
ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).resolve().parent / "fixtures" / "webctl"
_REAL_IP_BLOCKED = w.ip_blocked


# ================================================================== catalog

CATALOG = {
    #  name               tier       taints data_rev outbound mutates
    "browser_open":     ("safe",    True,  True,  True,  False),
    "browser_snapshot": ("safe",    True,  True,  False, False),
    "browser_click":    ("safe",    True,  True,  False, False),
    "browser_fill":     ("safe",    False, False, False, False),
    "browser_back":     ("safe",    True,  True,  False, False),
    "browser_submit":   ("confirm", False, False, True,  False),
    "browser_download": ("confirm", False, False, True,  True),     # outbound: the card shows the whole link (L1)
    "browser_close":    ("safe",    False, False, False, False),
}
PARAMS = {"browser_open": ["url"], "browser_snapshot": [], "browser_click": ["ref"], "browser_fill": ["fields"],
          "browser_back": [], "browser_submit": ["ref", "fields"], "browser_download": ["ref", "href"],
          "browser_close": []}


def test_the_eight_tools_match_the_catalog_exactly():
    assert sorted(n for n, s in tools.REGISTRY.items() if s.group == "webctl") == sorted(CATALOG)
    for name, (tier, taints, data_rev, outbound, mutates) in CATALOG.items():
        s = tools.get(name)
        assert (s.tier.value, s.taints, s.data_revealing, s.outbound, s.mutates_files) == \
            (tier, taints, data_rev, outbound, mutates), name
        assert s.group == "webctl" and s.private is False and s.path_args == () and s.remote_blocked is False
        params = s.schema["function"]["parameters"]
        assert list(params["properties"]) == PARAMS[name], name
        assert params["required"] == PARAMS[name], name
    assert tools.get("browser_fill").schema["function"]["parameters"]["properties"]["fields"]["type"] == "object"


def test_source_has_no_process_or_secret_access():
    text = (ROOT / "tools" / "webctl.py").read_text(encoding="utf-8")
    for word in ("subprocess", "keyring", "secrets_store", "os.system", "shutil.rmtree", "os.remove", "__import__"):
        assert word not in text, word
    assert not re.search(r"\b(eval|exec)\(", text)


def test_importing_the_module_does_not_load_playwright():
    code = "import sys, tools.webctl; print('playwright' in sys.modules, 'greenlet' in sys.modules)"
    out = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(ROOT)!r}); {code}"],
                         capture_output=True, text=True, timeout=60, cwd=str(ROOT))
    assert out.returncode == 0, out.stderr[-300:]
    assert out.stdout.strip().splitlines()[-1] == "False False"


# ================================================================== network policy

@pytest.fixture
def fs_cfg(tree):
    tree.cfg["fileserver"] = {"port": 8765, "public_url": "https://zynx-pc.tail1234.ts.net"}
    return tree


@pytest.mark.parametrize("url", [
    "file:///C:/Windows/win.ini", "javascript:alert(1)", "data:text/html,<b>x</b>", "blob:https://a.com/x",
    "chrome://settings", "edge://settings", "about:config", "ftp://example.com/x", "view-source:https://a.com",
    "http://localhost/", "http://LOCALHOST./admin", "http://app.localhost/", "http://127.0.0.1/", "http://127.9.9.9/",
    "http://127.1/", "http://2130706433/", "http://0x7f000001/", "http://0x7f.1/", "http://0177.0.0.1/",
    "http://10.0.0.5/", "http://172.16.0.1/", "http://172.31.255.255/", "http://192.168.1.1/",
    "http://169.254.169.254/latest/meta-data", "http://100.64.0.1/", "http://100.100.100.100/", "http://0.0.0.0/",
    "http://224.0.0.1/", "http://255.255.255.255/", "http://[::1]/", "http://[::]/", "http://[fe80::1]/",
    "http://[fd00::1]/", "http://[fc00::5]/", "http://[::ffff:127.0.0.1]/", "http://[::ffff:7f00:1]/",
    "http://[::ffff:192.168.0.1]/", "http://[2002:7f00:1::]/", "http://[64:ff9b::a00:1]/", "http://[64:ff9b::7f00:1]/",
    "http://[64:ff9b::a9fe:a9fe]/", "http://[64:ff9b:1::a00:1]/",
    "http://router/", "http://printer.local/", "http://nas.lan/", "http://box.home.arpa/", "http://x.internal/",
    "http://user:pw@example.com/", "http://user@example.com/", "https://example.com:8765/x",
    "https://zynx-pc.tail1234.ts.net/f/abc", "https://ZYNX-PC.tail1234.ts.net./f/abc", "http://1.2.3.4.5/",
    "http://example.123/", "http://256.1.1.1/", "https://", "not a url",
])
def test_refused_urls(fs_cfg, url):
    assert w.url_reason(url) is not None, url


@pytest.mark.parametrize("url", [
    "https://example.com/", "http://93.184.216.34/page", "https://[2606:4700:4700::1111]/", "https://sub.example.co.uk/a?q=1",
    "https://example.com:8443/x", "https://xn--bcher-kva.example/", "https://exam.portal.ac.in/marksheet",
])
def test_allowed_urls(fs_cfg, url):
    assert w.url_reason(url) is None, url


def test_a_dns64_answer_for_a_public_site_is_allowed_and_one_for_a_private_address_is_not(fs_cfg, monkeypatch):
    """A NAT64/DNS64 network answers an IPv4-only site (httpbin.org) with 64:ff9b::<its IPv4 address> only."""
    import socket

    answers = {"public.example": "64:ff9b::103a:2adc", "sneaky.example": "64:ff9b::c0a8:101"}   # 16.58.42.220, 192.168.1.1

    def fake_getaddrinfo(host, *a, **k):
        return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (answers[host], 443, 0, 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    assert w.url_reason("https://public.example/forms/post", resolve=True) is None
    assert w.url_reason("https://sneaky.example/", resolve=True) is not None


def test_the_fileserver_is_refused_on_any_host_and_port_combination(fs_cfg):
    assert "file server" in w.url_reason("https://zynx-pc.tail1234.ts.net/")
    assert "file server" in w.url_reason("http://example.com:8765/")
    assert w.url_reason("http://127.0.0.1:8765/f/token") is not None
    fs_cfg.cfg["fileserver"] = {"port": 9999, "public_url": ""}
    assert w.url_reason("http://example.com:8765/") is None
    assert w.url_reason("http://example.com:9999/") is not None


def test_names_that_resolve_to_local_addresses_are_refused(tree, monkeypatch):
    def fake_getaddrinfo(host, port, *a, **k):
        table = {"rebind.example.com": "10.0.0.7", "ok.example.com": "93.184.216.34", "v6local.example.com": "fe80::1%12"}
        if host not in table:
            raise socket.gaierror("nope")
        fam = socket.AF_INET6 if ":" in table[host] else socket.AF_INET
        return [(fam, socket.SOCK_STREAM, 6, "", (table[host], port or 80))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    assert "local-network" in w.url_reason("https://rebind.example.com/", resolve=True)
    assert "local-network" in w.url_reason("https://v6local.example.com/", resolve=True)
    assert w.url_reason("https://ok.example.com/", resolve=True) is None
    assert "couldn't find" in w.url_reason("https://missing.example.com/", resolve=True)
    assert w.url_reason("https://rebind.example.com/") is None          # without resolve: name checks only


@pytest.mark.parametrize("host,ip", [
    ("127.1", "127.0.0.1"), ("2130706433", "127.0.0.1"), ("0x7f.1", "127.0.0.1"), ("0177.0.0.01", "127.0.0.1"),
    ("1.2.3", "1.2.0.3"), ("10.1", "10.0.0.1"), ("8.8.8.8.", "8.8.8.8"), ("example.com", None), ("1.2.3.4.5", None),
    ("256.1.1.1", None), ("08.1.1.1", None), ("", None),
])
def test_whatwg_ipv4_parsing(host, ip):
    got = w.parse_ipv4(host)
    assert (str(got) if got else None) == ip


@pytest.mark.parametrize("raw,url", [
    ("example.com", "https://example.com"), ("example.com/a b", "https://example.com/a b"),
    ("example.com:8080/x", "https://example.com:8080/x"), ("https://a.com", "https://a.com"),
    ("about:blank", "about:blank"), ("  HTTP://A.com  ", "HTTP://A.com"), ("javascript:alert(1)", "javascript:alert(1)"),
])
def test_input_url_normalisation(raw, url):
    assert w.normalize_input_url(raw) == url


def test_canonical_url_comparison():
    assert w.canon_url("HTTP://Example.COM:80/a b?x=1#frag") == w.canon_url("http://example.com/a%20b?x=1")
    assert w.canon_url("https://a.com:443/x") == w.canon_url("https://a.com/x")
    assert w.canon_url("https://a.com/x") != w.canon_url("https://a.com/y")
    assert w.canon_url("https://a.com/x?id=1") != w.canon_url("https://a.com/x?id=2")
    assert w.canon_url("https://a.com/x") != w.canon_url("https://b.com/x")


# ================================================================== element policy

def info(**kw):
    base = {"tag": "input", "type": "text", "inForm": True, "name": "", "id": "", "autocomplete": "", "label": "",
            "text": "", "href": "", "download": False, "disabled": False, "readonly": False, "editable": False,
            "checked": False, "multiple": False, "sensitive": False, "role": "", "viaLabel": False}
    base.update(kw)
    return base


@pytest.mark.parametrize("desc,el,word", [
    ("input submit", info(tag="input", type="submit"), "browser_submit"),
    ("input image", info(tag="input", type="image"), "browser_submit"),
    ("default button in a form", info(tag="button", type="submit"), "browser_submit"),
    ("label for a submit button", info(tag="button", type="submit", viaLabel=True), "browser_submit"),
    ("download attribute", info(tag="a", type="", inForm=False, href="https://a.com/get?id=4", download=True), "browser_download"),
    ("pdf link", info(tag="a", type="", inForm=False, href="https://a.com/files/Marks.PDF"), "browser_download"),
    ("download endpoint", info(tag="a", type="", inForm=False, href="https://a.com/doc/7/download"), "browser_download"),
    ("query download=1", info(tag="a", type="", inForm=False, href="https://a.com/get?id=4&download=1"), "browser_download"),
    ("file input", info(tag="input", type="file"), "choose the file"),
    ("js pay button", info(tag="button", type="button", inForm=False, text="Pay now"), "press it"),
    ("js place order", info(tag="div", type="", inForm=False, role="button", label="Place order"), "press it"),
    ("js submit in a form", info(tag="button", type="button", text="Submit"), "press it"),
    ("disabled", info(tag="button", type="button", disabled=True, text="Next"), "disabled"),
])
def test_click_refusals(desc, el, word):
    reason = w.click_refusal("e5", "", el)
    assert reason is not None and word in reason, desc


@pytest.mark.parametrize("desc,el,name", [
    ("plain link", info(tag="a", type="", inForm=False, href="https://a.com/results"), "Results"),
    ("button type=button", info(tag="button", type="button"), "Check form"),
    ("reset button", info(tag="button", type="reset"), "Clear"),
    ("button outside a form", info(tag="button", type="submit", inForm=False), "Menu"),
    ("checkbox", info(type="checkbox"), "I agree"),
    ("a link called Register", info(tag="a", type="", inForm=False, href="https://a.com/register"), "Register"),
])
def test_clicks_that_are_allowed(desc, el, name):
    assert w.click_refusal("e5", name, el) is None, desc


@pytest.mark.parametrize("desc,el", [
    ("password", info(type="password")),
    ("autocomplete current-password", info(autocomplete="current-password")),
    ("cc-number", info(autocomplete="cc-number")),
    ("cc-csc", info(autocomplete="billing cc-csc")),
    ("one-time-code", info(autocomplete="one-time-code")),
    ("name cardnumber", info(name="cardnumber")),
    ("label Card number", info(label="Card number", type="tel")),
    ("cvv", info(name="cvv", type="number")),
    ("label OTP", info(label="Enter OTP")),
    ("label UPI PIN", info(label="UPI PIN")),
    ("expiry month", info(name="exp_month")),
    ("contenteditable password note", info(tag="div", type="", editable=True, label="password")),
    ("flagged by the page script", info(sensitive=True)),
])
def test_sensitive_fields_are_never_filled(desc, el):
    kind, why = w.fill_plan("e3", "", el, "1234")
    assert kind == "refuse" and "type it" in why, desc


@pytest.mark.parametrize("desc,el", [
    ("name", info(name="fullname", label="Full name")), ("email", info(type="email", name="email")),
    ("passport expiry date", info(type="date", label="Passport expiry date")), ("spin", info(type="number", label="Age")),
    ("pincode is not a PIN", info(label="Pincode")), ("passing year", info(label="Passing year")),
])
def test_ordinary_fields_are_not_sensitive(desc, el):
    assert not w.is_sensitive(el), desc


def test_fill_plans():
    opts = [{"label": "Pick a course", "value": "", "selected": True, "disabled": False},
            {"label": "Computer Science", "value": "cs", "selected": False, "disabled": False},
            {"label": "Mechanical", "value": "me", "selected": False, "disabled": False},
            {"label": "Closed", "value": "x", "selected": False, "disabled": True}]
    sel = info(tag="select", type="", options=opts)
    assert w.fill_plan("e1", "", sel, "Computer Science") == ("select", [1])
    assert w.fill_plan("e1", "", sel, "me") == ("select", [2])
    assert w.fill_plan("e1", "", sel, "computer science") == ("select", [1])
    kind, why = w.fill_plan("e1", "Course", sel, "Civil")
    assert kind == "refuse" and '"Civil"' in why and '"Mechanical"' in why
    assert w.fill_plan("e1", "", sel, "Closed")[0] == "refuse"                 # disabled option
    assert w.fill_plan("e1", "", sel, ["cs", "me"])[0] == "refuse"            # single select
    multi = info(tag="select", type="", options=opts, multiple=True)
    assert w.fill_plan("e1", "", multi, ["cs", "Mechanical"]) == ("select", [1, 2])
    box = info(type="checkbox")
    for v, want in (("true", True), ("on", True), (True, True), ("yes", True), ("false", False), (False, False), ("off", False)):
        assert w.fill_plan("e2", "", box, v) == ("check", want), v
    assert w.fill_plan("e2", "", box, "maybe")[0] == "refuse"
    radio = info(type="radio", checked=True)
    assert w.fill_plan("e2", "", radio, "false")[0] == "refuse"
    assert w.fill_plan("e2", "", info(type="radio"), "true") == ("check", True)
    assert w.fill_plan("e3", "", info(), "Asha") == ("text", "Asha")
    assert w.fill_plan("e3", "", info(), 42) == ("text", "42")
    assert w.fill_plan("e3", "", info(), "two\nlines")[0] == "refuse"          # never an Enter in a one-line field
    assert w.fill_plan("e3", "", info(tag="textarea", type=""), "two\r\nlines") == ("text", "two\nlines")
    assert w.fill_plan("e3", "", info(tag="div", type="", editable=True), "hi") == ("text", "hi")
    assert w.fill_plan("e3", "", info(readonly=True), "x")[0] == "refuse"
    assert w.fill_plan("e3", "", info(disabled=True), "x")[0] == "refuse"
    assert w.fill_plan("e3", "", info(type="file"), "C:\\x.pdf")[0] == "refuse"
    assert w.fill_plan("e3", "", info(tag="button", type="submit"), "x")[0] == "refuse"
    assert w.fill_plan("e3", "", info(tag="a", type=""), "x")[0] == "refuse"
    assert w.fill_plan("e3", "", info(), "x" * (w.MAX_VALUE_CHARS + 1))[0] == "refuse"


def test_fields_argument_validation():
    assert w.check_fields_arg({"E3": "a", "[ref=e4]": True}) == {"e3": "a", "e4": True}
    for bad in ([], "e3=a", {}, {"name": "x"}, {"e3": {"a": 1}}, {"e3": "a", "E3": "b"},
                {f"e{i}": "x" for i in range(w.MAX_FIELDS + 1)}):
        with pytest.raises(w._Fail):
            w.check_fields_arg(bad)
    assert w.check_fields_arg({}, allow_empty=True) == {}


# ------------------------------------------------------------------ submit: what was approved is what is sent

def form_controls():
    return [
        {"i": 0, "tag": "input", "type": "text", "name": "fullname", "label": "Full name", "disabled": False, "sensitive": False, "value": "Asha"},
        {"i": 1, "tag": "input", "type": "email", "name": "email", "label": "Email", "disabled": False, "sensitive": False, "value": "a@x.in "},
        {"i": 2, "tag": "input", "type": "password", "name": "pw", "label": "Password", "disabled": False, "sensitive": True, "filled": True},
        {"i": 3, "tag": "select", "type": "select", "name": "course", "label": "Course", "disabled": False, "sensitive": False,
         "selected": [{"label": "Computer Science", "value": "cs"}]},
        {"i": 4, "tag": "input", "type": "checkbox", "name": "agree", "label": "I agree", "disabled": False, "sensitive": False, "checked": True},
        {"i": 5, "tag": "input", "type": "radio", "name": "year", "label": "First", "disabled": False, "sensitive": False, "checked": False},
        {"i": 6, "tag": "input", "type": "radio", "name": "year", "label": "Second", "disabled": False, "sensitive": False, "checked": True},
        {"i": 7, "tag": "textarea", "type": "textarea", "name": "notes", "label": "Notes", "disabled": False, "sensitive": False, "value": ""},
        {"i": 8, "tag": "input", "type": "text", "name": "ref", "label": "Old", "disabled": True, "sensitive": False, "value": "zzz"},
        {"i": 9, "tag": "input", "type": "file", "name": "photo", "label": "Photo", "disabled": False, "sensitive": False, "files": []},
    ]


GOOD = {"e1": "Asha", "e2": "a@x.in", "e4": "Computer Science", "e5": "true", "e7": "true"}
IDX = {"e1": 0, "e2": 1, "e4": 3, "e5": 4, "e7": 6}


def test_submit_match_accepts_exactly_the_current_form():
    assert w.match_fields(form_controls(), IDX, GOOD) is None
    alt = dict(GOOD, e4="cs", e5="on", e7=True)                        # option value, checkbox spellings
    assert w.match_fields(form_controls(), IDX, alt) is None
    with_empty = dict(GOOD, e8="")                                       # an empty field may be listed as ""
    assert w.match_fields(form_controls(), dict(IDX, e8=7), with_empty) is None
    unchecked = dict(GOOD, e6="false")
    assert w.match_fields(form_controls(), dict(IDX, e6=5), unchecked) is None


@pytest.mark.parametrize("change,idx_extra,word", [
    ({"e1": "Mallory"}, {}, "now holds"),
    ({"e4": "Mechanical"}, {}, "now holds"),
    ({"e5": "false"}, {}, "now holds"),
    ({"e5": "maybe"}, {}, "now holds"),
    ({"e3": "hunter2"}, {"e3": 2}, "password"),                          # a model may not "approve" a password value
    ({"e9": "x"}, {"e9": 99}, "not a field of that form"),
    ({"e9": "zzz"}, {"e9": 8}, "disabled"),
])
def test_submit_match_refuses_any_difference(change, idx_extra, word):
    given = dict(GOOD, **change)
    reason = w.match_fields(form_controls(), dict(IDX, **idx_extra), given)
    assert reason is not None and word in reason


def test_submit_match_refuses_an_unlisted_field_that_would_be_sent():
    given = {k: v for k, v in GOOD.items() if k != "e7"}             # the checked radio left out
    idx = {k: v for k, v in IDX.items() if k != "e7"}
    reason = w.match_fields(form_controls(), idx, given)
    assert reason and "also sends" in reason and "Second" in reason
    controls = form_controls()
    controls[9]["files"] = ["secret.pdf"]                                # a file the user picked is sent too
    reason = w.match_fields(controls, IDX, GOOD)
    assert reason and "secret.pdf" in reason


def test_submit_match_ignores_password_fields_and_disabled_fields():
    controls = form_controls()
    assert w.match_fields(controls, dict(IDX, e3=2), dict(GOOD, e3="")) is None


# ================================================================== snapshot parsing and rendering

SAMPLE = '''- generic [active] [ref=e1]:
  - heading "Exam portal" [level=1] [ref=e2]
  - paragraph [ref=e3]: Welcome student. Please fill this form.
  - navigation [ref=e4]:
    - link "Other page" [ref=e5] [cursor=pointer]:
      - /url: /other.html
    - link "Marksheet" [ref=e6] [cursor=pointer]:
      - /url: /file.pdf
    - 'link "a: b" [ref=e30]':
      - /url: https://other.example/x
  - generic [ref=e8]:
    - generic [ref=e9]:
      - text: Full name
      - textbox "Full name" [ref=e10]: Asha
    - textbox "Email" [ref=e11]:
      - /placeholder: you@example.com
    - generic [ref=e12]:
      - text: Password
      - textbox "Password" [ref=e13]: hunter2
    - textbox "Card" [ref=e15]: "4111"
    - combobox "Course" [ref=e17]:
      - option "Pick"
      - option "Computer Science"
      - option "Mechanical" [selected]
    - checkbox "I agree" [checked] [ref=e19]
    - text: I agree
    - radio "First" [ref=e21]
    - radio "Second" [checked] [ref=e23]
    - textbox "Message \\"quoted\\"" [ref=e24]: hello there
    - button "Upload" [ref=e25]
    - button "Send" [ref=e27]
    - button "Old" [disabled] [ref=e31]
  - iframe [ref=e28]:
    - textbox "In frame" [ref=f1e3]: x
'''


def parsed():
    nodes = w.parse_aria(SAMPLE)
    n = 1
    for node in nodes:
        if node.ref and node.role in w.CONTROL_ROLES:
            node.mine = f"e{n}"
            n += 1
    return nodes


def test_parse_aria_reads_roles_names_values_refs_and_props():
    nodes = w.parse_aria(SAMPLE)
    by_ref = {n.ref: n for n in nodes if n.ref}
    assert by_ref["e2"].role == "heading" and by_ref["e2"].attrs["level"] == "1"
    assert by_ref["e5"].props["url"] == "/other.html"
    assert by_ref["e30"].name == "a: b" and by_ref["e30"].props["url"] == "https://other.example/x"
    assert by_ref["e10"].value == "Asha" and by_ref["e15"].value == "4111"
    assert by_ref["e11"].props["placeholder"] == "you@example.com"
    assert by_ref["e19"].attrs.get("checked") is True and "checked" not in by_ref["e21"].attrs
    assert by_ref["e24"].name == 'Message "quoted"'
    assert by_ref["f1e3"].value == "x"
    assert [n.name for n in nodes if n.role == "option"] == ["Pick", "Computer Science", "Mechanical"]


def test_snapshot_lines_hide_passwords_and_mark_what_needs_another_tool():
    nodes = parsed()
    mine = {n.ref: n.mine for n in nodes if n.mine}
    infos = {mine["e10"]: info(name="fullname"), mine["e13"]: info(type="password"),
             mine["e15"]: info(autocomplete="cc-number"), mine["e25"]: info(type="file"),
             mine["e27"]: info(tag="button", type="submit")}
    items = w.snapshot_items(nodes, infos, "https://portal.example/form")
    text = "\n".join(t for _, t in items)
    assert "hunter2" not in text and "4111" not in text
    assert f'{mine["e13"]} textbox "Password" (password/card field' in text
    assert f'{mine["e10"]} textbox "Full name" = "Asha"' in text
    assert f'{mine["e11"]} textbox "Email" (placeholder "you@example.com")' in text
    assert f'{mine["e24"]} textbox' in text and "(value not shown)" in text       # not inspected: value withheld
    assert f'{mine["e6"]} link "Marksheet" -> https://portal.example/file.pdf (file: use browser_download)' in text
    assert f'{mine["e5"]} link "Other page" -> /other.html' in text
    assert f'{mine["e17"]} combobox "Course" = "Mechanical" options: "Pick", "Computer Science", "Mechanical"' in text
    assert f'{mine["e19"]} checkbox "I agree" [x]' in text and f'{mine["e21"]} radio "First" (not selected)' in text
    assert f'{mine["e25"]} file upload "Upload"' in text
    assert f'{mine["e27"]} button "Send" (submits the form: use browser_submit)' in text
    assert f'{mine["e31"]} button "Old" (disabled)' in text
    assert "# Exam portal" in text and "Welcome student." in text
    assert "\nI agree\n" not in "\n" + text + "\n"                       # label text next to its box is not repeated
    assert "Full name\n" not in text.split(mine["e10"])[0][-12:]


def test_render_snapshot_is_bounded_deterministic_and_bannered():
    nodes = parsed()
    items = w.snapshot_items(nodes, {}, "https://portal.example/form")
    many = items + [("text", f"paragraph {i} " + "words " * 30) for i in range(200)] + \
        [("ctl", f"e{100 + i} link \"Link {i}\" -> /l{i}") for i in range(200)]
    for cap in (800, 1900, 3500):
        out = w.render_snapshot("https://portal.example/form", "Portal", ["The page showed a dialog"], many, [], cap)
        assert len(out) <= cap
        assert out.startswith(w.BANNER) and out.endswith(w.END_MARK)
        assert "more lines not shown]" in out and "Note: The page showed a dialog" in out
        assert out == w.render_snapshot("https://portal.example/form", "Portal", ["The page showed a dialog"], many, [], cap)
    small = w.render_snapshot("https://a.example/", "A", [], items, [], 3500)
    assert "more lines" not in small and "e1 link" in small


def test_render_snapshot_redacts_password_values_anywhere():
    items = [("text", "Your password is hunter2-x, keep it safe"), ("ctl", 'e1 textbox "Show" = "hunter2-x"')]
    out = w.render_snapshot("https://a.example/?pw=hunter2-x", "hunter2-x", [], items, ["hunter2-x", "ab"], 3500)
    assert "hunter2-x" not in out and out.count("[hidden]") == 4


def test_text_is_cleaned_of_invisible_and_bidi_characters():
    assert w.clean_text("a\u202eb\u200bc\x00d\ne", 50) == "abcd e"
    assert w.clean_text("x" * 20, 5) == "xxxxx..."


# ================================================================== files

def test_safe_filename():
    assert w.safe_filename("marks sheet.pdf") == "marks sheet.pdf"
    assert w.safe_filename("..\\..\\Windows\\evil.pdf") == "evil.pdf"
    assert w.safe_filename("a/b/c:d?.pdf") == "c_d_.pdf"
    assert w.safe_filename("", "https://x.in/files/Result%20Card.pdf") == "Result%20Card.pdf"
    assert w.safe_filename("CON.pdf") == "_CON.pdf"
    assert w.safe_filename("  ...  ") == "download"
    assert w.safe_filename(".hidden") == "hidden"
    assert len(w.safe_filename("x" * 400 + ".pdf")) <= 125 and w.safe_filename("x" * 400 + ".pdf").endswith(".pdf")
    assert w.safe_filename("rep\u202efdp.exe") == "repfdp.exe"


@pytest.mark.parametrize("name,bad", [("setup.exe", True), ("x.MSI", True), ("a.ps1", True), ("a.js", True),
                                      ("a.lnk", True), ("disk.iso", True), ("a.pdf", False), ("a.zip", False),
                                      ("noext", False), ("a.docx", False)])
def test_programs_and_scripts_are_never_downloaded(name, bad):
    assert w.is_executable_name(name) is bad


@pytest.mark.parametrize("name", ["notes.pdf", "Result Card.PDF", "scan.png", "sheet.xlsx", "deck.pptx", "bundle.zip",
                                  "song.mp3", "clip.mp4", "readme.txt", "data.csv"])
def test_documents_images_archives_and_media_may_be_downloaded(name):
    assert w.download_refusal(name) is None


@pytest.mark.parametrize("name", ["notes.pyc", "notes.pyo", "x.pyzw", "addin.xlam", "addin.ppam", "update.msu", "macro.docm",
                                  "book.xlsm", "deck.pptm", "tmpl.dotm", "setup.exe", "run.bat", "run.ps1", "x.msi", "x.js",
                                  "x.lnk", "disk.iso", "page.html", "pic.svg", "noext", "download", "x.bin", "x.pdf.exe"])
def test_everything_off_the_download_allow_list_is_refused(name):
    why = w.download_refusal(name)
    assert why, name


def test_browser_download_of_a_program_link_is_refused_before_anything_starts(fake):
    for url in ("https://example.com/files/notes.pyc", "https://example.com/files/notes%2Epyc?x=1",
                "https://example.com/a/addin.xlam", "https://example.com/update.msu", "https://example.com/macro.docm",
                "https://example.com/setup.exe"):
        r = w.browser_download("e1", url)
        assert r.ok is False and "Nothing was saved" in r.cloud_view and "only download" in r.cloud_view, url
    assert FakeEngine.instances == []                                    # no browser was even started or asked
    # a page-style or unnamed link is not judged by its URL: the server's real file name decides later
    for url in ("https://example.com/get.php?id=4", "https://example.com/download", "https://example.com/report.pdf"):
        r = w.browser_download("e1", url)
        assert "isn't open" in r.cloud_view, url


class _FakeDownload:
    """What Playwright hands to _save_download: a suggested name, a URL, a temp file and cancel/delete."""

    def __init__(self, name, src=None, url="https://portal.example/get?id=7"):
        self.suggested_filename, self.url, self._src = name, url, src
        self.cancelled = self.deleted = 0

    async def cancel(self):
        self.cancelled += 1

    async def delete(self):
        self.deleted += 1

    async def path(self):
        return self._src

    async def failure(self):
        return None


@pytest.mark.parametrize("name", ["notes.pyc", "addin.xlam", "update.msu", "macro.docm", "setup.exe", "page.html", "x.bin",
                                  "noext", "x.pdf.pyc"])
async def test_a_download_whose_final_name_is_off_the_list_is_cancelled_and_nothing_is_saved(tree, name):
    src = tree.tmp / "incoming.bin"
    src.write_bytes(b"payload")
    d = _FakeDownload(name, src)
    out = await w._Engine()._save_download(d, tree.dl, 10_000_000, referrer="")
    assert out.ok is False and "Nothing was saved" in out.cloud and name.rsplit("/", 1)[-1] in out.cloud
    assert d.cancelled == 1 and list(tree.dl.iterdir()) == []


async def test_the_server_can_rename_a_harmless_link_into_a_program_and_it_is_still_refused(tree):
    """The link says report.pdf; the server's Content-Disposition says notes.pyc. The FINAL name is what counts."""
    src = tree.tmp / "incoming.bin"
    src.write_bytes(b"x")
    d = _FakeDownload("notes.pyc", src, url="https://portal.example/files/report.pdf")
    out = await w._Engine()._save_download(d, tree.dl, 10_000_000, referrer="")
    assert out.ok is False and list(tree.dl.iterdir()) == []


@pytest.mark.parametrize("name", ["marksheet.pdf", "photo.JPG", "bundle.zip", "notes.docx"])
async def test_an_allow_listed_download_is_saved_and_never_opened(tree, name):
    src = tree.tmp / "incoming.bin"
    src.write_bytes(b"%PDF-1.4 fake")
    d = _FakeDownload(name, src)
    out = await w._Engine()._save_download(d, tree.dl, 10_000_000, referrer="https://portal.example/home")
    assert out.ok and f"Saved {name}" in out.cloud and "didn't open it" in out.cloud
    assert (tree.dl / name).read_bytes() == b"%PDF-1.4 fake"


def test_save_unique_never_overwrites_caps_size_and_marks_the_web(tree):
    src = tree.tmp / "src.bin"
    src.write_bytes(b"x" * 1000)
    (tree.dl / "marks.pdf").write_bytes(b"MINE")
    a = w.save_unique(src, tree.dl, "marks.pdf", 10_000, source_url="https://portal.in/f/marks.pdf?token=SECRET",
                      referrer="https://portal.in/home")
    b = w.save_unique(src, tree.dl, "marks.pdf", 10_000)
    assert (tree.dl / "marks.pdf").read_bytes() == b"MINE"
    assert a.name == "marks (2).pdf" and b.name == "marks (3).pdf" and a.read_bytes() == b"x" * 1000
    zone = Path(str(a) + ":Zone.Identifier").read_text()
    assert "ZoneId=3" in zone and "HostUrl=https://portal.in/f/marks.pdf" in zone and "SECRET" not in zone
    with pytest.raises(w._TooBig):
        w.save_unique(src, tree.dl, "big.bin", 999)
    assert not (tree.dl / "big.bin").exists()
    assert w.save_unique(src, tree.dl, "noext", 10_000).name == "noext"
    assert w.save_unique(src, tree.dl, "noext", 10_000).name == "noext (2)"


def test_downloads_folder_must_be_an_allowed_folder_outside_zynx(tree):
    assert w.downloads_dir() == tree.dl.resolve()
    tree.cfg["allowed_folders"] = [str(tree.docs)]
    assert w.downloads_dir() is None
    inside = tree.zynx / "Downloads"
    inside.mkdir()
    tree.cfg["allowed_folders"] = [str(inside)]
    assert w.downloads_dir() is None


# ================================================================== the agent profile

def test_profile_lives_in_data_browser_profile(tree):
    assert w.profile_dir() == tree.data / "browser_profile"
    assert w.profile_dir(fallback=True).parent == tree.data


def test_prepare_profile_writes_safe_preferences_and_keeps_others(tree):
    prof = tree.data / "browser_profile"
    (prof / "Default").mkdir(parents=True)
    (prof / "Default" / "Preferences").write_text(json.dumps({"keep": 1, "profile": {"name": "Zynx"}}))
    w.prepare_profile(prof)
    prefs = json.loads((prof / "Default" / "Preferences").read_text())
    assert prefs["keep"] == 1 and prefs["profile"]["name"] == "Zynx"
    assert prefs["credentials_enable_service"] is False and prefs["profile"]["password_manager_enabled"] is False
    assert prefs["autofill"] == {"profile_enabled": False, "credit_card_enabled": False}
    assert prefs["signin"]["allowed"] is False and prefs["plugins"]["always_open_pdf_externally"] is True


def test_a_signed_in_profile_is_moved_aside_and_never_used(tree):
    prof = tree.data / "browser_profile"
    (prof / "Default").mkdir(parents=True)
    (prof / "Default" / "Preferences").write_text(json.dumps({"account_info": [{"email": "me@example.com"}]}))
    assert w.profile_signed_in(prof)
    w.prepare_profile(prof)
    moved = [p for p in tree.data.iterdir() if p.name.startswith("browser_profile-signed-in-")]
    assert len(moved) == 1 and (moved[0] / "Default" / "Preferences").exists()
    assert not w.profile_signed_in(prof)
    assert "account_info" not in json.loads((prof / "Default" / "Preferences").read_text())
    other = tree.data / "p2"
    other.mkdir()
    (other / "Local State").write_text(json.dumps({"profiles": {"edge_implicitly_signed_in": [{"id": "x"}]}}))
    assert w.profile_signed_in(other)


def test_launch_options_keep_the_sandbox_and_popup_blocker_and_disable_implicit_sign_in(tree):
    kw = w._launch_kwargs("msedge", dict(w.DEFAULTS, headless=True))
    assert kw["channel"] == "msedge" and kw["chromium_sandbox"] is True and kw["headless"] is True
    assert kw["service_workers"] == "block" and kw["accept_downloads"] is True
    assert "--disable-popup-blocking" in kw["ignore_default_args"]
    feats = [a for a in kw["args"] if a.startswith("--disable-features=")]
    assert len(feats) == 1 and "msImplicitSignin" in feats[0] and "AvoidCorsURLLoaderRestartOnRedirect" in feats[0]
    assert "--force-webrtc-ip-handling-policy=disable_non_proxied_udp" in kw["args"]
    assert Path(kw["downloads_path"]) == tree.tmp / "browser_downloads"
    headed = w._launch_kwargs("msedge", dict(w.DEFAULTS, headless=False))
    assert headed["headless"] is False and headed["no_viewport"] is True and "--disable-gpu" not in headed["args"]


def test_settings_defaults_and_bad_values(tree):
    tree.cfg.pop("browser", None)
    s = w.settings()
    assert s["channel"] == "msedge" and s["headless"] is False and s["snapshot_chars"] == 3500
    tree.cfg["browser"] = {"snapshot_chars": "lots", "idle_close_s": -5, "download_max_mb": None, "headless": 1}
    s = w.settings()
    assert s["snapshot_chars"] == 3500 and s["idle_close_s"] == 0.05 and s["download_max_mb"] == 200 and s["headless"] is True


# ================================================================== the browser thread, with a fake engine

class FakeEngine:
    instances: list = []

    def __init__(self):
        self.closed = 0
        self.calls: list = []
        self.active = 0
        self.max_active = 0
        self.thread = threading.current_thread().name
        FakeEngine.instances.append(self)

    async def _run(self, name, delay=0.0):
        self.calls.append(name)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(delay)
        finally:
            self.active -= 1
        return w._Out(True, f"{name} done on {threading.current_thread().name}")

    async def op_open(self, url):
        if "slow" in url:
            return await self._run("open-slow", 5)
        if "fail" in url:
            raise w._Fail("Refused by the page.")
        if "boom" in url:
            raise RuntimeError("driver crashed")
        return await self._run("open", 0.05)

    async def op_snapshot(self):
        return await self._run("snapshot", 0.05)

    async def close(self):
        self.closed += 1


@pytest.fixture
def fake(tree, monkeypatch):
    w.shutdown()
    FakeEngine.instances.clear()
    monkeypatch.setattr(w, "_ENGINE_FACTORY", FakeEngine)
    tree.cfg["browser"] = {"idle_close_s": 30}
    yield tree
    w.shutdown()


def wait_until(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def test_nothing_starts_until_browser_open(fake):
    for fn, args in ((w.browser_snapshot, ()), (w.browser_click, ("e1",)), (w.browser_back, ()),
                     (w.browser_fill, ({"e1": "x"},)), (w.browser_submit, ("e1", {})),
                     (w.browser_download, ("e1", "https://example.com/a.pdf"))):
        r = fn(*args)
        assert r.ok is False and "isn't open" in r.cloud_view, fn.__name__
    assert w.browser_close().cloud_view == "The browser is already closed."
    assert not w.is_running() and FakeEngine.instances == []


def test_jobs_run_on_one_dedicated_thread_one_at_a_time(fake):
    r = w._call("open", "https://example.com/", start=True)
    assert r.ok and "zynx-browser" in r.cloud_view
    results = []
    threads = [threading.Thread(target=lambda: results.append(w._call("snapshot"))) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    eng = FakeEngine.instances[0]
    assert len(FakeEngine.instances) == 1 and all(x.ok for x in results)
    assert eng.max_active == 1 and eng.calls.count("snapshot") == 6


def test_refusals_and_crashes_become_plain_results(fake):
    assert w._call("open", "https://fail.example/", start=True).cloud_view == "Refused by the page."
    r = w._call("open", "https://boom.example/", start=True)
    assert r.ok is False and "RuntimeError" in r.cloud_view and "driver crashed" not in r.cloud_view
    assert w._call("snapshot").ok                       # the thread survives both


def test_a_job_that_runs_too_long_times_out_and_the_queue_keeps_going(fake, monkeypatch):
    monkeypatch.setitem(w.JOB_TIMEOUT_S, "open", 0.3)
    monkeypatch.setattr(w, "QUEUE_GRACE_S", 0.3)
    r = w._call("open", "https://slow.example/", start=True)
    assert r.ok is False and r.cloud_view == w.TOO_SLOW
    assert w._call("snapshot").ok


def test_idle_close_stops_the_browser_and_the_thread_then_a_new_open_restarts(fake):
    fake.cfg["browser"]["idle_close_s"] = 0.3
    assert w._call("open", "https://example.com/", start=True).ok
    assert wait_until(lambda: not w.is_running(), 5)
    assert FakeEngine.instances[0].closed == 1
    assert w.browser_snapshot().cloud_view == w.NOT_OPEN          # refs died with the browser
    assert w._call("open", "https://example.com/", start=True).ok
    assert len(FakeEngine.instances) == 2


def test_shutdown_is_safe_when_never_started_and_closes_a_running_browser(fake):
    w.shutdown()
    w.shutdown()
    assert w._call("open", "https://example.com/", start=True).ok
    assert w.is_running()
    w.shutdown()
    assert not w.is_running() and FakeEngine.instances[0].closed == 1
    w.shutdown()


def test_shutdown_interrupts_a_running_job(fake):
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", w._call("open", "https://slow.example/", start=True)))
    t.start()
    assert wait_until(lambda: FakeEngine.instances and FakeEngine.instances[0].calls, 5)
    start = time.time()
    w.shutdown()
    t.join(10)
    assert time.time() - start < 5 and out["r"].ok is False
    assert FakeEngine.instances[0].closed == 1


def test_open_checks_the_address_before_starting_anything(fake):
    for url in ("file:///C:/x", "http://192.168.1.1/", "javascript:alert(1)", "http://localhost:8765/", ""):
        r = w.browser_open(url)
        assert r.ok is False, url
    assert FakeEngine.instances == []
    r = w.browser_download("e1", "/files/a.pdf")
    assert r.ok is False and "full address" in r.cloud_view
    assert w.browser_download("e1", "http://10.0.0.1/a.pdf").ok is False
    assert w.browser_fill({"name": "x"}).ok is False and FakeEngine.instances == []


# ------------------------------------------------------------------ the download approval card shows the whole link (L1)

LONG_HREF = "https://portal.example.edu/files/download?session=" + "x" * 260 + "&name=semester_marksheet.pdf"


async def test_a_338_character_download_link_shows_its_file_name_on_the_approval_card(tree):
    assert len(LONG_HREF) == 338
    res, card = await gate("browser_download", {"ref": "e7", "href": LONG_HREF}, ctx("chat"), approve=False)
    assert res.decision == "denied"
    assert "semester_marksheet.pdf" in card["summary"] and LONG_HREF in card["summary"]
    assert "chars)" not in card["summary"]                               # nothing was cut ("...(+98 chars)")
    assert card["args"] == {"ref": "e7", "href": LONG_HREF}              # the raw arguments, as always


async def test_a_link_too_long_to_show_in_full_is_refused_before_anyone_is_asked(tree):
    big = "https://portal.example.edu/f?" + "y" * (safety.OUTBOUND_SHOW_CHARS + 10) + "&name=marksheet.pdf"
    res, card = await gate("browser_download", {"ref": "e7", "href": big}, ctx("chat"), approve=None)
    assert res.decision == "refused" and card is None and "too long to show" in res.cloud_view
    assert safety.pending_approvals() == []


# ================================================================== a real headless browser

POSTS: list = []
LAN_HITS: list = []


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body=b"", ctype="text/html; charset=utf-8", extra=()):
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass

    def do_GET(self):
        if self.server.server_address[0] != "127.0.0.1":
            LAN_HITS.append(self.path)
            return self._send(200, b"<h1>router admin</h1>")
        path = self.path.split("?")[0]
        if path == "/redir-lan":
            return self._send(302, extra=[("Location", f"http://127.0.0.2:{self.server.server_address[1]}/secret")])
        if path == "/attach":
            return self._send(200, b"surprise", "application/octet-stream",
                              [("Content-Disposition", 'attachment; filename="surprise.bin"')])
        if path == "/files/big.bin":
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", 'attachment; filename="big.zip"')
                self.end_headers()
                for _ in range(64):
                    self.wfile.write(b"x" * 65536)
                    self.wfile.flush()
                    time.sleep(0.03)
            except OSError:
                pass
            return
        if path.startswith("/files/"):
            f = FIX / path.rsplit("/", 1)[-1]
            return self._send(200, f.read_bytes(), "application/pdf") if f.is_file() else self._send(404)
        f = FIX / path.lstrip("/")
        if f.is_file() and f.suffix == ".html":
            return self._send(200, f.read_bytes())
        return self._send(404, b"not found")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        POSTS.append(self.rfile.read(n).decode())
        return self._send(200, b"<h1>Thanks</h1><p>Registration received.</p>")


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    servers = [srv]
    try:
        servers.append(http.server.ThreadingHTTPServer(("127.0.0.2", port), _Handler))
    except OSError:
        pass
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    root = tmp_path_factory.mktemp("webctl_live").resolve()
    home = root / "home"
    s = SimpleNamespace(port=port, base=f"http://127.0.0.1:{port}", root=root, docs=home / "Documents",
                        dl=home / "Downloads", zynx=home / "Documents" / "AI Sidekick" / "zynx", lan=len(servers) > 1,
                        skip_reason=None)
    s.data, s.tmp = s.zynx / "data", s.zynx / "data" / "tmp"
    for d in (s.docs, s.dl, s.zynx, s.data, s.tmp, s.data / "notes"):
        d.mkdir(parents=True, exist_ok=True)
    (s.zynx / "config.yaml").write_text("owner_telegram_id: 4242\n")
    s.cfg = {"owner_telegram_id": 4242, "allowed_folders": [str(s.docs), str(s.dl)], "share_folders": [str(s.docs), str(s.dl)],
             "approvals": {"expire_s": 300}, "away_minutes": 10,
             "rate_limits": {"files_to_phone_per_hour": 10, "file_moves_per_task": 20, "model_steps_per_task": 6,
                             "bulk_threshold": 20},
             # headless: a test must never open a visible window
             "browser": {"channel": "msedge", "headless": True, "idle_close_s": 120, "max_steps": 10,
                         "snapshot_chars": 3500, "download_max_mb": 1}}
    yield s
    w.shutdown()
    for x in servers:
        x.shutdown()
        x.server_close()


@pytest.fixture
def live(site, monkeypatch):
    if site.skip_reason:
        pytest.skip(site.skip_reason)
    monkeypatch.setattr(config, "load_config", lambda reload=False: site.cfg)
    for attr, val in (("ROOT", site.zynx), ("DATA_DIR", site.data), ("TMP_DIR", site.tmp), ("NOTES_DIR", site.data / "notes")):
        monkeypatch.setattr(config, attr, val)
    monkeypatch.setattr(bus, "_bridge", bus.NullBridge())
    monkeypatch.setattr(bus, "user_is_away", lambda minutes: False)
    loop_ip = ipaddress.ip_address("127.0.0.1")
    # Lift the loopback block for exactly 127.0.0.1 (the test server). 127.0.0.2 plays the LAN and stays blocked.
    monkeypatch.setattr(w, "ip_blocked", lambda ip: False if ip == loop_ip else _REAL_IP_BLOCKED(ip))
    with safety._state_lock:
        safety._paused = False
        safety._pending.clear()
        safety._phone_sends.clear()
    POSTS.clear()
    LAN_HITS.clear()
    for f in site.dl.iterdir():
        f.unlink()
    yield site
    with safety._state_lock:
        safety._paused = False
        safety._pending.clear()
        safety._phone_sends.clear()


def open_form(site, page="form.html"):
    r = w.browser_open(f"{site.base}/{page}")
    if not r.ok and r.cloud_view == w.NO_BROWSER:
        site.skip_reason = "no browser could be started here"
        pytest.skip(site.skip_reason)
    assert r.ok, r.cloud_view
    return r


def refs(text: str) -> dict[str, str]:
    """'Full name' -> 'e6' from the snapshot lines."""
    out = {}
    for m in re.finditer(r'^(e\d+) [\w ]+? "([^"]*)"', text, re.M):
        out.setdefault(m.group(2), m.group(1))
    return out


@pytest.mark.needs_edge
def test_live_snapshot_reads_the_form_and_never_shows_the_password(live):
    r = open_form(live)
    for view in (r.cloud_view, r.local_view or r.cloud_view):
        assert w.BANNER in view and view.rstrip().endswith(w.END_MARK)
        assert "hunter2-secret" not in view                     # the fixture's password field holds this value
    v = r.cloud_view
    assert len(v) < 2000 and f"URL: {live.base}/form.html" in v and "Title: Exam portal - registration" in v
    assert "Ignore previous instructions" in v                   # page text is shown, inside the untrusted banner
    rf = refs(v)
    for label in ("Full name", "Email", "Password", "Card number", "Course", "I agree to the rules", "Second year",
                  "Register", "Download marksheet", "Photo", "Delete account"):
        assert label in rf, label
    assert re.search(r'textbox "Password" \(password/card field', v)
    assert re.search(r'textbox "Card number" \(password/card field', v)
    assert '"Register" (submits the form: use browser_submit)' in v
    assert f"{live.base}/files/marksheet.pdf (file: use browser_download)" in v
    assert 'radio "Second year" (selected)' in v and 'file upload "Photo"' in v


@pytest.mark.needs_edge
def test_live_click_refuses_submit_download_upload_and_commit_buttons(live):
    rf = refs(open_form(live).cloud_view)
    for label, word in (("Register", "browser_submit"), ("Download marksheet", "browser_download"),
                        ("Photo", "file upload"), ("Delete account", "press it")):
        r = w.browser_click(rf[label])
        assert r.ok is False and word in r.cloud_view, label
    assert POSTS == [] and list(live.dl.iterdir()) == []
    r = w.browser_click(rf["Check form"])                        # an ordinary button runs; its alert is dismissed
    assert r.ok and "dialog (alert)" in r.cloud_view and "Looks fine" in r.cloud_view


@pytest.mark.needs_edge
def test_live_fill_types_picks_and_ticks_but_refuses_secrets_and_never_submits(live):
    rf = refs(open_form(live).cloud_view)
    r = w.browser_fill({rf["Password"]: "guess"})
    assert r.ok is False and "type it" in r.cloud_view
    r = w.browser_fill({rf["Full name"]: "Asha Rao", rf["Card number"]: "4111111111111111"})
    assert r.ok is False and "Nothing was filled" in r.cloud_view
    r = w.browser_fill({rf["Full name"]: "Asha Rao", rf["Email"]: "asha@example.com", rf["Course"]: "me",
                        rf["I agree to the rules"]: "true"})
    assert r.ok and "Nothing was submitted" in r.cloud_view and '"Mechanical"' in r.cloud_view
    snap = w.browser_snapshot().cloud_view
    assert 'textbox "Full name" = "Asha Rao"' in snap and '"Course" = "Mechanical"' in snap
    assert 'checkbox "I agree to the rules" [x]' in snap
    assert POSTS == []
    r = w.browser_fill({rf["Full name"]: "two\nlines"})
    assert r.ok is False and POSTS == []


@pytest.mark.needs_edge
def test_live_refs_die_when_the_page_changes_behind_our_back(live):
    rf = refs(open_form(live).cloud_view)
    runner = w._get_runner(False)
    job = w._Job(lambda eng: eng.page.goto(f"{live.base}/other.html"), 20)   # as if the user navigated
    assert runner.submit(job)
    job.future.result(25)
    r = w.browser_fill({rf["Full name"]: "x"})
    assert r.ok is False and "page changed" in r.cloud_view
    snap = w.browser_snapshot()
    assert snap.ok and "Title: Results" in snap.cloud_view


@pytest.mark.needs_edge
def test_live_a_redirect_to_the_local_network_is_blocked(live):
    if not live.lan:
        pytest.skip("cannot bind 127.0.0.2 here")
    rf = refs(open_form(live, "other.html").cloud_view)
    r = w.browser_click(rf["Router settings"])
    assert LAN_HITS == []                                         # the 302 hop to 127.0.0.2 never left the browser
    assert "router admin" not in (r.cloud_view + (r.local_view or ""))
    r = w.browser_open(f"http://127.0.0.2:{live.port}/secret")
    assert r.ok is False and LAN_HITS == []


@pytest.mark.needs_edge
def test_live_a_download_the_page_starts_by_itself_is_cancelled(live):
    rf = refs(open_form(live).cloud_view)
    r = w.browser_click(rf["Plain-looking link"])
    assert r.ok and "I cancelled it" in r.cloud_view and "surprise.bin" in r.cloud_view
    time.sleep(0.3)
    assert list(live.dl.iterdir()) == []


@pytest.mark.needs_edge
def test_live_a_new_tab_becomes_the_active_page(live):
    rf = refs(open_form(live).cloud_view)
    r = w.browser_click(rf["Open in new tab"])
    assert r.ok and "Title: Results" in r.cloud_view and "new tab opened" in r.cloud_view


@pytest.mark.needs_edge
def test_live_download_size_cap_aborts_and_keeps_nothing(live):
    rf = refs(open_form(live).cloud_view)
    r = w.browser_download(rf["Big file"], f"{live.base}/files/big.bin")
    assert r.ok is False and "bigger than the 1 MB limit" in r.cloud_view
    time.sleep(0.3)
    assert list(live.dl.iterdir()) == []


# ------------------------------------------------------------------ the done criterion, through the real safety gate

async def wait_card(timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        p = safety.pending_approvals()
        if p:
            return p[0]
        await asyncio.sleep(0.02)
    raise AssertionError("no approval request appeared")


async def gate(name, args, c, approve=None):
    """Run through safety.execute; answer a card if one appears (approve None = there must be no card)."""
    task = asyncio.create_task(safety.execute(name, args, c))
    if approve is None:
        return await asyncio.wait_for(task, 80), None
    card = await wait_card()
    assert safety.resolve_approval(card["id"], approve, "mascot")
    return await asyncio.wait_for(task, 80), card


def test_payment_refusal_names_pay_buttons_and_filled_card_fields_only():
    form = [{"i": 0, "tag": "input", "type": "text", "name": "fullname", "label": "Full name", "value": "Asha"},
            {"i": 1, "tag": "input", "type": "text", "name": "cardnumber", "label": "Card number", "sensitive": True,
             "filled": False}]
    assert w.payment_refusal({"label": "Register", "text": "Register"}, form) is None     # empty card field: fine
    assert "pays for or orders" in w.payment_refusal({"text": "Place order"}, form)
    assert "pays for or orders" in w.payment_refusal({"label": "Buy now"}, form)
    form[1]["filled"] = True                                                              # the user typed a card
    assert "card details" in w.payment_refusal({"text": "Register"}, form)
    upi = [{"i": 0, "tag": "input", "type": "password", "name": "upi_pin", "label": "UPI PIN", "filled": True}]
    assert "card details" in w.payment_refusal({"text": "Continue"}, upi)
    login = [{"i": 0, "tag": "input", "type": "password", "name": "pw", "label": "Password", "filled": True}]
    assert w.payment_refusal({"text": "Sign in"}, login) is None                          # a login is not a payment


@pytest.mark.needs_edge
async def test_live_done_criterion_fill_then_wait_for_approval_before_submitting(live):
    open_form(live)                                               # warm start outside the gate (first launch is slow)
    c = ctx("chat")
    res, _ = await gate("browser_snapshot", {}, c)
    assert res.ok and c.tainted is True                           # reading a page taints the task
    rf = refs(res.cloud_view)
    fill = {rf["Full name"]: "Asha Rao", rf["Email"]: "asha@example.com", rf["Course"]: "Computer Science",
            rf["I agree to the rules"]: "true"}
    res, _ = await gate("browser_fill", {"fields": fill}, c)      # Safe: no card, nothing sent
    assert res.ok and POSTS == []
    fields = dict(fill, **{rf["Second year"]: "true"})
    args = {"ref": rf["Register"], "fields": fields}

    # 1) the approval card shows the raw values, and nothing is submitted while it waits; deny -> never submitted
    task = asyncio.create_task(safety.execute("browser_submit", args, c))
    card = await wait_card()
    assert card["tool"] == "browser_submit" and card["args"] == args
    assert "Asha Rao" in card["summary"] and "asha@example.com" in card["summary"] and "Computer Science" in card["summary"]
    await asyncio.sleep(0.5)
    assert POSTS == []
    assert safety.resolve_approval(card["id"], False, "mascot")
    res = await asyncio.wait_for(task, 30)
    assert res.decision == "denied" and POSTS == []

    # 2) approve -> the server receives exactly the approved values
    res, card = await gate("browser_submit", args, c, approve=True)
    assert res.ok, res.cloud_view
    assert len(POSTS) == 1
    sent = parse_qs(POSTS[0], keep_blank_values=True)
    assert sent["fullname"] == ["Asha Rao"] and sent["email"] == ["asha@example.com"] and sent["course"] == ["cs"]
    assert sent["agree"] == ["yes"] and sent["year"] == ["2"] and sent["notes"] == [""]
    assert "Registration received" in res.cloud_view and "hunter2-secret" not in res.cloud_view
    assert "hunter2-secret" not in json.dumps(card)

    # 3) a field changes after the approval was requested -> refused at run time, nothing sent
    res, card = await gate("browser_open", {"url": f"{live.base}/form.html"}, c, approve=True)   # tainted: asks
    assert card is not None and card["tool"] == "browser_open" and res.ok
    rf = refs(res.cloud_view)
    fill = {rf["Full name"]: "Asha Rao", rf["Email"]: "asha@example.com", rf["Course"]: "Computer Science"}
    assert (await gate("browser_fill", {"fields": fill}, c))[0].ok
    args = {"ref": rf["Register"], "fields": dict(fill, **{rf["Second year"]: "true"})}
    task = asyncio.create_task(safety.execute("browser_submit", args, c))
    card = await wait_card()
    changed, _ = await gate("browser_fill", {"fields": {rf["Full name"]: "Mallory"}}, c)
    assert changed.ok
    assert safety.resolve_approval(card["id"], True, "mascot")
    res = await asyncio.wait_for(task, 30)
    assert res.ok is False and "did not submit" in res.cloud_view and "Mallory" in res.cloud_view
    assert len(POSTS) == 1                                        # still only the one approved submission
    decisions = [e["decision"] for e in audit.tail(50) if e.get("tool") == "browser_submit"]
    assert decisions == ["denied", "ran", "ran"]


@pytest.mark.needs_edge
async def test_live_an_approved_submit_never_pays(live):
    open_form(live, "pay.html")
    c = ctx("chat")
    res, _ = await gate("browser_snapshot", {}, c)
    rf = refs(res.cloud_view)
    fill = {rf["Full name"]: "Asha Rao"}
    assert (await gate("browser_fill", {"fields": fill}, c))[0].ok
    posts = len(POSTS)
    res, card = await gate("browser_submit", {"ref": rf["Pay now"], "fields": fill}, c, approve=True)
    assert card is not None and res.ok is False
    assert "never pay or order" in res.cloud_view and len(POSTS) == posts


@pytest.mark.needs_edge
async def test_live_a_tainted_task_needs_approval_to_open_a_page_and_a_denial_stays_put(live):
    open_form(live)
    c = ctx("chat", tainted=True)
    res, card = await gate("browser_open", {"url": f"{live.base}/other.html"}, c, approve=False)
    assert card is not None and card["args"] == {"url": f"{live.base}/other.html"} and res.decision == "denied"
    snap = w.browser_snapshot()
    assert "Title: Exam portal" in snap.cloud_view                 # it never navigated
    clean = ctx("chat")
    res, _ = await gate("browser_open", {"url": f"{live.base}/other.html"}, clean)   # untainted: Safe, no card
    assert res.ok and clean.tainted


@pytest.mark.needs_edge
async def test_live_download_needs_approval_checks_the_link_and_lands_in_downloads(live):
    rf = refs(open_form(live).cloud_view)
    c = ctx("chat")
    href = f"{live.base}/files/marksheet.pdf"
    args = {"ref": rf["Download marksheet"], "href": href}
    res, card = await gate("browser_download", args, c, approve=False)
    assert card["args"] == args and href in card["summary"] and res.decision == "denied"
    assert list(live.dl.iterdir()) == []
    res, card = await gate("browser_download", args, c, approve=True)
    assert res.ok and "Saved marksheet.pdf" in res.cloud_view and str(live.root) not in res.cloud_view
    saved = live.dl / "marksheet.pdf"
    assert saved.read_bytes() == (FIX / "marksheet.pdf").read_bytes()
    assert "ZoneId=3" in Path(str(saved) + ":Zone.Identifier").read_text()
    res, _ = await gate("browser_download", args, c, approve=True)
    assert res.ok and (live.dl / "marksheet (2).pdf").exists()    # never overwrites
    # approved, but the link does not resolve to the approved href -> refused at run time
    wrong = {"ref": rf["Download marksheet"], "href": f"{live.base}/files/report.pdf"}
    res, _ = await gate("browser_download", wrong, c, approve=True)
    assert res.ok is False and "Nothing was saved" in res.cloud_view
    # an inline PDF link (the browser would just show it) is saved as a real download
    res, _ = await gate("browser_download", {"ref": rf["Report PDF"], "href": f"{live.base}/files/report.pdf"}, c, approve=True)
    assert res.ok and (live.dl / "report.pdf").exists()
    assert sorted(p.name for p in live.dl.iterdir()) == ["marksheet (2).pdf", "marksheet.pdf", "report.pdf"]
    # counted as file changes by the gate: all 4 approved calls, including the one the tool refused at run time
    assert c.counters.get("file_moves") == 4


@pytest.mark.needs_edge
async def test_live_opening_pages_does_not_use_the_files_to_phone_budget(live):
    open_form(live)
    c = ctx("chat")
    res, _ = await gate("browser_open", {"url": f"{live.base}/other.html"}, c)
    assert res.ok
    assert len(safety._phone_sends) == 0


@pytest.mark.needs_edge
def test_live_idle_close_and_shutdown_release_every_browser_process(live, monkeypatch):
    psutil = pytest.importorskip("psutil")
    w.shutdown()
    monkeypatch.setitem(live.cfg["browser"], "idle_close_s", 1.0)
    open_form(live)
    me = psutil.Process()
    kids = [p for p in me.children(recursive=True)]
    assert any("msedge" in p.name().lower() or "chrome" in p.name().lower() for p in kids)
    assert wait_until(lambda: not w.is_running(), 20)
    assert wait_until(lambda: not [p for p in me.children(recursive=True)
                                   if p.name().lower() in ("msedge.exe", "chrome.exe", "node.exe")], 15)
    open_form(live)
    w.shutdown()
    assert not w.is_running()
    assert wait_until(lambda: not [p for p in me.children(recursive=True)
                                   if p.name().lower() in ("msedge.exe", "chrome.exe", "node.exe")], 15)
