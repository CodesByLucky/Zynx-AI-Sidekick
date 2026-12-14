"""Clipboard history (tools/clipboard.py): privacy filters, storage rules, the Qt watcher, the tools and the gate.

Every test has its own data folder under tmp_path. The only clipboard touched is Qt's in-process one on the
offscreen platform. Pasting from a worker thread is tested with a real worker thread and a pumped event loop.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from light_common import phone_ctx, ctx, probe, qapp, run_in_thread  # noqa: E402,F401
from test_tools_common import no_real_os, tree  # noqa: E402,F401  (fixtures)

import tools  # noqa: E402
import tools.clipboard as cb  # noqa: E402

tools.load_all()

JWT = ("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4ifQ."
       "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c")


@pytest.fixture(autouse=True)
def fresh_state(tree):
    cb.set_paused(False)
    cb._watcher = None
    yield
    cb.stop_watcher()
    cb.set_paused(False)


def call(_tool: str, **kw):
    return tools.get(_tool).fn(**kw)


# ------------------------------------------------------------------ privacy filters

NEVER_STORED = [
    # passwords: one token, 8-64 characters, letters mixed with digits or symbols
    ("Tr0ub4dor&3", "password"), ("hunter2hunter2", "password"), ("P@ssw0rd!2024", "password"),
    ("xK9#mP2$vL5@nQ8w", "password"), ("correcthorse9battery", "password"), ("Zm9vYmFyMTIzNDU2Nzg5MA==", "password"),
    ("a1" * 32, "password"),
    # one-time codes
    ("123456", "one_time_code"), ("4821", "one_time_code"), ("12345678", "one_time_code"),
    ("482 913", "one_time_code"), ("482-913", "one_time_code"),
    ("Your verification code is 482913", "one_time_code"), ("OTP: 5521 do not share", "one_time_code"),
    ("Use security code 778899 to sign in", "one_time_code"),
    # API keys and tokens
    ("gsk_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4", "api_key"),
    ("ghp_" + "a" * 36, "api_key"), ("github_pat_" + "B" * 30, "api_key"),
    ("sk-proj-abcdefghijklmnopqrstuvwx", "api_key"), ("sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123", "api_key"),
    ("AKIAIOSFODNN7EXAMPLE", "api_key"), ("xoxb-1234567890-abcdefghij", "api_key"),
    ("123456789:AAFakeTokenForUnitTestsOnly00000000", "api_key"),
    ("Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123456789", "api_key"),
    ("export GROQ_API_KEY=gsk_" + "Z9y8X7w6V5u4T3s2R1q0", "api_key"),       # inside a longer line
    ("see the key gsk_" + "Q" * 20 + " in my notes", "api_key"),
    (JWT, "jwt"), ("token is " + JWT, "jwt"),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIEow", "private_key"),
    # card numbers
    ("4242 4242 4242 4242", "card_number"), ("4111111111111111", "card_number"), ("5500-0000-0000-0004", "card_number"),
    ("378282246310005", "card_number"), ("my card is 4242 4242 4242 4242 exp 11/28", "card_number"),
    ("3782 822463 10005", "card_number"), ("1234 5678 9012 3456", "card_number"),
    # "password: x" style lines
    ("password: swordfish1", "credential"), ("the pin = 4455", "credential"), ("api_key=abcd1234", "credential"),
    ("my password is correct-horse", "credential"),
]


@pytest.mark.parametrize("text,reason", NEVER_STORED, ids=[t[:40] for t, _ in NEVER_STORED])
def test_sensitive_text_is_recognised_and_never_stored(text, reason):
    assert cb.sensitive_reason(text) == reason
    assert cb.looks_sensitive(text) is True
    assert cb.record(text) is False
    assert cb.count() == 0


KEPT = [
    "Meet me at the cafe at 5 pm", "Remember to buy milk, eggs and bread", "ok", "Hello, how are you today?",
    "https://example.com/some/page?id=42", "www.example.com/blog/post-2024", "hello@example.com",
    "C:\\Users\\me\\Documents\\notes_2024.txt", "~/Documents/report-final.pdf", "invoice2024.pdf", "resume_final_v2.docx",
    "get_weather", "snake_case_name", "example.com", "mail.google.com", "192.168.1.1", "9876543210", "+91 98765 43210",
    "2026-10-26 22:31", "The meeting code is on the whiteboard", "def add(a, b):\n    return a + b",
    "123", "123456789012", "word", "Pune", "x" * 8, "a-b-c-d-e",
]


@pytest.mark.parametrize("text", KEPT, ids=[t[:40] for t in KEPT])
def test_ordinary_text_is_kept(text):
    assert cb.sensitive_reason(text) is None, text
    assert cb.record(text) is True


def test_a_url_with_a_token_in_it_is_still_caught():
    assert cb.sensitive_reason("https://x.example.com/reset?token=abcDEF123456") == "credential"
    assert cb.sensitive_reason("https://api.example.com/?key=gsk_" + "k" * 20) == "api_key"


def test_filter_reasons_are_labels_never_the_text_and_nothing_is_logged(caplog):
    caplog.set_level("DEBUG", logger="zynx.tools.clipboard")
    secret = "gsk_" + "S3cr3tS3cr3tS3cr3t"
    assert cb.record(secret) is False
    assert secret not in caplog.text


def test_empty_blank_and_non_text_are_ignored():
    for v in ("", "   ", "\n\n", None, 123, b"bytes"):
        assert cb.record(v) is False
    assert cb.count() == 0


# ------------------------------------------------------------------ storage rules

def test_table_lives_in_the_main_data_db_and_creation_is_idempotent(tree):
    assert cb.record("first") is True and cb.record("second") is True
    cb.count(), cb.count()                                        # every call re-runs CREATE TABLE IF NOT EXISTS
    db = tree.data / "zynx.db"
    assert cb.db_path() == db and db.exists()
    con = sqlite3.connect(db)
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()
    assert "clipboard" in names


def test_consecutive_repeats_are_dropped_but_a_later_repeat_is_kept():
    assert cb.record("alpha") is True
    assert cb.record("alpha") is False
    assert cb.record("beta") is True
    assert cb.record("alpha") is True                              # not consecutive any more
    assert [t for _id, t, _c in cb.history()] == ["alpha", "beta", "alpha"]


def test_history_is_trimmed_to_max_items_dropping_the_oldest(tree):
    for i in range(60):
        assert cb.record(f"item number {i}") is True
    items = [t for _id, t, _c in cb.history()]
    assert cb.count() == 50 and len(items) == 50
    assert items[0] == "item number 59" and items[-1] == "item number 10"        # newest first; 0-9 are gone


def test_max_items_and_max_chars_come_from_the_config(tree):
    tree.cfg["clipboard"] = {"max_items": 3, "max_chars": 20}
    for t in ("one", "two", "three", "four"):
        cb.record(t)
    assert [t for _id, t, _c in cb.history()] == ["four", "three", "two"]
    assert cb.record("x" * 20) is True
    assert cb.record("y" * 21) is False                            # over max_chars: not stored (and not truncated)


def test_default_limits_are_50_items_and_5000_chars(tree):
    assert cb.max_items() == 50 and cb.max_chars() == 5000
    assert cb.record("w" + " " * 3 + "z" * 4990) is True
    assert cb.record("w " + "z" * 5000) is False


def test_paused_means_nothing_is_stored():
    cb.set_paused(True)
    assert cb.record("meeting notes") is False and cb.count() == 0
    cb.set_paused(False)
    assert cb.record("meeting notes") is True


def test_history_n_is_clamped_and_ordered_newest_first():
    for i in range(5):
        cb.record(f"c{i}")
    assert [t for _i, t, _c in cb.history(2)] == ["c4", "c3"]
    assert len(cb.history(0)) == 1 and len(cb.history(999)) == 5


# ------------------------------------------------------------------ the tools

def test_tool_flags_and_tiers():
    for name in ("clipboard_history", "clipboard_paste", "clipboard_pause", "clipboard_clear"):
        s = tools.get(name)
        assert s.group == "clipboard" and s.private is True and s.data_revealing is True, name
        assert s.mutates_files is False and s.outbound is False and s.path_args == ()
    assert [tools.get(n).tier.value for n in ("clipboard_history", "clipboard_paste", "clipboard_pause")] == ["safe"] * 3
    assert tools.get("clipboard_clear").tier.value == "confirm"
    assert tools.get("clipboard_paste").schema["function"]["parameters"]["properties"]["index"]["type"] == "integer"


def test_history_cloud_view_is_counts_only_and_local_view_has_the_text():
    cb.record("private note about the surprise party")
    cb.record("another thing I copied")
    r = call("clipboard_history", n=5)
    assert r.ok and r.cloud_view == "2 items, newest just now."
    assert "party" not in r.cloud_view and "copied" not in r.cloud_view
    assert "1. (just now) another thing I copied" in r.local_view and "2. (just now) private note about the surprise party" in r.local_view
    assert call("clipboard_history", n=1).cloud_view == "1 item, newest just now."


def test_history_says_so_when_empty_or_paused():
    assert call("clipboard_history").cloud_view == "The clipboard history is empty."
    cb.set_paused(True)
    assert "paused" in call("clipboard_history").cloud_view
    cb.set_paused(False)
    cb.record("something")
    cb.set_paused(True)
    assert call("clipboard_history").cloud_view.endswith("Recording is paused.")


def test_ago_wording():
    from datetime import datetime, timedelta

    now = datetime(2026, 10, 26, 12, 0, 0)
    for delta, text in ((10, "just now"), (150, "2 min ago"), (7200, "2 h ago"), (3 * 86400, "3 d ago")):
        assert cb._ago((now - timedelta(seconds=delta)).isoformat(), now) == text
    assert cb._ago("garbage") == "a while ago"


def test_long_items_are_previewed_in_the_listing_but_whole_in_the_store():
    big = "word " * 300
    cb.record(big)
    r = call("clipboard_history", n=1)
    assert "more characters" in r.local_view
    assert cb.history(1)[0][1] == big


def test_paste_ordering_one_is_newest_two_is_the_one_before(monkeypatch):
    for t in ("oldest", "middle", "newest"):
        cb.record(t)
    put = []
    monkeypatch.setattr(cb, "put_on_clipboard", lambda text, timeout=3.0: put.append(text) or True)
    assert call("clipboard_paste").ok and put == ["middle"]                    # default index is 2
    assert call("clipboard_paste", index=1).ok and put[-1] == "newest"
    assert call("clipboard_paste", index=3).ok and put[-1] == "oldest"


def test_paste_cloud_view_never_contains_the_text(monkeypatch):
    cb.record("my secret plan")
    cb.record("something newer")
    monkeypatch.setattr(cb, "put_on_clipboard", lambda text, timeout=3.0: True)
    r = call("clipboard_paste", index=2)
    assert "plan" not in r.cloud_view and "secret" not in r.cloud_view
    assert "Ctrl+V" in r.cloud_view


def test_paste_rejects_bad_indexes_and_reports_a_missing_clipboard(monkeypatch):
    assert not call("clipboard_paste", index=1).ok                              # empty history
    cb.record("only one")
    assert not call("clipboard_paste", index=2).ok and "only 1 item" in call("clipboard_paste", index=2).cloud_view
    assert not call("clipboard_paste", index=0).ok and not call("clipboard_paste", index=-3).ok
    r = call("clipboard_paste", index=1)                                        # no watcher running: nothing to write with
    assert not r.ok and "clipboard" in r.cloud_view


def test_pause_and_resume_tool():
    assert call("clipboard_pause").ok and cb.is_paused()
    assert call("clipboard_pause", paused=False).ok and not cb.is_paused()
    assert "paused" in call("clipboard_pause", paused=True).cloud_view


def test_clear_tool_deletes_everything():
    for t in ("a1", "b2", "c3"):
        cb.record(t)
    r = call("clipboard_clear")
    assert r.ok and "3 items" in r.cloud_view and cb.count() == 0
    assert call("clipboard_clear").cloud_view == "Cleared the clipboard history (0 items)."


# ------------------------------------------------------------------ the watcher (Qt offscreen)

def test_watcher_records_what_is_copied_and_obeys_the_filters(qapp):
    cb.start_watcher()
    assert cb.watcher_running()
    clip = qapp.clipboard()
    clip.setText("first thing")
    clip.setText("first thing")                                    # a repeat: dropped
    clip.setText("second thing")
    clip.setText("123456")                                         # one-time code: not stored
    clip.setText("gsk_" + "m" * 24)                                # API key: not stored
    clip.setText("hunter2hunter2")                                 # password-like: not stored
    assert [t for _i, t, _c in cb.history()] == ["second thing", "first thing"]


def test_watcher_ignores_clipboard_content_a_password_manager_excluded(qapp):
    from PySide6.QtCore import QMimeData

    cb.start_watcher()
    md = QMimeData()
    md.setText("an ordinary looking sentence from a password manager")
    md.setData('application/x-qt-windows-mime;value="ExcludeClipboardContentFromMonitorProcessing"', b"\x01\x00\x00\x00")
    qapp.clipboard().setMimeData(md)
    assert cb.count() == 0
    qapp.clipboard().setText("a normal copy afterwards")
    assert cb.count() == 1


def test_watcher_does_not_even_read_the_clipboard_while_paused(qapp, monkeypatch):
    cb.start_watcher()
    cb.set_paused(True)
    reads = []
    real = cb._excluded_by_source
    monkeypatch.setattr(cb, "_excluded_by_source", lambda m: reads.append(1) or real(m))
    qapp.clipboard().setText("copied while paused")
    assert reads == [] and cb.count() == 0
    cb.set_paused(False)
    qapp.clipboard().setText("copied after resuming")
    assert cb.count() == 1


def test_watcher_ignores_non_text_clipboard_content(qapp):
    from PySide6.QtCore import QMimeData
    from PySide6.QtGui import QImage

    cb.start_watcher()
    md = QMimeData()
    md.setImageData(QImage(4, 4, QImage.Format_RGB32))
    qapp.clipboard().setMimeData(md)
    assert cb.count() == 0


def test_putting_an_item_back_does_not_change_the_history_order(qapp):
    cb.start_watcher()
    for t in ("old thing", "newer thing", "newest thing"):
        qapp.clipboard().setText(t)
    assert cb.put_on_clipboard("newer thing") is True              # main thread: written directly
    assert qapp.clipboard().text() == "newer thing"
    assert [t for _i, t, _c in cb.history()] == ["newest thing", "newer thing", "old thing"]    # not re-recorded
    qapp.clipboard().setText("brand new")                          # a different copy afterwards is recorded again
    assert cb.history(1)[0][1] == "brand new"


def test_paste_tool_from_a_worker_thread_is_queued_onto_the_qt_thread(qapp):
    cb.start_watcher()
    for t in ("one", "two", "three"):
        qapp.clipboard().setText(t)
    r = run_in_thread(lambda: tools.get("clipboard_paste").fn(index=2), qapp)
    assert r.ok, r.cloud_view
    assert qapp.clipboard().text() == "two"
    assert [t for _i, t, _c in cb.history()] == ["three", "two", "one"]


def test_the_write_really_happens_on_the_main_thread(qapp):
    import threading

    cb.start_watcher()
    seen = []
    watcher = cb._watcher
    original = watcher.write
    watcher.write = lambda text: (seen.append(threading.current_thread() is threading.main_thread()), original(text))[1]
    cb.record("something to paste")
    cb.record("something newer")
    r = run_in_thread(lambda: tools.get("clipboard_paste").fn(index=2), qapp)
    assert r.ok and seen == [True]


def test_stop_watcher_stops_recording(qapp):
    cb.start_watcher()
    cb.start_watcher()                                             # idempotent
    qapp.clipboard().setText("while running")
    cb.stop_watcher()
    assert not cb.watcher_running()
    qapp.clipboard().setText("after stopping")
    assert [t for _i, t, _c in cb.history()] == ["while running"]
    cb.stop_watcher()                                              # twice is fine


def test_start_without_a_qt_application_is_a_logged_no_op(monkeypatch):
    from PySide6.QtGui import QGuiApplication

    monkeypatch.setattr(QGuiApplication, "instance", staticmethod(lambda: None))
    cb.start_watcher()
    assert not cb.watcher_running()
    assert cb.put_on_clipboard("anything") is False


# ------------------------------------------------------------------ through the real safety gate

async def test_local_history_runs_without_asking(tree):
    cb.record("something copied")
    res, card = await probe("clipboard_history", {"n": 3}, ctx("chat"))
    assert card is None and res.ok and res.cloud_view.startswith("1 item")


async def test_history_asked_from_the_phone_becomes_confirm_and_denial_means_it_never_ran(tree):
    cb.record("secret thing")
    res, card = await probe("clipboard_history", {"n": 3}, phone_ctx(), approve=False, via="phone", sender=4242)
    assert card is not None and card["tool"] == "clipboard_history" and card["source"] == "telegram"
    assert res.decision == "denied" and not res.ok and "secret" not in res.cloud_view
    res, card = await probe("clipboard_history", {"n": 3}, phone_ctx(), approve=True, via="phone", sender=4242)
    assert card is not None and res.ok and res.decision == "ran"


@pytest.mark.parametrize("name,args", [("clipboard_paste", {"index": 2}), ("clipboard_pause", {"paused": True})])
async def test_other_clipboard_tools_from_the_phone_also_need_approval(tree, name, args):
    cb.record("a")
    cb.record("b")
    res, card = await probe(name, args, phone_ctx(), approve=False, via="phone", sender=4242)
    assert card is not None and res.decision == "denied"
    assert cb.is_paused() is False


async def test_clear_is_confirm_tier_even_at_the_pc(tree):
    cb.record("keep me")
    res, card = await probe("clipboard_clear", {}, ctx("voice"), approve=False)
    assert card is not None and card["summary"].startswith("clipboard_clear(") and res.decision == "denied"
    assert cb.count() == 1                                         # denied: nothing was deleted
    res, card = await probe("clipboard_clear", {}, ctx("voice"), approve=True)
    assert card is not None and res.ok and cb.count() == 0


async def test_unknown_arguments_are_refused_by_the_gate(tree):
    res, card = await probe("clipboard_history", {"n": 3, "tier": "safe"}, ctx("chat"))
    assert card is None and res.decision == "refused"
    res, card = await probe("clipboard_paste", {"index": "two"}, ctx("chat"))
    assert res.decision == "refused"


# ------------------------------------------------------------------ main.py wiring (clipboard watcher + night controller)

def _wired(monkeypatch, real=("tools.clipboard", "tools.night")):
    import importlib
    from types import SimpleNamespace as NS

    import main
    from bus import NullBridge

    asked: list[str] = []

    def fake_import(name):
        asked.append(name)
        return importlib.import_module(name) if name in real else None

    monkeypatch.setattr(main, "_import_optional", fake_import)
    monkeypatch.setattr(main.config, "owner_id", lambda: 0)           # phone not configured: nothing reads the keyring
    comps = main.Components(NullBridge(), {}, NS(core=NS(tts_active=False), loop=None))
    comps.start_all()
    return comps, asked


def test_main_starts_the_watcher_and_night_after_the_mascot_and_stops_them_again(qapp, monkeypatch):
    import tools.night as night

    night.uninstall()
    comps, asked = _wired(monkeypatch)
    try:
        assert asked.index("mascot") < asked.index("tools.clipboard") < asked.index("tools.night") < asked.index("tts")
        assert [label for label, _stop in comps.started] == ["clipboard", "night"]
        assert cb.watcher_running() and night._controller is not None
    finally:
        comps.stop_all()
    assert not cb.watcher_running() and night._controller is None


def test_a_helper_that_fails_to_start_is_skipped_and_logged_and_the_rest_carry_on(qapp, monkeypatch, caplog):
    import tools.night as night

    night.uninstall()
    monkeypatch.setattr(cb, "start_watcher", lambda: (_ for _ in ()).throw(RuntimeError("no clipboard today")))
    with caplog.at_level("ERROR", logger="zynx.main"):
        comps, _ = _wired(monkeypatch)
    try:
        assert [label for label, _stop in comps.started] == ["night"]
        assert any("component clipboard failed to start; skipped" in r.getMessage() for r in caplog.records)
    finally:
        comps.stop_all()


def test_missing_helper_modules_are_just_skipped(qapp, monkeypatch):
    comps, asked = _wired(monkeypatch, real=())
    assert comps.started == [] and "tools.clipboard" in asked and "tools.night" in asked


def test_the_watcher_class_is_available_by_name_once_qt_is_wanted(qapp):
    cls = cb.ClipboardWatcher
    assert cls is cb.ClipboardWatcher and cls.__name__ == "ClipboardWatcher"
    cb.start_watcher()
    assert isinstance(cb._watcher, cls)
    with pytest.raises(AttributeError):
        cb.NotAThing  # noqa: B018 - the attribute lookup is the test
