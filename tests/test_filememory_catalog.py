"""File memory catalog: the folder walk, projects, secret and OneDrive rules, exact-copy hashes. """
from __future__ import annotations

import builtins
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from filememory import catalog  # noqa: E402
from filememory_common import fm_tree, write  # noqa: E402,F401  (fixture)


def do_scan(t, **kw):
    return catalog.scan([str(t.docs), str(t.dl)], protected=[str(t.zynx)], **kw)


def by_name(res):
    return {e.name: e for e in res.entries}


def test_scan_lists_files_with_kind_status_and_root(fm_tree):
    t = fm_tree
    write(t.docs / "Jobs" / "CV.pdf", "pdf-ish")
    write(t.docs / "notes.txt", "hello")
    write(t.dl / "photo.JPG", "img")
    write(t.dl / "setup.zip", "zip")
    write(t.dl / "song.mp3", "mp3")
    res = do_scan(t)
    e = by_name(res)
    assert e["CV.pdf"].kind == "doc" and e["CV.pdf"].status == "pending" and e["CV.pdf"].ext == "pdf"
    assert e["CV.pdf"].root == str(t.docs) and e["CV.pdf"].path == str(t.docs / "Jobs" / "CV.pdf")
    assert e["CV.pdf"].size == len("pdf-ish") and e["CV.pdf"].mtime_ns > 0
    assert e["notes.txt"].status == "pending"
    assert e["photo.JPG"].kind == "image" and e["photo.JPG"].status == "ok"      # by name only: never read
    assert e["setup.zip"].kind == "archive" and e["song.mp3"].kind == "media"
    assert res.state.complete and not res.state.truncated


def test_skips_hidden_vendor_zynx_lock_and_partial_files(fm_tree):
    t = fm_tree
    write(t.docs / ".git" / "config.txt")
    write(t.docs / "node_modules" / "a.txt")
    write(t.docs / ".hidden" / "b.txt")
    write(t.docs / "$RECYCLE.BIN" / "c.txt")
    write(t.zynx / "data" / "audit.txt")
    write(t.zynx / "secret_plan.txt")
    write(t.docs / "~$locked.docx")
    write(t.dl / "movie.crdownload")
    write(t.dl / "desktop.ini")
    write(t.docs / "keep.txt")
    assert sorted(by_name(do_scan(t))) == ["keep.txt"]


def test_does_not_follow_junctions_or_symlinks(fm_tree):
    t = fm_tree
    write(t.outside / "escaped.txt")
    link = t.docs / "link_out"
    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(t.outside)], capture_output=True)
    if r.returncode != 0 or not link.exists():
        pytest.skip("cannot create a directory junction here")
    try:
        assert "escaped.txt" not in by_name(do_scan(t))
    finally:
        os.rmdir(link)


def test_exclude_folder_is_not_walked(fm_tree):
    t = fm_tree
    write(t.docs / "Private" / "a.txt")
    write(t.docs / "Public" / "b.txt")
    res = do_scan(t, exclude=[str(t.docs / "Private")])
    assert sorted(by_name(res)) == ["b.txt"]


def test_secret_looking_files_are_catalogued_as_secret_and_never_pending(fm_tree):
    t = fm_tree
    write(t.docs / ".env", "API_KEY=abc")
    write(t.docs / "my_password.txt", "hunter2")
    write(t.docs / "server.pem", "-----BEGIN PRIVATE KEY-----")
    write(t.docs / "Passwords" / "bank.xlsx", "x")           # a secret-named FOLDER makes everything below it secret
    write(t.docs / "plan.txt", "ok")
    e = by_name(do_scan(t))
    for n in (".env", "my_password.txt", "server.pem", "bank.xlsx"):
        assert e[n].status == "secret", n
    assert e["plan.txt"].status == "pending"


def test_onedrive_online_only_files_are_skipped_not_pulled_down(fm_tree, monkeypatch):
    t = fm_tree
    write(t.docs / "cloud_cv.pdf", "x" * 10)
    write(t.docs / "local_cv.pdf", "x" * 10)
    real = catalog._attrs
    monkeypatch.setattr(catalog, "_attrs", lambda entry, st: catalog.FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
                        if entry.name == "cloud_cv.pdf" else real(entry, st))
    e = by_name(do_scan(t))
    assert e["cloud_cv.pdf"].status == "skipped" and e["cloud_cv.pdf"].note == "offline"
    assert e["local_cv.pdf"].status == "pending"
    for flag in (catalog.FILE_ATTRIBUTE_OFFLINE, catalog.FILE_ATTRIBUTE_RECALL_ON_OPEN):
        monkeypatch.setattr(catalog, "_attrs", lambda entry, st, f=flag: f)
        assert all(x.status == "skipped" for x in do_scan(t).entries)


def test_scanning_documents_opens_no_file(fm_tree, monkeypatch):
    t = fm_tree
    write(t.docs / "a.pdf")
    write(t.docs / "b.txt")
    write(t.dl / "c.png")
    monkeypatch.setattr(builtins, "open", lambda *a, **k: (_ for _ in ()).throw(AssertionError("scan opened a file")))
    assert len(do_scan(t).entries) == 3


def test_code_folder_becomes_one_project_and_nothing_below_is_listed(fm_tree):
    t = fm_tree
    proj = t.docs / "Code" / "chatbot"
    write(proj / "README.md", "# Chatbot\n" + "word " * 1000)
    write(proj / "pyproject.toml", "[project]")
    write(proj / "src" / "main.py", "print(1)")
    write(proj / "src" / "util.py", "x = 1")
    write(proj / "web" / "app.js", "1")
    write(proj / "docs" / "design.pdf", "pdf")                       # a document inside a project is NOT catalogued
    write(proj / "node_modules" / "x.js", "1")
    write(t.docs / "Code" / "loose.txt", "1")
    res = do_scan(t)
    assert [p.name for p in res.projects] == ["chatbot"]
    p = res.projects[0]
    assert p.path == str(proj) and p.root == str(t.docs) and "pyproject.toml" in p.markers
    assert p.langs == {"Python": 2, "JavaScript": 1}
    assert len(p.readme.encode()) == catalog.README_BYTES and p.readme.startswith("# Chatbot")
    assert {"README.md", "pyproject.toml", "src", "web"} <= set(p.names)
    assert sorted(by_name(res)) == ["loose.txt"]


@pytest.mark.parametrize("marker", [".git", "package.json", "requirements.txt", "app.sln", "Cargo.toml", "go.mod", "pom.xml",
                                    "build.gradle", "CMakeLists.txt"])
def test_every_code_marker_makes_a_project(fm_tree, marker):
    t = fm_tree
    p = t.docs / "thing"
    if marker == ".git":
        (p / ".git").mkdir(parents=True)
    else:
        write(p / marker, "x")
    write(p / "inside.txt")
    res = do_scan(t)
    assert [x.name for x in res.projects] == ["thing"] and not res.entries


def test_the_root_itself_is_never_collapsed_into_a_project(fm_tree):
    t = fm_tree
    write(t.docs / "requirements.txt", "x")
    write(t.docs / "a.txt")
    res = do_scan(t)
    assert not res.projects and "a.txt" in by_name(res)


def test_caps_truncate_and_forbid_purging(fm_tree):
    t = fm_tree
    for i in range(20):
        write(t.docs / f"f{i}.txt")
    res = do_scan(t, max_files=5)
    assert res.state.truncated and not res.state.complete and len(res.entries) <= 5

    ticks = iter(range(1000))
    res = do_scan(t, seconds=3, clock=lambda: next(ticks))          # a fake clock: every call is one "second"
    assert res.state.truncated and len(res.entries) < 20


def test_unreadable_root_is_not_complete(fm_tree, tmp_path):
    res = catalog.scan([str(tmp_path / "missing"), str(fm_tree.docs)], protected=[str(fm_tree.zynx)])
    assert res.state.root_errors == 1 and not res.state.complete


def test_scan_iter_is_resumable(fm_tree):
    t = fm_tree
    for i in range(10):
        write(t.docs / f"f{i}.txt")
    state = catalog.ScanState()
    gen = catalog.scan_iter([str(t.docs)], state, protected=[str(t.zynx)])
    first = [next(gen) for _ in range(3)]
    rest = list(gen)
    assert len(first) + len(rest) == 10 and state.complete


def test_big_and_empty_documents_are_skipped(fm_tree, monkeypatch):
    t = fm_tree
    write(t.docs / "big.pdf", "x" * 50)
    write(t.docs / "empty.pdf", "")
    write(t.docs / "ok.pdf", "xx")
    monkeypatch.setattr(catalog, "MAX_FILE_BYTES", 10)
    e = by_name(do_scan(t))
    assert e["big.pdf"].status == "skipped" and e["big.pdf"].note == "too big"
    assert e["empty.pdf"].status == "skipped" and e["empty.pdf"].note == "empty"
    assert e["ok.pdf"].status == "pending"


def test_content_hash_counts_exact_copies_once_and_tells_different_files_apart(fm_tree):
    t = fm_tree
    a, b = write(t.docs / "a.txt", "same bytes"), write(t.dl / "a (1).txt", "same bytes")
    c = write(t.dl / "c.txt", "diff bytes!")                       # same length, different content
    ha, hb, hc = (catalog.content_hash(str(p)) for p in (a, b, c))
    assert ha == hb and ha != hc and len(ha) == 40
    assert catalog.content_hash(str(t.docs / "missing.txt")) is None


def test_big_files_hash_only_their_two_ends(fm_tree, monkeypatch):
    t = fm_tree
    monkeypatch.setattr(catalog, "FULL_HASH_MAX", 100)
    monkeypatch.setattr(catalog, "HASH_PART", 10)
    body = b"A" * 10 + b"M" * 200 + b"Z" * 10
    p1, p2 = t.docs / "x1.bin", t.dl / "x2.bin"
    p1.write_bytes(body)
    p2.write_bytes(body[:100] + b"Q" + body[101:])                # differs only in the unread middle
    p3 = t.dl / "x3.bin"
    p3.write_bytes(b"B" + body[1:])                               # differs in the first bytes
    assert catalog.content_hash(str(p1)) == catalog.content_hash(str(p2))
    assert catalog.content_hash(str(p1)) != catalog.content_hash(str(p3))
