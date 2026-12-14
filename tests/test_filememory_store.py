"""File memory store: schema, migrations, corruption, purge, privacy of the index file, the singleton. """
from __future__ import annotations

import sqlite3
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import filememory  # noqa: E402
from filememory import extract, store as store_mod  # noqa: E402
from filememory.catalog import Entry, ProjectEntry  # noqa: E402
from filememory.store import LATEST, Store  # noqa: E402
from filememory_common import CANARY, fm_tree, write  # noqa: E402,F401  (fixture)


def entry(root: Path, name: str, size: int = 10, mtime: int = 1, status: str = "pending", kind: str = "doc",
          attrs: int = 0, sub: Path | None = None) -> Entry:
    return Entry(str((sub or root) / name), name, name.rsplit(".", 1)[-1], size, mtime, attrs, kind, str(root), status)


def put_text(st: Store, h: str, text: str, ext: str = "txt") -> None:
    ex = extract.Extracted(text, 1, len(text), "text")
    st.save_blob(h, ext, ex, extract.chunk_text(text))


@pytest.fixture
def st(fm_tree):
    s = Store(fm_tree.index_db)
    yield s
    s.close()


def row(st: Store, name: str):
    return next(e for e in st.snapshot() if e.name == name)


# ------------------------------------------------------------------ schema and migrations

def test_fresh_database_has_the_designed_schema_wal_and_fts(st):
    st.get_meta("x")
    con = sqlite3.connect(st.path)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")}
    assert {"files", "blobs", "chunks", "chunks_fts", "vectors", "projects", "aliases", "meta"} <= tables
    assert con.execute("PRAGMA user_version").fetchone()[0] == LATEST == 2
    assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    sql = con.execute("SELECT sql FROM sqlite_master WHERE name='chunks_fts'").fetchone()[0]
    assert "content=''" in sql and "contentless_delete=1" in sql and "porter" in sql
    cols = {r[1] for r in con.execute("PRAGMA table_info(files)")}
    assert {"id", "path", "root", "size", "mtime_ns", "attrs", "kind", "blob", "project_id", "seen_scan", "status"} <= cols
    con.close()
    assert st.fts_ok


def test_vectors_table_exists_but_nothing_writes_to_it(st, fm_tree):
    put_text(st, "h1", "some words here")
    with st._read() as con:
        assert con.execute("SELECT count(*) FROM vectors").fetchone()[0] == 0


def test_version_zero_database_is_migrated_and_keeps_its_data(fm_tree):
    legacy = sqlite3.connect(fm_tree.index_db)
    legacy.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL)")
    legacy.execute("INSERT INTO files(path) VALUES ('C:/old/a.pdf')")
    legacy.execute("CREATE TABLE aliases (phrase TEXT, blob TEXT, PRIMARY KEY (phrase, blob))")
    legacy.execute("INSERT INTO aliases VALUES ('cyber cv', 'abc123')")
    legacy.commit()
    assert legacy.execute("PRAGMA user_version").fetchone()[0] == 0
    legacy.close()
    s = Store(fm_tree.index_db)
    try:
        assert s.aliases() == [("cyber cv", "abc123", 1)]               # kept, with a default for the new column
        with s._read() as con:
            assert con.execute("PRAGMA user_version").fetchone()[0] == LATEST
            cols = {r[1] for r in con.execute("PRAGMA table_info(files)")}
            assert {"root", "size", "mtime_ns", "attrs", "kind", "blob", "status", "seen_scan"} <= cols
            assert con.execute("SELECT path, status FROM files").fetchall() == [("C:/old/a.pdf", "pending")]
        assert not fm_tree.index_db.with_name("index.db.bad").exists()   # an old file is upgraded, not thrown away
    finally:
        s.close()


def test_migrate_is_idempotent_and_runs_each_step_once(fm_tree):
    con = sqlite3.connect(fm_tree.index_db, isolation_level=None)
    assert store_mod.migrate(con) == LATEST
    assert store_mod.migrate(con) == LATEST
    con.close()


def test_a_database_from_a_newer_zynx_is_set_aside_not_misread(fm_tree):
    con = sqlite3.connect(fm_tree.index_db)
    con.execute("CREATE TABLE future (x)")
    con.execute(f"PRAGMA user_version = {LATEST + 5}")
    con.commit()
    con.close()
    s = Store(fm_tree.index_db)
    try:
        assert s.status()["version"] == LATEST and s.rebuilt == 1
        assert fm_tree.index_db.with_name("index.db.bad").exists()
    finally:
        s.close()


# ------------------------------------------------------------------ corruption

def test_corrupt_database_is_rebuilt_and_the_bad_file_is_kept(fm_tree):
    fm_tree.index_db.write_bytes(b"this is not an sqlite database " * 200)
    s = Store(fm_tree.index_db)
    try:
        assert s.status()["catalogued"] == 0 and s.rebuilt == 1            # opened fine, empty, usable
        assert fm_tree.index_db.with_name("index.db.bad").read_bytes().startswith(b"this is not")
        s.apply_scan([entry(fm_tree.docs, "a.txt")], [], roots=[str(fm_tree.docs)], complete=True)
        assert len(s.snapshot()) == 1
    finally:
        s.close()


def test_damaged_pages_fail_quick_check_and_are_rebuilt(fm_tree):
    s = Store(fm_tree.index_db)
    s.apply_scan([entry(fm_tree.docs, f"f{i}.txt") for i in range(300)], [], roots=[str(fm_tree.docs)], complete=True)
    s.close()
    size = fm_tree.index_db.stat().st_size
    data = bytearray(fm_tree.index_db.read_bytes())
    for i in range(4096 * 2, min(len(data), 4096 * 6)):                    # trample a few middle pages
        data[i] = 0xAB
    fm_tree.index_db.write_bytes(bytes(data))
    assert size > 4096 * 6
    s2 = Store(fm_tree.index_db)
    try:
        s2.status()
        assert s2.rebuilt == 1 and fm_tree.index_db.with_name("index.db.bad").exists()
    finally:
        s2.close()


def test_learned_aliases_are_salvaged_when_the_rest_is_replaced(fm_tree):
    s = Store(fm_tree.index_db)
    s.record_alias("cyber cv", ["hash1"])
    s.close()
    s2 = Store(fm_tree.index_db)
    try:
        s2.status()
        s2.close()                                                          # open() closes its handle before moving a file
        con = s2._replace_damaged(sqlite3.DatabaseError("pretend"))        # what open does on a failed quick_check
        con.close()
        s2._con = None
        assert s2.aliases() == [("cyber cv", "hash1", 1)]
        assert fm_tree.index_db.with_name("index.db.bad").exists()
    finally:
        s2.close()


# ------------------------------------------------------------------ catalog changes and purge

def test_apply_scan_adds_keeps_changes_and_purges(st, fm_tree):
    d, roots = fm_tree.docs, [str(fm_tree.docs)]
    r = st.apply_scan([entry(d, "a.pdf"), entry(d, "b.pdf")], [], roots=roots, complete=True)
    assert (r.new, r.changed, r.removed) == (2, 0, 0)
    a = row(st, "a.pdf")
    st.link(a.id, None, "ok")
    r = st.apply_scan([entry(d, "a.pdf"), entry(d, "b.pdf")], [], roots=roots, complete=True)
    assert (r.new, r.changed, r.removed) == (0, 0, 0) and row(st, "a.pdf").status == "ok"      # unchanged: left alone
    r = st.apply_scan([entry(d, "a.pdf", size=99, mtime=7)], [], roots=roots, complete=True)
    assert (r.new, r.changed, r.removed) == (0, 1, 1)                                         # changed again, b.pdf gone
    a2 = row(st, "a.pdf")
    assert a2.status == "pending" and a2.blob is None and a2.size == 99 and a2.id == a.id
    assert [e.name for e in st.snapshot()] == ["a.pdf"]


def test_a_trashed_or_moved_file_is_purged_with_its_text_at_the_next_scan(st, fm_tree):
    d, roots = fm_tree.docs, [str(fm_tree.docs)]
    st.apply_scan([entry(d, "cv.pdf")], [], roots=roots, complete=True)
    f = row(st, "cv.pdf")
    put_text(st, "hash-cv", "cybersecurity analyst resume")
    st.link(f.id, "hash-cv", "ok")
    assert st.fts_blobs('"cybersecurity"') == {"hash-cv": pytest.approx(st.fts_blobs('"cybersecurity"')["hash-cv"])}
    st.apply_scan([entry(d, "moved_elsewhere.pdf")], [], roots=roots, complete=True)       # cv.pdf is no longer there
    assert [e.name for e in st.snapshot()] == ["moved_elsewhere.pdf"]
    assert st.fts_blobs('"cybersecurity"') == {}
    with st._read() as con:
        for t in ("blobs", "chunks", "chunks_fts_docsize"):
            assert con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] == 0, t


def test_an_incomplete_scan_never_purges_unseen_files(st, fm_tree):
    d, roots = fm_tree.docs, [str(fm_tree.docs)]
    st.apply_scan([entry(d, "a.txt"), entry(d, "b.txt")], [], roots=roots, complete=True)
    st.apply_scan([entry(d, "a.txt")], [], roots=roots, complete=False)                     # a time cap cut the walk short
    assert {e.name for e in st.snapshot()} == {"a.txt", "b.txt"}


def test_files_of_a_folder_removed_from_the_roots_are_purged(st, fm_tree):
    st.apply_scan([entry(fm_tree.docs, "a.txt"), entry(fm_tree.dl, "b.txt")], [], roots=[str(fm_tree.docs), str(fm_tree.dl)],
                  complete=False)
    st.apply_scan([entry(fm_tree.docs, "a.txt")], [], roots=[str(fm_tree.docs)], complete=False)
    assert [e.name for e in st.snapshot()] == ["a.txt"]


def test_exact_copies_share_one_blob_and_survive_until_the_last_copy_goes(st, fm_tree):
    d, dl = fm_tree.docs, fm_tree.dl
    roots = [str(d), str(dl)]
    st.apply_scan([entry(d, "cv.pdf"), entry(dl, "cv.pdf")], [], roots=roots, complete=True)
    put_text(st, "h", "shared words about kubernetes")
    for e in st.snapshot():
        st.link(e.id, "h", "ok")
    st.apply_scan([entry(d, "cv.pdf")], [], roots=roots, complete=True)                   # the Downloads copy is deleted
    assert "h" in st.fts_blobs('"kubernetes"')
    st.apply_scan([], [], roots=roots, complete=True)
    assert st.fts_blobs('"kubernetes"') == {}


def test_a_bad_file_is_marked_error_once_and_not_retried_until_it_changes(st, fm_tree):
    d, roots = fm_tree.docs, [str(fm_tree.docs)]
    st.apply_scan([entry(d, "bad.pdf")], [], roots=roots, complete=True)
    st.link(row(st, "bad.pdf").id, None, "error", "PdfReadError")
    for _ in range(3):
        st.apply_scan([entry(d, "bad.pdf")], [], roots=roots, complete=True)
    assert st.next_pending() is None and st.status()["errors"] == 1 and row(st, "bad.pdf").note == "PdfReadError"
    st.apply_scan([entry(d, "bad.pdf", mtime=99)], [], roots=roots, complete=True)           # the file was replaced
    assert st.next_pending() is not None and st.status()["errors"] == 0


def test_online_again_makes_a_skipped_file_pending(st, fm_tree):
    d, roots = fm_tree.docs, [str(fm_tree.docs)]
    off = Entry(str(d / "c.pdf"), "c.pdf", "pdf", 10, 1, 0x400000, "doc", str(d), "skipped", "offline")
    st.apply_scan([off], [], roots=roots, complete=True)
    assert st.next_pending() is None
    st.apply_scan([entry(d, "c.pdf")], [], roots=roots, complete=True)                       # same size and date, attrs differ
    assert st.next_pending() is not None


def test_forget_folder_purges_at_once_and_stays_excluded(st, fm_tree):
    d, roots = fm_tree.docs, [str(fm_tree.docs)]
    sub = d / "Private"
    st.apply_scan([entry(d, "x.txt", sub=sub), entry(d, "y.txt", sub=sub / "deeper"), entry(d, "keep.txt")], [], roots=roots,
                  complete=True)
    put_text(st, "hx", "banana secrets")
    st.link(row(st, "x.txt").id, "hx", "ok")
    assert st.forget_folder(sub) == 2
    assert [e.name for e in st.snapshot()] == ["keep.txt"] and st.fts_blobs('"banana"') == {}
    assert len(st.excluded()) == 1
    # a scan that (wrongly) still reports the folder is cleaned by the exclusion list
    st.apply_scan([entry(d, "x.txt", sub=sub), entry(d, "keep.txt")], [], roots=roots, complete=False, exclude=st.excluded())
    assert [e.name for e in st.snapshot()] == ["keep.txt"]


def test_extractor_upgrade_requeues_documents_lazily(st, fm_tree, monkeypatch):
    d, roots = fm_tree.docs, [str(fm_tree.docs)]
    st.apply_scan([entry(d, "a.txt")], [], roots=roots, complete=True)
    st.link(row(st, "a.txt").id, None, "ok")
    monkeypatch.setattr(extract, "EXTRACTOR_VER", extract.EXTRACTOR_VER + 1)
    st.apply_scan([entry(d, "a.txt")], [], roots=roots, complete=True)
    assert row(st, "a.txt").status == "pending"


def test_projects_are_stored_searchable_and_dropped_when_gone(st, fm_tree):
    d, roots = fm_tree.docs, [str(fm_tree.docs)]
    p = ProjectEntry(str(d / "chatbot"), "chatbot", str(d), ["pyproject.toml"], {"Python": 4}, "A telegram assistant for kubernetes",
                     ["src", "README.md"], 5)
    st.apply_scan([], [p], roots=roots, complete=True)
    (proj,) = st.projects()
    assert proj["name"] == "chatbot" and proj["langs"] == {"Python": 4} and proj["blob"].startswith("proj:")
    assert proj["blob"] in st.fts_blobs('"kubernetes"')
    st.apply_scan([], [p], roots=roots, complete=True)                                         # unchanged: still one
    assert len(st.projects()) == 1
    st.apply_scan([], [], roots=roots, complete=True)
    assert st.projects() == [] and st.fts_blobs('"kubernetes"') == {}


def test_aliases_count_picks(st):
    st.record_alias("cyber cv", ["h1", "path:x"])
    st.record_alias("cyber cv", ["h1"])
    assert sorted(st.aliases()) == [("cyber cv", "h1", 2), ("cyber cv", "path:x", 1)]


def test_rebuild_forgets_files_and_text_but_keeps_aliases_and_exclusions(st, fm_tree):
    d, roots = fm_tree.docs, [str(fm_tree.docs)]
    st.apply_scan([entry(d, "a.txt")], [], roots=roots, complete=True)
    put_text(st, "h", "lemon words")
    st.link(row(st, "a.txt").id, "h", "ok")
    st.record_alias("lemon", ["h"])
    st.forget_folder(d / "Nope")
    st.rebuild()
    s = st.status()
    assert s["catalogued"] == 0 and s["chunks"] == 0 and s["last_scan"] is None
    assert st.fts_blobs('"lemon"') == {} and st.aliases() == [("lemon", "h", 1)] and len(st.excluded()) == 1


def test_status_reports_counts_and_size(st, fm_tree):
    d, roots = fm_tree.docs, [str(fm_tree.docs)]
    st.apply_scan([entry(d, "a.pdf"), entry(d, "b.pdf", status="skipped"), entry(d, "p.txt", status="secret"),
                   entry(d, "i.png", kind="image", status="ok")], [], roots=roots, complete=True)
    a = row(st, "a.pdf")
    put_text(st, "h", "words")
    st.link(a.id, "h", "ok")
    s = st.status()
    assert (s["catalogued"], s["indexed"], s["waiting"], s["errors"], s["skipped"], s["secret"]) == (4, 1, 0, 0, 1, 1)
    assert s["chunks"] == 1 and s["last_scan"] and s["db_bytes"] > 0 and s["fts"] and s["version"] == LATEST


# ------------------------------------------------------------------ privacy of the index file

def test_the_index_file_never_holds_your_sentences(st, fm_tree):
    """The full-text table is contentless: no column, shadow table or byte of index.db holds the original text."""
    d = fm_tree.docs
    st.apply_scan([entry(d, "cv.pdf")], [], roots=[str(d)], complete=True)
    put_text(st, "h", f"Header. {CANARY}. Footer.")
    st.link(row(st, "cv.pdf").id, "h", "ok")
    assert "h" in st.fts_blobs('"cybersecurity"')                                   # searchable
    assert "h" in st.fts_blobs('"canary" AND "quokka"')
    with st._read() as con:
        for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            for r in con.execute(f'SELECT * FROM "{t}"'):
                for v in r:
                    blob = v if isinstance(v, bytes) else str(v).encode("utf-8", "ignore")
                    assert CANARY.encode() not in blob and b"quokka canary" not in blob, t
        assert "text" not in {c[1] for c in con.execute("PRAGMA table_info(chunks)")}
    st.close()
    for f in fm_tree.data.glob("index.db*"):
        raw = f.read_bytes()
        assert CANARY.encode() not in raw and b"Zebra quokka canary" not in raw and b"confidential sentence" not in raw, f.name


def test_the_fts_index_has_no_word_positions(st):
    """detail=column: words are indexed per chunk, not by position, so a sentence cannot be rebuilt in order."""
    with st._read() as con:
        sql = con.execute("SELECT sql FROM sqlite_master WHERE name='chunks_fts'").fetchone()[0]
    assert "detail=column" in sql


# ------------------------------------------------------------------ connection handling

def test_close_releases_the_file_and_reopens_on_demand(st, fm_tree):
    st.get_meta("a")
    assert st.is_open
    st.close()
    assert not st.is_open and not list(fm_tree.data.glob("index.db-wal"))
    st.set_meta("k", "v")
    assert st.is_open and st.get_meta("k") == "v"


def test_one_store_is_safe_across_threads(st, fm_tree):
    d, roots = fm_tree.docs, [str(fm_tree.docs)]
    st.apply_scan([entry(d, f"f{i}.txt") for i in range(50)], [], roots=roots, complete=True)
    errors: list[BaseException] = []

    def reader():
        try:
            for _ in range(30):
                st.snapshot()
                st.status()
        except BaseException as e:                                       # noqa: BLE001
            errors.append(e)

    def writer():
        try:
            for i in range(10):
                st.apply_scan([entry(d, f"f{j}.txt", mtime=i) for j in range(50)], [], roots=roots, complete=True)
        except BaseException as e:                                       # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=reader) for _ in range(3)] + [threading.Thread(target=writer)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors


# ------------------------------------------------------------------ the singleton

def test_get_returns_one_instance_and_follows_data_dir(fm_tree, monkeypatch, tmp_path):
    import config

    a = filememory.get()
    assert filememory.get() is a and a.path == fm_tree.index_db
    other = tmp_path / "other_data"
    monkeypatch.setattr(config, "DATA_DIR", other)
    b = filememory.get()
    assert b is not a and b.path == other / "index.db"
    filememory.reset_for_tests()
    assert filememory.get() is not b


def test_importing_the_package_loads_nothing_heavy():
    import subprocess

    code = ("import sys; import filememory; "
            "bad = [m for m in ('sqlite3','pypdf','openpyxl','docx','psutil','filememory.store','filememory.search') if m in sys.modules]; "
            "print(','.join(bad))")
    out = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); {code}"],
                         capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "", out.stdout + out.stderr
