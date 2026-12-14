"""File memory hardening: secret FOLDERS, online-only (OneDrive) files, query caps, weak "guess" results, slow PDF pages and
slow re-reads. One test per entry point that can open, list or read a file. Synthetic trees only. """
from __future__ import annotations

import builtins
import logging
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from filememory import catalog, extract, indexer, names, search as S  # noqa: E402
from filememory.catalog import Entry  # noqa: E402
from filememory_common import CANARY, fm, fm_sem, fm_tree, make_pdf, write  # noqa: E402,F401

OFFLINE = catalog.FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
WORDS = "zorblax quillfeather identification"


def names_of(res):
    return [h.name for h in res.hits]


def spy_extraction(monkeypatch) -> list[str]:
    calls: list[str] = []
    real = extract.Extraction

    class Spy(real):
        def __init__(self, path, *a, **k):
            calls.append(str(path))
            super().__init__(path, *a, **k)

    monkeypatch.setattr(extract, "Extraction", Spy)
    return calls


def spy_hash(monkeypatch) -> list[str]:
    hashed: list[str] = []
    real = catalog.content_hash
    monkeypatch.setattr(catalog, "content_hash", lambda p, size=None: (hashed.append(str(p)), real(p, size))[1])
    return hashed


def spy_open(monkeypatch) -> list[str]:
    opened: list[str] = []
    real = builtins.open
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (opened.append(str(f)), real(f, *a, **k))[1])
    return opened


def secret_tree(t):
    """A normal file and the same kind of file below folders whose names look like they hold secrets."""
    write(t.docs / "passwords" / "notes.txt", f"{CANARY} {WORDS}")
    write(t.docs / "Work" / "My Secrets" / "deeper" / "plan.txt", f"{CANARY} {WORDS} plan")
    write(t.docs / "Work" / "api_keys_old" / "readme_first.txt", f"{CANARY} {WORDS}")
    write(t.docs / "Work" / "notes.txt", f"ordinary notes about {WORDS}")


# ------------------------------------------------------------------ names.secret_path

def test_secret_path_looks_at_the_name_and_every_folder_below_the_root_only():
    root = str(Path("C:/Users/x/Documents"))
    p = lambda *parts: str(Path(root, *parts))                                  # noqa: E731
    assert names.secret_path(p("passwords", "notes.txt"), [root])
    assert names.secret_path(p("Work", "My Secrets", "deeper", "plan.txt"), [root])
    assert names.secret_path(p("Work", "API_Keys_old", "a.txt"), [root])
    assert names.secret_path(p("Work", "token cache", "a.txt"), [root])
    assert names.secret_path(p("Work", "my_password.txt"), [root])                # the file name itself
    assert names.secret_path(p("PASSWORDS", "x.txt"), [root])                     # any case
    assert not names.secret_path(p("Work", "notes.txt"), [root])
    assert not names.secret_path(str(Path("C:/Users/password-admin/Documents/Work/notes.txt")),
                                 [str(Path("C:/Users/password-admin/Documents"))])        # above the root: not counted
    assert not names.secret_path(str(Path("C:/Users/x/passwords/Work/a.txt")), [str(Path("C:/Users/x/passwords"))])   # the root itself
    assert not names.secret_path(str(Path("C:/elsewhere/passwords/notes.txt")), [root])                      # under no root: name only
    assert names.secret_path(str(Path("C:/elsewhere/.env")), [root])
    assert names.secret_path(p("Work", "x", "a.txt"), [str(Path(root, "Work", "x")), root]) is False
    assert names.secret_path(p("passwords", "x", "a.txt"), [str(Path(root, "passwords")), root])    # ANY root that sees it counts


def test_the_cataloguer_and_secret_path_agree_on_every_file_of_a_tree(fm_tree):
    t = fm_tree
    secret_tree(t)
    write(t.docs / "plain.txt")
    write(t.dl / "token_dump" / "a.txt")
    write(t.dl / "ok" / "b.txt")
    write(t.dl / "ok" / ".env")
    roots = [str(t.docs), str(t.dl)]
    res = catalog.scan(roots, protected=[str(t.zynx)])
    assert res.entries
    for e in res.entries:
        assert (e.status == "secret") == names.secret_path(e.path, roots), e.path


# ------------------------------------------------------------------ entry point: cataloguer + indexer (text pass)

def test_a_secret_folder_is_catalogued_by_name_only_and_never_indexed(fm_tree, fm, monkeypatch):
    secret_tree(fm_tree)
    calls = spy_extraction(monkeypatch)
    hashed = spy_hash(monkeypatch)
    fm.index_now(30)
    rows = {r.path: r for r in fm.store.snapshot()}
    secret = [r for r in rows.values() if r.status == "secret"]
    assert sorted(r.name for r in secret) == ["notes.txt", "plan.txt", "readme_first.txt"] and all(r.blob is None for r in secret)
    assert [Path(c).name for c in calls] == ["notes.txt"] and "Work" in calls[0] and "passwords" not in calls[0]
    assert all("passwords" not in h and "Secrets" not in h and "api_keys" not in h for h in hashed)
    assert fm.store.fts_blobs('"zorblax"') and len(fm.store.fts_blobs('"zorblax"')) == 1        # only the ordinary notes
    assert fm.store.fts_blobs('"quillfeather"') and fm.store.fts_blobs('"canary"') == {}
    assert fm.status()["secret"] == 3 and fm.status()["indexed"] == 1


def test_the_indexer_stops_at_the_door_even_for_a_row_that_was_wrongly_pending(fm_tree, fm, monkeypatch):
    f = write(fm_tree.docs / "passwords" / "late.txt", f"{CANARY} {WORDS}")
    st = f.stat()
    fm.store.apply_scan([Entry(str(f), "late.txt", "txt", st.st_size, st.st_mtime_ns, 0, "doc", str(fm_tree.docs), "pending")],
                        [], roots=[str(fm_tree.docs), str(fm_tree.dl)], complete=False)
    calls = spy_extraction(monkeypatch)
    hashed = spy_hash(monkeypatch)
    opened = spy_open(monkeypatch)
    fm.indexer.run_once(500)
    assert [r.status for r in fm.store.snapshot() if r.name == "late.txt"] == ["secret"]
    assert not calls and not hashed and not [o for o in opened if o.endswith("late.txt")]


# ------------------------------------------------------------------ entry point: the embedding pass

def test_the_vector_pass_never_re_reads_a_file_in_a_secret_folder(fm_tree, fm_sem, monkeypatch):
    fm = fm_sem
    f = write(fm_tree.docs / "passwords" / "notes.txt", f"{WORDS} and some more words")
    write(fm_tree.docs / "plain.txt", "ordinary words here")
    fm.index_now(30)
    row = next(r for r in fm.store.snapshot() if r.name == "notes.txt")
    text = f"{WORDS} and some more words"
    fm.store.save_blob("hx", "txt", extract.Extracted(text, 1, len(text), "t"), extract.chunk_text(text))
    fm.store.link(row.id, "hx", "ok")                                        # (wrongly) a text blob behind a secret path
    calls = spy_extraction(monkeypatch)
    opened = spy_open(monkeypatch)
    fm.index_now(30)
    assert not [c for c in calls if "passwords" in c] and not [o for o in opened if "passwords" in o]
    with fm.store._read() as con:
        assert con.execute("SELECT count(*) FROM vectors v JOIN chunks c ON c.id=v.chunk_id WHERE c.blob='hx'").fetchone()[0] == 0
    assert f.exists()


def test_the_vector_pass_never_re_reads_an_online_only_file(fm_tree, fm_sem, monkeypatch):
    fm = fm_sem
    f = write(fm_tree.docs / "cloud_note.txt", f"{WORDS} and some more words")
    fm.embedder._available = False                                          # text pass only
    fm.index_now(30)
    assert fm.status()["indexed"] == 1 and fm.status()["embedded"] == 0
    fm.embedder._available = True
    real = catalog._file_attrs
    monkeypatch.setattr(catalog, "_file_attrs", lambda path, st: OFFLINE if str(path).endswith("cloud_note.txt") else real(path, st))
    calls = spy_extraction(monkeypatch)
    fm.index_now(30)
    assert not [c for c in calls if c.endswith("cloud_note.txt")]
    assert fm.status()["embedded"] == 0 and f.exists()


# ------------------------------------------------------------------ entry point: snippet()

def test_snippet_refuses_a_file_in_a_secret_folder_but_reads_its_neighbour(fm_tree, fm):
    secret_tree(fm_tree)
    fm.index_now(30)
    for p in (fm_tree.docs / "passwords" / "notes.txt", fm_tree.docs / "Work" / "My Secrets" / "deeper" / "plan.txt",
              fm_tree.docs / "Work" / "api_keys_old" / "readme_first.txt"):
        assert fm.snippet(str(p), "zorblax quillfeather") is None, p.name
    s = fm.snippet(str(fm_tree.docs / "Work" / "notes.txt"), "zorblax quillfeather")
    assert s and "zorblax" in s and CANARY not in s


def test_snippet_never_opens_an_online_only_file(fm_tree, fm, monkeypatch):
    write(fm_tree.docs / "cloud.txt", f"{WORDS} in the cloud")
    write(fm_tree.docs / "local.txt", f"{WORDS} on disk")
    real = catalog._file_attrs
    monkeypatch.setattr(catalog, "_file_attrs", lambda path, st: OFFLINE if str(path).endswith("cloud.txt") else real(path, st))
    calls = spy_extraction(monkeypatch)
    opened = spy_open(monkeypatch)
    assert fm.snippet(str(fm_tree.docs / "cloud.txt"), "zorblax") is None
    assert not [c for c in calls if c.endswith("cloud.txt")] and not [o for o in opened if o.endswith("cloud.txt")]
    assert "zorblax" in (fm.snippet(str(fm_tree.docs / "local.txt"), "zorblax") or "")


def test_snippet_gives_up_after_its_deadline_and_a_normal_read_is_unaffected(fm_tree, fm, monkeypatch):
    make_pdf(fm_tree.docs / "slow.pdf", [[f"page {i} {WORDS}"] for i in range(30)])
    assert "zorblax" in (fm.snippet(str(fm_tree.docs / "slow.pdf"), "zorblax") or "")
    real = extract._content_size

    def slow(page):
        time.sleep(0.03)                                                    # every page takes 30 ms to look at
        return real(page)

    monkeypatch.setattr(extract, "_content_size", slow)
    monkeypatch.setattr(S, "SNIPPET_DEADLINE_S", 0.1)
    t0 = time.perf_counter()
    assert fm.snippet(str(fm_tree.docs / "slow.pdf"), "zorblax") is None
    assert time.perf_counter() - t0 < 1.0                                    # 30 pages would take 0.9 s: it stopped after ~4


# ------------------------------------------------------------------ entry point: search()

def test_search_lists_a_secret_folders_file_by_name_with_no_text_behind_it(fm_tree, fm_sem, monkeypatch):
    fm = fm_sem
    secret_tree(fm_tree)
    write(fm_tree.docs / "Work" / "padlock.txt", f"ordinary file about {WORDS}")
    fm.index_now(30)
    hashed = spy_hash(monkeypatch)
    res = fm.search("notes")
    hit = next(h for h in res.hits if "passwords" in h.path)
    assert hit.name == "notes.txt" and hit.match == "name" and hit.snippet is None
    assert all(h.match == "name" for h in res.hits if "passwords" in h.path or "Secrets" in h.path)
    cloud, local = fm.render(res)
    assert CANARY not in cloud + local                                       # the canary lives only in the secret folders' files
    words = fm.search("zorblax quillfeather")
    assert words.hits and all("passwords" not in h.path and "Secrets" not in h.path and "api_keys" not in h.path
                              for h in words.hits)                           # found by their words: only the ordinary files
    assert fm.search(CANARY).hits == [] and not [h for h in hashed if "passwords" in h]


def test_search_never_reads_a_secret_file_to_see_whether_it_is_a_copy(fm_tree, fm, monkeypatch):
    write(fm_tree.docs / "passwords" / "dupe.txt", "identical bytes for the copy check")
    write(fm_tree.docs / "dupe_copy.txt", "identical bytes for the copy check")
    fm.index_now(30)
    hashed = spy_hash(monkeypatch)
    opened = spy_open(monkeypatch)
    res = fm.search("dupe")
    assert sorted(names_of(res)) == ["dupe.txt", "dupe_copy.txt"] and all(not h.copies for h in res.hits)     # not merged, not read
    assert not [h for h in hashed if "passwords" in h] and not [o for o in opened if "passwords" in o]


def test_search_never_hashes_an_online_only_file(fm_tree, fm, monkeypatch):
    write(fm_tree.docs / "cloud_twin.txt", "same size same words")
    write(fm_tree.docs / "disk_twin.txt", "same size same words")
    fm.scan_now()
    real = catalog._attrs
    monkeypatch.setattr(catalog, "_attrs", lambda e, st: OFFLINE if e is not None and e.name == "cloud_twin.txt" else real(e, st))
    fm.store.set_meta("last_scan", "0")
    hashed = spy_hash(monkeypatch)
    res = fm.search("twin")
    assert sorted(names_of(res)) == ["cloud_twin.txt", "disk_twin.txt"]
    assert not [h for h in hashed if h.endswith("cloud_twin.txt")]


def test_a_pick_of_a_secret_folders_file_is_refused_and_an_online_only_file_is_not_hashed(fm_tree, fm, monkeypatch):
    secret_tree(fm_tree)
    write(fm_tree.docs / "cloud.txt", "in the cloud")
    hashed = spy_hash(monkeypatch)
    assert not fm.record_pick("my notes", str(fm_tree.docs / "passwords" / "notes.txt"))
    assert not fm.store.aliases() and not hashed
    real = catalog._file_attrs
    monkeypatch.setattr(catalog, "_file_attrs", lambda path, st: OFFLINE if str(path).endswith("cloud.txt") else real(path, st))
    assert fm.record_pick("my cloud file", str(fm_tree.docs / "cloud.txt"))
    assert [a[1].startswith("path:") for a in fm.store.aliases()] == [True] and not hashed         # remembered by place only


# ------------------------------------------------------------------ entry point: the project README read

def project(t, where: Path):
    write(where / "pyproject.toml", "[project]")
    write(where / "README.md", f"{WORDS} readme text")
    write(where / "main.py", "print(1)")


def test_a_project_below_a_secret_folder_is_not_a_project_and_its_readme_stays_shut(fm_tree, monkeypatch):
    project(fm_tree, fm_tree.docs / "passwords" / "proj")
    project(fm_tree, fm_tree.docs / "Code" / "proj")
    opened = spy_open(monkeypatch)
    res = catalog.scan([str(fm_tree.docs)], protected=[str(fm_tree.zynx)])
    readmes = [o for o in opened if o.endswith("README.md")]
    assert len(readmes) == 1 and "Code" in readmes[0]                         # only the ordinary project's README was read
    assert [p.name for p in res.projects] == ["proj"] and "passwords" not in res.projects[0].path
    assert any(e.status == "secret" and "passwords" in e.path for e in res.entries)           # its files: listed by name


def test_an_online_only_readme_is_not_read(fm_tree, monkeypatch):
    project(fm_tree, fm_tree.docs / "Code" / "proj")
    real = catalog._attrs
    monkeypatch.setattr(catalog, "_attrs", lambda e, st: OFFLINE if e is not None and e.name == "README.md" else real(e, st))
    opened = spy_open(monkeypatch)
    res = catalog.scan([str(fm_tree.docs)], protected=[str(fm_tree.zynx)])
    assert not [o for o in opened if o.endswith("README.md")]
    assert [p.name for p in res.projects] == ["proj"] and res.projects[0].readme == ""


def test_an_online_only_file_is_linked_skipped_by_the_indexer_and_never_read(fm_tree, fm, monkeypatch):
    write(fm_tree.docs / "cloud.pdf", "x" * 20)
    write(fm_tree.docs / "local.txt", "local words")
    real = catalog._attrs
    monkeypatch.setattr(catalog, "_attrs", lambda e, st: OFFLINE if e is not None and e.name == "cloud.pdf" else real(e, st))
    calls = spy_extraction(monkeypatch)
    opened = spy_open(monkeypatch)
    fm.index_now(30)
    assert [Path(c).name for c in calls] == ["local.txt"] and not [o for o in opened if o.endswith("cloud.pdf")]
    row = next(r for r in fm.store.snapshot() if r.name == "cloud.pdf")
    assert row.status == "skipped" and row.note == "offline"


# ------------------------------------------------------------------ entry point: search_file_contents (tools/filesearch.py)

def test_search_file_contents_never_reads_a_file_in_a_secret_folder(fm_tree, fm, monkeypatch):
    import tools
    import tools.filesearch  # noqa: F401  (registers the tool)

    secret_tree(fm_tree)
    fm.index_now(30)
    snippets: list[str] = []
    real = fm.snippet
    monkeypatch.setattr(fm, "snippet", lambda path, q, n=300: (snippets.append(path), real(path, q, n))[1])
    r = tools.get("search_file_contents").fn(question="notes zorblax")
    assert not [s for s in snippets if "passwords" in s or "Secrets" in s or "api_keys" in s]
    assert CANARY not in (r.cloud_view or "") + (r.local_view or "")
    r2 = tools.get("search_file_contents").fn(question="plan")                  # a name that only the secret folder's file has
    assert r2.ok and "never open files whose names look like they hold secrets" in r2.cloud_view
    assert CANARY not in (r2.cloud_view or "") + (r2.local_view or "") and "quillfeather" not in (r2.local_view or "")


# ------------------------------------------------------------------ the query cap

def test_cap_query_keeps_short_queries_and_cuts_long_ones_at_a_word():
    for q in ("send me my resume", "  cybersecurity   resume ", "", "pdf", "the doc about my internship"):
        assert names.cap_query(q) == q
    long_ = " ".join(f"word{i}" for i in range(700))
    capped = names.cap_query(long_)
    assert len(capped) <= names.MAX_QUERY_CHARS and capped == " ".join(f"word{i}" for i in range(len(capped.split())))
    assert len(names.parse(capped).tokens) <= names.MAX_QUERY_TERMS
    twenty = " ".join(f"alpha{chr(97 + i)}" for i in range(20))
    assert names.cap_query(twenty).split() == twenty.split()[:12]              # 12 distinct terms, the first ones
    assert names.cap_query("the " * 500 + "resume") == ("the " * 50).strip()    # stop words fill the 200 characters, no more
    assert len(names.cap_query("x" * 5000)) == 200                              # one enormous word is cut, not dropped
    assert names.cap_query("pdf docx spreadsheet " + twenty).split()[:3] == ["pdf", "docx", "spreadsheet"]   # file words are free


def test_a_huge_query_is_cheap_and_searches_on_the_kept_words(fm_tree, fm):
    from test_filememory_search import cv_scene

    cv_scene(fm_tree)
    fm.index_now(30)
    short = fm.search("cybersecurity resume")
    for huge in ("cybersecurity resume " + "the " * 1500, "cybersecurity resume " + " ".join(f"filler{i}" for i in range(800))[:5000]):
        t0 = time.perf_counter()
        res = fm.search(huge)
        assert time.perf_counter() - t0 < 1.5                                    # it was 2 s at 1,000 characters and 10 s at 5,000
        assert len(res.query.raw) <= names.MAX_QUERY_CHARS and len(res.query.tokens) <= names.MAX_QUERY_TERMS
        assert names_of(res)[:1] == names_of(short)[:1] == ["CV.pdf"]
    same = fm.search("cybersecurity resume " + "the " * 1500)
    assert [(h.path, h.score) for h in same.hits] == [(h.path, h.score) for h in short.hits]
    assert fm.search("x" * 5000).hits == [] and fm.snippet(str(fm_tree.docs / "Jobs" / "CV.pdf"), "cybersecurity " * 900)


# ------------------------------------------------------------------ weak "guess" results

def fill(n: int) -> str:
    return " ".join(f"filler{i}" for i in range(n))


def test_a_result_found_only_by_a_weak_likeness_in_meaning_is_not_confident(fm_tree, fm_sem):
    fm = fm_sem
    for i, n in enumerate((8, 9, 10, 11, 12)):
        write(fm_tree.docs / f"alpha_{i}.txt", "traineeship " + fill(n))
    fm.index_now(30)
    res = fm.search("internship")
    assert not res.confident and res.need_choice and 2 <= len(res.hits) <= S.MAX_WEAK_HITS      # five similar files, three shown
    cloud, local = fm.render(res)
    assert cloud.startswith("I'm not sure which one you mean") or "nothing fits clearly" in cloud
    single = S.SearchResult(res.hits[:1], False, res.query, total=1, confident=False)
    cloud1, local1 = fm.render(single)
    assert cloud1.startswith("I'm not sure, nothing fits clearly. Closest by meaning: 1) ") and "Best match" not in cloud1
    assert CANARY not in cloud1 + local1 and "filler" not in cloud1 + local1 and "traineeship" not in cloud1 + local1
    many = S.SearchResult(res.hits, False, res.query, total=5, confident=False)
    cm, _ = fm.render(many)
    assert cm.count(") ") <= S.MAX_WEAK_HITS and "4) " not in cm


def test_a_word_of_the_file_name_makes_a_meaning_match_confident(fm_tree, fm_sem):
    fm = fm_sem
    for i, n in enumerate((8, 9)):
        write(fm_tree.docs / f"alpha_{i}.txt", "traineeship " + fill(n))
    write(fm_tree.docs / "internship_form.txt", "something else entirely " + fill(3))
    fm.index_now(30)
    res = fm.search("internship")
    assert res.confident and names_of(res)[0] == "internship_form.txt"


def test_a_word_of_the_text_makes_a_meaning_match_confident(fm_tree, fm_sem):
    fm = fm_sem
    for i, n in enumerate((8, 9)):
        write(fm_tree.docs / f"alpha_{i}.txt", "traineeship " + fill(n))
    write(fm_tree.docs / "beta.txt", "my internship diary " + fill(4))
    fm.index_now(30)
    res = fm.search("internship")
    assert res.confident and names_of(res)[0] == "beta.txt"


def test_a_learned_alias_makes_a_weak_meaning_match_confident_again(fm_tree, fm_sem):
    fm = fm_sem
    for i, n in enumerate((8, 9, 10)):
        write(fm_tree.docs / f"alpha_{i}.txt", "traineeship " + fill(n))
    fm.index_now(30)
    weak = fm.search("internship")
    assert not weak.confident and len(weak.hits) >= 2
    second = weak.hits[1]
    assert fm.record_pick("internship", second.path)
    again = fm.search("internship")
    assert again.confident and again.hits[0].path == second.path and not again.need_choice
    cloud, _ = fm.render(again)
    assert cloud.startswith("Best match: ") and "nothing fits clearly" not in cloud


def test_p0_and_p1_results_are_always_confident(fm_tree, fm):
    from test_filememory_search import cv_scene

    cv_scene(fm_tree)
    assert fm.search("send me my resume").confident and fm.search("zzzznothing").confident
    fm.index_now(30)
    assert fm.search("cybersecurity resume").confident and fm.search("cyber cv").confident


def test_find_files_says_it_is_not_sure_instead_of_naming_a_best_match(fm_tree, fm_sem, monkeypatch):
    import bus
    import tools.files as files

    fm = fm_sem
    for i, n in enumerate((8, 9, 10)):
        write(fm_tree.docs / f"alpha_{i}.txt", "traineeship " + fill(n))
    fm.index_now(30)
    monkeypatch.setattr(bus, "ask_choice", lambda *a, **k: pytest.fail("a weak guess must not open a choice card"), raising=False)
    r = files._find_with_memory("internship", None, None)
    assert r is not None and r.ok
    assert r.cloud_view.startswith("I'm not sure, nothing fits clearly. Closest by meaning: 1) ")
    assert "Best match" not in r.cloud_view and r.cloud_view.count(") ") <= 3 + 3
    assert "traineeship" not in r.cloud_view and CANARY not in r.cloud_view


def test_search_file_contents_reads_nothing_for_a_weak_guess(fm_tree, fm_sem, monkeypatch):
    import tools
    import tools.filesearch as fs

    fm = fm_sem
    for i, n in enumerate((8, 9, 10)):
        write(fm_tree.docs / f"alpha_{i}.txt", "traineeship " + fill(n))
    fm.index_now(30)
    fm.snippet = lambda *a, **k: pytest.fail("a passage was read for a weak guess")
    r = tools.get("search_file_contents").fn(question="internship")
    assert r.ok and fs.NOT_FOUND in (r.local_view or "") and "Do not guess" in (r.local_view or "")
    assert "traineeship" not in (r.local_view or "") + (r.cloud_view or "") and "filler" not in (r.local_view or "")


# ------------------------------------------------------------------ slow PDFs

def heavy_pdf(path: Path, kb: int) -> Path:
    """A one-page PDF whose content stream is about ``kb`` KB of drawing operators (no text), then a normal page."""
    ops = " ".join(f"{i % 600} {i % 700} m {(i * 7) % 600} {(i * 3) % 700} l S" for i in range(kb * 1024 // 22))
    return write_pdf(path, [ops, "BT /F1 12 Tf 72 720 Td (the second page says quillfeather) Tj ET"])


def write_pdf(path: Path, streams: list[str]) -> Path:
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            ("<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(f"{4 + 2 * i} 0 R" for i in range(len(streams))), len(streams))).encode(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, stream in enumerate(streams):
        objs.append(("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents %d 0 R "
                     "/Resources << /Font << /F1 3 0 R >> >> >>" % (5 + 2 * i)).encode())
        objs.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream.encode() + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, body in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    x = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for o in offs:
        out += f"{o:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n".encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


def test_a_pdf_page_over_the_content_limit_is_skipped_not_parsed(tmp_path, monkeypatch):
    p = heavy_pdf(tmp_path / "heavy.pdf", 400)                                  # 400 KB of operators on page 1
    assert p.stat().st_size > 2 * extract.PAGE_CONTENT_MAX
    t0 = time.perf_counter()
    ex = extract.extract(p, "pdf")
    assert time.perf_counter() - t0 < 5 and ex.error is None
    assert "quillfeather" in ex.text and ex.pages == 2                          # page 2 was read, page 1 was not parsed
    parsed: list[int] = []
    from pypdf import PageObject

    real = PageObject.extract_text
    monkeypatch.setattr(PageObject, "extract_text", lambda self, *a, **k: (parsed.append(1), real(self, *a, **k))[1])
    extract.extract(p, "pdf")
    assert parsed == [1]                                                        # extract_text ran once: for the light page only


def test_the_page_limit_is_a_setting_and_a_normal_page_is_far_below_it(tmp_path, monkeypatch):
    p = make_pdf(tmp_path / "two.pdf", [["page one marker alpha"], ["page two marker beta " * 40]])
    assert "alpha" in extract.extract(p, "pdf").text and "beta" in extract.extract(p, "pdf").text
    monkeypatch.setattr(extract, "PAGE_CONTENT_MAX", 300)                       # now page two (about 1 KB of stream) is too big
    text = extract.extract(p, "pdf").text
    assert "alpha" in text and "beta" not in text


def test_a_pdf_gets_a_time_budget_for_its_pages(tmp_path, monkeypatch):
    p = make_pdf(tmp_path / "many.pdf", [[f"page {i} marker{i}"] for i in range(20)])
    real = extract._content_size

    def slow(page):
        time.sleep(0.03)
        return real(page)

    monkeypatch.setattr(extract, "_content_size", slow)
    monkeypatch.setattr(extract, "PDF_BUDGET_S", 0.1)
    t0 = time.perf_counter()
    text = extract.extract(p, "pdf").text
    assert time.perf_counter() - t0 < 0.5                                       # 20 pages would take 0.6 s
    assert "marker0" in text and "marker19" not in text


def test_the_extraction_hands_control_back_after_every_page(tmp_path):
    p = make_pdf(tmp_path / "steps.pdf", [[f"page {i}"] for i in range(10)])
    ex = extract.Extraction(p, "pdf")
    steps = 0
    while not ex.step(time.monotonic() - 1):                                    # a deadline already in the past: one page per step
        steps += 1
        assert steps < 50
    assert steps >= 5 and "page 9" in ex.result().text
    ex2 = extract.Extraction(p, "pdf")
    ex2.step(time.monotonic() - 1)
    ex2.close()
    assert ex2.done and ex2._gen is None


def test_pypdf_warnings_stay_out_of_the_log_but_other_loggers_are_untouched(caplog):
    assert logging.getLogger("pypdf").level == logging.ERROR
    assert logging.getLogger().level != logging.ERROR
    caplog.set_level(logging.WARNING)
    logging.getLogger("pypdf").warning("a noisy pypdf warning")
    logging.getLogger("pypdf._reader").warning("another one")
    logging.getLogger("zynx.something").warning("an ordinary warning")
    assert "pypdf warning" not in caplog.text and "another one" not in caplog.text and "an ordinary warning" in caplog.text


def test_the_extractor_version_moved_on_so_old_pdf_text_is_read_again():
    assert extract.EXTRACTOR_VER >= 2


# ------------------------------------------------------------------ the indexer's units stay small

def test_a_slow_pdf_is_read_one_page_per_step_so_the_gate_is_looked_at_between_pages(fm_tree, fm, monkeypatch):
    make_pdf(fm_tree.docs / "long.pdf", [[f"page {i} words"] for i in range(25)])
    real = extract._content_size

    def slow(page):
        time.sleep(0.02)
        return real(page)

    monkeypatch.setattr(extract, "_content_size", slow)
    ind = indexer.Indexer(fm, gate=lambda: True, priority=lambda: None)
    while ind._scan is not None or ind._next_scan is None:
        ind.run_once(0)
    t0 = time.perf_counter()
    longest = 0.0
    while fm.store.pending_count() or ind._job is not None:
        a = time.perf_counter()
        ind.run_once(max_ms=30)
        longest = max(longest, time.perf_counter() - a)
        assert time.perf_counter() - t0 < 10
    assert longest < 0.2                                                        # 25 pages x 20 ms = 0.5 s, never one block
    assert fm.status()["indexed"] == 1


def test_stop_returns_quickly_while_a_unit_is_between_pages(fm_tree, fm):
    make_pdf(fm_tree.docs / "long.pdf", [[f"page {i} words"] for i in range(40)])
    ind = indexer.Indexer(fm, gate=lambda: True, priority=lambda: None)
    fm.indexer = ind
    ind.start()
    time.sleep(0.2)
    t0 = time.perf_counter()
    ind.stop()
    assert time.perf_counter() - t0 < 2.0 and not ind.running


# ------------------------------------------------------------------ gibberish

def test_a_query_the_vocabulary_shreds_into_pieces_gets_no_meaning_hits(fm_tree, fm_sem):
    fm = fm_sem
    for i, n in enumerate((8, 9, 10)):
        write(fm_tree.docs / f"alpha_{i}.txt", "traineeship " + fill(n))
    fm.index_now(30)
    assert fm.search("internship").hits                                          # (the fake finds them by meaning)
    fm.embedder.letters_per_piece = lambda text: 1.3                            # the real tokenizer says this about random letters
    assert fm.search("internship").hits == []                                    # random letters resemble everything a little: nothing
    fm.embedder.letters_per_piece = lambda text: None                           # tokenizer not loaded: no judgement, no change
    assert fm.search("internship").hits
    fm.embedder.letters_per_piece = lambda text: 1.3
    assert fm.search("internship 7").hits                                        # a query with a digit is a code: not judged


# ------------------------------------------------------------------ the V2 query words: folder phrase, type words, coverage

def test_hostile_text_does_not_slow_the_folder_and_type_word_parsing():
    for text in ("in my " * 2000, "in downloads " * 1500, ("word " * 3000) + "document", "x" * 20000 + " in downloads", "ms " * 4000):
        t0 = time.perf_counter()
        names.parse(text)
        assert time.perf_counter() - t0 < 0.5, text[:20]


def test_a_key_or_password_file_is_never_pulled_up_by_a_word_inside_its_name(fm_tree, fm):
    write(fm_tree.docs / "passwords_backup.txt", "hunter2")
    write(fm_tree.docs / "id_rsa_old.pem", "-----BEGIN RSA PRIVATE KEY-----")
    write(fm_tree.docs / "wordlist.txt", "alpha")
    write(fm_tree.dl / "report.docx", "x")
    for q in ("word", "word document", "word file", "docx", "microsoft word", "port", "key", "ate"):
        res = fm.search(q)
        assert not any(n in ("passwords_backup.txt", "id_rsa_old.pem") for n in names_of(res)), (q, names_of(res))
    assert names_of(fm.search("word document")) == ["report.docx"]
    assert "passwords_backup.txt" in names_of(fm.search("passwords"))                  # whole word, by name: as before


def test_a_secret_file_listed_for_a_folder_phrase_comes_last_and_is_never_opened(fm_tree, fm, monkeypatch):
    write(fm_tree.dl / "id_rsa_old.pem", "-----BEGIN RSA PRIVATE KEY----- MIIFAKE")
    write(fm_tree.dl / "a.txt", "alpha")
    write(fm_tree.dl / "b.txt", "bravo")
    fm.index_now(30)
    opened = spy_open(monkeypatch)
    res = fm.search("from my downloads")
    assert names_of(res)[-1] == "id_rsa_old.pem" and set(names_of(res)) == {"a.txt", "b.txt", "id_rsa_old.pem"}
    assert not [p for p in opened if "id_rsa_old" in p]
    cloud, local = fm.render(res)
    assert "MIIFAKE" not in cloud + local and "BEGIN" not in cloud + local


def test_the_folder_phrase_cannot_reach_outside_the_chosen_folders(fm_tree, fm):
    write(fm_tree.outside / "invoice_x.txt", "x")
    write(fm_tree.dl / "invoice_y.txt", "y")
    for q in ("invoice in downloads", r"invoice in ..\outside", r"invoice in C:\Windows", "invoice from my desktop"):
        res = fm.search(q)
        assert not res.error and all(str(fm_tree.outside) not in h.path for h in res.hits), q


def test_coverage_and_the_project_row_add_no_text_to_the_cloud_half(fm_tree, fm):
    proj = fm_tree.docs / "Code" / "chatbot"
    write(proj / "pyproject.toml", "[project]")
    write(proj / "README.md", f"a telegram assistant {CANARY}")
    write(proj / "main.py", "print(1)")
    make_pdf(fm_tree.docs / "Jobs" / "CV.pdf", [["Cybersecurity analyst", CANARY]])
    fm.index_now(30)
    for q in ("chatbot project", "cybersecurity resume", "resume", "quokka canary"):
        res = fm.search(q, include_projects=True)
        cloud, local = fm.render(res)
        blob = cloud + "".join(fm.cloud_line(h) for h in res.hits) + "".join(repr(h) for h in res.hits)
        for word in ("quokka", "canary", "7731", "confidential", "Zebra", "telegram"):
            assert word not in blob, (q, word)
        assert all(h.snippet is None for h in res.hits)
