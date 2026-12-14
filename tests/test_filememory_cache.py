"""File memory speed: the in-memory catalog snapshot, the per-snapshot search data, the remembered roots and the resident
vector matrix. The point of every test here is the same: a faster answer must never be an older answer, and it must be the
SAME answer as the slow path gives. """
from __future__ import annotations

import statistics
import sys
import threading
import time
import tracemalloc
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import filememory  # noqa: E402
from filememory import embed, search as S, settings, store as store_mod  # noqa: E402
from filememory.catalog import Entry  # noqa: E402
from filememory.memory import FileMemory  # noqa: E402
from filememory.store import Store  # noqa: E402
from filememory_common import (FakeEmbedder, fm, fm_sem, fm_tree, make_docx, make_pdf, write)  # noqa: E402,F401

DIM = 384


class FakeTimer:
    live: list = []

    def __init__(self, interval, fn):
        self.interval, self.fn, self.cancelled, self.started, self.daemon = interval, fn, False, False, False

    def start(self):
        self.started = True
        FakeTimer.live.append(self)

    def cancel(self):
        self.cancelled = True

    @classmethod
    def pending(cls):
        return [t for t in cls.live if t.started and not t.cancelled]

    def fire(self):
        self.cancelled = True
        self.fn()


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture(autouse=True)
def _timers():
    FakeTimer.live = []
    yield
    FakeTimer.live = []


def names_of(res):
    return [h.name for h in res.hits]


def entry(root: Path, name: str, size: int = 10, mtime: int = 1) -> Entry:
    return Entry(str(root / name), name, name.rsplit(".", 1)[-1], size, mtime, 0, "doc", str(root), "pending")


def unit(i: int):
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    return v


@pytest.fixture
def st(fm_tree):
    s = Store(fm_tree.index_db, clock=Clock(), timer_factory=FakeTimer)
    yield s
    s.drop_caches()
    s.close()


# ------------------------------------------------------------------ the snapshot is cached ...

def test_the_snapshot_is_read_once_and_then_served_from_memory(st, fm_tree):
    st.apply_scan([entry(fm_tree.docs, "a.txt"), entry(fm_tree.docs, "b.txt")], [], roots=[str(fm_tree.docs)], complete=True)
    first = st.cached_snapshot()
    assert [e.name for e in first.rows] == [e.name for e in st.snapshot()] and st.cache_loads == 1
    st.close()                                                              # even with the database closed ...
    assert st.cached_snapshot() is first and st.cache_loads == 1 and not st.is_open     # ... no database is opened
    assert st.peek_snapshot() is first
    assert first.last_scan is not None and first.roots_meta is None


def test_every_write_that_can_change_the_catalog_invalidates_the_snapshot(st, fm_tree):
    roots = [str(fm_tree.docs)]
    st.apply_scan([entry(fm_tree.docs, "a.txt"), entry(fm_tree.docs, "b.txt")], [], roots=roots, complete=True)
    a = next(e for e in st.snapshot() if e.name == "a.txt")
    writes = {
        "apply_scan": lambda: st.apply_scan([entry(fm_tree.docs, "a.txt"), entry(fm_tree.docs, "b.txt"), entry(fm_tree.docs, "c.txt")],
                                            [], roots=roots, complete=True),
        "link": lambda: st.link(a.id, None, "ok", "note"),
        "set_stat": lambda: st.set_stat(a.id, 99, 5, 0),
        "set_meta": lambda: st.set_meta("last_scan", "0"),
        "save_blob": lambda: st.save_blob("h1", "txt", __import__("filememory.extract", fromlist=["x"]).Extracted("words", 1, 5, "t"), []),
        "forget_folder": lambda: st.forget_folder(fm_tree.docs / "Private"),
        "delete_file": lambda: st.delete_file(a.id),
        "rebuild": st.rebuild,
        "recover": st.recover,
        "drop_caches": st.drop_caches,
    }
    for label, write_ in writes.items():
        snap = st.cached_snapshot()
        assert st.peek_snapshot() is snap, label
        write_()
        assert st.peek_snapshot() is None, f"{label} left a stale snapshot"
        fresh = st.cached_snapshot()
        assert fresh is not snap and [(e.path, e.size, e.status, e.note, e.blob) for e in fresh.rows] == \
            [(e.path, e.size, e.status, e.note, e.blob) for e in st.snapshot()], label


def test_writes_that_cannot_change_the_catalog_leave_it_cached(st, fm_tree):
    roots = [str(fm_tree.docs)]
    st.apply_scan([entry(fm_tree.docs, "a.txt")], [], roots=roots, complete=True)
    snap = st.cached_snapshot()
    st.record_alias("cyber cv", ["h1"])                                      # read fresh by every search anyway
    st.ensure_vector_model("m1")
    st.save_vectors("m1", [(1, b"\x00" * 768)])
    st.save_name_vectors("m1", [(snap.rows[0].id, b"\x00" * 768)])
    st.embed_job("m1")
    assert st.peek_snapshot() is snap and st.cache_loads == 1


def test_a_rolled_back_write_changes_nothing_and_a_missing_file_drops_the_snapshot(st, fm_tree):
    st.apply_scan([entry(fm_tree.docs, "a.txt")], [], roots=[str(fm_tree.docs)], complete=True)
    snap = st.cached_snapshot()
    with pytest.raises(RuntimeError):
        with st._tx() as con:
            con.execute("DELETE FROM files")
            raise RuntimeError("boom")
    assert st.peek_snapshot() is snap and len(st.snapshot()) == 1            # rolled back: still the same data
    st.close()
    fm_tree.index_db.unlink()                                                # the owner deletes index.db to start over
    for suffix in ("-wal", "-shm"):
        fm_tree.index_db.with_name(fm_tree.index_db.name + suffix).unlink(missing_ok=True)
    assert st.peek_snapshot() is None


def test_a_damaged_file_replaced_by_the_store_drops_the_snapshot(st, fm_tree):
    st.apply_scan([entry(fm_tree.docs, "a.txt")], [], roots=[str(fm_tree.docs)], complete=True)
    snap = st.cached_snapshot()
    st.close()
    st._checked = False
    fm_tree.index_db.write_bytes(b"garbage" * 500)
    for suffix in ("-wal", "-shm"):
        fm_tree.index_db.with_name(fm_tree.index_db.name + suffix).unlink(missing_ok=True)
    assert st.cached_snapshot() is snap                                       # the index file is this process's own: not looked at
    st.get_meta("anything")                                                    # the next thing that opens it finds the damage ...
    assert st.rebuilt == 1 and st.peek_snapshot() is None                      # ... and the snapshot goes with the old file
    assert st.cached_snapshot().rows == []


def test_the_idle_timer_is_one_lazily_rearmed_timer_and_it_frees_both_caches():
    clock = Clock()
    s = Store(Path("nowhere") / "index.db", clock=clock, timer_factory=FakeTimer, cache_ttl_s=180.0)
    s._snap = store_mod.Snapshot([], [], None, None, s._gen_snap)
    s._vec = store_mod._VecCache(np.zeros(0, dtype=np.int64), np.zeros((0, DIM), dtype=np.float32), "m", DIM, s._gen_vec)
    s._touch_cache()
    (t1,) = FakeTimer.pending()
    assert t1.interval == 180.0 and t1.daemon
    for _ in range(30):                                                      # a busy minute: still ONE timer
        clock.t += 2
        s._touch_cache()
    assert len(FakeTimer.pending()) == 1 and len(FakeTimer.live) == 1
    clock.t += 130
    t1.fire()                                                                # 190 s after it was armed, 130 s idle: not yet
    assert s._snap is not None and s._vec is not None
    (t2,) = FakeTimer.pending()
    assert 49 < t2.interval <= 50.1
    clock.t += 51
    t2.fire()
    assert s._snap is None and s._vec is None and not FakeTimer.pending()    # both gone, no timer left behind
    s.drop_caches()


def test_a_pick_is_seen_at_once_although_the_snapshot_stays_cached(fm_tree, fm):
    make_pdf(fm_tree.docs / "Jobs" / "CV.pdf", [["Jane Doe", "Cybersecurity analyst. SOC analyst. SIEM and threat hunting."]])
    make_pdf(fm_tree.docs / "Jobs" / "CV_2023.pdf", [["John Roe", "Web development with React and JavaScript."]])
    fm.index_now(30)
    first = fm.search("cyber cv")
    loads = fm.store.cache_loads
    other = next(h for h in first.hits if h.name != first.hits[0].name)
    assert fm.record_pick("cyber cv", other.path)
    assert fm.search("cyber cv").hits[0].path == other.path                  # the new answer ...
    assert fm.store.cache_loads == loads                                      # ... without reading the catalog again


# ------------------------------------------------------------------ ... and a search never sees an older catalog

def test_a_new_file_appears_after_a_scan_and_a_deleted_one_disappears(fm_tree, fm):
    write(fm_tree.docs / "first.txt")
    assert names_of(fm.search("first")) == ["first.txt"]
    loads = fm.store.cache_loads
    assert names_of(fm.search("first")) == ["first.txt"] and fm.store.cache_loads == loads    # served from memory
    write(fm_tree.docs / "second.txt")
    fm.scan_now()
    assert names_of(fm.search("second")) == ["second.txt"] and fm.store.cache_loads == loads + 1
    (fm_tree.docs / "first.txt").unlink()
    fm.scan_now()
    assert fm.search("first").hits == []


def test_an_index_pass_is_seen_by_the_next_search(fm_tree, fm):
    make_docx(fm_tree.docs / "Scan0042.docx", ["Offer letter. We are pleased to offer you the role of penetration tester."])
    assert fm.search("penetration tester").hits == []                         # names say nothing, nothing is indexed
    fm.index_now(30)
    res = fm.search("penetration tester")
    assert names_of(res) == ["Scan0042.docx"] and res.hits[0].match == "content"
    f = fm_tree.docs / "Scan0042.docx"
    make_docx(f, ["Totally different words about astronomy."])
    import os
    os.utime(f, (time.time() + 10,) * 2)
    fm.scan_now()
    fm.index_now(30)
    assert fm.search("penetration tester").hits == [] and names_of(fm.search("astronomy")) == ["Scan0042.docx"]


def test_forgetting_a_folder_takes_effect_at_once(fm_tree, fm):
    write(fm_tree.docs / "Private" / "diary.txt", "pineapple thoughts")
    write(fm_tree.docs / "keep.txt", "mango thoughts")
    fm.index_now(30)
    assert names_of(fm.search("diary")) == ["diary.txt"] and names_of(fm.search("pineapple")) == ["diary.txt"]
    assert fm.forget_folder(fm_tree.docs / "Private") == 1
    assert fm.search("diary").hits == [] and fm.search("pineapple").hits == []
    assert names_of(fm.search("mango")) == ["keep.txt"]


def test_rebuild_empties_the_answers_until_the_next_scan(fm_tree, fm):
    write(fm_tree.docs / "notes.txt", "words about quinoa")
    fm.index_now(30)
    assert names_of(fm.search("quinoa")) == ["notes.txt"]
    fm.rebuild()
    assert fm.status()["catalogued"] == 0
    assert fm.store.peek_snapshot() is None or fm.store.peek_snapshot().rows == []
    fm.index_now(30)
    assert names_of(fm.search("quinoa")) == ["notes.txt"]


def test_a_stale_catalog_is_rescanned_even_when_the_snapshot_is_cached(fm_tree, fm):
    write(fm_tree.docs / "first.txt")
    fm.search("first")
    write(fm_tree.docs / "second.txt")
    assert fm.search("second").hits == []                                      # under 5 minutes old: not scanned yet
    fm.store.set_meta("last_scan", str(time.time() - 600))
    assert names_of(fm.search("second")) == ["second.txt"]


def test_changed_roots_are_seen_at_once(fm_tree, fm):
    write(fm_tree.docs / "alphabet.txt")
    write(fm_tree.dl / "betaline.txt")
    assert names_of(fm.search("alphabet")) == ["alphabet.txt"] and names_of(fm.search("betaline")) == ["betaline.txt"]
    fm_tree.cfg["filememory"]["roots"] = [str(fm_tree.docs)]
    assert fm.search("betaline").hits == [] and names_of(fm.search("alphabet")) == ["alphabet.txt"]
    fm_tree.cfg["filememory"]["roots"] = [str(fm_tree.docs), str(fm_tree.dl)]
    assert names_of(fm.search("betaline")) == ["betaline.txt"]


def test_search_leaves_no_database_open_but_keeps_the_snapshot(fm_tree, fm):
    write(fm_tree.docs / "alphabet.txt")
    fm.search("alphabet")
    assert not fm.store.is_open and fm.store.peek_snapshot() is not None


def test_stop_and_reset_free_the_caches_and_the_timer(fm_tree):
    mem = filememory.get()
    write(fm_tree.docs / "alphabet.txt")
    mem.search("alphabet")
    assert mem.store._snap is not None and mem.store._cache_timer is not None
    filememory.reset_for_tests()
    assert mem.store._snap is None and mem.store._cache_timer is None


# ------------------------------------------------------------------ identical answers, cached or not

def mixed_scene(t):
    make_pdf(t.docs / "Jobs" / "CV.pdf", [["Jane Doe", "Cybersecurity analyst. SOC analyst. SIEM and threat hunting."]])
    make_pdf(t.docs / "Jobs" / "CV_2023.pdf", [["John Roe", "Web development with React and JavaScript."]])
    (t.dl / "CV.pdf").write_bytes((t.docs / "Jobs" / "CV.pdf").read_bytes())                  # an exact copy
    (t.dl / "download (3).pdf").write_bytes((t.docs / "Jobs" / "CV_2023.pdf").read_bytes())    # a copy under another name
    write(t.docs / "Taxes" / "summary.pdf")
    write(t.docs / "taxes_summary_2024.pdf")
    write(t.docs / "budget.pdf")
    write(t.docs / "budget.xlsx")
    write(t.docs / "Private" / "diary.txt", "pineapple thoughts about the viva")
    write(t.dl / "passport_scan.jpg", "img")
    write(t.dl / "passport_copy.pdf")
    write(t.docs / "Résumé final.docx", "curriculum")
    write(t.docs / "MyProjectNotes" / "weekly_ReportFinal.md", "kubernetes migration notes")
    proj = t.docs / "Code" / "chatbot"
    write(proj / "pyproject.toml", "[project]")
    write(proj / "README.md", "A telegram assistant for windows")
    write(proj / "main.py", "print(1)")
    for i in range(30):
        write(t.docs / f"folder{i % 3}" / f"report_{i:02d}.txt", f"report number {i} quarterly figures")


QUERIES = ["send me my resume", "cybersecurity resume", "web development resume", "taxes summary", "budget spreadsheet", "passport",
           "photo of my passport", "résumé", "chatbot", "report", "cv", "diary", "pineapple", "kubernetes", "zzzznothing",
           "my cv cyber", "the quarterly figures", "weekly report final", "download", "", "send me the"]
VARIANTS = [{}, {"ext": "pdf"}, {"folder": "Downloads"}, {"include_projects": True}, {"ext": "txt", "limit": 5},
            {"folder": "Jobs"}, {"limit": 3, "include_projects": True}]


def answer(fm, q, kw):
    r = fm.search(q, **kw)
    return ([(h.path, h.score, h.match, tuple(h.copies), h.kind) for h in r.hits], r.need_choice, r.total, r.error)


def test_results_are_identical_with_a_cold_cache_a_warm_cache_and_the_original_loops(fm_tree, fm, monkeypatch):
    mixed_scene(fm_tree)
    fm.index_now(60)
    target = str(fm_tree.docs / "Jobs" / "CV_2023.pdf")
    assert fm.record_pick("my cv cyber", target)                               # a learned alias by place and by content
    (fm_tree.docs / "Jobs" / "CV_2023.pdf").rename(fm_tree.docs / "Jobs" / "CV_renamed.pdf")   # picked file renamed since
    fm.scan_now()
    fm.index_now(60)

    def everything():
        return {(q, tuple(sorted(kw.items()))): answer(fm, q, kw) for q in QUERIES for kw in VARIANTS}

    warm_up = everything()                                                     # the snapshot and its derived data are built
    loads = fm.store.cache_loads
    warm = everything()
    assert fm.store.cache_loads == loads                                       # the second round read no catalog at all
    fm.store.drop_caches()
    cold = everything()                                                        # snapshot read again, derived data rebuilt
    monkeypatch.setattr(S, "USE_PREP", False)
    reference = everything()                                                   # the original per-file loops
    monkeypatch.setattr(S, "USE_PREP", True)
    assert warm_up == warm == cold == reference
    assert any(v[0] for v in reference.values())                               # (and the comparison was not vacuous)
    assert names_of(fm.search("my cv cyber"))[0] == "CV_renamed.pdf"


def test_results_are_identical_with_meaning_in_play(fm_tree, fm_sem, monkeypatch):
    mixed_scene(fm_tree)
    fm = fm_sem
    fm.index_now(60)
    queries = QUERIES + ["curriculum", "something about a viva"]
    cached = {(q, i): answer(fm, q, kw) for q in queries for i, kw in enumerate(VARIANTS)}
    monkeypatch.setattr(S, "USE_PREP", False)
    original = {(q, i): answer(fm, q, kw) for q in queries for i, kw in enumerate(VARIANTS)}
    assert cached == original and fm.embedder.calls                              # the meaning list took part in both


def test_the_snapshot_matches_the_database_after_any_sequence_of_writes(fm_tree, fm):
    mixed_scene(fm_tree)
    for step in range(4):
        fm.index_now(60)
        fm.search("cv")
        snap = fm.store.cached_snapshot()
        assert [(e.path, e.size, e.mtime_ns, e.status, e.blob) for e in snap.rows] == \
            [(e.path, e.size, e.mtime_ns, e.status, e.blob) for e in fm.store.snapshot()]
        write(fm_tree.docs / f"new_{step}.txt", f"fresh words {step}")
        (fm_tree.docs / "folder0" / f"report_{step * 3:02d}.txt").unlink()
        fm.scan_now()


def test_concurrent_searches_and_writes_never_fail_or_mix_up_catalogs(fm_tree, fm):
    mixed_scene(fm_tree)
    fm.index_now(60)
    errors: list[BaseException] = []
    stop = threading.Event()

    def searcher():
        try:
            while not stop.is_set():
                for q in ("cv", "report", "cybersecurity resume", "diary"):
                    r = fm.search(q)
                    assert r.error is None and len({h.path for h in r.hits}) == len(r.hits)
        except BaseException as e:                                              # noqa: BLE001
            errors.append(e)

    def writer():
        try:
            for i in range(8):
                write(fm_tree.docs / f"w{i}.txt", f"writer {i}")
                fm.scan_now()
                fm.index_now(10)
        except BaseException as e:                                              # noqa: BLE001
            errors.append(e)
        finally:
            stop.set()

    threads = [threading.Thread(target=searcher) for _ in range(3)] + [threading.Thread(target=writer)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors
    assert {h.name for h in fm.search("w7").hits} >= {"w7.txt"}                 # the last write is the one searches see


# ------------------------------------------------------------------ remembered roots

def test_roots_are_remembered_for_a_few_seconds_but_a_changed_setting_is_seen_at_once(fm_tree, monkeypatch):
    settings.clear_cache()
    calls = {"n": 0}
    real = settings._compute_roots

    def counting():
        calls["n"] += 1
        return real()

    monkeypatch.setattr(settings, "_compute_roots", counting)
    clock = {"t": 100.0}
    monkeypatch.setattr(settings.time, "monotonic", lambda: clock["t"])
    first = settings.roots()
    assert first == [fm_tree.docs, fm_tree.dl] and calls["n"] == 1
    first.append(Path("mutated"))                                             # a caller cannot damage the memo
    assert settings.roots() == [fm_tree.docs, fm_tree.dl] and calls["n"] == 1
    fm_tree.cfg["filememory"]["roots"] = [str(fm_tree.dl)]                    # a setting changed: seen at once
    assert settings.roots() == [fm_tree.dl] and calls["n"] == 2
    fm_tree.cfg["allowed_folders"] = [str(fm_tree.docs)]
    assert settings.roots() == [] and calls["n"] == 3
    fm_tree.cfg["allowed_folders"] = [str(fm_tree.docs), str(fm_tree.dl)]
    assert settings.roots() == [fm_tree.dl] and calls["n"] == 4
    assert settings.roots() == [fm_tree.dl] and calls["n"] == 4
    clock["t"] += settings.ROOTS_TTL_S + 0.1                                  # after the TTL it is worked out again
    settings.roots()
    assert calls["n"] == 5
    settings.clear_cache()
    settings.roots()
    assert calls["n"] == 6


def test_a_search_asks_for_the_roots_work_only_once_in_a_while(fm_tree, fm, monkeypatch):
    write(fm_tree.docs / "alphabet.txt")
    fm.search("alphabet")
    settings.clear_cache()
    calls = {"n": 0}
    real = settings._compute_roots
    monkeypatch.setattr(settings, "_compute_roots", lambda: (calls.__setitem__("n", calls["n"] + 1), real())[1])
    for _ in range(5):
        fm.search("alphabet")
    assert calls["n"] == 1                                                     # five searches, one resolve


# ------------------------------------------------------------------ the vector matrix

def fill_vectors(st: Store, n: int, model: str = "m1", seed: int = 5):
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(n, DIM)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    st.ensure_vector_model(model)
    with st._tx(snap=False) as con:
        con.executemany("INSERT INTO vectors(chunk_id, vec) VALUES (?,?)", [(i + 1, mat[i].astype(np.float16).tobytes()) for i in range(n)])
    return mat


def test_the_resident_matrix_gives_the_same_answers_as_reading_sqlite_in_blocks(st, monkeypatch):
    mat = fill_vectors(st, 3000)
    qs = [mat[7], mat[2999], unit(3), (mat[1] + mat[2]) / np.linalg.norm(mat[1] + mat[2])]
    resident = [st.vector_scan(q, "m1", dim=DIM, top=40, min_cos=0.2) for q in qs]
    assert st._vec is not None and st._vec.mat.dtype == np.float32
    monkeypatch.setattr(store_mod, "VEC_F32_MAX_BYTES", 1)                    # force the float16 matrix
    st._vec = None
    half = [st.vector_scan(q, "m1", dim=DIM, top=40, min_cos=0.2, block=500) for q in qs]
    assert st._vec.mat.dtype == np.float16
    monkeypatch.setattr(store_mod, "VEC_RESIDENT_MAX_ROWS", 0)                # force streaming from SQLite
    st._vec = None
    streamed = [st.vector_scan(q, "m1", dim=DIM, top=40, min_cos=0.2) for q in qs]
    assert st._vec is None
    for a, b, c in zip(resident, half, streamed):
        assert [i for i, _ in a] == [i for i, _ in b] == [i for i, _ in c]
        assert [x for _, x in a] == pytest.approx([x for _, x in c], abs=1e-4)


def test_the_matrix_is_rebuilt_after_every_write_that_can_change_the_vectors(st, fm_tree):
    st.apply_scan([entry(fm_tree.docs, "a.txt")], [], roots=[str(fm_tree.docs)], complete=True)
    f = st.snapshot()[0]
    from filememory import extract
    text = "alpha beta gamma"
    st.save_blob("h1", "txt", extract.Extracted(text, 1, len(text), "t"), extract.chunk_text(text))
    st.link(f.id, "h1", "ok")
    st.ensure_vector_model("m1")
    with st._read() as con:
        cid = con.execute("SELECT id FROM chunks").fetchone()[0]
    assert st.save_vectors("m1", [(cid, embed.pack(unit(4)))]) == 1
    assert [i for i, _ in st.vector_scan(unit(4), "m1", dim=DIM, min_cos=0.9)] == [cid]
    first = st._vec
    assert st.vector_scan(unit(4), "m1", dim=DIM, min_cos=0.9) and st._vec is first                      # served from memory
    st.save_name_vectors("m1", [(f.id, embed.pack(unit(5)))])                                              # a new vector
    assert [i for i, _ in st.vector_scan(unit(5), "m1", dim=DIM, min_cos=0.9)] == [-f.id]
    assert st._vec is not first
    second = st._vec
    st.save_blob("h1", "txt", extract.Extracted(text, 1, len(text), "t"), extract.chunk_text(text))       # chunks replaced: vectors die
    assert st.vector_scan(unit(4), "m1", dim=DIM, min_cos=0.9) == [] and st._vec is not second
    st.ensure_vector_model("m2")                                                                          # another model: wiped
    assert st.vector_scan(unit(5), "m1", dim=DIM, min_cos=0.0) == [] and st.vector_scan(unit(5), "m2", dim=DIM) == []
    st.apply_scan([], [], roots=[str(fm_tree.docs)], complete=True)
    assert st.vector_scan(unit(5), "m2", dim=DIM) == []


def test_the_matrix_stays_under_about_twenty_five_megabytes_at_twenty_thousand_vectors(st):
    fill_vectors(st, 20_000)
    q = unit(0)
    tracemalloc.start()
    try:
        st.vector_scan(q, "m1", dim=DIM, min_cos=0.5)                          # builds the matrix: the worst moment
        cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert st._vec.mat.dtype == np.float16 and st._vec.mat.nbytes < 16 * 1048576          # 15 MB resident, not 30
    assert cur < 17 * 1048576 and peak < 25 * 1048576, (cur, peak)
    t0 = time.perf_counter()
    for _ in range(5):
        st.vector_scan(q, "m1", dim=DIM, min_cos=0.5)
    assert (time.perf_counter() - t0) / 5 < 0.15                              # about 20 ms here; far above that is a bug
    st.close()
    assert st.vector_scan(q, "m1", dim=DIM) is not None and st._vec is not None


def test_more_than_twenty_thousand_vectors_are_never_held_in_memory(st, monkeypatch):
    monkeypatch.setattr(store_mod, "VEC_RESIDENT_MAX_ROWS", 100)
    fill_vectors(st, 150)
    assert st.vector_scan(unit(1), "m1", dim=DIM, min_cos=-1.0, top=5) and st._vec is None


def test_the_matrix_leaves_memory_with_the_model(fm_tree):
    class Stub(embed.Embedder):
        def available(self):
            return True

        def _load(self):
            self._session = object()

        def _run(self, items, np):
            return np.ones((len(items), DIM), dtype=np.float32)

    emb = Stub(Path("nowhere"), timer_factory=FakeTimer)
    mem = FileMemory(fm_tree.data, embedder=emb)
    try:
        fill_vectors(mem.store, 10)
        mem.store.vector_scan(unit(1), "m1", dim=DIM)
        assert mem.store._vec is not None
        emb.embed(["x"])
        emb.unload()                                                            # the idle timer's path ends here too
        assert mem.store._vec is None
        mem.store.vector_scan(unit(1), "m1", dim=DIM)
        emb.embed(["x"])
        (timer,) = [t for t in FakeTimer.pending() if t.fn.__name__ == "_on_timer"]
        emb._last_used -= 1000
        timer.fire()
        assert not emb.loaded and mem.store._vec is None
    finally:
        mem.stop()


def test_a_fake_embedder_or_none_is_fine_for_the_unload_hook(fm_tree):
    mem = FileMemory(fm_tree.data, embedder=FakeEmbedder())
    mem.stop()
    mem2 = FileMemory(fm_tree.data / "x", embedder=None)
    assert hasattr(mem2.embedder, "on_unload") and mem2.store.drop_vector_cache in mem2.embedder.on_unload
    mem2.stop()


# ------------------------------------------------------------------ the speed guard itself

def test_a_warm_search_of_5600_files_takes_a_few_milliseconds(fm_tree, fm):
    t = fm_tree
    bulk = t.docs / "Projects"
    bulk.mkdir()
    for i in range(3600):
        (bulk / f"build_{i:04d}.bundle").write_bytes(b"x" * (i % 7 + 1))
    for i in range(1560):
        (t.dl / f"photo_{i:04d}.jpg").write_bytes(b"j" * (i % 5 + 1))
    for i in range(440):
        (t.docs / f"doc_{i:03d}.txt").write_text(f"document number {i} about topic{i % 40}")
    make_pdf(t.docs / "Jobs" / "CV.pdf", [["Jane Doe", "Cybersecurity analyst. SOC analyst."]])
    fm.index_now(120)
    assert fm.status()["catalogued"] >= 5600
    queries = ("cybersecurity resume", "topic7 document", "build_0042", "resume")
    for q in queries:
        fm.search(q)                                                            # warm: snapshot, derived data, SQLite pages
    samples = []
    for q in queries:
        for _ in range(5):
            t0 = time.perf_counter()
            fm.search(q)
            samples.append((time.perf_counter() - t0) * 1000)
    median = statistics.median(samples)
    print(f"\nfm.search over {fm.status()['catalogued']} files, warm: median {median:.1f} ms, max {max(samples):.1f} ms")
    assert median < 35, median                                                 # measured 3 ms (53 ms before the caches)
