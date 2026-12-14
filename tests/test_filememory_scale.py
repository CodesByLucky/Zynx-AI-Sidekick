"""File memory at scale: the work done per file must not grow with the number of documents already in the index.

Live check, real embedder: 500 documents took 34 s, 1,000 took 88 s and 3,033 over 20 minutes, because every call of
``Store.embed_job`` rewrote the ``embed_model`` mark of every blob and then sorted every blob again (about 250 ms per
call at 3,000 blobs, once per file). These tests count SQLite virtual-machine steps (a progress handler), not seconds, so
they cannot be flaky: they fail on the old code and pass when each call costs the same at 1,500 blobs as at 200.
Everything runs on ``FakeEmbedder`` (no model, no network). 
"""
from __future__ import annotations

import random
import sqlite3
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from filememory import store as store_mod  # noqa: E402
from filememory.store import LATEST, Store  # noqa: E402
from filememory_common import FakeEmbedder, fm, fm_sem, fm_tree, write  # noqa: E402,F401  (fixtures)

VEC = b"\x00" * 768
PROGRESS_EVERY = 10                              # the handler fires every this many SQLite VM instructions


@pytest.fixture
def st(fm_tree):
    s = Store(fm_tree.index_db)
    yield s
    s.close()


# ------------------------------------------------------------------ helpers

def put_blobs(st: Store, n: int, first: int = 0, chunks_of=lambda i: 2 if i % 3 == 0 else 1) -> list[str]:
    """``n`` file-backed blobs (a blob, its chunks and one 'ok' file row each), written straight into the tables."""
    hashes = []
    with st._tx() as con:
        for i in range(first, first + n):
            h = f"{i:040x}"
            hashes.append(h)
            con.execute("INSERT INTO blobs(hash,ext,pages,chars,extractor,extractor_ver,indexed_at) VALUES (?,?,?,?,?,?,?)",
                        (h, "txt", 1, 100, "text", 1, time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(1_700_000_000 + i))))
            for o in range(chunks_of(i)):
                con.execute('INSERT INTO chunks(blob,ord,start,"end") VALUES (?,?,?,?)', (h, o, 0, 10))
            con.execute("INSERT INTO files(path,root,name,ext,size,mtime_ns,kind,blob,status) VALUES (?,?,?,?,?,?,?,?,?)",
                        (f"C:/x/{i}.txt", "C:/x", f"{i}.txt", "txt", 10, 1_700_000_000_000_000_000 + i, "doc", h, "ok"))
    return hashes


def vm_steps_per_embed_job(st: Store, calls: int) -> float:
    """Mean SQLite VM steps (in units of PROGRESS_EVERY) of one ``embed_job`` call, while the embedding pass runs the way the
    indexer runs it: ask for the next blob, store the vectors of its chunks, ask again."""
    steps = [0]
    spent = 0
    with st._read() as con:
        con.set_progress_handler(lambda: steps.__setitem__(0, steps[0] + 1) or 0, PROGRESS_EVERY)
        try:
            for _ in range(calls):
                before = steps[0]
                job = st.embed_job("m1")
                spent += steps[0] - before
                assert job is not None
                st.save_vectors("m1", [(c[0], VEC) for c in job[1]])
        finally:
            con.set_progress_handler(None, 0)
    return spent / calls


# ------------------------------------------------------------------ the cost of one call

def test_embed_job_costs_the_same_at_1500_blobs_as_at_200(tmp_path):
    small, big = Store(tmp_path / "small.db"), Store(tmp_path / "big.db")
    try:
        for s, n in ((small, 200), (big, 1500)):
            put_blobs(s, n)
            s.ensure_vector_model("m1")
        cost_small = vm_steps_per_embed_job(small, 100)
        cost_big = vm_steps_per_embed_job(big, 100)
    finally:
        small.close()
        big.close()
    # old code: ~7,900 steps per call at 200 blobs and ~640,000 at 1,500 (it read every blob); new: about 18 for both
    assert cost_big < 60, cost_big
    assert cost_big < cost_small * 1.5 + 5, (cost_small, cost_big)


def test_draining_1500_blobs_stays_linear_and_marks_every_blob_complete(st):
    put_blobs(st, 1500)
    st.ensure_vector_model("m1")
    calls = 0
    with st._read() as con:
        before = con.total_changes
    steps = [0]
    with st._read() as con:
        con.set_progress_handler(lambda: steps.__setitem__(0, steps[0] + 1) or 0, PROGRESS_EVERY)
    try:
        while True:
            job = st.embed_job("m1")
            calls += 1
            if job is None:
                break
            assert calls <= 1500 + 1
            st.save_vectors("m1", [(c[0], VEC) for c in job[1]])
            if calls % 100 == 0:                                   # fail early (not after minutes) if it is not linear
                assert steps[0] / calls < 100, (calls, steps[0])    # about 30 per blob here, the old code ~7,000 at 1,500
    finally:
        with st._read() as con:
            con.set_progress_handler(None, 0)
    assert calls == 1501                                           # one call per blob, plus the one that says "done"
    with st._read() as con:
        assert con.execute("SELECT count(*) FROM blobs WHERE embed_model='m1'").fetchone()[0] == 1500
        assert con.execute("SELECT count(*) FROM blobs WHERE embed_model IS NULL").fetchone()[0] == 0
        # rows touched: 2,000 vectors + one mark per blob. The old code also re-marked in bulk on every call.
        assert con.total_changes - before <= 2000 + 1500 + 5


def test_a_call_changes_nothing_in_blobs_it_does_not_return_or_walk_past(st):
    """No full-table UPDATE per call: complete-but-unmarked blobs further down the list are left alone."""
    put_blobs(st, 40)
    st.ensure_vector_model("m1")
    with st._read() as con:                                       # the 30 oldest blobs have all their vectors already
        old = [r[0] for r in con.execute("SELECT hash FROM blobs ORDER BY indexed_at LIMIT 30")]
        for h in old:
            con.execute("INSERT INTO vectors(chunk_id, vec) SELECT id, ? FROM chunks WHERE blob=?", (VEC, h))
        before = con.total_changes
    job = st.embed_job("m1")                                      # the newest blob is incomplete: it is returned at once
    assert job is not None and job[0] not in old
    with st._read() as con:
        assert con.total_changes == before
        assert con.execute("SELECT count(*) FROM blobs WHERE embed_model IS NOT NULL").fetchone()[0] == 0


# ------------------------------------------------------------------ the indexes

def _explain(con: sqlite3.Connection, sql: str) -> list[str]:
    return [r[3] for r in con.execute("EXPLAIN QUERY PLAN " + sql)]


def test_the_indexes_exist_and_every_per_file_query_is_a_seek_not_a_scan(st):
    st.get_meta("x")
    seen: list[str] = []
    with st._read() as con:
        idx = {r[1]: [c[2] for c in con.execute(f"PRAGMA index_info({r[1]})")] for r in con.execute("PRAGMA index_list(blobs)")}
        assert idx["blobs_embed"] == ["embed_model", "indexed_at", "hash"]
        assert {r[1] for r in con.execute("PRAGMA index_list(files)")} >= {"files_pending", "files_blob_status"}
        hashes = put_blobs(st, 50)
        st.ensure_vector_model("m1")
        con.set_trace_callback(seen.append)
        try:
            st.embed_job("m1")
            st.embed_job("m1", exclude=["x" * 40])
            st.embed_job("m1", exclude=hashes)                     # nothing left to return: every branch is tried
            st.embed_pending("m1")
            st.embed_pending("m1", exclude=hashes)
            st.next_pending()
        finally:
            con.set_trace_callback(None)
        queries = [q for q in seen if q.lstrip().upper().startswith(("SELECT", "UPDATE"))]
        assert len(queries) >= 12
        for q in queries:
            plan = _explain(con, q)
            scans = [p for p in plan if p.startswith("SCAN")]
            assert not scans, (q, scans)                           # SQLite says SCAN for a full read of a table or index


def test_pending_files_come_out_newest_first_without_sorting_them_all(st):
    put_blobs(st, 5)
    with st._tx() as con:
        con.execute("UPDATE files SET status='pending'")
    with st._read() as con:
        plan = _explain(con, "SELECT id,path,ext,size,mtime_ns,attrs FROM files WHERE status='pending' "
                             "ORDER BY mtime_ns DESC LIMIT 1")
    assert not [p for p in plan if "TEMP B-TREE" in p or p.startswith("SCAN")], plan
    assert st.next_pending().path == "C:/x/4.txt"                  # the newest modification date first, as before


# ------------------------------------------------------------------ upgrade of an existing index.db

def make_v1_database(path: Path) -> None:
    """An index.db exactly as the version-1 store wrote it (only ``_v1`` ran), with data in every table that matters."""
    con = sqlite3.connect(path, isolation_level=None)
    con.execute("PRAGMA journal_mode=WAL")
    store_mod._v1(con)
    con.execute("PRAGMA user_version = 1")
    con.execute("INSERT INTO files(id,path,root,name,ext,size,mtime_ns,kind,blob,status) VALUES "
                "(1,'C:/d/a.txt','C:/d','a.txt','txt',10,5,'doc','h1','ok'),(2,'C:/d/b.txt','C:/d','b.txt','txt',10,6,'doc',NULL,'pending')")
    con.execute("INSERT INTO blobs(hash,ext,pages,chars,extractor,extractor_ver,embed_model,indexed_at) "
                "VALUES ('h1','txt',1,9,'text',1,NULL,'2026-01-01T00:00:00')")
    con.execute('INSERT INTO chunks(id,blob,ord,start,"end") VALUES (1,\'h1\',0,0,9),(2,\'h1\',1,9,18)')
    con.execute("INSERT INTO vectors(chunk_id, vec) VALUES (1, ?)", (VEC,))
    con.execute("INSERT INTO aliases(phrase,blob,picks,last_used) VALUES ('my cv','h1',3,'2026-01-02T00:00:00')")
    con.execute("INSERT INTO meta(key,value) VALUES ('vec_model','m1'),('excluded','[\"c:\\\\private\"]')")
    names = {r[1] for r in con.execute("PRAGMA index_list(files)")}
    assert {"files_blob", "files_status"} <= names                 # what the old file really has
    con.close()


def test_an_existing_index_upgrades_in_place_and_loses_nothing(fm_tree):
    make_v1_database(fm_tree.index_db)
    s = Store(fm_tree.index_db)
    try:
        assert s.aliases() == [("my cv", "h1", 3)]                 # what you taught it survives
        assert s.excluded() == ["c:\\private"] and s.vector_model() == "m1"
        with s._read() as con:
            assert con.execute("PRAGMA user_version").fetchone()[0] == LATEST >= 2
            assert con.execute("SELECT count(*) FROM files").fetchone()[0] == 2
            assert con.execute("SELECT count(*) FROM chunks").fetchone()[0] == 2
            assert con.execute("SELECT count(*) FROM vectors").fetchone()[0] == 1
            names = {r[1] for r in con.execute("SELECT type, name FROM sqlite_master WHERE type='index'")}
            assert {"blobs_embed", "files_pending", "files_blob_status"} <= names
            assert not names & {"files_status", "files_blob"}      # replaced by the two-column versions
        assert not fm_tree.index_db.with_name("index.db.bad").exists() and s.rebuilt == 0
        job = s.embed_job("m1")                                    # and the new queries work on the old data
        assert job is not None and job[0] == "h1" and [c[0] for c in job[1]] == [2] and job[2][0][1] == "C:/d/a.txt"
        assert s.next_pending().path == "C:/d/b.txt"
    finally:
        s.close()


def test_the_upgrade_is_one_step_and_running_it_again_changes_nothing(fm_tree):
    con = sqlite3.connect(fm_tree.index_db, isolation_level=None)
    assert store_mod.migrate(con) == LATEST
    before = con.execute("SELECT name, sql FROM sqlite_master ORDER BY name").fetchall()
    assert store_mod.migrate(con) == LATEST
    store_mod._v2(con)                                             # even a repeated step is harmless (IF NOT EXISTS / IF EXISTS)
    assert con.execute("SELECT name, sql FROM sqlite_master ORDER BY name").fetchall() == before
    con.close()


# ------------------------------------------------------------------ same answers as before

def _old_embed_job(st: Store, model_id: str, exclude=()):
    """The algorithm as it was before the fix (copied from the old ``Store.embed_job``): mark every complete blob, then
    take the newest one that still lacks a vector."""
    with st._tx(snap=False, vec=False) as con:
        con.execute("UPDATE blobs SET embed_model=? WHERE (embed_model IS NULL OR embed_model<>?) AND "
                    "NOT EXISTS (SELECT 1 FROM chunks c WHERE c.blob=blobs.hash AND "
                    "NOT EXISTS (SELECT 1 FROM vectors v WHERE v.chunk_id=c.id))", (model_id, model_id))
        skip = ",".join("?" * len(exclude))
        row = con.execute("SELECT b.hash FROM blobs b WHERE (b.embed_model IS NULL OR b.embed_model<>?) AND " + Store._EMBEDDABLE +
                          (f" AND b.hash NOT IN ({skip})" if exclude else "") + " ORDER BY b.indexed_at DESC, b.hash LIMIT 1",
                          (model_id, *exclude)).fetchone()
        if row is None:
            return None
        h = row[0]
        chunks = con.execute('SELECT c.id, c.ord, c.start, c."end" FROM chunks c WHERE c.blob=? AND NOT EXISTS '
                             "(SELECT 1 FROM vectors v WHERE v.chunk_id=c.id) ORDER BY c.ord", (h,)).fetchall()
        files = con.execute("SELECT id, path, size, mtime_ns FROM files WHERE blob=? AND status='ok' "
                            "ORDER BY mtime_ns DESC", (h,)).fetchall()
        return h, [tuple(c) for c in chunks], [tuple(f) for f in files]


def _old_embed_pending(st: Store, model_id: str, exclude=()) -> bool:
    skip = f" AND b.hash NOT IN ({','.join('?' * len(exclude))})" if exclude else ""
    with st._read() as con:
        if con.execute("SELECT 1 FROM blobs b JOIN chunks c ON c.blob=b.hash WHERE (b.embed_model IS NULL OR "
                       "b.embed_model<>?) AND " + Store._EMBEDDABLE + skip +
                       " AND NOT EXISTS (SELECT 1 FROM vectors v WHERE v.chunk_id=c.id) LIMIT 1",
                       (model_id, *exclude)).fetchone():
            return True
        return con.execute("SELECT 1 FROM files f WHERE f.kind='doc' AND f.status IN ('ok','skipped','error','pending') "
                           "AND NOT EXISTS (SELECT 1 FROM vectors v WHERE v.chunk_id=-f.id) LIMIT 1").fetchone() is not None


def _populate(st: Store, seed: int) -> list[str]:
    """A messy index: complete and half-embedded blobs, blobs with no chunks, project blobs, orphans, blobs whose only file
    is not 'ok', copies (two files, one blob), tied dates, blobs already marked complete."""
    rnd = random.Random(seed)
    hashes = []
    with st._tx() as con:
        for i in range(70):
            h = f"b{i:03d}" if i % 11 else f"proj:{i:03d}"
            hashes.append(h)
            stamp = f"2026-01-{1 + rnd.randrange(4):02d}T00:00:00"                # few distinct dates: many ties
            mark = rnd.choice([None, None, None, "m1"])
            con.execute("INSERT INTO blobs(hash,ext,pages,chars,extractor,extractor_ver,indexed_at,embed_model) "
                        "VALUES (?,?,?,?,?,?,?,?)", (h, "txt", 1, 10, "text", 1, stamp, mark))
            for o in range(rnd.choice([0, 1, 1, 2, 3])):
                cid = con.execute('INSERT INTO chunks(blob,ord,start,"end") VALUES (?,?,?,?)', (h, o, 0, 10)).lastrowid
                if rnd.random() < 0.4:
                    con.execute("INSERT INTO vectors(chunk_id, vec) VALUES (?,?)", (cid, VEC))
            if h.startswith("proj:") or i % 13 == 5:
                continue                                                          # a project / an orphan: no file
            for k in range(rnd.choice([1, 1, 2])):
                con.execute("INSERT INTO files(path,root,name,ext,size,mtime_ns,kind,blob,status) VALUES (?,?,?,?,?,?,?,?,?)",
                            (f"C:/x/{i}_{k}.txt", "C:/x", f"{i}_{k}.txt", "txt", 10, i * 10 + k, "doc", h,
                             "error" if i % 7 == 3 else "ok"))
        con.execute("INSERT INTO vectors(chunk_id, vec) SELECT -id, ? FROM files", (VEC,))     # every name has its vector:
    return hashes                                       # embed_pending then depends on the blobs alone


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_embed_job_and_embed_pending_give_the_same_answers_as_the_old_algorithm(tmp_path, seed):
    new, old = Store(tmp_path / "new.db"), Store(tmp_path / "old.db")
    try:
        pool = _populate(new, seed)
        _populate(old, seed)
        for s in (new, old):
            s.set_meta("vec_model", "m1")                         # (not ensure_vector_model: that clears every mark)
        rnd = random.Random(seed * 7)
        done = looks = 0
        while True:
            looks += 1
            assert looks < 2000
            exclude = rnd.sample(pool, rnd.choice([0, 0, 3, 12]))
            a, b = new.embed_job("m1", exclude), _old_embed_job(old, "m1", exclude)
            assert a == b
            assert new.embed_pending("m1", exclude) == _old_embed_pending(old, "m1", exclude)
            if a is None:
                if not exclude:
                    break
                continue
            # store the vectors of some of the chunks it asked for (all of them, or only the first)
            take = a[1][:rnd.choice([1, len(a[1])])]
            for s in (new, old):
                s.save_vectors("m1", [(c[0], VEC) for c in take])
            done += 1
            assert done < 500
        assert done > 10                                           # the state really had work in it
        assert new.embed_pending("m1") == _old_embed_pending(old, "m1")
        with new._read() as cn, old._read() as co:
            q = ("SELECT hash, embed_model FROM blobs b WHERE " + Store._EMBEDDABLE + " ORDER BY hash")
            assert cn.execute(q).fetchall() == co.execute(q).fetchall()      # every file-backed blob ends up marked alike
            assert cn.execute("SELECT count(*) FROM vectors").fetchone() == co.execute("SELECT count(*) FROM vectors").fetchone()
    finally:
        new.close()
        old.close()


def test_project_blobs_and_blobs_of_files_that_are_not_ok_are_never_returned(st):
    put_blobs(st, 3)
    with st._tx() as con:
        con.execute("INSERT INTO blobs(hash,ext,indexed_at) VALUES ('proj:abc','project','2030-01-01T00:00:00')")
        con.execute('INSERT INTO chunks(blob,ord,start,"end") VALUES (\'proj:abc\',0,0,5)')
        con.execute("UPDATE files SET status='error' WHERE blob=?", (f"{2:040x}",))
    st.ensure_vector_model("m1")
    seen = []
    while (job := st.embed_job("m1")) is not None:
        seen.append(job[0])
        st.save_vectors("m1", [(c[0], VEC) for c in job[1]])
    assert seen == [f"{1:040x}", f"{0:040x}"]                       # newest first; the project and the failed file are skipped
    assert not st.embed_pending("m1") or st.name_job(1)


def test_a_blob_marked_by_another_model_is_embedded_again_for_this_one(st):
    put_blobs(st, 2)
    with st._tx() as con:
        con.execute("UPDATE blobs SET embed_model='old-model' WHERE hash=?", (f"{1:040x}",))
        con.execute("UPDATE blobs SET embed_model='zzz-model' WHERE hash=?", (f"{0:040x}",))
        con.execute("DELETE FROM vectors")
    st.set_meta("vec_model", "m1")
    assert st.embed_pending("m1")
    assert st.embed_job("m1")[0] == f"{1:040x}"                     # the 'less' side of the model id
    st.save_vectors("m1", [(c[0], VEC) for c in st.embed_job("m1")[1]])
    assert st.embed_job("m1")[0] == f"{0:040x}"                     # and the 'greater' side
    assert st.embed_job("m1", exclude=[f"{0:040x}"]) is None


# ------------------------------------------------------------------ the whole pass, and idle

PER_FILE_CALLS = ("next_pending", "pending_count", "blob_info", "save_blob", "link", "set_stat", "embed_job", "embed_pending",
                  "save_vectors", "name_job", "save_name_vectors")


def _index_batch(mem, files: int, root: Path) -> float:
    """Index ``files`` new small documents with the fake embedder. Returns the SQLite VM steps (units of PROGRESS_EVERY) per
    file spent in the store calls the indexer makes for every file (not the once-per-scan work)."""
    for i in range(files):
        write(root / f"doc{i:04d}.txt", f"report number {i} about budget travel garden " + "words " * 20)
    mem.embedder = FakeEmbedder()
    mem.indexer._next_scan = 0.0                                   # a new scan now, to find the new files
    store, steps, spent = mem.store, [0], [0]
    with store._read() as con:
        con.set_progress_handler(lambda: steps.__setitem__(0, steps[0] + 1) or 0, PROGRESS_EVERY)
    originals = {}

    def wrap(name):
        fn = getattr(store, name)
        originals[name] = fn

        def timed(*a, **k):
            before = steps[0]
            try:
                return fn(*a, **k)
            finally:
                spent[0] += steps[0] - before
        setattr(store, name, timed)

    for name in PER_FILE_CALLS:
        wrap(name)
    try:
        mem.index_now(120)
    finally:
        for name, fn in originals.items():
            setattr(store, name, fn)
        with store._read() as con:
            con.set_progress_handler(None, 0)
    return spent[0] / files


def test_indexing_cost_per_file_does_not_grow_with_the_size_of_the_tree(fm_tree, fm):
    """The text pass finishes before the meaning pass starts, so a batch of N new files is N blobs waiting to be embedded at
    once. The old code read all of them for each file it embedded: per file ~1,000 steps for 60 files, ~6,000 for 360."""
    small = _index_batch(fm, 60, fm_tree.docs / "A")
    big = _index_batch(fm, 360, fm_tree.docs / "B")                  # 6x the files, into an index that already holds 60
    st = fm.store.status(fm.embedder.model_id)
    assert st["indexed"] == 420 and st["embed_waiting"] == 0 and st["names_embedded"] == 420
    assert big < small * 1.6 + 20, (small, big)                      # about 66 and 55: no growth with the batch


def test_a_finished_index_is_idle_no_writes_no_threads_no_timers(fm_tree, fm_sem):
    for i in range(12):
        write(fm_tree.docs / f"n{i}.txt", f"note {i} about gardens and budgets")
    fm_sem.index_now(60)
    st = fm_sem.store
    assert st.status(fm_sem.embedder.model_id)["embed_waiting"] == 0 and not fm_sem.indexer.has_work()
    threads, timer = threading.active_count(), st._cache_timer
    with st._read() as con:
        changes = con.total_changes
    for _ in range(5):                                             # five "looks" while idle, as the indexer's loop makes
        prog = fm_sem.indexer.run_once(200)
        assert not prog.more and prog.files == 0
    with st._read() as con:
        assert con.total_changes == changes                         # nothing was written
    assert threading.active_count() == threads and st._cache_timer is timer     # nothing was started
    assert not fm_sem.indexer.running                               # (no polling thread exists unless start() was called)


def test_the_full_fake_pipeline_embeds_everything_and_search_still_finds_it(fm_tree, fm_sem):
    write(fm_tree.docs / "Rent agreement.txt", "tenant landlord flat lease deposit monthly rent due on the first")
    write(fm_tree.docs / "Marks.txt", "semester grades cgpa result sheet for the final year")
    for i in range(40):
        write(fm_tree.docs / f"filler{i}.txt", f"filler text number {i} about weather and cooking")
    fm_sem.index_now(60)
    st = fm_sem.store.status(fm_sem.embedder.model_id)
    assert st["embedded"] == st["chunks"] and st["embed_waiting"] == 0 and st["names_embedded"] == 42
    with fm_sem.store._read() as con:
        assert con.execute("SELECT count(*) FROM blobs WHERE embed_model IS NULL").fetchone()[0] == 0
    assert [h.name for h in fm_sem.search("rental contract for my apartment").hits][:1] == ["Rent agreement.txt"]
    assert [h.name for h in fm_sem.search("exam results").hits][:1] == ["Marks.txt"]
