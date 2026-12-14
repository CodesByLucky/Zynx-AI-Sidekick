"""File memory P2 without the real model: vectors in the store, the embedding pass of the indexer, the meaning source in
the hybrid search, the fallback to P0 + P1, and learned aliases. Everything runs on ``FakeEmbedder`` (see
filememory_common): no download, no onnxruntime. """
from __future__ import annotations

import inspect
import logging
import os
import sys
import time
import tracemalloc
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

import filememory  # noqa: E402
from filememory import embed, extract, indexer, search as S  # noqa: E402
from filememory.catalog import Entry  # noqa: E402
from filememory.indexer import Indexer  # noqa: E402
from filememory.store import Store  # noqa: E402
from filememory_common import (CANARY, FakeEmbedder, fm, fm_sem, fm_tree, make_pdf, write)  # noqa: E402,F401

DIM = 384


def unit(i: int, j: int | None = None):
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    if j is not None:
        v[j] = 1.0
    return v / np.linalg.norm(v)


def names_of(res):
    return [h.name for h in res.hits]


def entry(root: Path, name: str, size: int = 10, mtime: int = 1, kind: str = "doc") -> Entry:
    return Entry(str(root / name), name, name.rsplit(".", 1)[-1], size, mtime, 0, kind, str(root), "pending")


@pytest.fixture
def st(fm_tree):
    s = Store(fm_tree.index_db)
    yield s
    s.close()


def put(st: Store, h: str, text: str) -> list[int]:
    st.save_blob(h, "txt", extract.Extracted(text, 1, len(text), "text"), extract.chunk_text(text))
    with st._read() as con:
        return [r[0] for r in con.execute("SELECT id FROM chunks WHERE blob=? ORDER BY ord", (h,))]


def add_file(st: Store, fm_tree, name: str, blob: str | None, status: str = "ok") -> int:
    st.apply_scan([*st.snapshot(), entry(fm_tree.docs, name)], [], roots=[str(fm_tree.docs)], complete=True)
    row = next(e for e in st.snapshot() if e.name == name)
    st.link(row.id, blob, status)
    return row.id


def doc(st: Store, fm_tree, name: str, blob: str, text: str) -> tuple[int, list[int]]:
    """A file row first (an unreferenced blob is swept at the next scan), then its text, then the link."""
    fid = add_file(st, fm_tree, name, None)
    ids = put(st, blob, text)
    st.link(fid, blob, "ok")
    return fid, ids


def vec_count(st: Store, where: str = "1") -> int:
    with st._read() as con:
        return con.execute(f"SELECT count(*) FROM vectors WHERE {where}").fetchone()[0]


# ------------------------------------------------------------------ the store

def test_vectors_are_float16_768_bytes_and_die_with_their_chunks(st, fm_tree):
    _, ids = doc(st, fm_tree, "a.txt", "h1", "alpha beta gamma")
    assert st.ensure_vector_model("m1") is False                       # nothing to wipe on a fresh index
    assert st.save_vectors("m1", [(ids[0], embed.pack(unit(3)))]) == 1
    with st._read() as con:
        assert con.execute("SELECT length(vec) FROM vectors").fetchone()[0] == 768
    put(st, "h1", "alpha beta gamma")                                  # the file changed: its blob is written again
    assert vec_count(st) == 0                                          # old chunks are gone, so are their vectors
    ids = put(st, "h2", "delta")
    st.save_vectors("m1", [(ids[0], embed.pack(unit(4)))])
    st.apply_scan([], [], roots=[str(fm_tree.docs)], complete=True)   # every file gone: orphan blobs are swept
    assert vec_count(st) == 0


def test_forgetting_a_folder_removes_the_vectors_of_its_files(st, fm_tree):
    sub = fm_tree.docs / "Private"
    st.apply_scan([entry(fm_tree.docs, "x.txt")], [], roots=[str(fm_tree.docs)], complete=True)
    st.apply_scan([Entry(str(sub / "x.txt"), "x.txt", "txt", 10, 1, 0, "doc", str(fm_tree.docs), "pending")], [],
                  roots=[str(fm_tree.docs)], complete=True)
    f = st.snapshot()[0]
    ids = put(st, "hx", "secret thoughts")
    st.link(f.id, "hx", "ok")
    st.ensure_vector_model("m1")
    st.save_vectors("m1", [(ids[0], embed.pack(unit(1)))])
    st.save_name_vectors("m1", [(f.id, embed.pack(unit(2)))])
    assert vec_count(st) == 2
    st.forget_folder(sub)
    assert vec_count(st) == 0


def test_name_vectors_belong_to_the_file_and_a_reused_id_inherits_nothing(st, fm_tree):
    st.ensure_vector_model("m1")
    fid = add_file(st, fm_tree, "a.txt", None)
    assert st.save_name_vectors("m1", [(fid, embed.pack(unit(5)))]) == 1
    assert vec_count(st, "chunk_id = %d" % -fid) == 1
    st.apply_scan([entry(fm_tree.docs, "b.txt")], [], roots=[str(fm_tree.docs)], complete=True)   # a.txt gone, b.txt new
    assert vec_count(st) == 0
    (b,) = st.snapshot()
    assert st.name_job(10) == [(b.id, "b.txt")]                       # the new file has no vector, whatever id it got
    assert st.save_name_vectors("m1", [(9999, embed.pack(unit(1)))]) == 0      # no such file: ignored


def test_a_different_model_wipes_the_vectors_and_marks_every_blob_not_embedded(st, fm_tree):
    _, ids = doc(st, fm_tree, "a.txt", "h1", "alpha beta")
    st.ensure_vector_model("m1")
    st.save_vectors("m1", [(ids[0], embed.pack(unit(1)))])
    assert st.embed_job("m1") is None and st.has_vectors("m1")         # complete: marked as such
    with st._read() as con:
        assert con.execute("SELECT embed_model FROM blobs WHERE hash='h1'").fetchone()[0] == "m1"
    assert st.ensure_vector_model("m2") is True                        # new model: wipe
    assert vec_count(st) == 0 and not st.has_vectors("m2") and st.vector_model() == "m2"
    with st._read() as con:
        assert con.execute("SELECT embed_model FROM blobs WHERE hash='h1'").fetchone()[0] is None
    job = st.embed_job("m2")
    assert job is not None and job[0] == "h1" and [c[0] for c in job[1]] == ids       # waiting again, lazily
    assert st.save_vectors("m1", [(ids[0], embed.pack(unit(1)))]) == 0               # a late write of the old model is dropped


def test_saving_a_vector_for_a_chunk_that_no_longer_exists_is_ignored(st, fm_tree):
    st.ensure_vector_model("m1")
    assert st.save_vectors("m1", [(424242, embed.pack(unit(1)))]) == 0 and vec_count(st) == 0


def test_vector_scan_ranks_by_cosine_in_blocks_and_ignores_rows_of_the_wrong_size(st):
    st.ensure_vector_model("m1")
    with st._tx() as con:
        for i in range(1, 11):
            con.execute("INSERT INTO vectors(chunk_id, vec) VALUES (?,?)", (i, embed.pack(unit(i, 100 + i))))
        con.execute("INSERT INTO vectors(chunk_id, vec) VALUES (?,?)", (11, b"\x00" * 10))        # damaged: wrong length
        con.execute("INSERT INTO vectors(chunk_id, vec) VALUES (?,?)", (12, None))
    q = unit(3)
    full = st.vector_scan(q, "m1", dim=DIM, top=5, block=4096)
    small = st.vector_scan(q, "m1", dim=DIM, top=5, block=3)           # blocks of 3 rows give the same answer
    assert [i for i, _ in full] == [i for i, _ in small] and full[0][0] == 3
    assert full[0][1] == pytest.approx(0.7071, abs=1e-2) and len(full) == 5
    assert [i for i, _ in st.vector_scan(q, "m1", dim=DIM, top=5, min_cos=0.5)] == [3]
    assert st.vector_scan(q, "other-model", dim=DIM) == []             # vectors of another model are not comparable
    assert st.owners([3, -4, 99]) == {}                                # (no chunk rows here: nothing to name)


def test_a_scan_of_15000_vectors_is_fast_and_never_holds_a_decoded_copy(st):
    rng = np.random.default_rng(7)
    mat = rng.normal(size=(15000, DIM)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    st.ensure_vector_model("m1")
    with st._tx() as con:
        con.executemany("INSERT INTO vectors(chunk_id, vec) VALUES (?,?)",
                        [(i + 1, mat[i].astype(np.float16).tobytes()) for i in range(15000)])
    q = mat[1234]
    st.vector_scan(q, "m1", dim=DIM)                                   # warm
    t0 = time.perf_counter()
    res = st.vector_scan(q, "m1", dim=DIM, top=120, min_cos=0.3)
    ms = (time.perf_counter() - t0) * 1000
    assert res[0][0] == 1235 and res[0][1] > 0.99
    assert ms < 300, ms                                                # about 50 ms on the owner's PC; a generous cap here
    tracemalloc.start()
    try:
        st.vector_scan(q, "m1", dim=DIM)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20 * 1024 * 1024, peak                               # one 4096-row block at a time; a full float32 copy is 23 MB


def test_embed_job_picks_file_backed_blobs_only_and_respects_the_exclusion_list(st, fm_tree):
    f1, ids1 = doc(st, fm_tree, "a.txt", "h1", "alpha beta")
    doc(st, fm_tree, "b.txt", "h2", "gamma delta")
    put(st, "proj:abc", "a project readme")                             # a project: its text is nowhere to be re-read from
    st.ensure_vector_model("m1")
    first = st.embed_job("m1")
    assert first[0] in ("h1", "h2") and first[2] and first[2][0][1].endswith((".txt",))
    other = st.embed_job("m1", exclude=[first[0]])
    assert other[0] != first[0] and st.embed_job("m1", exclude=["h1", "h2"]) is None
    assert st.embed_pending("m1")
    assert not st.embed_pending("m1", exclude=["h1", "h2"]) or st.name_job(5)        # only the two file names are left
    st.save_vectors("m1", [(ids1[0], embed.pack(unit(1)))])
    assert st.embed_job("m1", exclude=["h2"]) is None                  # h1 is complete now
    assert f1 and st.status("m1")["embedded"] == 1 and st.status("m1")["embed_waiting"] == 1


def test_status_counts_chunks_with_and_without_a_vector(st, fm_tree):
    _, ids = doc(st, fm_tree, "a.txt", "h1", "alpha " * 400)           # 2400 characters: three chunks
    assert len(ids) >= 3
    s0 = st.status("m1")
    assert (s0["embedded"], s0["embed_waiting"], s0["names_embedded"]) == (0, len(ids), 0)
    st.ensure_vector_model("m1")
    st.save_vectors("m1", [(ids[0], embed.pack(unit(1)))])
    s1 = st.status("m1")
    assert (s1["embedded"], s1["embed_waiting"]) == (1, len(ids) - 1)
    assert st.status("m2")["embedded"] == 0                            # vectors of another model do not count
    assert st.status()["embedded"] == 0                                # and no model named, no claim


# ------------------------------------------------------------------ the embedding pass

SCENE = {
    "Offer_letter_Acme.txt": "We are pleased to offer you a three month traineeship with a monthly stipend.",
    "Electricity_Bill.txt": "Units consumed 312. Amount payable 2188 by the fifth.",
    "Recipe_Dal.txt": "Soak the lentils overnight and simmer with butter.",
}


def scene(t, files=None):
    for name, text in (files or SCENE).items():
        write(t.docs / name, text)


def test_the_pass_embeds_every_chunk_and_every_document_name_then_stops(fm_tree, fm_sem):
    scene(fm_tree)
    fm = fm_sem
    assert not fm.embedder.loaded                                       # nothing yet: the model is not touched at start-up
    p = fm.index_now(30)
    assert not p.more
    s = fm.status()
    assert s["chunks"] == 3 and s["embedded"] == 3 and s["embed_waiting"] == 0 and s["names_embedded"] == 3
    assert s["semantic"]["available"] and s["semantic"]["chunks_done"] == 3 and s["semantic"]["names_done"] == 3
    assert fm.embedder.loaded and fm.embedder.loads == 1
    calls = len(fm.embedder.calls)
    fm.index_now(30)
    assert len(fm.embedder.calls) == calls                              # nothing left: the model is not called again
    with fm.store._read() as con:
        assert con.execute("SELECT count(*) FROM blobs WHERE embed_model=?", (fm.embedder.model_id,)).fetchone()[0] == 3


def test_it_waits_for_the_text_pass_to_finish_first(fm_tree, fm_sem):
    scene(fm_tree, {f"n{i}.txt": f"note number {i} about subject{i}" for i in range(8)})
    fm = fm_sem
    seen: list[int] = []
    real = fm.embedder.embed

    def spy(texts, is_query=False):
        seen.append(fm.store.pending_count())
        return real(texts, is_query)

    fm.embedder.embed = spy
    fm.index_now(30)
    assert seen and set(seen) == {0}                                    # every embedding call came after the last file was read
    assert fm.status()["embedded"] == 8


def test_one_unit_embeds_a_few_chunks_not_a_whole_book(fm_tree, fm_sem):
    words = " ".join(f"word{i}" for i in range(400))                    # about 2,800 characters: 4 chunks of 800
    scene(fm_tree, {"book.txt": words})
    fm = fm_sem
    fm.index_now(30)
    assert fm.status()["chunks"] >= 3
    sizes = [n for n, q in fm.embedder.calls if not q]
    assert max(sizes) <= max(2, indexer.EMBED_MAX_PER_UNIT) and sum(sizes) == fm.status()["chunks"] + 1   # chunks + one name
    assert any(n == 2 for n in sizes) or all(n == 1 for n in sizes)    # about two 800-character chunks per model call


def test_run_once_does_embedding_in_bounded_steps_and_reports_more(fm_tree, fm_sem):
    scene(fm_tree, {f"d{i:02d}.txt": f"document {i} about topic{i}" for i in range(12)})
    fm = fm_sem
    ind = Indexer(fm, gate=lambda: True, priority=lambda: None)
    while ind._scan is not None or ind._next_scan is None or fm.store.pending_count():
        ind.run_once(max_ms=0)
    assert fm.embedder.calls == [] or fm.store.pending_count() == 0
    rounds = 0
    while ind.run_once(max_ms=0).more:                                 # a zero budget still makes progress, one step at a time
        rounds += 1
        assert rounds < 200
    assert fm.status()["embedded"] == 12 and fm.status()["names_embedded"] == 12


def test_the_model_loads_only_when_there_is_embedding_work(fm_tree, fm_sem):
    fm = fm_sem
    write(fm_tree.dl / "photo.png", "not a document")
    fm.index_now(30)
    assert fm.embedder.calls == [] and not fm.embedder.loaded and fm.embedder.loads == 0     # nothing to embed
    write(fm_tree.docs / "note.txt", "something to embed")
    fm.store.set_meta("last_scan", "0")
    fm.indexer._next_scan = None
    fm.index_now(30)
    assert fm.embedder.loads == 1 and fm.status()["embedded"] == 1


def test_no_model_means_no_meaning_pass_and_nothing_else_changes(fm_tree):
    mem = filememory.get()                                              # the real Embedder, pointed at an empty folder
    assert not mem.embedder.available()
    scene(fm_tree)
    p = mem.index_now(30)
    assert not p.more and not mem.indexer.has_work()                    # it does not spin waiting for a model that is not there
    s = mem.status()
    assert s["indexed"] == 3 and s["embedded"] == 0 and s["embed_waiting"] == 3 and s["semantic"]["available"] is False
    assert not (fm_tree.data / "models").exists() or not list((fm_tree.data / "models").rglob("*.onnx"))


def test_a_model_that_goes_missing_halfway_stops_the_pass_quietly_and_says_so(fm_tree, fm_sem, monkeypatch):
    import types

    reports: list[tuple] = []
    monkeypatch.setitem(sys.modules, "health", types.SimpleNamespace(report=lambda c, ok, d="": reports.append((c, ok, d))))
    scene(fm_tree)
    fm = fm_sem
    real = fm.embedder.embed
    fm.embedder.embed = lambda texts, is_query=False: (_ for _ in ()).throw(embed.EmbedUnavailable("gone"))
    p = fm.index_now(30)
    assert not p.more and fm.status()["indexed"] == 3                   # text search is untouched
    assert ("indexer", False, "the embedding model would not load; meaning search is off") in reports
    fm.embedder.embed = real
    assert not fm.indexer.has_work()                                     # it leaves a model that failed alone for a while
    fm.indexer._embed_off_until = 0.0                                    # (that while is over)
    fm.index_now(30)
    assert fm.status()["embedded"] == 3                                  # and it picks up again when the model is back


def test_one_blob_that_cannot_be_embedded_is_set_aside_and_the_rest_continue(fm_tree, fm_sem):
    scene(fm_tree)
    fm = fm_sem
    fm.embedder.fail_next = 1
    ind = Indexer(fm, gate=lambda: True, clock=time.monotonic, priority=lambda: None)
    fm.indexer = ind
    for _ in range(300):
        if not ind.run_once(200).more:
            break
    s = fm.status()
    assert s["embedded"] == 2 and s["names_embedded"] == 3 and ind.last_error == "RuntimeError"
    assert len(ind._defer) == 1                                          # the failed one waits, it does not block the others
    for blob in list(ind._defer):
        ind._defer[blob] = 0.0                                           # the wait is over
    while ind.run_once(200).more:
        pass
    assert fm.status()["embedded"] == 3


def test_a_file_changed_after_it_was_indexed_is_skipped_until_the_scan_sees_it(fm_tree, fm_sem):
    scene(fm_tree)
    fm = fm_sem
    ind = Indexer(fm, gate=lambda: True, priority=lambda: None)
    fm.indexer = ind
    while fm.store.pending_count() or ind._scan is not None or ind._next_scan is None:
        ind.run_once(0)
    f = fm_tree.docs / "Offer_letter_Acme.txt"
    f.write_text("Completely different words about astronomy.", encoding="utf-8")        # edited before its vectors were made
    os.utime(f, (time.time() + 20, time.time() + 20))
    while ind.run_once(200).more:
        pass
    assert fm.status()["embedded"] == 2                                   # the stale one was not embedded with the wrong text
    fm.scan_now()                                                          # the scan notices, the text pass re-reads, then embeds
    ind._defer.clear()
    while ind.run_once(200).more:
        pass
    assert fm.status()["embedded"] == 3 and fm.status()["embed_waiting"] == 0


def test_exact_copies_are_embedded_once_but_each_name_is(fm_tree, fm_sem):
    scene(fm_tree, {"CV.txt": "analyst of threats"})
    (fm_tree.dl / "CV (1).txt").write_bytes((fm_tree.docs / "CV.txt").read_bytes())
    fm = fm_sem
    fm.index_now(30)
    s = fm.status()
    assert s["chunks"] == 1 and s["embedded"] == 1 and s["names_embedded"] == 2


def test_secret_named_files_and_images_get_no_vectors_at_all(fm_tree, fm_sem):
    scene(fm_tree, {"plain.txt": "an ordinary note", "my_password.txt": f"hunter2 {CANARY}", ".env": f"KEY=1 {CANARY}"})
    write(fm_tree.dl / "holiday.png", "pixels")
    fm = fm_sem
    fm.index_now(30)
    texts_seen = fm.embedder.calls
    assert fm.status()["names_embedded"] == 1 and fm.status()["embedded"] == 1
    assert sum(n for n, _ in texts_seen) == 2                           # one chunk and one name: nothing else was ever embedded
    with fm.store._read() as con:
        assert con.execute("SELECT count(*) FROM vectors").fetchone()[0] == 2


def test_the_pass_obeys_the_gate_pause_stop_and_rebuild(fm_tree, fm_sem):
    scene(fm_tree)
    fm = fm_sem
    shut = Indexer(fm, gate=lambda: False, priority=lambda: None)
    shut.start()
    time.sleep(0.2)
    shut.stop()
    assert fm.embedder.calls == []                                       # a closed gate: nothing, not even a model load
    ind = fm.indexer = Indexer(fm, gate=lambda: True, priority=lambda: None)
    ind.pause()
    sleeps: list[float] = []
    ind._sleep_fn = lambda s: (sleeps.append(s), ind._stop.set() if len(sleeps) >= 2 else None)
    ind._loop()
    assert fm.embedder.calls == [] and ind.paused
    ind._stop.clear()
    ind.resume()
    while ind.run_once(200).more:
        pass
    assert fm.status()["embedded"] == 3
    fm.store.record_alias("offer", ["h"])
    ind.rebuild()                                                        # start over: text and vectors go, what you taught stays
    s = fm.status()
    assert s["catalogued"] == 0 and s["embedded"] == 0 and fm.store.aliases()
    with fm.store._read() as con:
        assert con.execute("SELECT count(*) FROM vectors").fetchone()[0] == 0
    while ind.run_once(200).more:
        pass
    assert fm.status()["embedded"] == 3 and fm.status()["names_embedded"] == 3       # and it all comes back
    unloads = fm.embedder.unloads
    ind.stop()
    assert fm.embedder.unloads == unloads + 1 and not fm.embedder.loaded             # stop frees the model


def test_a_real_thread_embeds_in_the_background_under_the_gate(fm_tree, fm_sem):
    scene(fm_tree)
    fm = fm_sem
    fm.indexer = ind = Indexer(fm, gate=lambda: True, priority=lambda: None)
    ind.start()
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if fm.store.exists() and fm.status()["embedded"] == 3 and fm.status()["names_embedded"] == 3:
            break
        time.sleep(0.05)
    ind.stop()
    assert fm.status()["embedded"] == 3 and not ind.running


def test_a_new_model_id_re_embeds_everything_lazily(fm_tree, fm_sem):
    scene(fm_tree)
    fm = fm_sem
    fm.index_now(30)
    assert fm.status()["embedded"] == 3
    fm.embedder.model_id = "fake-test-2"
    assert fm.indexer.has_work()                                          # the old vectors no longer count
    assert fm.status()["embedded"] == 0
    fm.index_now(30)
    s = fm.status()
    assert s["embedded"] == 3 and s["names_embedded"] == 3 and fm.store.vector_model() == "fake-test-2"


def test_embedding_never_writes_text_or_vectors_to_the_logs(fm_tree, fm_sem, caplog):
    caplog.set_level(logging.DEBUG)
    scene(fm_tree, {"cv.txt": f"{CANARY} analyst"})
    fm = fm_sem
    fm.embedder.fail_next = 1
    fm.index_now(30)
    fm.indexer._defer.clear()
    fm.index_now(30)
    fm.search("zebra quokka canary")
    for word in ("Zebra", "quokka", "canary", "7731", "confidential", "0.0", "tensor"):
        assert word.lower() not in caplog.text.lower(), word


# ------------------------------------------------------------------ meaning in the search

def meaning_scene(t):
    scene(t, {
        "Offer_letter_Acme.txt": "We are pleased to offer you a three month traineeship with a monthly stipend.",
        "Electricity_Bill.txt": "Units consumed 312. Amount payable 2188 by the fifth.",
        "Lease_Saket.txt": "The tenant shall remit rent every month to the landlord for the apartment.",
        "Marks_Sem6.txt": "Semester examination. SGPA 8.7 CGPA 8.4. Result passed.",
    })


def test_a_file_is_found_by_meaning_when_no_word_is_shared(fm_tree, fm_sem):
    meaning_scene(fm_tree)
    fm = fm_sem
    fm.index_now(30)
    for query, gold in [("the doc about my internship", "Offer_letter_Acme.txt"), ("what I pay for the flat", "Lease_Saket.txt"),
                        ("paper showing my grades", "Marks_Sem6.txt")]:
        res = fm.search(query)
        assert names_of(res)[0] == gold, (query, names_of(res))
        assert res.hits[0].match == "content"                              # matched by what it says, the cloud line says so
    fm.embedder = FakeEmbedder(available=False)
    assert fm.search("the doc about my internship").hits == []             # without the meaning source, today's search finds nothing


def test_words_and_names_still_win_over_meaning(fm_tree, fm_sem):
    meaning_scene(fm_tree)
    write(fm_tree.docs / "Rent_Receipt_Jan.txt", "paid by cheque")
    fm = fm_sem
    fm.index_now(30)
    res = fm.search("rent receipt")
    assert names_of(res)[0] == "Rent_Receipt_Jan.txt" and res.hits[0].match in ("name", "both")
    assert names_of(fm.search("units consumed"))[0] == "Electricity_Bill.txt"


def test_a_weak_guess_found_only_by_meaning_asks_the_owner(fm_tree, fm_sem):
    fill = lambda n: " ".join(f"filler{i}" for i in range(n))              # noqa: E731 - n words that mean nothing here
    scene(fm_tree, {"a_note.txt": "traineeship " + fill(8), "b_note.txt": "traineeship " + fill(12)})
    fm = fm_sem
    fm.index_now(30)
    res = fm.search("internship")
    # cosine 0.58 and 0.50: close enough to be what the meaning list finds, far from a sure thing
    assert names_of(res) == ["a_note.txt", "b_note.txt"] and res.hits[0].score - res.hits[1].score > S.CHOICE_MARGIN
    assert res.need_choice                                                  # found only by meaning, and not strongly: ask
    scene(fm_tree, {"c_note.txt": "traineeship"})
    fm.scan_now()
    fm.index_now(30)
    sure = fm.search("internship")
    assert names_of(sure)[0] == "c_note.txt" and not sure.need_choice      # cosine 1.0 against the rest: a clear winner
    assert fm.record_pick("internship", str(fm_tree.docs / "b_note.txt"))   # you taught it: no more guessing
    taught = fm.search("internship")
    assert names_of(taught)[0] == "b_note.txt" and not taught.need_choice


def test_folder_and_extension_filters_still_apply_to_meaning_hits(fm_tree, fm_sem):
    scene(fm_tree, {"Offer_letter_Acme.txt": "a traineeship with a stipend"})
    write(fm_tree.dl / "other_offer.txt", "another traineeship with a stipend")
    fm = fm_sem
    fm.index_now(30)
    assert sorted(names_of(fm.search("internship"))) == ["Offer_letter_Acme.txt", "other_offer.txt"]
    assert fm.search("internship").hits[0].match == "content"
    assert names_of(fm.search("internship", folder="Downloads")) == ["other_offer.txt"]
    assert fm.search("internship", ext="pdf").hits == []


def test_exact_copies_still_count_once_with_meaning_in_play(fm_tree, fm_sem):
    scene(fm_tree, {"Offer.txt": "a traineeship with a stipend"})
    (fm_tree.dl / "Offer (1).txt").write_bytes((fm_tree.docs / "Offer.txt").read_bytes())
    fm = fm_sem
    fm.index_now(30)
    res = fm.search("internship")
    assert len(res.hits) == 1 and len(res.hits[0].copies) == 1


def test_content_only_queries_are_not_disturbed_by_vectors(fm_tree, fm_sem):
    from test_filememory_search import cv_scene

    cv_scene(fm_tree)
    fm = fm_sem
    fm.index_now(30)
    after = fm.search("send me my cybersecurity resume")
    assert names_of(after)[0] == "CV.pdf" and after.hits[0].match == "content" and not after.need_choice
    assert names_of(fm.search("web development resume"))[0] == "CV_2023.pdf"


def results_of(res):
    return [(h.name, h.score, h.match) for h in res.hits], res.need_choice, res.total


QUERIES = ["send me my resume", "cybersecurity resume", "web development resume", "offer letter", "bill", "zzzznothing",
           "the doc about my internship"]


def test_every_failure_of_the_meaning_path_falls_back_to_exactly_todays_search(fm_tree, fm_sem):
    from test_filememory_search import cv_scene

    cv_scene(fm_tree)
    meaning_scene(fm_tree)
    fm = fm_sem
    fm.index_now(30)
    fake = fm.embedder
    fm.embedder = None                                                     # the reference: no meaning source at all
    base = {q: results_of(fm.search(q)) for q in QUERIES}
    assert base["send me my resume"][0] and base["zzzznothing"][0] == []
    broken = FakeEmbedder()
    broken.fail_next = 10_000
    other_model = FakeEmbedder()
    other_model.model_id = "some-other-model"
    cases = {
        "unavailable": FakeEmbedder(available=False),
        "raises at query time": broken,
        "vectors belong to another model": other_model,
        "a real Embedder with no model file": embed.Embedder(fm_tree.data / "models" / "nothing-here"),
    }
    for label, emb in cases.items():
        fm.embedder = emb
        for q in QUERIES:
            assert results_of(fm.search(q)) == base[q], (label, q)
    fm.embedder = fake
    with fm.store._tx() as con:
        con.execute("DELETE FROM vectors")                                  # an empty vectors table
    calls = len(fake.calls)
    for q in QUERIES:
        assert results_of(fm.search(q)) == base[q], ("empty vectors", q)
    assert len(fake.calls) == calls                                        # and the query is not even embedded then


def test_a_damaged_vectors_table_never_breaks_a_search(fm_tree, fm_sem, monkeypatch):
    meaning_scene(fm_tree)
    fm = fm_sem
    fm.index_now(30)

    def boom(*a, **k):
        raise RuntimeError("scan failed")

    monkeypatch.setattr(fm.store, "vector_scan", boom)
    res = fm.search("offer letter")
    assert names_of(res)[0] == "Offer_letter_Acme.txt"


def test_without_a_meaning_source_the_query_is_never_embedded(fm_tree, fm_sem):
    meaning_scene(fm_tree)
    fm = fm_sem
    fm.scan_now()                                                           # a catalog, but no text and no vectors yet
    assert names_of(fm.search("offer letter")) == ["Offer_letter_Acme.txt"]
    assert fm.embedder.calls == [] and not fm.embedder.loaded               # the query was not embedded, the model not loaded


def test_public_signatures_did_not_change():
    from filememory.memory import FileMemory

    assert list(inspect.signature(FileMemory.search).parameters) == ["self", "query", "ext", "folder", "limit", "include_projects"]
    assert list(inspect.signature(FileMemory.render).parameters) == ["self", "result", "max_snippets"]
    assert list(inspect.signature(FileMemory.record_pick).parameters) == ["self", "phrase", "path"]
    assert list(inspect.signature(FileMemory.snippet).parameters) == ["self", "path", "query", "max_chars"]
    assert list(inspect.signature(S.search).parameters)[:4] == ["query", "ext", "folder", "limit"]
    s = filememory.get().status()
    assert {"enabled", "running", "paused", "gate", "catalogued", "indexed", "waiting", "errors", "last_scan", "db_bytes"} <= set(s)


def test_the_cloud_half_never_carries_a_vector_or_a_similarity(fm_tree, fm_sem):
    meaning_scene(fm_tree)
    fm = fm_sem
    fm.index_now(30)
    res = fm.search("the doc about my internship")
    cloud, local = fm.render(res)
    blob = cloud + "".join(fm.cloud_line(h) for h in res.hits) + "".join(repr(h) for h in res.hits)
    for word in ("traineeship", "stipend", "cos", "vector", "0.5", "embedding"):
        assert word not in blob, word
    assert "Offer_letter_Acme.txt" in cloud


# ------------------------------------------------------------------ learning from picks, with meaning in play

def cv_pair(t):
    make_pdf(t.docs / "Jobs" / "CV.pdf", [["Jane Doe", "Cybersecurity analyst. SOC analyst. SIEM and threat hunting."]])
    make_pdf(t.docs / "Jobs" / "CV_2023.pdf", [["John Roe", "Web development with React and JavaScript."]])


def test_after_you_pick_the_second_one_for_a_phrase_it_is_the_first_next_time(fm_tree, fm_sem):
    cv_pair(fm_tree)
    fm = fm_sem
    fm.index_now(30)
    first = fm.search("cyber cv")
    assert first.hits[0].name != "CV_2023.pdf"
    second = next(h for h in first.hits if h.name == "CV_2023.pdf")
    assert fm.record_pick("cyber cv", second.path)
    again = fm.search("cyber cv")
    assert again.hits[0].path == second.path and not again.need_choice
    assert again.hits[0].score - again.hits[1].score > 1.0                 # decisively, not by a hair
    fm.store.close()
    assert fm.search("cyber cv").hits[0].path == second.path               # and it survives a restart of the connection


def test_alias_phrases_are_normalised_by_case_stopwords_and_word_order(fm_tree, fm_sem):
    cv_pair(fm_tree)
    fm = fm_sem
    fm.index_now(30)
    target = str(fm_tree.docs / "Jobs" / "CV_2023.pdf")
    assert fm.record_pick("The Cyber CV, please!", target)
    assert fm.record_pick("cv CYBER", target)
    assert fm.store.aliases()[0][0] == "cv cyber" and {a[0] for a in fm.store.aliases()} == {"cv cyber"}
    assert max(a[2] for a in fm.store.aliases()) == 2                      # both picks counted for the one normalised phrase
    for q in ("cyber cv", "CYBER CV", "the cv cyber please", "cv, cyber"):
        assert fm.search(q).hits[0].path == target, q


def test_a_learned_alias_stays_local_and_never_reaches_the_cloud_half(fm_tree, fm_sem):
    cv_pair(fm_tree)
    fm = fm_sem
    fm.index_now(30)
    target = str(fm_tree.docs / "Jobs" / "CV_2023.pdf")
    assert fm.record_pick("frobnicate zorp", target)
    res = fm.search("frobnicate zorp")
    assert res.hits[0].path == target
    cloud, local = fm.render(res)
    blob = cloud + "".join(fm.cloud_line(h) for h in res.hits) + "".join(repr(h) for h in res.hits)
    assert "frobnicate" not in blob and "zorp" not in blob                 # the phrase lives in index.db only
    with fm.store._read() as con:
        assert {r[0] for r in con.execute("SELECT phrase FROM aliases")} == {"frobnicate zorp"}
        assert "text" not in {c[1] for c in con.execute("PRAGMA table_info(aliases)")}
