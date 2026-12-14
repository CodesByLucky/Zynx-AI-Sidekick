"""File memory P2 quality, with the REAL embedding model (skipped when data/models/embed is empty; nothing is downloaded).

A synthetic collection of 38 documents and 26 questions (``filememory_corpus``): 6 by file name, 7 by words in the text,
13 by meaning only (no word of the question occurs in the file's name or text). Three engines are compared on the
same files: (a) names only, (b) names + BM25 (today's P0 + P1) and (c) the hybrid with vectors (P2). A further 9
'held-out' meaning questions were written after the fusion weights were tuned and are never used for tuning. The result
lines are printed (``pytest -s``). """
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import filememory  # noqa: E402
import filememory_corpus as C  # noqa: E402
from filememory import embed, search as S  # noqa: E402
from filememory_common import REAL_MODEL_DIR, FMTree, needs_model  # noqa: E402


# ------------------------------------------------------------------ the corpus itself (no model needed)

def test_the_corpus_is_what_it_claims_to_be():
    names = [d.name for d in C.DOCS]
    assert len(names) == len(set(names)) and 36 <= len(names) <= 45
    assert 24 <= len(C.QUERIES) <= 28
    by_class = {k: sum(q.klass == k for q in C.QUERIES) for k in ("name", "keyword", "meaning")}
    assert by_class["meaning"] >= 12 and sum(by_class.values()) == len(C.QUERIES)
    for q in C.QUERIES + C.HELD_OUT:
        assert q.gold and all(g in names for g in q.gold), q
        if q.klass == "meaning":
            assert C.shared_words(q) == set(), (q.text, C.shared_words(q))       # truly no word in common
        else:
            assert C.shared_words(q), q.text                                     # a name / keyword question shares a word
    assert {d.name.rsplit(".", 1)[-1] for d in C.DOCS} >= {"pdf", "docx", "xlsx", "txt", "md"}


def test_the_v2_situations_corpus_is_consistent_and_apart_from_the_quality_corpus():
    v2_names = [d.name for d in C.V2_DOCS]
    assert len(v2_names) == len(set(v2_names)) and not set(v2_names) & {d.name for d in C.DOCS}
    assert all(q.gold and all(g in v2_names for g in q.gold) for q in C.V2_QUERIES)
    assert {"pdf", "docx", "doc", "txt", "md", "toml", "py"} <= {n.rsplit(".", 1)[-1] for n in v2_names}
    assert len(C.DOCS) == 38 and len(C.QUERIES) == 26                              # the quality report's corpus did not grow


# ------------------------------------------------------------------ one indexed copy of it, shared by the tests below

@pytest.fixture(scope="module")
def sem(tmp_path_factory):
    if not embed.model_files_exist(REAL_MODEL_DIR):
        pytest.skip("the embedding model is not downloaded (run scripts/get_embedder.py)")
    mp = pytest.MonkeyPatch()
    tree = FMTree(tmp_path_factory.mktemp("semantic").resolve())
    mp.setattr(config, "load_config", lambda reload=False: tree.cfg)
    mp.setattr(config, "ROOT", tree.zynx)
    mp.setattr(config, "DATA_DIR", tree.data)
    filememory.reset_for_tests()
    mem = filememory.get()
    real = embed.Embedder(REAL_MODEL_DIR)
    out: dict = {"mem": mem, "tree": tree, "embedder": real}
    try:
        C.build(tree)
        mem.embedder = None                                                       # no meaning source yet
        run = lambda qs=C.QUERIES: C.evaluate(lambda t: mem.search(t), qs)         # noqa: E731
        out["a"] = run()                                                           # (a) names only: nothing is indexed yet
        mem.index_now(120)
        out["b"] = run()                                                           # (b) names + BM25
        out["b_held"] = run(C.HELD_OUT)
        mem.embedder = real
        t0 = time.perf_counter()
        mem.index_now(300)
        out["embed_seconds"] = time.perf_counter() - t0
        out["c"] = run()                                                           # (c) the hybrid
        out["c_held"] = run(C.HELD_OUT)
        saved = (S.NAME_WEIGHT, S.CONTENT_WEIGHT, S.NAME_FULL_WEIGHT)
        S.NAME_WEIGHT = S.CONTENT_WEIGHT = S.NAME_FULL_WEIGHT = 0.0
        try:
            out["v"] = run()                                                       # (v) meaning only
        finally:
            S.NAME_WEIGHT, S.CONTENT_WEIGHT, S.NAME_FULL_WEIGHT = saved
        saved_title = S.TITLE_WEIGHT
        S.TITLE_WEIGHT = 0.0
        try:
            out["c_no_title"] = run()                                              # (c) without the file-name vectors
        finally:
            S.TITLE_WEIGHT = saved_title
        yield out
    finally:
        real.unload()
        filememory.reset_for_tests()
        mp.undo()


@needs_model
def test_the_embedding_pass_covered_every_document(sem):
    s = sem["mem"].status()
    assert s["indexed"] == len(C.DOCS) and s["errors"] == 0 and s["embed_waiting"] == 0
    assert s["embedded"] == s["chunks"] > 0 and s["names_embedded"] == len(C.DOCS)
    assert s["semantic"]["available"] and s["semantic"]["loaded"]


@needs_model
def test_quality_report_and_the_hybrid_is_never_worse_than_words_and_names(sem, capsys):
    lines = [C.format_scores("a) names only (P0)", sem["a"]), C.format_scores("b) names + BM25 (P1, today)", sem["b"]),
             C.format_scores("c) hybrid + meaning (P2)", sem["c"]), C.format_scores("v) meaning only", sem["v"]),
             C.format_scores("c') hybrid, no name vectors", sem["c_no_title"]),
             C.format_scores("b) held-out (9, not tuned on)", sem["b_held"]), C.format_scores("c) held-out (9, not tuned on)", sem["c_held"]),
             f"embedding pass for {len(C.DOCS)} documents: {sem['embed_seconds']:.1f} s"]
    with capsys.disabled():
        print("\n" + "\n".join(lines))
    a, b, c = sem["a"], sem["b"], sem["c"]
    for klass in ("name", "keyword", "meaning", "all"):
        assert c[klass].top1 >= b[klass].top1 >= a[klass].top1 or c[klass].top1 >= b[klass].top1, klass
        assert c[klass].top3 >= b[klass].top3, klass                              # never worse, in any class
    assert c["name"].top1 >= 5 and c["keyword"].top1 >= 6                         # and the old strengths are kept
    # clearly better where there is no shared word: measured 9/13 top-1 and 11/13 top-3 against 1/13 and 1/13
    assert b["meaning"].top1 <= 2 and c["meaning"].top1 >= 7 and c["meaning"].top3 >= 9
    assert c["meaning"].top1 >= b["meaning"].top1 + 5
    assert c["all"].top1 >= 19 and c["all"].top3 >= 22                            # measured 22 and 24 of 26
    assert b["all"].top1 >= 12 and b["all"].top3 >= 14                            # names + BM25: 14 and 14 (12 and 14 before word coverage)
    assert a["all"].top1 >= 5 and a["all"].top3 >= 6                              # names only: 6 and 6


@needs_model
def test_questions_written_after_tuning_still_do_much_better_than_words(sem):
    b, c = sem["b_held"]["all"], sem["c_held"]["all"]
    assert c.top1 > b.top1 and c.top3 > b.top3                                    # measured 5/9 and 7/9 against 0/9 and 1/9
    assert c.top1 >= 3 and c.top3 >= 5


@needs_model
def test_meaning_alone_already_finds_most_files_and_words_and_names_make_it_steadier(sem):
    v, c = sem["v"], sem["c"]
    assert v["meaning"].top3 >= 8                                                 # the vectors carry the meaning questions
    assert c["name"].top1 >= v["name"].top1 and c["all"].top1 >= v["all"].top1    # and fusion never loses to them alone


@needs_model
def test_file_name_vectors_do_not_hurt_and_are_reported(sem):
    with_names, without = sem["c"], sem["c_no_title"]
    assert with_names["all"].top1 >= without["all"].top1 and with_names["all"].top3 >= without["all"].top3 - 1


@needs_model
def test_a_pick_teaches_the_search_and_wins_next_time_on_a_meaning_question(sem):
    mem, tree = sem["mem"], sem["tree"]
    query = "the doc about my internship"
    gold = str(tree.docs / "Career" / "Offer_letter_Acme.pdf")
    try:
        before = mem.search(query)
        assert mem.record_pick(query, gold)
        after = mem.search(query)
        assert after.hits[0].path == gold and not after.need_choice
        assert after.hits[0].score - after.hits[1].score > 1.0                      # decisively first
        assert mem.search("My INTERNSHIP, the doc about it").hits[0].path == gold    # same words, any case / order / filler
        if before.hits[0].path != gold:
            assert before.hits[0].path != after.hits[0].path                        # it really changed the answer
    finally:
        with mem.store._tx() as con:
            con.execute("DELETE FROM aliases")


@needs_model
def test_warm_search_time_is_well_under_a_second(sem, capsys):
    mem = sem["mem"]
    mem.search("warm up the model and the catalog")
    times = []
    for q in ("the doc about my internship", "what I pay for the flat", "splunk sentinel", "offer letter"):
        for _ in range(3):
            t0 = time.perf_counter()
            mem.search(q)
            times.append((time.perf_counter() - t0) * 1000)
    med = statistics.median(times)
    with capsys.disabled():
        print(f"\nwarm search over {len(C.DOCS)} documents with the real model: median {med:.0f} ms, max {max(times):.0f} ms")
    assert med < 400


@needs_model
def test_nothing_the_model_made_reaches_a_cloud_line(sem):
    mem = sem["mem"]
    res = mem.search("the doc about my internship")
    cloud, local = mem.render(res)
    blob = cloud + "".join(mem.cloud_line(h) for h in res.hits) + "".join(repr(h) for h in res.hits)
    for word in ("stipend", "trainee", "Rs 25,000", "vector", "embedding", "cosine"):
        assert word not in blob, word
    assert all(h.snippet is None for h in res.hits)


@needs_model
def test_gibberish_is_never_presented_as_a_match(sem):
    import random

    mem = sem["mem"]
    rng = random.Random(7)
    for _ in range(6):
        junk = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(24))
        res = mem.search(junk)
        assert not res.hits or (not res.confident and len(res.hits) <= S.MAX_WEAK_HITS), (junk, res.hits[:1])
        cloud, _local = mem.render(res)
        assert "Best match" not in cloud
    res = mem.search("qzxwv kjhgf plmnb rtyuo")
    assert not res.hits or not res.confident
    # real questions are still answered with confidence
    assert mem.search("splunk sentinel").confident and mem.search("offer letter").confident
