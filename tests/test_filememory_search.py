"""File memory search: synonyms, content ranking, copies, choices, aliases, snippets and what may reach a cloud model.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import filememory  # noqa: E402
import filememory_corpus as C  # noqa: E402
from filememory import search as S  # noqa: E402
from filememory.search import Hit  # noqa: E402
from filememory_common import (CANARY, FakeEmbedder, fm, fm_tree, make_docx, make_pdf, make_pptx, make_xlsx, write)  # noqa: E402,F401

CV_TEXT = ["Jane Doe", "Cybersecurity analyst. SOC analyst. SIEM and threat hunting."]
WEB_TEXT = ["John Roe", "Web development with React and JavaScript."]


def cv_scene(t):
    make_pdf(t.docs / "Jobs" / "CV.pdf", [CV_TEXT])
    make_pdf(t.docs / "Jobs" / "CV_2023.pdf", [WEB_TEXT])


def names_of(res):
    return [h.name for h in res.hits]


def expire(fm):
    """Pretend the stored catalog is old, so the next search scans again."""
    fm.store.set_meta("last_scan", "0")


# ------------------------------------------------------------------ P0: names, no index

def test_send_me_my_resume_finds_cv_pdf_by_synonym_with_no_index(fm_tree, fm):
    write(fm_tree.docs / "Jobs" / "CV.pdf", "pdf bytes")
    write(fm_tree.docs / "Jobs" / "notes.txt", "other")
    write(fm_tree.dl / "holiday.png", "img")
    r = fm.search("send me my resume")
    assert names_of(r) == ["CV.pdf"] and r.hits[0].match == "name" and not r.need_choice
    assert r.hits[0].folder_display == "Documents\\Jobs"
    assert not fm.store.exists() or fm.status()["indexed"] == 0                  # nothing was indexed: names only


def test_works_with_the_feature_off_and_never_creates_a_database(fm_tree, fm):
    fm_tree.cfg["filememory"]["enabled"] = False
    write(fm_tree.docs / "Jobs" / "CV.pdf", "pdf bytes")
    assert names_of(fm.search("my resume")) == ["CV.pdf"]
    assert not fm_tree.index_db.exists()


@pytest.mark.parametrize("query,file", [("marksheet", "Transcript_2024.pdf"), ("my mark sheet", "marksheet final.pdf"),
                                        ("bill", "Invoice-HP-laptop.pdf"), ("receipt", "bill_jan.pdf"),
                                        ("offer letter", "Appointment_Letter.docx"), ("certificate", "diploma.pdf"),
                                        ("aadhaar", "AADHAR_card.pdf"), ("pan card", "PAN.pdf"),
                                        ("curriculum vitae", "my-cv.docx"), ("biodata", "Resume_v3.pdf")])
def test_synonyms_find_files_whose_names_use_another_word(fm_tree, fm, query, file):
    write(fm_tree.docs / file)
    write(fm_tree.docs / "unrelated_holiday_photos.zip")
    assert names_of(fm.search(query)) == [file]


def test_name_search_looks_at_folder_names_too_but_ranks_them_lower(fm_tree, fm):
    write(fm_tree.docs / "Taxes" / "summary.pdf")
    write(fm_tree.docs / "taxes_summary_2024.pdf")
    assert names_of(fm.search("taxes summary")) == ["taxes_summary_2024.pdf", "summary.pdf"]


def test_ext_argument_and_ext_word_filter_and_folder_argument(fm_tree, fm):
    write(fm_tree.docs / "report_a.pdf")
    write(fm_tree.docs / "report_b.docx")
    write(fm_tree.dl / "report_c.pdf")
    assert sorted(names_of(fm.search("report", ext="pdf"))) == ["report_a.pdf", "report_c.pdf"]
    assert sorted(names_of(fm.search("report pdf"))) == ["report_a.pdf", "report_c.pdf"]
    assert sorted(names_of(fm.search("report", ext=".DOCX"))) == ["report_b.docx"]
    assert sorted(names_of(fm.search("report", folder="Downloads"))) == ["report_c.pdf"]
    assert sorted(names_of(fm.search("report", folder=str(fm_tree.docs)))) == ["report_a.pdf", "report_b.docx"]
    bad = fm.search("report", folder=str(fm_tree.outside))
    assert bad.hits == [] and bad.error
    assert fm.search("report", folder=str(fm_tree.zynx)).error                  # the Zynx folder is not one of the roots
    only_ext = fm.search("", ext="pdf")
    assert sorted(names_of(only_ext)) == ["report_a.pdf", "report_c.pdf"] and not only_ext.need_choice


def test_kind_words_prefer_that_kind_without_excluding_others(fm_tree, fm):
    write(fm_tree.docs / "budget.pdf")
    write(fm_tree.docs / "budget.xlsx")
    r = fm.search("my budget spreadsheet")
    assert names_of(r) == ["budget.xlsx", "budget.pdf"] and r.hits[0].score - r.hits[1].score > S.KIND_BOOST - 0.1
    photos = fm.search("photo passport")
    assert photos.hits == []
    write(fm_tree.dl / "passport_scan.jpg", "img")
    write(fm_tree.dl / "passport_copy.pdf")
    expire(fm)
    assert names_of(fm.search("photo of my passport"))[0] == "passport_scan.jpg"


def test_folder_prior_and_recency_break_ties(fm_tree, fm):
    old = write(fm_tree.docs / "notes_old.txt")
    write(fm_tree.dl / "notes_new.txt")
    os.utime(old, (time.time() - 400 * 86400,) * 2)
    r = fm.search("notes")
    assert names_of(r) == ["notes_new.txt", "notes_old.txt"]                    # recency outweighs the folder step here
    a = write(fm_tree.docs / "plan_a.txt")
    b = write(fm_tree.dl / "plan_b.txt")
    os.utime(a, (time.time() - 3600,) * 2)
    os.utime(b, (time.time() - 3600,) * 2)
    expire(fm)
    assert names_of(fm.search("plan")) == ["plan_a.txt", "plan_b.txt"]          # same age: Documents first


def test_limit_and_empty_and_missing(fm_tree, fm):
    for i in range(15):
        write(fm_tree.docs / f"report_{i:02d}.txt")
    r = fm.search("report", limit=4)
    assert len(r.hits) == 4 and r.total == 15
    assert fm.search("zzzznothing").hits == []
    assert fm.search("").hits == [] and fm.search("send me the").hits == []
    assert fm.render(fm.search("zzzznothing")) == ("No files found.", "No files found.")


def test_new_files_appear_once_the_stored_catalog_is_stale(fm_tree, fm):
    write(fm_tree.docs / "first.txt")
    assert names_of(fm.search("first")) == ["first.txt"]
    write(fm_tree.docs / "second.txt")
    assert fm.search("second").hits == []                                          # the scan is under 5 minutes old
    fm.store.set_meta("last_scan", str(time.time() - 600))
    assert names_of(fm.search("second")) == ["second.txt"]


def test_a_search_that_finds_nothing_looks_again_once_for_brand_new_files(fm_tree, fm):
    write(fm_tree.docs / "first.txt")
    fm.search("first")
    write(fm_tree.dl / "boarding_pass.pdf")                                           # downloaded a moment ago
    assert fm.search("boarding pass").hits == []                                       # last scan under 10 s ago: no extra scan
    fm.store.set_meta("last_scan", str(time.time() - 30))
    assert names_of(fm.search("boarding pass")) == ["boarding_pass.pdf"]                # empty result, scan 30 s old: re-scanned


def test_search_leaves_the_database_closed_when_no_thread_is_running(fm_tree, fm):
    write(fm_tree.docs / "a.txt")
    fm.search("a")
    assert not fm.store.is_open


def test_module_level_search_uses_the_singleton(fm_tree):
    write(fm_tree.docs / "CV.pdf")
    assert names_of(S.search("resume")) == ["CV.pdf"]
    assert names_of(filememory.get().search("resume")) == ["CV.pdf"]


def test_a_big_catalog_is_searched_quickly(fm_tree, fm):
    for i in range(1500):
        write(fm_tree.docs / f"folder{i % 30}" / f"file_{i:04d}.txt", "")
    write(fm_tree.dl / "CV.pdf")
    fm.search("warm up")                                                             # first call scans and stores
    t0 = time.monotonic()
    r = fm.search("send me my resume")
    assert names_of(r) == ["CV.pdf"] and time.monotonic() - t0 < 1.5


# ------------------------------------------------------------------ P1: contents

def test_cybersecurity_resume_ranks_cv_pdf_first_by_content_after_indexing(fm_tree, fm):
    cv_scene(fm_tree)
    before = fm.search("cybersecurity resume")
    assert sorted(names_of(before)) == ["CV.pdf", "CV_2023.pdf"] and before.need_choice        # names alone cannot tell
    fm.index_now(30)
    after = fm.search("send me my cybersecurity resume")
    assert names_of(after)[0] == "CV.pdf" and after.hits[0].match == "content"
    assert after.hits[0].score - after.hits[1].score > S.CHOICE_MARGIN and not after.need_choice
    web = fm.search("web development resume")
    assert names_of(web)[0] == "CV_2023.pdf" and web.hits[0].match == "content"


def test_a_file_found_only_by_what_it_says(fm_tree, fm):
    make_docx(fm_tree.docs / "Scan0042.docx", ["Offer letter. We are pleased to offer you the role of penetration tester."])
    make_xlsx(fm_tree.dl / "data.xlsx", [["Item", "Cost"], ["Laptop", 65000]])
    make_pptx(fm_tree.dl / "deck.pptx", ["Kubernetes migration plan"])
    assert fm.search("penetration tester").hits == []                                 # names say nothing
    fm.index_now(30)
    r = fm.search("penetration tester")
    assert names_of(r) == ["Scan0042.docx"] and r.hits[0].match == "content"
    assert names_of(fm.search("kubernetes")) == ["deck.pptx"]
    assert names_of(fm.search("laptop")) == ["data.xlsx"]


def test_synonyms_work_on_the_text_too(fm_tree, fm):
    make_pdf(fm_tree.docs / "scan1.pdf", ["Curriculum Vitae of Jane Doe"])
    make_pdf(fm_tree.docs / "scan2.pdf", ["Grocery list: eggs, milk"])
    make_pdf(fm_tree.dl / "scan3.pdf", ["Tax invoice for a laptop purchase, total 65000"])
    fm.index_now(30)
    assert names_of(fm.search("resume")) == ["scan1.pdf"]
    r = fm.search("the bill for my laptop")
    assert names_of(r)[0] == "scan3.pdf" and r.hits[0].match == "content"


def test_name_and_content_together_say_both(fm_tree, fm):
    make_pdf(fm_tree.docs / "kubernetes_notes.pdf", ["Kubernetes pods and services"])
    make_pdf(fm_tree.docs / "other.pdf", ["Gardening tips"])
    fm.index_now(30)
    r = fm.search("kubernetes")
    assert names_of(r) == ["kubernetes_notes.pdf"] and r.hits[0].match == "both"


def test_deleted_or_moved_files_stop_matching_at_the_next_scan(fm_tree, fm):
    cv_scene(fm_tree)
    fm.index_now(30)
    (fm_tree.docs / "Jobs" / "CV.pdf").rename(fm_tree.outside / "CV.pdf")
    fm.store.set_meta("last_scan", "0")
    r = fm.search("cybersecurity resume")
    assert "CV.pdf" not in names_of(r)


def test_changed_text_changes_the_results(fm_tree, fm):
    f = write(fm_tree.docs / "diary.txt", "today I studied astronomy")
    fm.index_now(30)
    assert names_of(fm.search("astronomy")) == ["diary.txt"]
    f.write_text("today I studied botany", encoding="utf-8")
    os.utime(f, (time.time() + 10,) * 2)
    fm.scan_now()
    fm.index_now(30)
    assert fm.search("astronomy").hits == [] and names_of(fm.search("botany")) == ["diary.txt"]


# ------------------------------------------------------------------ copies and choices

def test_two_byte_identical_copies_come_back_as_one_hit_with_the_other_listed(fm_tree, fm):
    make_pdf(fm_tree.docs / "Jobs" / "CV.pdf", [CV_TEXT])
    (fm_tree.dl / "CV.pdf").write_bytes((fm_tree.docs / "Jobs" / "CV.pdf").read_bytes())
    for indexed in (False, True):                                                     # by size + hash, and by the index
        if indexed:
            fm.index_now(30)
        r = fm.search("resume")
        assert len(r.hits) == 1 and not r.need_choice
        h = r.hits[0]
        assert h.path == str(fm_tree.docs / "Jobs" / "CV.pdf") and h.copies == [str(fm_tree.dl / "CV.pdf")]
        assert "(also in Downloads)" in fm.cloud_line(h)


def test_copies_under_different_names_are_still_one_hit(fm_tree, fm):
    make_pdf(fm_tree.docs / "CV.pdf", [CV_TEXT])
    (fm_tree.dl / "download (3).pdf").write_bytes((fm_tree.docs / "CV.pdf").read_bytes())
    r = fm.search("resume")
    assert len(r.hits) == 1 and r.hits[0].copies == [str(fm_tree.dl / "download (3).pdf")]


def test_same_size_but_different_content_is_not_a_copy(fm_tree, fm):
    (fm_tree.docs / "CV_a.txt").write_text("aaaa bbbb", encoding="utf-8")
    (fm_tree.dl / "CV_b.txt").write_text("cccc dddd", encoding="utf-8")
    r = fm.search("cv")
    assert sorted(names_of(r)) == ["CV_a.txt", "CV_b.txt"] and all(not h.copies for h in r.hits)


def test_two_different_cvs_with_similar_scores_ask_the_owner(fm_tree, fm):
    cv_scene(fm_tree)
    for indexed in (False, True):
        if indexed:
            fm.index_now(30)
        r = fm.search("send me my resume")
        assert sorted(names_of(r)) == ["CV.pdf", "CV_2023.pdf"]
        assert r.need_choice and abs(r.hits[0].score - r.hits[1].score) < S.CHOICE_MARGIN
    cloud, local = fm.render(r)
    assert cloud.startswith("I'm not sure which one you mean. Top matches: 1) ") and "2) " in cloud


def test_the_choice_margin_sits_between_a_tie_break_and_a_real_difference():
    one_rank = 60 / 61 - 60 / 62
    assert one_rank < S.FOLDER_PRIOR["documents"] < S.CHOICE_MARGIN < 0.2
    fused = S.rank({"name": [("a", 1.0), ("b", 0.9)], "content": [("a", 5.0)]})
    assert fused["a"] - fused["b"] > 5 * S.CHOICE_MARGIN                              # a content hit is a real difference


def test_a_clear_winner_does_not_ask(fm_tree, fm):
    write(fm_tree.docs / "passport.pdf")
    write(fm_tree.docs / "holiday_plan.docx")
    r = fm.search("passport")
    assert names_of(r) == ["passport.pdf"] and not r.need_choice


# ------------------------------------------------------------------ rank() and its extension point

def test_rank_fuses_any_number_of_sources_and_ties_share_a_rank():
    r = S.rank({"name": [("a", 2.0), ("b", 1.0), ("c", 1.0), ("d", 0.5)]})
    assert r["b"] == r["c"] and r["a"] > r["b"] > r["d"]
    assert r["a"] == pytest.approx(60 / 61) and r["b"] == pytest.approx(60 / 62) and r["d"] == pytest.approx(60 / 64)
    # a later "vector" source (P2) is one more entry, with its own weight, and flat boosts
    r2 = S.rank({"name": [("a", 1.0), ("b", 0.5)], "vector": [("b", 0.9), ("a", 0.1)]}, weights={"vector": 2.0},
                boosts={"a": 0.25, "z": 1.0})
    assert r2["b"] > r2["a"] - 0.25 and r2["z"] == 1.0
    assert S.rank({}) == {}


# ------------------------------------------------------------------ learning from picks

def test_a_pick_is_learned_and_wins_next_time(fm_tree, fm):
    cv_scene(fm_tree)
    fm.index_now(30)
    first = fm.search("cyber cv")
    other = next(h for h in first.hits if h.name != first.hits[0].name)
    assert fm.record_pick("cyber cv", other.path)
    again = fm.search("cyber cv")
    assert again.hits[0].path == other.path and not again.need_choice
    assert fm.search("the cv cyber please").hits[0].path == other.path                  # same words, any order
    assert fm.search("cybersecurity cv").hits[0].name == "CV.pdf"                         # a different phrase is not affected
    fm.store.close()
    assert fm.search("cyber cv").hits[0].path == other.path                              # it survives a restart


def test_a_pick_for_an_unindexed_file_still_works_and_survives_a_rename(fm_tree, fm):
    a = write(fm_tree.docs / "CV_a.txt", "alpha")
    write(fm_tree.docs / "CV_b.txt", "bravo bravo")
    assert fm.record_pick("my cv", str(a))
    assert fm.search("my cv").hits[0].path == str(a)
    renamed = a.rename(fm_tree.docs / "CV_renamed.txt")                                   # same bytes, new name
    fm.store.set_meta("last_scan", "0")
    top = fm.search("my cv").hits[0]
    assert top.path == str(renamed)                                                       # found by content hash


def test_picks_outside_the_folders_or_of_secret_files_are_refused(fm_tree, fm):
    out = write(fm_tree.outside / "CV.txt")
    env = write(fm_tree.docs / ".env")
    ok = write(fm_tree.docs / "CV.txt")
    assert not fm.record_pick("cv", str(out)) and not fm.record_pick("cv", str(env))
    assert not fm.record_pick("", str(ok)) and not fm.record_pick("the", str(ok))
    assert not fm.record_pick("cv", str(fm_tree.docs / "missing.txt"))
    assert fm.record_pick("cv", str(ok))
    fm_tree.cfg["filememory"]["enabled"] = False
    assert not fm.record_pick("cv", str(ok))


# ------------------------------------------------------------------ secrets and offline files

def test_secret_files_are_found_by_name_only_never_by_what_they_hold(fm_tree, fm):
    write(fm_tree.docs / ".env", f"TOKEN=abc {CANARY}")
    write(fm_tree.docs / "my_password.txt", f"hunter2 {CANARY}")
    write(fm_tree.docs / "plain.txt", "nothing special")
    fm.index_now(30)
    assert fm.search("canary quokka").hits == [] and fm.search("hunter2").hits == []
    r = fm.search("password")
    assert names_of(r) == ["my_password.txt"] and r.hits[0].match == "name"
    assert fm.snippet(r.hits[0].path, "hunter2") is None
    assert fm.snippet(str(fm_tree.docs / ".env"), "canary") is None


# ------------------------------------------------------------------ snippets and the cloud/local split

def test_snippet_is_reread_from_the_file_at_query_time_and_never_stored(fm_tree, fm):
    f = make_docx(fm_tree.docs / "plan.docx", ["Intro paragraph. " * 10, "The migration to Kubernetes starts in March and "
                                               "finishes in June.", "Closing words. " * 10])
    fm.index_now(30)
    s = fm.snippet(str(f), "kubernetes migration")
    assert s and "Kubernetes" in s and len(s) <= 300 + 6 and "\n" not in s
    make_docx(f, ["Totally different text about Kubernetes in a second edition."])        # changed on disk, not re-indexed
    assert "second edition" in fm.snippet(str(f), "kubernetes")
    assert fm.snippet(str(f), "astronomy") is None                                         # no query word in the file
    assert fm.snippet(str(fm_tree.outside / "x.txt"), "x") is None                         # outside the chosen folders
    assert fm.snippet(str(fm_tree.docs / "missing.pdf"), "x") is None
    write(fm_tree.docs / "pic.png", "kubernetes")
    assert fm.snippet(str(fm_tree.docs / "pic.png"), "kubernetes") is None                 # images are never opened


def test_snippet_window_prefers_the_passage_with_the_most_query_words(fm_tree, fm):
    filler = "lorem ipsum dolor sit amet " * 40
    f = write(fm_tree.docs / "long.txt", f"alpha only here. {filler} alpha and beta together here. {filler}")
    s = fm.snippet(str(f), "alpha beta")
    assert "alpha and beta together" in s and s.startswith("...") and s.endswith("...")


def test_cloud_line_format_and_what_it_leaves_out(fm_tree, fm):
    hit = Hit(str(fm_tree.docs / "Jobs" / "CV.pdf"), "CV.pdf", 212 * 1024, 1.0, "Documents\\Jobs", "content", 1.0)
    assert fm.cloud_line(hit) == "CV.pdf, 212 KB, Documents\\Jobs (matched by content)"
    both = Hit(str(fm_tree.dl / "x.pdf"), "x.pdf", 3 * 1024 * 1024, 1.0, "Downloads", "both", 1.0)
    assert fm.cloud_line(both) == "x.pdf, 3.0 MB, Downloads (matched by name and content)"
    name = Hit("p", "n.pdf", 10, 1.0, "Documents", "name", 1.0, copies=[str(fm_tree.dl / "n.pdf")])
    assert fm.cloud_line(name) == "n.pdf, 10 B, Documents (matched by name) (also in Downloads)"


def test_no_text_ever_reaches_the_cloud_half(fm_tree, fm):
    """The canary sentence is inside CV.pdf. It may appear in local_view; never in cloud_view, a cloud line or a Hit."""
    make_pdf(fm_tree.docs / "Jobs" / "CV.pdf", [["Header", CANARY, "Cybersecurity analyst"]])
    make_pdf(fm_tree.docs / "Jobs" / "CV_2023.pdf", [WEB_TEXT])
    (fm_tree.dl / "CV.pdf").write_bytes((fm_tree.docs / "Jobs" / "CV.pdf").read_bytes())
    fm.index_now(30)
    for q in ("cybersecurity resume", "send me my resume", "quokka canary", "zebra", "resume"):
        r = fm.search(q)
        cloud, local = fm.render(r)
        blob = cloud + "".join(fm.cloud_line(h) for h in r.hits) + "".join(repr(h) for h in r.hits)
        for word in ("quokka", "canary", "7731", "confidential", "Zebra"):
            assert word not in blob, (q, word)
        assert all(h.snippet is None for h in r.hits)                               # snippets are only ever built for local_view
    r = fm.search("quokka canary")
    assert names_of(r)[0] == "CV.pdf" and r.hits[0].match == "content"
    cloud, local = fm.render(r)
    assert "quokka" in local.lower() and "CV.pdf" in cloud                           # the local half has it, the cloud half does not
    assert str(fm_tree.home) not in cloud and "C:\\" not in cloud                    # no user-profile path in the cloud half


def test_key_shaped_strings_in_a_document_are_not_findable(fm_tree, fm):
    key = "gsk_" + "Zq9Xw8Er7Ty6Ui5Op4As3Df2"
    write(fm_tree.docs / "notes.txt", f"deploy notes. api key {key} and the kubernetes cluster")
    fm.index_now(30)
    assert names_of(fm.search("kubernetes")) == ["notes.txt"]
    assert fm.search("zq9xw8er7ty6ui5op4as3df2").hits == []
    assert key not in fm.snippet(str(fm_tree.docs / "notes.txt"), "kubernetes")


def test_render_cloud_text_for_a_clear_winner(fm_tree, fm):
    cv_scene(fm_tree)
    fm.index_now(30)
    cloud, local = fm.render(fm.search("cybersecurity resume"))
    assert cloud.startswith("Best match: CV.pdf, ") and "Documents\\Jobs (matched by content)" in cloud
    assert "Also: CV_2023.pdf" in cloud
    assert str(fm_tree.docs / "Jobs" / "CV.pdf") in local and "Cybersecurity analyst" in local


# ------------------------------------------------------------------ projects

def test_projects_are_found_only_when_asked(fm_tree, fm):
    proj = fm_tree.docs / "Code" / "chatbot"
    write(proj / "pyproject.toml", "[project]")
    write(proj / "README.md", "A telegram assistant for windows")
    write(proj / "main.py", "print(1)")
    fm.index_now(30)
    assert fm.search("chatbot").hits == []
    r = fm.search("chatbot", include_projects=True)
    assert names_of(r) == ["chatbot"] and r.hits[0].kind == "project" and r.hits[0].path == str(proj)
    assert names_of(fm.search("telegram assistant", include_projects=True)) == ["chatbot"]


# ------------------------------------------------------------------ settings, forgetting, status, fallbacks

def test_settings_defaults_and_the_allowed_folder_intersection(fm_tree):
    from filememory import settings

    fm_tree.cfg.pop("filememory")
    assert settings.enabled() and settings.ac_only() and settings.scan_minutes() == 15
    assert settings.roots() == []                                   # ~/Documents is not inside this test's allowed folders
    fm_tree.cfg["filememory"] = {"roots": [str(fm_tree.dl), str(fm_tree.outside), str(fm_tree.zynx), str(fm_tree.dl)]}
    assert settings.roots() == [fm_tree.dl]                         # outside the allowed folders, inside the Zynx folder, twice
    fm_tree.cfg["filememory"] = {"roots": "not a list", "scan_minutes": "soon", "enabled": False, "ac_only": False}
    assert settings.roots() == [] and settings.scan_minutes() == 15.0 and not settings.enabled() and not settings.ac_only()
    fm_tree.cfg["filememory"] = "garbage"
    assert settings.enabled() and settings.exclude_paths() == []
    fm_tree.cfg["filememory"] = {"exclude": [str(fm_tree.docs / "Private")], "roots": [str(fm_tree.docs)]}
    assert settings.exclude_paths() == [str(fm_tree.docs / "Private")]


def test_the_config_exclude_list_hides_a_folder(fm_tree, fm):
    write(fm_tree.docs / "Private" / "diary.txt")
    write(fm_tree.docs / "Public" / "diary_public.txt")
    fm_tree.cfg["filememory"]["exclude"] = [str(fm_tree.docs / "Private")]
    assert names_of(fm.search("diary")) == ["diary_public.txt"]


def test_forget_folder_purges_at_once_and_keeps_it_out_of_later_scans(fm_tree, fm):
    write(fm_tree.docs / "Private" / "diary.txt", "pineapple thoughts")
    write(fm_tree.docs / "keep.txt", "mango thoughts")
    fm.index_now(30)
    assert names_of(fm.search("pineapple")) == ["diary.txt"]
    assert fm.forget_folder(fm_tree.docs / "Private") == 1
    assert fm.search("pineapple").hits == [] and fm.store.fts_blobs('"pineapple"') == {}
    expire(fm)
    assert fm.search("diary").hits == [] and names_of(fm.search("mango")) == ["keep.txt"]
    assert fm.forget_folder(fm_tree.outside) == 0                   # not one of the chosen folders: ignored


def test_status_line_and_pause_resume(fm_tree, fm):
    assert fm.status_line().startswith("File memory: 0 documents indexed, 0 waiting, 0 errors; last scan never")
    write(fm_tree.docs / "a.txt")
    write(fm_tree.docs / "b.txt")
    fm.index_now(30)
    line = fm.status_line()
    assert "2 documents indexed, 0 waiting, 0 errors; last scan 0 min ago" in line and line.endswith("MB.")
    fm.pause()
    assert fm.status()["paused"] and "(paused)" in fm.status_line()
    fm.resume()
    assert not fm.status()["paused"]
    from filememory import indexer

    indexer.set_probes(idle_seconds=lambda: 5.0, on_ac=lambda: True)     # at the PC, plugged in (the fixture restores the probes)
    s = fm.status()
    assert s["enabled"] and s["gate"] == "you are using the PC" and s["catalogued"] == 2     # the gate says why it would not run


def test_a_broken_database_falls_back_to_a_name_search(fm_tree, fm, monkeypatch):
    import sqlite3

    write(fm_tree.docs / "CV.pdf")
    fm.search("warm up")

    def broken(*a, **k):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(fm.store, "snapshot", broken)
    assert names_of(fm.search("resume")) == ["CV.pdf"]


def test_a_damaged_index_file_never_breaks_a_search(fm_tree, fm):
    write(fm_tree.docs / "CV.pdf")
    fm_tree.index_db.write_bytes(b"garbage" * 500)
    assert names_of(fm.search("resume")) == ["CV.pdf"]
    assert fm_tree.index_db.with_name("index.db.bad").exists()


# ------------------------------------------------------------------ V2 live check: coverage, rivals, types, folders, projects
# The scene is ``filememory_corpus.V2_DOCS``; the fake embedder's "concepts" give it the geometry the real model had on the
# live check: the course-notes PDF (name AND text about security) is the nearest in meaning to "cybersecurity resume".

V2_CONCEPTS = {"security": ("cybersecurity", "security", "defence", "basics", "course"), "cvidea": ("resume", "vitae", "curriculum")}


@pytest.fixture
def v2(fm_tree, fm):
    C.build(fm_tree, C.V2_DOCS)
    fm.embedder = FakeEmbedder(concepts=V2_CONCEPTS)
    fm.index_now(60)
    return fm


def test_a_cv_that_holds_every_word_beats_course_notes_that_are_nearer_in_meaning(v2):
    r = v2.search("cybersecurity resume")
    assert names_of(r)[:3] == ["Priya_Sharma_CV_Cybersecurity.pdf", "Cybersecurity_Basics_Course_Notes.pdf", "CV_2023_WebDev.pdf"]
    assert r.confident and not r.need_choice                                      # one clear winner: no card
    cv, notes = r.hits[0], r.hits[1]
    assert cv.coverage == 1.0 and notes.coverage == 0.5                           # all the ideas against one of two
    assert cv.score - notes.score > S.CHOICE_MARGIN
    assert names_of(v2.search("send me my cybersecurity resume"))[0] == "Priya_Sharma_CV_Cybersecurity.pdf"
    cloud, _ = v2.render(r)
    assert cloud.startswith("Best match: Priya_Sharma_CV_Cybersecurity.pdf, ")


def test_the_coverage_score_is_what_puts_the_cv_first(v2, monkeypatch):
    """Without it (the old ranking) the notes are first: this is the situation the test above guards."""
    monkeypatch.setattr(S, "COVERAGE_WEIGHT", 0.0)
    assert names_of(v2.search("cybersecurity resume"))[0] == "Cybersecurity_Basics_Course_Notes.pdf"


def test_two_cvs_for_resume_ask_even_when_meaning_puts_one_well_ahead(v2):
    r = v2.search("resume")
    assert names_of(r)[:2] == ["CV_2023_WebDev.pdf", "Priya_Sharma_CV_Cybersecurity.pdf"]
    assert r.hits[0].score - r.hits[1].score > 1.0                                # the old rule saw "a clear winner"
    assert r.need_choice and r.confident and r.hits[0].coverage == r.hits[1].coverage == 1.0
    cloud, _ = v2.render(r)
    assert cloud.startswith("I'm not sure which one you mean. Top matches: 1) ")


def test_a_cv_that_clearly_holds_more_of_the_words_is_not_asked_about(v2):
    r = v2.search("web developer cv")
    assert names_of(r)[0] == "CV_2023_WebDev.pdf" and not r.need_choice
    assert r.hits[0].coverage > r.hits[1].coverage + S.COVERAGE_TIE
    r = v2.search("web cv")
    assert names_of(r)[0] == "CV_2023_WebDev.pdf" and not r.need_choice


def test_a_learned_pick_between_two_cvs_is_not_asked_about_again(v2):
    first = v2.search("resume")
    other = first.hits[1]
    assert v2.record_pick("resume", other.path)
    again = v2.search("resume")
    assert again.hits[0].path == other.path and not again.need_choice
    assert again.hits[0].coverage == 1.0


def test_one_stray_word_of_a_plain_question_does_not_beat_the_file_that_means_it(fm_tree, fm):
    write(fm_tree.docs / "Budget.txt", "Categories: groceries, outgoing expenses, planned and actual.")
    write(fm_tree.docs / "Lease.txt", "Monthly rent is payable on or before the fifth day of each month.")
    fm.embedder = FakeEmbedder(concepts={"spend": ("spend", "expenses", "outgoing", "groceries")})
    fm.index_now(30)
    r = fm.search("what I spend monthly")
    assert names_of(r)[0] == "Budget.txt"                                         # "monthly" alone (one idea of two) earns nothing


def test_the_v2_questions_find_their_file_first(v2):
    assert all(names_of(v2.search(q.text))[0] in q.gold for q in C.V2_QUERIES), [
        (q.text, names_of(v2.search(q.text))[:2]) for q in C.V2_QUERIES]


def test_word_coverage_only_adds_to_files_that_hold_every_idea(fm_tree, fm):
    write(fm_tree.docs / "alpha_beta.txt", "x")
    write(fm_tree.docs / "alpha_only.txt", "y")
    r = fm.search("alpha beta")
    assert names_of(r) == ["alpha_beta.txt", "alpha_only.txt"]
    assert r.hits[0].coverage == 1.0 and r.hits[1].coverage == 0.5
    assert r.hits[0].score - r.hits[1].score > S.COVERAGE_WEIGHT * 0.9           # the full match gets the bonus, the half none
    single = fm.search("alpha")
    assert all(h.coverage == 1.0 for h in single.hits)                            # one idea: nothing to be partial about


# -- "word document", the folder words, secret names

def test_word_document_means_doc_and_docx_files_not_the_password_files(v2):
    for q in ("word document", "word file", "word docs", "a Word document", "microsoft word", "ms word file", "docx"):
        r = v2.search(q)
        got = names_of(r)
        assert got and all(n.rsplit(".", 1)[-1] in ("doc", "docx") for n in got), (q, got)
        assert "my_passwords.txt" not in got and "Bank_logins.txt" not in got, q
        assert {"Offer_Letter_Acme_Corp.docx", "report_final.docx", "old_form.doc"} <= set(got)


def test_a_secret_named_file_never_leads_because_a_query_word_sits_inside_its_name(v2):
    for q in ("word", "word list", "port", "ass"):
        assert not any(n in ("my_passwords.txt", "Bank_logins.txt") for n in names_of(v2.search(q))), q
    write(v2.roots()[0] / "word_list.txt", "words")
    v2.scan_now()
    assert names_of(v2.search("word"))[:1] == ["word_list.txt"]
    r = v2.search("passwords")                                                    # the whole word still finds them, by name only
    assert "my_passwords.txt" in names_of(r) and all(h.match == "name" for h in r.hits if h.name == "my_passwords.txt")


def test_word_with_other_words_filters_the_type_and_keeps_the_words(v2):
    r = v2.search("word document offer letter")
    assert names_of(r) == ["Offer_Letter_Acme_Corp.docx"]
    assert v2.search("word document cybersecurity").hits == []                     # the CV is a PDF: the type is a real filter
    assert "Priya_Sharma_CV_Cybersecurity.pdf" in names_of(v2.search("cybersecurity cv pdf"))
    only = v2.search("word document", ext="pdf")                                  # the argument wins over the words
    assert only.hits and all(n.endswith(".pdf") for n in names_of(only))


def test_doc_alone_is_still_any_kind_of_document(v2):
    r = v2.search("the doc about the invoice")
    assert {"Invoice_Electricity_Oct.pdf", "Invoice_Laptop_Aug.pdf"} <= set(names_of(r))     # a PDF: "doc" does not mean Word here


def test_in_downloads_restricts_the_search_to_that_folder(v2):
    r = v2.search("invoice in downloads")
    assert names_of(r) == ["Invoice_Electricity_Oct.pdf"] and r.query.folder == "downloads" and not r.need_choice
    assert names_of(v2.search("invoice in documents")) == ["Invoice_Laptop_Aug.pdf"]
    assert names_of(v2.search("Invoice FROM MY DOWNLOADS"))[0] == "Invoice_Electricity_Oct.pdf"
    assert names_of(v2.search("invoice under the Documents folder")) == ["Invoice_Laptop_Aug.pdf"]
    both = v2.search("invoice")
    assert {"Invoice_Electricity_Oct.pdf", "Invoice_Laptop_Aug.pdf"} <= set(names_of(both))


def test_the_folder_argument_wins_over_the_folder_words(v2):
    r = v2.search("invoice in downloads", folder="Documents")
    assert names_of(r) == ["Invoice_Laptop_Aug.pdf"]


def test_only_a_folder_phrase_lists_that_folder_and_secret_names_come_last(v2):
    r = v2.search("from my downloads", limit=30)
    got = names_of(r)
    assert {"Invoice_Electricity_Oct.pdf", "report_final.docx", "old_form.doc"} <= set(got) and r.total == len(got)
    assert all(Path(h.path).parent == v2.roots()[1] for h in r.hits)
    write(v2.roots()[1] / "id_rsa_old.pem", "-----BEGIN-----")
    v2.scan_now()
    got = names_of(v2.search("in downloads", limit=30))
    assert got[-1] == "id_rsa_old.pem"                                            # a key file is listed, but last


def test_a_folder_that_is_not_one_of_the_roots_is_ignored_not_an_error(fm_tree, fm):
    fm_tree.cfg["filememory"]["roots"] = [str(fm_tree.docs)]
    write(fm_tree.docs / "invoice_a.txt", "x")
    r = fm.search("invoice in downloads")
    assert not r.error and names_of(r) == ["invoice_a.txt"]                         # no Downloads root: the words are just dropped


# -- a code project is one row

def test_a_project_is_found_by_its_name_and_the_word_project(v2):
    assert v2.search("chatbot").hits == []                                           # not unless asked for
    r = v2.search("my chatbot project", include_projects=True)
    assert names_of(r)[0] == "chatbot" and r.hits[0].kind == "project" and r.hits[0].coverage == 1.0
    assert r.hits[0].path == str(v2.roots()[0] / "Code" / "chatbot") and not r.need_choice
    cloud, local = v2.render(r)
    assert cloud.startswith("Best match: chatbot, project folder, Documents\\Code (matched by ")
    assert " B," not in cloud and "KB" not in cloud                                  # no size for a folder
    assert "telegram" not in cloud + local and "project folder" in local
    assert "chatbot" in names_of(v2.search("projects", include_projects=True))
    assert names_of(v2.search("chatbot project pdf", include_projects=True)) == []   # an explicit file type is never a folder


def test_a_project_named_like_a_document_word_does_not_hijack_a_file_search(v2):
    proj = v2.roots()[0] / "Code" / "resume-builder"
    write(proj / "pyproject.toml", "[project]")
    write(proj / "README.md", "# resume builder\nTurns a form into a resume.")
    write(v2.roots()[0] / "Jobs" / "CV_Jane.pdf", "x")
    v2.scan_now()
    v2.index_now(30)
    r = v2.search("resume", include_projects=True)
    assert r.hits[0].kind == "doc"                                                  # the CV files lead, the folder follows
    assert "resume-builder" in names_of(r)
    r = v2.search("resume builder project", include_projects=True)
    assert r.hits[0].name == "resume-builder" and r.hits[0].kind == "project"
    assert all(h.kind != "project" for h in v2.search("resume").hits)               # and never without include_projects
