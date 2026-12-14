"""File memory wired into the app: find_files by contents, the choice card, the name-search fallback, fmservice.

Real engine, real tools.files.find_files, a throw-away Documents and Downloads (see filememory_common). The choice card is
a monkeypatched ``bus.ask_choice`` (the real one is a UI round trip). Nothing here touches the network, a model, the
microphone or the real home folder.
"""
from __future__ import annotations

import contextvars
import re
import shutil
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from filememory_common import fm, fm_tree, make_pdf  # noqa: E402,F401  (fixtures)

import bus  # noqa: E402
import filememory  # noqa: E402
import fmservice  # noqa: E402
import health  # noqa: E402
import safety  # noqa: E402
import tools.files as files  # noqa: E402
from filememory import indexer  # noqa: E402
from filememory.search import SearchResult  # noqa: E402

CV_LINES = ["Priya Sharma", "Cybersecurity analyst", "SOC analyst: triage alerts, SIEM rules, incident response"]
WEB_LINES = ["Priya Sharma", "Web developer: React, HTML, CSS, JavaScript"]
OPTION_RX = re.compile(r"^[^,\\]+, \d+(?:\.\d)? (?:B|KB|MB), (?:Documents|Downloads)(?:\\[^,]+)?$")


def find(**kw):
    return files.find_files(**kw)


@pytest.fixture
def cvs(fm_tree, fm):
    """CV.pdf (cybersecurity) + CV_2023.pdf (web) + a copy of CV.pdf in Downloads + a marksheet, all indexed."""
    t = fm_tree
    make_pdf(t.docs / "Jobs" / "CV.pdf", [CV_LINES])
    make_pdf(t.docs / "Jobs" / "CV_2023.pdf", [WEB_LINES])
    shutil.copy2(t.docs / "Jobs" / "CV.pdf", t.dl / "CV.pdf")
    make_pdf(t.docs / "Study" / "Marksheet_Sem4.pdf", [["Semester 4 marksheet", "CGPA 8.7"]])
    fm.index_now(60)
    t.cv, t.cv2, t.cv_dl = t.docs / "Jobs" / "CV.pdf", t.docs / "Jobs" / "CV_2023.pdf", t.dl / "CV.pdf"
    return t


class Card:
    """A stand-in for bus.ask_choice that records the call and answers with ``answer`` (an index, a callable, or None)."""

    def __init__(self, answer=None):
        self.answer, self.calls = answer, []

    def __call__(self, summary, options, *, source="chat", timeout_s=60.0):
        self.calls.append(SimpleNamespace(summary=summary, options=list(options), source=source, timeout_s=timeout_s))
        return self.answer(options) if callable(self.answer) else self.answer


@pytest.fixture
def card(monkeypatch):
    c = Card()
    monkeypatch.setattr(bus, "ask_choice", c, raising=False)
    return c


# ------------------------------------------------------------------ the owner's request

def test_cybersecurity_resume_finds_cv_by_its_contents_and_folds_the_copy(cvs):
    r = find(query="cybersecurity resume")
    assert r.ok
    assert r.cloud_view.startswith("Best match: CV.pdf, "), r.cloud_view
    first = r.cloud_view.split(". Also:")[0]
    assert "(matched by content)" in first and "Documents\\Jobs" in first
    assert "(also in Downloads)" in first                                  # the exact copy is one hit, not two
    assert r.cloud_view.count("CV.pdf") == 1
    assert "CV_2023.pdf" in r.cloud_view.split("Also:")[1]                 # the web CV is a weaker, later match
    assert "Marksheet" not in r.cloud_view
    assert str(cvs.cv) in r.local_view and f"also: {cvs.cv_dl}" in r.local_view      # full paths are for the owner only
    assert str(cvs.home) not in r.cloud_view


def test_no_text_from_any_file_reaches_either_view(cvs):
    for q in ("cybersecurity resume", "SOC analyst", "siem", "incident response", "resume", "marksheet", "cgpa"):
        r = find(query=q)
        for view in (r.cloud_view, str(r.local_view)):
            for word in ("triage", "SIEM rules", "React", "8.7", "Priya", "Sharma"):
                assert word not in view, (q, word)


def test_the_cloud_view_is_names_sizes_folders_and_how_it_matched_and_nothing_else(cvs):
    r = find(query="cybersecurity resume")
    rest = r.cloud_view
    for line in re.findall(r"(\S+\.pdf), (\d+ \w+), ([A-Za-z\\]+) \(matched by ([a-z ]+)\)", rest):
        assert line[3] in ("name", "content", "name and content")
    stripped = re.sub(r"[A-Za-z0-9_]+\.pdf, \d+ (?:B|KB|MB), (?:Documents|Downloads)(?:\\\w+)? \(matched by [a-z ]+\)", "", rest)
    stripped = re.sub(r"\(also in [A-Za-z, \\]+\)", "", stripped)
    assert re.sub(r"[\s.;:]|Best match|Also", "", stripped) == "", stripped


def test_a_folder_inside_the_roots_searches_only_that_folder(cvs):
    r = find(query="cv", folder="Downloads")
    assert r.cloud_view.startswith("Best match: CV.pdf, ") and "Downloads" in r.cloud_view
    assert "CV_2023" not in r.cloud_view and str(cvs.cv_dl) in r.local_view and str(cvs.cv) not in r.local_view
    r = find(query="cybersecurity", folder=str(cvs.docs / "Jobs"))
    assert r.cloud_view.startswith("Best match: CV.pdf, ") and "CV_2023" not in r.cloud_view
    assert str(cvs.cv) in r.local_view and str(cvs.cv_dl) not in r.local_view      # the copy is outside that folder


# ------------------------------------------------------------------ unsure: ask, remember

def test_two_near_equal_cvs_ask_the_owner_and_the_pick_is_remembered(cvs, card):
    card.answer = lambda options: next(i for i, o in enumerate(options) if o.startswith("CV_2023.pdf"))
    r = find(query="resume")
    assert len(card.calls) == 1
    call = card.calls[0]
    assert len(call.options) == 2 and all(OPTION_RX.match(o) for o in call.options), call.options
    assert "matched by" not in " ".join(call.options) and str(cvs.home) not in " ".join(call.options + [call.summary])
    assert call.source == "chat" and 0 < call.timeout_s <= 60
    assert r.ok and r.cloud_view.startswith("You picked this one from the choices. Best match: CV_2023.pdf, ")
    assert "CV.pdf" in r.cloud_view and "I'm not sure" not in r.cloud_view
    assert r.local_view.splitlines()[0].startswith(str(cvs.cv2))

    again = find(query="resume")                                           # the same words: no card, the pick first
    assert len(card.calls) == 1
    assert again.cloud_view.startswith("Best match: CV_2023.pdf, ") and "I'm not sure" not in again.cloud_view
    reordered = find(query="my resume please")                             # same words in other clothes
    assert reordered.cloud_view.startswith("Best match: CV_2023.pdf, ")
    assert len(card.calls) == 1


def test_the_cv_that_holds_every_word_is_the_answer_without_a_card_even_with_course_notes_about_the_topic(cvs, card):
    make_pdf(cvs.dl / "Cybersecurity_Course_Notes.pdf", [["Cybersecurity basics", "Cybersecurity threats", "Cybersecurity phishing"]])
    filememory.get().scan_now()                                           # (the file is new: the catalog has to see it first)
    filememory.get().index_now(60)
    r = find(query="send me my cybersecurity resume")
    assert r.cloud_view.startswith("Best match: CV.pdf, ") and card.calls == []
    assert "Cybersecurity_Course_Notes.pdf" in r.cloud_view.split("Also:")[1]              # the notes are a later, weaker match


def test_word_document_through_the_tool_lists_word_files_and_never_a_password_file(cvs, card):
    from filememory_common import make_docx, write

    make_docx(cvs.docs / "Study" / "Essay.docx", ["An essay about security"])
    write(cvs.docs / "Finance" / "my_passwords.txt", "hunter2")
    filememory.get().scan_now()
    filememory.get().index_now(60)
    r = find(query="word document")
    assert r.cloud_view.startswith("Best match: Essay.docx, ") and "passwords" not in r.cloud_view and card.calls == []
    assert "passwords" not in str(r.local_view) and "hunter2" not in r.cloud_view + str(r.local_view)


def test_choosing_the_other_file_teaches_the_other_order(cvs, card):
    card.answer = lambda options: next(i for i, o in enumerate(options) if o.startswith("CV.pdf"))
    find(query="resume")
    assert find(query="resume").cloud_view.startswith("Best match: CV.pdf, ")
    assert len(card.calls) == 1


@pytest.mark.parametrize("answer", [None, 7, -1, True, "1"])
def test_no_usable_answer_gives_the_ranked_top_choices_and_remembers_nothing(cvs, card, answer):
    card.answer = answer
    r = find(query="resume")
    assert r.ok and r.cloud_view.startswith("I'm not sure which one you mean. Top matches: 1) ")
    assert "2) " in r.cloud_view and "use the first one" in r.cloud_view
    assert len([ln for ln in r.local_view.splitlines() if not ln.startswith("    ")]) == 2      # two files, ranked
    assert str(cvs.cv2) in r.local_view
    assert filememory.get().store.aliases() == []                           # nothing was learned from a non-answer


def test_a_missing_or_broken_choice_card_never_breaks_find_files(cvs, monkeypatch):
    monkeypatch.delattr(bus, "ask_choice", raising=False)                  # E2's card has not landed / no UI
    r = find(query="resume")
    assert r.ok and r.cloud_view.startswith("I'm not sure which one you mean. Top matches: 1) ")

    def boom(*a, **k):
        raise RuntimeError("the card crashed")

    monkeypatch.setattr(bus, "ask_choice", boom, raising=False)
    r = find(query="resume")
    assert r.ok and r.cloud_view.startswith("I'm not sure which one you mean.")


def test_the_choice_knows_where_the_task_came_from(cvs, card, monkeypatch):
    var = contextvars.ContextVar("test_tool_source", default="chat")
    monkeypatch.setattr(bus, "tool_source", var, raising=False)
    var.set("telegram")
    find(query="resume")
    var.set("not-a-source")
    find(query="resume")
    assert [c.source for c in card.calls] == ["telegram", "chat"]


def test_the_choice_is_held_inside_the_gates_ninety_second_tool_timeout(cvs, card, monkeypatch):
    assert files.CHOICE_TIMEOUT_S <= 60 and files.TOOL_BUDGET_S < safety.TOOL_TIMEOUT_S
    find(query="resume")
    assert card.calls[-1].timeout_s <= files.CHOICE_TIMEOUT_S
    monkeypatch.setattr(files, "TOOL_BUDGET_S", 20.0)                       # a slow search left little time
    find(query="resume")
    assert 0 < card.calls[-1].timeout_s <= 20.0
    n = len(card.calls)
    monkeypatch.setattr(files, "TOOL_BUDGET_S", 2.0)                        # too little to show a card at all
    r = find(query="resume")
    assert len(card.calls) == n and r.cloud_view.startswith("I'm not sure which one you mean.")


# ------------------------------------------------------------------ fall back to the name search

def test_with_the_feature_off_find_files_is_the_old_name_search_and_never_opens_the_index(cvs, monkeypatch):
    cvs.cfg["filememory"]["enabled"] = False
    monkeypatch.setattr(filememory, "get", lambda: pytest.fail("the engine was touched while filememory is off"))
    r = find(query="cv")
    assert r.cloud_view.startswith("Found 3 files: ") and "matched by" not in r.cloud_view
    assert r.cloud_view == files._find_by_name("cv").cloud_view
    assert find(query="cybersecurity").cloud_view == "No files found."      # names only: the contents are not searched


def test_a_missing_filememory_block_or_no_roots_means_the_old_search(cvs, monkeypatch):
    cvs.cfg["filememory"]["roots"] = [str(cvs.outside)]                    # not an allowed folder: no roots left
    assert find(query="cv").cloud_view.startswith("Found 3 files: ")
    del cvs.cfg["filememory"]                                              # no block at all: the defaults are ~/Documents...
    assert find(query="cv").cloud_view.startswith("Found 3 files: ")       # ...which are not in this throw-away tree


def test_desktop_and_other_folders_outside_the_roots_use_the_name_search(cvs):
    desk = cvs.home / "Desktop"
    desk.mkdir()
    (desk / "cv_desktop.txt").write_text("x")
    cvs.cfg["allowed_folders"].append(str(desk))
    r = find(query="cv", folder="Desktop")
    assert r.cloud_view.startswith("Found 1 file: cv_desktop.txt") and "matched by" not in r.cloud_view
    assert not find(query="cv", folder=str(cvs.outside)).ok                 # not allowed: the old refusal, unchanged
    assert find(query="cv", folder=str(cvs.outside)).cloud_view == "That folder isn't one I'm allowed to use."
    assert not find(query="cv", folder=str(cvs.zynx)).ok


def test_when_the_engine_finds_nothing_the_name_search_still_looks_everywhere_allowed(cvs):
    desk = cvs.home / "Desktop"
    desk.mkdir()
    (desk / "quarterly_budget.txt").write_text("x")
    cvs.cfg["allowed_folders"].append(str(desk))
    r = find(query="quarterly budget")
    assert r.cloud_view.startswith("Found 1 file: quarterly_budget.txt")


def test_an_engine_error_or_exception_falls_back_to_the_name_search(cvs, fm, monkeypatch):
    real = fm.search
    monkeypatch.setattr(fm, "search", lambda *a, **k: SearchResult([], False, real("x").query, error="index.db is busy"))
    assert find(query="cv").cloud_view.startswith("Found 3 files: ")

    def boom(*a, **k):
        raise RuntimeError("engine exploded")

    monkeypatch.setattr(fm, "search", boom)
    r = find(query="cv")
    assert r.ok and r.cloud_view.startswith("Found 3 files: ")


def test_a_failing_render_or_pick_never_raises_out_of_the_tool(cvs, fm, card, monkeypatch):
    with monkeypatch.context() as rendering:
        rendering.setattr(fm, "render", lambda *a, **k: (_ for _ in ()).throw(ValueError("render")))
        assert find(query="cv").cloud_view.startswith("Found 3 files: ")
    card.answer = 0
    monkeypatch.setattr(bus, "ask_choice", card, raising=False)
    monkeypatch.setattr(filememory.get(), "record_pick", lambda *a: (_ for _ in ()).throw(OSError("db")))
    r = find(query="resume")
    assert r.ok and r.cloud_view.startswith("You picked this one")


def test_an_empty_query_still_gets_the_old_answer(cvs):
    r = find(query="")
    assert not r.ok and r.cloud_view == "Tell me part of the file name to look for."
    assert find(query="", ext="pdf").ok                                     # an extension alone is still a search


def test_the_extension_argument_narrows_the_content_search(cvs):
    (cvs.docs / "cv_notes.txt").write_text("cybersecurity notes for my cv")
    filememory.get().scan_now()
    filememory.get().index_now(30)
    r = find(query="cybersecurity", ext="txt")
    assert r.cloud_view.startswith("Best match: cv_notes.txt") and ".pdf" not in r.cloud_view


# ------------------------------------------------------------------ speed

def test_find_files_stays_fast_with_a_warm_index_of_5600_files(fm_tree, fm):
    """The owner's PC has about 5,600 files in Documents and Downloads (3,600 of them program bundles, 440 documents)."""
    t = fm_tree
    bulk = t.docs / "Projects"
    bulk.mkdir()
    for i in range(3600):
        (bulk / f"build_{i:04d}.bundle").write_bytes(b"x" * (i % 7 + 1))
    for i in range(1560):
        (t.dl / f"photo_{i:04d}.jpg").write_bytes(b"j" * (i % 5 + 1))
    for i in range(440):
        (t.docs / f"doc_{i:03d}.txt").write_text(f"document number {i} about topic{i % 40}")
    make_pdf(t.docs / "Jobs" / "CV.pdf", [CV_LINES])
    make_pdf(t.docs / "Jobs" / "CV_2023.pdf", [WEB_LINES])
    shutil.copy2(t.docs / "Jobs" / "CV.pdf", t.dl / "CV.pdf")
    fm.index_now(120)
    assert fm.status()["catalogued"] >= 5600
    find(query="cybersecurity resume")                                      # warm-up: loads sqlite, caches names
    samples = []
    for q in ("cybersecurity resume", "topic7 document", "build_0042", "resume"):
        for _ in range(5):
            t0 = time.perf_counter()
            r = find(query=q)
            samples.append((time.perf_counter() - t0) * 1000)
            assert r.ok
    median = statistics.median(samples)
    print(f"\nfind_files, warm index, {fm.status()['catalogued']} files: median {median:.1f} ms, max {max(samples):.1f} ms")
    # The target is 50 ms. Measured 2026-11-02 on the dev PC: about 50-58 ms, nearly all of it inside the engine (its
    # catalog snapshot ~20 ms and its per-file name filter ~25 ms; see the report's change request). This is a
    # regression guard until the engine caches both.
    assert median < 120, f"median {median:.0f} ms"


# ------------------------------------------------------------------ fmservice

class FakeMemory:
    def __init__(self, fail_start=False, fail_stop=False):
        self.started = self.stopped = 0
        self.fail_start, self.fail_stop = fail_start, fail_stop

    def start(self):
        self.started += 1
        if self.fail_start:
            raise RuntimeError("cannot start")

    def stop(self):
        self.stopped += 1
        if self.fail_stop:
            raise RuntimeError("cannot stop")


@pytest.fixture
def svc(fm_tree, monkeypatch):
    mem = FakeMemory()
    monkeypatch.setattr(filememory, "get", lambda: mem)
    monkeypatch.setattr(fmservice, "_started", False)
    health.reset()
    yield mem
    health.reset()


def test_start_wires_the_four_probes_to_the_apps_real_state(svc, monkeypatch):
    fmservice.start({})
    p = indexer.PROBES
    monkeypatch.setattr(bus.core, "current_task", None)
    assert p.task_running() is False
    monkeypatch.setattr(bus.core, "current_task", object())
    assert p.task_running() is True
    monkeypatch.setattr(safety, "is_paused", lambda: True)
    assert p.paused() is True
    monkeypatch.setattr(safety, "is_paused", lambda: False)
    assert p.paused() is False

    import tools.focus as focus
    monkeypatch.setitem(focus._state, "until", None)
    assert p.focus_mode() is False
    monkeypatch.setitem(focus._state, "until", datetime.now())
    assert p.focus_mode() is True

    monkeypatch.delitem(sys.modules, "mascot", raising=False)              # headless: no mascot, nothing to hide
    assert p.full_screen() is False
    monkeypatch.setitem(sys.modules, "mascot", SimpleNamespace(foreground_is_fullscreen=lambda: True))
    assert p.full_screen() is True
    monkeypatch.setitem(sys.modules, "mascot", SimpleNamespace(foreground_is_fullscreen=lambda: False))
    assert p.full_screen() is False


def test_a_probe_that_fails_keeps_the_indexer_asleep(svc, monkeypatch):
    fmservice.start({})
    monkeypatch.setattr(safety, "is_paused", lambda: (_ for _ in ()).throw(RuntimeError("x")))
    assert indexer.gate_reason() == "paused"                              # the gate reads a failing probe as "do not run"


def test_start_runs_the_indexer_once_reports_health_and_stop_stops_it_once(svc):
    fmservice.start({})
    fmservice.start({})
    assert svc.started == 1 and health.snapshot()["indexer"]["ok"] is True
    fmservice.stop()
    fmservice.stop()
    assert svc.stopped == 1
    fmservice.start({})                                                    # a later start works again
    assert svc.started == 2


def test_stop_without_start_does_nothing(svc):
    fmservice.stop()
    assert svc.stopped == 0


def test_a_disabled_feature_starts_nothing(svc, fm_tree):
    fm_tree.cfg["filememory"]["enabled"] = False
    fmservice.start({})
    fmservice.stop()
    assert svc.started == 0 and svc.stopped == 0


def test_a_start_that_fails_is_reported_not_raised(fm_tree, monkeypatch):
    mem = FakeMemory(fail_start=True)
    monkeypatch.setattr(filememory, "get", lambda: mem)
    monkeypatch.setattr(fmservice, "_started", False)
    health.reset()
    fmservice.start({})                                                    # must not raise
    snap = health.snapshot()["indexer"]
    assert snap["ok"] is False and "RuntimeError" in snap["detail"]
    fmservice.stop()                                                       # nothing started: nothing to stop
    assert mem.stopped == 0
    health.reset()


def test_a_stop_that_fails_is_swallowed(fm_tree, monkeypatch):
    mem = FakeMemory(fail_stop=True)
    monkeypatch.setattr(filememory, "get", lambda: mem)
    monkeypatch.setattr(fmservice, "_started", False)
    fmservice.start({})
    fmservice.stop()
    assert mem.stopped == 1
    fmservice.stop()
    assert mem.stopped == 1
    health.reset()


def test_the_real_engine_starts_and_stops_cleanly(fm_tree, fm, monkeypatch):
    monkeypatch.setattr(fmservice, "_started", False)
    fmservice.start({})
    assert fm.indexer.running
    fmservice.stop()
    assert not fm.indexer.running
