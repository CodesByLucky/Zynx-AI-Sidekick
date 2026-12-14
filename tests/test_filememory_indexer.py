"""File memory indexer: bounded work units, the gate, the thread's sleeping, purge, errors, privacy. """
from __future__ import annotations

import builtins
import ctypes
import os
import sqlite3
import sys
import threading
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from filememory import catalog, extract, indexer  # noqa: E402
from filememory.indexer import CpuWindow, Indexer, Probes  # noqa: E402
from filememory_common import (CANARY, fm, fm_tree, make_docx, make_pdf, make_pptx, make_xlsx, write)  # noqa: E402,F401


def open_probes(**over) -> Probes:
    """Everything allows work unless overridden: on AC, you have been away 10 minutes, CPU 3%."""
    p = Probes(on_ac=lambda: True, idle_seconds=lambda: 600.0, cpu_avg=lambda: 3.0)
    for k, v in over.items():
        setattr(p, k, v)
    return p


class FakeClock:
    def __init__(self, step: float = 0.0):
        self.t, self.step = 1000.0, step

    def __call__(self) -> float:
        self.t += self.step
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def new_indexer(fm, **kw) -> Indexer:
    kw.setdefault("priority", lambda: None)
    return Indexer(fm, **kw)


def spy_extraction(monkeypatch) -> list[str]:
    """Record the path of every file the extractor is asked to read."""
    calls: list[str] = []
    real = extract.Extraction

    class Spy(real):
        def __init__(self, path, *a, **k):
            calls.append(str(path))
            super().__init__(path, *a, **k)

    monkeypatch.setattr(extract, "Extraction", Spy)
    return calls


# ------------------------------------------------------------------ end to end

def test_indexes_every_supported_kind_and_makes_the_text_searchable(fm_tree, fm):
    t = fm_tree
    make_pdf(t.docs / "cv.pdf", [["Jane Doe", "Cybersecurity analyst at a SOC"]])
    make_docx(t.docs / "offer.docx", ["Offer letter for the role of penetration tester"])
    make_pptx(t.docs / "deck.pptx", ["Kubernetes migration plan"])
    make_xlsx(t.dl / "budget.xlsx", [["Item", "Cost"], ["Laptop", 65000]])
    write(t.docs / "todo.txt", "buy groceries and renew passport")
    write(t.dl / "photo.png", "not read")
    prog = fm.index_now(30)
    assert not prog.more
    s = fm.status()
    assert s["catalogued"] == 6 and s["indexed"] == 5 and s["waiting"] == 0 and s["errors"] == 0
    assert fm.store.fts_blobs('"penetration"') and fm.store.fts_blobs('"kubernetes"') and fm.store.fts_blobs('"laptop"')
    assert fm.store.fts_blobs('"groceries"') and fm.store.fts_blobs('"cybersecurity"')
    assert fm.store.fts_blobs('"photo"') == {}


def test_exact_copies_are_read_once(fm_tree, fm, monkeypatch):
    calls = spy_extraction(monkeypatch)
    make_pdf(fm_tree.docs / "Jobs" / "cv.pdf", ["same bytes cybersecurity"])
    (fm_tree.dl / "cv (1).pdf").write_bytes((fm_tree.docs / "Jobs" / "cv.pdf").read_bytes())
    fm.index_now(30)
    assert len(calls) == 1
    rows = fm.store.snapshot()
    assert len(rows) == 2 and rows[0].blob == rows[1].blob and all(r.status == "ok" for r in rows)
    assert fm.status()["chunks"] == 1


def test_unchanged_files_are_not_read_again_and_changed_ones_are(fm_tree, fm, monkeypatch):
    calls = spy_extraction(monkeypatch)
    f = write(fm_tree.docs / "note.txt", "alpha words here")
    fm.index_now(30)
    fm.scan_now()
    fm.index_now(30)
    assert len(calls) == 1
    f.write_text("beta words there", encoding="utf-8")
    os.utime(f, (time.time() + 5, time.time() + 5))
    fm.scan_now()
    fm.index_now(30)
    assert len(calls) == 2
    assert fm.store.fts_blobs('"alpha"') == {} and fm.store.fts_blobs('"beta"')       # the old text is gone


def test_trashed_or_moved_files_are_purged_with_their_text(fm_tree, fm):
    a = write(fm_tree.docs / "a.txt", "pineapple notes")
    b = write(fm_tree.docs / "b.txt", "mango notes")
    fm.index_now(30)
    assert fm.store.fts_blobs('"pineapple"')
    a.unlink()
    b.rename(fm_tree.outside / "b.txt")                                       # moved out of the chosen folders
    fm.scan_now()
    assert fm.status()["catalogued"] == 0
    assert fm.store.fts_blobs('"pineapple"') == {} and fm.store.fts_blobs('"mango"') == {}
    assert fm.status()["chunks"] == 0


def test_a_file_that_vanishes_before_it_is_read_is_dropped(fm_tree, fm):
    f = write(fm_tree.docs / "gone.txt", "short lived")
    fm.scan_now()
    f.unlink()
    fm.index_now(10)
    assert fm.status()["catalogued"] == 0


# ------------------------------------------------------------------ secrets, OneDrive, errors

def test_secret_looking_files_are_catalogued_but_never_extracted_or_hashed(fm_tree, fm, monkeypatch):
    t = fm_tree
    calls = spy_extraction(monkeypatch)
    hashed: list[str] = []
    real_hash = catalog.content_hash
    monkeypatch.setattr(catalog, "content_hash", lambda p, size=None: (hashed.append(p), real_hash(p, size))[1])
    write(t.docs / ".env", f"API_KEY=abc {CANARY}")
    write(t.docs / "my_password.txt", f"hunter2 {CANARY}")
    write(t.docs / "server.pem", f"-----BEGIN PRIVATE KEY----- {CANARY}")
    write(t.docs / "Passwords" / "bank.txt", f"pin 1234 {CANARY}")
    write(t.docs / "plain.txt", "an ordinary note")
    fm.index_now(30)
    assert [os.path.basename(c) for c in calls] == ["plain.txt"]
    assert [os.path.basename(h) for h in hashed] == ["plain.txt"]
    s = fm.status()
    assert s["secret"] == 4 and s["indexed"] == 1
    assert fm.store.fts_blobs('"canary"') == {} and fm.store.fts_blobs('"hunter2"') == {}
    assert {r.name for r in fm.store.snapshot() if r.status == "secret"} == {".env", "my_password.txt", "server.pem", "bank.txt"}


def test_onedrive_online_only_files_are_never_read(fm_tree, fm, monkeypatch):
    t = fm_tree
    write(t.docs / "cloud.pdf", "x" * 20)
    write(t.docs / "local.txt", "local words")
    real = catalog._attrs
    monkeypatch.setattr(catalog, "_attrs", lambda e, st: catalog.FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
                        if e.name == "cloud.pdf" else real(e, st))
    calls = spy_extraction(monkeypatch)
    opened: list[str] = []
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (opened.append(str(f)), real_open(f, *a, **k))[1])
    fm.index_now(30)
    assert [os.path.basename(c) for c in calls] == ["local.txt"]
    assert not [o for o in opened if o.endswith("cloud.pdf")]
    cloud = next(r for r in fm.store.snapshot() if r.name == "cloud.pdf")
    assert cloud.status == "skipped" and cloud.note == "offline"


def test_a_bad_file_is_marked_error_once_and_not_retried_on_every_scan(fm_tree, fm, monkeypatch):
    calls = spy_extraction(monkeypatch)
    bad = fm_tree.docs / "broken.pdf"
    bad.write_bytes(b"%PDF-1.4 definitely not a pdf")
    write(fm_tree.docs / "fine.txt", "fine words")
    fm.index_now(30)
    for _ in range(3):
        fm.scan_now()
        fm.index_now(30)
    assert sum(c.endswith("broken.pdf") for c in calls) == 1
    s = fm.status()
    assert s["errors"] == 1 and s["indexed"] == 1 and s["waiting"] == 0
    bad.write_bytes(b"%PDF-1.4 still broken but different")                # a new file: one more try
    fm.scan_now()
    fm.index_now(30)
    assert sum(c.endswith("broken.pdf") for c in calls) == 2


def test_files_with_no_reader_are_hashed_and_counted_as_done(fm_tree, fm):
    write(fm_tree.docs / "old.doc", "legacy word file")
    fm.index_now(30)
    s = fm.status()
    assert s["waiting"] == 0 and s["errors"] == 0 and s["indexed"] == 1 and s["chunks"] == 0


# ------------------------------------------------------------------ bounded units

def test_run_once_stops_when_the_time_budget_is_spent(fm_tree, fm):
    for i in range(40):
        write(fm_tree.docs / f"f{i:02d}.txt", f"document number {i} about topic{i}")
    clock = FakeClock(step=0.01)                                       # every clock read costs 10 ms
    ind = new_indexer(fm, gate=lambda: True, clock=clock)
    first = ind.run_once(max_ms=60)
    assert 1 <= first.steps <= 8 and first.more                        # a few steps, and the rest waits
    done = first.files
    for _ in range(300):
        p = ind.run_once(max_ms=60)
        done += p.files
        assert p.steps <= 8
        if not p.more:
            break
    assert done == 40 and fm.status()["indexed"] == 40


def test_run_once_always_makes_progress_even_with_a_tiny_budget(fm_tree, fm):
    for i in range(3):
        write(fm_tree.docs / f"f{i}.txt", f"words {i}")
    ind = new_indexer(fm, gate=lambda: True)
    guard = 0
    while ind.run_once(max_ms=0).more:
        guard += 1
        assert guard < 50
    assert fm.status()["indexed"] == 3


def test_a_slow_file_is_read_in_steps_not_one_long_block(fm_tree, fm, monkeypatch):
    for i in range(10):
        write(fm_tree.docs / f"slow{i}.txt", "words")

    class Slow:
        """A pretend extractor: 5 steps of 20 ms each per file."""

        def __init__(self, path, ext=None, clock=time.monotonic):
            self.n, self.clock, self.error = 0, clock, None

        def step(self, deadline=None):
            while self.n < 5:
                time.sleep(0.02)
                self.n += 1
                if deadline is not None and self.clock() >= deadline:
                    return self.n >= 5
            return True

        def result(self):
            return extract.Extracted("slow words", 1, 10, "fake")

    monkeypatch.setattr(extract, "Extraction", Slow)
    ind = new_indexer(fm, gate=lambda: True)
    while ind._scan is not None or ind._next_scan is None:             # get the catalog scan out of the way first
        ind.run_once(max_ms=0)
    assert fm.store.pending_count() == 10
    t0 = time.monotonic()
    p = ind.run_once(max_ms=100)
    assert time.monotonic() - t0 < 0.45                                # ~100 ms budget plus one 20 ms step, never 10 x 100 ms
    assert p.more


# ------------------------------------------------------------------ the gate

def test_gate_is_open_only_when_everything_allows_it(fm_tree):
    assert indexer.gate_reason(open_probes()) is None
    assert indexer.default_gate(open_probes())
    cases = {
        "on battery": dict(on_ac=lambda: False),
        "a task is running": dict(task_running=lambda: True),
        "focus mode": dict(focus_mode=lambda: True),
        "paused": dict(paused=lambda: True),
        "full-screen app": dict(full_screen=lambda: True),
        "you are using the PC": dict(idle_seconds=lambda: 119.0),
        "the PC is busy": dict(cpu_avg=lambda: 25.0),
    }
    for reason, over in cases.items():
        assert indexer.gate_reason(open_probes(**over)) == reason, reason
        assert not indexer.default_gate(open_probes(**over))
    assert indexer.gate_reason(open_probes(idle_seconds=lambda: 120.0)) is None          # exactly two minutes is enough
    assert indexer.gate_reason(open_probes(cpu_avg=lambda: None)) is None                # no CPU history yet


def test_ac_only_false_lets_a_laptop_on_battery_index(fm_tree):
    fm_tree.cfg["filememory"]["ac_only"] = False
    assert indexer.gate_reason(open_probes(on_ac=lambda: False)) is None


def test_a_probe_that_fails_keeps_the_gate_shut(fm_tree):
    def boom():
        raise RuntimeError("probe broke")

    for name in ("task_running", "focus_mode", "paused", "full_screen", "on_ac", "idle_seconds"):
        assert indexer.gate_reason(open_probes(**{name: boom})) is not None, name


def test_set_probes_updates_the_shared_defaults_and_rejects_unknown_names(fm_tree):
    indexer.set_probes(on_ac=lambda: True, idle_seconds=lambda: 999.0, cpu_avg=lambda: 1.0)
    assert indexer.default_gate()
    indexer.set_probes(task_running=lambda: True)
    assert indexer.gate_reason() == "a task is running"
    with pytest.raises(TypeError):
        indexer.set_probes(banana=lambda: True)


def test_default_probes_are_safe_and_real_ones_are_lazy(fm_tree, monkeypatch):
    p = Probes()
    assert (p.task_running(), p.focus_mode(), p.paused(), p.full_screen()) == (False, False, False, False)
    import bus
    import psutil

    monkeypatch.setattr(bus, "user_idle_seconds", lambda: 321.0)
    assert p.idle_seconds() == 321.0
    monkeypatch.setattr(psutil, "sensors_battery", lambda: types.SimpleNamespace(power_plugged=False, percent=50))
    assert p.on_ac() is False
    monkeypatch.setattr(psutil, "sensors_battery", lambda: types.SimpleNamespace(power_plugged=True, percent=50))
    assert p.on_ac() is True
    monkeypatch.setattr(psutil, "sensors_battery", lambda: None)                  # a desktop
    assert p.on_ac() is True


def test_cpu_window_averages_the_last_minute_and_ignores_the_first_reading():
    clock, values = FakeClock(), iter([0.0, 40.0, 20.0, 0.0, 0.0])
    w = CpuWindow(clock=clock, sampler=lambda: next(values), window_s=60, min_gap=5)
    assert w.average() is None                                    # the first psutil reading is meaningless
    clock.advance(10)
    assert w.average() == 40.0
    clock.advance(1)
    assert w.average() == 40.0                                    # too soon for another sample
    clock.advance(10)
    assert w.average() == 30.0
    clock.advance(65)                                             # the 40 and 20 readings are now over a minute old
    assert w.average() == 0.0


def test_idle_priority_is_set_on_windows_and_harmless_elsewhere(monkeypatch):
    calls: list = []
    fake = types.SimpleNamespace(kernel32=types.SimpleNamespace(GetCurrentThread=lambda: 77,
                                                               SetThreadPriority=lambda h, p: calls.append((h, p))))
    monkeypatch.setattr(ctypes, "windll", fake, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    indexer._set_idle_priority()
    assert calls == [(77, -15)]
    monkeypatch.setattr(sys, "platform", "linux")
    indexer._set_idle_priority()
    assert len(calls) == 1


# ------------------------------------------------------------------ the thread

def test_the_thread_sleeps_instead_of_polling_while_the_gate_is_shut(fm_tree, fm, monkeypatch):
    write(fm_tree.docs / "a.txt", "words")
    calls = spy_extraction(monkeypatch)
    clock, sleeps, gates = FakeClock(), [], []

    def gate():
        gates.append(clock())
        return False

    ind = new_indexer(fm, gate=gate, clock=clock)

    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock.advance(seconds)                                    # an hour of simulated time passes
        if clock.t - 1000.0 >= 3600:
            ind._stop.set()

    ind._sleep_fn = fake_sleep
    ind._loop()
    assert not calls and fm.store.next_pending() is None
    assert all(s >= indexer.WAKE_S for s in sleeps)
    assert len(sleeps) == len(gates) <= 3600 / indexer.WAKE_S + 1   # about 120 looks in an hour, not thousands


def test_the_thread_works_in_small_units_then_closes_the_database_and_sleeps(fm_tree, fm):
    for i in range(6):
        write(fm_tree.docs / f"n{i}.txt", f"note {i}")
    clock, sleeps = FakeClock(), []
    ind = new_indexer(fm, gate=lambda: True, clock=clock)

    def fake_sleep(seconds):
        sleeps.append(seconds)
        if seconds >= indexer.WAKE_S:                              # nothing left: it went to sleep. Done for this test.
            ind._stop.set()

    ind._sleep_fn = fake_sleep
    ind._loop()
    assert sleeps[-1] == indexer.WAKE_S and not fm.store.is_open   # idle: no database held open
    assert all(s == indexer.UNIT_PAUSE_S for s in sleeps[:-1])     # between units it only takes a short breath
    fm.store.close()
    assert fm.status()["indexed"] == 6


def test_the_gate_is_checked_between_units_so_work_stops_when_you_come_back(fm_tree, fm, monkeypatch):
    for i in range(30):
        write(fm_tree.docs / f"n{i:02d}.txt", f"note {i}")
    state = {"open": True, "looks": 0}

    def gate():
        state["looks"] += 1
        return state["open"] and state["looks"] <= 1                # you touch the mouse right after the first unit

    ind = new_indexer(fm, gate=gate, clock=FakeClock(step=0.1))
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        if seconds >= indexer.WAKE_S:
            ind._stop.set()

    ind._sleep_fn = fake_sleep
    ind._loop()
    assert state["looks"] == 2 and ind.has_work()                    # stopped part-way: the rest waits for the next idle time


def test_pause_and_resume(fm_tree, fm):
    write(fm_tree.docs / "a.txt", "words")
    ind = new_indexer(fm, gate=lambda: True)
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) >= 3:
            ind._stop.set()

    ind._sleep_fn = fake_sleep
    ind.pause()
    assert ind.paused
    ind._loop()
    assert fm.status()["catalogued"] == 0 and sleeps == [indexer.WAKE_S] * 3        # paused: asleep, did nothing
    ind._stop.clear()
    ind.resume()
    assert not ind.paused
    ind.run_once(1000)
    assert fm.status()["indexed"] == 1


def test_a_real_thread_starts_indexes_when_the_gate_opens_and_stops_quickly(fm_tree, fm):
    for i in range(5):
        write(fm_tree.docs / f"t{i}.txt", f"thread note {i}")
    fm.indexer = ind = new_indexer(fm, gate=lambda: True)
    ind.start()
    ind.start()                                                    # a second start does not make a second thread
    assert sum(t.name == "filememory-indexer" for t in threading.enumerate()) == 1
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if fm.store.exists() and fm.status()["indexed"] == 5:
            break
        time.sleep(0.05)
    t0 = time.monotonic()
    ind.stop()
    assert time.monotonic() - t0 < 2 and not ind.running
    assert fm.status()["indexed"] == 5


def test_a_real_thread_with_a_shut_gate_does_nothing_and_stop_wakes_it_at_once(fm_tree, fm):
    write(fm_tree.docs / "a.txt", "words")
    ind = new_indexer(fm, gate=lambda: False)
    ind.start()
    time.sleep(0.2)
    t0 = time.monotonic()
    ind.stop()
    assert time.monotonic() - t0 < 1.0                             # it was asleep for 30 s, and woke on stop
    assert not fm.store.exists() or fm.status()["catalogued"] == 0


def test_an_error_in_a_unit_is_reported_and_the_thread_survives(fm_tree, fm, monkeypatch):
    write(fm_tree.docs / "a.txt", "words")
    reports: list[tuple] = []
    monkeypatch.setitem(sys.modules, "health", types.SimpleNamespace(report=lambda c, ok, d="": reports.append((c, ok, d))))
    ind = new_indexer(fm, gate=lambda: True, clock=FakeClock())
    real = fm.store.next_pending
    boom = {"n": 0}

    def flaky():
        boom["n"] += 1
        if boom["n"] == 1:
            raise sqlite3.DatabaseError("disk image is malformed")
        return real()

    monkeypatch.setattr(fm.store, "next_pending", flaky)
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        if seconds >= indexer.WAKE_S and len(sleeps) > 2:
            ind._stop.set()

    ind._sleep_fn = fake_sleep
    ind._loop()
    assert ("indexer", False, "DatabaseError while indexing") in reports
    assert ("indexer", True, "") in reports                        # and it recovered
    assert sleeps[0] == indexer.ERROR_BACKOFF_S
    assert ind.last_error == "DatabaseError"
    fm.store.close()
    assert fm.status()["indexed"] == 1


def test_health_gets_an_ok_after_a_scan_and_a_missing_health_module_is_harmless(fm_tree, fm, monkeypatch):
    reports: list[tuple] = []
    monkeypatch.setitem(sys.modules, "health", types.SimpleNamespace(report=lambda c, ok, d="": reports.append((c, ok))))
    write(fm_tree.docs / "a.txt", "words")
    new_indexer(fm, gate=lambda: True).run_once(1000)
    assert ("indexer", True) in reports
    monkeypatch.setitem(sys.modules, "health", None)                # "import health" now raises ImportError
    indexer._health("indexer", True)
    indexer._health("indexer", False, "x")


# ------------------------------------------------------------------ scheduling

def test_the_catalog_is_rescanned_every_scan_minutes_while_idle(fm_tree, fm):
    fm_tree.cfg["filememory"]["scan_minutes"] = 15
    clock = FakeClock()
    ind = new_indexer(fm, gate=lambda: True, clock=clock)
    ind.run_once(1000)
    assert not ind.has_work()
    write(fm_tree.docs / "new.txt", "freshly added")
    clock.advance(14 * 60)
    assert not ind.has_work()                                      # not yet
    clock.advance(2 * 60)
    assert ind.has_work()                                          # 16 minutes: a scan is due
    while ind.run_once(1000).more:
        pass
    assert fm.store.fts_blobs('"freshly"')


def test_a_search_scan_postpones_the_indexers_first_scan(fm_tree, fm):
    write(fm_tree.docs / "a.txt", "words")
    fm.scan_now()                                                  # a search a moment ago
    ind = new_indexer(fm, gate=lambda: True, clock=FakeClock())
    assert ind.run_once(1000).steps >= 1 and fm.store.pending_count() == 0       # it still reads the waiting file
    assert not ind._scan_due()


def test_rebuild_starts_over(fm_tree, fm):
    write(fm_tree.docs / "a.txt", "words about quinoa")
    ind = fm.indexer = new_indexer(fm, gate=lambda: True)
    while ind.run_once(1000).more:
        pass
    fm.store.record_alias("grain", ["h"])
    ind.rebuild()
    s = fm.status()
    assert s["catalogued"] == 0 and fm.store.fts_blobs('"quinoa"') == {} and fm.store.aliases()
    while ind.run_once(1000).more:
        pass
    assert fm.store.fts_blobs('"quinoa"')


def test_disabled_feature_does_not_start_the_thread(fm_tree, fm):
    fm_tree.cfg["filememory"]["enabled"] = False
    fm.start()
    assert not fm.indexer.running
    assert fm.status_line() == "File memory: off."
