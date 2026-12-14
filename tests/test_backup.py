"""backup.py: nightly zip of the data that cannot be rebuilt, retention, restore into a scratch folder (N9 / M11).

Everything runs against temporary folders: config.DATA_DIR and %LOCALAPPDATA% are redirected, so neither the live
``data`` folder nor the real backup folder is touched.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit  # noqa: E402
import backup  # noqa: E402
import config  # noqa: E402
import health  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def box(tmp_path, monkeypatch):
    """A fake data folder, a fake LOCALAPPDATA and a clean health registry."""
    data = tmp_path / "data"
    (data / "notes").mkdir(parents=True)
    local = tmp_path / "local"
    local.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    health.reset()
    yield type("Box", (), {"root": tmp_path, "data": data, "local": local, "dest": tmp_path / "dest"})
    health.reset()


def make_db(path: Path, rows: int = 3, wal: bool = False) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    if wal:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA wal_autocheckpoint=0")           # keep new rows in the -wal file only
    con.execute("CREATE TABLE IF NOT EXISTS t (id INTEGER PRIMARY KEY, v TEXT)")
    con.executemany("INSERT INTO t (v) VALUES (?)", [(f"row{i}",) for i in range(rows)])
    con.commit()
    return con


def populate(data: Path, audit_lines: int = 3) -> None:
    make_db(data / "zynx.db", 5).close()
    make_db(data / "jobs.sqlite", 2).close()
    (data / "notes" / "idea.md").write_text("# idea\nsecret-ish note text", encoding="utf-8")
    (data / "notes" / "sub").mkdir()
    (data / "notes" / "sub" / "deep.md").write_text("deeper", encoding="utf-8")
    (data / "contacts.json").write_text('{"Mom": "+10000000000"}', encoding="utf-8")
    (data / "memory.md").write_text("# memory\nI like tea.\n", encoding="utf-8")
    for i in range(audit_lines):
        audit.append({"source": "test", "tool": f"tool{i}", "decision": "ran"})


def names(zip_path: Path) -> set[str]:
    with zipfile.ZipFile(zip_path) as zf:
        return set(zf.namelist())


def rows_in(blob_path: Path, table: str = "t") -> list[str]:
    con = sqlite3.connect(blob_path)
    try:
        return [r[0] for r in con.execute(f"SELECT v FROM {table} ORDER BY id")]
    finally:
        con.close()


# ------------------------------------------------------------------ what goes in

def test_backup_holds_the_expected_files_and_nothing_else(box):
    populate(box.data)
    for junk in ("browser_profile/Default/Cookies", "models/big.onnx", "tmp/shot.png", "mascot_pos.json", "groq_usage.json"):
        p = box.data / junk
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"do not back me up")
    (box.root / "logs").mkdir()
    (box.root / "logs" / "zynx.log").write_text("log line", encoding="utf-8")
    z = backup.run_backup(box.dest)
    assert z.parent == box.dest and backup.NAME_RE.fullmatch(z.name)
    assert names(z) == {"zynx.db", "jobs.sqlite", "contacts.json", "memory.md", "audit.jsonl", "audit.head",
                        "notes/idea.md", "notes/sub/deep.md", "MANIFEST.json"}


def test_missing_files_are_skipped_without_an_error(box):
    z = backup.run_backup(box.dest)                           # an empty data folder
    assert names(z) == {"MANIFEST.json"}
    (box.data / "memory.md").write_text("only this", encoding="utf-8")
    assert names(backup.run_backup(box.dest)) == {"memory.md", "MANIFEST.json"}
    assert health.snapshot()["backup"]["ok"] is True


def test_databases_are_copied_with_the_backup_api_including_the_wal(box):
    populate(box.data)
    live = make_db(box.data / "zynx.db", 0, wal=True)         # a live DB: new rows sit in zynx.db-wal only
    live.execute("INSERT INTO t (v) VALUES ('only-in-the-wal')")
    live.commit()
    try:
        assert (box.data / "zynx.db-wal").stat().st_size > 0
        z = backup.run_backup(box.dest)
    finally:
        live.close()
    out = box.root / "x"
    with zipfile.ZipFile(z) as zf:
        zf.extract("zynx.db", out)
    got = rows_in(out / "zynx.db")
    assert "only-in-the-wal" in got and got[:5] == [f"row{i}" for i in range(5)]
    assert not list(out.glob("zynx.db-*"))                    # one self-contained file


def test_no_plaintext_database_copy_is_left_on_disk(box):
    populate(box.data)
    z = backup.run_backup(box.dest)
    assert sorted(p.name for p in box.dest.iterdir()) == [z.name]
    assert not any(p.suffix == ".part" for p in box.dest.iterdir())


def test_a_broken_database_is_reported_but_the_rest_is_backed_up(box):
    populate(box.data)
    (box.data / "jobs.sqlite").write_bytes(b"this is not a database at all, just text" * 10)
    z = backup.run_backup(box.dest)
    assert "jobs.sqlite" not in names(z) and "zynx.db" in names(z) and "notes/idea.md" in names(z)
    st = health.snapshot()["backup"]
    assert st["ok"] is False and "jobs.sqlite" in st["detail"]
    with zipfile.ZipFile(z) as zf:
        assert "jobs.sqlite" in json.loads(zf.read("MANIFEST.json"))["problems"][0]


def test_aliases_table_of_index_db_is_exported_as_json_only(box):
    populate(box.data)
    con = sqlite3.connect(box.data / "index.db")
    con.execute("CREATE TABLE aliases (phrase TEXT, blob TEXT, picks INTEGER, last_used TEXT, PRIMARY KEY (phrase, blob))")
    con.execute("INSERT INTO aliases VALUES ('cyber cv', 'abc123', 2, '2026-11-01')")
    con.execute("CREATE TABLE files (id INTEGER PRIMARY KEY, path TEXT)")
    con.execute("INSERT INTO files (path) VALUES ('C:/secret/path.pdf')")
    con.commit()
    con.close()
    z = backup.run_backup(box.dest)
    assert "index.db" not in names(z) and backup.ALIASES_FILE in names(z)
    with zipfile.ZipFile(z) as zf:
        payload = json.loads(zf.read(backup.ALIASES_FILE))
    assert payload["rows"] == [{"phrase": "cyber cv", "blob": "abc123", "picks": 2, "last_used": "2026-11-01"}]
    assert "secret/path" not in json.dumps(payload)


def test_missing_or_incomplete_index_db_is_skipped_silently(box):
    populate(box.data)
    assert backup.ALIASES_FILE not in names(backup.run_backup(box.dest))          # no index.db
    sqlite3.connect(box.data / "index.db").close()                                # a file without an aliases table
    assert backup.ALIASES_FILE not in names(backup.run_backup(box.dest))
    assert health.snapshot()["backup"]["ok"] is True


def test_audit_pair_stays_consistent_while_the_log_is_being_written(box):
    populate(box.data, audit_lines=5)
    stop = threading.Event()

    def writer() -> None:
        i = 0
        while not stop.is_set() and i < 150:
            audit.append({"source": "test", "tool": f"w{i}", "decision": "ran"})
            i += 1

    t = threading.Thread(target=writer)
    t.start()
    zips = []
    try:
        for _ in range(4):
            zips.append(backup.run_backup(box.dest))
            time.sleep(0.02)
    finally:
        stop.set()
        t.join()
    for i, z in enumerate(zips):
        res = backup.restore(z, box.root / f"r{i}")
        assert res.audit_ok, res.audit_message


def test_default_destination_follows_localappdata_at_call_time(box, monkeypatch):
    populate(box.data)
    z = backup.run_backup()
    assert z.parent == box.local / "Zynx" / "backups"
    other = box.root / "elsewhere"
    monkeypatch.setenv("LOCALAPPDATA", str(other))
    assert backup.default_dest() == other / "Zynx" / "backups"


def test_backup_is_quick(box):
    populate(box.data, audit_lines=30)
    t0 = time.monotonic()
    backup.run_backup(box.dest)
    assert time.monotonic() - t0 < 3.0


def test_module_never_touches_secrets_or_the_network():
    src = (ROOT / "backup.py").read_text(encoding="utf-8")
    for bad in ("keyring", "secrets_store", "subprocess", "requests", "urllib", "socket", "smtplib", "http"):
        assert f"import {bad}" not in src and f"from {bad}" not in src, bad


# ------------------------------------------------------------------ retention

def test_only_the_newest_14_zips_are_kept_and_only_ours_are_deleted(box):
    populate(box.data)
    box.dest.mkdir()
    bystanders = [box.dest / "notes.txt", box.dest / "zynx-backup-old.zip", box.dest / "other-20200101-000000.zip",
                  box.dest / "zynx-backup-20200101-000000.zip.bak"]
    for p in bystanders:
        p.write_text("not ours to delete", encoding="utf-8")
    ancient = box.dest / "zynx-backup-20200101-000000.zip"        # ours and old: it must go
    ancient.write_bytes(b"PK")
    made = [backup.run_backup(box.dest) for _ in range(15)]       # several in the same second: -1, -2 ... suffixes
    kept = backup.list_backups(box.dest)
    assert len(kept) == 14 and kept == list(reversed(made[1:]))   # the 14 newest, newest first
    assert not ancient.exists() and not made[0].exists()
    assert all(p.exists() for p in bystanders)


def test_same_second_backups_do_not_overwrite_each_other(box):
    populate(box.data)
    a, b = backup.run_backup(box.dest), backup.run_backup(box.dest)
    assert a != b and a.exists() and b.exists()


def test_stale_half_written_files_are_cleaned_but_fresh_ones_are_not(box):
    populate(box.data)
    box.dest.mkdir()
    stale = box.dest / "zynx-backup-20200101-000000.zip.part"
    fresh = box.dest / "zynx-backup-20200101-000001.zip.part"
    stale.write_bytes(b"x")
    fresh.write_bytes(b"x")
    os.utime(stale, (time.time() - 7200, time.time() - 7200))
    backup.run_backup(box.dest)
    assert not stale.exists() and fresh.exists()


def test_a_failed_run_leaves_no_partial_file(box, monkeypatch):
    populate(box.data)
    box.dest.mkdir()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(backup, "_aliases_json", boom)
    with pytest.raises(OSError):
        backup.run_backup(box.dest)
    assert list(box.dest.iterdir()) == []


# ------------------------------------------------------------------ maybe_run / schedule

def test_maybe_run_backs_up_when_none_exists_or_the_newest_is_old(box):
    populate(box.data)
    first = backup.maybe_run(24, box.dest)
    assert first is not None and first.exists()
    assert backup.maybe_run(24, box.dest) is None                          # fresh: nothing to do
    old = time.time() - 25 * 3600
    os.utime(first, (old, old))
    second = backup.maybe_run(24, box.dest)
    assert second is not None and second != first


def test_maybe_run_swallows_failures_and_reports_them(box, monkeypatch):
    def boom(*a, **k):
        raise OSError("no space left")

    monkeypatch.setattr(backup, "run_backup", boom)
    assert backup.maybe_run(24, box.dest) is None
    st = health.snapshot()["backup"]
    assert st["ok"] is False and "OSError" in st["detail"]


def test_scheduled_backup_skips_when_a_catch_up_just_ran(box, monkeypatch):
    populate(box.data)
    seen = []
    monkeypatch.setattr(backup, "maybe_run", lambda hours=24, *a, **k: seen.append(hours))
    backup.scheduled_backup()
    assert seen == [backup.NIGHTLY_MIN_AGE_H] and backup.NIGHTLY_MIN_AGE_H < 24


def test_register_adds_one_fixed_03_00_job_that_survives_a_restart(box):
    import bus
    import scheduler

    db = box.root / "jobs.sqlite"
    scheduler.stop()
    scheduler.start(bus.NullBridge(), db_path=db)
    try:
        assert backup.register(scheduler) is True
        assert backup.register(scheduler) is True                       # replace-existing: still one job
        jobs = [j for j in scheduler._scheduler.get_jobs() if j.id == backup.JOB_ID]
        assert len(jobs) == 1
        job = jobs[0]
        assert job.func_ref == "backup:scheduled_backup" and job.func is backup.scheduled_backup
        fields = {f.name: str(f) for f in job.trigger.fields}
        assert fields["hour"] == "3" and fields["minute"] == "0"
        assert backup.JOB_ID not in {j["id"] for j in scheduler.list_jobs()}   # not shown as a reminder
        assert scheduler.cancel_job(backup.JOB_ID) is False                    # and not cancellable as one
    finally:
        scheduler.stop()
    scheduler.start(bus.NullBridge(), db_path=db)                              # "restart": same jobs.sqlite
    try:
        again = scheduler._scheduler.get_job(backup.JOB_ID)
        assert again is not None and again.func is backup.scheduled_backup
    finally:
        scheduler.stop()


def test_register_never_raises():
    class Broken:
        def schedule_daily(self, *a, **k):
            raise RuntimeError("scheduler down")

    assert backup.register(Broken()) is False


# ------------------------------------------------------------------ restore

def test_restore_round_trip_into_a_scratch_folder_verifies(box):
    populate(box.data)
    z = backup.run_backup(box.dest)
    res = backup.restore(z, box.root / "scratch")
    assert res.ok and res.audit_ok and res.audit_message == "ok"
    assert res.db_checks == {"zynx.db": "ok", "jobs.sqlite": "ok"}
    out = box.root / "scratch"
    assert rows_in(out / "zynx.db") == [f"row{i}" for i in range(5)]
    assert (out / "notes" / "sub" / "deep.md").read_text(encoding="utf-8") == "deeper"
    assert (out / "contacts.json").read_text(encoding="utf-8") == '{"Mom": "+10000000000"}'
    assert (out / "audit.jsonl").read_bytes() == (box.data / "audit.jsonl").read_bytes()
    assert (out / "audit.head").read_bytes() == (box.data / "audit.head").read_bytes()
    assert set(res.files) >= {"zynx.db", "audit.jsonl", "notes/idea.md"}


def test_restored_folder_can_be_used_as_a_data_dir(box, monkeypatch):
    populate(box.data)
    z = backup.run_backup(box.dest)
    backup.restore(z, box.root / "scratch")
    monkeypatch.setattr(config, "DATA_DIR", box.root / "scratch")
    assert audit.verify() == (True, "ok")                                       # the real verify, on the restored copy


def test_restore_refuses_the_live_data_folder_and_anything_around_it(box):
    populate(box.data)
    z = backup.run_backup(box.dest)
    before = sorted(p.name for p in box.data.rglob("*"))
    for target in (box.data, box.data / "notes", box.data / "brand_new", box.data / "x" / "y", box.root):
        with pytest.raises(backup.BackupError, match="live data folder"):
            backup.restore(z, target)
    assert sorted(p.name for p in box.data.rglob("*")) == before
    assert not (box.data / "brand_new").exists()


def test_restore_refuses_a_folder_that_is_not_empty(box):
    populate(box.data)
    z = backup.run_backup(box.dest)
    target = box.root / "busy"
    target.mkdir()
    (target / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(backup.BackupError, match="not empty"):
        backup.restore(z, target)
    assert [p.name for p in target.iterdir()] == ["keep.txt"]
    empty = box.root / "empty"
    empty.mkdir()
    assert backup.restore(z, empty).ok                                          # an existing empty folder is fine


def test_restore_refuses_a_file_target_and_a_missing_zip(box):
    populate(box.data)
    z = backup.run_backup(box.dest)
    f = box.root / "afile"
    f.write_text("x", encoding="utf-8")
    with pytest.raises(backup.BackupError):
        backup.restore(z, f)
    with pytest.raises(backup.BackupError, match="not found"):
        backup.restore(box.root / "nope.zip", box.root / "t")
    bad = box.root / "bad.zip"
    bad.write_bytes(b"not a zip")
    with pytest.raises(backup.BackupError, match="not a readable zip"):
        backup.restore(bad, box.root / "t")


@pytest.mark.parametrize("evil", ["../escape.txt", "notes/../../escape.txt", "/abs.txt", "C:/abs.txt",
                                  "notes/a:stream", "surprise.exe", "browser_profile/Cookies"])
def test_restore_refuses_a_zip_with_unsafe_or_unknown_entries(box, evil):
    z = box.root / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("memory.md", "fine")
        zf.writestr(evil, "bad")
    target = box.root / "t"
    with pytest.raises(backup.BackupError):
        backup.restore(z, target)
    assert not target.exists() or not any(target.iterdir())                     # nothing written before the check
    assert not (box.root / "escape.txt").exists()


def test_restore_refuses_an_oversized_zip(box, monkeypatch):
    populate(box.data)
    z = backup.run_backup(box.dest)
    monkeypatch.setattr(backup, "MAX_RESTORE_BYTES", 10)
    with pytest.raises(backup.BackupError, match="size"):
        backup.restore(z, box.root / "t")


def test_a_tampered_audit_log_in_the_backup_is_caught(box):
    populate(box.data, audit_lines=4)
    z = backup.run_backup(box.dest)
    tampered = box.root / "tampered.zip"
    with zipfile.ZipFile(z) as src, zipfile.ZipFile(tampered, "w") as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == "audit.jsonl":
                data = data.replace(b'"tool": "tool1"', b'"tool": "toolX"')
            dst.writestr(info.filename, data)
    res = backup.restore(tampered, box.root / "scratch")
    assert not res.audit_ok and "line 2" in res.audit_message and not res.ok


def test_a_truncated_audit_tail_is_caught_by_the_head_anchor(box):
    populate(box.data, audit_lines=4)
    z = backup.run_backup(box.dest)
    cut = box.root / "cut.zip"
    with zipfile.ZipFile(z) as src, zipfile.ZipFile(cut, "w") as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == "audit.jsonl":
                data = b"\n".join(data.split(b"\n")[:2]) + b"\n"
            dst.writestr(info.filename, data)
    res = backup.restore(cut, box.root / "scratch")
    assert not res.audit_ok and "shorter" in res.audit_message


def test_verify_audit_dir_agrees_with_audit_verify(box):
    populate(box.data, audit_lines=6)
    assert backup.verify_audit_dir(box.data) == audit.verify() == (True, "ok")
    log = box.data / "audit.jsonl"
    good = log.read_bytes()
    lines = good.split(b"\n")
    variants = {
        "edited": good.replace(b'"tool": "tool2"', b'"tool": "tool9"'),
        "deleted middle": b"\n".join(lines[:2] + lines[3:]),
        "truncated tail": b"\n".join(lines[:4]) + b"\n",
        "blank line": b"\n".join(lines[:2] + [b""] + lines[2:]),
        "garbage": good + b"not json\n",
    }
    for label, data in variants.items():
        log.write_bytes(data)
        mine, theirs = backup.verify_audit_dir(box.data), audit.verify()
        assert mine == theirs and mine[0] is False, label
    log.write_bytes(good)
    (box.data / "audit.head").write_text("{broken", encoding="utf-8")
    assert backup.verify_audit_dir(box.data) == audit.verify() and not audit.verify()[0]
    (box.data / "audit.jsonl").unlink()
    assert backup.verify_audit_dir(box.data) == audit.verify() == (True, "ok")


# ------------------------------------------------------------------ the script

def test_restore_script_verifies_and_refuses(box, capsys):
    import restore_backup

    populate(box.data)
    z = backup.run_backup(box.dest)
    assert restore_backup.main(["--zip", str(z), "--to", str(box.root / "scratch")]) == 0
    out = capsys.readouterr().out
    assert "Audit chain: OK" in out and "VERIFIED" in out and "zynx.db: ok" in out
    assert "secret-ish" not in out and "Mom" not in out                          # never prints backup contents

    assert restore_backup.main(["--zip", str(z), "--to", str(box.data)]) == 2    # the live folder
    assert "REFUSED" in capsys.readouterr().out
    assert restore_backup.main(["--zip", str(z), "--to", str(box.root / "scratch")]) == 2   # now not empty
    capsys.readouterr()


def test_restore_script_defaults_to_the_newest_backup_and_reports_none(box, capsys):
    import restore_backup

    assert restore_backup.main(["--to", str(box.root / "s1")]) == 2              # nothing in %LOCALAPPDATA%\Zynx\backups
    assert "no backup found" in capsys.readouterr().out
    populate(box.data)
    backup.run_backup()                                                           # default folder under the fake LOCALAPPDATA
    assert restore_backup.main(["--to", str(box.root / "s2")]) == 0
    capsys.readouterr()


def test_restore_script_exits_1_when_the_audit_chain_is_broken(box, capsys):
    import restore_backup

    populate(box.data, audit_lines=3)
    z = backup.run_backup(box.dest)
    bad = box.root / "bad.zip"
    with zipfile.ZipFile(z) as src, zipfile.ZipFile(bad, "w") as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            dst.writestr(info.filename, data.replace(b"tool0", b"toolZ") if info.filename == "audit.jsonl" else data)
    assert restore_backup.main(["--zip", str(bad), "--to", str(box.root / "scratch")]) == 1
    out = capsys.readouterr().out
    assert "Audit chain: BAD" in out and "NOT VERIFIED" in out
