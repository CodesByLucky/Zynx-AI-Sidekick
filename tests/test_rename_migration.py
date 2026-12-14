"""The Jarvis -> Zynx rename: credential-service migration and data-file migration.

Everything runs against a fake in-memory keyring and tmp_path. The real Windows Credential Manager and the
real data folder are never touched.
"""
from __future__ import annotations

import logging
import sqlite3
import sys
from pathlib import Path

import pytest

import config
import secrets_store

SECRET = "gsk_" + "A1b2C3d4" * 6   # fake value; asserted never to appear in a log line


class FakeKeyring:
    """Stands in for the `keyring` module inside secrets_store: an in-memory {(service, name): value} store."""

    def __init__(self) -> None:
        self.store: dict[tuple[str, str], str] = {}
        self.calls: list[tuple] = []
        self.fail_get: set[str] = set()          # services whose get_password raises
        self.fail_set: set[str] = set()          # services whose set_password raises
        self.fail_delete: set[str] = set()       # services whose delete_password raises
        self.corrupt_on_set = False              # set_password stores something different

    def get_password(self, service, name):
        self.calls.append(("get", service, name))
        if service in self.fail_get:
            raise RuntimeError("backend down")
        return self.store.get((service, name))

    def set_password(self, service, name, value):
        self.calls.append(("set", service, name))
        if service in self.fail_set:
            raise RuntimeError("backend refused")
        self.store[(service, name)] = value + "X" if self.corrupt_on_set else value

    def delete_password(self, service, name):
        self.calls.append(("delete", service, name))
        if service in self.fail_delete:
            raise RuntimeError("cannot delete")
        del self.store[(service, name)]


@pytest.fixture
def kr(monkeypatch):
    fake = FakeKeyring()
    monkeypatch.setattr(secrets_store, "keyring", fake)
    return fake


def test_service_names_are_pinned():
    assert secrets_store.SERVICE == "zynx"
    assert secrets_store.LEGACY_SERVICE == "jarvis"


def test_new_service_is_read_first_and_legacy_is_left_alone(kr):
    kr.store[("zynx", "groq")] = "new-value"
    kr.store[("jarvis", "groq")] = "old-value"
    assert secrets_store.get_secret("groq") == "new-value"
    assert secrets_store.has_secret("groq") is True
    assert kr.store[("jarvis", "groq")] == "old-value"           # nothing migrated, nothing deleted
    assert not [c for c in kr.calls if c[0] in ("set", "delete")]


def test_legacy_secret_is_copied_verified_then_deleted(kr, caplog):
    kr.store[("jarvis", "groq")] = SECRET
    with caplog.at_level(logging.INFO, logger="zynx.secrets"):
        assert secrets_store.get_secret("groq") == SECRET
    assert kr.store == {("zynx", "groq"): SECRET}                 # copied, legacy gone
    # order: copy, read back, and only then delete the legacy entry
    ops = [c[0] + ":" + c[1] for c in kr.calls]
    assert ops.index("set:zynx") < ops.index("delete:jarvis")
    assert ops[ops.index("set:zynx") + 1] == "get:zynx"            # the read-back verification
    msgs = [r.getMessage() for r in caplog.records if r.name == "zynx.secrets"]
    assert msgs == ["migrated secret 'groq' to the zynx credential service"]
    assert SECRET not in caplog.text


def test_second_read_after_migration_uses_the_new_service_only(kr):
    kr.store[("jarvis", "telegram_token")] = SECRET
    assert secrets_store.has_secret("telegram_token") is True       # has_secret migrates too
    assert kr.store == {("zynx", "telegram_token"): SECRET}
    kr.calls.clear()
    assert secrets_store.get_secret("telegram_token") == SECRET
    assert all(c[1] == "zynx" for c in kr.calls)


def test_missing_everywhere(kr):
    with pytest.raises(secrets_store.MissingSecret):
        secrets_store.get_secret("groq")
    assert secrets_store.has_secret("groq") is False
    assert kr.store == {}


def test_empty_values_count_as_missing(kr):
    kr.store[("zynx", "groq")] = ""
    kr.store[("jarvis", "groq")] = ""
    assert secrets_store.has_secret("groq") is False
    with pytest.raises(secrets_store.MissingSecret):
        secrets_store.get_secret("groq")
    assert not [c for c in kr.calls if c[0] in ("set", "delete")]


def test_set_secret_writes_the_new_service_only(kr):
    kr.store[("jarvis", "groq")] = "stale"
    secrets_store.set_secret("groq", SECRET)
    assert kr.store[("zynx", "groq")] == SECRET
    assert kr.store[("jarvis", "groq")] == "stale"                  # set never touches the legacy entry
    assert secrets_store.get_secret("groq") == SECRET               # and the new one wins over the stale one
    assert [c for c in kr.calls if c[0] == "set"] == [("set", "zynx", "groq")]


def test_unverified_copy_keeps_the_legacy_entry(kr, caplog):
    kr.store[("jarvis", "groq")] = SECRET
    kr.corrupt_on_set = True
    with caplog.at_level(logging.WARNING, logger="zynx.secrets"):
        assert secrets_store.get_secret("groq") == SECRET           # still works from the legacy value
    assert kr.store[("jarvis", "groq")] == SECRET                   # NOT deleted
    assert not [c for c in kr.calls if c[0] == "delete"]
    assert "kept the legacy entry" in caplog.text and SECRET not in caplog.text


def test_failed_copy_keeps_the_legacy_entry(kr, caplog):
    kr.store[("jarvis", "groq")] = SECRET
    kr.fail_set.add("zynx")
    with caplog.at_level(logging.WARNING, logger="zynx.secrets"):
        assert secrets_store.get_secret("groq") == SECRET
    assert kr.store == {("jarvis", "groq"): SECRET}
    assert SECRET not in caplog.text


def test_failed_legacy_delete_still_returns_the_value(kr, caplog):
    kr.store[("jarvis", "groq")] = SECRET
    kr.fail_delete.add("jarvis")
    with caplog.at_level(logging.WARNING, logger="zynx.secrets"):
        assert secrets_store.get_secret("groq") == SECRET
    assert kr.store[("zynx", "groq")] == SECRET                     # the copy is in place
    assert "could not delete the legacy entry" in caplog.text and SECRET not in caplog.text


def test_unreadable_legacy_service_is_just_missing(kr):
    kr.fail_get.add("jarvis")
    assert secrets_store.has_secret("groq") is False
    with pytest.raises(secrets_store.MissingSecret):
        secrets_store.get_secret("groq")


def test_broken_new_service_still_propagates_like_before(kr):
    kr.fail_get.add("zynx")
    with pytest.raises(RuntimeError):
        secrets_store.get_secret("groq")                            # brain.py maps this to BackendUnavailable
    assert secrets_store.has_secret("groq") is False                # has_secret never raises


# ---------------------------------------------------------------- data-file migration

def _make_db(path: Path, value: str) -> None:
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (v TEXT)")
    con.execute("INSERT INTO t VALUES (?)", (value,))
    con.commit()
    con.close()


def test_legacy_db_names_are_pinned():
    assert config.DB_NAME == "zynx.db"
    assert config.LEGACY_DB_NAME == "jarvis.db"


def test_db_is_renamed_with_wal_and_shm(tmp_path, caplog):
    _make_db(tmp_path / "jarvis.db", "hello")
    (tmp_path / "jarvis.db-wal").write_bytes(b"wal")
    (tmp_path / "jarvis.db-shm").write_bytes(b"shm")
    with caplog.at_level(logging.INFO, logger="zynx.config"):
        moved = config.migrate_legacy_names(tmp_path)
    assert moved == ["jarvis.db -> zynx.db", "jarvis.db-wal -> zynx.db-wal", "jarvis.db-shm -> zynx.db-shm"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["zynx.db", "zynx.db-shm", "zynx.db-wal"]
    assert (tmp_path / "zynx.db-wal").read_bytes() == b"wal"
    assert "migrated the database" in caplog.text
    con = sqlite3.connect(tmp_path / "zynx.db")
    assert con.execute("SELECT v FROM t").fetchall() == [("hello",)]    # the data came along
    con.close()


def test_migration_is_idempotent(tmp_path):
    _make_db(tmp_path / "jarvis.db", "once")
    assert config.migrate_legacy_names(tmp_path) == ["jarvis.db -> zynx.db"]
    assert config.migrate_legacy_names(tmp_path) == []
    assert config.migrate_legacy_names(tmp_path) == []
    assert [p.name for p in tmp_path.iterdir()] == ["zynx.db"]


def test_nothing_to_migrate_is_a_noop(tmp_path):
    assert config.migrate_legacy_names(tmp_path) == []
    assert list(tmp_path.iterdir()) == []
    assert config.migrate_legacy_names(tmp_path / "does_not_exist_yet") == []


def test_an_existing_zynx_db_is_never_overwritten(tmp_path, caplog):
    _make_db(tmp_path / "jarvis.db", "legacy")
    _make_db(tmp_path / "zynx.db", "current")
    with caplog.at_level(logging.WARNING, logger="zynx.config"):
        assert config.migrate_legacy_names(tmp_path) == []
    assert "leaving the legacy file untouched" in caplog.text
    for name, want in (("zynx.db", "current"), ("jarvis.db", "legacy")):
        con = sqlite3.connect(tmp_path / name)
        assert con.execute("SELECT v FROM t").fetchall() == [(want,)]
        con.close()


def test_a_failed_rename_is_rolled_back(tmp_path, monkeypatch, caplog):
    _make_db(tmp_path / "jarvis.db", "keep")
    (tmp_path / "jarvis.db-wal").write_bytes(b"wal")
    real_rename = Path.rename

    def flaky(self, target):
        if self.name == "jarvis.db-wal":
            raise PermissionError("file is in use")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", flaky)
    with caplog.at_level(logging.WARNING, logger="zynx.config"):
        assert config.migrate_legacy_names(tmp_path) == []
    monkeypatch.setattr(Path, "rename", real_rename)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["jarvis.db", "jarvis.db-wal"]   # all back where they were
    assert "will retry on the next start" in caplog.text
    assert config.migrate_legacy_names(tmp_path) == ["jarvis.db -> zynx.db", "jarvis.db-wal -> zynx.db-wal"]


def test_default_folder_is_config_data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    _make_db(tmp_path / "jarvis.db", "x")
    assert config.migrate_legacy_names() == ["jarvis.db -> zynx.db"]
    assert (tmp_path / "zynx.db").exists() and not (tmp_path / "jarvis.db").exists()


# ---------------------------------------------------------------- the rest of the rename, as seen from main / brain

def test_main_wires_the_new_names(tmp_path, monkeypatch):
    import inspect
    import main

    assert inspect.signature(main.acquire_single_instance).parameters["name"].default == "Local\\ZynxSingleInstance"
    assert main.log.name == "zynx.main"

    monkeypatch.setattr(config, "LOGS_DIR", tmp_path / "logs")
    root = logging.getLogger()
    before, hook = list(root.handlers), sys.excepthook
    try:
        main.setup_logging(console=False)
        assert (tmp_path / "logs" / "zynx.log").exists()
        assert not (tmp_path / "logs" / "jarvis.log").exists()
    finally:
        for h in list(root.handlers):
            if h not in before:
                root.removeHandler(h)
                h.close()
        sys.excepthook = hook


def test_main_migrates_before_running_and_only_in_the_instance_that_owns_the_mutex(monkeypatch):
    import main

    events: list[str] = []
    monkeypatch.setattr(main.crashlog, "install", lambda *a, **k: None)         # no crash hooks in the test process
    monkeypatch.setattr(main.datalock, "acquire", lambda *a, **k: None)         # and not the real data\ lock
    monkeypatch.setattr(main, "setup_logging", lambda console=True: events.append("logging"))
    monkeypatch.setattr(config, "migrate_legacy_names", lambda *a, **k: events.append("migrate") or [])
    monkeypatch.setattr(main, "run_headless", lambda: events.append("headless") or 0)
    monkeypatch.setattr(main, "run_app", lambda: events.append("app") or 0)
    monkeypatch.setattr(main, "run_check", lambda: events.append("check") or 0)

    assert main.main(["--headless"]) == 0
    assert events == ["logging", "migrate", "headless"]

    events.clear()
    monkeypatch.setattr(main, "acquire_single_instance", lambda *a, **k: False)     # a second launch
    assert main.main([]) == 0
    assert events == ["logging"]                                                    # no rename under a running app

    events.clear()
    monkeypatch.setattr(main, "acquire_single_instance", lambda *a, **k: True)
    assert main.main([]) == 0
    assert events == ["logging", "migrate", "app"]

    events.clear()
    assert main.main(["--check"]) == 0
    assert events == ["logging", "check"]                                           # --check opens no database


def test_a_failing_migration_never_stops_the_app(monkeypatch):
    import main

    def boom(*a, **k):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(config, "migrate_legacy_names", boom)
    main.migrate_legacy_data()                                                      # logs, does not raise


def test_persona_and_logger_names():
    import brain
    import router

    assert "You are Zynx" in brain._system_prompt() and "jarvis" not in brain._system_prompt().lower()
    assert brain.log.name == "zynx.brain" and router.log.name == "zynx.router"
