"""The version has one source (version.py); main.py --version prints it and pyproject.toml reads it."""
from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
import version  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_version_is_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", version.__version__)


def test_main_version_flag_prints_it_and_exits(capsys, monkeypatch):
    monkeypatch.setattr(main.crashlog, "install", lambda *a, **k: None)     # no crash hooks in the test process
    with pytest.raises(SystemExit) as e:
        main.main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"Zynx {version.__version__}"


def test_pyproject_reads_the_version_from_version_py():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" not in meta["project"] and "version" in meta["project"]["dynamic"]
    assert meta["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "version.__version__"}
