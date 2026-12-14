"""Shared test setup.

Tests that need something a clean CI runner does not have carry a marker (pyproject.toml lists them) and skip
with the reason when it is missing:
    needs_edge         a real Microsoft Edge, started headless through Playwright
    needs_network      a live service on the internet
    needs_oww_models   openWakeWord's feature models, which it downloads into the venv on first use
With CI=true (GitHub Actions sets it) the Edge and internet tests skip even where they could run, so CI never
depends on a browser or a third-party site. ZYNX_TEST_LIVE=1 runs them anyway.
Tests that need the git-ignored data/models, a microphone or the local Ollama model skip by themselves.
"""
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _ci_without_live() -> bool:
    return _flag("CI") and not _flag("ZYNX_TEST_LIVE")


def _edge_missing() -> str:
    if _ci_without_live():
        return "CI: real-browser tests are off (ZYNX_TEST_LIVE=1 runs them)"
    roots = [os.environ.get(v) for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    if not any(Path(r, "Microsoft", "Edge", "Application", "msedge.exe").is_file() for r in roots if r):
        return "Microsoft Edge is not installed"
    return ""


def _network_missing() -> str:
    if _ci_without_live():
        return "CI: tests that reach internet services are off (ZYNX_TEST_LIVE=1 runs them)"
    return ""                                          # the test itself skips when the service is unreachable


def _oww_models_missing() -> str:
    try:
        import openwakeword
    except Exception:
        return "openwakeword is not installed"
    models = Path(openwakeword.__file__).resolve().parent / "resources" / "models"
    missing = [n for n in ("melspectrogram.onnx", "embedding_model.onnx") if not (models / n).is_file()]
    if missing:
        return f"openWakeWord feature models not downloaded ({', '.join(missing)}); the app fetches them on first use"
    return ""


_CHECKS = {"needs_edge": _edge_missing, "needs_network": _network_missing, "needs_oww_models": _oww_models_missing}


def pytest_runtest_setup(item):
    for name, missing in _CHECKS.items():
        if item.get_closest_marker(name) is not None:
            reason = missing()
            if reason:
                pytest.skip(reason)


# ---------------------------------------------------------------- no test may write to the owner's live data\
#
# The audit log is hash-chained, so one stray line from a test cannot be removed afterwards without breaking the
# chain, and a stray paused.json would start the real app paused. Every test therefore gets its own audit log and
# pause file in a temporary folder, unless the test sets config.DATA_DIR itself (then that folder is used, as before).

@pytest.fixture(autouse=True)
def _never_touch_the_live_audit_log(tmp_path_factory, monkeypatch):
    import audit
    import config
    import safety

    real = Path(config.DATA_DIR)
    scratch = tmp_path_factory.mktemp("live_data_guard")

    def _where() -> Path:
        current = Path(config.DATA_DIR)
        return scratch if current == real else current

    monkeypatch.setattr(audit, "audit_path", lambda: _where() / "audit.jsonl")
    monkeypatch.setattr(audit, "_head_path", lambda: _where() / "audit.head")
    monkeypatch.setattr(safety, "pause_file", lambda: _where() / safety.PAUSE_FILE)
