"""Public defaults must work without publishing a user's local settings."""
from pathlib import Path

import config


def test_fresh_checkout_uses_safe_example(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.yaml")
    monkeypatch.setattr(config, "_cache", None)
    cfg = config.load_config()
    assert cfg["owner_telegram_id"] == 0
    assert cfg["fileserver"]["public_url"] == ""
    assert cfg["filememory"]["enabled"] is False
    assert cfg["filememory"]["roots"] == []
    assert cfg["memory"]["share_with_cloud"] is False
    assert cfg["voice"]["wakeword"] == "hey_jarvis"
    assert not config.CONFIG_PATH.exists()


def test_local_configuration_overrides_example(monkeypatch, tmp_path):
    local = tmp_path / "config.yaml"
    local.write_text("owner_telegram_id: 123456789\n", encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_PATH", local)
    monkeypatch.setattr(config, "EXAMPLE_CONFIG_PATH", Path("missing-example.yaml"))
    monkeypatch.setattr(config, "_cache", None)
    assert config.owner_id() == 123456789
