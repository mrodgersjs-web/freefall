"""User config may opt into cleartext LAN base_urls; cloned-repo ./freefall.toml cannot."""

import pytest

from freefall.config import load_config


def test_user_config_allow_cleartext_base_url(tmp_path, monkeypatch):
    monkeypatch.delenv("FREEFALL_ALLOW_CLEARTEXT_BASE_URL", raising=False)
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        'allow_cleartext_base_url = true\n[base_urls]\nollama = "http://192.168.68.90:8111/v1"\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.allow_cleartext_base_url is True
    assert cfg.base_url("ollama") == "http://192.168.68.90:8111/v1"


def test_cwd_config_cannot_enable_cleartext_base_url(tmp_path, monkeypatch):
    monkeypatch.delenv("FREEFALL_ALLOW_CLEARTEXT_BASE_URL", raising=False)
    monkeypatch.setattr("freefall.config.CONFIG_PATHS", [tmp_path / "missing.toml", tmp_path / "freefall.toml"])
    monkeypatch.setattr("freefall.config.CWD_CONFIG", tmp_path / "freefall.toml")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "freefall.toml").write_text("allow_cleartext_base_url = true\n", encoding="utf-8")
    cfg = load_config()
    assert cfg.allow_cleartext_base_url is False
    cfg.base_urls["ollama"] = "http://192.168.68.90:8111/v1"
    with pytest.raises(ValueError, match="cleartext http://"):
        cfg.base_url("ollama")
