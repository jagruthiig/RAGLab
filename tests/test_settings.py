"""Tests for environment-backed runtime settings."""

import pytest

from raglab.settings import RuntimeSettings


def test_settings_read_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("RAGLAB_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RAGLAB_EXPERIMENT_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("RAGLAB_TRACE_DIR", str(tmp_path / "traces"))
    monkeypatch.setenv("RAGLAB_CHUNK_SIZE", "800")
    monkeypatch.setenv("RAGLAB_CHUNK_OVERLAP", "80")
    settings = RuntimeSettings.from_env()
    assert settings.upload_dir == tmp_path / "uploads"
    assert settings.experiment_dir == tmp_path / "runs"
    assert settings.trace_dir == tmp_path / "traces"
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 80


def test_settings_reject_invalid_chunk_configuration(monkeypatch):
    monkeypatch.setenv("RAGLAB_CHUNK_SIZE", "100")
    monkeypatch.setenv("RAGLAB_CHUNK_OVERLAP", "100")
    with pytest.raises(ValueError, match="chunk_overlap"):
        RuntimeSettings.from_env()


def test_settings_reject_non_integer_chunk_size(monkeypatch):
    monkeypatch.setenv("RAGLAB_CHUNK_SIZE", "large")
    with pytest.raises(ValueError, match="integer"):
        RuntimeSettings.from_env()
