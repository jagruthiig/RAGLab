"""Tests for environment-backed runtime settings."""

import pytest

from raglab.settings import RuntimeSettings


def test_settings_read_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("RAGLAB_UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("RAGLAB_EXPERIMENT_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("RAGLAB_TRACE_DIR", str(tmp_path / "traces"))
    monkeypatch.setenv("RAGLAB_CHUNK_SIZE", "800")
    monkeypatch.setenv("RAGLAB_CHUNK_OVERLAP", "80")
    monkeypatch.setenv("RAGLAB_RETRIEVAL_STRATEGY", "bm25")
    monkeypatch.setenv("RAGLAB_TOP_K", "7")
    monkeypatch.setenv("RAGLAB_ENABLE_DEFAULT_PIPELINE", "true")
    settings = RuntimeSettings.from_env()
    assert settings.upload_dir == tmp_path / "uploads"
    assert settings.experiment_dir == tmp_path / "runs"
    assert settings.trace_dir == tmp_path / "traces"
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 80
    assert settings.retrieval_strategy == "bm25"
    assert settings.top_k == 7
    assert settings.enable_default_pipeline is True


def test_settings_reject_invalid_chunk_configuration(monkeypatch):
    monkeypatch.setenv("RAGLAB_CHUNK_SIZE", "100")
    monkeypatch.setenv("RAGLAB_CHUNK_OVERLAP", "100")
    with pytest.raises(ValueError, match="chunk_overlap"):
        RuntimeSettings.from_env()


def test_settings_reject_non_integer_chunk_size(monkeypatch):
    monkeypatch.setenv("RAGLAB_CHUNK_SIZE", "large")
    with pytest.raises(ValueError, match="integer"):
        RuntimeSettings.from_env()


def test_settings_reject_unsupported_default_retrieval_strategy(monkeypatch):
    monkeypatch.setenv("RAGLAB_RETRIEVAL_STRATEGY", "dense")
    with pytest.raises(ValueError, match="only bm25"):
        RuntimeSettings.from_env()


def test_settings_reject_missing_required_api_key(monkeypatch):
    monkeypatch.setenv("RAGLAB_REQUIRE_API_KEY", "true")
    monkeypatch.delenv("RAGLAB_API_KEY", raising=False)
    with pytest.raises(ValueError, match="RAGLAB_API_KEY is required"):
        RuntimeSettings.from_env()


def test_settings_accept_openai_provider(monkeypatch):
    monkeypatch.setenv("RAGLAB_GENERATOR", "openai")
    monkeypatch.setenv("RAGLAB_OPENAI_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    settings = RuntimeSettings.from_env()
    assert settings.generator_provider == "openai"
    assert settings.openai_model == "gpt-4o-mini"
    assert "test-openai-key" not in repr(settings)


def test_settings_reject_openai_provider_without_provider_key(monkeypatch):
    monkeypatch.setenv("RAGLAB_GENERATOR", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY is required"):
        RuntimeSettings.from_env()
