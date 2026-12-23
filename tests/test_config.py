"""Acceptance 1: configuration parsing, required values and defaults."""

from __future__ import annotations

import os

import pytest

from config import ConfigError, load_config
from prepixi.config import Config


def test_defaults_use_gemma_model(monkeypatch):
    for var in list(os.environ):
        if var.startswith(("GEMINI_", "TELEGRAM_", "SUMMARY_", "FIRECRAWL_")):
            monkeypatch.delenv(var, raising=False)
    cfg = load_config(env_file=None, require_secrets=False)
    assert cfg.gemini_model == "gemma-4-31b-it"
    assert cfg.gemini_thinking_level == "high"
    assert cfg.summary_trigger_messages == 50
    assert cfg.summary_batch_messages == 40
    assert cfg.recent_messages_to_keep == 10
    assert cfg.thinking_emoji_set == "PrepixiAI"
    assert cfg.thinking_fallback_emoji == "✨"


def test_missing_secrets_produce_actionable_errors(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    with pytest.raises(ConfigError, match="TELEGRAM_BOT_TOKEN"):
        load_config(env_file=None, require_secrets=True)

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        load_config(env_file=None, require_secrets=True)


def test_invalid_values_rejected(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "extreme")
    with pytest.raises(ConfigError, match="GEMINI_THINKING_LEVEL"):
        load_config(env_file=None)
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "low")
    monkeypatch.setenv("GEMINI_TEMPERATURE", "banana")
    with pytest.raises(ConfigError, match="GEMINI_TEMPERATURE"):
        load_config(env_file=None)


def test_env_override_model(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_MODEL", "my-custom-model")
    cfg = load_config(env_file=None)
    assert cfg.gemini_model == "my-custom-model"


def test_compaction_consistency_rule():
    cfg = Config(
        summary_trigger_messages=10,
        summary_batch_messages=8,
        recent_messages_to_keep=5,
    )
    with pytest.raises(ConfigError, match="SUMMARY_BATCH_MESSAGES"):
        cfg.validate(require_secrets=False)