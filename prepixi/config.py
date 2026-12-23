"""Prepixi configuration.

Loads settings from environment variables (with optional ``.env`` support via
python-dotenv) and validates them at startup.  Secret values are never
printed; validation errors name the offending variable and what to do.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional, keeps tests importable without dotenv installed
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_a, **_k) -> bool:  # type: ignore[misc]
        return False


class ConfigError(RuntimeError):
    """Raised when configuration is missing or invalid."""


def _get(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None else value.strip()


def _get_int(name: str, default: int) -> int:
    raw = _get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _get_float(name: str, default: float) -> float:
    raw = _get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Config:
    """Immutable runtime configuration for Prepixi."""

    telegram_bot_token: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemma-4-31b-it"
    gemini_thinking_level: str = "high"
    gemini_temperature: float = 0.7
    gemini_max_output_tokens: int = 8192
    gemini_request_timeout: float = 120.0
    gemini_max_tool_rounds: int = 5

    firecrawl_api_key: str = ""
    firecrawl_search_limit: int = 5

    database_path: str = "data/prepixi.sqlite3"

    telegram_mode: str = "polling"
    draft_update_interval_ms: int = 350

    thinking_emoji_set: str = "PrepixiAI"
    thinking_custom_emoji_id: str = ""
    thinking_fallback_emoji: str = "✨"

    summary_trigger_messages: int = 50
    summary_batch_messages: int = 40
    recent_messages_to_keep: int = 10

    max_upload_mb: int = 20
    max_pdf_pages: int = 20
    max_image_pixels: int = 4096

    log_level: str = "INFO"

    extras: dict = field(default_factory=dict)

    # -- convenience -----------------------------------------------------
    @property
    def firecrawl_enabled(self) -> bool:
        return bool(self.firecrawl_api_key)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def validate(self, require_secrets: bool = True) -> None:
        """Raise :class:`ConfigError` with an actionable message when invalid."""
        if require_secrets:
            if not self.telegram_bot_token:
                raise ConfigError(
                    "TELEGRAM_BOT_TOKEN is not set. Create a bot with @BotFather "
                    "on Telegram and copy the token into your .env file."
                )
            if not self.gemini_api_key:
                raise ConfigError(
                    "GEMINI_API_KEY is not set. Get a key from "
                    "https://aistudio.google.com/api-keys and put it in .env."
                )
        if self.gemini_thinking_level not in {"low", "medium", "high"}:
            raise ConfigError(
                "GEMINI_THINKING_LEVEL must be one of: low, medium, high "
                f"(got {self.gemini_thinking_level!r})."
            )
        if not (0.0 <= self.gemini_temperature <= 2.0):
            raise ConfigError("GEMINI_TEMPERATURE must be between 0.0 and 2.0.")
        if self.gemini_max_output_tokens < 256:
            raise ConfigError("GEMINI_MAX_OUTPUT_TOKENS must be at least 256.")
        if self.gemini_request_timeout <= 0:
            raise ConfigError("GEMINI_REQUEST_TIMEOUT must be positive.")
        if self.gemini_max_tool_rounds < 1:
            raise ConfigError("GEMINI_MAX_TOOL_ROUNDS must be at least 1.")
        if self.telegram_mode not in {"polling"}:
            raise ConfigError(
                "TELEGRAM_MODE currently supports 'polling' only "
                f"(got {self.telegram_mode!r})."
            )
        if self.draft_update_interval_ms < 100:
            raise ConfigError("TELEGRAM_DRAFT_UPDATE_INTERVAL_MS must be >= 100.")
        if (
            self.summary_batch_messages + self.recent_messages_to_keep
            > self.summary_trigger_messages
        ):
            raise ConfigError(
                "SUMMARY_BATCH_MESSAGES + RECENT_MESSAGES_TO_KEEP must not "
                "exceed SUMMARY_TRIGGER_MESSAGES."
            )
        if self.recent_messages_to_keep < 1:
            raise ConfigError("RECENT_MESSAGES_TO_KEEP must be at least 1.")
        if self.max_upload_mb < 1 or self.max_pdf_pages < 1:
            raise ConfigError("MAX_UPLOAD_MB and MAX_PDF_PAGES must be >= 1.")


def load_config(env_file: str | None = ".env", require_secrets: bool = True) -> Config:
    """Load configuration from ``.env`` (if present) and the environment."""
    if env_file:
        load_dotenv(env_file, override=False)

    cfg = Config(
        telegram_bot_token=_get("TELEGRAM_BOT_TOKEN"),
        gemini_api_key=_get("GEMINI_API_KEY"),
        gemini_model=_get("GEMINI_MODEL", "gemma-4-31b-it") or "gemma-4-31b-it",
        gemini_thinking_level=_get("GEMINI_THINKING_LEVEL", "high"),
        gemini_temperature=_get_float("GEMINI_TEMPERATURE", 0.7),
        gemini_max_output_tokens=_get_int("GEMINI_MAX_OUTPUT_TOKENS", 8192),
        gemini_request_timeout=_get_float("GEMINI_REQUEST_TIMEOUT", 120.0),
        gemini_max_tool_rounds=_get_int("GEMINI_MAX_TOOL_ROUNDS", 5),
        firecrawl_api_key=_get("FIRECRAWL_API_KEY"),
        firecrawl_search_limit=_get_int("FIRECRAWL_SEARCH_LIMIT", 5),
        database_path=_get("DATABASE_PATH", "data/prepixi.sqlite3"),
        telegram_mode=_get("TELEGRAM_MODE", "polling"),
        draft_update_interval_ms=_get_int("TELEGRAM_DRAFT_UPDATE_INTERVAL_MS", 350),
        thinking_emoji_set=_get("THINKING_EMOJI_SET", "PrepixiAI"),
        thinking_custom_emoji_id=_get("THINKING_CUSTOM_EMOJI_ID"),
        thinking_fallback_emoji=_get("THINKING_FALLBACK_EMOJI", "✨"),
        summary_trigger_messages=_get_int("SUMMARY_TRIGGER_MESSAGES", 50),
        summary_batch_messages=_get_int("SUMMARY_BATCH_MESSAGES", 40),
        recent_messages_to_keep=_get_int("RECENT_MESSAGES_TO_KEEP", 10),
        max_upload_mb=_get_int("MAX_UPLOAD_MB", 20),
        max_pdf_pages=_get_int("MAX_PDF_PAGES", 20),
        max_image_pixels=_get_int("MAX_IMAGE_PIXELS", 4096),
        log_level=_get("LOG_LEVEL", "INFO"),
    )
    cfg.validate(require_secrets=require_secrets)
    return cfg