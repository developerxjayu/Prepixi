"""Shared exception types for Prepixi."""

from __future__ import annotations


class PrepixiError(Exception):
    """Base class for all Prepixi errors."""


class TelegramAPIError(PrepixiError):
    """A Telegram Bot API call failed.

    Attributes:
        error_code: Telegram's numeric error code (e.g. 429).
        retry_after: Seconds Telegram asked us to wait, if provided.
        description: Human-readable Telegram description (safe to log).
    """

    def __init__(
        self,
        description: str,
        error_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(description)
        self.description = description
        self.error_code = error_code
        self.retry_after = retry_after


class TransientTelegramError(TelegramAPIError):
    """A retryable Telegram failure (429 rate limit or 5xx server error)."""


class UnsupportedMethodError(TelegramAPIError):
    """The running Telegram Bot API version does not support a method.

    Used to trigger graceful fallbacks (rich drafts -> plain drafts ->
    regular messages) without crashing the bot.
    """

    def __init__(self, method: str) -> None:
        super().__init__(f"Method {method!r} is not supported by this Bot API version")
        self.method = method


class GeminiError(PrepixiError):
    """A Gemini API call failed in a way we could not recover from."""


class ToolExecutionError(PrepixiError):
    """A model-requested tool call could not be executed."""