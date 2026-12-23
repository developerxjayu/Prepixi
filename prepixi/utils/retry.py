"""Bounded exponential backoff with cancellation support.

Used for transient Telegram / Gemini / Firecrawl failures.  Honors
``retry_after`` hints from Telegram rate-limit responses when present.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


class RetryExhausted(Exception):
    """All retries failed."""

    def __init__(self, attempts: int, last_error: BaseException) -> None:
        super().__init__(f"Gave up after {attempts} attempts: {last_error}")
        self.attempts = attempts
        self.last_error = last_error


async def retry_async(
    func: Callable[[], Awaitable[T]],
    *,
    attempts: int = 4,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    retry_after_provider: Callable[[BaseException], float | None] | None = None,
    description: str = "operation",
) -> T:
    """Run ``func`` with bounded exponential backoff.

    Args:
        func: Zero-argument async callable.
        attempts: Maximum number of tries (including the first).
        base_delay: Initial backoff delay in seconds.
        max_delay: Upper bound for any single delay.
        retry_on: Exception types considered transient.
        retry_after_provider: Optional hook returning a server-requested
            delay (e.g. Telegram ``retry_after``) that overrides backoff.
        description: Label used in warning logs.

    Raises:
        RetryExhausted: When every attempt failed with a retryable error.
        The original exception: When the error is not in ``retry_on`` or
        no attempts remain configured.
    """
    if attempts < 1:
        attempts = 1
    last_error: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await func()
        except asyncio.CancelledError:
            raise
        except retry_on as exc:  # noqa: PERF203
            last_error = exc
            if attempt == attempts:
                break
            delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
            delay *= 0.5 + random.random()  # jitter
            if retry_after_provider is not None:
                hinted = retry_after_provider(exc)
                if hinted is not None:
                    delay = max(delay, min(float(hinted), max_delay))
            logger.warning(
                "%s failed (attempt %d/%d), retrying in %.1fs: %s",
                description,
                attempt,
                attempts,
                delay,
                exc,
            )
            await asyncio.sleep(delay)
    assert last_error is not None
    raise RetryExhausted(attempts, last_error) from last_error