"""Prepixi custom thinking emoji resolution.

The owner supplies an animated emoji pack at
https://t.me/addemoji/PrepixiAI.  At startup we resolve the *first* sticker
in that set (preserving the pack's returned order) via ``getStickerSet`` and
use its ``custom_emoji_id`` — never its ``file_id`` — inside the native
``InputRichBlockThinking`` text.

Preconditions (documented in README):
  * Custom emoji for bots generally require the bot to be permitted by
    Telegram (custom emoji stickers must be approved; bots using custom
    emoji in some contexts may require Telegram Premium for the bot owner).
    If the lookup fails we degrade gracefully.

Fallbacks, in order:
  1. ``THINKING_CUSTOM_EMOJI_ID`` environment override (manual, wins).
  2. First sticker of ``THINKING_EMOJI_SET`` via ``getStickerSet``.
  3. Regular unicode emoji ``THINKING_FALLBACK_EMOJI`` in a normal thinking
     block.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from .raw_api import RawTelegramClient
from ..utils.errors import TelegramAPIError

logger = logging.getLogger(__name__)

_CACHE_TTL_SECONDS = 6 * 60 * 60


@dataclass(frozen=True)
class ThinkingEmoji:
    """Resolved emoji representation for the native thinking block."""

    custom_emoji_id: str | None  # None -> use fallback unicode emoji
    fallback_emoji: str = "✨"

    def is_custom(self) -> bool:
        return bool(self.custom_emoji_id)


class ThinkingEmojiResolver:
    """Resolves and caches the thinking-block custom emoji id."""

    def __init__(
        self,
        client: RawTelegramClient,
        emoji_set: str = "PrepixiAI",
        manual_override: str = "",
        fallback_emoji: str = "✨",
    ) -> None:
        self._client = client
        self._emoji_set = emoji_set
        self._manual_override = manual_override.strip()
        self._fallback_emoji = fallback_emoji or "✨"
        self._cached: ThinkingEmoji | None = None
        self._cached_at: float = 0.0

    async def resolve(self, *, force_refresh: bool = False) -> ThinkingEmoji:
        """Return the resolved emoji, using the cache when fresh."""
        if self._manual_override:
            return ThinkingEmoji(
                custom_emoji_id=self._manual_override,
                fallback_emoji=self._fallback_emoji,
            )
        now = time.time()
        if (
            not force_refresh
            and self._cached is not None
            and now - self._cached_at < _CACHE_TTL_SECONDS
        ):
            return self._cached

        resolved = await self._resolve_from_sticker_set()
        self._cached = resolved
        self._cached_at = now
        return resolved

    async def _resolve_from_sticker_set(self) -> ThinkingEmoji:
        fallback = ThinkingEmoji(
            custom_emoji_id=None, fallback_emoji=self._fallback_emoji
        )
        if not self._emoji_set:
            return fallback
        try:
            sticker_set = await self._client.get_sticker_set(self._emoji_set)
        except TelegramAPIError as exc:  # noqa: BLE001 — never crash the bot
            logger.warning(
                "Could not fetch sticker set %r (%s); using fallback emoji %s",
                self._emoji_set,
                exc,
                self._fallback_emoji,
            )
            return fallback

        stickers = sticker_set.get("stickers") or []
        if not stickers:
            logger.warning(
                "Sticker set %r returned no stickers; using fallback emoji",
                self._emoji_set,
            )
            return fallback
        first = stickers[0]  # preserve pack order; inspect first sticker only
        custom_emoji_id = str(first.get("custom_emoji_id") or "").strip()
        if not custom_emoji_id:
            logger.warning(
                "First sticker of %r has no custom_emoji_id "
                "(animated=%s, video=%s); using fallback emoji",
                self._emoji_set,
                first.get("is_animated"),
                first.get("is_video"),
            )
            return fallback
        logger.info(
            "Resolved thinking custom emoji from sticker set %r (animated=%s)",
            self._emoji_set,
            first.get("is_animated"),
        )
        return ThinkingEmoji(
            custom_emoji_id=custom_emoji_id, fallback_emoji=self._fallback_emoji
        )


class UnsupportedStickerSet(Exception):
    """The sticker set name is invalid or the set does not exist."""


def build_thinking_text(emoji: ThinkingEmoji, status: str = "Thinking…") -> dict:
    """Build the ``RichText`` payload for ``InputRichBlockThinking.text``.

    Rich message markdown uses ``![alt](tg://emoji?id=<custom_emoji_id>)``
    for custom emoji.  Without a custom emoji we fall back to the unicode
    emoji prefix.
    """
    status = status or "Thinking…"
    if emoji.is_custom():
        return {"markdown": f"![{emoji.fallback_emoji}](tg://emoji?id={emoji.custom_emoji_id})"}
    return {"markdown": f"{emoji.fallback_emoji} {status}"}