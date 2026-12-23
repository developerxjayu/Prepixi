"""Acceptance 17: PrepixiAI first-sticker custom_emoji_id lookup + fallback."""

from __future__ import annotations

import pytest

from prepixi.telegram.thinking_emoji import (
    ThinkingEmojiResolver,
    build_thinking_text,
)
from prepixi.utils.errors import TelegramAPIError

from .conftest import FakeTelegram

PACK = {
    "name": "PrepixiAI",
    "stickers": [
        # First sticker (pack order preserved) — must be used.
        {"custom_emoji_id": "5368324170671202286", "is_animated": True,
         "is_video": False, "file_id": "FILE_ID_MUST_NOT_BE_USED"},
        {"custom_emoji_id": "999", "is_animated": True, "is_video": False},
    ],
}


async def test_first_sticker_custom_emoji_id_is_used():
    tg = FakeTelegram()
    tg.sticker_set = PACK
    resolver = ThinkingEmojiResolver(tg, "PrepixiAI")  # type: ignore[arg-type]
    emoji = await resolver.resolve()
    assert emoji.is_custom()
    assert emoji.custom_emoji_id == "5368324170671202286"
    calls = tg.calls_to("get_sticker_set")
    assert calls and calls[0].args == ("PrepixiAI",)
    text = build_thinking_text(emoji)
    assert "tg://emoji?id=5368324170671202286" in text["markdown"]
    assert "FILE_ID_MUST_NOT_BE_USED" not in text["markdown"]


async def test_manual_override_wins_and_skips_lookup():
    tg = FakeTelegram()
    tg.sticker_set = PACK
    resolver = ThinkingEmojiResolver(tg, "PrepixiAI", manual_override="777")  # type: ignore[arg-type]
    emoji = await resolver.resolve()
    assert emoji.custom_emoji_id == "777"
    assert not tg.calls_to("get_sticker_set")


async def test_lookup_failure_falls_back_to_unicode_emoji():
    tg = FakeTelegram()
    tg.sticker_set_error = TelegramAPIError("sticker set not found", 400)
    resolver = ThinkingEmojiResolver(tg, "PrepixiAI", fallback_emoji="✨")  # type: ignore[arg-type]
    emoji = await resolver.resolve()
    assert not emoji.is_custom()
    text = build_thinking_text(emoji, "Thinking…")
    assert text["markdown"].startswith("✨")


async def test_first_sticker_without_custom_emoji_falls_back():
    tg = FakeTelegram()
    tg.sticker_set = {"stickers": [{"custom_emoji_id": "", "file_id": "X"},
                                   {"custom_emoji_id": "123"}]}
    resolver = ThinkingEmojiResolver(tg, "PrepixiAI")  # type: ignore[arg-type]
    emoji = await resolver.resolve()
    # First sticker unsuitable -> fallback (we never silently pick another).
    assert not emoji.is_custom()


async def test_cache_is_reused():
    tg = FakeTelegram()
    tg.sticker_set = PACK
    resolver = ThinkingEmojiResolver(tg, "PrepixiAI")  # type: ignore[arg-type]
    await resolver.resolve()
    await resolver.resolve()
    assert len(tg.calls_to("get_sticker_set")) == 1