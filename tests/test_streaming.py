"""Acceptance 11/15/21: draft streaming order, stable draft id, fallbacks."""

from __future__ import annotations

import asyncio

import pytest

from prepixi.telegram.streaming import ResponseStream, StreamMode
from prepixi.telegram.thinking_emoji import ThinkingEmoji

from .conftest import FakeTelegram


def make_stream(telegram: FakeTelegram, *, thinking: ThinkingEmoji | None = None,
                interval_ms: int = 100) -> ResponseStream:
    return ResponseStream(
        telegram, 12345,
        thinking_emoji=thinking or ThinkingEmoji(None, "✨"),
        draft_interval_ms=interval_ms,
    )


async def test_stable_draft_id_and_thinking_block_then_final_message():
    # Acceptance 15: one stable draft id per response; native thinking
    # block while appropriate; final sendRichMessage persists the answer.
    tg = FakeTelegram()
    stream = make_stream(tg, thinking=ThinkingEmoji("5368324170671202", "✨"))
    await stream.start()

    thinking_calls = tg.calls_to("send_rich_message_draft")
    assert len(thinking_calls) == 1
    draft_ids = {c.args[1] for c in thinking_calls}
    assert len(draft_ids) == 1 and draft_ids != {0}
    blocks = thinking_calls[0].args[2]["blocks"]
    assert blocks[0]["type"] == "thinking"
    assert "tg://emoji?id=5368324170671202" in blocks[0]["text"]["markdown"]
    assert thinking_calls[0].kwargs.get("can_stop") is True

    # Stream text chunks in order; same draft id reused for updates.
    for word in ["Hello", " ", "world", "!"]:
        stream.add_text(word)
    await stream._flush()
    text_calls = [c for c in tg.calls_to("send_rich_message_draft")
                  if "markdown" in c.args[2]]
    assert text_calls, "expected a text draft flush"
    assert {c.args[1] for c in text_calls} == draft_ids
    joined = "".join(c.args[2]["markdown"] for c in text_calls)
    assert joined.startswith("Hello world!") or "Hello" in joined

    sent = await stream.finalize("Hello world! Final answer.")
    assert sent is not None and sent["message_id"]
    final_calls = tg.calls_to("send_rich_message")
    assert len(final_calls) == 1
    assert "Final answer." in final_calls[0].args[1]["markdown"]


async def test_chunks_reach_drafts_in_order():
    # Acceptance 11: streamed chunks arrive in order.
    tg = FakeTelegram()
    stream = make_stream(tg, interval_ms=10)
    await stream.start()
    words = [f"w{i}" for i in range(20)]
    for w in words:
        stream.add_text(w + " ")
    await stream._flush()
    drafts = [c for c in tg.calls_to("send_rich_message_draft") if "markdown" in c.args[2]]
    text = "".join(c.args[2]["markdown"] for c in drafts)
    positions = [text.index(w) for w in words]
    assert positions == sorted(positions)


async def test_fallback_to_plain_drafts_when_rich_unsupported():
    tg = FakeTelegram()
    tg.unsupported_methods = {"sendRichMessageDraft", "sendRichMessage"}
    stream = make_stream(tg)
    await stream.start()
    assert stream._mode is StreamMode.PLAIN_DRAFT
    stream.add_text("partial ")
    await stream._flush()
    assert tg.calls_to("send_message_draft"), "plain drafts should be used"
    sent = await stream.finalize("Full answer here.")
    assert sent is not None
    assert tg.calls_to("send_message"), "final answer persisted via sendMessage"


async def test_fallback_to_send_message_when_all_drafts_fail():
    tg = FakeTelegram()
    tg.unsupported_methods = {"sendRichMessageDraft", "sendMessageDraft", "sendRichMessage"}
    stream = make_stream(tg)
    await stream.start()
    stream.add_text("text ")
    await stream._flush()
    assert stream._mode is StreamMode.NO_DRAFTS
    sent = await stream.finalize("The complete answer.")
    assert sent is not None
    assert any("The complete answer." in c.args[1] for c in tg.calls_to("send_message"))


async def test_stop_aborts_finalize_and_keeps_partial_ux():
    tg = FakeTelegram()
    stream = make_stream(tg)
    await stream.start()
    stream.request_stop()
    stream.add_text("ignored")
    sent = await stream.finalize("should not be sent")
    assert sent is None
    assert not tg.calls_to("send_rich_message")


async def test_long_answer_split_safely():
    tg = FakeTelegram()
    stream = make_stream(tg)
    await stream.start()
    long_text = "sentence. " * 2000  # ~20k chars
    sent = await stream.finalize(long_text)
    assert sent is not None
    finals = tg.calls_to("send_rich_message")
    assert len(finals) >= 1
    for c in finals:
        assert len(c.args[1]["markdown"]) <= 32768


async def test_thinking_status_updates():
    tg = FakeTelegram()
    stream = make_stream(tg, thinking=ThinkingEmoji(None, "✨"))
    await stream.start()
    await stream.set_status("Searching the web…")
    # Status is UI-only; must never crash and stays in thinking mode.
    assert stream._thinking_status == "Searching the web…"