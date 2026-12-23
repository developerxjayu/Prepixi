"""Acceptance 5/6/7: rolling compaction 50/40/10 and failure safety."""

from __future__ import annotations

import pytest

from prepixi.config import Config
from prepixi.database.db import Database
from prepixi.services.gemini import GeminiService
from prepixi.services.summarizer import RollingSummarizer

from .conftest import FakeGemini, seed_messages


@pytest.fixture
def summarizer(db: Database, fake_gemini: FakeGemini, tmp_path) -> RollingSummarizer:
    cfg = Config(
        gemini_api_key="k",
        summary_trigger_messages=50,
        summary_batch_messages=40,
        recent_messages_to_keep=10,
        database_path=str(tmp_path / "x.sqlite3"),
    )
    # The summarizer only uses gemini.generate_text; the fake provides it.
    return RollingSummarizer(db, fake_gemini, cfg)  # type: ignore[arg-type]


async def test_first_compaction_summarizes_oldest_40_keeps_10(
    db: Database, summarizer: RollingSummarizer, fake_gemini: FakeGemini
):
    # Acceptance 5: first compaction of a 50-message window.
    await seed_messages(db, user_id=7, count=50)
    fake_gemini.text_replies.append("SUMMARY-1")

    changed = await summarizer.maybe_compact(7)
    assert changed is True

    summary = await db.get_summary(7)
    assert summary is not None
    assert summary.summary_text == "SUMMARY-1"
    assert summary.summarized_count == 40

    # The prompt folded in exactly the OLDEST 40 messages (msg 0..msg 39).
    prompt = fake_gemini.text_prompts[-1]
    assert "msg 0" in prompt and "msg 39" in prompt
    assert "msg 40" not in prompt and "msg 49" not in prompt

    # Newest 10 remain verbatim and un-summarized.
    recent = await db.get_recent_visible_messages(7, 10, summary.covered_upto_id)
    assert [m.text for m in recent] == [f"msg {i}" for i in range(40, 50)]

    # Messages are NEVER deleted (full archive retained).
    assert await db.count_visible_messages(7) == 50


async def test_second_compaction_combines_previous_summary(
    db: Database, summarizer: RollingSummarizer, fake_gemini: FakeGemini
):
    # Acceptance 6: next cycle combines previous summary + next 40, keeps 10.
    await seed_messages(db, user_id=7, count=90)
    fake_gemini.text_replies.append("SUMMARY-1")
    assert await summarizer.maybe_compact(7) is True
    first = await db.get_summary(7)
    assert first.covered_upto_id > 0

    # 40 new messages arrive (90 total -> 40 pending after watermark of 50).
    fake_gemini.text_replies.append("SUMMARY-2")
    assert await summarizer.maybe_compact(7) is True
    second = await db.get_summary(7)
    assert second.summary_text == "SUMMARY-2"
    assert second.summarized_count == 80
    prompt = fake_gemini.text_prompts[-1]
    # Previous summary is source context for the new summary.
    assert "SUMMARY-1" in prompt
    # Exactly one rolling summary per user (row replaced, not appended).
    assert second.covered_upto_id > first.covered_upto_id
    recent = await db.get_recent_visible_messages(7, 10, second.covered_upto_id)
    assert [m.text for m in recent] == [f"msg {i}" for i in range(80, 90)]


async def test_below_trigger_does_nothing(
    db: Database, summarizer: RollingSummarizer, fake_gemini: FakeGemini
):
    await seed_messages(db, user_id=7, count=49)
    assert await summarizer.maybe_compact(7) is False
    assert await db.get_summary(7) is None


async def test_summary_failure_keeps_messages_and_retries(
    db: Database, summarizer: RollingSummarizer, fake_gemini: FakeGemini
):
    # Acceptance 7: summary failure must not delete source messages.
    await seed_messages(db, user_id=7, count=50)

    class FailingGemini:
        async def generate_text(self, system_instruction, prompt):
            raise RuntimeError("gemini exploded")

    cfg = summarizer._config
    failing = RollingSummarizer(db, FailingGemini(), cfg)  # type: ignore[arg-type]
    assert await failing.maybe_compact(7) is False
    assert await db.get_summary(7) is None
    # All 50 source messages retained; retry succeeds later.
    assert await db.count_visible_messages(7) == 50
    fake_gemini.text_replies.append("SUMMARY-LATER")
    assert await summarizer.maybe_compact(7) is True
    assert (await db.get_summary(7)).summary_text == "SUMMARY-LATER"


async def test_context_is_summary_plus_recent_10(
    db: Database, summarizer: RollingSummarizer, fake_gemini: FakeGemini
):
    await seed_messages(db, user_id=7, count=50)
    fake_gemini.text_replies.append("SUMMARY-1")
    await summarizer.maybe_compact(7)
    summary_text, recent = await summarizer.build_context(7)
    assert summary_text == "SUMMARY-1"
    assert [m.text for m in recent] == [f"msg {i}" for i in range(40, 50)]


async def test_user_isolation_in_summaries(
    db: Database, summarizer: RollingSummarizer, fake_gemini: FakeGemini
):
    await seed_messages(db, user_id=1, count=50, prefix="A")
    await seed_messages(db, user_id=2, count=50, prefix="B")
    fake_gemini.text_replies.append("SUMMARY-A")
    assert await summarizer.maybe_compact(1) is True
    prompt = fake_gemini.text_prompts[-1]
    assert "A 0" in prompt and "B 0" not in prompt
    assert await db.get_summary(2) is None