"""Acceptance 2/3/4/16: /start behavior, command policy, user isolation, stop."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from prepixi.bot.orchestrator import Orchestrator
from prepixi.bot.queue import ActiveGeneration, ActiveGenerations, UserQueue
from prepixi.bot.updates import IncomingMessage, StopGenerationEvent, parse_update
from prepixi.config import Config
from prepixi.database.db import Database
from prepixi.services.attachments import AttachmentProcessor
from prepixi.services.gemini import GeminiService
from prepixi.services.memory import PermanentMemory
from prepixi.services.summarizer import RollingSummarizer
from prepixi.telegram.streaming import ResponseStream
from prepixi.telegram.thinking_emoji import ThinkingEmoji

from .conftest import FakeGemini, FakeTelegram


@pytest.fixture
def orchestrator(db: Database, fake_telegram: FakeTelegram, fake_gemini: FakeGemini,
                 tmp_path: Path) -> Orchestrator:
    cfg = Config(
        gemini_api_key="k",
        telegram_bot_token="123:T",
        database_path=str(tmp_path / "data" / "db.sqlite3"),
        draft_update_interval_ms=100,
    )
    gemini = GeminiService(cfg)
    gemini.build_contents = fake_gemini.build_contents  # type: ignore[method-assign]
    gemini.stream_turn = fake_gemini.stream_turn  # type: ignore[method-assign]
    gemini.generate_text = fake_gemini.generate_text  # type: ignore[method-assign]
    return Orchestrator(
        db=db,
        gemini=gemini,  # type: ignore[arg-type]
        summarizer=RollingSummarizer(db, gemini, cfg),  # type: ignore[arg-type]
        memory=PermanentMemory(db, gemini),  # type: ignore[arg-type]
        attachments=AttachmentProcessor(fake_telegram, cfg),  # type: ignore[arg-type]
        telegram=fake_telegram,  # type: ignore[arg-type]
        queue=UserQueue(),
        active=ActiveGenerations(),
        config=cfg,
        thinking_emoji=ThinkingEmoji(None, "✨"),
    )


def make_message(user_id: int, text: str, chat_id: int | None = None,
                 update_id: int = 1) -> IncomingMessage:
    return IncomingMessage(
        update_id=update_id,
        user_id=user_id,
        chat_id=chat_id if chat_id is not None else user_id,
        message_id=update_id + 100,
        text=text,
    )


async def test_start_produces_ai_greeting_from_hidden_seed(
    orchestrator: Orchestrator, db: Database, fake_gemini: FakeGemini,
    fake_telegram: FakeTelegram,
):
    # Acceptance 2: hidden "Hello" seed goes through the normal pipeline;
    # the AI greeting is delivered; the seed is never shown as a user message.
    fake_gemini.reply = "Welcome to Prepixi! How can I help?"
    await db.upsert_user(1, 1)
    await orchestrator.handle_update(make_message(1, "/start", update_id=10))

    turn = fake_gemini.turn_calls[-1]
    assert turn["contents"]["current_text"] == "Hello"
    # The assistant greeting is persisted.
    msgs = await db.get_recent_visible_messages(1, 10)
    assert any(m.role == "assistant" and "Prepixi" in m.text for m in msgs)
    # The seed was NOT stored as a visible user message.
    assert not any(m.role == "user" and m.text == "Hello" for m in msgs)
    # A final rich message was sent (persisted answer), not the raw seed.
    finals = fake_telegram.calls_to("send_rich_message")
    assert finals and "Welcome to Prepixi" in finals[-1].args[1]["markdown"]
    assert not any("/start" in str(c.args) for c in finals)


async def test_start_preserves_existing_history(
    orchestrator: Orchestrator, db: Database, fake_gemini: FakeGemini
):
    await db.upsert_user(1, 1)
    await db.add_message(1, "user", "my favorite color is teal")
    await db.add_message(1, "assistant", "Noted — teal!")
    await orchestrator.handle_update(make_message(1, "/start", update_id=11))
    # History intact (not cleared), and included in the new turn's context.
    msgs = await db.get_recent_visible_messages(1, 10)
    assert any(m.text == "my favorite color is teal" for m in msgs)
    turn = fake_gemini.turn_calls[-1]
    history_texts = [m.text for m in turn["contents"]["history"]]
    assert "my favorite color is teal" in history_texts


async def test_duplicate_update_answered_once(
    orchestrator: Orchestrator, db: Database, fake_gemini: FakeGemini
):
    await db.upsert_user(1, 1)
    msg = make_message(1, "hello", update_id=42)
    await orchestrator.handle_update(msg)
    await orchestrator.handle_update(msg)  # redelivery
    assert len(fake_gemini.turn_calls) == 1


async def test_group_messages_ignored(
    orchestrator: Orchestrator, db: Database, fake_gemini: FakeGemini
):
    group_msg = IncomingMessage(
        update_id=5, user_id=1, chat_id=-100, message_id=6, text="hi in group",
        is_private=False,
    )
    await orchestrator.handle_update(group_msg)
    assert fake_gemini.turn_calls == []


async def test_only_start_command_registered_and_others_explained(
    orchestrator: Orchestrator, db: Database, fake_gemini: FakeGemini,
    fake_telegram: FakeTelegram,
):
    # Acceptance 3 (part 1): the sole registered command.
    import main as main_module

    commands = [c["command"] for c in main_module.BOT_COMMANDS]
    assert commands == ["start"]

    # A user typing another command gets an explanation, no model call.
    await db.upsert_user(1, 1)
    await orchestrator.handle_update(make_message(1, "/help", update_id=7))
    assert fake_gemini.turn_calls == []
    notes = fake_telegram.calls_to("send_message")
    assert notes and "/start" in notes[0].args[1]


async def test_user_isolation_end_to_end(
    orchestrator: Orchestrator, db: Database, fake_gemini: FakeGemini
):
    # Acceptance 4: separate messages/summaries/memories/state per user.
    fake_gemini.reply = "Answer for you."
    await db.upsert_user(1, 1, first_name="Alice")
    await db.upsert_user(2, 2, first_name="Bob")
    await db.upsert_memory(1, "name", "preferred_name", "Alice-memory")
    await db.upsert_memory(2, "name", "preferred_name", "Bob-memory")

    await orchestrator.handle_update(make_message(1, "Alice says hi", update_id=20))
    await orchestrator.handle_update(make_message(2, "Bob says hi", update_id=21))

    turn_a = fake_gemini.turn_calls[0]
    turn_b = fake_gemini.turn_calls[1]
    # System instructions carry only their own user's memory.
    assert "Alice-memory" in turn_a["system_instruction"]
    assert "Bob-memory" not in turn_a["system_instruction"]
    assert "Bob-memory" in turn_b["system_instruction"]
    assert "Alice-memory" not in turn_b["system_instruction"]
    # Message history is scoped.
    hist_a = [m.text for m in turn_a["contents"]["history"]]
    hist_b = [m.text for m in turn_b["contents"]["history"]]
    assert "Bob says hi" not in hist_a
    assert "Alice says hi" not in hist_b
    # Stored messages are scoped per owner.
    assert all(m.user_id == 1 for m in await db.get_messages_since(1, 0))
    assert all(m.user_id == 2 for m in await db.get_messages_since(2, 0))


async def test_stop_cancels_only_correct_user(
    orchestrator: Orchestrator, db: Database, fake_telegram: FakeTelegram
):
    # Acceptance 16: stopped_message_generation cancels only that user's task.
    await db.upsert_user(1, 1)
    await db.upsert_user(2, 2)

    stream_a = ResponseStream(fake_telegram, 1, draft_interval_ms=100)  # type: ignore[arg-type]
    stream_b = ResponseStream(fake_telegram, 2, draft_interval_ms=100)  # type: ignore[arg-type]
    active = orchestrator._active
    gen_a = ActiveGeneration(user_id=1, chat_id=1, draft_id=stream_a.draft_id, stream=stream_a)
    gen_b = ActiveGeneration(user_id=2, chat_id=2, draft_id=stream_b.draft_id, stream=stream_b)
    active.register(gen_a)
    active.register(gen_b)

    stop = StopGenerationEvent(update_id=99, chat_id=1, draft_id=stream_a.draft_id)
    await orchestrator.handle_update(stop)

    assert stream_a.stopped is True
    assert stream_b.stopped is False  # other user unaffected


async def test_parse_update_shapes():
    msg_update = {
        "update_id": 1,
        "message": {
            "message_id": 5,
            "chat": {"id": 77, "type": "private"},
            "from": {"id": 77, "username": "u", "language_code": "en"},
            "text": "/start",
        },
    }
    parsed = parse_update(msg_update)
    assert isinstance(parsed, IncomingMessage)
    assert parsed.user_id == 77 and parsed.is_private and parsed.text == "/start"

    stop_update = {
        "update_id": 2,
        "stopped_message_generation": {"chat": {"id": 77}, "draft_id": 555},
    }
    parsed2 = parse_update(stop_update)
    assert isinstance(parsed2, StopGenerationEvent)
    assert parsed2.draft_id == 555 and parsed2.chat_id == 77

    # Malformed updates never crash.
    assert parse_update({}) is None
    assert parse_update({"message": {"chat": {}}}) is None
    assert parse_update(None) is None  # type: ignore[arg-type]
    assert parse_update({"stopped_message_generation": {"chat": {}}}) is None


async def test_gemini_error_sends_friendly_message(
    orchestrator: Orchestrator, db: Database, fake_telegram: FakeTelegram
):
    from prepixi.utils.errors import GeminiError

    async def boom(**kwargs):
        raise GeminiError("Gemini API quota/rate limit reached. Try again.")

    orchestrator._gemini.stream_turn = boom  # type: ignore[method-assign]
    await db.upsert_user(1, 1)
    await orchestrator.handle_update(make_message(1, "hi", update_id=30))
    sent = fake_telegram.calls_to("send_message")
    assert sent and "quota" in sent[0].args[1].lower()