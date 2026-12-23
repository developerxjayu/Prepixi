"""Shared pytest fixtures and API fakes for Prepixi tests."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from prepixi.config import Config
from prepixi.database.db import Database
from prepixi.telegram.streaming import ResponseStream
from prepixi.tools.registry import RequestContext


@dataclass
class Call:
    method: str
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)


class FakeTelegram:
    """Records every Bot API call; returns canned results."""

    def __init__(self) -> None:
        self.calls: list[Call] = []
        self.rich_draft_results: list[dict] = []
        self.sent_messages: list[str] = []
        self.sticker_set: dict[str, Any] | None = None
        self.sticker_set_error: Exception | None = None
        self.fail_methods: set[str] = set()
        self.unsupported_methods: set[str] = None  # type: ignore[assignment]
        self.rich_unsupported: bool = False

    def _check(self, method: str) -> None:
        if self.unsupported_methods and method in self.unsupported_methods:
            from prepixi.utils.errors import UnsupportedMethodError

            raise UnsupportedMethodError(method)
        if method in self.fail_methods:
            from prepixi.utils.errors import TelegramAPIError

            raise TelegramAPIError(f"{method} failed", error_code=500)

    async def get_me(self):
        self.calls.append(Call("get_me"))
        return {"id": 42, "username": "prepixi_bot", "first_name": "Prepixi"}

    async def set_my_settings(self, **kwargs):
        self.calls.append(Call("set_my_settings", kwargs=kwargs))
        self._check("setMySettings")
        return True

    async def disable_private_chat_topics(self):
        self.calls.append(Call("disable_private_chat_topics"))
        return await self.set_my_settings(
            has_topics_enabled=False,
            allows_users_to_create_topics=False,
            has_topic_sidebar=False,
        )

    async def set_my_commands(self, commands):
        self.calls.append(Call("set_my_commands", args=(commands,)))
        return True

    async def get_sticker_set(self, name):
        self.calls.append(Call("get_sticker_set", args=(name,)))
        if self.sticker_set_error:
            raise self.sticker_set_error
        if self.sticker_set is None:
            return {"stickers": []}
        return self.sticker_set

    async def send_rich_message(self, chat_id, rich_message, **kwargs):
        self.calls.append(Call("send_rich_message", args=(chat_id, rich_message)))
        self._check("sendRichMessage")
        msg_id = 1000 + len(self.sent_messages)
        self.sent_messages.append(str(rich_message))
        return {"message_id": msg_id}

    async def send_rich_message_draft(self, chat_id, draft_id, rich_message, **kwargs):
        self.calls.append(
            Call("send_rich_message_draft", args=(chat_id, draft_id, rich_message), kwargs=kwargs)
        )
        self._check("sendRichMessageDraft")
        self.rich_draft_results.append(rich_message)
        return True

    async def send_message(self, chat_id, text, **kwargs):
        self.calls.append(Call("send_message", args=(chat_id, text)))
        self._check("sendMessage")
        msg_id = 2000 + len(self.sent_messages)
        self.sent_messages.append(text)
        return {"message_id": msg_id}

    async def send_message_draft(self, chat_id, draft_id, text=None, **kwargs):
        self.calls.append(
            Call("send_message_draft", args=(chat_id, draft_id, text), kwargs=kwargs)
        )
        self._check("sendMessageDraft")
        return True

    async def send_chat_action(self, chat_id, action="typing"):
        self.calls.append(Call("send_chat_action", args=(chat_id, action)))
        return True

    async def set_message_reaction(self, chat_id, message_id, emoji):
        self.calls.append(Call("set_message_reaction", args=(chat_id, message_id, emoji)))
        self._check("setMessageReaction")
        return True

    def method_names(self) -> list[str]:
        return [c.method for c in self.calls]

    def calls_to(self, method: str) -> list[Call]:
        return [c for c in self.calls if c.method == method]


class FakeGemini:
    """Mimics GeminiService.stream_turn / generate_text / build_contents."""

    def __init__(self, reply: str = "Hello! I'm Prepixi.") -> None:
        self.reply = reply
        self.turn_calls: list[dict] = []
        self.text_prompts: list[str] = []
        self.text_replies: list[str] = []
        self.stream_error: Exception | None = None

    def build_contents(self, history, current_text, images=None, doc_texts=None):
        return {
            "history": list(history),
            "current_text": current_text,
            "images": list(images or []),
            "doc_texts": list(doc_texts or []),
        }

    async def stream_turn(self, *, system_instruction, contents, request_ctx,
                          on_text=None, on_status=None, should_stop=None):
        from prepixi.services.gemini import TurnResult

        self.turn_calls.append(
            {
                "system_instruction": system_instruction,
                "contents": contents,
                "ctx": request_ctx,
            }
        )
        if self.stream_error:
            raise self.stream_error
        # Stream word-by-word so ordering can be verified.
        chunks = self.reply.split(" ")
        for i, word in enumerate(chunks):
            if should_stop is not None and should_stop():
                raise asyncio.CancelledError
            if on_text:
                chunk_text = word if i == 0 else " " + word
                on_text(chunk_text)
        return TurnResult(text=self.reply, tool_rounds_used=0)

    async def generate_text(self, system_instruction, prompt):
        self.text_prompts.append(prompt)
        if self.text_replies:
            return self.text_replies.pop(0)
        return "A concise summary."


@pytest.fixture
def fake_telegram() -> FakeTelegram:
    return FakeTelegram()


@pytest.fixture
def fake_gemini() -> FakeGemini:
    return FakeGemini()


@pytest.fixture
async def db(tmp_path: Path):
    database = Database(str(tmp_path / "test.sqlite3"))
    await database.connect()
    yield database
    await database.close()


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(
        telegram_bot_token="123:TEST",
        gemini_api_key="test-key",
        database_path=str(tmp_path / "data" / "test.sqlite3"),
        draft_update_interval_ms=100,
    )


def make_request_context(user_id: int = 1, chat_id: int = 1, message_id: int = 10) -> RequestContext:
    return RequestContext(user_id=user_id, chat_id=chat_id, message_id=message_id)


async def seed_messages(database: Database, user_id: int, count: int, prefix: str = "msg") -> None:
    """Insert ``count`` visible alternating user/assistant messages."""
    await database.upsert_user(user_id, user_id)
    for i in range(count):
        role = "user" if i % 2 == 0 else "assistant"
        await database.add_message(user_id, role, f"{prefix} {i}")