"""Acceptance 18: reaction tool is optional, scoped, and never fatal."""

from __future__ import annotations

import pytest

from prepixi.tools.reactions import ALLOWED_REACTIONS, register_reaction_tool
from prepixi.tools.registry import ToolRegistry
from prepixi.utils.errors import TelegramAPIError

from .conftest import FakeTelegram, make_request_context


async def test_reaction_uses_injected_chat_and_message_ids():
    tg = FakeTelegram()
    reg = ToolRegistry()
    register_reaction_tool(reg, tg)
    ctx = make_request_context(user_id=99, chat_id=555, message_id=77)
    outcome = await reg.execute("react_to_user_message", {"emoji": "👍"}, ctx)
    assert outcome.ok
    calls = tg.calls_to("set_message_reaction")
    assert len(calls) == 1
    # chat/message ids came from trusted context, not model arguments.
    assert calls[0].args == (555, 77, "👍")


async def test_disallowed_emoji_rejected():
    tg = FakeTelegram()
    reg = ToolRegistry()
    register_reaction_tool(reg, tg)
    outcome = await reg.execute(
        "react_to_user_message", {"emoji": "💀"}, make_request_context()
    )
    assert not outcome.ok and "allowed" in outcome.error
    assert not tg.calls_to("set_message_reaction")


async def test_model_cannot_inject_ids():
    tg = FakeTelegram()
    reg = ToolRegistry()
    register_reaction_tool(reg, tg)
    ctx = make_request_context(user_id=1, chat_id=100, message_id=200)
    outcome = await reg.execute(
        "react_to_user_message",
        {"emoji": "❤️", "chat_id": 666, "message_id": 999},
        ctx,
    )
    assert outcome.ok
    call = tg.calls_to("set_message_reaction")[0]
    assert call.args == (100, 200, "❤️")  # trusted ids win


async def test_api_failure_is_silent():
    tg = FakeTelegram()
    tg.fail_methods.add("setMessageReaction")
    reg = ToolRegistry()
    register_reaction_tool(reg, tg)
    outcome = await reg.execute(
        "react_to_user_message", {"emoji": "🎉"}, make_request_context()
    )
    assert outcome.ok  # failure never breaks the answer


async def test_no_client_or_context_is_safe():
    reg = ToolRegistry()
    register_reaction_tool(reg, None)
    outcome = await reg.execute(
        "react_to_user_message", {"emoji": "👀"}, make_request_context()
    )
    assert outcome.ok