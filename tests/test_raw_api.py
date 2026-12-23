"""Acceptance 19/20: startup settings, error parsing, retries, malformed input."""

from __future__ import annotations

import json

import httpx
import pytest

from prepixi.telegram.raw_api import RawTelegramClient
from prepixi.utils.errors import TelegramAPIError, UnsupportedMethodError


class MockTransport(httpx.AsyncBaseTransport):
    def __init__(self, responses: list[httpx.Response]):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.responses:
            return self.responses.pop(0)
        return httpx.Response(200, json={"ok": True, "result": True})


def make_client(*responses) -> tuple[RawTelegramClient, MockTransport]:
    transport = MockTransport(list(responses))
    http = httpx.AsyncClient(transport=transport)
    client = RawTelegramClient("123:TOKEN", http_client=http)
    return client, transport


def ok(result):
    return httpx.Response(200, json={"ok": True, "result": result})


def err(code, description, **params):
    body = {"ok": False, "error_code": code, "description": description}
    if params:
        body["parameters"] = params
    return httpx.Response(200, json=body)


async def test_disable_private_chat_topics_payload():
    client, transport = make_client(ok(True))
    result = await client.disable_private_chat_topics()
    assert result is True
    request = transport.requests[0]
    body = json.loads(request.content)
    assert request.url.path.endswith("/setMySettings")
    assert body["has_topics_enabled"] is False
    assert body["allows_users_to_create_topics"] is False
    assert body["has_topic_sidebar"] is False
    # Never any topic-creation method anywhere in this codebase path.
    assert "createForumTopic" not in str(request.url)
    await client.aclose()


async def test_unsupported_method_detected():
    client, _ = make_client(err(400, "Bad Request: can't parse entities. Method not found"))
    with pytest.raises(UnsupportedMethodError):
        await client.send_rich_message(1, {"markdown": "x"})
    await client.aclose()


async def test_429_retry_after_is_honored():
    responses = [
        err(429, "Too Many Requests", retry_after=1),
        ok({"message_id": 5}),
    ]
    client, transport = make_client(*responses)
    result = await client.send_message(1, "hi")
    assert result == {"message_id": 5}
    assert len(transport.requests) == 2
    await client.aclose()


async def test_permanent_error_raises_with_details():
    client, _ = make_client(err(400, "Bad Request: chat not found"))
    with pytest.raises(TelegramAPIError) as exc_info:
        await client.send_message(1, "hi")
    assert exc_info.value.error_code == 400
    assert "chat not found" in exc_info.value.description
    await client.aclose()


async def test_rich_draft_payload_shape():
    client, transport = make_client(ok(True))
    await client.send_rich_message_draft(
        42, 987654, {"blocks": [{"type": "thinking", "text": {"markdown": "x"}}]},
        can_stop=True, keep_on_stop=True,
    )
    body = json.loads(transport.requests[0].content)
    assert body["chat_id"] == 42
    assert body["draft_id"] == 987654
    assert body["can_stop"] is True
    assert body["keep_on_stop"] is True
    assert json.loads(body["rich_message"])["blocks"][0]["type"] == "thinking"
    await client.aclose()


async def test_zero_draft_id_rejected():
    client, _ = make_client(ok(True))
    with pytest.raises(ValueError):
        await client.send_rich_message_draft(1, 0, {"markdown": "x"})
    await client.aclose()


async def test_reaction_payload():
    client, transport = make_client(ok(True))
    await client.set_message_reaction(7, 8, "👍")
    body = json.loads(transport.requests[0].content)
    assert json.loads(body["reaction"]) == [{"type": "emoji", "emoji": "👍"}]
    await client.aclose()


async def test_get_updates_returns_list_and_survives_errors():
    client, _ = make_client(err(500, "oops"), err(500, "oops"), err(500, "oops"), err(500, "x"))
    updates = await client.get_updates(offset=1, timeout=1, max_attempts=2)
    assert updates == []  # graceful empty, never raises
    await client.aclose()


async def test_download_file_respects_size_cap(tmp_path):
    big = b"x" * 200_000

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=big)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = RawTelegramClient("123:T", http_client=http)
    dest = tmp_path / "f.bin"
    with pytest.raises(TelegramAPIError, match="limit"):
        import asyncio
        await client.download_file("path/x", str(dest), max_bytes=1000)
    await client.aclose()