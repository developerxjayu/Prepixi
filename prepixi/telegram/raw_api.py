"""Raw Telegram Bot API adapter.

Wraps the official HTTP Bot API (https://core.telegram.org/bots/api) with
httpx so Prepixi can use current Bot API 10.x methods (``setMySettings``,
``sendRichMessageDraft``, ``sendRichMessage``, ``setMessageReaction``, ...)
without waiting for aiogram wrappers to catch up.

Responsibilities:
  * typed payload builders for each method we use,
  * JSON-serialization of nested objects (Telegram expects JSON strings
    for array/object parameters),
  * parsing of Telegram error responses (incl. 429 ``retry_after``),
  * bounded retries for transient failures with cancellation support,
  * graceful ``UnsupportedMethodError`` when the running Bot API version
    does not know a method (callers fall back to older methods).
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from ..utils.errors import (
    TelegramAPIError,
    TransientTelegramError,
    UnsupportedMethodError,
)
from ..utils.retry import retry_async

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.telegram.org"

# Exception descriptions Telegram returns when a method is unknown on the
# currently deployed Bot API version.  Kept narrow so ordinary 400 errors
# like "chat not found" are NOT mistaken for unsupported methods.
_METHOD_NOT_FOUND_MARKERS = ("method not found", "unknown method", "incorrect method")


class RawTelegramClient:
    """Small async client for the official Telegram HTTP Bot API."""

    def __init__(
        self,
        token: str,
        *,
        http_client: httpx.AsyncClient | None = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        max_attempts: int = 4,
    ) -> None:
        if not token:
            raise ValueError("Telegram bot token is required")
        self._token = token
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=10.0)
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    # ------------------------------------------------------------------
    # Core call plumbing
    # ------------------------------------------------------------------
    async def call(self, method: str, payload: dict[str, Any] | None = None) -> Any:
        """Invoke a Bot API method and return its ``result``.

        Retries transient failures (429 and 5xx) with bounded exponential
        backoff and honors ``retry_after``. Raises :class:`TelegramAPIError`
        for permanent failures and :class:`UnsupportedMethodError` when the
        method does not exist on the current API version.
        """

        async def _once() -> Any:
            url = f"{self._base_url}/bot{self._token}/{method}"
            body = self._encode_payload(payload or {})
            response = await self._client.post(url, json=body)
            return self._parse_response(method, response)

        def _retry_after(exc: BaseException) -> float | None:
            if isinstance(exc, TelegramAPIError):
                return exc.retry_after
            return None

        try:
            return await retry_async(
                _once,
                attempts=self._max_attempts,
                base_delay=1.0,
                max_delay=20.0,
                # Only transient failures are retried; permanent errors and
                # unsupported methods propagate immediately.
                retry_on=(
                    TransientTelegramError,
                    httpx.TransportError,
                    httpx.HTTPStatusError,
                ),
                retry_after_provider=_retry_after,
                description=f"Telegram {method}",
            )
        except UnsupportedMethodError:
            raise
        except Exception as exc:  # RetryExhausted or transport errors
            if isinstance(exc, TelegramAPIError):
                raise
            raise TelegramAPIError(
                f"Telegram {method} failed: {exc}"
            ) from exc

    @staticmethod
    def _encode_payload(payload: dict[str, Any]) -> dict[str, Any]:
        """Telegram expects nested arrays/objects as JSON strings."""
        encoded: dict[str, Any] = {}
        for key, value in payload.items():
            if value is None:
                continue
            if isinstance(value, (dict, list)):
                encoded[key] = json.dumps(value, ensure_ascii=False)
            else:
                encoded[key] = value
        return encoded

    @staticmethod
    def _parse_response(method: str, response: httpx.Response) -> Any:
        try:
            data = response.json()
        except ValueError:
            # Non-JSON body: only retry server-side/rate-limit statuses.
            if response.status_code == 429 or response.status_code >= 500:
                response.raise_for_status()
            raise TelegramAPIError(
                f"Telegram {method}: HTTP {response.status_code}",
                error_code=response.status_code,
            ) from None
        if data.get("ok"):
            return data.get("result")
        description = str(data.get("description", "unknown error"))
        error_code = data.get("error_code")
        retry_after = None
        params = data.get("parameters") or {}
        if isinstance(params, dict) and "retry_after" in params:
            try:
                retry_after = float(params["retry_after"])
            except (TypeError, ValueError):
                retry_after = None
        lowered = description.lower()
        if error_code == 400 and any(m in lowered for m in _METHOD_NOT_FOUND_MARKERS):
            raise UnsupportedMethodError(method)
        if error_code == 429 or (error_code is not None and error_code >= 500):
            raise TransientTelegramError(
                description, error_code=error_code, retry_after=retry_after
            )
        raise TelegramAPIError(description, error_code=error_code, retry_after=retry_after)

    # ------------------------------------------------------------------
    # Updates (long polling)
    # ------------------------------------------------------------------
    async def get_updates(
        self,
        offset: int | None = None,
        timeout: int = 30,
        allowed_updates: list[str] | None = None,
        *,
        max_attempts: int = 3,
    ) -> list[dict[str, Any]]:
        """Long-poll for updates.

        Retries transient network errors; on failure returns an empty list so
        the polling loop can back off and continue (never crashes the bot).
        """
        payload: dict[str, Any] = {"timeout": timeout}
        if offset is not None:
            payload["offset"] = offset
        if allowed_updates:
            payload["allowed_updates"] = allowed_updates
        try:
            result = await retry_async(
                lambda: self.call("getUpdates", payload),
                attempts=max_attempts,
                base_delay=2.0,
                max_delay=30.0,
                retry_on=(TransientTelegramError, httpx.TransportError),
                retry_after_provider=lambda exc: (
                    exc.retry_after if isinstance(exc, TelegramAPIError) else None
                ),
                description="Telegram getUpdates",
            )
        except Exception as exc:  # noqa: BLE001 — polling must survive outages
            logger.error("getUpdates failed: %s", exc)
            return []
        return result if isinstance(result, list) else []

    # ------------------------------------------------------------------
    # Bot settings / identity
    # ------------------------------------------------------------------
    async def get_me(self) -> dict[str, Any]:
        result = await self.call("getMe")
        return result if isinstance(result, dict) else {}

    async def set_my_settings(
        self,
        *,
        has_topics_enabled: bool | None = None,
        allows_users_to_create_topics: bool | None = None,
        has_topic_sidebar: bool | None = None,
    ) -> bool:
        """Configure bot-level settings (Bot API 10.x ``setMySettings``)."""
        payload: dict[str, Any] = {}
        if has_topics_enabled is not None:
            payload["has_topics_enabled"] = has_topics_enabled
        if allows_users_to_create_topics is not None:
            payload["allows_users_to_create_topics"] = allows_users_to_create_topics
        if has_topic_sidebar is not None:
            payload["has_topic_sidebar"] = has_topic_sidebar
        result = await self.call("setMySettings", payload)
        return bool(result)

    async def disable_private_chat_topics(self) -> bool:
        """Ensure one ordinary continuous private chat per user (topics off).

        Returns True when Telegram accepted the settings. Raises
        :class:`UnsupportedMethodError` when the deployed Bot API version is
        too old; callers should log a startup warning in that case.
        """
        return await self.set_my_settings(
            has_topics_enabled=False,
            allows_users_to_create_topics=False,
            has_topic_sidebar=False,
        )

    async def set_my_commands(self, commands: list[dict[str, str]]) -> bool:
        result = await self.call("setMyCommands", {"commands": commands})
        return bool(result)

    # ------------------------------------------------------------------
    # Sticker sets (custom emoji resolution)
    # ------------------------------------------------------------------
    async def get_sticker_set(self, name: str) -> dict[str, Any]:
        result = await self.call("getStickerSet", {"name": name})
        return result if isinstance(result, dict) else {}

    # ------------------------------------------------------------------
    # Rich messages (Bot API 10.x)
    # ------------------------------------------------------------------
    async def send_rich_message(
        self,
        chat_id: int,
        rich_message: dict[str, Any],
        *,
        disable_notification: bool = False,
    ) -> dict[str, Any]:
        """Send a persistent rich message (``sendRichMessage``)."""
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "rich_message": rich_message,
        }
        if disable_notification:
            payload["disable_notification"] = True
        result = await self.call("sendRichMessage", payload)
        return result if isinstance(result, dict) else {}

    async def send_rich_message_draft(
        self,
        chat_id: int,
        draft_id: int,
        rich_message: dict[str, Any],
        *,
        can_stop: bool = True,
        keep_on_stop: bool = False,
    ) -> bool:
        """Stream a partial rich message draft (``sendRichMessageDraft``).

        Reuse the same non-zero ``draft_id`` to animate updates of the same
        response. ``can_stop`` shows Telegram's native stop button which
        triggers a ``stopped_message_generation`` update.
        """
        if draft_id == 0:
            raise ValueError("draft_id must be non-zero")
        result = await self.call(
            "sendRichMessageDraft",
            {
                "chat_id": chat_id,
                "draft_id": draft_id,
                "rich_message": rich_message,
                "can_stop": can_stop,
                "keep_on_stop": keep_on_stop,
            },
        )
        return bool(result)

    # ------------------------------------------------------------------
    # Plain messages / drafts (fallback path)
    # ------------------------------------------------------------------
    async def send_message(
        self,
        chat_id: int,
        text: str,
        *,
        parse_mode: str | None = None,
        reply_to_message_id: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"chat_id": chat_id, "text": text}
        if parse_mode:
            payload["parse_mode"] = parse_mode
        if reply_to_message_id is not None:
            payload["reply_to_message_id"] = reply_to_message_id
        result = await self.call("sendMessage", payload)
        return result if isinstance(result, dict) else {}

    async def send_message_draft(
        self,
        chat_id: int,
        draft_id: int,
        text: str | None = None,
        *,
        can_stop: bool = True,
        keep_on_stop: bool = False,
    ) -> bool:
        """Fallback draft streaming (``sendMessageDraft``)."""
        if draft_id == 0:
            raise ValueError("draft_id must be non-zero")
        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "draft_id": draft_id,
            "can_stop": can_stop,
            "keep_on_stop": keep_on_stop,
        }
        if text is not None:
            payload["text"] = text[:4096]
        result = await self.call("sendMessageDraft", payload)
        return bool(result)

    async def send_chat_action(self, chat_id: int, action: str = "typing") -> bool:
        result = await self.call("sendChatAction", {"chat_id": chat_id, "action": action})
        return bool(result)

    # ------------------------------------------------------------------
    # Reactions
    # ------------------------------------------------------------------
    async def set_message_reaction(
        self,
        chat_id: int,
        message_id: int,
        emoji: str,
    ) -> bool:
        """Set a single standard emoji reaction on a message.

        Non-Premium bots can set at most one reaction per message and cannot
        use paid/custom reactions. Failures must never break the answer, so
        callers wrap this in a best-effort try/except.
        """
        result = await self.call(
            "setMessageReaction",
            {
                "chat_id": chat_id,
                "message_id": message_id,
                "reaction": [{"type": "emoji", "emoji": emoji}],
            },
        )
        return bool(result)

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------
    async def get_file(self, file_id: str) -> dict[str, Any]:
        result = await self.call("getFile", {"file_id": file_id})
        return result if isinstance(result, dict) else {}

    async def download_file(self, file_path: str, dest: str, *, max_bytes: int) -> int:
        """Download a Bot API file to ``dest`` with a hard size cap.

        Returns bytes written. Raises :class:`TelegramAPIError` when the file
        exceeds ``max_bytes`` (streamed check, never loads unbounded data).
        """
        url = f"{self._base_url}/file/bot{self._token}/{file_path}"
        written = 0
        async with self._client.stream("GET", url) as response:
            response.raise_for_status()
            with open(dest, "wb") as fh:
                async for chunk in response.aiter_bytes(64 * 1024):
                    written += len(chunk)
                    if written > max_bytes:
                        raise TelegramAPIError(
                            f"File exceeds the {max_bytes} byte download limit"
                        )
                    fh.write(chunk)
        return written