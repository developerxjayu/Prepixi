"""Telegram draft streaming with graceful degradation.

Primary path (Bot API 10.x):
  * ``sendRichMessageDraft`` with a native thinking block
    (``InputRichBlockThinking``) while the model is thinking / calling tools,
  * the same non-zero ``draft_id`` for every update (animated updates),
  * ``can_stop=True`` so Telegram shows its native stop-generation button
    (delivers a ``stopped_message_generation`` update),
  * ``sendRichMessage`` to persist the final answer.

Fallback chain when a method is unsupported or keeps failing:
  rich drafts -> ``sendMessageDraft`` -> plain ``sendChatAction`` typing ->
  final ``sendMessage``.  The generated response is never lost.

Drafts are ephemeral previews (documented ~30s lifetime); the final message
is always persisted explicitly.
"""

from __future__ import annotations

import asyncio
import logging
import time
from enum import Enum
from typing import Any

from .raw_api import RawTelegramClient
from .thinking_emoji import ThinkingEmoji, build_thinking_text
from ..utils.errors import TelegramAPIError, UnsupportedMethodError
from ..utils.ids import new_draft_id

logger = logging.getLogger(__name__)

RICH_TEXT_LIMIT = 32768  # documented rich message UTF-8 character limit
PLAIN_TEXT_LIMIT = 4096  # documented sendMessageDraft text limit
_MAX_DRAFT_FAILURES = 3  # consecutive failures before degrading a mode


class StreamMode(Enum):
    RICH = "rich"          # sendRichMessageDraft
    PLAIN_DRAFT = "plain"  # sendMessageDraft
    NO_DRAFTS = "none"     # typing indicator only


class ResponseStream:
    """One in-progress assistant response for one user/chat."""

    def __init__(
        self,
        client: RawTelegramClient,
        chat_id: int,
        *,
        thinking_emoji: ThinkingEmoji | None = None,
        draft_interval_ms: int = 350,
        can_stop: bool = True,
        keep_on_stop: bool = True,
    ) -> None:
        self._client = client
        self._chat_id = chat_id
        self._draft_id = new_draft_id()
        self._thinking_emoji = thinking_emoji
        self._interval = max(draft_interval_ms, 100) / 1000.0
        self._can_stop = can_stop
        self._keep_on_stop = keep_on_stop

        self._mode = StreamMode.RICH
        self._draft_failures = 0
        self._buffer: list[str] = []
        self._last_flush = 0.0
        self._last_draft_at = 0.0
        self._thinking_status = "Thinking…"
        self._show_thinking = True
        self._started = False
        self._stopped = False
        self._finalized = False
        self._stop_event = asyncio.Event()

    # -- lifecycle -------------------------------------------------------
    @property
    def draft_id(self) -> int:
        return self._draft_id

    @property
    def stopped(self) -> bool:
        return self._stopped

    def request_stop(self) -> None:
        """Mark this stream stopped (called by the stop-generation handler)."""
        self._stopped = True
        self._stop_event.set()

    async def start(self) -> None:
        """Send the initial thinking-block draft (best effort)."""
        self._started = True
        self._last_flush = time.monotonic()
        await self._push_thinking()

    async def set_status(self, status: str) -> None:
        """Update the visible thinking status (e.g. 'Searching the web…').

        Status text is a UI indicator only; internal reasoning is never sent.
        """
        self._thinking_status = status or "Thinking…"
        if self._show_thinking and not self._buffer:
            await self._push_thinking()

    def add_text(self, chunk: str) -> None:
        """Buffer a streamed text chunk (never blocks on the event loop)."""
        if self._stopped or not chunk:
            return
        self._show_thinking = False
        self._buffer.append(chunk)
        joined_len = sum(len(c) for c in self._buffer)
        now = time.monotonic()
        if now - self._last_flush >= self._interval and joined_len > 0:
            # Fire-and-forget flush; errors handled inside _flush().
            asyncio.get_running_loop().create_task(self._flush())

    async def _flush(self) -> None:
        if self._stopped or self._finalized:
            return
        text = "".join(self._buffer)
        if not text:
            return
        self._buffer.clear()
        self._last_flush = time.monotonic()
        await self._send_draft(text)

    async def _send_draft(self, text: str) -> None:
        if self._mode is StreamMode.NO_DRAFTS:
            return
        try:
            if self._mode is StreamMode.RICH:
                await self._client.send_rich_message_draft(
                    self._chat_id,
                    self._draft_id,
                    {"markdown": text[:RICH_TEXT_LIMIT]},
                    can_stop=self._can_stop,
                    keep_on_stop=self._keep_on_stop,
                )
            else:
                await self._client.send_message_draft(
                    self._chat_id,
                    self._draft_id,
                    text[:PLAIN_TEXT_LIMIT],
                    can_stop=self._can_stop,
                    keep_on_stop=self._keep_on_stop,
                )
            self._draft_failures = 0
            self._last_draft_at = time.monotonic()
        except UnsupportedMethodError as exc:
            logger.info("Rich draft unsupported (%s); degrading stream mode", exc)
            self._degrade_mode()
        except TelegramAPIError as exc:
            self._draft_failures += 1
            if self._draft_failures >= _MAX_DRAFT_FAILURES:
                logger.warning(
                    "Draft updates failing repeatedly in %s mode; degrading: %s",
                    self._mode.value,
                    exc,
                )
                self._degrade_mode()

    def _degrade_mode(self) -> None:
        if self._mode is StreamMode.RICH:
            self._mode = StreamMode.PLAIN_DRAFT
        elif self._mode is StreamMode.PLAIN_DRAFT:
            self._mode = StreamMode.NO_DRAFTS
        self._draft_failures = 0

    async def _push_thinking(self) -> None:
        """Send a thinking-block draft (rich) or an empty/plain draft."""
        if self._stopped or self._finalized:
            return
        if self._mode is StreamMode.NO_DRAFTS:
            try:
                await self._client.send_chat_action(self._chat_id, "typing")
            except TelegramAPIError:
                pass
            return
        if self._mode is StreamMode.RICH and self._thinking_emoji is not None:
            thinking_text = build_thinking_text(
                self._thinking_emoji, self._thinking_status
            )
            try:
                await self._client.send_rich_message_draft(
                    self._chat_id,
                    self._draft_id,
                    {
                        "blocks": [
                            {"type": "thinking", "text": thinking_text}
                        ]
                    },
                    can_stop=self._can_stop,
                    keep_on_stop=self._keep_on_stop,
                )
                self._draft_failures = 0
                return
            except UnsupportedMethodError:
                logger.info("Rich drafts unavailable; falling back to plain drafts")
                self._degrade_mode()
            except TelegramAPIError as exc:
                logger.warning("Thinking draft failed: %s", exc)
                self._draft_failures += 1
                if self._draft_failures >= _MAX_DRAFT_FAILURES:
                    self._degrade_mode()
                return
        # Plain draft: empty text shows Telegram's own "Thinking…" placeholder.
        try:
            await self._client.send_message_draft(
                self._chat_id,
                self._draft_id,
                None,
                can_stop=self._can_stop,
                keep_on_stop=self._keep_on_stop,
            )
            self._draft_failures = 0
        except (UnsupportedMethodError, TelegramAPIError) as exc:
            logger.warning("Plain draft unavailable (%s); typing indicator only", exc)
            self._degrade_mode()

    # -- completion ------------------------------------------------------
    async def finalize(self, full_text: str) -> dict[str, Any] | None:
        """Persist the final answer.

        Tries ``sendRichMessage`` first; on any failure falls back to plain
        ``sendMessage``.  Returns the sent message dict or None when even
        the plain send failed (callers may log and move on).
        """
        self._finalized = True
        if self._stopped:
            return None
        text = (full_text or "").strip()
        if not text:
            return None
        # Persist any buffered remainder.
        if self._buffer:
            text = (text + "".join(self._buffer)).strip()
            self._buffer.clear()

        for chunk in _split_final(text):
            try:
                sent = await self._client.send_rich_message(
                    self._chat_id, {"markdown": chunk[:RICH_TEXT_LIMIT]}
                )
                if sent:
                    return sent
            except (UnsupportedMethodError, TelegramAPIError) as exc:
                logger.info("sendRichMessage failed; using sendMessage: %s", exc)
            try:
                sent = await self._client.send_message(
                    self._chat_id, chunk[:PLAIN_TEXT_LIMIT]
                )
                return sent
            except TelegramAPIError as exc:
                logger.error("sendMessage fallback failed: %s", exc)
        return None

    async def abort(self) -> None:
        """Cancel streaming after a stop request; drafts expire on their own.

        Chosen UX: with ``keep_on_stop=True`` the partial draft stays visible
        briefly and disappears when it expires; we do not re-send the partial
        as a new message (documented in README).
        """
        self._stopped = True
        self._finalized = True
        self._stop_event.set()

    async def wait_stopped(self) -> None:
        await self._stop_event.wait()


def _split_final(text: str) -> list[str]:
    """Split a final answer into <=4096-char chunks without cutting words."""
    if len(text) <= PLAIN_TEXT_LIMIT:
        return [text]
    chunks: list[str] = []
    remaining = text
    while len(remaining) > PLAIN_TEXT_LIMIT:
        cut = remaining.rfind("\n", 0, PLAIN_TEXT_LIMIT)
        if cut < PLAIN_TEXT_LIMIT // 2:
            cut = remaining.rfind(" ", 0, PLAIN_TEXT_LIMIT)
        if cut < PLAIN_TEXT_LIMIT // 2:
            cut = PLAIN_TEXT_LIMIT
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks