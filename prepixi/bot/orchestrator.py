"""Message orchestration pipeline for Prepixi.

One incoming Telegram update flows through:

1. idempotency check (never answer the same update twice),
2. private-chat filter (groups/channels are ignored safely),
3. per-user serialization (UserQueue) — users never block each other,
4. attachment processing (images/docs; audio/video get a clear note),
5. context assembly (persona + rolling summary + permanent memories +
   the user's own recent messages — never another user's content),
6. streamed Gemini turn with native Telegram drafts + thinking block,
7. stop-generation support via the ``stopped_message_generation`` update,
8. persistence of the assistant message, then safe compaction (50/40/10)
   and background permanent-memory extraction.

``/start`` design decision (documented in README): the hidden ``Hello``
seed is passed to the model as the current input but is NOT stored as a
user message; only the assistant's generated greeting is persisted.  The
seed is never shown to the user as a visible message.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from ..config import Config
from ..database.db import Database
from ..formatting.rich import to_plain_text
from ..services.attachments import AttachmentProcessor, ProcessedAttachment
from ..services.gemini import GeminiService
from ..services.memory import PermanentMemory
from ..services.summarizer import RollingSummarizer
from ..telegram.raw_api import RawTelegramClient
from ..telegram.streaming import ResponseStream
from ..telegram.thinking_emoji import ThinkingEmoji
from ..tools.registry import RequestContext
from ..utils.errors import GeminiError, TelegramAPIError
from .prompts import build_system_instruction
from .queue import ActiveGeneration, ActiveGenerations, UserQueue
from .updates import IncomingMessage, ParsedUpdate, StopGenerationEvent

logger = logging.getLogger(__name__)

_START_RE = re.compile(r"^/start(?:@\w+)?\b", re.IGNORECASE)
_COMMAND_RE = re.compile(r"^/([a-zA-Z][a-zA-Z0-9_]*)")
_START_SEED = "Hello"

_ONLY_START_NOTE = (
    "I'm Prepixi — I don't have other commands. Just send me a message "
    "(text or an image) and I'll help. Use /start any time for a fresh "
    "greeting; your history and memory are kept."
)


class Orchestrator:
    """Routes parsed updates into the AI pipeline."""

    def __init__(
        self,
        *,
        db: Database,
        gemini: GeminiService,
        summarizer: RollingSummarizer,
        memory: PermanentMemory,
        attachments: AttachmentProcessor,
        telegram: RawTelegramClient,
        queue: UserQueue,
        active: ActiveGenerations,
        config: Config,
        thinking_emoji: ThinkingEmoji | None = None,
    ) -> None:
        self._db = db
        self._gemini = gemini
        self._summarizer = summarizer
        self._memory = memory
        self._attachments = attachments
        self._telegram = telegram
        self._queue = queue
        self._active = active
        self._config = config
        self._thinking_emoji = thinking_emoji
        self._background_tasks: set[asyncio.Task] = set()

    # ------------------------------------------------------------------
    async def handle_update(self, update: ParsedUpdate) -> None:
        """Entry point for one parsed update (runs as its own task)."""
        try:
            if isinstance(update, StopGenerationEvent):
                await self._handle_stop(update)
            else:
                await self._handle_message(update)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — polling must never die
            logger.exception("Unhandled error processing update %s", update)

    # ------------------------------------------------------------------
    async def _handle_stop(self, event: StopGenerationEvent) -> None:
        if await self._db.is_update_processed(event.update_id):
            return
        await self._db.mark_update_processed(event.update_id)
        gen = self._active.find(event.chat_id, event.draft_id)
        if gen is None:
            logger.info(
                "Stop requested for unknown draft %d (chat %d); ignoring",
                event.draft_id,
                event.chat_id,
            )
            return
        # Cancel ONLY this user's generation.
        gen.stream.request_stop()
        logger.info(
            "User %s stopped generation (draft %d)", gen.user_id, event.draft_id
        )

    # ------------------------------------------------------------------
    async def _handle_message(self, msg: IncomingMessage) -> None:
        if await self._db.is_update_processed(msg.update_id):
            return  # idempotent: never double-answer an update
        await self._db.mark_update_processed(msg.update_id)

        if not msg.is_private:
            # Groups/channels: ignore safely; private per-user chats only.
            logger.info("Ignoring non-private chat %d", msg.chat_id)
            return

        await self._db.upsert_user(
            msg.user_id,
            msg.chat_id,
            username=msg.username,
            first_name=msg.first_name,
            last_name=msg.last_name,
            language_code=msg.language_code,
        )

        text = msg.text.strip()
        caption = msg.caption.strip()

        # /start — hidden internal seed, AI-generated greeting.
        if _START_RE.match(text):
            await self._queue.run_serialized(
                msg.user_id,
                self._run_turn(msg, seed_text=_START_SEED, is_start=True),
            )
            return

        # Other bot commands: politely explain (only /start exists).
        if text.startswith("/") and _COMMAND_RE.match(text):
            try:
                await self._telegram.send_message(msg.chat_id, _ONLY_START_NOTE)
            except TelegramAPIError as exc:
                logger.error("Could not send command note: %s", exc)
            return

        current_text = text or caption
        has_content = bool(current_text) or msg.photos or msg.document

        if not has_content:
            if msg.has_unsupported_media:
                note = (
                    "I can't directly analyze audio or video messages — the "
                    "Gemma 4 31B model I run on accepts text and images. You "
                    "can send the text, or a screenshot/image from the media, "
                    "and I'll help from there."
                )
            else:
                note = (
                    "I can read text messages and images. Stickers, polls and "
                    "other media aren't supported yet — try sending text or "
                    "a picture!"
                )
            try:
                await self._telegram.send_message(msg.chat_id, note)
            except TelegramAPIError as exc:
                logger.error("Could not send unsupported-media note: %s", exc)
            return

        # Attachments + audio/video notes are handled inside the turn under
        # the user lock so ordering and per-user isolation hold.
        await self._queue.run_serialized(
            msg.user_id, self._run_turn(msg, seed_text=current_text, is_start=False)
        )

    # ------------------------------------------------------------------
    async def _run_turn(
        self, msg: IncomingMessage, *, seed_text: str, is_start: bool
    ) -> None:
        notes: list[str] = []
        images: list[tuple[bytes, str]] = []
        doc_texts: list[tuple[str, str]] = []

        # --- attachments (never silently discarded) ----------------------
        if msg.photos:
            # Largest photo variant only.
            photo = max(msg.photos, key=lambda p: p.width * p.height)
            result = await self._attachments.process_file(
                msg.user_id,
                photo.file_id,
                file_name="photo.jpg",
                mime_type="image/jpeg",
                file_size=photo.file_size,
                is_photo=True,
            )
            self._collect_attachment(result, images, doc_texts, notes)
        if msg.document is not None:
            doc = msg.document
            result = await self._attachments.process_file(
                msg.user_id,
                doc.file_id,
                file_name=doc.file_name,
                mime_type=doc.mime_type,
                file_size=doc.file_size,
            )
            self._collect_attachment(result, images, doc_texts, notes)
        if msg.has_unsupported_media:
            notes.append(
                "Note: audio/video messages aren't natively supported by the "
                "Gemma 4 31B model; I processed everything else I could."
            )

        # --- persist the user message (not for the hidden /start seed) ---
        stored = None
        if not is_start:
            stored = await self._db.add_message(
                msg.user_id,
                "user",
                seed_text,
                telegram_message_id=msg.message_id,
                metadata={
                    "has_images": bool(images),
                    "docs": [name for name, _ in doc_texts],
                },
            )

        # --- context assembly (this user only) ---------------------------
        summary_text, recent = await self._summarizer.build_context(msg.user_id)
        memories = await self._db.get_memories(msg.user_id)
        system_instruction = build_system_instruction(
            summary_text=summary_text, memories=memories
        )
        # History excludes the message we just stored (it is the current turn).
        history = [m for m in recent if stored is None or m.id != stored.id]
        contents = self._gemini.build_contents(
            history, seed_text, images, doc_texts
        )

        # --- streaming turn ----------------------------------------------
        stream = ResponseStream(
            self._telegram,
            msg.chat_id,
            thinking_emoji=self._thinking_emoji,
            draft_interval_ms=self._config.draft_update_interval_ms,
        )
        generation = ActiveGeneration(
            user_id=msg.user_id,
            chat_id=msg.chat_id,
            draft_id=stream.draft_id,
            stream=stream,
            task=asyncio.current_task(),
        )
        self._active.register(generation)
        try:
            await stream.start()
            request_ctx = RequestContext(
                user_id=msg.user_id, chat_id=msg.chat_id, message_id=msg.message_id
            )
            try:
                result = await self._gemini.stream_turn(
                    system_instruction=system_instruction,
                    contents=contents,
                    request_ctx=request_ctx,
                    on_text=stream.add_text,
                    on_status=stream.set_status,
                    should_stop=lambda: stream.stopped,
                )
            except asyncio.CancelledError:
                # User pressed Telegram's stop button (or shutdown).
                await stream.abort()
                logger.info(
                    "Generation for user %s stopped by user", msg.user_id
                )
                return

            final_text = (result.text or "").strip()
            if not final_text:
                final_text = (
                    "I didn't get a complete answer this time — please try "
                    "again."
                )

            sent = await stream.finalize(final_text)
            telegram_message_id = (
                int(sent["message_id"]) if isinstance(sent, dict) and sent.get("message_id") else None
            )
            await self._db.add_message(
                msg.user_id,
                "assistant",
                final_text,
                telegram_message_id=telegram_message_id,
                metadata={"tool_rounds": result.tool_rounds_used},
            )

            # Tell the user about attachments we could not process.
            if notes:
                await self._send_plain(msg.chat_id, "\n\n".join(notes))
        except GeminiError as exc:
            logger.error("Gemini error for user %s: %s", msg.user_id, exc)
            await stream.abort()
            await self._send_plain(msg.chat_id, str(exc))
        except TelegramAPIError as exc:
            logger.error("Telegram error for user %s: %s", msg.user_id, exc)
        except Exception:  # noqa: BLE001 — one bad turn must not kill polling
            logger.exception("Turn failed for user %s", msg.user_id)
            await self._send_plain(
                msg.chat_id,
                "Something went wrong while generating my answer. "
                "Please try again in a moment.",
            )
        finally:
            self._active.unregister(msg.chat_id, stream.draft_id)

        # --- post-turn: compaction + memory extraction --------------------
        await self._post_turn(msg.user_id)

    # ------------------------------------------------------------------
    def _collect_attachment(
        self,
        result: ProcessedAttachment,
        images: list[tuple[bytes, str]],
        doc_texts: list[tuple[str, str]],
        notes: list[str],
    ) -> None:
        if result.kind == "image" and result.data and result.mime:
            images.append((result.data, result.mime))
        elif result.kind == "text" and result.text:
            doc_texts.append((result.filename, result.text))
        if not result.ok and result.note:
            notes.append(result.note)

    async def _send_plain(self, chat_id: int, text: str) -> None:
        try:
            await self._telegram.send_message(chat_id, text[:4096])
        except TelegramAPIError as exc:
            logger.error("Plain send failed for chat %d: %s", chat_id, exc)

    async def _post_turn(self, user_id: int) -> None:
        """Run compaction, then schedule background memory extraction."""
        try:
            await self._summarizer.maybe_compact(user_id)
        except Exception:  # noqa: BLE001
            logger.exception("Compaction failed for user %s", user_id)
        self._schedule_memory_extraction(user_id)

    def _schedule_memory_extraction(self, user_id: int) -> None:
        task = asyncio.create_task(self._extract_memories(user_id))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _extract_memories(self, user_id: int) -> None:
        try:
            recent = await self._db.get_recent_visible_messages(user_id, 6)
            excerpt = "\n".join(
                f"{'User' if m.role == 'user' else 'Prepixi'}: {m.text[:500]}"
                for m in recent
            )
            await self._memory.extract_and_store(user_id, excerpt)
        except Exception:  # noqa: BLE001 — memory is best-effort
            logger.warning("Memory extraction failed for user %s", user_id)

    async def wait_for_background(self, timeout: float = 30.0) -> None:
        """Graceful shutdown helper: let background tasks finish."""
        if self._background_tasks:
            await asyncio.wait(set(self._background_tasks), timeout=timeout)