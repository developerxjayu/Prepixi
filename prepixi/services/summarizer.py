"""Rolling conversation summarization (the 50/40/10 compaction).

Rules (exactly as specified):

* Count visible conversational messages (user + assistant, non-internal).
* When the un-summarized window reaches ``SUMMARY_TRIGGER_MESSAGES`` (50),
  summarize the oldest ``SUMMARY_BATCH_MESSAGES`` (40) of them and preserve
  the newest ``RECENT_MESSAGES_TO_KEEP`` (10) verbatim.
* On later cycles, the previous summary is combined with the *next* 40 older
  messages so earlier facts are not lost; the newest 10 stay verbatim.
* Only one current rolling summary per user is kept.
* Compaction runs only after a completed assistant turn, under the user's
  lock, and never deletes messages — the full archive stays in SQLite.
* If summarization fails, the watermark is NOT advanced: source messages are
  retained and the cycle is retried on a later turn.
"""

from __future__ import annotations

import logging

from ..config import Config
from ..database.db import Database, Message
from .gemini import GeminiService

logger = logging.getLogger(__name__)

_SUMMARY_SYSTEM_PROMPT = (
    "You compress a private conversation between a user and an AI assistant "
    "named Prepixi into a single evolving summary. Preserve important facts, "
    "user preferences, active projects, decisions, constraints, unresolved "
    "tasks/questions, names and dates. Do not invent or exaggerate facts. "
    "Do not include pleasantries. Write a concise, factual, third-person "
    "summary. Output ONLY the summary text."
)


class RollingSummarizer:
    """Maintains one rolling summary per user with a watermark."""

    def __init__(self, db: Database, gemini: GeminiService, config: Config) -> None:
        self._db = db
        self._gemini = gemini
        self._config = config

    async def build_context(
        self, user_id: int, *, exclude_message_ids: set[int] | None = None
    ) -> tuple[str, list[Message]]:
        """Return (summary_text, recent_verbatim_messages) for the model prompt."""
        summary = await self._db.get_summary(user_id)
        keep = self._config.recent_messages_to_keep
        after_id = summary.covered_upto_id if summary else 0
        recent = await self._db.get_recent_visible_messages(user_id, keep, after_id)
        if exclude_message_ids:
            recent = [m for m in recent if m.id not in exclude_message_ids]
        return (summary.summary_text if summary else ""), recent

    async def maybe_compact(self, user_id: int) -> bool:
        """Compact if the un-summarized window reached the trigger size.

        Returns True when a new summary was saved.  Safe to call after every
        completed assistant turn; must run under the per-user lock.
        """
        cfg = self._config
        summary = await self._db.get_summary(user_id)
        after_id = summary.covered_upto_id if summary else 0
        pending = await self._db.count_visible_messages(user_id, after_id=after_id)
        if pending < cfg.summary_trigger_messages:
            return False

        batch = await self._db.get_messages_for_summary(
            user_id, after_id, cfg.summary_batch_messages
        )
        if len(batch) < cfg.summary_batch_messages:
            # Fewer than a full batch available (shouldn't normally happen);
            # retry on a later turn rather than summarizing a partial window.
            return False

        new_watermark = batch[-1].id
        try:
            new_summary = await self._generate_summary(
                user_id, previous=summary.summary_text if summary else "", batch=batch
            )
        except Exception as exc:  # noqa: BLE001 — retry later, keep everything
            logger.warning(
                "Summary generation failed for user %s; will retry later: %s",
                user_id,
                exc,
            )
            return False

        if not new_summary.strip():
            logger.warning("Empty summary for user %s; keeping old state", user_id)
            return False

        # Persist BEFORE any other state change; messages are never deleted.
        await self._db.save_summary(
            user_id,
            new_summary.strip(),
            new_watermark,
            (summary.summarized_count if summary else 0) + len(batch),
        )
        logger.info(
            "Compacted user %s: summarized %d messages up to id %d",
            user_id,
            len(batch),
            new_watermark,
        )
        return True

    async def _generate_summary(
        self, user_id: int, *, previous: str, batch: list[Message]
    ) -> str:
        lines: list[str] = []
        if previous:
            lines.append(f"Existing summary to update:\n{previous}\n")
        lines.append("New messages to fold in (chronological):")
        for msg in batch:
            speaker = "User" if msg.role == "user" else "Prepixi"
            text = msg.text if len(msg.text) <= 1500 else msg.text[:1500] + "…"
            lines.append(f"{speaker}: {text}")
        lines.append(
            "\nProduce the single updated summary incorporating both the "
            "existing summary and the new messages."
        )
        return await self._gemini.generate_text(_SUMMARY_SYSTEM_PROMPT, "\n".join(lines))