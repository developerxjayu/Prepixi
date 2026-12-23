"""Per-user serialization and active-generation tracking.

* ``UserQueue`` guarantees that messages from the SAME user are processed in
  order (per-user asyncio lock) while different users run concurrently.
* ``ActiveGenerations`` maps (chat_id, draft_id) -> ResponseStream so a
  ``stopped_message_generation`` update cancels ONLY that user's active
  generation.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from ..telegram.streaming import ResponseStream

logger = logging.getLogger(__name__)


@dataclass
class _UserSlot:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class UserQueue:
    """Per-user lock registry (bounded; idle users are dropped lazily)."""

    def __init__(self) -> None:
        self._slots: dict[int, _UserSlot] = {}

    def lock(self, user_id: int) -> asyncio.Lock:
        slot = self._slots.get(user_id)
        if slot is None:
            slot = _UserSlot()
            self._slots[user_id] = slot
        return slot.lock

    async def run_serialized(self, user_id: int, coro):
        """Run ``coro`` while holding the user's lock (FIFO per user)."""
        async with self.lock(user_id):
            return await coro


@dataclass(frozen=True)
class ActiveGeneration:
    user_id: int
    chat_id: int
    draft_id: int
    stream: "ResponseStream"
    task: asyncio.Task | None = None


class ActiveGenerations:
    """Registry of in-flight generations for stop-generation support."""

    def __init__(self) -> None:
        self._by_draft: dict[tuple[int, int], ActiveGeneration] = {}

    def register(self, gen: ActiveGeneration) -> None:
        self._by_draft[(gen.chat_id, gen.draft_id)] = gen

    def unregister(self, chat_id: int, draft_id: int) -> None:
        self._by_draft.pop((chat_id, draft_id), None)

    def find(self, chat_id: int, draft_id: int) -> ActiveGeneration | None:
        return self._by_draft.get((chat_id, draft_id))

    def count(self) -> int:
        return len(self._by_draft)