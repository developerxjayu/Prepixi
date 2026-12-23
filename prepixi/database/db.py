"""SQLite persistence layer for Prepixi.

Schema (all reads/writes scoped by Telegram user id):

* ``users``                  — one row per Telegram user
* ``messages``               — chronological conversation archive
* ``conversation_summaries`` — one rolling summary per user (50/40/10)
* ``user_memories``          — permanent per-user memory records
* ``tool_events``            — audit trail of model tool calls/results

The full archive is kept; compaction only moves the model-context window.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import aiosqlite

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS users (
    user_id       INTEGER PRIMARY KEY,
    chat_id       INTEGER NOT NULL,
    username      TEXT,
    first_name    TEXT,
    last_name     TEXT,
    language_code TEXT,
    first_seen_at REAL NOT NULL,
    last_seen_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id            INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    role               TEXT    NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    text               TEXT    NOT NULL DEFAULT '',
    is_internal        INTEGER NOT NULL DEFAULT 0,
    telegram_message_id INTEGER,
    created_at         REAL    NOT NULL,
    metadata           TEXT    NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_messages_user_created
    ON messages (user_id, id);

CREATE TABLE IF NOT EXISTS conversation_summaries (
    user_id            INTEGER PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
    summary_text       TEXT    NOT NULL,
    covered_upto_id    INTEGER NOT NULL DEFAULT 0,
    summarized_count   INTEGER NOT NULL DEFAULT 0,
    updated_at         REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS user_memories (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    category    TEXT    NOT NULL,
    key         TEXT    NOT NULL,
    value       TEXT    NOT NULL,
    confidence  REAL    NOT NULL DEFAULT 0.8,
    source      TEXT    NOT NULL DEFAULT 'model',
    status      TEXT    NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'stale')),
    created_at  REAL    NOT NULL,
    updated_at  REAL    NOT NULL,
    UNIQUE (user_id, category, key)
);
CREATE INDEX IF NOT EXISTS idx_memories_user_status
    ON user_memories (user_id, status);

CREATE TABLE IF NOT EXISTS tool_events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    tool_name    TEXT    NOT NULL,
    arguments    TEXT    NOT NULL DEFAULT '{}',
    ok           INTEGER NOT NULL DEFAULT 1,
    error        TEXT,
    created_at   REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tool_events_user
    ON tool_events (user_id, created_at);

CREATE TABLE IF NOT EXISTS processed_updates (
    update_id    INTEGER PRIMARY KEY,
    processed_at REAL NOT NULL
);
"""


def _now() -> float:
    return time.time()


@dataclass(frozen=True)
class Message:
    id: int
    user_id: int
    role: str
    text: str
    is_internal: bool
    telegram_message_id: int | None
    created_at: float
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ConversationSummary:
    user_id: int
    summary_text: str
    covered_upto_id: int
    summarized_count: int
    updated_at: float


@dataclass(frozen=True)
class Memory:
    id: int
    user_id: int
    category: str
    key: str
    value: str
    confidence: float
    status: str
    updated_at: float


def _row_to_message(row: aiosqlite.Row) -> Message:
    return Message(
        id=row["id"],
        user_id=row["user_id"],
        role=row["role"],
        text=row["text"],
        is_internal=bool(row["is_internal"]),
        telegram_message_id=row["telegram_message_id"],
        created_at=row["created_at"],
        metadata=json.loads(row["metadata"] or "{}"),
    )


class Database:
    """Thin async wrapper around aiosqlite with per-user scoping."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._db: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self._db = await aiosqlite.connect(self.path)
        self._db.row_factory = aiosqlite.Row
        await self._db.executescript(_SCHEMA)
        await self._db.commit()

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("Database is not connected")
        return self._db

    # -- updates idempotency ---------------------------------------------
    async def is_update_processed(self, update_id: int) -> bool:
        async with self.db.execute(
            "SELECT 1 FROM processed_updates WHERE update_id = ?", (update_id,)
        ) as cur:
            return await cur.fetchone() is not None

    async def mark_update_processed(self, update_id: int) -> None:
        await self.db.execute(
            "INSERT OR IGNORE INTO processed_updates (update_id, processed_at) "
            "VALUES (?, ?)",
            (update_id, _now()),
        )
        await self.db.commit()

    # -- users --------------------------------------------------------------
    async def upsert_user(
        self,
        user_id: int,
        chat_id: int,
        username: str | None = None,
        first_name: str | None = None,
        last_name: str | None = None,
        language_code: str | None = None,
    ) -> None:
        now = _now()
        await self.db.execute(
            """
            INSERT INTO users (user_id, chat_id, username, first_name, last_name,
                               language_code, first_seen_at, last_seen_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                chat_id = excluded.chat_id,
                username = excluded.username,
                first_name = excluded.first_name,
                last_name = excluded.last_name,
                language_code = COALESCE(excluded.language_code, language_code),
                last_seen_at = excluded.last_seen_at
            """,
            (user_id, chat_id, username, first_name, last_name, language_code, now, now),
        )
        await self.db.commit()

    # -- messages -------------------------------------------------------------
    async def add_message(
        self,
        user_id: int,
        role: str,
        text: str,
        *,
        is_internal: bool = False,
        telegram_message_id: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Message:
        """Insert a message and return it. Must run under the user's lock."""
        cur = await self.db.execute(
            """
            INSERT INTO messages (user_id, role, text, is_internal,
                                  telegram_message_id, created_at, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                role,
                text,
                int(is_internal),
                telegram_message_id,
                _now(),
                json.dumps(metadata or {}, ensure_ascii=False),
            ),
        )
        await self.db.commit()
        msg_id = cur.lastrowid
        assert msg_id is not None
        return Message(
            id=msg_id,
            user_id=user_id,
            role=role,
            text=text,
            is_internal=is_internal,
            telegram_message_id=telegram_message_id,
            created_at=_now(),
            metadata=metadata or {},
        )

    async def count_visible_messages(
        self, user_id: int, *, after_id: int = 0
    ) -> int:
        """Count non-internal conversational messages (the 50/40/10 counter).

        With ``after_id`` the count is scoped to messages not yet covered by
        the rolling summary (everything after that message id).
        """
        async with self.db.execute(
            "SELECT COUNT(*) AS n FROM messages "
            "WHERE user_id = ? AND id > ? AND is_internal = 0 "
            "AND role IN ('user','assistant')",
            (user_id, after_id),
        ) as cur:
            row = await cur.fetchone()
            return int(row["n"]) if row else 0

    async def get_messages_since(
        self, user_id: int, after_id: int, *, limit: int | None = None
    ) -> list[Message]:
        """Chronological visible+internal messages after ``after_id``.

        Internal synthetic messages (e.g. the /start seed) are included so
        the model sees context, but they never count toward compaction.
        """
        query = (
            "SELECT * FROM messages WHERE user_id = ? AND id > ? "
            "ORDER BY id ASC"
        )
        params: list[Any] = [user_id, after_id]
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        async with self.db.execute(query, params) as cur:
            return [_row_to_message(r) for r in await cur.fetchall()]

    async def get_recent_visible_messages(
        self, user_id: int, limit: int, after_id: int = 0
    ) -> list[Message]:
        """Most recent visible messages for a user, oldest first."""
        async with self.db.execute(
            "SELECT * FROM messages WHERE user_id = ? AND id > ? "
            "AND is_internal = 0 AND role IN ('user','assistant') "
            "ORDER BY id DESC LIMIT ?",
            (user_id, after_id, limit),
        ) as cur:
            rows = await cur.fetchall()
            return [_row_to_message(r) for r in reversed(rows)]

    async def get_messages_for_summary(
        self, user_id: int, after_id: int, count: int
    ) -> list[Message]:
        """The next ``count`` visible messages after ``after_id``, oldest first."""
        async with self.db.execute(
            "SELECT * FROM messages WHERE user_id = ? AND id > ? "
            "AND is_internal = 0 AND role IN ('user','assistant') "
            "ORDER BY id ASC LIMIT ?",
            (user_id, after_id, count),
        ) as cur:
            return [_row_to_message(r) for r in await cur.fetchall()]

    # -- summaries ---------------------------------------------------------
    async def get_summary(self, user_id: int) -> ConversationSummary | None:
        async with self.db.execute(
            "SELECT * FROM conversation_summaries WHERE user_id = ?", (user_id,)
        ) as cur:
            row = await cur.fetchone()
            if row is None:
                return None
            return ConversationSummary(
                user_id=row["user_id"],
                summary_text=row["summary_text"],
                covered_upto_id=row["covered_upto_id"],
                summarized_count=row["summarized_count"],
                updated_at=row["updated_at"],
            )

    async def save_summary(
        self,
        user_id: int,
        summary_text: str,
        covered_upto_id: int,
        summarized_count: int,
    ) -> None:
        """Atomically replace the rolling summary (single row per user)."""
        await self.db.execute(
            """
            INSERT INTO conversation_summaries
                (user_id, summary_text, covered_upto_id, summarized_count, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                summary_text = excluded.summary_text,
                covered_upto_id = excluded.covered_upto_id,
                summarized_count = excluded.summarized_count,
                updated_at = excluded.updated_at
            """,
            (user_id, summary_text, covered_upto_id, summarized_count, _now()),
        )
        await self.db.commit()

    # -- permanent memory ---------------------------------------------------
    async def upsert_memory(
        self,
        user_id: int,
        category: str,
        key: str,
        value: str,
        *,
        confidence: float = 0.8,
        source: str = "model",
    ) -> None:
        now = _now()
        await self.db.execute(
            """
            INSERT INTO user_memories
                (user_id, category, key, value, confidence, source, status,
                 created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?)
            ON CONFLICT(user_id, category, key) DO UPDATE SET
                value = excluded.value,
                confidence = excluded.confidence,
                status = 'active',
                updated_at = excluded.updated_at
            """,
            (user_id, category, key, value, confidence, source, now, now),
        )
        await self.db.commit()

    async def mark_memory_stale(self, user_id: int, key: str) -> None:
        await self.db.execute(
            "UPDATE user_memories SET status = 'stale', updated_at = ? "
            "WHERE user_id = ? AND key = ?",
            (_now(), user_id, key),
        )
        await self.db.commit()

    async def get_memories(self, user_id: int, *, include_stale: bool = False) -> list[Memory]:
        query = "SELECT * FROM user_memories WHERE user_id = ?"
        if not include_stale:
            query += " AND status = 'active'"
        query += " ORDER BY category, key"
        async with self.db.execute(query, (user_id,)) as cur:
            rows = await cur.fetchall()
            return [
                Memory(
                    id=r["id"],
                    user_id=r["user_id"],
                    category=r["category"],
                    key=r["key"],
                    value=r["value"],
                    confidence=r["confidence"],
                    status=r["status"],
                    updated_at=r["updated_at"],
                )
                for r in rows
            ]

    async def delete_user_data(self, user_id: int) -> None:
        """Administrator maintenance hook (local script only, not a bot command)."""
        for table in (
            "messages",
            "conversation_summaries",
            "user_memories",
            "tool_events",
        ):
            await self.db.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,))
        await self.db.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
        await self.db.commit()

    # -- tool audit ------------------------------------------------------
    async def record_tool_event(
        self,
        user_id: int,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        ok: bool = True,
        error: str | None = None,
    ) -> None:
        await self.db.execute(
            "INSERT INTO tool_events (user_id, tool_name, arguments, ok, error, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (
                user_id,
                tool_name,
                json.dumps(arguments, ensure_ascii=False)[:2000],
                int(ok),
                (error or None) and str(error)[:500],
                _now(),
            ),
        )
        await self.db.commit()