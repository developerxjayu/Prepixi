"""Acceptance 8: permanent memory isolation and secret rejection."""

from __future__ import annotations

import json

import pytest

from prepixi.config import Config
from prepixi.database.db import Database
from prepixi.services.gemini import GeminiService
from prepixi.services.memory import (
    PermanentMemory,
    validate_candidate,
    looks_like_secret,
)


async def test_memory_isolated_per_user(db: Database):
    mem = PermanentMemory(db, gemini=None)  # type: ignore[arg-type]
    await db.upsert_user(1, 1)
    await db.upsert_user(2, 2)
    await db.upsert_memory(1, "name", "preferred_name", "Sam")
    await db.upsert_memory(2, "name", "preferred_name", "Alex")

    m1 = await db.get_memories(1)
    m2 = await db.get_memories(2)
    assert [m.value for m in m1] == ["Sam"]
    assert [m.value for m in m2] == ["Alex"]
    # Section rendering only contains this user's memories.
    section = mem.format_memories_section(m1)
    assert "Sam" in section and "Alex" not in section


async def test_duplicate_merges_and_stale_marked(db: Database):
    await db.upsert_user(1, 1)
    await db.upsert_memory(1, "language", "main_language", "English")
    await db.upsert_memory(1, "language", "main_language", "Spanish")  # update
    mems = await db.get_memories(1)
    assert len(mems) == 1 and mems[0].value == "Spanish"

    await db.mark_memory_stale(1, "main_language")
    assert await db.get_memories(1) == []
    stale = await db.get_memories(1, include_stale=True)
    assert len(stale) == 1 and stale[0].status == "stale"


def test_secret_rejection():
    assert looks_like_secret("password: hunter2")
    assert looks_like_secret("AIzaSy" + "A" * 33)
    assert looks_like_secret("fc-" + "b" * 20)
    assert looks_like_secret("4111 1111 1111 1111")
    assert not looks_like_secret("I like hiking in the Alps")


def test_candidate_validation():
    assert validate_candidate({"category": "projects", "key": "main_app",
                               "value": "Building a habit tracker"}) is not None
    # Unknown category rejected
    assert validate_candidate({"category": "secrets", "key": "k", "value": "v"}) is None
    # Secret value rejected
    assert validate_candidate({"category": "preferences", "key": "k",
                               "value": "token ghp_" + "x" * 36}) is None
    # Oversized value rejected
    assert validate_candidate({"category": "preferences", "key": "k",
                               "value": "x" * 5000}) is None


async def test_extraction_stores_valid_only(db: Database, ):
    class FakeGeminiText:
        async def generate_text(self, system_instruction, prompt):
            return json.dumps(
                {
                    "memories": [
                        {"category": "name", "key": "preferred_name",
                         "value": "Call me Sam", "confidence": 0.9},
                        {"category": "not_a_category", "key": "x", "value": "y"},
                        {"category": "style", "key": "tone",
                         "value": "password: abc123"},
                    ],
                    "stale_keys": ["old_key"],
                }
            )

    await db.upsert_user(1, 1)
    await db.upsert_memory(1, "misc", "old_key", "outdated fact")
    cfg = Config(gemini_api_key="k")
    mem = PermanentMemory(db, GeminiService(cfg))
    mem._gemini = FakeGeminiText()  # type: ignore[attr-defined]

    stored = await mem.extract_and_store(1, "User: Call me Sam please.")
    assert stored == 1  # only the valid, non-secret candidate stored
    mems = await db.get_memories(1)
    assert [m.key for m in mems] == ["preferred_name"]
    # stale key marked, not duplicated
    old = await db.get_memories(1, include_stale=True)
    by_key = {m.key: m.status for m in old}
    assert by_key["old_key"] == "stale"


async def test_extraction_failure_is_swallowed(db: Database):
    class ExplodingGemini:
        async def generate_text(self, system_instruction, prompt):
            raise RuntimeError("boom")

    await db.upsert_user(1, 1)
    cfg = Config(gemini_api_key="k")
    mem = PermanentMemory(db, GeminiService(cfg))
    mem._gemini = ExplodingGemini()  # type: ignore[attr-defined]
    assert await mem.extract_and_store(1, "anything") == 0