"""Permanent per-user memory (separate from rolling summaries).

After a completed assistant turn, a separate controlled Gemini call extracts
candidate durable facts (preferred name, language, response style,
interests, projects, tech choices, decisions, stable preferences).  Every
candidate is validated before saving:

* category must be on an allowlist,
* key must be a short slug,
* value length is capped,
* anything that looks like a secret (API keys, passwords, auth codes,
  payment card data) is REJECTED and never stored,
* duplicates merge by (user_id, category, key); changed facts update in
  place; contradicted facts are marked stale, never duplicated.

Memories belong to exactly one Telegram user; there is no shared namespace.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from ..database.db import Database, Memory
from .gemini import GeminiService

logger = logging.getLogger(__name__)

MEMORY_CATEGORIES = frozenset(
    {
        "name",          # preferred name / how to address the user
        "language",      # preferred language
        "style",         # preferred response style / personality
        "interests",     # long-running interests
        "projects",      # ongoing projects
        "tech",          # project technology choices
        "decisions",     # important decisions
        "preferences",   # other stable preferences
    }
)

_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_.:-]{0,63}$")
_MAX_VALUE_CHARS = 400

# Secret-ish patterns that must never be stored.
_SECRET_PATTERNS = [
    re.compile(r"\b(sk|pk|api|key|tok)[-_][A-Za-z0-9_\-]{8,}\b", re.I),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{10,}\b", re.I),
    re.compile(r"\b(?:password|passwd|pwd)\s*[:=]\s*\S+", re.I),
    re.compile(r"(?:\d[ -]?){13,19}\d"),  # payment card numbers (spaced/dashed)
    re.compile(r"\b[A-Za-z0-9+/]{40,}={0,2}\b"),  # long opaque tokens
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"),  # Google API keys
    re.compile(r"\bfc-[A-Za-z0-9]{10,}\b"),  # Firecrawl keys
    re.compile(r"\b\d{6}\b\s*(?:code|otp|pin)\b|(?:code|otp|pin)\s*:?\s*\b\d{6}\b", re.I),
]

_EXTRACTION_SYSTEM_PROMPT = (
    "You extract DURABLE facts about a user from a conversation so an AI "
    "assistant can remember them across chats. Only extract clearly useful, "
    "stable facts: preferred name, language preference, preferred response "
    "style, long-term interests, projects, technology choices, important "
    "decisions, stable preferences. NEVER extract secrets, passwords, API "
    "keys, codes, card data, or highly sensitive personal data. If there is "
    "nothing durable, return an empty list. Respond with ONLY a JSON object:"
    ' {"memories": [{"category": <cat>, "key": <slug>, "value": <fact>,'
    ' "confidence": <0..1>}], "stale_keys": [<keys no longer true>]}\n'
    f"Allowed categories: {', '.join(sorted(MEMORY_CATEGORIES))}. "
    "Keys are short lowercase slugs like 'preferred_name', 'main_language', "
    "'editor_preference'."
)


@dataclass(frozen=True)
class MemoryCandidate:
    category: str
    key: str
    value: str
    confidence: float


def looks_like_secret(text: str) -> bool:
    """True when the text contains something that must never be stored."""
    return any(p.search(text) for p in _SECRET_PATTERNS)


def validate_candidate(raw: dict) -> MemoryCandidate | None:
    """Validate one model-produced candidate; None when rejected."""
    if not isinstance(raw, dict):
        return None
    category = str(raw.get("category") or "").strip().lower()
    key = str(raw.get("key") or "").strip().lower()
    value = str(raw.get("value") or "").strip()
    if category not in MEMORY_CATEGORIES:
        return None
    if not _KEY_RE.match(key):
        return None
    if not value or len(value) > _MAX_VALUE_CHARS:
        return None
    if looks_like_secret(value) or looks_like_secret(key):
        logger.info("Rejected memory candidate for key %r: secret-like content", key)
        return None
    try:
        confidence = float(raw.get("confidence", 0.8))
    except (TypeError, ValueError):
        confidence = 0.8
    confidence = max(0.0, min(confidence, 1.0))
    return MemoryCandidate(category, key, value, confidence)


class PermanentMemory:
    """Extraction + persistence of per-user durable memories."""

    def __init__(self, db: Database, gemini: GeminiService) -> None:
        self._db = db
        self._gemini = gemini

    # ------------------------------------------------------------------
    def format_memories_section(self, memories: list[Memory]) -> str:
        """Render active memories for the system instruction."""
        if not memories:
            return ""
        lines = ["Permanent memory about this user (trusted, may be outdated):"]
        for m in memories:
            lines.append(f"- [{m.category}/{m.key}] {m.value}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    async def extract_and_store(self, user_id: int, recent_text: str) -> int:
        """Run one controlled extraction pass; returns stored candidate count.

        Failures are logged and swallowed — memory extraction must never
        break the conversation.
        """
        if not recent_text.strip():
            return 0
        existing = await self._db.get_memories(user_id)
        existing_lines = (
            "\n".join(f"- [{m.category}/{m.key}] {m.value}" for m in existing)
            or "(none yet)"
        )
        prompt = (
            f"Existing memories:\n{existing_lines}\n\n"
            "Conversation excerpt:\n"
            f"{recent_text[:6000]}\n\n"
            "Extract durable updates. Use 'stale_keys' for existing keys that "
            "are no longer true (they will be marked stale, not deleted)."
        )
        try:
            raw = await self._gemini.generate_text(_EXTRACTION_SYSTEM_PROMPT, prompt)
            payload = _parse_json_object(raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Memory extraction failed for user %s: %s", user_id, exc)
            return 0
        if payload is None:
            return 0

        stored = 0
        for item in payload.get("memories") or []:
            candidate = validate_candidate(item)
            if candidate is None:
                continue
            await self._db.upsert_memory(
                user_id,
                candidate.category,
                candidate.key,
                candidate.value,
                confidence=candidate.confidence,
            )
            stored += 1
        for stale_key in payload.get("stale_keys") or []:
            key = str(stale_key).strip().lower()
            if key:
                await self._db.mark_memory_stale(user_id, key)
        if stored:
            logger.info("Stored %d memory candidates for user %s", stored, user_id)
        return stored


def _parse_json_object(text: str) -> dict | None:
    """Parse the model's JSON output tolerantly (fences, stray prose)."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text.strip())
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            return None
    return None