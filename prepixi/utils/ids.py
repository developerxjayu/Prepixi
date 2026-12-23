"""Helpers for generating safe identifiers."""

from __future__ import annotations

import secrets
import time


def new_draft_id() -> int:
    """Generate a unique non-zero 63-bit Telegram draft identifier.

    Telegram requires draft_id to be a non-zero integer.  We combine a
    timestamp component with randomness so ids differ across processes and
    restarts, and stay within signed 64-bit range.
    """
    ts_part = (int(time.time() * 1000) & 0x3FFF_FFFF_FFFF) << 20
    rand_part = secrets.randbelow(1 << 20)
    draft_id = ts_part | rand_part | 1
    return draft_id


def safe_filename(user_id: int, extension: str) -> str:
    """Build a generated, traversal-safe filename under a user directory."""
    ext = "".join(ch for ch in extension if ch.isalnum() or ch == ".")[:12].lower()
    return f"{user_id}_{secrets.token_hex(8)}{ext}"