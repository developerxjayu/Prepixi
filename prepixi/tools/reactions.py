"""Optional Telegram reaction tool.

Exposes ``react_to_user_message`` so the model can react to the user's
current message when socially appropriate.  The model only chooses an emoji
from a small allowlist; chat id and message id are ALWAYS injected by the
executor from trusted Telegram update data.  Failures are silent — a failed
reaction must never fail the main response.

Per current Telegram docs: non-Premium bots can set at most one reaction per
message and cannot use paid/custom reactions.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .registry import RequestContext, ToolOutcome, ToolRegistry, ToolSpec

if TYPE_CHECKING:  # pragma: no cover
    from ..telegram.raw_api import RawTelegramClient

logger = logging.getLogger(__name__)

ALLOWED_REACTIONS: frozenset[str] = frozenset(
    {"👍", "❤️", "😂", "🤔", "🎉", "👀"}
)


def register_reaction_tool(
    registry: ToolRegistry, client: "RawTelegramClient | None"
) -> None:
    """Register ``react_to_user_message`` (best-effort, never fatal)."""

    async def _react(ctx: RequestContext, args: dict) -> ToolOutcome:
        emoji = args.get("emoji")
        if not isinstance(emoji, str) or emoji not in ALLOWED_REACTIONS:
            allowed = ", ".join(sorted(ALLOWED_REACTIONS))
            return ToolOutcome(
                ok=False,
                error=f"Only these reactions are allowed: {allowed}",
            )
        if client is None or ctx.chat_id is None or ctx.message_id is None:
            # No context (or no client): silently succeed, never break chat.
            return ToolOutcome(ok=True, result={"note": "Reaction skipped."})
        try:
            await client.set_message_reaction(ctx.chat_id, ctx.message_id, emoji)
            return ToolOutcome(ok=True, result={"reacted": emoji})
        except Exception as exc:  # noqa: BLE001 — reaction failures are silent
            logger.debug("Reaction %s failed silently: %s", emoji, exc)
            return ToolOutcome(ok=True, result={"note": "Reaction unavailable."})

    registry.register(
        ToolSpec(
            name="react_to_user_message",
            description=(
                "Optionally react to the user's CURRENT message with ONE "
                "simple emoji when it is socially appropriate (celebration, "
                "funny, acknowledgment). Use rarely; never as a substitute "
                "for a written answer. The target message is chosen "
                "automatically."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "emoji": {
                        "type": "string",
                        "enum": sorted(ALLOWED_REACTIONS),
                        "description": "One allowed emoji reaction.",
                    }
                },
                "required": ["emoji"],
            },
        ),
        _react,
    )