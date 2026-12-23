"""Parsing of raw Telegram Bot API updates.

Prepixi long-polls the official HTTP API directly (see README: the current
aiogram release cannot parse the Bot API 10.5 ``stopped_message_generation``
update type, and the spec prefers a small tested raw client over waiting for
library wrappers).  This module converts raw update dicts into small typed
structures; unknown fields are ignored, never crash.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PhotoSize:
    file_id: str
    file_unique_id: str = ""
    width: int = 0
    height: int = 0
    file_size: int | None = None


@dataclass(frozen=True)
class DocumentInfo:
    file_id: str
    file_name: str = ""
    mime_type: str = ""
    file_size: int | None = None


@dataclass(frozen=True)
class IncomingMessage:
    """A private-chat message from a user."""

    update_id: int
    user_id: int
    chat_id: int
    message_id: int
    text: str = ""
    caption: str = ""
    photos: list[PhotoSize] = field(default_factory=list)
    document: DocumentInfo | None = None
    # Audio/video/voice present but NOT natively supported by Gemma 4 31B.
    has_unsupported_media: bool = False
    username: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    language_code: str | None = None
    is_private: bool = True

    @property
    def display_text(self) -> str:
        return (self.text or self.caption or "").strip()


@dataclass(frozen=True)
class StopGenerationEvent:
    """``stopped_message_generation`` update: user pressed Telegram's stop."""

    update_id: int
    chat_id: int
    draft_id: int


ParsedUpdate = IncomingMessage | StopGenerationEvent


def parse_update(update: dict) -> ParsedUpdate | None:
    """Parse one raw update dict; None when nothing actionable is present."""
    if not isinstance(update, dict):
        return None
    update_id = int(update.get("update_id") or 0)

    stop = update.get("stopped_message_generation")
    if isinstance(stop, dict):
        chat = stop.get("chat") or {}
        draft_id = stop.get("draft_id")
        chat_id = chat.get("id")
        if chat_id is not None and draft_id is not None:
            return StopGenerationEvent(
                update_id=update_id, chat_id=int(chat_id), draft_id=int(draft_id)
            )
        return None

    message = update.get("message")
    if not isinstance(message, dict):
        return None

    chat = message.get("chat") or {}
    sender = message.get("from") or {}
    chat_id = chat.get("id")
    user_id = sender.get("id") or chat_id
    if chat_id is None or user_id is None:
        return None

    photos: list[PhotoSize] = []
    for raw in message.get("photo") or []:
        if isinstance(raw, dict) and raw.get("file_id"):
            photos.append(
                PhotoSize(
                    file_id=str(raw["file_id"]),
                    file_unique_id=str(raw.get("file_unique_id") or ""),
                    width=int(raw.get("width") or 0),
                    height=int(raw.get("height") or 0),
                    file_size=raw.get("file_size"),
                )
            )

    document = None
    raw_doc = message.get("document")
    if isinstance(raw_doc, dict) and raw_doc.get("file_id"):
        document = DocumentInfo(
            file_id=str(raw_doc["file_id"]),
            file_name=str(raw_doc.get("file_name") or ""),
            mime_type=str(raw_doc.get("mime_type") or ""),
            file_size=raw_doc.get("file_size"),
        )

    unsupported = any(
        isinstance(message.get(kind), dict)
        for kind in ("voice", "audio", "video", "video_note", "animation")
    )

    return IncomingMessage(
        update_id=update_id,
        user_id=int(user_id),
        chat_id=int(chat_id),
        message_id=int(message.get("message_id") or 0),
        text=str(message.get("text") or ""),
        caption=str(message.get("caption") or ""),
        photos=photos,
        document=document,
        has_unsupported_media=unsupported,
        username=sender.get("username"),
        first_name=sender.get("first_name"),
        last_name=sender.get("last_name"),
        language_code=sender.get("language_code"),
        is_private=chat.get("type") == "private",
    )