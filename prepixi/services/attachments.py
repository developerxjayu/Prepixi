"""Attachment download and normalization.

Supported model inputs (do NOT overclaim — Gemma 4 31B natively takes
**text and image** only):

* Photos and image documents  -> image bytes (+MIME) for the model,
  resized with Pillow only when necessary (dimension/pixel caps).
* Text-like documents (TXT, Markdown, DOCX, PDF) -> extracted text passed
  to the model as text. PDF pages are capped; extraction libraries are
  optional dependencies and degrade with a clear note.
* Audio / video / voice notes -> NOT sent as native multimodal input.
  A clear, friendly unsupported-input note is returned instead (an optional
  transcription adapter can be added later, disabled unless configured).

Safety:
* Files stream to per-user directories with GENERATED filenames — never
  user-supplied paths (no traversal possible).
* Hard size caps (MAX_UPLOAD_MB) are enforced during download.
* Nothing is silently discarded: every attachment produces a user-facing
  note describing what could or could not be processed.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path

from ..config import Config
from ..telegram.raw_api import RawTelegramClient
from ..utils.errors import TelegramAPIError
from ..utils.ids import safe_filename

logger = logging.getLogger(__name__)

IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp", "image/heic", "image/heif"}
TEXT_DOC_MIMES = {
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/x-markdown": ".md",
}
TEXT_DOC_EXTENSIONS = {".txt", ".md", ".markdown", ".text"}
def _display_name(file_name: str) -> str:
    """Strip any path components from a user-supplied filename.

    Only used for display/prompt labels; on-disk names are always generated
    by ``safe_filename``.  Removes traversal segments defensively.
    """
    name = (file_name or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = name.replace("..", "")
    return name.strip()[:120]


AUDIO_VIDEO_NOTE = (
    "I can't directly analyze audio or video messages — the Gemma 4 31B "
    "model I run on accepts text and images. You can send the text, or a "
    "screenshot/image from the media, and I'll help from there."
)

_MAX_TEXT_DOC_CHARS = 60_000  # keep context bounded


@dataclass(frozen=True)
class ProcessedAttachment:
    """Outcome of processing one Telegram attachment."""

    kind: str  # "image" | "text" | "note"
    ok: bool
    filename: str
    note: str  # user-facing explanation (never empty for failures)
    data: bytes | None = None  # image bytes
    mime: str | None = None  # image MIME
    text: str | None = None  # extracted document text


class AttachmentProcessor:
    """Downloads and normalizes user attachments for the model."""

    def __init__(self, client: RawTelegramClient, config: Config) -> None:
        self._client = client
        self._config = config
        self._base_dir = Path(config.database_path).parent / "attachments"

    def _user_dir(self, user_id: int) -> Path:
        # Generated per-user directory; user id is numeric so no traversal.
        path = self._base_dir / str(int(user_id))
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ------------------------------------------------------------------
    async def process_file(
        self,
        user_id: int,
        file_id: str,
        *,
        file_name: str = "",
        mime_type: str = "",
        file_size: int | None = None,
        is_photo: bool = False,
        caption: str = "",
    ) -> ProcessedAttachment:
        """Process one attachment (photo, image doc, or document)."""
        max_bytes = self._config.max_upload_bytes
        if file_size is not None and file_size > max_bytes:
            return ProcessedAttachment(
                kind="note",
                ok=False,
                filename=file_name,
                note=(
                    f"'{file_name or 'file'}' is too large "
                    f"({file_size // (1024 * 1024)} MB). The limit is "
                    f"{self._config.max_upload_mb} MB."
                ),
            )

        mime = (mime_type or "").lower().split(";")[0].strip()
        # Decide the category BEFORE downloading big binaries.
        ext = Path(file_name).suffix.lower() if file_name else ""
        if is_photo or mime in IMAGE_MIMES or (ext in {".jpg", ".jpeg", ".png", ".webp"} and not mime):
            return await self._process_image(user_id, file_id, file_name, mime)
        if mime in TEXT_DOC_MIMES or ext in TEXT_DOC_EXTENSIONS:
            return await self._process_text_document(user_id, file_id, file_name, mime)
        if mime == "application/pdf" or ext == ".pdf":
            return await self._process_pdf(user_id, file_id, file_name)
        if ext == ".docx" or mime == (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ):
            return await self._process_docx(user_id, file_id, file_name)
        if mime.startswith(("audio/", "video/")) or ext in {
            ".ogg", ".mp3", ".wav", ".mp4", ".webm", ".mov", ".voice",
        }:
            return ProcessedAttachment(
                kind="note", ok=False, filename=file_name, note=AUDIO_VIDEO_NOTE
            )
        return ProcessedAttachment(
            kind="note",
            ok=False,
            filename=file_name,
            note=(
                f"I couldn't process '{file_name or 'this file'}' "
                f"({mime or 'unknown type'}). Supported: images, and text "
                "documents (TXT, Markdown, DOCX, PDF)."
            ),
        )

    # ------------------------------------------------------------------
    async def _download(self, user_id: int, file_id: str, ext: str) -> tuple[bytes, str]:
        file_info = await self._client.get_file(file_id)
        file_path = file_info.get("file_path")
        if not file_path:
            raise TelegramAPIError("Telegram returned no file path")
        filename = safe_filename(user_id, ext or ".bin")
        dest = self._user_dir(user_id) / filename
        await self._client.download_file(
            file_path, str(dest), max_bytes=self._config.max_upload_bytes
        )
        data = dest.read_bytes()
        try:
            dest.unlink(missing_ok=True)  # don't retain user files longer than needed
        except OSError:
            pass
        return data, filename

    # ------------------------------------------------------------------
    async def _process_image(
        self, user_id: int, file_id: str, file_name: str, mime: str
    ) -> ProcessedAttachment:
        try:
            data, filename = await self._download(user_id, file_id, ".img")
        except TelegramAPIError as exc:
            return ProcessedAttachment(
                kind="note", ok=False, filename=file_name,
                note=f"I couldn't download that image: {exc}",
            )
        data, mime = self._normalize_image(data, mime)
        if data is None:
            return ProcessedAttachment(
                kind="note", ok=False, filename=file_name,
                note="That image could not be read or is in an unsupported format.",
            )
        return ProcessedAttachment(
            kind="image", ok=True, filename=filename,
            note="Image received and sent to the model.",
            data=data, mime=mime,
        )

    def _normalize_image(self, data: bytes, mime: str) -> tuple[bytes | None, str]:
        """Validate with Pillow; resize only when necessary."""
        try:
            from PIL import Image
        except ImportError:
            # Pillow missing: pass bytes through if MIME is known.
            return (data, mime) if mime in IMAGE_MIMES else (None, mime)
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception:  # noqa: BLE001 — corrupt/unknown image
            return None, mime
        fmt = (img.format or "").lower()
        fmt_map = {"jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
        out_mime = fmt_map.get(fmt, mime if mime in IMAGE_MIMES else "image/jpeg")
        max_dim = self._config.max_image_pixels
        if img.width > max_dim or img.height > max_dim:
            img.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        save_fmt = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
        try:
            img.convert("RGB" if out_mime == "image/jpeg" else None).save(
                buf, save_fmt.get(out_mime, "JPEG")
            )
            return buf.getvalue(), out_mime
        except Exception:  # noqa: BLE001
            img.save(buf, "JPEG")
            return buf.getvalue(), "image/jpeg"

    # ------------------------------------------------------------------
    async def _process_text_document(
        self, user_id: int, file_id: str, file_name: str, mime: str
    ) -> ProcessedAttachment:
        ext = TEXT_DOC_MIMES.get(mime) or (Path(file_name).suffix.lower() or ".txt")
        try:
            data, filename = await self._download(user_id, file_id, ext)
        except TelegramAPIError as exc:
            return ProcessedAttachment(
                kind="note", ok=False, filename=file_name,
                note=f"I couldn't download that document: {exc}",
            )
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text = data.decode("latin-1")
            except Exception:  # noqa: BLE001
                return ProcessedAttachment(
                    kind="note", ok=False, filename=file_name,
                    note="That text document uses an encoding I can't read.",
                )
        text = text.strip()
        if not text:
            return ProcessedAttachment(
                kind="note", ok=False, filename=file_name,
                note="That document appears to be empty.",
            )
        safe_name = _display_name(file_name) or filename
        return ProcessedAttachment(
            kind="text", ok=True, filename=safe_name,
            note=f"Read '{safe_name}' as text.",
            text=text[:_MAX_TEXT_DOC_CHARS],
        )

    # ------------------------------------------------------------------
    async def _process_pdf(self, user_id: int, file_id: str, file_name: str) -> ProcessedAttachment:
        try:
            import fitz  # PyMuPDF (optional dependency)
        except ImportError:
            return ProcessedAttachment(
                kind="note", ok=False, filename=file_name,
                note=(
                    "PDF support isn't installed on this server (PyMuPDF "
                    "missing). Send the text or screenshots instead."
                ),
            )
        try:
            data, filename = await self._download(user_id, file_id, ".pdf")
        except TelegramAPIError as exc:
            return ProcessedAttachment(
                kind="note", ok=False, filename=file_name,
                note=f"I couldn't download that PDF: {exc}",
            )
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception:  # noqa: BLE001
            return ProcessedAttachment(
                kind="note", ok=False, filename=file_name,
                note="That PDF could not be opened (corrupt or encrypted).",
            )
        page_count = doc.page_count
        max_pages = self._config.max_pdf_pages
        pages = min(page_count, max_pages)
        texts: list[str] = []
        for i in range(pages):
            try:
                texts.append(doc[i].get_text("text"))
            except Exception:  # noqa: BLE001
                texts.append("")
        doc.close()
        text = "\n\n".join(t for t in texts if t.strip()).strip()
        if not text:
            return ProcessedAttachment(
                kind="note", ok=False, filename=file_name,
                note=(
                    "That PDF contains no extractable text (it may be "
                    "scanned/image-only). Send screenshots of the pages and "
                    "I can read those as images."
                ),
            )
        note = f"Read {pages} page(s) of '{file_name or 'PDF'}' as text."
        if page_count > max_pages:
            note += f" Only the first {max_pages} pages were processed."
        safe_name = _display_name(file_name) or filename
        return ProcessedAttachment(
            kind="text", ok=True, filename=safe_name,
            note=note.replace(file_name or 'PDF', safe_name),
            text=text[:_MAX_TEXT_DOC_CHARS],
        )

    # ------------------------------------------------------------------
    async def _process_docx(self, user_id: int, file_id: str, file_name: str) -> ProcessedAttachment:
        try:
            import docx  # python-docx (optional dependency)
        except ImportError:
            return ProcessedAttachment(
                kind="note", ok=False, filename=file_name,
                note="DOCX support isn't installed on this server (python-docx missing).",
            )
        try:
            data, filename = await self._download(user_id, file_id, ".docx")
        except TelegramAPIError as exc:
            return ProcessedAttachment(
                kind="note", ok=False, filename=file_name,
                note=f"I couldn't download that DOCX: {exc}",
            )
        try:
            document = docx.Document(io.BytesIO(data))
            text = "\n".join(p.text for p in document.paragraphs).strip()
        except Exception:  # noqa: BLE001
            return ProcessedAttachment(
                kind="note", ok=False, filename=file_name,
                note="That DOCX file could not be read.",
            )
        if not text:
            return ProcessedAttachment(
                kind="note", ok=False, filename=file_name,
                note="That DOCX document appears to be empty.",
            )
        safe_name = _display_name(file_name) or filename
        return ProcessedAttachment(
            kind="text", ok=True, filename=safe_name,
            note=f"Read '{safe_name}' as text.",
            text=text[:_MAX_TEXT_DOC_CHARS],
        )