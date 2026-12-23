"""Acceptance 9/10: text+image inputs supported; audio/video not faked."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from prepixi.config import Config
from prepixi.services.attachments import (
    AUDIO_VIDEO_NOTE,
    AttachmentProcessor,
)


class FakeFileClient:
    def __init__(self, payload: bytes = b"", fail: bool = False):
        self.payload = payload
        self.fail = fail
        self.max_bytes_seen = None

    async def get_file(self, file_id):
        if self.fail:
            from prepixi.utils.errors import TelegramAPIError

            raise TelegramAPIError("no file")
        return {"file_path": "docs/x"}

    async def download_file(self, file_path, dest, *, max_bytes):
        self.max_bytes_seen = max_bytes
        if self.fail:
            from prepixi.utils.errors import TelegramAPIError

            raise TelegramAPIError("download failed")
        Path(dest).write_bytes(self.payload)
        return len(self.payload)


def make_processor(tmp_path: Path, **overrides) -> AttachmentProcessor:
    cfg = Config(
        gemini_api_key="k",
        database_path=str(tmp_path / "data" / "db.sqlite3"),
        max_image_pixels=2048,
        **overrides,
    )
    return AttachmentProcessor(FakeFileClient(), cfg)  # type: ignore[arg-type]


async def test_image_input_supported_and_resized(tmp_path: Path):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (5000, 2500), "blue").save(buf, "JPEG")
    proc = make_processor(tmp_path)
    proc._client = FakeFileClient(buf.getvalue())  # type: ignore[attr-defined]

    result = await proc.process_file(
        42, "fid", file_name="pic.jpg", mime_type="image/jpeg", file_size=1000
    )
    assert result.ok and result.kind == "image"
    assert result.mime in {"image/jpeg", "image/png"}
    w, h = Image.open(io.BytesIO(result.data)).size
    assert max(w, h) <= 2048  # resized within configured cap
    assert (w, h) != (5000, 2500)


async def test_audio_video_never_sent_as_native_input(tmp_path: Path):
    proc = make_processor(tmp_path)
    for mime, name in [
        ("audio/ogg", "voice.ogg"),
        ("video/mp4", "clip.mp4"),
        ("audio/mpeg", "song.mp3"),
    ]:
        result = await proc.process_file(1, "fid", file_name=name, mime_type=mime)
        assert not result.ok
        assert result.data is None and result.text is None
        assert AUDIO_VIDEO_NOTE in result.note or "isn't" in result.note or "can't" in result.note


async def test_size_limit_enforced_before_download(tmp_path: Path):
    proc = make_processor(tmp_path, max_upload_mb=1)
    result = await proc.process_file(
        1, "fid", file_name="huge.zip", mime_type="application/zip",
        file_size=50 * 1024 * 1024,
    )
    assert not result.ok and "too large" in result.note


async def test_text_document_extracted(tmp_path: Path):
    proc = make_processor(tmp_path)
    proc._client = FakeFileClient("Hello from the document.".encode())  # type: ignore[attr-defined]
    result = await proc.process_file(
        1, "fid", file_name="notes.txt", mime_type="text/plain"
    )
    assert result.ok and result.kind == "text"
    assert "Hello from the document." in result.text


async def test_empty_document_reported(tmp_path: Path):
    proc = make_processor(tmp_path)
    proc._client = FakeFileClient(b"   \n  ")  # type: ignore[attr-defined]
    result = await proc.process_file(
        1, "fid", file_name="empty.md", mime_type="text/markdown"
    )
    assert not result.ok and "empty" in result.note.lower()


async def test_unsupported_file_gets_clear_note(tmp_path: Path):
    proc = make_processor(tmp_path)
    result = await proc.process_file(
        1, "fid", file_name="app.exe", mime_type="application/x-msdownload"
    )
    assert not result.ok and result.note  # never silently discarded


async def test_download_failure_reported(tmp_path: Path):
    proc = make_processor(tmp_path)
    proc._client = FakeFileClient(fail=True)  # type: ignore[attr-defined]
    result = await proc.process_file(
        1, "fid", file_name="notes.txt", mime_type="text/plain"
    )
    assert not result.ok and "download" in result.note.lower()


async def test_filename_never_user_supplied_path(tmp_path: Path):
    # Traversal attempt in file_name must not escape the user directory.
    proc = make_processor(tmp_path)
    proc._client = FakeFileClient(b"data" * 10)  # type: ignore[attr-defined]
    result = await proc.process_file(
        1, "fid", file_name="../../etc/passwd.txt", mime_type="text/plain"
    )
    # Either processed under generated name or safely failed; never written
    # outside data/attachments/1.
    assert result.filename  # always has some filename
    assert ".." not in result.filename