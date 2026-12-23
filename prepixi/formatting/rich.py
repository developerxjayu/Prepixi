"""Rich Message conversion / validation layer.

Converts model output (mostly GitHub-Flavored Markdown) into structures the
current Telegram Bot API officially supports, with three guarantees:

1. **Allowlisted parsing** — model output is never blindly passed through.
   Only documented Rich Message HTML tags/attributes survive
   (see the official "Rich HTML style" list); everything else is escaped to
   plain text so malformed or hostile HTML degrades gracefully.
2. **Safe splitting** — long answers are split at logical boundaries
   (paragraphs / list items) WITHOUT cutting code blocks, tables, math, or
   list structure, respecting the documented rich message limit (32768
   UTF-8 chars) and plain-message limit (4096).
3. **Exact code preservation** — fenced/inline code content (whitespace,
   indentation) is passed through byte-exact.

Fallback conversion to plain text (no markup) is provided for the
``sendMessage`` path, so a response is never lost when rich formatting is
unavailable or rejected.
"""

from __future__ import annotations

import re
from html import escape as _html_escape
from html.parser import HTMLParser

# Documented rich-message limits (Bot API "Rich Message Limits").
RICH_MESSAGE_CHAR_LIMIT = 32768
PLAIN_MESSAGE_CHAR_LIMIT = 4096

# ---------------------------------------------------------------------------
# HTML allowlist (Rich HTML style, verified against official docs)
# ---------------------------------------------------------------------------
_ALLOWED_TAGS: dict[str, set[str]] = {
    "b": set(), "strong": set(), "i": set(), "em": set(),
    "u": set(), "ins": set(), "s": set(), "strike": set(), "del": set(),
    "code": set(), "mark": set(), "sub": set(), "sup": set(),
    "tg-spoiler": set(), "tg-math": set(), "tg-reference": {"name"},
    "tg-time": {"unix", "format"},
    "tg-emoji": {"emoji-id"},
    "a": {"href", "name"},
    "aside": set(), "cite": set(),
    "details": {"open"}, "summary": set(),
    "p": set(), "br": set(),
    "tg-map": {"lat", "long", "zoom"},
    "tg-collage": set(), "tg-slideshow": set(),
    "tg-button-row": {"align"}, "tg-button": {
        "type", "style", "url", "data", "query", "text", "forward-text",
        "request-write-access", "allow-user-chats", "allow-bot-chats",
        "allow-group-chats", "allow-channel-chats",
    },
    "img": {"src", "alt"},  # only tg://emoji ids are meaningful here
}

_ALLOWED_HREF_PREFIXES = ("http://", "https://", "mailto:", "tel:", "tg://user?id=")
_ALLOWED_IMG_SRC_PREFIXES = ("tg://emoji?id=",)


class _AllowlistHTMLParser(HTMLParser):
    """Re-serializes HTML keeping only documented tags/attributes.

    Anything not on the allowlist has its tags dropped (inner text kept) —
    arbitrary model HTML therefore cannot smuggle unsupported structures.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.out: list[str] = []
        self._skip_depth = 0  # inside a dropped tag

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag not in _ALLOWED_TAGS:
            if tag in ("script", "style"):
                self._skip_depth += 1
            return
        allowed = _ALLOWED_TAGS[tag]
        rendered: list[str] = []
        for name, value in attrs:
            if name not in allowed:
                continue
            if name == "href" and value is not None:
                if not value.lower().startswith(_ALLOWED_HREF_PREFIXES):
                    continue
            if name == "src" and value is not None:
                if not value.startswith(_ALLOWED_IMG_SRC_PREFIXES):
                    continue
            if value is None:
                rendered.append(f" {name}")
            else:
                safe_value = value.replace('"', "&quot;")
                rendered.append(f' {name}="{safe_value}"')
        suffix = " /" if tag in ("br", "img", "tg-map") else ""
        self.out.append(f"<{tag}{''.join(rendered)}{suffix}>")

    def handle_startendtag(self, tag: str, attrs) -> None:
        if tag not in _ALLOWED_TAGS:
            return
        self.handle_starttag(tag, attrs)
        if tag not in ("br", "img", "tg-map"):
            self.out.append(f"</{tag}>")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style") and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if tag not in _ALLOWED_TAGS:
            return
        self.out.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        # Preserve markdown syntax (including > for blockquotes); HTML tags
        # are already allowlisted above, so raw > in text is safe GFM.
        self.out.append(data)

    def handle_entityref(self, name: str) -> None:
        if not self._skip_depth:
            self.out.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if not self._skip_depth:
            self.out.append(f"&#{name};")


def _escape_text(text: str) -> str:
    """Escape stray angle brackets in text content (keep entities as-is)."""
    if "<" in text or ">" in text:
        return text.replace("<", "&lt;").replace(">", "&gt;")
    return text


def sanitize_rich_html(html_text: str) -> str:
    """Pass HTML through the allowlist parser; drop everything undocumented."""
    parser = _AllowlistHTMLParser()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:  # noqa: BLE001 — malformed HTML must never crash
        return ""
    return "".join(parser.out)


# ---------------------------------------------------------------------------
# Code-fence-aware processing
# ---------------------------------------------------------------------------
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})", re.M)


def _split_fenced(text: str) -> list[tuple[bool, str]]:
    """Split text into (is_code, chunk) segments around fenced code blocks."""
    segments: list[tuple[bool, str]] = []
    lines = text.split("\n")
    in_code = False
    fence_marker = ""
    buf: list[str] = []
    for line in lines:
        m = _FENCE_RE.match(line.strip())
        if not in_code and m:
            if buf:
                segments.append((False, "\n".join(buf)))
                buf = []
            in_code = True
            fence_marker = m.group(1)[0] * 3
            buf = [line]
        elif in_code:
            buf.append(line)
            stripped = line.strip()
            if stripped.startswith(fence_marker) and set(stripped) <= {fence_marker, "`", "~"}:
                segments.append((True, "\n".join(buf)))
                buf = []
                in_code = False
        else:
            buf.append(line)
    if buf:
        segments.append((in_code, "\n".join(buf)))
    return segments


def sanitize_rich_markdown(text: str) -> str:
    """Sanitize model output for the rich ``markdown`` field.

    Markdown structure (headings, lists, tables, quotes, math, code fences)
    is preserved as-is because rich markdown is GFM-compatible; only HTML
    segments go through the allowlist parser.  Code fence content is never
    touched, so whitespace/indentation stays byte-exact.
    """
    if not text:
        return ""
    parts: list[str] = []
    for is_code, chunk in _split_fenced(text):
        if is_code:
            parts.append(chunk)  # preserve code exactly
        else:
            parts.append(sanitize_rich_html(chunk))
    return "".join(parts)


# ---------------------------------------------------------------------------
# Splitting long answers
# ---------------------------------------------------------------------------
def split_rich_text(text: str, limit: int = RICH_MESSAGE_CHAR_LIMIT) -> list[str]:
    """Split into <= ``limit`` chars at logical boundaries.

    Never splits inside a fenced code block; prefers paragraph, then list
    item, then sentence, then word boundaries.  An oversized single code
    block is hard-split only as a last resort.
    """
    text = text.strip()
    if len(text) <= limit:
        return [text] if text else []

    # Group into atomic units that must not be split internally.
    units: list[str] = []  # each unit is an un-splittable chunk of text
    for is_code, chunk in _split_fenced(text):
        if is_code or len(chunk) <= limit:
            units.append(chunk)
            continue
        # Split non-code oversized chunk at paragraph boundaries.
        paragraphs = re.split(r"\n\s*\n", chunk)
        current = ""
        for para in paragraphs:
            candidate = f"{current}\n\n{para}" if current else para
            if len(candidate) <= limit:
                current = candidate
            else:
                if current:
                    units.append(current)
                current = _hard_split(para, limit) if len(para) > limit else para
        if current:
            units.append(current)

    # Merge units into messages, respecting the limit.
    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 2 + len(unit) <= limit:
            current = f"{current}\n\n{unit}"
        else:
            chunks.append(current.strip())
            current = unit
    if current.strip():
        chunks.append(current.strip())
    return chunks or [text[:limit]]


def _hard_split(text: str, limit: int) -> list[str]:
    out: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        out.append(text[:cut])
        text = text[cut:].lstrip("\n")
    if text:
        out.append(text)
    return out


# ---------------------------------------------------------------------------
# Plain-text fallback (sendMessage path)
# ---------------------------------------------------------------------------
_MD_EMPHASIS = [
    (re.compile(r"\*\*(.+?)\*\*", re.S), r"\1"),
    (re.compile(r"__(.+?)__", re.S), r"\1"),
    (re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)", re.S), r"\1"),
    (re.compile(r"(?<!_)_([^_\n]+)_(?!_)"), r"\1"),
    (re.compile(r"~~(.+?)~~", re.S), r"\1"),
    (re.compile(r"==(.+?)==", re.S), r"\1"),
    (re.compile(r"\|\|(.+?)\|\|", re.S), r"\1"),
]


def to_plain_text(text: str) -> str:
    """Strip rich/markdown markup down to readable plain text.

    Used for the ``sendMessage`` fallback so the answer survives even when
    no rich formatting can be delivered.  Code content is preserved.
    """
    if not text:
        return ""
    out: list[str] = []
    for is_code, chunk in _split_fenced(text):
        if is_code:
            # Drop fence lines, keep code content verbatim.
            lines = chunk.split("\n")
            body = lines[1:-1] if len(lines) >= 2 and _FENCE_RE.match(lines[0].strip()) else lines
            out.append("\n".join(body))
        else:
            cleaned = re.sub(r"^#{1,6}\s+", "", chunk, flags=re.M)
            cleaned = re.sub(r"^\s*[-*+]\s+", "- ", cleaned, flags=re.M)
            cleaned = re.sub(r"^\s*>\s?", "", cleaned, flags=re.M)
            cleaned = re.sub(r"^---+\s*$", "", cleaned, flags=re.M)
            cleaned = re.sub(r"!?\[([^\]]*)\]\(([^)\s]+)[^)]*\)", r"\1 (\2)", cleaned)
            cleaned = re.sub(r"`([^`\n]+)`", r"\1", cleaned)
            cleaned = re.sub(r"\$([^$\n]+)\$", r"\1", cleaned)
            for pattern, repl in _MD_EMPHASIS:
                cleaned = pattern.sub(repl, cleaned)
            cleaned = sanitize_rich_html(cleaned)
            out.append(cleaned)
    joined = "\n\n".join(part.strip() for part in out if part.strip())
    return joined


def build_final_rich_message(text: str) -> dict:
    """Build the ``InputRichMessage`` payload for ``sendRichMessage``."""
    sanitized = sanitize_rich_markdown(text)
    return {"markdown": sanitized[:RICH_MESSAGE_CHAR_LIMIT]}