"""Acceptance 21: rich formatting conversion, validation, safe degradation."""

from __future__ import annotations

from prepixi.formatting.rich import (
    RICH_MESSAGE_CHAR_LIMIT,
    build_final_rich_message,
    sanitize_rich_html,
    sanitize_rich_markdown,
    split_rich_text,
    to_plain_text,
)


def test_documented_inline_formats_pass_through():
    md = "**bold** *italic* ~~strike~~ `code` ==mark== ||spoiler|| [link](https://t.me/)"
    out = sanitize_rich_markdown(md)
    assert out == md  # GFM-compatible rich markdown passes through


def test_code_blocks_preserved_byte_exact():
    code = "```python\ndef f():\n    return '  spaced  '\n```"
    assert sanitize_rich_markdown(code) == code


def test_headings_lists_tables_math_dividers_preserved():
    md = (
        "# H1\n## H2\n\n- a\n- b\n\n1. one\n2. two\n\n- [ ] task\n- [x] done\n\n"
        "> quote\n\n---\n\n$E=mc^2$\n\n$$\\int_0^1 x\\,dx$$\n\n"
        "| a | b |\n|---|---|\n| 1 | 2 |\n\n```js\nx=1\n```"
    )
    out = sanitize_rich_markdown(md)
    for frag in ["# H1", "- [x] done", "> quote", "---", "$E=mc^2$", "| a | b |", "```js"]:
        assert frag in out, frag


def test_allowlisted_html_tags_survive():
    html = "<b>b</b> <i>i</i> <u>u</u> <tg-spoiler>s</tg-spoiler> <mark>m</mark>"
    out = sanitize_rich_html(html)
    for tag in ["<b>", "<i>", "<u>", "<tg-spoiler>", "<mark>"]:
        assert tag in out


def test_unsupported_html_is_stripped_not_passed():
    out = sanitize_rich_html("<marquee>text</marquee><blink onclick='x()'>y</blink>")
    assert "marquee" not in out and "blink" not in out and "onclick" not in out
    assert "text" in out and "y" in out


def test_dangerous_urls_never_survive():
    out = sanitize_rich_html(
        '<a href="javascript:alert(1)">a</a> <a href="https://ok.example">b</a>'
    )
    assert "javascript" not in out
    assert "https://ok.example" in out


def test_malformed_input_does_not_crash():
    sanitize_rich_markdown("<b>open <a href='unclosed")
    sanitize_rich_markdown("```\nunterminated fence")
    sanitize_rich_html("&notanentity; &#99999999999 < >")
    to_plain_text("~~~ unbalanced")


def test_split_respects_limit_and_paragraph_boundaries():
    text = ("Some paragraph text here.\n\n" * 3000)
    chunks = split_rich_text(text, limit=5000)
    assert all(len(c) <= 5000 for c in chunks)
    assert len(chunks) > 1
    # Reassembling preserves all content (modulo blank-line normalization).
    joined_words = sum(len(c.split()) for c in chunks)
    assert joined_words >= len(text.split()) - 5


def test_split_never_breaks_code_fence():
    text = "intro\n\n```py\n" + ("line = 1\n" * 2000) + "```\n\noutro"
    chunks = split_rich_text(text, limit=3000)
    for c in chunks:
        assert c.count("```") % 2 == 0


def test_rich_limit_enforced_in_final_payload():
    payload = build_final_rich_message("x" * (RICH_MESSAGE_CHAR_LIMIT + 5000))
    assert len(payload["markdown"]) <= RICH_MESSAGE_CHAR_LIMIT
    assert "markdown" in payload


def test_plain_fallback_stays_readable():
    md = (
        "# Title\n\nSome **bold** text with `inline code`.\n\n"
        "- list item\n\n```py\nprint('exact  code')\n```\n\n"
        "> a quote\n\n$math$ and [a link](https://example.com)"
    )
    plain = to_plain_text(md)
    assert "Title" in plain
    assert "bold" in plain and "**" not in plain
    assert "print('exact  code')" in plain  # code content exact
    assert "- list item" in plain
    assert "https://example.com" in plain