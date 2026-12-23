# Prepixi

**Prepixi** is a lightweight, secure, public Telegram AI chatbot. Each user
gets one ordinary, continuous private conversation with isolated history,
permanent memory, attachments and processing state. It streams answers with
Telegram's native rich-draft UI (including the native "Thinking…" block with
the owner's custom emoji), uses Google's Gemma 4 31B model via the Gemini
API, and can search/fetch the web through Firecrawl.

## Features

- **One continuous private chat per user** — topics/forum sidebar are
  explicitly disabled at startup via Bot API 10.x `setMySettings`
  (`has_topics_enabled=false`, `allows_users_to_create_topics=false`,
  `has_topic_sidebar=false`). The only bot command is `/start`.
- **Native streaming** — progressive answers via `sendRichMessageDraft`
  (one stable `draft_id` per response), a native thinking block
  (`InputRichBlockThinking`) with the `PrepixiAI` custom emoji, and
  `can_stop=true` for Telegram's native stop button (handled via the
  `stopped_message_generation` update; cancels only that user's generation).
  Graceful fallback chain: rich drafts → `sendMessageDraft` → typing
  indicator → `sendMessage`. The final answer is always persisted with
  `sendRichMessage` (falling back to `sendMessage`).
- **Gemma 4 31B via Gemini API** — default model ID `gemma-4-31b-it`
  (configurable), streaming with `generate_content_stream`, native system
  instruction, configurable thinking level (never shown to users — the
  thinking block is a status indicator, not a reasoning transcript), and a
  real function-calling loop with a configurable maximum number of rounds.
- **Honest multimodal limits** — Gemma 4 31B natively accepts **text and
  images only**. Photos/image documents are sent to the model; TXT/Markdown/
  DOCX/PDF are converted to text; **audio/video are NOT sent as native
  multimodal input** — users get a clear, friendly explanation instead.
  Attachments are never silently discarded.
- **Web research** — `web_search` and `fetch_webpage` tools via Firecrawl's
  v2 API. Retrieved content is always treated as untrusted data (prompt
  injection defense); only public http(s) URLs are allowed.
- **Occasional reactions** — an internal `react_to_user_message` tool
  (allowlisted emoji only; chat/message IDs injected from trusted update
  data; failures are silent).
- **Rolling conversation summaries** — at 50 visible messages the oldest 40
  are summarized (folding in the previous summary) while the newest 10 stay
  verbatim; this repeats indefinitely. The full archive is always kept in
  SQLite — compaction is for model context, never destructive deletion.
- **Permanent user memory** — a separate, controlled extraction pass stores
  durable facts (preferred name, language, style, interests, projects, tech
  choices, decisions, preferences) per user, merging duplicates and marking
  stale facts. **Secrets (API keys, passwords, codes, card numbers) are
  never stored.**
- **Rich Message output** — model output is converted through an allowlisted
  parser to official rich-message structures (bold/italic/underline/
  strikethrough/spoiler/marked text, code blocks, headings, lists, task
  lists, quotes, details, tables, math, links, custom emoji). Long answers
  split safely without breaking code/math/tables. Unsupported formatting
  degrades gracefully.

## Requirements

- Python **3.11+**
- A Telegram bot token (@BotFather)
- A Google AI Studio / Gemini API key
- (Optional) a Firecrawl API key for web search/scraping

## Setup

### 1. Create the Telegram bot

1. Message [@BotFather](https://t.me/BotFather) on Telegram.
2. Send `/newbot`, follow the prompts, and copy the **bot token**.
   That is your `TELEGRAM_BOT_TOKEN`.

Optional (custom thinking emoji): the Prepixi branding pack lives at
<https://t.me/addemoji/PrepixiAI>. At startup Prepixi calls `getStickerSet`
and uses the **first sticker's `custom_emoji_id`** in the native thinking
block. Note: bots using custom emoji generally require Telegram Premium for
the bot (owner); if the lookup fails, Prepixi falls back to the unicode
emoji in `THINKING_FALLBACK_EMOJI` and keeps working. You can force a
specific ID with `THINKING_CUSTOM_EMOJI_ID`.

### 2. Get a Gemini API key

Create a key at <https://aistudio.google.com/api-keys> — that is your
`GEMINI_API_KEY`. The default model is `gemma-4-31b-it` (Gemma 4 31B
instruction-tuned); override with `GEMINI_MODEL` if your account exposes a
different identifier.

### 3. (Optional) Firecrawl key

Sign up at <https://www.firecrawl.dev> and create a key at
<https://www.firecrawl.dev/app/api-keys> — that is your
`FIRECRAWL_API_KEY`. Without it, web search/scrape tools are disabled and
the bot says so honestly instead of pretending to search.

### 4. Install and run

```bash
git clone <this repo> Prepixi && cd Prepixi
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then edit .env with your keys
python main.py
```

On Android/Termux, skip the venv if you prefer system packages, but install
`cryptography`/`pydantic-core` prerequisites first (e.g. `pkg install
python-cryptography rust`).

### 5. Verify and stop

Open your bot in Telegram and send `/start` — you should receive an
AI-generated greeting streamed into a native draft with a thinking block.
Then send a normal message. Stop the bot with `Ctrl+C` (graceful shutdown;
only one process may poll a bot token at a time).

## How memory works (and where data lives)

- Everything is stored **locally in SQLite** at `DATABASE_PATH`
  (default `data/prepixi.sqlite3`) on the server where the bot runs:
  - `users` — Telegram identity metadata
  - `messages` — the full chronological archive (never deleted by
    compaction)
  - `conversation_summaries` — one rolling summary per user
  - `user_memories` — permanent per-user memory records
  - `tool_events` — tool-call audit trail
- **Compaction (50/40/10):** when 50 visible messages have accumulated
  since the summary watermark, the oldest 40 are summarized (combining the
  previous summary) and the newest 10 are kept verbatim. The model prompt
  receives the summary + newest 10 messages. Failures keep the sources and
  retry later. Tune with `SUMMARY_TRIGGER_MESSAGES`,
  `SUMMARY_BATCH_MESSAGES`, `RECENT_MESSAGES_TO_KEEP`.
- **Permanent memory:** durable facts are extracted after turns by a
  separate controlled model call, validated, merged, and included in the
  system prompt in a clearly labeled section. Secrets are rejected.
- **Privacy:** conversations, summaries and memories are private to each
  Telegram user id and never cross users. Downloaded attachments are deleted
  right after processing. Administrator deletion of a user's data is done
  directly in the database (there is deliberately no Telegram command for
  it):

  ```bash
  python - <<'EOF'
  import sqlite3
  db = sqlite3.connect("data/prepixi.sqlite3")
  uid = 123456789  # the Telegram user id
  for t in ("messages", "conversation_summaries", "user_memories", "tool_events"):
      db.execute(f"DELETE FROM {t} WHERE user_id = ?", (uid,))
  db.execute("DELETE FROM users WHERE user_id = ?", (uid,))
  db.commit()
  EOF
  ```

- **/start design note:** `/start` runs an internal hidden `Hello` seed
  through the normal AI pipeline. The seed is **not** stored as a visible
  user message (only the assistant's generated greeting is persisted), and
  `/start` never clears history or memory.

## Supported inputs

| Input | Behavior |
|---|---|
| Text | Full support |
| Photos / image files | Sent to the model (text+image are Gemma 4 31B's native modalities); resized only when above configured pixel caps |
| TXT / Markdown | Extracted as text |
| DOCX | Extracted as text (needs `python-docx`) |
| PDF | Text extracted, page-capped (needs `PyMuPDF`); image-only PDFs get a clear note |
| Audio / video / voice | **Not** native 31B input — friendly explanation, never faked |
| Stickers / other | Brief unsupported note |

## Configuration reference

See `.env.example` for the full documented list. Key variables:

| Variable | Default | Purpose |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | — | BotFather token (required) |
| `GEMINI_API_KEY` | — | Google AI Studio key (required) |
| `GEMINI_MODEL` | `gemma-4-31b-it` | Model identifier (operator override) |
| `GEMINI_THINKING_LEVEL` | `high` | `low`/`medium`/`high`; never user-visible |
| `GEMINI_TEMPERATURE` | `0.7` | Sampling temperature |
| `GEMINI_MAX_OUTPUT_TOKENS` | `8192` | Output cap |
| `GEMINI_REQUEST_TIMEOUT` | `120` | Seconds |
| `GEMINI_MAX_TOOL_ROUNDS` | `5` | Max tool-call rounds per request |
| `FIRECRAWL_API_KEY` | — | Enables web tools when set |
| `FIRECRAWL_SEARCH_LIMIT` | `5` | Default search result count |
| `DATABASE_PATH` | `data/prepixi.sqlite3` | SQLite location |
| `TELEGRAM_MODE` | `polling` | Long polling (only mode in this release) |
| `TELEGRAM_DRAFT_UPDATE_INTERVAL_MS` | `350` | Draft coalescing interval |
| `THINKING_EMOJI_SET` | `PrepixiAI` | Sticker-set short name for the thinking emoji |
| `THINKING_CUSTOM_EMOJI_ID` | — | Manual override of the custom emoji id |
| `THINKING_FALLBACK_EMOJI` | `✨` | Unicode fallback in the thinking block |
| `SUMMARY_TRIGGER_MESSAGES` | `50` | Compaction trigger |
| `SUMMARY_BATCH_MESSAGES` | `40` | Messages summarized per cycle |
| `RECENT_MESSAGES_TO_KEEP` | `10` | Verbatim recent window |
| `MAX_UPLOAD_MB` | `20` | Attachment download cap |
| `MAX_PDF_PAGES` | `20` | PDF page cap |
| `LOG_LEVEL` | `INFO` | Logging level |

## Implementation notes

- **Why a raw Bot API client?** Prepixi needs Bot API 10.x methods
  (`sendRichMessageDraft`, `sendRichMessage`, `setMySettings`,
  `setMessageReaction`, the `stopped_message_generation` update, ...) which
  may appear before framework wrappers (e.g. aiogram) support them. All raw
  calls live in `prepixi/telegram/raw_api.py` with typed payload builders,
  error parsing (incl. `retry_after`) and tests; the update loop long-polls
  `getUpdates` directly. The bot therefore never depends on a wrapper's
  release schedule for new API features.
- **Stop button UX:** with `keep_on_stop=true`, the partial draft stays
  visible briefly and expires naturally; Prepixi does not re-send the
  partial as a new message. Generation is cancelled for that user only.
- **Security:** function-call arguments and web content are untrusted and
  validated; only public http(s) URLs are fetched; downloads are size-capped
  with generated filenames under per-user directories (no traversal);
  secrets stay in env vars; `.gitignore` covers `.env`, DBs, logs and
  runtime data.

## Troubleshooting

- **"TELEGRAM_BOT_TOKEN is not set"** — copy `.env.example` to `.env` and
  fill it in; restart.
- **Bot shows a topic sidebar** — very old Bot API deployments may not
  support `setMySettings`; disable forum topics for the bot via BotFather
  and/or update your Telegram server runtime. Prepixi logs a startup warning
  in that case.
- **Custom emoji doesn't render** — check the bot/owner Premium
  requirements for custom emoji; set `THINKING_CUSTOM_EMOJI_ID` manually if
  needed. The fallback unicode emoji always works.
- **Invalid model errors** — verify `GEMINI_MODEL` matches an identifier
  available to your API key (default `gemma-4-31b-it`).
- **Quota/rate-limit messages** — the bot reports them friendly and keeps
  polling; check your Gemini/Firecrawl usage dashboards.
- **Web search says unavailable** — set `FIRECRAWL_API_KEY`.
- **Database errors** — ensure `DATABASE_PATH`'s parent directory is
  writable; delete a corrupt `*.sqlite3*` triple only if you accept the
  data loss.
- **Only one instance** — two processes polling the same token conflict;
  stop the old one first.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

All external APIs (Telegram, Gemini, Firecrawl) are mocked in the test
suite; no live credentials are required.

## License

MIT — see [LICENSE](LICENSE).