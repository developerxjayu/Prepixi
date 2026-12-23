#!/usr/bin/env python3
"""Prepixi — a private Telegram AI chatbot.

Main application entry point.  Wires together configuration, the SQLite
database, the raw Telegram Bot API client, the Gemini/Gemma service, web
tools and the update pipeline, then runs long polling with graceful
shutdown.

Usage:  python main.py
"""

from __future__ import annotations

import asyncio
import logging
import signal
from pathlib import Path

from config import Config, ConfigError, load_config
from prepixi.bot.orchestrator import Orchestrator
from prepixi.bot.queue import ActiveGenerations, UserQueue
from prepixi.bot.updates import parse_update
from prepixi.database.db import Database
from prepixi.services.attachments import AttachmentProcessor
from prepixi.services.gemini import GeminiService
from prepixi.services.memory import PermanentMemory
from prepixi.services.summarizer import RollingSummarizer
from prepixi.telegram.raw_api import RawTelegramClient
from prepixi.telegram.thinking_emoji import ThinkingEmojiResolver
from prepixi.tools.firecrawl import FirecrawlService, register_firecrawl_tools
from prepixi.tools.reactions import register_reaction_tool
from prepixi.tools.registry import ToolRegistry
from prepixi.utils.errors import TelegramAPIError, UnsupportedMethodError
from prepixi.utils.logging_setup import setup_logging

logger = logging.getLogger("prepixi")

# Only /start is registered as a bot command (product requirement).
BOT_COMMANDS = [
    {"command": "start", "description": "Start chatting with Prepixi"},
]

ALLOWED_UPDATE_TYPES = ["message", "stopped_message_generation"]

POLL_TIMEOUT_SECONDS = 30


async def startup_checks(
    telegram: RawTelegramClient, emoji_resolver: ThinkingEmojiResolver
):
    """Validate identity, disable private-chat topics, register commands.

    Returns the resolved thinking emoji (never raises on emoji failures).
    """
    me = await telegram.get_me()
    if not me:
        raise ConfigError("Telegram rejected the bot token (getMe returned nothing).")
    logger.info("Bot identity: @%s (id=%s)", me.get("username"), me.get("id"))

    # One ordinary continuous private chat per user: topics must be OFF.
    try:
        ok = await telegram.disable_private_chat_topics()
        if ok:
            logger.info(
                "Private-chat topics explicitly disabled via setMySettings "
                "(has_topics_enabled=false, allows_users_to_create_topics="
                "false, has_topic_sidebar=false)."
            )
        else:
            logger.warning(
                "setMySettings returned a falsy result; verify in the Telegram "
                "app that private-chat topics are disabled for this bot."
            )
    except UnsupportedMethodError:
        logger.warning(
            "setMySettings is not available on this Bot API version. Topics "
            "should still be off by default; if your bot shows a topic "
            "sidebar, disable forum topics for it via @BotFather."
        )
    except TelegramAPIError as exc:
        logger.warning("Could not apply topic settings (%s); continuing.", exc)

    # Register ONLY /start.
    try:
        await telegram.set_my_commands(BOT_COMMANDS)
    except TelegramAPIError as exc:
        logger.warning("Could not register bot commands: %s", exc)

    # Resolve the thinking custom emoji (PrepixiAI pack, first sticker).
    try:
        emoji = await emoji_resolver.resolve()
        if emoji.is_custom():
            logger.info("Thinking custom emoji resolved from sticker pack.")
        else:
            logger.warning(
                "Using fallback thinking emoji %r (custom emoji lookup "
                "unavailable or first sticker unsuitable).",
                emoji.fallback_emoji,
            )
    except Exception as exc:  # noqa: BLE001 — never crash on emoji lookup
        logger.warning("Thinking emoji resolution failed (%s); using fallback.", exc)
        emoji = await emoji_resolver.resolve(force_refresh=False)
    return emoji


async def polling_loop(
    telegram: RawTelegramClient,
    orchestrator: Orchestrator,
    stop_event: asyncio.Event,
) -> None:
    """Long-poll getUpdates and dispatch each update as its own task.

    Stop-generation updates are dispatched immediately; message updates are
    serialized per user inside the orchestrator.
    """
    offset: int | None = None
    in_flight: set[asyncio.Task] = set()
    while not stop_event.is_set():
        updates = await telegram.get_updates(
            offset=offset,
            timeout=POLL_TIMEOUT_SECONDS,
            allowed_updates=ALLOWED_UPDATE_TYPES,
        )
        if not updates:
            continue
        for raw in updates:
            try:
                new_offset = int(raw.get("update_id", 0)) + 1
                if offset is None or new_offset > offset:
                    offset = new_offset
                parsed = parse_update(raw)
                if parsed is None:
                    continue
                task = asyncio.create_task(orchestrator.handle_update(parsed))
                in_flight.add(task)
                task.add_done_callback(in_flight.discard)
            except Exception:  # noqa: BLE001
                logger.exception("Failed to dispatch update")
        # If the whole poll returned nothing usable for a while and errors
        # happened, get_updates already backed off internally.


async def run() -> None:
    """Build everything and run until shutdown."""
    config: Config = load_config()
    setup_logging(config.log_level)

    db_path = Path(config.database_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    db = Database(str(db_path))
    await db.connect()

    telegram = RawTelegramClient(config.telegram_bot_token)
    firecrawl = FirecrawlService(config.firecrawl_api_key)
    tool_registry = ToolRegistry()
    register_reaction_tool(tool_registry, telegram)
    if config.firecrawl_enabled:
        register_firecrawl_tools(tool_registry, firecrawl, config.firecrawl_search_limit)
        logger.info("Firecrawl web tools enabled.")
    else:
        logger.warning(
            "FIRECRAWL_API_KEY not set — web search/scrape tools are disabled."
        )

    gemini = GeminiService(config, tool_registry)
    summarizer = RollingSummarizer(db, gemini, config)
    memory = PermanentMemory(db, gemini)
    attachments = AttachmentProcessor(telegram, config)
    emoji_resolver = ThinkingEmojiResolver(
        telegram,
        emoji_set=config.thinking_emoji_set,
        manual_override=config.thinking_custom_emoji_id,
        fallback_emoji=config.thinking_fallback_emoji,
    )

    try:
        thinking_emoji = await startup_checks(telegram, emoji_resolver)
    except ConfigError:
        await telegram.aclose()
        raise
    except TelegramAPIError as exc:
        logger.error("Telegram startup failed: %s", exc)
        await telegram.aclose()
        raise SystemExit(1) from exc

    orchestrator = Orchestrator(
        db=db,
        gemini=gemini,
        summarizer=summarizer,
        memory=memory,
        attachments=attachments,
        telegram=telegram,
        queue=UserQueue(),
        active=ActiveGenerations(),
        config=config,
        thinking_emoji=thinking_emoji,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:  # pragma: no cover (Windows)
            pass

    logger.info(
        "Prepixi is up (model=%s, mode=%s). Press Ctrl+C to stop.",
        config.gemini_model,
        config.telegram_mode,
    )
    poll_task = asyncio.create_task(polling_loop(telegram, orchestrator, stop_event))
    try:
        await stop_event.wait()
    finally:
        logger.info("Shutting down…")
        stop_event.set()
        poll_task.cancel()
        try:
            await poll_task
        except asyncio.CancelledError:
            pass
        await orchestrator.wait_for_background(timeout=15.0)
        await telegram.aclose()
        await firecrawl.aclose()
        await db.close()
        logger.info("Goodbye.")


def main() -> None:
    try:
        asyncio.run(run())
    except ConfigError as exc:
        # Friendly, actionable configuration error (no secret values).
        print(f"\nPrepixi configuration error:\n  {exc}\n")
        print("Copy .env.example to .env, fill in the values, and try again.")
        raise SystemExit(2) from exc
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()