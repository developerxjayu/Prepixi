"""Gemini / Gemma model service.

Wraps the official ``google-genai`` SDK (``from google import genai``):

* streaming via ``client.aio.models.generate_content_stream`` so Telegram
  drafts can update progressively,
* native system instruction support,
* configurable thinking level (env var) — the model's private reasoning is
  NEVER exposed to Telegram users; only aggregate answer text is streamed,
* a proper function-calling loop: model requests a tool -> Python executes
  it -> the tool result is returned to the model -> generation continues,
  bounded by GEMINI_MAX_TOOL_ROUNDS,
* clean handling of quota/rate limits, temporary errors, invalid API keys
  and unsupported model/config errors.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from ..config import Config
from ..tools.registry import RequestContext, ToolRegistry
from ..utils.errors import GeminiError

logger = logging.getLogger(__name__)

# Chunk-level callback used by the bot layer to feed Telegram drafts.
OnTextChunk = Callable[[str], Awaitable[None] | None]
OnStatus = Callable[[str], Awaitable[None] | None]


@dataclass(frozen=True)
class TurnResult:
    text: str
    tool_rounds_used: int
    stopped_early: bool = False


_THINKING_LEVEL_MAP = {"low": "low", "medium": "medium", "high": "high"}


class GeminiService:
    """Async Gemini/Gemma client with streaming and tool orchestration."""

    def __init__(
        self,
        config: Config,
        tool_registry: ToolRegistry | None = None,
        *,
        client: Any | None = None,
        content_builder: Callable[..., list[Any]] | None = None,
        config_builder: Callable[[str, bool], Any] | None = None,
        tool_content: "ToolContentAdapter | None" = None,
    ) -> None:
        self._config = config
        self._tools = tool_registry
        self._client = client  # injectable for tests
        self._content_builder = content_builder or default_content_builder
        self._config_builder = config_builder or self._build_config
        self._tool_content = tool_content or DefaultToolContentAdapter()
        self._client_lock = asyncio.Lock()

    def build_contents(
        self,
        history: list[Any],
        current_text: str,
        images: list[tuple[bytes, str]] | None = None,
        doc_texts: list[tuple[str, str]] | None = None,
    ) -> list[Any]:
        """Build Gemini ``contents`` from history + the current user input.

        Only this user's own summary/recent messages are ever included —
        there is no shared chat object across users.
        """
        return self._content_builder(
            history, current_text, images or [], doc_texts or []
        )

    # ------------------------------------------------------------------
    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai  # imported lazily so tests need no SDK

            self._client = genai.Client(api_key=self._config.gemini_api_key)
        return self._client

    def _build_config(self, system_instruction: str, with_tools: bool) -> Any:
        from google.genai import types

        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": self._config.gemini_temperature,
            "max_output_tokens": self._config.gemini_max_output_tokens,
        }
        # Thinking level: configurable, never user-visible. Only passed when
        # the SDK supports it; retried without on config errors.
        level = _THINKING_LEVEL_MAP.get(self._config.gemini_thinking_level)
        if level and hasattr(types, "ThinkingConfig"):
            try:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=level, include_thoughts=False
                )
            except (TypeError, ValueError):
                # Older/different SDK shape: try budget-style config.
                try:
                    budget = {"low": 512, "medium": 2048, "high": 8192}[level]
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                        thinking_budget=budget, include_thoughts=False
                    )
                except (TypeError, ValueError, KeyError):
                    cfg_kwargs.pop("thinking_config", None)
        if with_tools and self._tools is not None and self._tools.declarations():
            from google.genai import types as _t

            cfg_kwargs["tools"] = [_t.Tool(function_declarations=self._tools.declarations())]
        return types.GenerateContentConfig(**cfg_kwargs)

    @staticmethod
    def _extract_text(chunk: Any) -> str:
        """Incremental answer text of a stream chunk.

        Parts flagged as model 'thoughts' are explicitly skipped: private
        reasoning is never surfaced to Telegram users.
        """
        try:
            candidates = chunk.candidates or []
            if not candidates:
                return getattr(chunk, "text", None) or ""
            parts = (candidates[0].content.parts if candidates[0].content else []) or []
            out: list[str] = []
            for part in parts:
                if getattr(part, "thought", False):
                    continue
                text = getattr(part, "text", None)
                if text:
                    out.append(text)
            if out:
                return "".join(out)
        except (AttributeError, IndexError):
            pass
        # Fall back to the SDK's aggregate accessor if part walking failed.
        text = getattr(chunk, "text", None)
        return text or ""

    # ------------------------------------------------------------------
    async def stream_turn(
        self,
        *,
        system_instruction: str,
        contents: list[Any],
        request_ctx: RequestContext,
        on_text: OnTextChunk | None = None,
        on_status: OnStatus | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> TurnResult:
        """Run one user turn: stream the answer, executing tools as needed.

        Raises:
            GeminiError: on fatal API problems (auth, model, quota...).
            asyncio.CancelledError: when the user pressed Telegram's stop.
        """
        max_rounds = self._config.gemini_max_tool_rounds
        rounds_used = 0
        working_contents = list(contents)
        final_text = ""

        for round_index in range(max_rounds + 1):
            function_calls: list[Any] = []
            round_text_parts: list[str] = []
            try:
                stream = await self._stream_once(
                    system_instruction, working_contents, with_tools=True
                )
                async for chunk in stream:
                    if should_stop is not None and should_stop():
                        raise asyncio.CancelledError
                    calls = getattr(chunk, "function_calls", None)
                    if calls:
                        function_calls.extend(calls)
                    text = self._extract_text(chunk)
                    if text:
                        round_text_parts.append(text)
                        if on_text is not None:
                            result = on_text(text)
                            if asyncio.iscoroutine(result):
                                await result
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                raise self._translate_api_error(exc) from exc

            if not function_calls:
                final_text = "".join(round_text_parts)
                break

            # Model requested tool calls: execute them, then continue.
            if round_index >= max_rounds:
                logger.warning(
                    "User %s hit max tool rounds (%d)", request_ctx.user_id, max_rounds
                )
                final_text = "".join(round_text_parts) or (
                    "I couldn't finish using the available tools in time."
                )
                return TurnResult(final_text, rounds_used, stopped_early=True)

            if self._tools is None:
                raise GeminiError("Model requested tools but no tool registry exists")

            # Echo the model's tool-call turn back into the conversation.
            working_contents.append(self._tool_content.model_turn(function_calls))
            function_responses = []
            for call in function_calls:
                name = getattr(call, "name", None) or ""
                args = getattr(call, "args", None) or {}
                if not isinstance(args, dict):
                    args = {}
                if on_status is not None:
                    result = on_status(f"Using {name}…")
                    if asyncio.iscoroutine(result):
                        await result
                outcome = await self._tools.execute(name, args, request_ctx)
                if outcome.status and on_status is not None:
                    result = on_status(outcome.status)
                    if asyncio.iscoroutine(result):
                        await result
                function_responses.append(
                    self._tool_content.function_response_part(call, outcome, name, args)
                )
                rounds_used += 1
            working_contents.append(self._tool_content.function_response_turn(function_responses))
            # The text streamed during a tool round is provisional; reset so
            # the final answer comes from the last round only.
            final_text = ""

        return TurnResult(final_text, rounds_used)

    async def _stream_once(
        self, system_instruction: str, contents: list[Any], *, with_tools: bool
    ) -> AsyncIterator[Any]:
        """Start one streaming generation (auth/config errors surface here)."""
        client = self._get_client()
        try:
            cfg = self._config_builder(system_instruction, with_tools)
        except Exception as exc:
            # Unsupported config shape: retry once without extras.
            logger.warning("Building generate config failed (%s); retrying plain", exc)
            from google.genai import types

            cfg = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=self._config.gemini_temperature,
                max_output_tokens=self._config.gemini_max_output_tokens,
            )
        return await client.aio.models.generate_content_stream(
            model=self._config.gemini_model,
            contents=contents,
            config=cfg,
        )

    @staticmethod
    def _translate_api_error(exc: Exception) -> GeminiError:
        name = exc.__class__.__name__
        text = str(exc)
        lowered = text.lower()
        if "api key" in lowered or "api_key_invalid" in lowered or name == "APIKeyError":
            return GeminiError(
                "The GEMINI_API_KEY was rejected. Check the key in your .env."
            )
        if "429" in text or "quota" in lowered or "rate limit" in lowered:
            return GeminiError(
                "Gemini API quota/rate limit reached. Please try again in a moment."
            )
        if "not found" in lowered or "404" in text or "invalid" in lowered and "model" in lowered:
            return GeminiError(
                f"The configured model {getattr(exc, 'model', '<model>')!r} is not "
                "available. Check GEMINI_MODEL in .env."
            )
        if "500" in text or "503" in text or "unavailable" in lowered:
            return GeminiError("The Gemini API is temporarily unavailable. Try again.")
        return GeminiError(f"Gemini request failed: {name}")

    # ------------------------------------------------------------------
    async def generate_text(self, system_instruction: str, prompt: str) -> str:
        """Non-streaming one-shot call (summaries, memory extraction)."""
        client = self._get_client()
        try:
            from google.genai import types

            response = await client.aio.models.generate_content(
                model=self._config.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                    max_output_tokens=2048,
                ),
            )
            return (getattr(response, "text", None) or "").strip()
        except Exception as exc:
            raise self._translate_api_error(exc) from exc


# ----------------------------------------------------------------------
# Tool-content adapter (SDK object construction, isolated for testing)
# ----------------------------------------------------------------------
class ToolContentAdapter:
    """Builds the SDK content objects for the tool-call loop."""

    def model_turn(self, function_calls: list[Any]) -> Any:  # pragma: no cover
        raise NotImplementedError

    def function_response_part(
        self, call: Any, outcome: Any, name: str, args: dict
    ) -> Any:  # pragma: no cover
        raise NotImplementedError

    def function_response_turn(self, responses: list[Any]) -> Any:  # pragma: no cover
        raise NotImplementedError


class DefaultToolContentAdapter(ToolContentAdapter):
    """Adapter using the real google-genai SDK types (lazy import)."""

    def model_turn(self, function_calls: list[Any]) -> Any:
        from google.genai import types

        return types.Content(role="model", parts=list(function_calls))

    def function_response_part(
        self, call: Any, outcome: Any, name: str, args: dict
    ) -> Any:
        from google.genai import types

        if outcome.ok:
            payload = dict(outcome.result or {})
        else:
            payload = {"error": outcome.error or "Tool execution failed."}
        return types.Part.from_function_response(
            name=name, response={"ok": outcome.ok, **payload}
        )

    def function_response_turn(self, responses: list[Any]) -> Any:
        from google.genai import types

        return types.Content(role="user", parts=responses)


# ----------------------------------------------------------------------
# SDK content builders (imported lazily; isolated for testability)
# ----------------------------------------------------------------------
def default_content_builder(
    history: list[Any],
    current_text: str,
    images: list[tuple[bytes, str]],
    doc_texts: list[tuple[str, str]],
) -> list[Any]:
    """Convert conversation history + current input into Gemini contents.

    ``history`` items are objects with ``role`` ('user'/'assistant') and
    ``text``.  The current input becomes the final user turn: extracted
    document text first, then the user's text, then image parts (Gemma 4
    31B natively supports text + image only).
    """
    from google.genai import types

    contents: list[Any] = []
    for msg in history:
        role = "model" if getattr(msg, "role", "") == "assistant" else "user"
        text = getattr(msg, "text", "") or ""
        if text:
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=text)])
            )

    parts: list[Any] = []
    for name, text in doc_texts:
        parts.append(
            types.Part.from_text(
                text=f"[Attached document '{name}']:\n{text}"
            )
        )
    if current_text.strip():
        parts.append(types.Part.from_text(text=current_text))
    for data, mime in images:
        parts.append(types.Part.from_bytes(data=data, mime_type=mime))
    if parts:
        contents.append(types.Content(role="user", parts=parts))
    return contents