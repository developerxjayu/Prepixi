"""Acceptance 12: tool-call loop, max rounds, safe execution, error translation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from prepixi.config import Config
from prepixi.services.gemini import GeminiService
from prepixi.tools.registry import RequestContext, ToolOutcome, ToolRegistry, ToolSpec

from .conftest import make_request_context


def make_chunk(text=None, function_calls=None):
    part = SimpleNamespace(text=text, thought=False) if text else None
    content = SimpleNamespace(parts=[part] if part else [])
    candidate = SimpleNamespace(content=content)
    return SimpleNamespace(candidates=[candidate], function_calls=function_calls or None)


def make_call(name, args):
    return SimpleNamespace(name=name, args=args)


class FakeToolContent:
    """SDK-free stand-in for DefaultToolContentAdapter."""

    def model_turn(self, function_calls):
        return {"role": "model", "calls": list(function_calls)}

    def function_response_part(self, call, outcome, name, args):
        payload = dict(outcome.result) if outcome.ok else {"error": outcome.error}
        return {"role": "function_response", "name": name, "payload": payload}

    def function_response_turn(self, responses):
        return {"role": "user", "responses": list(responses)}


class FakeStreamClient:
    """Yields canned chunk sequences for successive generate calls."""

    def __init__(self, rounds: list[list]):
        self.rounds = rounds
        self.call_index = 0
        self.last_config = None
        self.contents_seen: list = []

    async def generate_content_stream(self, model, contents, config):
        self.last_config = config
        self.contents_seen.append(contents)
        seq = self.rounds[min(self.call_index, len(self.rounds) - 1)]
        self.call_index += 1

        async def gen():
            for chunk in seq:
                yield chunk

        return gen()

    @property
    def aio(self):
        return SimpleNamespace(
            models=SimpleNamespace(
                generate_content_stream=self.generate_content_stream
            )
        )


@pytest.fixture
def registry_with_echo_tool() -> ToolRegistry:
    reg = ToolRegistry()
    executed: list[dict] = []

    async def echo(ctx: RequestContext, args: dict) -> ToolOutcome:
        executed.append(args)
        return ToolOutcome(ok=True, result={"echo": args.get("msg", "")})

    reg.register(
        ToolSpec(
            name="echo",
            description="echo",
            parameters={"type": "object", "properties": {"msg": {"type": "string"}}},
        ),
        echo,
    )
    reg.executed = executed  # type: ignore[attr-defined]
    return reg


async def test_tool_call_executes_and_result_returned(registry_with_echo_tool):
    cfg = Config(gemini_api_key="k", gemini_max_tool_rounds=5)
    # Round 0: some text, then a tool call. Round 1: the final answer.
    rounds = [
        [
            make_chunk(text="let me "),
            make_chunk(function_calls=[make_call("echo", {"msg": "hi"})]),
        ],
        [make_chunk(text="done: hi")],
    ]
    client = FakeStreamClient(rounds)
    svc = GeminiService(cfg, registry_with_echo_tool, client=client,
                        config_builder=lambda s, t: None,
                        tool_content=FakeToolContent())
    seen: list[str] = []
    result = await svc.stream_turn(
        system_instruction="sys",
        contents=[],
        request_ctx=make_request_context(),
        on_text=lambda t: seen.append(t),
    )
    assert result.tool_rounds_used == 1
    assert result.text == "done: hi"
    assert "".join(seen) == "let me done: hi"
    # The tool actually executed with validated arguments.
    assert registry_with_echo_tool.executed == [{"msg": "hi"}]  # type: ignore[attr-defined]
    # Tool result was fed back: a second stream call followed the tool round.
    assert client.call_index == 2
    # The fed-back contents include the model tool-call turn AND the
    # function-response turn produced by the tool executor.
    fed_back = client.contents_seen[1]
    model_turns = [c for c in fed_back if isinstance(c, dict) and "calls" in c]
    response_turns = [c for c in fed_back if isinstance(c, dict) and "responses" in c]
    assert model_turns, "model tool-call turn missing from fed-back contents"
    assert response_turns, "function-response turn missing from fed-back contents"
    assert response_turns[-1]["responses"][0]["role"] == "function_response"


async def test_max_tool_rounds_enforced(registry_with_echo_tool):
    cfg = Config(gemini_api_key="k", gemini_max_tool_rounds=2)
    call_round = [make_chunk(function_calls=[make_call("echo", {"msg": "x"})])]
    client = FakeStreamClient([call_round])
    svc = GeminiService(cfg, registry_with_echo_tool, client=client,
                        config_builder=lambda s, t: None,
                        tool_content=FakeToolContent())
    result = await svc.stream_turn(
        system_instruction="sys", contents=[], request_ctx=make_request_context()
    )
    assert result.tool_rounds_used == 2
    assert result.stopped_early is True
    assert client.call_index == 3  # never exceeded max rounds


async def test_unknown_tool_returns_error_not_crash():
    cfg = Config(gemini_api_key="k")
    reg = ToolRegistry()
    rounds = [
        [make_chunk(function_calls=[make_call("nope", {})])],
        [make_chunk(text="handled")],
    ]
    client = FakeStreamClient(rounds)
    svc = GeminiService(cfg, reg, client=client, config_builder=lambda s, t: None,
                        tool_content=FakeToolContent())
    result = await svc.stream_turn(
        system_instruction="s", contents=[], request_ctx=make_request_context()
    )
    assert result.text == "handled"


async def test_thoughts_never_streamed_to_user():
    cfg = Config(gemini_api_key="k")
    thought_part = SimpleNamespace(text="SECRET REASONING", thought=True)
    answer_part = SimpleNamespace(text="public answer", thought=False)
    chunk = SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[thought_part, answer_part]))],
        function_calls=None,
    )
    client = FakeStreamClient([[chunk]])
    svc = GeminiService(cfg, None, client=client, config_builder=lambda s, t: None)
    seen: list[str] = []
    await svc.stream_turn(
        system_instruction="s", contents=[], request_ctx=make_request_context(),
        on_text=lambda t: seen.append(t),
    )
    assert "SECRET REASONING" not in "".join(seen)
    assert "public answer" in "".join(seen)


async def test_error_translation():
    cfg = Config(gemini_api_key="k")
    svc = GeminiService(cfg, None, client=FakeStreamClient([[]]),
                        config_builder=lambda s, t: None)

    class APIError(Exception):
        pass

    svc._get_client = lambda: SimpleNamespace(  # type: ignore[method-assign]
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content_stream=_raise(APIError("API key not valid"))
            )
        )
    )
    with pytest.raises(Exception, match="GEMINI_API_KEY"):
        await svc.stream_turn(
            system_instruction="s", contents=[], request_ctx=make_request_context()
        )

    svc._get_client = lambda: SimpleNamespace(  # type: ignore[method-assign]
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content_stream=_raise(APIError("429 quota exceeded"))
            )
        )
    )
    with pytest.raises(Exception, match="quota"):
        await svc.stream_turn(
            system_instruction="s", contents=[], request_ctx=make_request_context()
        )


def _raise(exc):
    async def fn(*a, **k):
        raise exc

    return fn