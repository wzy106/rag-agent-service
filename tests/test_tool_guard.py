"""工具轮次护栏与 GraphRecursionError 友好降级测试（不打真实 LLM/MCP）。"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.errors import GraphRecursionError

from rag_api import api_agent as m
from pydantic import ValidationError

from rag_api.settings import Settings

ALICE = {"Authorization": "Bearer key_alice"}


def _tool_call(call_id: str) -> dict:
    return {
        "name": "search_knowledge",
        "args": {"query": "MMR"},
        "id": call_id,
        "type": "tool_call",
    }


def _ai_with_tools(call_id: str):
    return AIMessage(content="", tool_calls=[_tool_call(call_id)])


def _state(*messages):
    return {"messages": list(messages)}


def test_settings_default_agent_max_tool_rounds():
    s = Settings(_env_file=None)
    assert s.agent_max_tool_rounds == 2 and s.recursion_limit == 12
    assert Settings(_env_file=None, recursion_limit=16, agent_max_tool_rounds=3).agent_max_tool_rounds == 3
    with pytest.raises(ValidationError):
        Settings(_env_file=None, recursion_limit=15, agent_max_tool_rounds=3)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, recursion_limit=10, agent_max_tool_rounds=2)


def test_tool_round_guard_triggers_when_tool_call_round_exceeds_limit():
    mw = m.ToolRoundGuardMiddleware(max_rounds=2)

    def request(messages):
        return SimpleNamespace(messages=messages)

    def tool_response():
        return m.ModelResponse(result=[_ai_with_tools("call_next")])

    # 前两轮工具调用允许，第三轮工具调用被替换为普通 AI 文本
    msgs = [SimpleNamespace(type="human", content="MMR 是什么？")]
    assert mw.wrap_model_call(request(msgs), lambda r: tool_response()) is not None
    msgs += [_ai_with_tools("call_1"), _ai_with_tools("call_2")]
    wrapped = mw.wrap_model_call(request(msgs), lambda r: tool_response())
    assert wrapped.result[0].content == m.LOOP_GUARD_TEXT
    assert not wrapped.result[0].tool_calls
    # 最终回答（无 tool_calls）即使在轮次用满时也照常放行
    final = m.ModelResponse(result=[AIMessage(content="最终答案")])
    assert mw.wrap_model_call(request(msgs), lambda r: final) is final


def test_tool_round_guard_ignores_previous_turns():
    mw = m.ToolRoundGuardMiddleware(max_rounds=2)
    old_turn = [_ai_with_tools(f"old_{i}") for i in range(4)]
    messages = [
        SimpleNamespace(type="human", content="上一轮"),
        *old_turn,
        AIMessage(content="上一轮答案"),
        SimpleNamespace(type="human", content="新问题"),
        _ai_with_tools("new_1"),
    ]
    final = m.ModelResponse(result=[AIMessage(content="最终答案")])
    assert mw.wrap_model_call(SimpleNamespace(messages=messages), lambda r: final) is final
    # 新问题第 2 轮工具调用仍允许；第 3 轮才触发
    messages += [_ai_with_tools("new_2")]
    allowed = mw.wrap_model_call(
        SimpleNamespace(messages=messages),
        lambda r: m.ModelResponse(result=[_ai_with_tools("new_3")]),
    )
    assert allowed.result[0].content == m.LOOP_GUARD_TEXT


class _LoopingToolModel(BaseChatModel):
    calls: int = 0

    @property
    def _llm_type(self):
        return "looping-tool"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        msg = AIMessage(
            content="",
            tool_calls=[_tool_call(f"call_{self.calls}")],
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_graph_stops_model_loop_with_guard():
    search = StructuredTool.from_function(
        func=lambda query: "[docs/a.md#0123456789abcdef]\nMMR 资料",
        name="search_knowledge",
        description="search knowledge",
    )
    model = _LoopingToolModel()
    agent = create_agent(
        model,
        tools=[search],
        middleware=[m.ToolRoundGuardMiddleware(max_rounds=2)],
        system_prompt="system",
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "MMR 是什么？"}]},
        config={"recursion_limit": 10},
    )
    # 允许 2 轮工具调用，第 3 轮在 after_model 被拦下（不再执行工具）
    assert model.calls == 3
    assert result["messages"][-1].content == m.LOOP_GUARD_TEXT


def test_friendly_error_maps_graph_recursion():
    assert "检索步骤过多" in m.friendly_error(GraphRecursionError("limit reached"))


class _RecursionChatAgent:
    async def ainvoke(self, payload, config=None):
        raise GraphRecursionError("Recursion limit of 10 reached")


def test_chat_falls_back_on_graph_recursion(api, client):
    module, sink = api
    module.agent = _RecursionChatAgent()
    r = client.post(
        "/chat", json={"message": "MMR 是什么？", "thread_id": "t1"}, headers=ALICE
    )
    assert r.status_code == 200
    body = r.json()
    assert body["reply"] == m.LOOP_GUARD_TEXT
    assert body["citations"] == [] and body["invalid_citations"] == []
    # 降级回答同样写入展示层历史，不丢用户这一轮
    assert [q for q in sink["queries"] if q[0].startswith("INSERT")]
    assert "rag_agent_recursion_fallback_total" in module.METRICS.render()


class _RecursionStreamAgent:
    async def astream(self, payload, config=None, stream_mode=None):
        raise GraphRecursionError("Recursion limit of 10 reached")
        yield  # pragma: no cover

    async def aget_state(self, config):
        return SimpleNamespace(values={"messages": []})


def _sse_events(body: str):
    events = []
    event = None
    for line in body.splitlines():
        if line.startswith("event: "):
            event = line[7:].strip()
        elif line.startswith("data: "):
            events.append((event, json.loads(line[6:].strip())))
            event = None
    return events


def test_stream_falls_back_on_graph_recursion(api, client):
    module, sink = api
    module.agent = _RecursionStreamAgent()
    r = client.post(
        "/chat/stream",
        json={"message": "MMR 是什么？", "thread_id": "t1"},
        headers=ALICE,
    )
    assert r.status_code == 200
    events = _sse_events(r.text)
    assert ("token", {"text": m.LOOP_GUARD_TEXT}) in events
    assert all(name != "error" for name, _ in events)
    done = events[-1]
    assert done[0] == "done" and done[1].get("fallback") is True
    assert [q for q in sink["queries"] if q[0].startswith("INSERT")]


def test_graph_async_guard_works_with_ainvoke():
    async def scenario():
        search = StructuredTool.from_function(
            func=lambda query: "资料",
            name="search_knowledge",
            description="search knowledge",
        )
        model = _LoopingToolModel()
        agent = create_agent(
            model,
            tools=[search],
            middleware=[m.ToolRoundGuardMiddleware(max_rounds=1)],
            system_prompt="system",
        )
        res = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "问题"}]},
            config={"recursion_limit": 10},
        )
        return res, model.calls

    res, calls = asyncio.run(scenario())
    assert calls == 2
    assert res["messages"][-1].content == m.LOOP_GUARD_TEXT


class _TwoRoundThenFinalModel(BaseChatModel):
    calls: int = 0

    @property
    def _llm_type(self):
        return "two-round"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.calls <= 2:
            tcs = [_tool_call(f"call_{self.calls}_{i}") for i in range(2)]
            msg = AIMessage(content="", tool_calls=tcs)
        else:
            msg = AIMessage(content="最终答案")
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_full_middleware_stack_two_rounds_fits_default_recursion_limit():
    from langchain.agents.middleware import SummarizationMiddleware

    search = StructuredTool.from_function(
        func=lambda query: "[docs/a.md#0123456789abcdef]\n资料",
        name="search_knowledge",
        description="search knowledge",
    )
    model = _TwoRoundThenFinalModel()
    summary_model = _LoopingToolModel()
    agent = create_agent(
        model,
        tools=[search],
        middleware=[
            m.AnswerabilityMiddleware(),
            m.ToolRoundGuardMiddleware(2),
            SummarizationMiddleware(
                model=summary_model, trigger=("messages", 99), keep=("messages", 10)
            ),
        ],
        system_prompt="system",
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "MMR 是什么？"}]},
        config={"recursion_limit": 12},
    )
    assert result["messages"][-1].content == "最终答案"
    assert model.calls == 3
