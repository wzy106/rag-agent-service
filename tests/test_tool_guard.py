"""工具轮次护栏与 GraphRecursionError 友好降级测试（不打真实 LLM/MCP）。"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest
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
        return ModelRequest(model=object(), messages=messages, tools=[{"name": "search_knowledge", "description": "d", "parameters": {}}])

    def tool_response():
        return m.ModelResponse(result=[_ai_with_tools("call_next")])

    msgs = [SimpleNamespace(type="human", content="MMR 是什么？")]
    calls = []

    def handler(req):
        calls.append(req)
        if not req.tools:  # 护栏收束调用：禁止工具
            assert any("禁止" in str(getattr(x, "content", "")) or "不要再请求调用任何工具" in str(getattr(x, "content", "")) for x in req.messages)
            return m.ModelResponse(result=[AIMessage(content="基于已有资料的回答")])
        return tool_response()

    # 前两轮工具调用允许
    assert mw.wrap_model_call(request(msgs), handler).result[0].content != "基于已有资料的回答"
    msgs += [_ai_with_tools("call_1"), _ai_with_tools("call_2")]
    wrapped = mw.wrap_model_call(request(msgs), handler)
    assert wrapped.result[0].content == "基于已有资料的回答"
    assert not wrapped.result[0].tool_calls
    assert len(calls) == 3  # 首次 + 触发轮的模型调用 + tools=[] 的收束调用
    assert sum(1 for req in calls if not req.tools) == 1
    # 最终回答（无 tool_calls）即使在轮次用满时也照常放行
    final = m.ModelResponse(result=[AIMessage(content="最终答案")])
    assert mw.wrap_model_call(request(msgs), lambda r: final) is final


def test_tool_round_guard_falls_back_when_converge_call_fails():
    mw = m.ToolRoundGuardMiddleware(max_rounds=1)
    msgs = [SimpleNamespace(type="human", content="MMR 是什么？"), _ai_with_tools("call_1")]

    def handler(req):
        if not req.tools:
            raise RuntimeError("guard converge failed")
        return m.ModelResponse(result=[_ai_with_tools("call_next")])

    req = ModelRequest(model=object(), messages=msgs, tools=[{"name": "search_knowledge", "description": "d", "parameters": {}}])
    wrapped = mw.wrap_model_call(req, handler)
    assert wrapped.result[0].content == m.LOOP_GUARD_TEXT
    assert "rag_tool_round_guard_fallback_total" in m.METRICS.render()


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
    # 第 3 次触发护栏 → 再用 tools=[] 收束调一次；脚本模型仍吐 tool_calls → 回退固定提示
    assert model.calls == 4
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
    assert calls == 3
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


class _GuardRecoverModel(BaseChatModel):
    """前 2 次返回 tool_calls，第 3 次（护栏收束调用）返回最终答案。"""

    calls: int = 0

    @property
    def _llm_type(self):
        return "guard-recover"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.calls <= 2:
            msg = AIMessage(content="", tool_calls=[_tool_call(f"call_{self.calls}")])
        else:
            msg = AIMessage(content="基于已有资料的回答")
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_graph_guard_recovers_with_context_answer():
    search = StructuredTool.from_function(
        func=lambda query: "[docs/a.md#0123456789abcdef]\nMMR 资料",
        name="search_knowledge",
        description="search knowledge",
    )
    model = _GuardRecoverModel()
    agent = create_agent(
        model,
        tools=[search],
        middleware=[m.ToolRoundGuardMiddleware(max_rounds=1)],
        system_prompt="system",
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "MMR 是什么？"}]},
        config={"recursion_limit": 10},
    )
    assert model.calls == 3               # 1 轮工具 + 护栏收束调用
    assert result["messages"][-1].content == "基于已有资料的回答"
    assert "rag_tool_round_guard_answered_total" in m.METRICS.render()
