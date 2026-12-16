"""Agent 路径确定性拒答（middleware + graph + stream 状态回退）测试。"""
from types import SimpleNamespace

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool

from rag_api import api_agent as m
from rag_api.api_agent import AnswerabilityMiddleware, EMPTY_RETRIEVAL_MARKER, REFUSAL_TEXT


def _msg(role, content):
    return SimpleNamespace(type=role, content=content)


def _state(*messages):
    return {"messages": list(messages)}


# ---------- middleware 纯逻辑 ----------

def test_middleware_ignores_when_no_tool_result():
    mw = AnswerabilityMiddleware()
    assert mw.before_model(_state(_msg("human", "MMR 是什么？")), None) is None


def test_middleware_refuses_when_all_tools_empty():
    mw = AnswerabilityMiddleware()
    out = mw.before_model(
        _state(_msg("human", "FastAPI 4.0 路线图？"), _msg("tool", EMPTY_RETRIEVAL_MARKER)),
        None,
    )
    assert out["jump_to"] == "end"
    assert out["messages"][0].content == REFUSAL_TEXT


def test_middleware_does_not_use_previous_turn_empty_tool():
    mw = AnswerabilityMiddleware()
    state = _state(
        _msg("human", "上一轮问题"),
        _msg("tool", EMPTY_RETRIEVAL_MARKER),
        _msg("ai", REFUSAL_TEXT),
        _msg("human", "新问题"),
    )
    assert mw.before_model(state, None) is None


def test_middleware_does_not_refuse_when_any_tool_returns_content():
    mw = AnswerabilityMiddleware()
    state = _state(
        _msg("human", "问题"),
        _msg("tool", EMPTY_RETRIEVAL_MARKER),
        _msg("tool", "检索到相关资料"),
    )
    assert mw.before_model(state, None) is None


# ---------- 真实 create_agent 图跳转（假模型）----------

class _ScriptedChatModel(BaseChatModel):
    calls: int = 0
    second_answer: str = "模型凭先验编的答案"

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        if self.calls == 1:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_knowledge",
                        "args": {"query": "FastAPI 4.0 路线图"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        else:
            msg = AIMessage(content=self.second_answer)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _build_agent(tool_result: str, second_answer: str = "模型凭先验编的答案"):
    search = StructuredTool.from_function(
        func=lambda query: tool_result,
        name="search_knowledge",
        description="search knowledge",
    )
    model = _ScriptedChatModel(second_answer=second_answer)
    agent = create_agent(
        model,
        tools=[search],
        middleware=[AnswerabilityMiddleware()],
        system_prompt="system",
    )
    return agent, model


def test_graph_jumps_to_refusal_without_second_model_call():
    agent, model = _build_agent(EMPTY_RETRIEVAL_MARKER)
    result = agent.invoke({"messages": [{"role": "user", "content": "FastAPI 4.0 路线图？"}]})
    assert model.calls == 1                 # 没有第二次模型调用，也就不会凭先验编造
    assert result["messages"][-1].content == REFUSAL_TEXT


def test_graph_still_answers_when_tool_returns_results():
    agent, model = _build_agent("知识库资料：MMR 是最大边际相关性检索。", "基于资料的答案")
    result = agent.invoke({"messages": [{"role": "user", "content": "MMR 是什么？"}]})
    assert model.calls == 2
    assert result["messages"][-1].content == "基于资料的答案"


def test_graph_async_sufficiency_false_refuses_without_model_call():
    import asyncio

    async def check(question, context):
        assert "FastAPI 4.0 路线图" in question
        assert "不相关资料" in context
        return False

    search = StructuredTool.from_function(
        func=lambda query: "不相关资料",
        name="search_knowledge",
        description="search knowledge",
    )
    model = _ScriptedChatModel()
    agent = create_agent(
        model,
        tools=[search],
        middleware=[AnswerabilityMiddleware(sufficiency_check=check)],
        system_prompt="system",
    )
    result = asyncio.run(
        agent.ainvoke({"messages": [{"role": "user", "content": "FastAPI 4.0 路线图？"}]})
    )
    assert model.calls == 1
    assert result["messages"][-1].content == REFUSAL_TEXT


def test_graph_async_sufficiency_true_allows_answer():
    import asyncio

    async def check(question, context):
        return True

    search = StructuredTool.from_function(
        func=lambda query: "MMR 资料",
        name="search_knowledge",
        description="search knowledge",
    )
    model = _ScriptedChatModel(second_answer="资料中的答案")
    agent = create_agent(
        model,
        tools=[search],
        middleware=[AnswerabilityMiddleware(sufficiency_check=check)],
        system_prompt="system",
    )
    result = asyncio.run(
        agent.ainvoke({"messages": [{"role": "user", "content": "MMR 是什么？"}]})
    )
    assert model.calls == 2
    assert result["messages"][-1].content == "资料中的答案"


# ---------- SSE 流：middleware 注入的拒答不走 token 流，从 state 兜底 ----------

class _NoTokenRefusalAgent:
    async def astream(self, payload, config=None, stream_mode=None):
        if False:
            yield None, {}

    async def aget_state(self, config):
        return SimpleNamespace(values={"messages": [AIMessage(content=REFUSAL_TEXT)]})


def test_stream_surfaces_state_refusal(api, client):
    module, _ = api
    module.agent = _NoTokenRefusalAgent()
    r = client.post(
        "/chat/stream",
        json={"message": "FastAPI 4.0 路线图？", "thread_id": "t1"},
        headers={"Authorization": "Bearer key_alice"},
    )
    assert r.status_code == 200
    assert REFUSAL_TEXT in r.text
    assert "data: [DONE]" in r.text
