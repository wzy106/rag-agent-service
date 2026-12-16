"""API 多轮 query rewrite：改写生效、首轮跳过、失败回退、流式路径。"""
from types import SimpleNamespace

from rag_api import api_agent as m

ALICE = {"Authorization": "Bearer key_alice"}
HISTORY = [
    SimpleNamespace(type="human", content="MMR 是什么？"),
    SimpleNamespace(type="ai", content="MMR 是最大边际相关性检索。"),
]


class _StateAgent:
    def __init__(self, history, answer="答"):
        self.history = history
        self.answer = answer
        self.inputs = []

    async def aget_state(self, config):
        return SimpleNamespace(values={"messages": self.history})

    async def ainvoke(self, payload, config=None):
        self.inputs.append(payload)
        return {"messages": [SimpleNamespace(type="ai", content=self.answer)]}

    async def astream(self, payload, config=None, stream_mode=None):
        self.inputs.append(payload)
        chunk = SimpleNamespace(type="ai", content=self.answer, tool_call_chunks=[])
        yield chunk, {}


class _FakeRewriter:
    def __init__(self, content="MMR 和普通相似度检索有什么区别？", error=None):
        self.content = content
        self.error = error
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(content=self.content)


def test_chat_rewrites_followup_query(api, client):
    module, _ = api
    agent = _StateAgent(HISTORY)
    rewriter = _FakeRewriter()
    module.agent = agent
    module.rewriter_model = rewriter

    r = client.post(
        "/chat",
        json={"message": "它和普通相似度检索有什么区别？", "thread_id": "t1"},
        headers=ALICE,
    )
    assert r.status_code == 200
    sent = agent.inputs[0]["messages"][0]["content"]
    assert sent == "MMR 和普通相似度检索有什么区别？"
    assert len(rewriter.calls) == 1


def test_chat_keeps_original_message_in_history_write(api, client):
    module, sink = api
    module.agent = _StateAgent(HISTORY)
    module.rewriter_model = _FakeRewriter()

    original = "它和普通相似度检索有什么区别？"
    client.post("/chat", json={"message": original, "thread_id": "t1"}, headers=ALICE)
    insert = [q for q in sink["queries"] if q[0].startswith("INSERT")][0]
    assert insert[1][3] == original        # MySQL 展示层保存原话，不是改写后的查询


def test_chat_first_turn_skips_rewrite(api, client):
    module, _ = api
    agent = _StateAgent([])
    rewriter = _FakeRewriter()
    module.agent = agent
    module.rewriter_model = rewriter

    r = client.post("/chat", json={"message": "MMR 是什么？", "thread_id": "t1"}, headers=ALICE)
    assert r.status_code == 200
    assert rewriter.calls == []
    assert agent.inputs[0]["messages"][0]["content"] == "MMR 是什么？"


def test_chat_falls_back_when_rewrite_fails(api, client):
    module, _ = api
    agent = _StateAgent(HISTORY)
    rewriter = _FakeRewriter(error=TimeoutError("rewrite timeout"))
    module.agent = agent
    module.rewriter_model = rewriter

    r = client.post(
        "/chat",
        json={"message": "它和普通检索有什么区别？", "thread_id": "t1"},
        headers=ALICE,
    )
    assert r.status_code == 200
    assert agent.inputs[0]["messages"][0]["content"] == "它和普通检索有什么区别？"


def test_chat_stream_uses_rewritten_query(api, client):
    module, _ = api
    agent = _StateAgent(HISTORY, answer="流式答案")
    module.agent = agent
    module.rewriter_model = _FakeRewriter()

    r = client.post(
        "/chat/stream",
        json={"message": "它和普通相似度检索有什么区别？", "thread_id": "t1"},
        headers=ALICE,
    )
    assert r.status_code == 200
    assert "流式答案" in r.text
    assert agent.inputs[0]["messages"][0]["content"] == "MMR 和普通相似度检索有什么区别？"


def test_resolve_query_disabled_returns_original(monkeypatch):
    import asyncio

    agent = _StateAgent(HISTORY)
    rewriter = _FakeRewriter()
    monkeypatch.setattr(m, "ENABLE_QUERY_REWRITE", False)
    out = asyncio.run(m.resolve_query(agent, rewriter, {}, "它是什么？"))
    assert out == "它是什么？"
    assert rewriter.calls == []
