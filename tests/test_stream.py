"""流式输出、输入校验与 MCP session 重建的单元测试（不打真实 LLM / MCP）。"""
import asyncio
import json

import pytest
from pydantic import BaseModel

from rag_api import api_agent as m

ALICE = {"Authorization": "Bearer key_alice"}


class _Chunk:
    def __init__(self, content="", type="ai", tool_call_chunks=None):
        self.content = content
        self.type = type
        self.tool_call_chunks = tool_call_chunks or []


class _ScriptedAgent:
    """按脚本逐条 yield 消息 chunk 的假 Agent。"""

    def __init__(self, chunks=None, error=None):
        self._chunks = chunks or []
        self._error = error
        self.consumed = 0

    async def astream(self, payload, config=None, stream_mode=None):
        for chunk in self._chunks:
            self.consumed += 1
            yield chunk, {}
        if self._error is not None:
            raise self._error


# ---------- 流式过滤逻辑 ----------

def test_direct_answer_streams_progressively():
    agent = _ScriptedAgent(chunks=[_Chunk("你"), _Chunk("好")])

    async def scenario():
        gen = m.iter_answer_text(agent, "hi", {})
        first = await anext(gen)
        consumed_after_first = agent.consumed
        rest = [text async for text in gen]
        return first, consumed_after_first, rest

    first, consumed_after_first, rest = asyncio.run(scenario())
    assert first == "你"
    assert consumed_after_first == 1    # 只消费了一个 chunk 就已产出，不是等结束一次性吐
    assert rest == ["好"]


def test_tool_messages_and_tool_call_chunks_are_filtered():
    agent = _ScriptedAgent(chunks=[
        _Chunk(content="", tool_call_chunks=[{"name": "search_knowledge"}]),
        _Chunk(content="[docs/a.md]\n检索内容", type="tool"),
        _Chunk(content="最终回答"),
    ])

    async def collect():
        return [text async for text in m.iter_answer_text(agent, "hi", {})]

    assert asyncio.run(collect()) == ["最终回答"]


def test_content_blocks_are_normalized():
    agent = _ScriptedAgent(chunks=[
        _Chunk(content=[{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]),
    ])

    async def collect():
        return [text async for text in m.iter_answer_text(agent, "hi", {})]

    assert asyncio.run(collect()) == ["AB"]


# ---------- HTTP 层：/chat/stream ----------

def _sse_frames(body: str) -> list[str]:
    return [line[6:] for line in body.splitlines() if line.startswith("data: ")]


def test_chat_stream_endpoint_direct_answer(api, client):
    module, sink = api
    module.agent = _ScriptedAgent(chunks=[_Chunk("你"), _Chunk("好")])

    r = client.post("/chat/stream", json={"message": "hi", "thread_id": "t1"}, headers=ALICE)
    assert r.status_code == 200
    frames = _sse_frames(r.text)
    assert frames == [
        json.dumps({"text": "你"}, ensure_ascii=False),
        json.dumps({"text": "好"}, ensure_ascii=False),
        "[DONE]",
    ]
    # 一轮问答只发一条多行 INSERT
    inserts = [q for q in sink["queries"] if q[0].startswith("INSERT")]
    assert len(inserts) == 1
    assert inserts[0][1][:4] == (m.principal_of("key_alice"), "t1", "human", "hi")
    assert inserts[0][1][4:] == (m.principal_of("key_alice"), "t1", "ai", "你好")


def test_chat_stream_endpoint_error_frame(api, client):
    module, sink = api
    module.agent = _ScriptedAgent(error=RuntimeError("secret /path/key"))

    r = client.post("/chat/stream", json={"message": "hi", "thread_id": "t1"}, headers=ALICE)
    frames = _sse_frames(r.text)
    assert frames[-1] == "[DONE]"
    error_payload = json.loads(frames[0])
    assert "secret" not in error_payload["error"]
    assert not [q for q in sink["queries"] if q[0].startswith("INSERT")]


def test_chat_stream_empty_answer_falls_back(api, client):
    module, _ = api
    module.agent = _ScriptedAgent(chunks=[])

    r = client.post("/chat/stream", json={"message": "hi", "thread_id": "t1"}, headers=ALICE)
    frames = _sse_frames(r.text)
    assert frames[0] == json.dumps({"text": "抱歉，我无法生成回答。"}, ensure_ascii=False)
    assert frames[-1] == "[DONE]"


def test_sse_headers_disable_proxy_buffering(api, client):
    module, _ = api
    module.agent = _ScriptedAgent(chunks=[_Chunk("hi")])

    r = client.post("/chat/stream", json={"message": "hi", "thread_id": "t1"}, headers=ALICE)
    assert r.headers["cache-control"] == "no-cache"
    assert r.headers["x-accel-buffering"] == "no"


# ---------- 输入校验 ----------

@pytest.mark.parametrize("message", ["", "   ", "x" * (m.MAX_MESSAGE_CHARS + 1)])
def test_invalid_message_rejected(client, message):
    r = client.post("/chat", json={"message": message, "thread_id": "t1"}, headers=ALICE)
    assert r.status_code == 422


def test_history_query_uses_stable_order(api, client):
    _, sink = api
    client.get("/history", params={"thread_id": "t1"}, headers=ALICE)
    sql, _ = sink["queries"][-1]
    assert "ORDER BY id DESC" in sql


# ---------- MCP session 自动重建 ----------

class _FakeArgs(BaseModel):
    query: str


class _FakeMcpTool:
    def __init__(self, name, fail=False):
        self.name = name
        self.description = "fake"
        self.args_schema = _FakeArgs
        self._fail = fail

    async def ainvoke(self, args):
        if self._fail:
            raise RuntimeError("mcp pipe closed")
        return f"ok:{args['query']}"


class _FakeSessionCM:
    def __init__(self, session):
        self._session = session

    async def __aenter__(self):
        return self._session

    async def __aexit__(self, *exc):
        return False


class _FakeClient:
    def __init__(self):
        self.opened = 0

    def session(self, name):
        self.opened += 1
        session = object()
        return _FakeSessionCM(session)


def test_mcp_manager_rebuilds_session_and_retries(monkeypatch):
    client = _FakeClient()
    opened = {"n": 0}

    async def fake_load(session):
        opened["n"] += 1
        # 第一次打开的 session 里工具调用失败，重建后的 session 正常
        return [_FakeMcpTool("search_knowledge", fail=opened["n"] == 1)]

    monkeypatch.setattr(m, "load_mcp_tools", fake_load)
    manager = m.McpSessionManager(client)

    async def scenario():
        await manager.start()
        proxies = manager.as_langchain_tools()
        result = await proxies[0].ainvoke({"query": "MMR"})
        return result, opened["n"]

    result, opened_count = asyncio.run(scenario())
    assert result == "ok:MMR"
    assert opened_count == 2            # 失败后重建了一次 session
    assert client.opened == 2
