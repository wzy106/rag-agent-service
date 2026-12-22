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

def _sse_events(body: str) -> list[tuple[str | None, object]]:
    events = []
    event = None
    for line in body.splitlines():
        if line.startswith("event: "):
            event = line[7:].strip()
        elif line.startswith("data: "):
            data = line[6:].strip()
            try:
                payload = json.loads(data)
            except json.JSONDecodeError:
                payload = data
            events.append((event, payload))
            event = None
    return events


def test_chat_stream_endpoint_direct_answer(api, client):
    module, sink = api
    module.agent = _ScriptedAgent(chunks=[_Chunk("你"), _Chunk("好")])

    r = client.post("/chat/stream", json={"message": "hi", "thread_id": "t1"}, headers=ALICE)
    assert r.status_code == 200
    events = _sse_events(r.text)
    assert events[0] == ("token", {"text": "你"})
    assert events[1] == ("token", {"text": "好"})
    assert events[-1][0] == "done"
    assert events[-1][1]["thread_id"] == "t1"
    assert "elapsed_ms" in events[-1][1]
    # 一轮问答只发一条多行 INSERT
    inserts = [q for q in sink["queries"] if q[0].startswith("INSERT")]
    assert len(inserts) == 1
    assert inserts[0][1][:4] == (m.principal_of("key_alice"), "t1", "human", "hi")
    assert inserts[0][1][4:] == (m.principal_of("key_alice"), "t1", "ai", "你好")


def test_chat_stream_records_first_token_latency_once(api, client):
    """/chat/stream 首 token 延迟单独记直方图；多 token 只记一次。"""
    module, _ = api
    module.agent = _ScriptedAgent(chunks=[_Chunk("你"), _Chunk("好")])

    def count() -> float:
        for line in module.METRICS.render().splitlines():
            if line.startswith("rag_stream_first_token_seconds_count"):
                return float(line.rsplit(" ", 1)[1])
        return 0.0

    before = count()
    r = client.post(
        "/chat/stream",
        json={"message": "hi", "thread_id": "t-metric"},
        headers=ALICE,
    )
    assert r.status_code == 200
    assert count() == before + 1


def test_chat_stream_endpoint_error_frame(api, client):
    module, sink = api
    module.agent = _ScriptedAgent(error=RuntimeError("secret /path/key"))

    r = client.post("/chat/stream", json={"message": "hi", "thread_id": "t1"}, headers=ALICE)
    events = _sse_events(r.text)
    assert events[0][0] == "error"
    assert "secret" not in events[0][1]["error"]
    assert events[-1][0] == "done"
    assert events[-1][1].get("error") is True
    assert not [q for q in sink["queries"] if q[0].startswith("INSERT")]


def test_chat_stream_empty_answer_falls_back(api, client):
    module, _ = api
    module.agent = _ScriptedAgent(chunks=[])

    r = client.post("/chat/stream", json={"message": "hi", "thread_id": "t1"}, headers=ALICE)
    events = _sse_events(r.text)
    assert events[0] == ("token", {"text": "抱歉，我无法生成回答。"})
    assert events[-1][0] == "done"


class _CitedStreamAgent:
    async def astream(self, payload, config=None, stream_mode=None):
        yield _Chunk("答"), {}

    async def aget_state(self, config):
        from types import SimpleNamespace

        return SimpleNamespace(
            values={
                "messages": [
                    SimpleNamespace(type="human", content="问题"),
                    SimpleNamespace(
                        type="tool",
                        content="[docs/a.md#0123456789abcdef]\n检索资料\n\n"
                        "[docs/b.md#fedcba9876543210]\n检索资料2",
                    ),
                    SimpleNamespace(type="ai", content="答"),
                ]
            }
        )


def test_chat_stream_emits_tool_and_citations_events(api, client):
    module, _ = api
    module.agent = _CitedStreamAgent()

    r = client.post("/chat/stream", json={"message": "问题", "thread_id": "t1"}, headers=ALICE)
    assert r.status_code == 200
    events = _sse_events(r.text)
    assert ("token", {"text": "答"}) in events
    tool_events = [payload for event, payload in events if event == "tool"]
    assert tool_events == [{"name": "search_knowledge", "calls": 1, "empty": False}]
    citation_events = [payload for event, payload in events if event == "citations"]
    assert citation_events[0] == {
        "items": [
            {
                "source": "docs/a.md",
                "chunk_id": "0123456789abcdef",
                "ref": "docs/a.md#0123456789abcdef",
                "cited": False,
            },
            {
                "source": "docs/b.md",
                "chunk_id": "fedcba9876543210",
                "ref": "docs/b.md#fedcba9876543210",
                "cited": False,
            },
        ],
        "invalid_refs": [],
    }
    assert events[-1][0] == "done"


class _CitedChatAgent:
    async def ainvoke(self, payload, config=None):
        from types import SimpleNamespace

        return {
            "messages": [
                SimpleNamespace(type="human", content="问题"),
                SimpleNamespace(
                    type="tool",
                    content="[docs/a.md#0123456789abcdef]\n检索资料",
                ),
                SimpleNamespace(type="ai", content="根据资料回答"),
            ]
        }


def test_chat_response_includes_citations_and_thread_id(api, client):
    module, _ = api
    module.agent = _CitedChatAgent()

    r = client.post("/chat", json={"message": "问题", "thread_id": "t1"}, headers=ALICE)
    assert r.status_code == 200
    body = r.json()
    assert body["reply"] == "根据资料回答"
    assert body["thread_id"] == "t1"
    assert body["citations"] == [
        {
            "source": "docs/a.md",
            "chunk_id": "0123456789abcdef",
            "ref": "docs/a.md#0123456789abcdef",
            "cited": False,
        }
    ]
    assert body["invalid_citations"] == []


class _CitedChatAgentWithRefs:
    async def ainvoke(self, payload, config=None):
        from types import SimpleNamespace

        return {
            "messages": [
                SimpleNamespace(type="human", content="问题"),
                SimpleNamespace(
                    type="tool",
                    content="[docs/a.md#0123456789abcdef]\n检索资料",
                ),
                SimpleNamespace(
                    type="ai",
                    content="结论见 [docs/a.md#0123456789abcdef] 和 [docs/x.md#ffffffffffffffff]",
                ),
            ]
        }


def test_chat_response_validates_cited_and_invalid_refs(api, client):
    module, _ = api
    module.agent = _CitedChatAgentWithRefs()

    r = client.post("/chat", json={"message": "问题", "thread_id": "t1"}, headers=ALICE)
    assert r.status_code == 200
    body = r.json()
    assert body["citations"][0]["cited"] is True
    assert body["invalid_citations"] == [
        {"source": "docs/x.md", "chunk_id": "ffffffffffffffff", "ref": "docs/x.md#ffffffffffffffff"}
    ]


def test_feedback_endpoint_inserts_owner_record(api, client):
    _, sink = api
    r = client.post(
        "/feedback",
        json={
            "thread_id": "t1",
            "rating": "down",
            "question": "问题",
            "answer": "回答",
            "comment": "资料不足",
        },
        headers=ALICE,
    )
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
    insert = [q for q in sink["queries"] if q[0].startswith("INSERT")][0]
    assert "feedback" in insert[0]
    assert insert[1] == (
        m.principal_of("key_alice"),
        "t1",
        "问题",
        "回答",
        "down",
        "资料不足",
    )


def test_feedback_endpoint_validates_rating(client):
    r = client.post(
        "/feedback",
        json={"thread_id": "t1", "rating": "maybe"},
        headers=ALICE,
    )
    assert r.status_code == 422


def test_demo_page_served(client):
    r = client.get("/demo")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "/chat/stream" in r.text
    assert "/feedback" in r.text


def test_demo_page_feedback_panel_hidden_rule(client):
    # .feedback{display:flex} 会覆盖浏览器默认的 [hidden]{display:none}，必须有显式规则
    r = client.get("/demo")
    assert ".feedback[hidden]" in r.text
    assert "display: none;" in r.text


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
        await manager.close()
        return result, opened["n"]

    result, opened_count = asyncio.run(scenario())
    assert result == "ok:MMR"
    assert opened_count == 2            # 失败后重建了一次 session
    assert client.opened == 2


def test_mcp_manager_single_flight_reconnect_under_concurrency(monkeypatch):
    client = _FakeClient()
    opened = {"n": 0}

    async def fake_load(session):
        opened["n"] += 1
        return [_FakeMcpTool("search_knowledge", fail=opened["n"] == 1)]

    monkeypatch.setattr(m, "load_mcp_tools", fake_load)
    manager = m.McpSessionManager(client)

    async def scenario():
        await manager.start()
        proxies = manager.as_langchain_tools()
        results = await asyncio.gather(
            proxies[0].ainvoke({"query": "a"}),
            proxies[0].ainvoke({"query": "b"}),
        )
        await manager.close()
        return results

    results = asyncio.run(scenario())
    assert results == ["ok:a", "ok:b"]
    assert opened["n"] == 2             # 两个并发失败只触发一次重建
    assert client.opened == 2


def test_mcp_manager_closes_session_when_tool_load_fails(monkeypatch):
    exited = {"n": 0}

    class _Client:
        def session(self, name):
            class _CM:
                async def __aenter__(self_inner):
                    return object()

                async def __aexit__(self_inner, *exc):
                    exited["n"] += 1
                    return False

            return _CM()

    async def failing_load(session):
        raise RuntimeError("load tools failed")

    monkeypatch.setattr(m, "load_mcp_tools", failing_load)
    manager = m.McpSessionManager(_Client())  # type: ignore[arg-type]

    async def scenario():
        try:
            await manager.start()
            raise AssertionError("expected failure")
        except RuntimeError:
            pass
        return manager.ready

    assert asyncio.run(scenario()) is False
    assert exited["n"] == 1             # 加载失败也要回收已打开的 session/子进程


def test_mcp_manager_ping_checks_session(monkeypatch):
    class _PingSession:
        def __init__(self, ok):
            self.ok = ok

        async def send_ping(self):
            if not self.ok:
                raise RuntimeError("mcp dead")
            return object()

    async def fake_load(session):
        return [_FakeMcpTool("search_knowledge")]

    monkeypatch.setattr(m, "load_mcp_tools", fake_load)

    class _Client:
        def __init__(self, session):
            self._session = session

        def session(self, name):
            session = self._session

            class _CM:
                async def __aenter__(self_inner):
                    return session

                async def __aexit__(self_inner, *exc):
                    return False

            return _CM()

    async def scenario():
        healthy = m.McpSessionManager(_Client(_PingSession(True)))  # type: ignore[arg-type]
        dead = m.McpSessionManager(_Client(_PingSession(False)))  # type: ignore[arg-type]
        await healthy.start()
        await dead.start()
        result = await healthy.ping(), await dead.ping()
        await healthy.close()
        await dead.close()
        return result

    assert asyncio.run(scenario()) == (True, False)


def test_mcp_session_owner_isolation_and_recovery(monkeypatch):
    """传输层失败只取消 owner 任务，不取消调用方任务；下一次调用自动重建。"""
    opened = {"n": 0}

    class _Session:
        pass

    class _CM:
        async def __aenter__(self):
            opened["n"] += 1
            if opened["n"] == 1:
                # 模拟 MCP 传输 task group 失败时取消宿主（进入 CM 的任务）
                owner = asyncio.current_task()
                asyncio.get_running_loop().call_later(0.02, owner.cancel)
            return _Session()

        async def __aexit__(self, *exc):
            return False

    class _Client:
        def session(self, name):
            return _CM()

    async def fake_load(session):
        return [_FakeMcpTool("search_knowledge")]

    monkeypatch.setattr(m, "load_mcp_tools", fake_load)
    manager = m.McpSessionManager(_Client())  # type: ignore[arg-type]

    async def scenario():
        await manager.start()
        await asyncio.sleep(0.05)          # 让模拟的传输层取消命中 owner 任务
        ready_after_crash = manager.ready
        result = await manager.call("search_knowledge", {"query": "q"})
        ready_after = manager.ready
        await manager.close()
        return ready_after_crash, result, ready_after

    ready_after_crash, result, ready_after = asyncio.run(scenario())
    assert ready_after_crash is False
    assert result == "ok:q"
    assert ready_after is True
    assert opened["n"] == 2


def test_mcp_manager_ping_schedules_reconnect_when_not_ready(monkeypatch):
    manager = m.McpSessionManager(object())  # type: ignore[arg-type]
    calls = {"n": 0}
    monkeypatch.setattr(
        manager,
        "_schedule_reconnect",
        lambda: calls.__setitem__("n", calls["n"] + 1),
    )
    assert asyncio.run(manager.ping()) is False
    assert calls["n"] == 1


# ---------- MySQL 展示层：启动失败不阻断，首次访问重试建表 ----------

def test_mysql_table_init_retries_after_startup_failure(api, monkeypatch):
    module, _ = api
    calls = {"n": 0}

    async def flaky_ensure():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("mysql down")

    monkeypatch.setattr(module, "ensure_table", flaky_ensure)
    monkeypatch.setattr(module, "_mysql_tables_ready", False)

    async def scenario():
        try:
            await module._ensure_mysql_tables()
            raise AssertionError("expected failure")
        except RuntimeError:
            pass
        assert module._mysql_tables_ready is False
        await module._ensure_mysql_tables()
        assert module._mysql_tables_ready is True
        await module._ensure_mysql_tables()   # 成功后的后续访问不再重复建表

    asyncio.run(scenario())
    assert calls["n"] == 2


# ---------- 独立 MCP HTTP 服务连接配置 / traceparent 注入 ----------

def test_mcp_connection_config_switches_between_http_and_stdio(monkeypatch):
    monkeypatch.setattr(m, "MCP_URL", "http://mcp-rag:8001/mcp")
    http_cfg = m._mcp_connection_config()
    assert http_cfg["transport"] == "streamable_http"
    assert http_cfg["url"] == "http://mcp-rag:8001/mcp"
    assert "httpx_client_factory" not in http_cfg

    monkeypatch.setattr(m, "MCP_URL", "")
    stdio_cfg = m._mcp_connection_config()
    assert stdio_cfg["transport"] == "stdio"
    assert stdio_cfg["args"][-1].endswith("mcp_rag_server.py")


def test_install_trace_meta_injects_meta_into_call_tool():
    """包装后的 session.call_tool 把共享槽位里的 traceparent 写进请求 _meta。"""
    seen = {}

    class _Session:
        async def call_tool(self, name, arguments=None, **kwargs):
            seen["name"] = name
            seen["meta"] = kwargs.get("meta")
            return "ok"

    session = _Session()
    headers = {"traceparent": "00-abc-def-01"}
    m._install_trace_meta(session, headers)
    m._install_trace_meta(session, headers)  # 重复安装不应套娃
    result = asyncio.run(session.call_tool("search_knowledge", {"query": "q"}))
    assert result == "ok"
    assert seen["meta"] == {"traceparent": "00-abc-def-01"}

    # 无传播头时不添加空 meta
    seen.clear()
    headers.clear()
    asyncio.run(session.call_tool("search_knowledge", {"query": "q"}))
    assert seen["meta"] is None


def test_mcp_manager_propagates_trace_headers_during_call(monkeypatch):
    """call() 捕获当前 trace 上下文供包装后的 call_tool 写进 _meta，结束后必须清理。"""
    seen = {}
    holder = {}

    class _TraceTool:
        name = "search_knowledge"
        description = "fake"
        args_schema = _FakeArgs

        async def ainvoke(self, args):
            seen[args["query"]] = dict(holder["mgr"]._trace_headers)
            return "ok"

    async def fake_load(session):
        return [_TraceTool()]

    monkeypatch.setattr(m, "load_mcp_tools", fake_load)
    monkeypatch.setattr(m, "_trace_carrier", lambda: {"traceparent": "00-aaa-bbb-01"})
    manager = m.McpSessionManager(_FakeClient())  # type: ignore[arg-type]
    holder["mgr"] = manager

    async def scenario():
        await manager.start()
        result = await manager.call("search_knowledge", {"query": "q"})
        return result, dict(manager._trace_headers)

    result, leftover = asyncio.run(scenario())
    assert result == "ok"
    assert seen["q"] == {"traceparent": "00-aaa-bbb-01"}
    assert leftover == {}
