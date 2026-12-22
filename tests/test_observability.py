"""可观测性（指标/JSON 日志）、CORS、配置校验、引用校验与反馈导出测试。"""
import asyncio
import json
import threading

import pytest
from pydantic import ValidationError

from rag_api.settings import Settings
from rag_core.citations import validate_citations
from rag_core.feedback_export import feedback_row_to_badcase
from rag_core.logging_utils import log_event
from rag_core.metrics import MetricsRegistry

ALICE = {"Authorization": "Bearer key_alice"}


# ---------- 指标注册表 ----------

def test_metrics_registry_renders_counter_and_histogram():
    reg = MetricsRegistry()
    reg.inc("demo_requests_total", method="GET", status=200)
    reg.inc("demo_requests_total", 2, method="GET", status=200)
    reg.observe("demo_latency_seconds", 0.03)
    reg.observe("demo_latency_seconds", 2.0)
    text = reg.render()
    assert "# TYPE demo_requests_total counter" in text
    assert 'demo_requests_total{method="GET",status="200"} 3' in text
    assert "# TYPE demo_latency_seconds histogram" in text
    assert 'demo_latency_seconds_bucket{le="0.05"} 1' in text
    assert 'demo_latency_seconds_bucket{le="2.5"} 2' in text
    assert 'demo_latency_seconds_bucket{le="+Inf"} 2' in text
    assert "demo_latency_seconds_count 2" in text
    assert "demo_latency_seconds_sum 2.03" in text


def test_metrics_registry_is_thread_safe():
    reg = MetricsRegistry()

    def worker():
        for _ in range(50):
            reg.inc("thread_counter_total", label="x")
            reg.observe("thread_latency_seconds", 0.01)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    text = reg.render()
    assert 'thread_counter_total{label="x"} 400' in text
    assert "thread_latency_seconds_count 400" in text


def test_metrics_endpoint_exposes_request_and_chat_counters(api, client):
    client.post("/chat", json={"message": "hi", "thread_id": "t1"}, headers=ALICE)
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    assert "rag_http_requests_total" in r.text
    assert "rag_http_request_duration_seconds_bucket" in r.text
    assert 'rag_chat_requests_total{channel="json"}' in r.text
    assert 'rag_http_requests_total{method="POST",path="/chat",status="200"}' in r.text


def test_unknown_paths_aggregate_to_unmatched_label(client):
    client.get("/no-such-route/111")
    client.get("/no-such-route/222")
    r = client.get("/metrics")
    assert 'path="<unmatched>"' in r.text
    assert "/no-such-route/111" not in r.text
    assert "/no-such-route/222" not in r.text


def test_unhandled_exception_is_recorded_as_500(api):
    module, _ = api
    from starlette.requests import Request

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "DELETE",
        "scheme": "http",
        "path": "/__boom_unique__",
        "raw_path": b"/__boom_unique__",
        "query_string": b"",
        "headers": [],
        "server": ("testserver", 80),
        "client": ("testclient", 50000),
        "root_path": "",
    }

    async def failing_call_next(_request):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        asyncio.run(module.request_context(Request(scope), failing_call_next))

    text = module.METRICS.render()
    assert 'rag_http_requests_total{method="DELETE",path="<unmatched>",status="500"}' in text


def test_metrics_token_protects_endpoint(api, client, monkeypatch):
    module, _ = api
    monkeypatch.setattr(module, "METRICS_TOKEN", "metrics-secret")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = client.get("/metrics", headers={"Authorization": "Bearer metrics-secret"})
    assert ok.status_code == 200
    assert "metrics-secret" not in ok.text


# ---------- 结构化日志 ----------

def test_log_event_writes_json_line(capsys):
    log_event("demo_event", level="warning", request_id="r1", elapsed_ms=12.5)
    line = capsys.readouterr().err.strip().splitlines()[-1]
    record = json.loads(line)
    assert record["event"] == "demo_event"
    assert record["level"] == "warning"
    assert record["request_id"] == "r1"
    assert record["elapsed_ms"] == 12.5
    assert "ts" in record


# ---------- CORS 白名单 ----------

def test_cors_rejects_unlisted_origin(client):
    r = client.get("/healthz", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers


def test_cors_allows_whitelisted_origin(client):
    r = client.get("/healthz", headers={"Origin": "http://127.0.0.1:8000"})
    assert r.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"


# ---------- Settings 校验 ----------

def test_settings_production_rejects_wildcard_cors():
    s = Settings(app_env="production", cors_origins="*")
    with pytest.raises(ValueError):
        _ = s.cors_origin_list

    ok = Settings(app_env="production", cors_origins="https://app.example.com")
    assert ok.cors_origin_list == ["https://app.example.com"]


def test_settings_history_window_validation():
    with pytest.raises(ValidationError):
        Settings(history_trigger_messages=10, history_keep_messages=10)


def test_settings_dev_allows_wildcard_cors():
    s = Settings(app_env="development", cors_origins="*")
    assert s.cors_origin_list == ["*"]


# ---------- 引用校验与反馈导出 ----------

def test_validate_citations_marks_cited_and_invalid():
    tool_texts = [
        "[docs/a.md#0123456789abcdef]\n资料A\n\n[docs/b.md#fedcba9876543210]\n资料B"
    ]
    answer = "结论一 [docs/a.md#0123456789abcdef]，结论二 [docs/x.md#ffffffffffffffff]"
    citations, invalid = validate_citations(tool_texts, answer)
    assert [c["cited"] for c in citations] == [True, False]
    assert invalid == [
        {"source": "docs/x.md", "chunk_id": "ffffffffffffffff", "ref": "docs/x.md#ffffffffffffffff"}
    ]


def test_validate_citations_maps_placeholder_source_by_chunk_id():
    tool_texts = ["[docs/a.md#0123456789abcdef]\n资料A"]
    answer = "结论一 [source#0123456789abcdef]，结论二 [source#ffffffffffffffff]"
    citations, invalid = validate_citations(tool_texts, answer)
    assert citations[0]["cited"] is True
    assert invalid == [
        {"source": "source", "chunk_id": "ffffffffffffffff", "ref": "source#ffffffffffffffff"}
    ]


def test_feedback_row_to_badcase():
    row = (7, "owner1", "t1", "问题", "回答", "资料不足", "2026-01-01 00:00:00")
    record = feedback_row_to_badcase(row, rating="down")
    assert record["feedback_id"] == 7
    assert record["owner"] == "owner1"
    assert record["question"] == "问题"
    assert record["answer"] == "回答"
    assert record["comment"] == "资料不足"
    assert record["rating"] == "down"
    assert record["status"] == "needs_review"


# ---------- OpenTelemetry tracing ----------

def test_tracing_disabled_by_default(monkeypatch):
    from rag_core import tracing

    monkeypatch.delenv("OTEL_TRACING_ENABLED", raising=False)
    monkeypatch.setattr(tracing, "_provider", None)
    assert tracing.setup_tracing() is False
    assert tracing.get_trace_id() == ""


def test_tracing_middleware_creates_span(api, client, monkeypatch):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from rag_core import tracing

    exporter = InMemorySpanExporter()
    monkeypatch.setattr(tracing, "_provider", None)
    assert tracing.setup_tracing(exporter=exporter, service_name="test-agent") is True
    r = client.get("/healthz")
    assert r.headers.get("x-trace-id")
    spans = exporter.get_finished_spans()
    http_spans = [s for s in spans if s.name == "http.request"]
    assert http_spans
    assert http_spans[-1].attributes.get("http.response.status_code") == 200


def test_mcp_metrics_exist_after_tool_proxy_call(monkeypatch):
    """API 侧 MCP 代理调用记录计数/耗时指标（不触发真实 MCP）。"""
    import asyncio
    from pydantic import BaseModel
    from rag_api import api_agent as m

    class _Args(BaseModel):
        query: str

    class _Tool:
        name = "search_knowledge"
        description = "fake"
        args_schema = _Args

        async def ainvoke(self, args):
            return "ok"

    async def fake_load(session):
        return [_Tool()]

    monkeypatch.setattr(m, "load_mcp_tools", fake_load)

    class _Client:
        def session(self, name):
            class _CM:
                async def __aenter__(self_inner):
                    return object()

                async def __aexit__(self_inner, *exc):
                    return False

            return _CM()

    async def scenario():
        mgr = m.McpSessionManager(_Client())  # type: ignore[arg-type]
        await mgr.start()
        tools = mgr.as_langchain_tools()
        await tools[0].ainvoke({"query": "MMR"})
        await mgr.close()

    asyncio.run(scenario())
    text = m.METRICS.render()
    assert 'rag_mcp_calls_total{tool="search_knowledge"}' in text
    assert 'rag_mcp_call_duration_seconds_count{tool="search_knowledge"}' in text
