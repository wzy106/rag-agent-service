"""MCP 独立 HTTP 服务边界护栏（Bearer 鉴权 + 固定窗口限流）单元测试。

不 import mcp_rag_server（其顶层会加载 embedding/faiss/reranker），
只测可独立导入的 rag_core.mcp_guard 与 API 侧 MCP 连接头构造。
"""
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

from rag_core.mcp_guard import (
    AUTH_FAILURES_METRIC,
    RATE_LIMITED_METRIC,
    FixedWindowRateLimiter,
    MCPGuardMiddleware,
    load_mcp_guard_config,
    token_bucket_key,
)
from rag_core.metrics import METRICS, MetricsRegistry


class _Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def _ok_app(scope, receive, send):
    body = json.dumps({"ok": True, "path": scope["path"]}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def _call_asgi(
    app,
    path: str = "/mcp",
    method: str = "POST",
    headers: list[tuple[bytes, bytes]] | None = None,
    client: tuple[str, int] = ("127.0.0.1", 12345),
) -> tuple[int, dict[str, str], bytes]:
    """直接以 ASGI 方式调用中间件，便于自定义 client host 与请求头。"""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "root_path": "",
        "headers": headers or [],
        "client": client,
        "server": ("testserver", 80),
    }
    sent: list[dict] = []
    request_sent = False

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    response_headers = {
        name.decode("latin-1").lower(): value.decode("latin-1")
        for name, value in start["headers"]
    }
    return int(start["status"]), response_headers, body


def _auth(token: str) -> list[tuple[bytes, bytes]]:
    return [(b"authorization", f"Bearer {token}".encode("utf-8"))]


def _counter_value(reg: MetricsRegistry, name: str) -> float:
    for line in reg.render().splitlines():
        if line.startswith(name + " "):
            return float(line.split()[-1])
    return 0.0


# ---------- 配置解析 ----------

def test_load_config_defaults_and_env_parsing():
    cfg = load_mcp_guard_config({})
    assert cfg.auth_token == ""
    assert cfg.rate_limit_per_minute == 60

    cfg = load_mcp_guard_config(
        {"MCP_AUTH_TOKEN": "  secret-token  ", "MCP_RATE_LIMIT_PER_MINUTE": "15"}
    )
    assert cfg.auth_token == "secret-token"
    assert cfg.rate_limit_per_minute == 15

    # 0 表示关闭限流
    assert load_mcp_guard_config({"MCP_RATE_LIMIT_PER_MINUTE": "0"}).rate_limit_per_minute == 0
    # 空白 token 视为未配置
    assert load_mcp_guard_config({"MCP_AUTH_TOKEN": "   "}).auth_token == ""

    with pytest.raises(ValueError):
        load_mcp_guard_config({"MCP_RATE_LIMIT_PER_MINUTE": "-1"})
    with pytest.raises(ValueError):
        load_mcp_guard_config({"MCP_RATE_LIMIT_PER_MINUTE": "abc"})


# ---------- 固定窗口限流器 ----------

def test_fixed_window_limiter_allows_limit_then_429_and_resets():
    clock = _Clock()
    limiter = FixedWindowRateLimiter(3, window_seconds=60, clock=clock)

    assert [limiter.allow("k") for _ in range(3)] == [(True, 0)] * 3
    assert limiter.allow("k") == (False, 60)

    clock.advance(59.5)
    assert limiter.allow("k") == (False, 1)
    clock.advance(0.5)
    assert limiter.allow("k") == (True, 0)


def test_fixed_window_limiter_isolates_keys_and_zero_disables():
    clock = _Clock()
    limiter = FixedWindowRateLimiter(1, window_seconds=60, clock=clock)
    assert limiter.allow("a") == (True, 0)
    assert limiter.allow("a") == (False, 60)
    assert limiter.allow("b") == (True, 0)

    disabled = FixedWindowRateLimiter(0, window_seconds=60, clock=clock)
    assert [disabled.allow("x") for _ in range(100)] == [(True, 0)] * 100

    with pytest.raises(ValueError):
        FixedWindowRateLimiter(-1)
    with pytest.raises(ValueError):
        FixedWindowRateLimiter(1, window_seconds=0)


def test_fixed_window_limiter_is_thread_safe():
    limiter = FixedWindowRateLimiter(50, window_seconds=60, clock=lambda: 1000.0)

    def worker(_i):
        return limiter.allow("shared")[0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(200)))

    assert sum(results) == 50
    assert results.count(False) == 150


# ---------- 中间件：未配置 token（向后兼容） ----------

def test_middleware_without_token_allows_mcp_and_limits_per_client_host():
    clock = _Clock()
    reg = MetricsRegistry()
    mw = MCPGuardMiddleware(
        _ok_app,
        auth_token="",
        rate_limit_per_minute=2,
        clock=clock,
        metrics=reg,
    )

    assert _call_asgi(mw, client=("10.0.0.1", 1))[0] == 200
    assert _call_asgi(mw, client=("10.0.0.1", 1))[0] == 200
    status, headers, body = _call_asgi(mw, client=("10.0.0.1", 1))
    assert status == 429
    assert headers["retry-after"] == "60"
    assert "detail" in json.loads(body)

    # 不同客户端 host 独立分桶
    assert _call_asgi(mw, client=("10.0.0.2", 1))[0] == 200
    assert reg.render().count(RATE_LIMITED_METRIC) >= 1
    assert _counter_value(reg, RATE_LIMITED_METRIC) == 1.0
    assert _counter_value(reg, AUTH_FAILURES_METRIC) == 0.0


def test_healthz_and_metrics_are_exempt_and_do_not_consume_quota():
    reg = MetricsRegistry()
    mw = MCPGuardMiddleware(
        _ok_app,
        auth_token="secret",
        rate_limit_per_minute=1,
        metrics=reg,
    )

    for _ in range(5):
        assert _call_asgi(mw, path="/healthz", method="GET")[0] == 200
        assert _call_asgi(mw, path="/metrics", method="GET")[0] == 200

    assert _call_asgi(mw, headers=_auth("secret"))[0] == 200
    # 配额仅被上面的 /mcp 请求消耗了 1 次，/healthz /metrics 不占配额
    assert _call_asgi(mw, headers=_auth("secret"))[0] == 429
    # 限流拒绝后探针/指标仍免鉴权可用
    assert _call_asgi(mw, path="/healthz", method="GET")[0] == 200
    assert _call_asgi(mw, path="/metrics", method="GET")[0] == 200


# ---------- 中间件：启用鉴权 ----------

def test_middleware_requires_valid_bearer_token_and_counts_failures():
    reg = MetricsRegistry()
    mw = MCPGuardMiddleware(
        _ok_app,
        auth_token="s3cret",
        rate_limit_per_minute=10,
        metrics=reg,
    )
    assert mw.auth_enabled is True

    for headers in (
        [],
        [(b"authorization", b"Bearer wrong")],
        [(b"authorization", b"Basic s3cret")],
        [(b"authorization", b"s3cret")],
        # 重复 Authorization 头视为无效
        [(b"authorization", b"Bearer s3cret"), (b"authorization", b"Bearer s3cret")],
    ):
        status, response_headers, body = _call_asgi(mw, headers=headers)
        assert status == 401
        assert response_headers["content-type"].startswith("application/json")
        assert response_headers.get("www-authenticate") == "Bearer"
        assert "detail" in json.loads(body)
        assert "s3cret" not in body.decode("utf-8")

    assert _counter_value(reg, AUTH_FAILURES_METRIC) == 5.0
    assert "s3cret" not in reg.render()

    assert _call_asgi(mw, headers=_auth("s3cret"))[0] == 200
    assert _counter_value(reg, AUTH_FAILURES_METRIC) == 5.0
    # 限流分桶 key 是 token 摘要，不含明文 token
    keys = list(mw.limiter._windows)
    assert keys == [token_bucket_key("s3cret")]
    assert all("s3cret" not in key for key in keys)
    # 中间件只保存期望 token 的摘要，不保留明文 token
    assert all("s3cret" not in str(value) for name, value in vars(mw).items() if name != "app")


def test_auth_failure_does_not_consume_rate_limit_quota():
    reg = MetricsRegistry()
    mw = MCPGuardMiddleware(
        _ok_app,
        auth_token="s3cret",
        rate_limit_per_minute=1,
        metrics=reg,
    )
    assert _call_asgi(mw, headers=_auth("wrong"))[0] == 401
    assert _call_asgi(mw, headers=_auth("s3cret"))[0] == 200
    assert _call_asgi(mw, headers=_auth("s3cret"))[0] == 429
    assert _counter_value(reg, RATE_LIMITED_METRIC) == 1.0


def test_middleware_rate_limit_retry_after_and_window_reset():
    clock = _Clock()
    reg = MetricsRegistry()
    mw = MCPGuardMiddleware(
        _ok_app,
        auth_token="s3cret",
        rate_limit_per_minute=2,
        clock=clock,
        metrics=reg,
    )

    assert _call_asgi(mw, headers=_auth("s3cret"))[0] == 200
    assert _call_asgi(mw, headers=_auth("s3cret"))[0] == 200
    status, headers, body = _call_asgi(mw, headers=_auth("s3cret"))
    assert status == 429
    assert headers["retry-after"] == "60"
    assert "2" in json.loads(body)["detail"]
    assert _counter_value(reg, RATE_LIMITED_METRIC) == 1.0

    clock.advance(60)
    assert _call_asgi(mw, headers=_auth("s3cret"))[0] == 200


def test_middleware_defaults_to_shared_metrics_registry():
    mw = MCPGuardMiddleware(_ok_app)
    assert mw._metrics is METRICS
    assert mw.auth_enabled is False
    assert mw.limiter.limit == 60


# ---------- Starlette 挂载集成（模拟 FastMCP http_app middleware 列表） ----------

def test_starlette_middleware_wiring_exposes_metrics_and_exempts_probes():
    reg = MetricsRegistry()

    async def ok_endpoint(_request):
        return JSONResponse({"ok": True})

    async def metrics_endpoint(_request):
        return PlainTextResponse(reg.render())

    app = Starlette(
        routes=[
            Route("/mcp", ok_endpoint, methods=["POST"]),
            Route("/healthz", ok_endpoint, methods=["GET"]),
            Route("/metrics", metrics_endpoint, methods=["GET"]),
        ],
        middleware=[
            Middleware(
                MCPGuardMiddleware,
                auth_token="tok",
                rate_limit_per_minute=2,
                metrics=reg,
            )
        ],
    )
    from fastapi.testclient import TestClient

    client = TestClient(app)
    assert client.get("/healthz").status_code == 200
    assert client.get("/metrics").status_code == 200

    assert client.post("/mcp").status_code == 401
    assert client.post("/mcp", headers={"Authorization": "Bearer tok"}).status_code == 200
    assert client.post("/mcp", headers={"Authorization": "Bearer tok"}).status_code == 200
    limited = client.post("/mcp", headers={"Authorization": "Bearer tok"})
    assert limited.status_code == 429
    assert limited.headers["retry-after"] == "60"

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert AUTH_FAILURES_METRIC in metrics.text
    assert RATE_LIMITED_METRIC in metrics.text
    assert "tok" not in metrics.text


# ---------- API 侧 MCP 连接配置 ----------

def test_api_mcp_connection_config_adds_bearer_header_only_when_token_set(monkeypatch):
    from rag_api import api_agent as m

    monkeypatch.setattr(m, "MCP_URL", "http://mcp-rag:8001/mcp")
    monkeypatch.setattr(m, "MCP_AUTH_TOKEN", "tok-123")
    cfg = m._mcp_connection_config()
    assert cfg["transport"] == "streamable_http"
    assert cfg["url"] == "http://mcp-rag:8001/mcp"
    assert cfg["headers"] == {"Authorization": "Bearer tok-123"}

    monkeypatch.setattr(m, "MCP_AUTH_TOKEN", "")
    cfg = m._mcp_connection_config()
    assert cfg["transport"] == "streamable_http"
    assert "headers" not in cfg

    # stdio 本地回退不加 HTTP 头
    monkeypatch.setattr(m, "MCP_URL", "")
    monkeypatch.setattr(m, "MCP_AUTH_TOKEN", "tok-123")
    cfg = m._mcp_connection_config()
    assert cfg["transport"] == "stdio"
    assert cfg["args"][-1].endswith("mcp_rag_server.py")
    assert "headers" not in cfg
