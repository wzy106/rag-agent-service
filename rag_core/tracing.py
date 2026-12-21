"""可选 OpenTelemetry 链路追踪（默认关闭；未安装 SDK 时优雅降级为 no-op）。"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any

_provider = None


def _env_enabled() -> bool:
    return os.getenv("OTEL_TRACING_ENABLED", "0").lower() in ("1", "true", "yes", "on")


def setup_tracing(exporter=None, service_name: str | None = None) -> bool:
    """初始化 TracerProvider。

    - 环境变量 `OTEL_TRACING_ENABLED=1` 或显式传入 exporter 时启用；
    - 导出端点：`OTEL_EXPORTER_OTLP_ENDPOINT`（默认 http://localhost:4318/v1/traces）；
    - 已初始化/open-telemetry 未安装则返回 False，不影响服务启动。
    """
    global _provider
    if _provider is not None:
        return True
    if exporter is None and not _env_enabled():
        return False
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
    except Exception as exc:  # noqa: BLE001
        print(f"[追踪] OpenTelemetry 未安装，跳过：{type(exc).__name__}: {exc}")
        return False

    name = service_name or os.getenv("OTEL_SERVICE_NAME", "rag-agent")
    provider = TracerProvider(resource=Resource.create({"service.name": name}))
    if exporter is None:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        except Exception as exc:  # noqa: BLE001
            print(f"[追踪] OTLP exporter 未安装，跳过：{type(exc).__name__}: {exc}")
            return False
        endpoint = os.getenv(
            "OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318/v1/traces"
        )
        exporter = OTLPSpanExporter(endpoint=endpoint)
        provider.add_span_processor(BatchSpanProcessor(exporter))
    else:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        trace.set_tracer_provider(provider)
    except Exception as exc:  # noqa: BLE001
        print(f"[追踪] 设置 TracerProvider 失败：{type(exc).__name__}: {exc}")
        return False
    _provider = provider
    return True


def get_trace_id() -> str:
    """返回当前 span 的 32 位 trace id；未启用/无 span 返回空串。"""
    try:
        from opentelemetry import trace

        ctx = trace.get_current_span().get_span_context()
        if ctx.is_valid:
            return format(ctx.trace_id, "032x")
    except Exception:  # noqa: BLE001
        pass
    return ""


@contextmanager
def start_span(name: str, attributes: dict[str, Any] | None = None):
    """开启一个 span；OpenTelemetry 不可用时仍 yield None，不影响业务。"""
    try:
        from opentelemetry import trace
    except Exception:  # noqa: BLE001
        yield None
        return
    tracer = trace.get_tracer("rag_agent")
    with tracer.start_as_current_span(
        name,
        attributes=attributes or {},
        record_exception=True,
        set_status_on_exception=True,
    ) as span:
        yield span


class TraceContextMiddleware:
    """ASGI 中间件：从 traceparent 恢复远端 OTel 上下文并创建 HTTP span。

    用于独立 MCP 服务：API 侧 httpx hook 注入 traceparent，这里 extract 后作为
    当前 span 父上下文，使 MCP 服务的 span 与 API 请求落在同一条 trace 上。
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        token = None
        otel_context = None
        try:
            from opentelemetry import context as otel_context_mod
            from opentelemetry.propagate import extract

            headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in scope.get("headers", [])
            }
            otel_context = otel_context_mod
            token = otel_context.attach(extract(headers))
        except Exception:  # noqa: BLE001
            token = None
        try:
            with start_span(
                "mcp.http.request",
                {
                    "http.request.method": scope.get("method", ""),
                    "url.path": scope.get("path", ""),
                },
            ):
                await self.app(scope, receive, send)
        finally:
            if token is not None and otel_context is not None:
                try:
                    otel_context.detach(token)
                except Exception:  # noqa: BLE001
                    pass
