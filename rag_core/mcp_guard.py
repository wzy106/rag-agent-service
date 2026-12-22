"""MCP 独立 HTTP 服务的边界护栏：Bearer 鉴权 + 进程内固定窗口限流。

设计目标：
- 纯 ASGI 中间件（不依赖 FastMCP / 模型加载），可被单元测试独立导入；
- 仅作用于 MCP 协议路径（默认 ``/mcp``）；``/healthz``、``/metrics`` 免鉴权且不占配额；
- ``MCP_AUTH_TOKEN`` 为空时不启用鉴权（本地/开发兼容）；
- ``MCP_RATE_LIMIT_PER_MINUTE`` 默认 60，``0`` 关闭；鉴权启用时按 token 的
  sha256 摘要分桶（内存里不保存明文 token），否则按客户端 host 分桶；
- 失败次数通过现有 Prometheus 指标注册表暴露，label 保持为空（低基数）。
"""
from __future__ import annotations

import hashlib
import hmac
import math
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from rag_core.metrics import METRICS

MCP_AUTH_TOKEN_ENV = "MCP_AUTH_TOKEN"
MCP_RATE_LIMIT_ENV = "MCP_RATE_LIMIT_PER_MINUTE"
DEFAULT_MCP_RATE_LIMIT_PER_MINUTE = 60
DEFAULT_MCP_RATE_WINDOW_SECONDS = 60.0
DEFAULT_MCP_PATH = "/mcp"
DEFAULT_MAX_TRACKED_KEYS = 4096

AUTH_FAILURES_METRIC = "rag_mcp_auth_failures_total"
RATE_LIMITED_METRIC = "rag_mcp_rate_limited_total"


@dataclass(frozen=True)
class MCPGuardConfig:
    """MCP 服务边界护栏配置（来自环境变量）。"""

    auth_token: str = ""
    rate_limit_per_minute: int = DEFAULT_MCP_RATE_LIMIT_PER_MINUTE


def _parse_rate_limit(raw: str | None) -> int:
    text = (raw or "").strip()
    if not text:
        return DEFAULT_MCP_RATE_LIMIT_PER_MINUTE
    try:
        value = int(text)
    except ValueError as exc:
        raise ValueError(f"{MCP_RATE_LIMIT_ENV} 必须是非负整数（当前 {text!r}）") from exc
    if value < 0:
        raise ValueError(f"{MCP_RATE_LIMIT_ENV} 不能为负数（当前 {value}）")
    return value


def load_mcp_guard_config(env: Mapping[str, str] | None = None) -> MCPGuardConfig:
    """从环境变量读取鉴权/限流配置。空 ``MCP_AUTH_TOKEN`` 表示不启用鉴权。"""
    source = os.environ if env is None else env
    return MCPGuardConfig(
        auth_token=(source.get(MCP_AUTH_TOKEN_ENV) or "").strip(),
        rate_limit_per_minute=_parse_rate_limit(source.get(MCP_RATE_LIMIT_ENV)),
    )


def _token_digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


def _tokens_match(provided: str, expected_digest: bytes) -> bool:
    """常量时间比较 token：双方都先做 sha256，再 hmac.compare_digest。

    摘要长度固定，比较过程不泄露 token 长度；中间件只保存期望 token 的摘要，
    不在内存中保留明文 token。
    """
    return hmac.compare_digest(_token_digest(provided), expected_digest)


def _extract_bearer_token(scope: Scope) -> str | None:
    """从 ASGI headers 提取唯一的 ``Authorization: Bearer <token>``。

    重复 Authorization 头一律视为无效（避免请求头走私歧义）。
    """
    raw_headers = scope.get("headers") or []
    values = [
        value.decode("latin-1")
        for name, value in raw_headers
        if name.lower() == b"authorization"
    ]
    if len(values) != 1:
        return None
    parts = values[0].strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def _client_host(scope: Scope) -> str:
    client = scope.get("client")
    if isinstance(client, (tuple, list)) and client:
        return str(client[0])
    return "unknown"


def token_bucket_key(token: str) -> str:
    """限流分桶 key：只保存 token 的 sha256 摘要，不保存明文。"""
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return f"token:{digest}"


class FixedWindowRateLimiter:
    """线程安全的进程内固定窗口限流器。

    每个 key 从首次请求开始计时，window_seconds 内最多 limit 次。
    ``limit <= 0`` 表示关闭限流（始终放行）。
    """

    def __init__(
        self,
        limit: int,
        *,
        window_seconds: float = DEFAULT_MCP_RATE_WINDOW_SECONDS,
        clock: Callable[[], float] | None = None,
        max_tracked_keys: int = DEFAULT_MAX_TRACKED_KEYS,
    ) -> None:
        if int(limit) < 0:
            raise ValueError("限流上限不能为负数")
        if window_seconds <= 0:
            raise ValueError("限流窗口必须大于 0")
        self.limit = int(limit)
        self.window_seconds = float(window_seconds)
        self._clock = clock or time.monotonic
        self._max_tracked_keys = max(1, int(max_tracked_keys))
        self._lock = threading.Lock()
        self._windows: dict[str, tuple[float, int]] = {}

    def allow(self, key: str) -> tuple[bool, int]:
        """尝试消耗一次配额，返回 ``(是否放行, Retry-After 秒)``。"""
        if self.limit <= 0:
            return True, 0
        now = float(self._clock())
        with self._lock:
            window_start, count = self._windows.get(key, (now, 0))
            elapsed = now - window_start
            # elapsed < 0：时钟回拨/注入时钟重置，直接开新窗口
            if elapsed >= self.window_seconds or elapsed < 0:
                window_start, count, elapsed = now, 0, 0.0
            if count >= self.limit:
                retry_after = max(1, int(math.ceil(self.window_seconds - elapsed)))
                self._windows[key] = (window_start, count)
                return False, retry_after
            self._windows[key] = (window_start, count + 1)
            self._prune_locked(now)
            return True, 0

    def _prune_locked(self, now: float) -> None:
        if len(self._windows) <= self._max_tracked_keys:
            return
        expired = [
            key
            for key, (start, _count) in self._windows.items()
            if now - start >= self.window_seconds or now < start
        ]
        for key in expired:
            self._windows.pop(key, None)
        if len(self._windows) > self._max_tracked_keys:
            # 同一窗口内仍涌入大量不同 key：丢弃窗口最早的条目，防止内存无界增长
            overflow = len(self._windows) - self._max_tracked_keys
            ordered = sorted(self._windows.items(), key=lambda item: item[1][0])
            for key, _entry in ordered[:overflow]:
                self._windows.pop(key, None)


def _normalize_path(path: str) -> str:
    normalized = (path or DEFAULT_MCP_PATH).strip()
    if not normalized.startswith("/"):
        normalized = "/" + normalized
    normalized = normalized.rstrip("/")
    return normalized or "/"


class MCPGuardMiddleware:
    """MCP HTTP 服务边界中间件（纯 ASGI，兼容 streamable-http 流式响应）。

    用法（FastMCP）::

        middleware=[Middleware(
            MCPGuardMiddleware,
            auth_token=cfg.auth_token,
            rate_limit_per_minute=cfg.rate_limit_per_minute,
            protected_path=path,
        )]
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        auth_token: str = "",
        rate_limit_per_minute: int = DEFAULT_MCP_RATE_LIMIT_PER_MINUTE,
        protected_path: str = DEFAULT_MCP_PATH,
        window_seconds: float = DEFAULT_MCP_RATE_WINDOW_SECONDS,
        clock: Callable[[], float] | None = None,
        metrics: Any = None,
        max_tracked_keys: int = DEFAULT_MAX_TRACKED_KEYS,
    ) -> None:
        self.app = app
        token = (auth_token or "").strip()
        self._auth_token_digest: bytes | None = _token_digest(token) if token else None
        self.protected_path = _normalize_path(protected_path)
        self.limiter = FixedWindowRateLimiter(
            rate_limit_per_minute,
            window_seconds=window_seconds,
            clock=clock,
            max_tracked_keys=max_tracked_keys,
        )
        self._metrics = METRICS if metrics is None else metrics

    @property
    def auth_enabled(self) -> bool:
        return self._auth_token_digest is not None

    def _is_protected_path(self, path: str) -> bool:
        base = self.protected_path
        if base == "/":
            return True
        return path == base or path.startswith(base + "/")

    def _rate_limit_key(self, scope: Scope, token: str | None) -> str:
        if self._auth_token_digest is not None:
            # 经过鉴权后 token 必非空；用摘要分桶，内存里不落明文 token
            return token_bucket_key(token or "")
        return f"ip:{_client_host(scope)}"

    def _inc_metric(self, name: str) -> None:
        self._metrics.inc(name)

    async def _reject(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        status_code: int,
        detail: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        response = JSONResponse(
            status_code=status_code,
            content={"detail": detail},
            headers=headers,
        )
        await response(scope, receive, send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path", ""))
        if not self._is_protected_path(path):
            # /healthz、/metrics 等探针/抓取端点：免鉴权、不占配额
            await self.app(scope, receive, send)
            return

        token: str | None = None
        if self._auth_token_digest is not None:
            token = _extract_bearer_token(scope)
            if token is None or not _tokens_match(token, self._auth_token_digest):
                self._inc_metric(AUTH_FAILURES_METRIC)
                await self._reject(
                    scope,
                    receive,
                    send,
                    401,
                    "缺少或无效的 MCP 访问令牌",
                    headers={"WWW-Authenticate": "Bearer"},
                )
                return

        allowed, retry_after = self.limiter.allow(self._rate_limit_key(scope, token))
        if not allowed:
            self._inc_metric(RATE_LIMITED_METRIC)
            await self._reject(
                scope,
                receive,
                send,
                429,
                f"请求过于频繁，每分钟最多 {self.limiter.limit} 次，请稍后再试",
                headers={"Retry-After": str(retry_after)},
            )
            return

        await self.app(scope, receive, send)
