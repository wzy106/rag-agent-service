"""LLM 客户端构造与公共请求头（兼容 OpenCode Go / DeepSeek 等 OpenAI 兼容端点）。

OpenCode Go 的网关要求：
- 使用能识别客户端的 User-Agent（如 rag-agent-service/1.0），而不是通用 SDK/HTTP 库名；
- 每个会话带稳定的 x-opencode-session（缺失会返回 400 MissingSessionID），
  用于路由与 prompt cache；服务端按请求把会话标识写入 ContextVar；
- Authorization: Bearer <key>（由 OpenAI/LangChain 客户端按 api_key 生成）。

用 httpx 的 request event hook 在真正发出请求时注入头部，这样多个并发会话共享
同一个 ChatOpenAI 实例，也能各自携带对应的 x-opencode-session。
"""
from __future__ import annotations

import hashlib
import os
from contextvars import ContextVar
from typing import Any

from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI, DefaultAsyncHttpxClient, DefaultHttpxClient
from pydantic import SecretStr

LLM_USER_AGENT = "rag-agent-service/1.0"
OPENCODE_SESSION_HEADER = "x-opencode-session"
DEFAULT_LLM_SESSION = "rag-agent-service"

_llm_session_var: ContextVar[str | None] = ContextVar("llm_session_id", default=None)


def llm_session_for_thread(thread_key: str | None) -> str:
    """把任意租户/thread 标识映射成 HTTP 头安全的稳定 session id。"""
    raw = (thread_key or "").strip()
    if not raw:
        return DEFAULT_LLM_SESSION
    if raw.isascii() and raw.isprintable() and not any(c.isspace() for c in raw) and len(raw) <= 128:
        return raw
    return "rag-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def set_llm_session(thread_key: str | None):
    """设置当前异步上下文的 LLM session；返回 token 供 reset_llm_session 恢复。"""
    return _llm_session_var.set(llm_session_for_thread(thread_key))


def reset_llm_session(token) -> None:
    _llm_session_var.reset(token)


def current_llm_session() -> str:
    return _llm_session_var.get() or DEFAULT_LLM_SESSION


def resolve_llm_api_key() -> str | None:
    """脚本/评估入口的密钥解析：OPENCODE_API_KEY 优先，兼容旧 DEEPSEEK_API_KEY。

    优先独立变量是为了避免残留的旧 DEEPSEEK_API_KEY 系统环境变量（优先级高于
    `.env`）把新填的 OpenCode Go key 顶掉。
    """
    return os.getenv("OPENCODE_API_KEY") or os.getenv("DEEPSEEK_API_KEY")


def _apply_llm_headers(request: Any) -> None:
    request.headers["user-agent"] = LLM_USER_AGENT
    request.headers[OPENCODE_SESSION_HEADER] = current_llm_session()


async def _apply_llm_headers_async(request: Any) -> None:
    _apply_llm_headers(request)


def new_http_client(timeout: float = 600.0) -> Any:
    # 用 OpenAI SDK 自带的 httpx2 客户端类型，避免与 SDK 内部 transport 不兼容
    return DefaultHttpxClient(
        event_hooks={"request": [_apply_llm_headers]},
        timeout=timeout,
    )


def new_async_http_client(timeout: float = 600.0) -> Any:
    return DefaultAsyncHttpxClient(
        event_hooks={"request": [_apply_llm_headers_async]},
        timeout=timeout,
    )


def reasoning_extra_body(
    base_url: str | None,
    reasoning_effort: str = "none",
) -> dict[str, Any] | None:
    """仅 OpenCode Go 网关发送 reasoning_effort；其他提供方保持原请求格式。

    OpenCode Go 上的 deepseek-v4.1-flash 默认带 reasoning，结构化辅助任务
    （judge/改写/充分性/测试集生成）若不开关会耗尽 max_tokens 导致 content 为空。
    """
    if base_url and "opencode.ai" in base_url.lower():
        return {"reasoning_effort": reasoning_effort}
    return None


def aux_extra_body(client: Any, reasoning_effort: str = "none") -> dict[str, Any] | None:
    """按 AsyncOpenAI 客户端 base_url 生成辅助请求的 extra_body。"""
    return reasoning_extra_body(str(getattr(client, "base_url", "") or ""), reasoning_effort)


def build_chat_model(
    model_name: str,
    api_key: str,
    base_url: str | None,
    max_tokens: int,
    *,
    temperature: float = 0.0,
    reasoning_effort: str | None = None,
) -> ChatOpenAI:
    """构造 LangChain ChatOpenAI，附带自定义 UA / x-opencode-session 注入。"""
    extra_body = (
        reasoning_extra_body(base_url, reasoning_effort)
        if reasoning_effort is not None
        else None
    )
    return ChatOpenAI(  # type: ignore[call-arg]
        model=model_name,
        api_key=SecretStr(api_key),
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=extra_body,
        http_client=new_http_client(),
        http_async_client=new_async_http_client(),
    )


def build_async_openai_client(
    *,
    api_key: str | None,
    base_url: str | None,
) -> Any:
    """构造 AsyncOpenAI 客户端（供评估/生成脚本调用），同样注入请求头。"""
    return AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        http_client=new_async_http_client(),
    )
