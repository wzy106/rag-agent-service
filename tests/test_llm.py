"""LLM 客户端公共配置：OpenCode Go 要求的请求头、会话 id 与客户端构造。"""
import asyncio
import types

import httpx

from rag_api.settings import Settings
from rag_core import llm

ALICE = {"Authorization": "Bearer key_alice"}


def test_resolve_llm_api_key_prefers_opencode_over_stale_env(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-stale")
    monkeypatch.setenv("OPENCODE_API_KEY", "oc_sk_new")
    assert llm.resolve_llm_api_key() == "oc_sk_new"

    monkeypatch.delenv("OPENCODE_API_KEY")
    assert llm.resolve_llm_api_key() == "sk-stale"

    monkeypatch.delenv("DEEPSEEK_API_KEY")
    assert llm.resolve_llm_api_key() is None


def test_settings_llm_api_key_prefers_opencode():
    s = Settings(_env_file=None, opencode_api_key="oc_sk_new", deepseek_api_key="sk-old")
    assert s.llm_api_key == "oc_sk_new"

    s2 = Settings(_env_file=None, opencode_api_key=None, deepseek_api_key="sk-old")
    assert s2.llm_api_key == "sk-old"

    s3 = Settings(_env_file=None, opencode_api_key="", deepseek_api_key="sk-old")
    assert s3.llm_api_key == "sk-old"


def test_settings_opencode_reasoning_effort_default_none():
    s = Settings(_env_file=None)
    assert s.opencode_reasoning_effort == "none"
    s2 = Settings(_env_file=None, opencode_reasoning_effort="low")
    assert s2.opencode_reasoning_effort == "low"


def test_llm_session_is_header_safe_and_stable():
    assert llm.llm_session_for_thread("tenant:t1") == "tenant:t1"
    assert llm.llm_session_for_thread(None) == llm.DEFAULT_LLM_SESSION
    assert llm.llm_session_for_thread("") == llm.DEFAULT_LLM_SESSION

    hashed = llm.llm_session_for_thread("租户:会话 1")
    assert hashed.startswith("rag-") and len(hashed) == 36
    assert hashed == llm.llm_session_for_thread("租户:会话 1")
    assert llm.llm_session_for_thread("x" * 200).startswith("rag-")


def test_llm_headers_include_user_agent_and_session():
    token = llm.set_llm_session("tenant:t1")
    try:
        req = httpx.Request("POST", "https://opencode.ai/inference/go/openai/v1/chat/completions")
        llm._apply_llm_headers(req)
        assert req.headers["user-agent"] == llm.LLM_USER_AGENT
        assert req.headers[llm.OPENCODE_SESSION_HEADER] == "tenant:t1"
    finally:
        llm.reset_llm_session(token)

    req2 = httpx.Request("POST", "https://opencode.ai/inference/go/openai/v1/chat/completions")
    llm._apply_llm_headers(req2)
    assert req2.headers[llm.OPENCODE_SESSION_HEADER] == llm.DEFAULT_LLM_SESSION


def test_async_http_client_event_hook_injects_headers():
    seen = {}

    async def scenario():
        token = llm.set_llm_session("conv-42")
        try:
            req = httpx.Request("POST", "https://example.test/v1/chat/completions")
            await llm._apply_llm_headers_async(req)
            seen["ua"] = req.headers["user-agent"]
            seen["session"] = req.headers[llm.OPENCODE_SESSION_HEADER]
        finally:
            llm.reset_llm_session(token)

    asyncio.run(scenario())
    assert seen == {"ua": llm.LLM_USER_AGENT, "session": "conv-42"}


def test_http_clients_are_openai_compatible_and_closeable():
    sync_client = llm.new_http_client()
    sync_client.close()

    async def scenario():
        async_client = llm.new_async_http_client()
        await async_client.aclose()

    asyncio.run(scenario())


def test_build_async_openai_client_accepts_custom_headers_client():
    client = llm.build_async_openai_client(
        api_key="oc_sk_test",
        base_url="https://opencode.ai/inference/go/openai/v1",
    )
    try:
        assert client is not None
    finally:
        asyncio.run(client.close())


def test_reasoning_extra_body_only_for_opencode():
    assert llm.reasoning_extra_body("https://opencode.ai/inference/go/openai/v1") == {
        "reasoning_effort": "none"
    }
    assert llm.reasoning_extra_body("https://api.deepseek.com/v1") is None
    assert llm.reasoning_extra_body(None) is None

    class _OpenCodeClient:
        base_url = "https://opencode.ai/inference/go/openai/v1"

    class _DeepSeekClient:
        base_url = "https://api.deepseek.com/v1"

    assert llm.aux_extra_body(_OpenCodeClient()) == {"reasoning_effort": "none"}
    assert llm.aux_extra_body(_DeepSeekClient()) is None


def test_build_chat_model_reasoning_extra_body_conditional():
    model = llm.build_chat_model(
        "deepseek-v4.1-flash",
        "oc_sk_test",
        "https://opencode.ai/inference/go/openai/v1",
        32,
        reasoning_effort="none",
    )
    try:
        assert model.extra_body == {"reasoning_effort": "none"}
    finally:
        model.http_client.close()
        asyncio.run(model.http_async_client.aclose())

    model2 = llm.build_chat_model(
        "deepseek-chat",
        "sk-test",
        "https://api.deepseek.com/v1",
        32,
        reasoning_effort="none",
    )
    try:
        assert model2.extra_body is None
    finally:
        model2.http_client.close()
        asyncio.run(model2.http_async_client.aclose())


def test_build_chat_model_attaches_custom_http_clients():
    model = llm.build_chat_model(
        "deepseek-v4.1-flash",
        "oc_sk_test",
        "https://opencode.ai/inference/go/openai/v1",
        16,
    )
    try:
        assert model.model_name == "deepseek-v4.1-flash"
        assert model.http_client is not None
        assert model.http_async_client is not None
    finally:
        model.http_client.close()
        asyncio.run(model.http_async_client.aclose())


class _StreamAgent:
    async def astream(self, payload, config=None, stream_mode=None):
        chunk = types.SimpleNamespace(type="ai", content="好", tool_call_chunks=[])
        yield chunk, {}

    async def aget_state(self, config):
        return types.SimpleNamespace(values={"messages": []})


def test_chat_routes_set_llm_session_per_tenant_thread(api, client, monkeypatch):
    module, _ = api
    seen = []
    original = module.set_llm_session

    def spy(thread_key):
        seen.append(thread_key)
        return original(thread_key)

    monkeypatch.setattr(module, "set_llm_session", spy)

    r1 = client.post("/chat", json={"message": "hi", "thread_id": "t1"}, headers=ALICE)
    assert r1.status_code == 200
    module.agent = _StreamAgent()
    r2 = client.post("/chat/stream", json={"message": "hi", "thread_id": "t1"}, headers=ALICE)
    assert r2.status_code == 200

    expected = f"{module.principal_of('key_alice')}:t1"
    assert seen == [expected, expected]
    # 请求结束后重置，避免污染其他会话
    assert llm.current_llm_session() == llm.DEFAULT_LLM_SESSION
