"""回答层充分性检查：prompt 构造、输出解析、middleware 异步拦截与 fail-open。"""
import asyncio
from types import SimpleNamespace

from rag_core.sufficiency import (
    build_sufficiency_messages,
    check_sufficiency,
    parse_sufficiency_output,
)
from rag_api.api_agent import AnswerabilityMiddleware, REFUSAL_TEXT


def test_build_sufficiency_messages_contains_question_and_context():
    msgs = build_sufficiency_messages("FastAPI 4.0 路线图？", "资料片段" * 2000)
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert "FastAPI 4.0 路线图？" in msgs[1]["content"]
    assert "资料片段" in msgs[1]["content"]
    assert len(msgs[1]["content"]) < 5000      # context 截断到 4000


def test_parse_sufficiency_output_variants():
    assert parse_sufficiency_output('{"sufficient": true, "reason": "ok"}') is True
    assert parse_sufficiency_output('{"sufficient": false, "reason": "缺具体信息"}') is False
    assert parse_sufficiency_output('```json\n{"sufficient": false}\n```') is False
    assert parse_sufficiency_output('{"sufficient": "false"}') is False
    assert parse_sufficiency_output('{"sufficient": "yes"}') is True
    assert parse_sufficiency_output("not json", default=True) is True
    assert parse_sufficiency_output("not json", default=False) is False
    assert parse_sufficiency_output("", default=True) is True


def test_parse_sufficiency_output_tolerates_braces_and_spacing():
    # reason 字符串里出现 } 不能截断 JSON；键与值之间有空格也要能解析
    assert parse_sufficiency_output(
        '{"reason": "缺 } 数据 { 片段", "sufficient" : false}', default=True
    ) is False
    # JSON 前后有额外说明文字
    assert parse_sufficiency_output(
        '结论：{"sufficient": true, "reason": "ok"}（完）', default=False
    ) is True


def test_check_sufficiency_invokes_llm_with_timeout():
    seen = []

    class _FakeLLM:
        async def ainvoke(self, messages):
            seen.append(messages)
            return SimpleNamespace(content='{"sufficient": false, "reason": "资料缺版本"}')

    result = asyncio.run(check_sufficiency(_FakeLLM(), "FastAPI 4.0 路线图？", "资料", timeout=1))
    assert result is False
    assert seen[0][1]["content"].startswith("用户问题：")


def _state(*messages):
    return {"messages": list(messages)}


def _msg(role, content):
    return SimpleNamespace(type=role, content=content)


def test_middleware_sufficiency_false_refuses_and_captures_args():
    calls = []

    async def check(question, context):
        calls.append((question, context))
        return False

    mw = AnswerabilityMiddleware(sufficiency_check=check)
    out = asyncio.run(
        mw.abefore_model(_state(_msg("human", "FastAPI 4.0 路线图？"), _msg("tool", "检索资料")), None)
    )
    assert out["jump_to"] == "end"
    assert out["messages"][0].content == REFUSAL_TEXT
    assert calls == [("FastAPI 4.0 路线图？", "检索资料")]


def test_middleware_sufficiency_true_allows():
    async def check(question, context):
        return True

    mw = AnswerabilityMiddleware(sufficiency_check=check)
    out = asyncio.run(
        mw.abefore_model(_state(_msg("human", "MMR 是什么？"), _msg("tool", "MMR 资料")), None)
    )
    assert out is None


def test_middleware_sufficiency_error_fails_open():
    async def check(question, context):
        raise TimeoutError("checker timeout")

    mw = AnswerabilityMiddleware(sufficiency_check=check)
    out = asyncio.run(
        mw.abefore_model(_state(_msg("human", "问题"), _msg("tool", "资料")), None)
    )
    assert out is None


def test_middleware_empty_tool_short_circuits_before_sufficiency():
    called = []

    async def check(question, context):
        called.append(True)
        return True

    mw = AnswerabilityMiddleware(sufficiency_check=check)
    out = asyncio.run(
        mw.abefore_model(
            _state(_msg("human", "FastAPI 4.0？"), _msg("tool", "知识库中没有找到相关信息。")),
            None,
        )
    )
    assert out["jump_to"] == "end"
    assert called == []
