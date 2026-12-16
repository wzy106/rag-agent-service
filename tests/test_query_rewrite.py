"""多轮 query rewrite 纯函数单元测试。"""
from types import SimpleNamespace

from rag_core.query_rewrite import (
    build_rewrite_messages,
    clean_rewrite_output,
    content_to_text,
    format_history,
)


def test_content_to_text_handles_blocks():
    assert content_to_text("hello") == "hello"
    assert content_to_text([{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]) == "AB"
    assert content_to_text(["x", {"type": "tool_use"}]) == "x"
    assert content_to_text(None) == ""


def test_format_history_keeps_roles_truncates_and_skips_tool():
    messages = [
        {"role": "system", "content": "系统提示"},
        {"role": "user", "content": "MMR 是什么？"},
        {"role": "assistant", "content": "MMR 是最大边际相关性检索。"},
        {"role": "tool", "content": "检索到的资料"},
        SimpleNamespace(type="human", content=[{"type": "text", "text": "它和普通检索有什么区别？"}]),
    ]
    history = format_history(messages)
    assert "系统提示" not in history
    assert "检索到的资料" not in history
    assert "用户：MMR 是什么？" in history
    assert "助手：MMR 是最大边际相关性检索。" in history
    assert "用户：它和普通检索有什么区别？" in history

    short = format_history(messages, max_messages=1)
    assert short == "用户：它和普通检索有什么区别？"

    truncated = format_history([{"role": "user", "content": "x" * 20}], max_chars=5)
    assert truncated == "用户：xxxxx…"


def test_build_rewrite_messages_requires_history():
    assert build_rewrite_messages("它是什么？", []) is None
    assert build_rewrite_messages("   ", [{"role": "user", "content": "历史"}]) is None

    messages = build_rewrite_messages(
        "它和普通检索有什么区别？",
        [
            {"role": "user", "content": "MMR 是什么？"},
            {"role": "assistant", "content": "MMR 是..."},
        ],
    )
    assert messages is not None
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "用户：MMR 是什么？" in messages[1]["content"]
    assert "它和普通检索有什么区别？" in messages[1]["content"]


def test_clean_rewrite_output_strips_prefix_and_falls_back():
    assert clean_rewrite_output("独立检索查询：MMR 和普通相似度检索有什么区别？", "原问题") == "MMR 和普通相似度检索有什么区别？"
    assert clean_rewrite_output("“MMR 和普通检索有什么区别？”\n解释：...", "原问题") == "MMR 和普通检索有什么区别？"
    assert clean_rewrite_output("", "原问题") == "原问题"
    assert clean_rewrite_output("x" * 500, "原问题") == "原问题"
    assert clean_rewrite_output("   ", "原问题") == "原问题"
