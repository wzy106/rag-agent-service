"""Agent 全链路评估脚本的纯函数测试（不需要真实 LLM/MCP）。"""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

from eval_agent import (  # noqa: E402
    effective_refusal,
    extract_final_answer,
    extract_latest_turn_tools,
    extract_tool_refs,
    rate,
)


def test_extract_tool_refs_parses_source_and_chunk_id():
    text = (
        "[notes/01.md#0123456789abcdef]\n内容 A\n\n"
        "[stories/02.md#fedcba9876543210]\n内容 B\n"
    )
    ids, sources = extract_tool_refs([text])
    assert ids == ["0123456789abcdef", "fedcba9876543210"]
    assert sources == ["notes/01.md", "stories/02.md"]
    assert extract_tool_refs(["没有引用"]) == ([], [])


def test_extract_final_answer_only_looks_after_last_human():
    messages = [
        SimpleNamespace(type="human", content="第一轮"),
        SimpleNamespace(type="ai", content="第一轮答案"),
        SimpleNamespace(type="human", content="第二轮"),
        SimpleNamespace(type="ai", content=""),
        SimpleNamespace(type="ai", content="第二轮答案"),
    ]
    assert extract_final_answer(messages) == "第二轮答案"
    assert extract_final_answer([SimpleNamespace(type="human", content="x")]) == ""


def test_extract_latest_turn_tools_ignores_previous_turns():
    messages = [
        SimpleNamespace(type="human", content="第一轮"),
        SimpleNamespace(type="tool", content="旧工具结果"),
        SimpleNamespace(type="ai", content="第一轮答案"),
        SimpleNamespace(type="human", content="第二轮"),
        SimpleNamespace(type="tool", content="新工具结果"),
    ]
    assert extract_latest_turn_tools(messages) == ["新工具结果"]


def test_effective_refusal():
    assert effective_refusal("根据现有资料无法回答。", None)
    assert effective_refusal(
        "资料不足", {"context_sufficient": False, "refusal_appropriate": True}
    )
    assert not effective_refusal(
        "回答", {"context_sufficient": True, "refusal_appropriate": False}
    )


def test_rate_wilson():
    r = rate([True, False, True, True])
    assert r["hits"] == 3 and r["n"] == 4
    assert 0.3 < r["value"] < 0.8
    assert r["wilson_low"] < r["value"] < r["wilson_high"]
    assert rate([])["value"] is None
