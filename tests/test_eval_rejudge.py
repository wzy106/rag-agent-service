"""独立 judge 重评与引用语义核验脚本的纯函数测试（不需要真实 LLM）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

from agent_eval_report import extract_run, pairwise_agreement  # noqa: E402
from rejudge_agent_eval import agreement_summary, summarize_rows  # noqa: E402
from verify_citations import (  # noqa: E402
    parse_citation_verdict,
    resolve_placeholders,
    split_context_chunks,
    summarize_rows as summarize_citation_rows,
)


def _judge(faithful=True, refusal=True, context=True, source="llm"):
    return {
        "context_sufficient": context,
        "faithful": faithful,
        "relevant": faithful,
        "refusal_appropriate": refusal,
        "source": source,
    }


def test_split_context_chunks_parses_refs():
    context = (
        "[docs/a.md#0123456789abcdef]\n内容 A\n\n"
        "[docs/b.md#fedcba9876543210]\n内容 B\n第二行"
    )
    chunks = split_context_chunks(context)
    assert chunks["docs/a.md#0123456789abcdef"] == "内容 A"
    assert chunks["docs/b.md#fedcba9876543210"] == "内容 B\n第二行"


def test_resolve_placeholders_maps_unique_chunk_id():
    chunks = {"docs/a.md#0123456789abcdef": "内容 A"}
    assert resolve_placeholders(
        ["source#0123456789abcdef", "source#ffffffffffffffff"], chunks
    ) == ["docs/a.md#0123456789abcdef", "source#ffffffffffffffff"]


def test_parse_citation_verdict_handles_fenced_and_missing_refs():
    content = '```json\n{"citations": [{"ref": "docs/a.md#0123456789abcdef", "supported": "false", "reason": "不支持"}]}\n```'
    out = parse_citation_verdict(content, ["docs/a.md#0123456789abcdef", "docs/b.md#fedcba9876543210"])
    assert out[0] == {"ref": "docs/a.md#0123456789abcdef", "supported": False, "reason": "不支持"}
    assert out[1]["supported"] is None

    echoed = '{"citations": [{"ref": "source#0123456789abcdef", "supported": true, "reason": "ok"}]}'
    out2 = parse_citation_verdict(echoed, ["docs/a.md#0123456789abcdef"])
    assert out2[0]["supported"] is True


def test_summarize_citation_rows():
    rows = [
        {"status": "checked", "refs": ["r1"], "citations": [{"ref": "r1", "supported": True}]},
        {"status": "checked", "refs": ["r2"], "citations": [{"ref": "r2", "supported": False}]},
        {"status": "no_citations", "refs": [], "citations": []},
        {"status": "error", "refs": ["r3"], "citations": [{"ref": "r3", "supported": None}]},
    ]
    s = summarize_citation_rows(rows)
    assert s["rows"] == 4
    assert s["rows_with_citations"] == 3
    assert s["rows_without_citations"] == 1
    assert (s["supported"], s["unsupported"], s["unknown"]) == (1, 1, 1)
    assert s["support_rate"] == 0.5
    assert s["row_errors"] == 1


def test_rejudge_agreement_and_summary():
    rows = [
        {
            "kind": "answerable",
            "tool_called": True,
            "retrieval_hit": True,
            "refused": False,
            "refused_original": False,
            "judge_original": _judge(faithful=True, refusal=True),
            "judge": _judge(faithful=True, refusal=True),
        },
        {
            "kind": "answerable",
            "tool_called": True,
            "retrieval_hit": False,
            "refused": False,
            "refused_original": False,
            "judge_original": _judge(faithful=True, refusal=True),
            "judge": _judge(faithful=False, refusal=True),
        },
        {
            "kind": "negative_hard",
            "tool_called": True,
            "retrieved_ids": [],
            "refused": True,
            "refused_original": True,
            "judge_original": _judge(refusal=True, context=False),
            "judge": _judge(refusal=True, context=False),
        },
    ]
    agreement = agreement_summary(rows)
    assert agreement["judge_rows_both_llm"] == 3
    assert agreement["fields"]["faithful"] == {"n": 3, "agree": 2, "rate": 2 / 3}
    assert agreement["refused"]["agree"] == 3

    summary = summarize_rows(rows, "gpt-6-luna", source="input.jsonl")
    assert summary["answerable"]["n"] == 2
    assert summary["answerable"]["faithful"]["value"] == 0.5
    assert summary["negative_hard"]["refusal_correct"]["value"] == 1.0
    assert summary["negative_hard"]["empty_retrieval"]["value"] == 1.0
    assert summary["judge_model"] == "gpt-6-luna"


def test_agent_eval_report_extract_and_pairwise_agreement(tmp_path):
    summary = {
        "config": {"seed": 42},
        "answerable": {"n": 1, "faithful": {"value": 1.0}},
        "negative_easy": {},
        "negative_hard": {},
        "multiturn": {},
        "latency_ms": {"mean": 1.0},
    }
    extracted = extract_run(summary)
    assert extracted["config"]["seed"] == 42
    assert extracted["metrics"]["answerable"]["faithful"]["value"] == 1.0

    rows_a = [{"kind": "answerable", "id": "p1", "judge": _judge(faithful=True)}]
    rows_b = [{"kind": "answerable", "id": "p1", "judge": dict(_judge(faithful=False), relevant=True)}]
    agree = pairwise_agreement({"a": rows_a, "b": rows_b})["a vs b"]
    assert agree["faithful"] == {"n": 1, "agree": 0, "rate": 0.0}
    assert agree["relevant"] == {"n": 1, "agree": 1, "rate": 1.0}
