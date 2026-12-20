"""把 feedback 行转换为 bad case 记录（供脚本导出/人工复核）。"""
from __future__ import annotations

from typing import Any


def feedback_row_to_badcase(
    row,
    rating: str = "down",
) -> dict:
    """row: (id, owner, thread_id, question, answer, comment, created_at)。"""
    feedback_id, owner, thread_id, question, answer, comment, created_at = row
    return {
        "source": "feedback",
        "feedback_id": feedback_id,
        "owner": owner,
        "thread_id": thread_id,
        "rating": rating,
        "question": question or "",
        "answer": answer or "",
        "comment": comment or "",
        "created_at": str(created_at) if created_at is not None else "",
        "status": "needs_review",
    }


def reviewed_feedback_to_test_item(
    record: dict[str, Any],
    chunk_sources: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """把人工复核通过的 bad case 转换成可并入评估集的测试项。

    需要人工在导出 JSONL 中补充：
    - `status: "approved"`
    - `gold_chunk_ids: [...]`（以及可选 `gold_sources`；给了 chunk_sources 时可自动反推来源）
    缺字段、未批准或 chunk_id 在索引中不存在时返回 None（不静默写入脏数据）。
    """
    if record.get("status") != "approved":
        return None
    question = str(record.get("question") or "").strip()
    if not question:
        return None
    raw_ids = record.get("gold_chunk_ids") or []
    if not isinstance(raw_ids, list):
        return None
    gold_ids = list(dict.fromkeys(str(x).strip() for x in raw_ids if str(x).strip()))
    if not gold_ids:
        return None
    if chunk_sources is not None:
        if any(cid not in chunk_sources for cid in gold_ids):
            return None
    raw_sources = record.get("gold_sources") or []
    gold_sources = list(
        dict.fromkeys(str(s).strip() for s in raw_sources if str(s).strip())
    ) if isinstance(raw_sources, list) else []
    if not gold_sources and chunk_sources is not None:
        gold_sources = sorted({chunk_sources[cid] for cid in gold_ids})
    if not gold_sources:
        return None
    feedback_id = record.get("feedback_id", "unknown")
    return {
        "id": f"feedback-{feedback_id}",
        "question": question,
        "expected_sources": gold_sources,
        "gold_sources": gold_sources,
        "evidence_chunk_ids": gold_ids,
        "gold_chunk_ids": gold_ids,
        "evidence_coverage_mode": "any",
        "generator_version": "feedback-merged-v1",
        "label_ambiguous": False,
        "source_feedback_id": feedback_id,
    }
