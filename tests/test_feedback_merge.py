"""人工复核反馈并入评估集的纯函数测试。"""
from rag_core.feedback_export import reviewed_feedback_to_test_item


def test_reviewed_feedback_converts_only_approved_with_valid_gold():
    base = {
        "feedback_id": 7,
        "question": "FastAPI 4.0 路线图是什么？",
        "status": "approved",
        "gold_chunk_ids": ["a" * 16],
    }
    item = reviewed_feedback_to_test_item(base, {"a" * 16: "notes/01.md"})
    assert item is not None
    assert item["id"] == "feedback-7"
    assert item["gold_sources"] == ["notes/01.md"]
    assert item["gold_chunk_ids"] == ["a" * 16]
    assert item["generator_version"] == "feedback-merged-v1"

    assert reviewed_feedback_to_test_item(dict(base, status="needs_review"), {"a" * 16: "x"}) is None
    assert reviewed_feedback_to_test_item(dict(base, gold_chunk_ids=[]), {"a" * 16: "x"}) is None
    assert reviewed_feedback_to_test_item(dict(base, gold_chunk_ids=["b" * 16]), {"a" * 16: "x"}) is None
    assert reviewed_feedback_to_test_item(dict(base, question=""), {"a" * 16: "x"}) is None
