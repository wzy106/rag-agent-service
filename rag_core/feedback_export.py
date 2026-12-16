"""把 feedback 行转换为 bad case 记录（供脚本导出/人工复核）。"""
from __future__ import annotations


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
