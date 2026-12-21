"""检索参数扫描脚本的纯函数测试（不需要模型/索引）。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

from retrieval_param_sweep import (  # noqa: E402
    evaluate_positive,
    gate_summary,
    pick_sample,
    rank_candidates,
    summarize_rows,
    sweep_gate,
    target_best_threshold,
    top_score_of,
)


def test_rank_candidates_sorts_by_score_then_chunk_id():
    scores = {("q", "a"): 0.5, ("q", "b"): 0.9, ("q", "c"): 0.5}
    assert rank_candidates("q", ["c", "a", "b"], scores) == ["b", "a", "c"]
    assert top_score_of(["a", "b"], scores, "q") == 0.9
    assert top_score_of([], scores, "q") == -1.0


def test_evaluate_positive_gate_and_metrics():
    item = {
        "question": "q",
        "expected_sources": ["s.md"],
        "gold_sources": ["s.md"],
        "gold_chunk_ids": ["b"],
        "evidence_chunk_ids": ["b"],
    }
    scores = {("q", "a"): 0.5, ("q", "b"): 0.9, ("q", "c"): 0.5}
    meta = {
        "a": {"source": "s.md"},
        "b": {"source": "s.md"},
        "c": {"source": "other.md"},
    }

    accepted = evaluate_positive(item, ["a", "b", "c"], scores, meta, threshold=0.45, final_k=2)
    assert accepted["accepted"] is True
    assert accepted["top_score"] == 0.9
    assert accepted["chunk_any"] == 1.0
    assert accepted["chunk_any_nogate"] == 1.0
    assert accepted["source_strict"] == 1.0
    assert accepted["candidate_recall"] == 1.0

    rejected = evaluate_positive(item, ["a", "b", "c"], scores, meta, threshold=0.95, final_k=2)
    assert rejected["accepted"] is False
    assert rejected["chunk_any"] == 0.0
    assert rejected["chunk_any_nogate"] == 1.0
    assert rejected["source_strict"] == 0.0
    assert rejected["source_strict_nogate"] == 1.0

    no_gate = evaluate_positive(item, ["a", "b", "c"], scores, meta, threshold=None, final_k=2)
    assert no_gate["accepted"] is True
    assert no_gate["chunk_any"] == 1.0


def test_summarize_rows_and_gate_summary():
    rows = [
        {"source_strict": 1.0, "source_relaxed": 1.0, "chunk_any": 1.0, "chunk_all": 1.0,
         "candidate_recall": 1.0, "source_strict_nogate": 1.0, "chunk_any_nogate": 1.0,
         "accepted": True, "chunk_precision": 0.5, "evidence_coverage": 1.0, "mrr": 1.0,
         "ndcg": 1.0, "diversity": 1.0},
        {"source_strict": 0.0, "source_relaxed": 0.0, "chunk_any": 0.0, "chunk_all": 0.0,
         "candidate_recall": 0.0, "source_strict_nogate": 0.0, "chunk_any_nogate": 1.0,
         "accepted": False, "chunk_precision": 0.0, "evidence_coverage": 0.0, "mrr": 0.0,
         "ndcg": 0.0, "diversity": 0.0},
    ]
    summary = summarize_rows(rows)
    assert summary["chunk_any"]["value"] == 0.5
    assert summary["chunk_any_nogate"]["value"] == 1.0
    assert summary["accepted"]["hits"] == 1
    assert summary["chunk_precision"]["value"] == 0.25

    gate = gate_summary([0.9, 0.4], rows, [0.5], [0.6], threshold=0.45)
    assert gate["positive_acceptance"]["hits"] == 1
    assert gate["negative_fpr_easy"]["value"] == 1.0
    assert gate["negative_fpr_hard"]["value"] == 1.0
    assert gate["positives_rejected"] == 1
    assert gate["positives_rejected_would_hit@5"] == 1


def test_sweep_gate_and_target_best_threshold():
    rows = sweep_gate([0.9, 0.8], [0.5], [0.6], [0.4, 0.45, 0.6, 0.85])
    by_t = {r["threshold"]: r for r in rows}
    assert by_t[0.4]["pos_accept"] == 2
    assert by_t[0.4]["neg_accept"] == 2
    assert by_t[0.6]["pos_accept_rate"] == 1.0
    assert by_t[0.6]["neg_accept"] == 1
    assert by_t[0.85]["pos_accept_rate"] == 0.5

    best = target_best_threshold(rows, min_pos_accept=0.90)
    assert best is not None
    assert best["threshold"] == 0.6


def test_pick_sample_evenly_spaced():
    assert pick_sample(["a", "b", "c", "d", "e"], 3) == ["a", "c", "e"]
    assert pick_sample([], 3) == []
    assert pick_sample(["a"], 3) == ["a"]
