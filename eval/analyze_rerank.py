"""分析 eval/rerank_experiment.py 的原始结果：

1. 检索漏斗：不同 final_k 下的 source/chunk 指标（含无门控）
2. 可答性门控：reranker top-1 分数阈值扫描（正样本接受率 vs 负样本 FPR）
3. 输出最终阈值下的门控指标与残余漏网 hard 负样本

跑法：
    python eval/analyze_rerank.py \
        --experiment eval/output/rerank_experiment_v3.json \
        --threshold 0.45 \
        --output eval/output/rerank_analysis_v3.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag_core.eval_metrics import (
    evidence_coverage,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_all,
    recall_any,
    wilson_ci,
)


def top_score(item: dict) -> float:
    ranked = item.get("ranked") or []
    return ranked[0]["score"] if ranked else -1.0


def hits_at(item: dict, k: int) -> bool:
    ids = [r["chunk_id"] for r in item.get("ranked", [])[:k]]
    return bool(recall_any(ids, item.get("gold_chunk_ids") or []))


def funnel_metrics(positives: list[dict], k: int) -> dict:
    rows = []
    for item in positives:
        ranked = item.get("ranked", [])[:k]
        ids = [r["chunk_id"] for r in ranked]
        srcs = [r["source"] for r in ranked]
        gold = item.get("gold_chunk_ids") or []
        evidence = item.get("evidence_chunk_ids") or []
        expected = item.get("expected_sources") or []
        gold_sources = item.get("gold_sources") or expected
        rows.append(
            {
                "source_strict": recall_any(srcs, expected),
                "source_relaxed": recall_any(srcs, gold_sources),
                "chunk_any": recall_any(ids, gold),
                "chunk_all": recall_all(ids, evidence) if evidence else None,
                "evidence_coverage": evidence_coverage(ids, evidence) if evidence else None,
                "chunk_precision": precision_at_k(ids, gold, k),
                "mrr": mrr(ids, gold),
                "ndcg": ndcg_at_k(ids, gold, k),
            }
        )
    out = {}
    for key in rows[0]:
        vals = [r[key] for r in rows if r[key] is not None]
        out[key] = sum(vals) / len(vals) if vals else None
    out["n"] = len(rows)
    return out


def rate(successes: int, total: int) -> dict:
    lo, hi = wilson_ci(successes, total) if total else (0.0, 0.0)
    return {
        "hits": successes,
        "n": total,
        "value": successes / total if total else None,
        "wilson_low": lo,
        "wilson_high": hi,
    }


def gate_metrics(positives, neg_easy, neg_hard, threshold: float) -> dict:
    pos_accept = [x for x in positives if top_score(x) >= threshold]
    pos_rejected = [x for x in positives if top_score(x) < threshold]
    hard_accept = [x for x in neg_hard if top_score(x) >= threshold]
    easy_accept = [x for x in neg_easy if top_score(x) >= threshold]
    neg_all = neg_easy + neg_hard
    neg_accept = easy_accept + hard_accept

    hit3 = sum(1 for x in pos_accept if hits_at(x, 3))
    hit5 = sum(1 for x in pos_accept if hits_at(x, 5))
    rejected_hit3 = sum(1 for x in pos_rejected if hits_at(x, 3))
    rejected_hit5 = sum(1 for x in pos_rejected if hits_at(x, 5))
    tp = len(pos_accept)
    fp = len(neg_accept)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / len(positives) if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "positive_acceptance": rate(len(pos_accept), len(positives)),
        "negative_fpr_all": rate(len(neg_accept), len(neg_all)),
        "negative_fpr_easy": rate(len(easy_accept), len(neg_easy)),
        "negative_fpr_hard": rate(len(hard_accept), len(neg_hard)),
        "positives_rejected": len(pos_rejected),
        "positives_rejected_would_hit@3": rejected_hit3,
        "positives_rejected_would_hit@5": rejected_hit5,
        "hit@3_after_gate": rate(hit3, len(positives)),
        "hit@5_after_gate": rate(hit5, len(positives)),
        "hit@3_given_accept": rate(hit3, len(pos_accept)),
        "hit@5_given_accept": rate(hit5, len(pos_accept)),
        "precision_accepted": precision,
        "recall_accepted": recall,
        "f1_accepted": f1,
        "leaked_hard_negatives": [
            {"question": x["question"], "score": round(top_score(x), 4)}
            for x in hard_accept
        ],
    }


def sweep(positives, neg_easy, neg_hard, thresholds) -> list[dict]:
    rows = []
    for t in thresholds:
        pos_accept = sum(1 for x in positives if top_score(x) >= t)
        neg_accept = sum(
            1 for x in neg_easy + neg_hard if top_score(x) >= t
        )
        hard_accept = sum(1 for x in neg_hard if top_score(x) >= t)
        easy_accept = sum(1 for x in neg_easy if top_score(x) >= t)
        rows.append(
            {
                "threshold": round(t, 4),
                "pos_accept": pos_accept,
                "pos_accept_rate": pos_accept / len(positives),
                "hard_accept": hard_accept,
                "easy_accept": easy_accept,
                "neg_accept": neg_accept,
                "neg_fpr": neg_accept / (len(neg_easy) + len(neg_hard)),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="eval/output/rerank_experiment_v3.json")
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--output", default="eval/output/rerank_analysis_v3.json")
    args = parser.parse_args()

    data = json.loads(Path(args.experiment).read_text(encoding="utf-8"))
    items = data["items"]
    positives = [x for x in items if x.get("kind") == "answerable"]
    neg_easy = [x for x in items if x.get("kind") == "negative" and x.get("group") == "negatives"]
    neg_hard = [x for x in items if x.get("kind") == "negative" and x.get("group") == "negatives_hard"]
    if not positives or not neg_easy or not neg_hard:
        print("实验数据缺少正/负样本分组", file=sys.stderr)
        return 1

    # 1) 漏斗：不同 final_k 下的检索指标
    funnel = {str(k): funnel_metrics(positives, k) for k in (1, 2, 3, 5, 7, 10)}
    candidate_recall = rate(
        sum(
            1
            for x in positives
            if recall_any(x.get("candidate_ids", []), x.get("gold_chunk_ids") or [])
        ),
        len(positives),
    )

    # 2) 门控：阈值扫描 + 目标约束下的最优点
    thresholds = sorted(set([round(t, 3) for t in [i / 100 for i in range(101)]] + [args.threshold]))
    sweep_rows = sweep(positives, neg_easy, neg_hard, thresholds)
    target_rows = [
        r for r in sweep_rows
        if r["pos_accept_rate"] >= 0.90
    ]
    target_best = min(
        target_rows,
        key=lambda r: (r["neg_accept"], -r["threshold"]),
    ) if target_rows else None
    chosen = gate_metrics(positives, neg_easy, neg_hard, args.threshold)

    out = {
        "config": {
            "experiment": args.experiment,
            "threshold": args.threshold,
            "positives": len(positives),
            "negatives_easy": len(neg_easy),
            "negatives_hard": len(neg_hard),
            "recall_k": data.get("config", {}).get("recall_k"),
        },
        "candidate_recall": candidate_recall,
        "funnel": funnel,
        "gate_target_rule": "positive acceptance >= 90%, minimize negative accepted (ties: higher threshold)",
        "gate_target_best": target_best,
        "gate_chosen": chosen,
        "gate_sweep": sweep_rows,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"候选召回 candidate_recall@{data.get('config', {}).get('recall_k')}: "
          f"{candidate_recall['value']:.1%} ({candidate_recall['hits']}/{candidate_recall['n']})")
    print("\n最终阶段漏斗（无门控，rerank 排序）：")
    print("| final_k | chunk_any | chunk_all | source_strict | precision | nDCG@k |")
    print("|---:|---:|---:|---:|---:|---:|")
    for k in (1, 2, 3, 5, 7, 10):
        m = funnel[str(k)]
        print(f"| {k} | {m['chunk_any']:.1%} | {m['chunk_all']:.1%} | "
              f"{m['source_strict']:.1%} | {m['chunk_precision']:.3f} | {m['ndcg']:.3f} |")
    print(f"\n门控阈值 {args.threshold}:")
    print(f"  正样本接受率: {chosen['positive_acceptance']['value']:.1%} "
          f"({chosen['positive_acceptance']['hits']}/{chosen['positive_acceptance']['n']})")
    print(f"  负样本 FPR: all={chosen['negative_fpr_all']['value']:.1%}, "
          f"easy={chosen['negative_fpr_easy']['value']:.1%}, "
          f"hard={chosen['negative_fpr_hard']['value']:.1%}")
    print(f"  门控后 hit@3={chosen['hit@3_after_gate']['value']:.1%}, "
          f"hit@5={chosen['hit@5_after_gate']['value']:.1%}")
    if target_best:
        print(f"  目标约束最优点 threshold={target_best['threshold']}: "
              f"pos_accept={target_best['pos_accept_rate']:.1%}, neg_accept={target_best['neg_accept']}")
    print(f"保存：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
