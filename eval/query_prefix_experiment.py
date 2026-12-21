"""Query 侧 embedding 指令前缀实验（不改文档索引/金标）。

对比 baseline（空前缀）与 BGE 中文官方建议前缀
    「为这个句子生成表示以用于检索相关文章：」
先做候选层对比（默认），加 --rerank 复用已有 rerank 分数缓存并补算缺失分数后做精排+门控对比。

跑法：
    # 候选层（不加载 reranker，约 1 分钟）
    python eval/query_prefix_experiment.py

    # 候选 + 精排/门控/配对 bootstrap
    python eval/query_prefix_experiment.py --rerank --workers 4 \
        --score-cache eval/output/query_prefix_scores_v3.json \
        --output eval/output/query_prefix_v3.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from rag_core.eval_metrics import paired_bootstrap_diff, recall_any  # noqa: E402
from retrieval_param_sweep import (  # noqa: E402
    evaluate_positive,
    gate_summary,
    load_baseline_scores,
    load_negatives,
    load_score_cache,
    save_score_cache,
    score_missing,
    summarize_rows,
    sweep_gate,
    target_best_threshold,
)

BGE_ZH_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


def _rate(values) -> dict:
    vals = [v for v in values if v is not None]
    hits = sum(1 for v in vals if v)
    n = len(vals)
    return {"hits": hits, "n": n, "value": hits / n if n else None}


def candidate_metrics(items, candidates: dict, meta: dict) -> dict:
    rows = []
    for item in items:
        q = item["question"]
        cids = candidates.get(q, [])
        gold = item.get("gold_chunk_ids") or []
        expected = item.get("expected_sources") or []
        srcs = [meta[cid]["source"] for cid in cids if cid in meta]
        rows.append(
            {
                "candidate_recall": recall_any(cids, gold) if gold else None,
                "candidate_source_strict": recall_any(srcs, expected) if expected else None,
                "empty": 1 if not cids else 0,
                "count": len(cids),
            }
        )
    return {
        "candidate_recall": _rate([r["candidate_recall"] for r in rows]),
        "candidate_source_strict": _rate([r["candidate_source_strict"] for r in rows]),
        "empty_rate": _rate([r["empty"] for r in rows]),
        "candidate_count_mean": sum(r["count"] for r in rows) / len(rows) if rows else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-set", default="eval/test_set_v3_gold.json")
    parser.add_argument("--holdout", default="eval/holdout_manual_v2.json")
    parser.add_argument("--negatives", nargs="+", default=["eval/negatives.json", "eval/negatives_hard.json"])
    parser.add_argument("--prefix", default=BGE_ZH_QUERY_INSTRUCTION)
    parser.add_argument("--recall-k", type=int, default=20)
    parser.add_argument("--final-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--rerank", action="store_true", help="额外做精排 + 门控 + 配对比较")
    parser.add_argument("--baseline-scores", default="eval/output/rerank_experiment_v3.json")
    parser.add_argument("--score-cache", default="")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--output", default="eval/output/query_prefix_v3.json")
    args = parser.parse_args()

    v3_items = json.loads(Path(args.test_set).read_text(encoding="utf-8"))
    holdout_items = (
        json.loads(Path(args.holdout).read_text(encoding="utf-8")) if Path(args.holdout).exists() else []
    )
    neg_easy, neg_hard = load_negatives(args.negatives)
    print(f"数据：v3={len(v3_items)} holdout={len(holdout_items)} neg_easy={len(neg_easy)} neg_hard={len(neg_hard)}")
    print(f"对比：baseline(前缀='') vs prefix({args.prefix!r})，recall_k={args.recall_k}")

    from rag_core.search import LocalEmbeddings, build_bm25, hybrid_search, load_vectorstore

    print("加载 embedding 和 FAISS 索引...", flush=True)
    embedding = LocalEmbeddings()
    vectorstore = load_vectorstore(embedding=embedding)
    bm25, all_docs = build_bm25(vectorstore)
    meta = {
        doc.metadata.get("chunk_id", ""): {
            "source": doc.metadata.get("source", ""),
            "content": doc.page_content,
        }
        for doc in all_docs
    }
    print(f"索引：{len(all_docs)} chunk", flush=True)

    all_questions = sorted(
        {item["question"] for item in v3_items}
        | {item["question"] for item in holdout_items}
        | set(neg_easy)
        | set(neg_hard)
    )
    variants = [("baseline", ""), ("prefix", args.prefix)]
    candidates: dict[str, dict[str, list[str]]] = {}
    retrieval_ms: dict[str, list[float]] = {}
    for name, prefix in variants:
        embedding.query_prefix = prefix
        cache: dict[str, list[str]] = {}
        timings: list[float] = []
        for idx, q in enumerate(all_questions, 1):
            t0 = time.perf_counter()
            docs = hybrid_search(q, vectorstore, bm25, all_docs, k=args.recall_k)
            timings.append((time.perf_counter() - t0) * 1000)
            cache[q] = [d.metadata.get("chunk_id", "") for d in docs]
            if idx % 100 == 0:
                print(f"  candidate {name}: {idx}/{len(all_questions)}", flush=True)
        candidates[name] = cache
        retrieval_ms[name] = timings
        print(f"候选层完成：{name}", flush=True)

    cand_out = {}
    for name, _ in variants:
        neg_empty = [1 if not candidates[name].get(q) else 0 for q in neg_easy + neg_hard]
        ms = sorted(retrieval_ms[name])
        cand_out[name] = {
            "v3": candidate_metrics(v3_items, candidates[name], meta),
            "holdout": candidate_metrics(holdout_items, candidates[name], meta),
            "negatives_empty_rate": _rate(neg_empty),
            "retrieval_ms_mean": sum(ms) / len(ms) if ms else None,
            "retrieval_ms_median": ms[len(ms) // 2] if ms else None,
        }

    print("\n候选层对比：")
    print("| 变体 | v3 cand recall | v3 cand source | v3 空 | holdout cand recall | holdout cand source | 负样本空 | 检索 ms |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, _ in variants:
        c = cand_out[name]
        print(
            f"| {name} | {c['v3']['candidate_recall']['value']:.1%} | "
            f"{c['v3']['candidate_source_strict']['value']:.1%} | {c['v3']['empty_rate']['value']:.1%} | "
            f"{c['holdout']['candidate_recall']['value']:.1%} | "
            f"{c['holdout']['candidate_source_strict']['value']:.1%} | "
            f"{c['negatives_empty_rate']['value']:.1%} | {c['retrieval_ms_mean']:.1f} |"
        )

    out: dict = {
        "config": {
            "test_set": args.test_set,
            "holdout": args.holdout,
            "negatives": args.negatives,
            "prefix": args.prefix,
            "recall_k": args.recall_k,
            "final_k": args.final_k,
            "threshold": args.threshold,
            "rerank": args.rerank,
        },
        "candidate": cand_out,
    }

    if not args.rerank:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n候选层结果已保存：{out_path}")
        return 0

    # ---- 精排 + 门控 ----
    baseline_cache = load_baseline_scores(args.baseline_scores)
    print(f"\n复用基线 rerank 分数：{len(baseline_cache)} 对", flush=True)
    loaded = 0
    if args.score_cache:
        cached = load_score_cache(args.score_cache)
        loaded = len(cached)
        baseline_cache.update(cached)
        print(f"读取分数缓存：{loaded} 对", flush=True)

    missing_by_q: dict[str, set[str]] = {}
    for name, _ in variants:
        for q in all_questions:
            for cid in candidates[name].get(q, []):
                if (q, cid) not in baseline_cache:
                    missing_by_q.setdefault(q, set()).add(cid)
    workers = max(1, min(args.workers, len(all_questions)))
    threads = args.threads or max(1, (os.cpu_count() or 4) // workers)
    new_scores = score_missing(missing_by_q, meta, baseline_cache, workers, threads)
    score_map = dict(baseline_cache)
    score_map.update(new_scores)
    if args.score_cache:
        save_score_cache(args.score_cache, score_map)
    print(f"分数：复用 {len(baseline_cache)} + 新增 {len(new_scores)} = {len(score_map)} 对", flush=True)

    results = {}
    per_query = {}
    for name, _ in variants:
        v3_rows = [
            evaluate_positive(
                item, candidates[name].get(item["question"], []), score_map, meta, args.threshold, args.final_k
            )
            for item in v3_items
        ]
        holdout_rows = [
            evaluate_positive(
                item, candidates[name].get(item["question"], []), score_map, meta, args.threshold, args.final_k
            )
            for item in holdout_items
        ]
        pos_scores = [r["top_score"] for r in v3_rows]
        easy_scores = [
            -1.0
            if not candidates[name].get(q)
            else max(
                (score_map[(q, cid)] for cid in candidates[name][q]),
            )
            for q in neg_easy
        ]
        hard_scores = [
            -1.0
            if not candidates[name].get(q)
            else max(
                (score_map[(q, cid)] for cid in candidates[name][q]),
            )
            for q in neg_hard
        ]
        sweep = sweep_gate(pos_scores, easy_scores, hard_scores, [i / 100 for i in range(101)])
        results[name] = {
            "v3_positives": summarize_rows(v3_rows),
            "v3_gate": gate_summary(pos_scores, v3_rows, easy_scores, hard_scores, args.threshold),
            "v3_gate_target_best": target_best_threshold(sweep),
            "holdout": summarize_rows(holdout_rows) if holdout_rows else {},
        }
        per_query[name] = {"v3": v3_rows, "holdout": holdout_rows}

    comparisons = {}
    for group in ("v3", "holdout"):
        if not per_query["prefix"][group]:
            continue
        for metric in ("chunk_any", "source_strict", "candidate_recall"):
            a = [1.0 if r.get(metric) else 0.0 for r in per_query["prefix"][group]]
            b = [1.0 if r.get(metric) else 0.0 for r in per_query["baseline"][group]]
            comparisons[f"{group}/{metric}: prefix - baseline"] = paired_bootstrap_diff(
                a, b, n=args.bootstrap
            )

    print("\n精排 + 门控对比：")
    print("| 变体 | recall_k | cand recall | chunk any | source strict | no-gate chunk any | 正样本接受 | easy FPR | hard FPR |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, _ in variants:
        r = results[name]
        v3p = r["v3_positives"]
        g = r["v3_gate"]
        print(
            f"| {name} | {args.recall_k} | {v3p['candidate_recall']['value']:.1%} | "
            f"{v3p['chunk_any']['value']:.1%} | {v3p['source_strict']['value']:.1%} | "
            f"{v3p['chunk_any_nogate']['value']:.1%} | {g['positive_acceptance']['value']:.1%} | "
            f"{g['negative_fpr_easy']['value']:.1%} | {g['negative_fpr_hard']['value']:.1%} |"
        )

    if holdout_items:
        print("\nHoldout（40 条手工留出集）：")
        print("| 变体 | cand recall | chunk any | source strict | no-gate chunk any | 正样本接受 |")
        print("|---|---:|---:|---:|---:|---:|")
        for name, _ in variants:
            h = results[name]["holdout"]
            print(
                f"| {name} | {h['candidate_recall']['value']:.1%} | {h['chunk_any']['value']:.1%} | "
                f"{h['source_strict']['value']:.1%} | {h['chunk_any_nogate']['value']:.1%} | "
                f"{h['accepted']['value']:.1%} |"
            )

    print("\n配对 bootstrap（prefix - baseline）：")
    for key, d in comparisons.items():
        print(f"  {key}: {d['mean_diff']:+.1%} (95% CI {d['ci_low']:+.1%} ~ {d['ci_high']:+.1%}, p={d['p_value']:.3f})")

    out.update(
        {
            "config": {
                **out["config"],
                "baseline_score_pairs_reused": len(baseline_cache),
                "score_cache_pairs_loaded": loaded,
                "new_score_pairs": len(new_scores),
            },
            "rerank": results,
            "comparisons": comparisons,
        }
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
