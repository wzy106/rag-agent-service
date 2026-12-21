"""检索参数扫描：recall_k × 混合权重（候选层 + 复用/补算 Rerank 分数 + 门控阈值）。

设计：
1. 候选层：对每个配置调用生产同款 `hybrid_search`，记录候选 chunk 与候选召回；
2. 精排层：Reranker 分数只依赖 (query, chunk)，复用基线 `rerank_experiment_v3.json`
   已有分数，仅对新增 (query, chunk) 对多 worker 补算，再按配置确定性重排；
3. 门控层：同一批分数上复现 top-1 阈值门控（默认 0.45）并给出阈值扫描；
4. 延迟：抽样测量每配置真实候选数的 rerank 单 query 延迟（默认 14 线程，与
   `eval/benchmark_rerank.py` 同口径）。

跑法：
    # 只做候选层扫描（秒级，不加载 reranker）
    python eval/retrieval_param_sweep.py --skip-rerank

    # 完整扫描（默认 4 workers；会复用已有 rerank_experiment_v3.json 分数）
    python eval/retrieval_param_sweep.py --workers 4 \
        --output eval/output/retrieval_param_sweep_v3.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag_core.eval_metrics import (  # noqa: E402
    bootstrap_ci,
    evidence_coverage,
    mrr,
    ndcg_at_k,
    paired_bootstrap_diff,
    precision_at_k,
    recall_all,
    recall_any,
    wilson_ci,
)

# (name, recall_k, vector_weight, bm25_weight)
CANDIDATE_GRID = [
    ("r10_w70/30", 10, 0.7, 0.3),
    ("r20_w70/30", 20, 0.7, 0.3),
    ("r30_w70/30", 30, 0.7, 0.3),
    ("r40_w70/30", 40, 0.7, 0.3),
    ("r60_w70/30", 60, 0.7, 0.3),
    ("r20_w80/20", 20, 0.8, 0.2),
    ("r20_w60/40", 20, 0.6, 0.4),
    ("r20_w50/50", 20, 0.5, 0.5),
    ("r20_w30/70", 20, 0.3, 0.7),
]
BASE_CONFIG = "r20_w70/30"
DEFAULT_RERANK_CONFIGS = [
    "r20_w70/30",
    "r30_w70/30",
    "r40_w70/30",
    "r20_w80/20",
    "r20_w60/40",
    "r20_w50/50",
]
GRID_MAP = {name: (rk, vw, bw) for name, rk, vw, bw in CANDIDATE_GRID}

_RERANKER = None


def _ids(docs):
    return [d.metadata.get("chunk_id", "") for d in docs]


def _rate(values) -> dict:
    vals = [v for v in values if v is not None]
    hits = int(sum(1 for v in vals if v))
    n = len(vals)
    lo, hi = wilson_ci(hits, n) if n else (0.0, 0.0)
    return {"value": hits / n if n else None, "hits": hits, "n": n, "wilson_low": lo, "wilson_high": hi}


def _mean_ci(values) -> dict:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"value": None, "n": 0}
    lo, hi = bootstrap_ci(vals)
    return {"value": sum(vals) / len(vals), "n": len(vals), "ci_low": lo, "ci_high": hi}


def summarize_rows(rows: list[dict]) -> dict:
    """与 eval_retrieval.summarize 同口径的摘要。"""
    binary = [
        "source_strict",
        "source_relaxed",
        "chunk_any",
        "chunk_all",
        "candidate_recall",
        "source_strict_nogate",
        "chunk_any_nogate",
        "accepted",
    ]
    out = {}
    for key in binary:
        out[key] = _rate([r.get(key) for r in rows])
    for key in ["chunk_precision", "evidence_coverage", "mrr", "ndcg", "diversity"]:
        out[key] = _mean_ci([r.get(key) for r in rows])
    return out


def rank_candidates(question: str, candidate_ids: list[str], score_map: dict[tuple[str, str], float]) -> list[str]:
    """按 reranker 分数降序、chunk_id 升序稳定排序（与 rerank_with_scores 一致）。"""
    return sorted(candidate_ids, key=lambda cid: (-score_map[(question, cid)], cid))


def evaluate_positive(
    item: dict,
    candidate_ids: list[str],
    score_map: dict[tuple[str, str], float],
    meta: dict[str, dict],
    threshold: float | None,
    final_k: int,
) -> dict:
    question = item["question"]
    ranked = rank_candidates(question, candidate_ids, score_map)
    top_score = score_map[(question, ranked[0])] if ranked else -1.0
    accepted = bool(ranked) and (threshold is None or top_score >= threshold)
    gated_ids = ranked[:final_k] if accepted else []
    nogate_ids = ranked[:final_k]

    gold_chunks = item.get("gold_chunk_ids") or []
    evidence = item.get("evidence_chunk_ids") or []
    expected = item.get("expected_sources") or []
    gold_sources = item.get("gold_sources") or expected

    def sources(ids):
        return [meta[cid]["source"] for cid in ids if cid in meta]

    gated_sources = sources(gated_ids)
    nogate_sources = sources(nogate_ids)
    row = {
        "question": question,
        "accepted": accepted,
        "top_score": float(top_score),
        "source_strict": recall_any(gated_sources, expected),
        "source_relaxed": recall_any(gated_sources, gold_sources),
        "source_strict_nogate": recall_any(nogate_sources, expected),
        "diversity": len(set(gated_sources)),
    }
    if gold_chunks:
        row.update(
            {
                "chunk_any": recall_any(gated_ids, gold_chunks),
                "chunk_any_nogate": recall_any(nogate_ids, gold_chunks),
                "chunk_all": recall_all(gated_ids, evidence) if evidence else None,
                "evidence_coverage": evidence_coverage(gated_ids, evidence) if evidence else None,
                "chunk_precision": precision_at_k(gated_ids, gold_chunks, final_k),
                "mrr": mrr(gated_ids, gold_chunks),
                "ndcg": ndcg_at_k(gated_ids, gold_chunks, final_k),
                "candidate_recall": recall_any(candidate_ids, gold_chunks),
            }
        )
    else:
        row.update(
            {
                "chunk_any": None,
                "chunk_any_nogate": None,
                "chunk_all": None,
                "evidence_coverage": None,
                "chunk_precision": None,
                "mrr": None,
                "ndcg": None,
                "candidate_recall": None,
            }
        )
    return row


def top_score_of(candidate_ids: list[str], score_map: dict[tuple[str, str], float], question: str) -> float:
    if not candidate_ids:
        return -1.0
    ranked = rank_candidates(question, candidate_ids, score_map)
    return float(score_map[(question, ranked[0])])


def gate_summary(
    pos_scores: list[float],
    pos_rows: list[dict],
    easy_scores: list[float],
    hard_scores: list[float],
    threshold: float,
) -> dict:
    hard_accept = sum(1 for s in hard_scores if s >= threshold)
    neg_all = len(easy_scores) + len(hard_scores)
    rejected = [r for r in pos_rows if not r["accepted"]]
    rejected_hit5 = sum(1 for r in rejected if r.get("chunk_any_nogate"))
    return {
        "threshold": threshold,
        "positive_acceptance": _rate([1 if s >= threshold else 0 for s in pos_scores]),
        "negative_fpr_all": _rate(
            [1 if s >= threshold else 0 for s in easy_scores + hard_scores]
            if neg_all
            else []
        ),
        "negative_fpr_easy": _rate([1 if s >= threshold else 0 for s in easy_scores]),
        "negative_fpr_hard": _rate([1 if s >= threshold else 0 for s in hard_scores]),
        "positives_rejected": len(rejected),
        "positives_rejected_would_hit@5": rejected_hit5,
        "leaked_hard_negatives": hard_accept,
    }


def sweep_gate(
    pos_scores: list[float],
    easy_scores: list[float],
    hard_scores: list[float],
    thresholds: list[float],
) -> list[dict]:
    rows = []
    for t in thresholds:
        pos_accept = sum(1 for s in pos_scores if s >= t)
        easy_accept = sum(1 for s in easy_scores if s >= t)
        hard_accept = sum(1 for s in hard_scores if s >= t)
        rows.append(
            {
                "threshold": round(t, 4),
                "pos_accept": pos_accept,
                "pos_accept_rate": pos_accept / len(pos_scores) if pos_scores else 0.0,
                "easy_accept": easy_accept,
                "hard_accept": hard_accept,
                "neg_accept": easy_accept + hard_accept,
                "neg_fpr": (easy_accept + hard_accept) / (len(easy_scores) + len(hard_scores))
                if (easy_scores or hard_scores)
                else 0.0,
            }
        )
    return rows


def target_best_threshold(sweep_rows: list[dict], min_pos_accept: float = 0.90) -> dict | None:
    eligible = [r for r in sweep_rows if r["pos_accept_rate"] >= min_pos_accept]
    if not eligible:
        return None
    return min(eligible, key=lambda r: (r["neg_accept"], -r["threshold"]))


def load_negatives(paths: list[str]) -> tuple[list[str], list[str]]:
    easy: list[str] = []
    hard: list[str] = []
    for path_str in paths:
        path = Path(path_str)
        data = json.loads(path.read_text(encoding="utf-8"))
        questions = data if isinstance(data, list) else data["questions"]
        texts = [q if isinstance(q, str) else q["question"] for q in questions]
        if "hard" in path.stem:
            hard.extend(texts)
        else:
            easy.extend(texts)
    return easy, hard


def load_baseline_scores(path: str) -> dict[tuple[str, str], float]:
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    cache: dict[tuple[str, str], float] = {}
    for item in data.get("items", []):
        q = item["question"]
        for row in item.get("ranked", []):
            cid = row.get("chunk_id")
            if cid:
                cache[(q, cid)] = float(row["score"])
    return cache


def load_score_cache(path: str) -> dict[tuple[str, str], float]:
    """读取可复用的 (query, chunk) 分数缓存（按 query 分组的 JSON）。"""
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], float] = {}
    for q, chunk_scores in data.get("scores", {}).items():
        for cid, score in chunk_scores.items():
            out[(q, cid)] = float(score)
    return out


def save_score_cache(path: str, score_map: dict[tuple[str, str], float]) -> None:
    grouped: dict[str, dict[str, float]] = {}
    for (q, cid), score in score_map.items():
        grouped.setdefault(q, {})[cid] = float(score)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"config": {"pairs": len(score_map)}, "scores": grouped}, ensure_ascii=False),
        encoding="utf-8",
    )


def load_baseline_candidate_ids(path: str) -> dict[tuple[str, str], list[str]]:
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], list[str]] = {}
    for item in data.get("items", []):
        out[(item["question"], item.get("kind", ""))] = list(item.get("candidate_ids", []))
    return out


def pick_sample(questions: list[str], n: int) -> list[str]:
    if n <= 0 or not questions:
        return []
    if n >= len(questions):
        return list(questions)
    if n == 1:
        return [questions[0]]
    idxs = [round(i * (len(questions) - 1) / (n - 1)) for i in range(n)]
    return [questions[i] for i in dict.fromkeys(idxs)]


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, int(q * (len(sorted_values) - 1)))
    return sorted_values[idx]


# ---------- Reranker worker（只加载 CrossEncoder，不加载 embedding/BM25） ----------

def _init_score_worker(num_threads: int) -> None:
    global _RERANKER
    os.environ.setdefault("OMP_NUM_THREADS", str(num_threads))
    import torch

    torch.set_num_threads(num_threads)
    from rag_core.search import _get_reranker

    _RERANKER = _get_reranker()


def _score_tasks(tasks: list[dict]) -> list[tuple[str, str, float]]:
    out: list[tuple[str, str, float]] = []
    for task in tasks:
        question = task["question"]
        pairs = task["pairs"]
        if not pairs:
            continue
        raw = _RERANKER.predict([(question, text) for _, text in pairs])
        try:
            scores = [float(s) for s in raw]
        except TypeError:
            scores = [float(raw)]
        for (cid, _), score in zip(pairs, scores):
            out.append((question, cid, score))
    return out


def score_missing(
    missing_by_q: dict[str, set[str]],
    meta: dict[str, dict],
    baseline: dict[tuple[str, str], float],
    workers: int,
    threads: int,
) -> dict[tuple[str, str], float]:
    tasks_by_q = []
    total_pairs = 0
    for q, cids in sorted(missing_by_q.items()):
        pairs = []
        for cid in sorted(cids):
            if cid not in meta:
                raise KeyError(f"chunk_id 不在索引中: {cid}")
            pairs.append((cid, meta[cid]["content"]))
        if pairs:
            tasks_by_q.append({"question": q, "pairs": pairs})
            total_pairs += len(pairs)
    if not tasks_by_q:
        return {}
    print(f"需补算 rerank 分数：{len(tasks_by_q)} 条 query / {total_pairs} 个 (query, chunk) 对", flush=True)

    scored: dict[tuple[str, str], float] = {}
    done_pairs = 0
    done_queries = 0
    total_queries = len(tasks_by_q)
    started = time.time()
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_score_worker,
        initargs=(threads,),
    ) as pool:
        # 一条 query 一个 future：进度可见、并发负载由进程池动态均衡
        futures = [pool.submit(_score_tasks, [task]) for task in tasks_by_q]
        for future in as_completed(futures):
            batch = future.result()
            for q, cid, score in batch:
                scored[(q, cid)] = score
            done_pairs += len(batch)
            done_queries += 1
            if done_queries % 10 == 0 or done_queries == total_queries:
                print(
                    f"  {done_queries}/{total_queries} queries, {done_pairs}/{total_pairs} pairs "
                    f"({time.time() - started:.1f}s)",
                    flush=True,
                )
    return scored


def measure_latency(
    config_names: list[str],
    sample_questions: list[str],
    candidate_cache: dict[tuple[str, str], list[str]],
    meta: dict[str, dict],
    latency_threads: int,
    repeats: int = 1,
) -> dict:
    if not sample_questions:
        return {}
    import torch

    os.environ.setdefault("OMP_NUM_THREADS", str(latency_threads))
    torch.set_num_threads(latency_threads)
    from rag_core.search import _get_reranker

    reranker = _get_reranker()
    # warmup：每条配置各跑一次前 2 个 pair
    for name in config_names:
        cands = candidate_cache.get((name, sample_questions[0]), [])
        if cands:
            reranker.predict([(sample_questions[0], meta[cid]["content"]) for cid in cands[:2]])

    times_by_config: dict[str, list[float]] = {name: [] for name in config_names}
    counts_by_config: dict[str, list[int]] = {name: [] for name in config_names}
    # 按 query 交替配置顺序，避免主机负载/降频漂移只砸中某个配置
    for rep in range(max(1, repeats)):
        for qi, q in enumerate(sample_questions):
            shift = (qi + rep) % len(config_names)
            order = config_names[shift:] + config_names[:shift]
            for name in order:
                cands = candidate_cache.get((name, q), [])
                if not cands:
                    continue
                pairs = [(q, meta[cid]["content"]) for cid in cands]
                t0 = time.perf_counter()
                with torch.inference_mode():
                    reranker.predict(pairs)
                times_by_config[name].append(time.perf_counter() - t0)
                counts_by_config[name].append(len(pairs))

    out = {}
    for name in config_names:
        times = times_by_config[name]
        counts = counts_by_config[name]
        ordered = sorted(times)
        out[name] = {
            "sample_calls": len(times),
            "candidates_mean": sum(counts) / len(counts) if counts else 0.0,
            "rerank_mean_s": sum(times) / len(times) if times else None,
            "rerank_median_s": _percentile(ordered, 0.5) if ordered else None,
            "rerank_p95_s": _percentile(ordered, 0.95) if ordered else None,
        }
    base_name = config_names[0]
    base_mean = out.get(base_name, {}).get("rerank_mean_s")
    if base_mean:
        for name in config_names:
            mean = out[name].get("rerank_mean_s")
            out[name]["relative_to_base"] = mean / base_mean if mean is not None else None
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-set", default="eval/test_set_v3_gold.json")
    parser.add_argument("--holdout", default="eval/holdout_manual_v2.json")
    parser.add_argument("--negatives", nargs="+", default=["eval/negatives.json", "eval/negatives_hard.json"])
    parser.add_argument("--baseline-scores", default="eval/output/rerank_experiment_v3.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0, help="每 worker 线程数，0=自动")
    parser.add_argument("--final-k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--latency-sample", type=int, default=6)
    parser.add_argument("--latency-threads", type=int, default=14)
    parser.add_argument("--latency-repeat", type=int, default=1)
    parser.add_argument("--latency-only", action="store_true", help="只对抽样 query 测 rerank 延迟")
    parser.add_argument("--configs", default=",".join(DEFAULT_RERANK_CONFIGS), help="需要精排评估的配置名（逗号分隔）")
    parser.add_argument("--skip-rerank", action="store_true", help="只做候选层扫描")
    parser.add_argument("--score-cache", default="", help="可选：(query, chunk) 分数缓存 JSON，读取并追加保存")
    parser.add_argument("--output", default="eval/output/retrieval_param_sweep_v3.json")
    args = parser.parse_args()

    for name in args.configs.split(","):
        if name.strip() and name.strip() not in GRID_MAP:
            parser.error(f"未知配置 {name.strip()}；可选：{', '.join(GRID_MAP)}")
    rerank_configs = []
    for name in [BASE_CONFIG] + [n.strip() for n in args.configs.split(",") if n.strip()]:
        if name not in rerank_configs:
            rerank_configs.append(name)

    v3_items = json.loads(Path(args.test_set).read_text(encoding="utf-8"))
    holdout_items = (
        json.loads(Path(args.holdout).read_text(encoding="utf-8")) if Path(args.holdout).exists() else []
    )
    neg_easy, neg_hard = load_negatives(args.negatives)
    print(f"数据：v3={len(v3_items)} holdout={len(holdout_items)} neg_easy={len(neg_easy)} neg_hard={len(neg_hard)}")

    from rag_core.search import LocalEmbeddings, build_bm25, hybrid_search, load_vectorstore

    print("加载 embedding 和 FAISS 索引...", flush=True)
    embedding = LocalEmbeddings()
    vectorstore = load_vectorstore(embedding=embedding)
    bm25, all_docs = build_bm25(vectorstore)
    meta: dict[str, dict] = {}
    for doc in all_docs:
        cid = doc.metadata.get("chunk_id", "")
        meta[cid] = {
            "source": doc.metadata.get("source", ""),
            "section_path": doc.metadata.get("section_path"),
            "content": doc.page_content,
        }
    print(f"索引：{len(all_docs)} chunk", flush=True)

    if args.latency_only:
        sample_questions = pick_sample([item["question"] for item in v3_items], args.latency_sample)
        latency_configs = [n for n in rerank_configs if n in GRID_MAP]
        sample_cache: dict[tuple[str, str], list[str]] = {}
        for cname in latency_configs:
            recall_k, vw, bw = GRID_MAP[cname]
            for q in sample_questions:
                docs = hybrid_search(
                    q, vectorstore, bm25, all_docs, k=recall_k, vector_weight=vw, bm25_weight=bw
                )
                sample_cache[(cname, q)] = _ids(docs)
        latency = measure_latency(
            latency_configs,
            sample_questions,
            sample_cache,
            meta,
            args.latency_threads,
            repeats=args.latency_repeat,
        )
        out = {
            "config": {
                "test_set": args.test_set,
                "sample_queries": len(sample_questions),
                "latency_threads": args.latency_threads,
                "latency_repeat": args.latency_repeat,
                "configs": latency_configs,
                "method": "per-query interleaved configs to reduce host load drift",
            },
            "latency": latency,
        }
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n延迟复测（同 query 交替配置）：")
        for name, row in latency.items():
            print(
                f"  {name}: mean={row['rerank_mean_s']:.2f}s median={row['rerank_median_s']:.2f}s "
                f"p95={row['rerank_p95_s']:.2f}s rel={row.get('relative_to_base'):.2f}x "
                f"candidates={row['candidates_mean']:.0f}"
            )
        print(f"结果已保存：{out_path}")
        return 0

    queue_groups: dict[str, list[str]] = {
        "v3": [item["question"] for item in v3_items],
        "holdout": [item["question"] for item in holdout_items],
        "neg_easy": list(neg_easy),
        "neg_hard": list(neg_hard),
    }
    all_questions = sorted({q for qs in queue_groups.values() for q in qs})

    candidate_cache: dict[tuple[str, str], list[str]] = {}
    retrieval_timings: dict[str, list[float]] = {}
    for cname, recall_k, vw, bw in CANDIDATE_GRID:
        timings: list[float] = []
        for idx, q in enumerate(all_questions, 1):
            t0 = time.perf_counter()
            docs = hybrid_search(
                q,
                vectorstore,
                bm25,
                all_docs,
                k=recall_k,
                vector_weight=vw,
                bm25_weight=bw,
            )
            timings.append((time.perf_counter() - t0) * 1000)
            candidate_cache[(cname, q)] = _ids(docs)
            if idx % 100 == 0:
                print(f"  candidate {cname}: {idx}/{len(all_questions)}", flush=True)
        retrieval_timings[cname] = timings
        print(f"候选层完成：{cname} (recall_k={recall_k}, w={vw}/{bw})", flush=True)

    def candidate_metrics_for(cname: str, items: list[dict]) -> dict:
        rows = []
        for item in items:
            cids = candidate_cache[(cname, item["question"])]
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

    candidate_sweep = {}
    timings_summary = {}
    for cname, _, _, _ in CANDIDATE_GRID:
        cname_metrics = {
            "v3": candidate_metrics_for(cname, v3_items),
            "holdout": candidate_metrics_for(cname, holdout_items),
        }
        neg_empty = [1 if not candidate_cache[(cname, q)] else 0 for q in neg_easy + neg_hard]
        cname_metrics["negatives"] = {"empty_rate": _rate(neg_empty)}
        candidate_sweep[cname] = cname_metrics
        times = sorted(retrieval_timings[cname])
        timings_summary[cname] = {
            "retrieval_ms_mean": sum(times) / len(times) if times else None,
            "retrieval_ms_median": _percentile(times, 0.5) if times else None,
        }

    print("\n候选层（v3 / holdout）：")
    print("| 配置 | recall_k | 权重 | v3 cand recall | v3 cand source | v3 空 | holdout cand recall | holdout cand source | 检索 ms |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for cname, recall_k, vw, bw in CANDIDATE_GRID:
        s = candidate_sweep[cname]
        print(
            f"| {cname} | {recall_k} | {vw}/{bw} | "
            f"{s['v3']['candidate_recall']['value']:.1%} | {s['v3']['candidate_source_strict']['value']:.1%} | "
            f"{s['v3']['empty_rate']['value']:.1%} | "
            f"{s['holdout']['candidate_recall']['value']:.1%} | "
            f"{s['holdout']['candidate_source_strict']['value']:.1%} | "
            f"{timings_summary[cname]['retrieval_ms_mean']:.1f} |"
        )

    out: dict = {
        "config": {
            "test_set": args.test_set,
            "holdout": args.holdout,
            "negatives": args.negatives,
            "final_k": args.final_k,
            "threshold": args.threshold,
            "bootstrap": args.bootstrap,
            "candidate_grid": [
                {"name": n, "recall_k": rk, "vector_weight": vw, "bm25_weight": bw}
                for n, rk, vw, bw in CANDIDATE_GRID
            ],
            "rerank_configs": rerank_configs,
            "latency_sample": args.latency_sample,
            "latency_threads": args.latency_threads,
        },
        "candidate_sweep": candidate_sweep,
        "retrieval_timing": timings_summary,
    }

    if args.skip_rerank:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n候选层结果已保存：{out_path}")
        return 0

    baseline_cache = load_baseline_scores(args.baseline_scores)
    print(f"\n复用基线 rerank 分数：{len(baseline_cache)} 对（{args.baseline_scores}）", flush=True)
    cache_loaded = 0
    if args.score_cache:
        cached = load_score_cache(args.score_cache)
        cache_loaded = len(cached)
        baseline_cache.update(cached)
        print(f"读取分数缓存：{cache_loaded} 对（{args.score_cache}）", flush=True)
    baseline_candidates = load_baseline_candidate_ids(args.baseline_scores)
    base_consistency = {
        "baseline_candidate_lists_checked": 0,
        "baseline_candidate_list_mismatches": 0,
    }
    if baseline_candidates:
        for item in v3_items:
            recorded = baseline_candidates.get((item["question"], "answerable"))
            if recorded is None:
                continue
            base_consistency["baseline_candidate_lists_checked"] += 1
            if candidate_cache[(BASE_CONFIG, item["question"])] != recorded:
                base_consistency["baseline_candidate_list_mismatches"] += 1
        for q in neg_easy:
            recorded = baseline_candidates.get((q, "negative"))
            if recorded is None:
                continue
            base_consistency["baseline_candidate_lists_checked"] += 1
            if candidate_cache[(BASE_CONFIG, q)] != recorded:
                base_consistency["baseline_candidate_list_mismatches"] += 1
        for q in neg_hard:
            recorded = baseline_candidates.get((q, "negative"))
            if recorded is None:
                continue
            base_consistency["baseline_candidate_lists_checked"] += 1
            if candidate_cache[(BASE_CONFIG, q)] != recorded:
                base_consistency["baseline_candidate_list_mismatches"] += 1
    print(f"基线候选列表比对：checked={base_consistency['baseline_candidate_lists_checked']}, "
          f"mismatch={base_consistency['baseline_candidate_list_mismatches']}")

    missing_by_q: dict[str, set[str]] = {}
    for cname in rerank_configs:
        for q in all_questions:
            for cid in candidate_cache[(cname, q)]:
                if (q, cid) not in baseline_cache:
                    missing_by_q.setdefault(q, set()).add(cid)
    workers = max(1, min(args.workers, len(all_questions)))
    threads = args.threads or max(1, (os.cpu_count() or 4) // workers)
    new_scores = score_missing(missing_by_q, meta, baseline_cache, workers, threads)
    score_map = dict(baseline_cache)
    score_map.update(new_scores)
    if args.score_cache:
        save_score_cache(args.score_cache, score_map)
        print(f"分数缓存已保存：{args.score_cache}", flush=True)
    print(f"分数：复用 {len(baseline_cache)} + 新增 {len(new_scores)} = {len(score_map)} 对")

    results: dict[str, dict] = {}
    per_query_rows: dict[str, dict[str, list[dict]]] = {}
    threshold_grid = [round(0.35 + 0.05 * i, 2) for i in range(5)]
    full_sweep_grid = [i / 100 for i in range(101)]
    for cname in rerank_configs:
        v3_rows = [
            evaluate_positive(
                item,
                candidate_cache[(cname, item["question"])],
                score_map,
                meta,
                args.threshold,
                args.final_k,
            )
            for item in v3_items
        ]
        holdout_rows = [
            evaluate_positive(
                item,
                candidate_cache[(cname, item["question"])],
                score_map,
                meta,
                args.threshold,
                args.final_k,
            )
            for item in holdout_items
        ]
        pos_scores = [top_score_of(candidate_cache[(cname, item["question"])], score_map, item["question"]) for item in v3_items]
        easy_scores = [top_score_of(candidate_cache[(cname, q)], score_map, q) for q in neg_easy]
        hard_scores = [top_score_of(candidate_cache[(cname, q)], score_map, q) for q in neg_hard]
        sweep = sweep_gate(pos_scores, easy_scores, hard_scores, full_sweep_grid)
        results[cname] = {
            "v3_positives": summarize_rows(v3_rows),
            "v3_gate": gate_summary(pos_scores, v3_rows, easy_scores, hard_scores, args.threshold),
            "v3_gate_sweep": sweep_gate(pos_scores, easy_scores, hard_scores, threshold_grid),
            "v3_gate_target_best": target_best_threshold(sweep),
            "holdout": summarize_rows(holdout_rows)
            if holdout_rows
            else {},
        }
        per_query_rows[cname] = {"v3": v3_rows, "holdout": holdout_rows}
        print(f"评估完成：{cname} v3 chunk_any={results[cname]['v3_positives']['chunk_any']['value']:.1%} "
              f"holdout chunk_any={results[cname]['holdout'].get('chunk_any', {}).get('value')}")

    # 门控阈值扫描 & 目标最优
    # 说明：v3_gate_sweep 已记录 0.35~0.55，v3_gate_target_best 按 pos_accept>=90% 选负样本最少
    comparisons = {}
    for cname in rerank_configs:
        if cname == BASE_CONFIG:
            continue
        for group, key in (("v3", "v3_positives"), ("holdout", "holdout")):
            if not per_query_rows[cname][group]:
                continue
            for metric in ["chunk_any", "source_strict", "candidate_recall"]:
                a = [1.0 if r.get(metric) else 0.0 for r in per_query_rows[cname][group]]
                b = [1.0 if r.get(metric) else 0.0 for r in per_query_rows[BASE_CONFIG][group]]
                if not a:
                    continue
                diff = paired_bootstrap_diff(a, b, n=args.bootstrap)
                comparisons[f"{group}/{metric}: {cname} - {BASE_CONFIG}"] = diff

    latency = measure_latency(
        rerank_configs,
        pick_sample([item["question"] for item in v3_items], args.latency_sample),
        candidate_cache,
        meta,
        args.latency_threads,
        repeats=args.latency_repeat,
    )

    out.update(
        {
            "config": {
                **out["config"],
                "workers": workers,
                "threads_per_worker": threads,
                "baseline_scores": args.baseline_scores,
                "baseline_score_pairs_reused": len(baseline_cache),
                "score_cache": args.score_cache or None,
                "score_cache_pairs_loaded": cache_loaded,
                "new_score_pairs": len(new_scores),
                "threshold_sweep_grid": threshold_grid,
            },
            "baseline_consistency": base_consistency,
            "results": results,
            "comparisons": comparisons,
            "latency": latency,
        }
    )

    print("\n精排 + 门控（v3）：")
    print("| 配置 | recall_k | 权重 | cand recall | chunk any | source strict | no-gate chunk any | 正样本接受 | easy FPR | hard FPR | rerank平均s |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cname in rerank_configs:
        recall_k, vw, bw = GRID_MAP[cname]
        r = results[cname]
        v3p = r["v3_positives"]
        g = r["v3_gate"]
        lat = latency.get(cname, {})
        print(
            f"| {cname} | {recall_k} | {vw}/{bw} | "
            f"{v3p['candidate_recall']['value']:.1%} | {v3p['chunk_any']['value']:.1%} | "
            f"{v3p['source_strict']['value']:.1%} | {v3p['chunk_any_nogate']['value']:.1%} | "
            f"{g['positive_acceptance']['value']:.1%} | "
            f"{g['negative_fpr_easy']['value']:.1%} | {g['negative_fpr_hard']['value']:.1%} | "
            f"{lat.get('rerank_mean_s', 0):.2f} |"
        )

    if holdout_items:
        print("\nHoldout（40 条手工留出集）：")
        print("| 配置 | cand recall | chunk any | source strict | no-gate chunk any | 正样本接受 |")
        print("|---|---:|---:|---:|---:|---:|")
        for cname in rerank_configs:
            h = results[cname]["holdout"]
            print(
                f"| {cname} | {h['candidate_recall']['value']:.1%} | {h['chunk_any']['value']:.1%} | "
                f"{h['source_strict']['value']:.1%} | {h['chunk_any_nogate']['value']:.1%} | "
                f"{h['accepted']['value']:.1%} |"
            )

    print("\n相对基线的配对 bootstrap（chunk_any）：")
    for cname in rerank_configs:
        if cname == BASE_CONFIG:
            continue
        for group in ("v3", "holdout"):
            key = f"{group}/chunk_any: {cname} - {BASE_CONFIG}"
            if key in comparisons:
                d = comparisons[key]
                print(
                    f"  {group} {cname}: {d['mean_diff']:+.1%} "
                    f"(95% CI {d['ci_low']:+.1%} ~ {d['ci_high']:+.1%}, p={d['p_value']:.3f})"
                )

    print("\n门控目标最优点（pos_accept>=90% 且负样本接受最少）：")
    for cname in rerank_configs:
        best = results[cname]["v3_gate_target_best"]
        if best:
            print(
                f"  {cname}: threshold={best['threshold']:.2f} "
                f"pos_accept={best['pos_accept_rate']:.1%} neg_accept={best['neg_accept']}"
            )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
