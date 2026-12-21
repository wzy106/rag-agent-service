"""Rerank 实验：为每条 query 记录候选与精排分数，供漏斗分析与门控标定。

跑法（4 个 worker 并行 CPU 推理，约几分钟）：
    python eval/rerank_experiment.py \
        --test-set eval/test_set_v3_gold.json \
        --negatives eval/negatives.json eval/negatives_hard.json \
        --workers 4 --output eval/output/rerank_experiment_v3.json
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

# 每个 worker 独立加载一份模型/索引
_EMB = None
_VS = None
_BM25 = None
_ALL_DOCS = None
_RERANKER = None
_RECALL_K = None
_VECTOR_WEIGHT = 0.7
_BM25_WEIGHT = 0.3


def _init_worker(num_threads: int, recall_k: int, vector_weight: float, bm25_weight: float):
    global _EMB, _VS, _BM25, _ALL_DOCS, _RERANKER, _RECALL_K, _VECTOR_WEIGHT, _BM25_WEIGHT
    os.environ.setdefault("OMP_NUM_THREADS", str(num_threads))
    import torch

    torch.set_num_threads(num_threads)

    from rag_core.search import (
        DEFAULT_MODEL,
        LocalEmbeddings,
        _get_reranker,
        build_bm25,
        load_vectorstore,
    )

    _EMB = LocalEmbeddings(DEFAULT_MODEL)
    _VS = load_vectorstore(embedding=_EMB)
    _BM25, _ALL_DOCS = build_bm25(_VS)
    _RERANKER = _get_reranker()
    _RECALL_K = recall_k
    _VECTOR_WEIGHT = vector_weight
    _BM25_WEIGHT = bm25_weight


def _process_batch(tasks: list[dict]) -> list[dict]:
    from rag_core.search import hybrid_search

    out = []
    for task in tasks:
        query = task["question"]
        vec = _VS.similarity_search_with_score(query, k=1)
        best_distance = float(vec[0][1]) if vec else None
        candidates = hybrid_search(
            query,
            _VS,
            _BM25,
            _ALL_DOCS,
            k=_RECALL_K,
            vector_weight=_VECTOR_WEIGHT,
            bm25_weight=_BM25_WEIGHT,
        )
        candidate_ids = [d.metadata.get("chunk_id") for d in candidates]
        ranked = []
        if candidates:
            pairs = [(query, d.page_content) for d in candidates]
            scores = _RERANKER.predict(pairs)
            order = sorted(
                range(len(candidates)),
                key=lambda j: float(scores[j]),
                reverse=True,
            )
            for j in order:
                meta = candidates[j].metadata
                ranked.append(
                    {
                        "chunk_id": meta.get("chunk_id"),
                        "source": meta.get("source"),
                        "section_path": meta.get("section_path"),
                        "score": float(scores[j]),
                        "rrf_rank": j + 1,
                    }
                )
        item = {k: v for k, v in task.items() if k != "question"}
        item.update(
            {
                "question": query,
                "best_distance": best_distance,
                "candidate_ids": candidate_ids,
                "ranked": ranked,
            }
        )
        out.append(item)
    return out


def load_negatives(paths: list[str]) -> list[dict]:
    out = []
    for path_str in paths:
        path = Path(path_str)
        data = json.loads(path.read_text(encoding="utf-8"))
        questions = data if isinstance(data, list) else data["questions"]
        group = path.stem
        for q in questions:
            out.append(
                {
                    "kind": "negative",
                    "group": group,
                    "question": q if isinstance(q, str) else q["question"],
                }
            )
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-set", default="eval/test_set_v3_gold.json")
    parser.add_argument(
        "--negatives",
        nargs="+",
        default=["eval/negatives.json", "eval/negatives_hard.json"],
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0, help="每 worker 线程数，0=自动")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条正样本（调试）")
    parser.add_argument("--recall-k", type=int, default=None, help="粗排候选数（默认 RAG_RECALL_K 或 20）")
    parser.add_argument("--vector-weight", type=float, default=0.7, help="RRF 向量权重")
    parser.add_argument("--bm25-weight", type=float, default=0.3, help="RRF BM25 权重")
    parser.add_argument("--output", default="eval/output/rerank_experiment_v3.json")
    args = parser.parse_args()

    from rag_core.search import RECALL_K

    recall_k = RECALL_K if args.recall_k is None else args.recall_k
    if recall_k < 1:
        parser.error("--recall-k 必须 >= 1")
    if args.vector_weight < 0 or args.bm25_weight < 0 or args.vector_weight + args.bm25_weight <= 0:
        parser.error("--vector-weight / --bm25-weight 必须非负且不能同时为 0")

    test_set = json.loads(Path(args.test_set).read_text(encoding="utf-8"))
    if args.limit:
        test_set = test_set[: args.limit]
    tasks = [{"kind": "answerable", **item} for item in test_set]
    tasks += load_negatives(args.negatives)
    total = len(tasks)
    workers = max(1, min(args.workers, total))
    threads = args.threads or max(1, (os.cpu_count() or 4) // workers)
    print(
        f"tasks={total} positives={len(test_set)} workers={workers} threads/worker={threads} "
        f"recall_k={recall_k} weights={args.vector_weight}/{args.bm25_weight}",
        flush=True,
    )

    chunks = [tasks[i::workers] for i in range(workers)]
    started = time.time()
    results: list[dict] = []
    done = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(threads, recall_k, args.vector_weight, args.bm25_weight),
    ) as pool:
        futures = {pool.submit(_process_batch, chunk): idx for idx, chunk in enumerate(chunks)}
        for future in as_completed(futures):
            batch = future.result()
            results.extend(batch)
            done += len(batch)
            print(f"  {done}/{total} ({time.time() - started:.1f}s)", flush=True)

    # 还原输入顺序
    order = {t["question"] + "\0" + t["kind"]: i for i, t in enumerate(tasks)}
    results.sort(key=lambda r: order.get(r["question"] + "\0" + r["kind"], 10**9))

    out = {
        "config": {
            "test_set": args.test_set,
            "negatives": args.negatives,
            "positives": len(test_set),
            "negatives_n": total - len(test_set),
            "workers": workers,
            "threads_per_worker": threads,
            "recall_k": recall_k,
            "vector_weight": args.vector_weight,
            "bm25_weight": args.bm25_weight,
            "elapsed_sec": round(time.time() - started, 1),
        },
        "items": results,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {out_path} in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
