"""多轮 query rewrite 评估：raw 追问 vs 改写后独立查询的检索命中。

使用与线上相同的改写 prompt（rag_core/query_rewrite.py）与检索 pipeline
（hybrid_search_with_rerank，final_k/门控取当前配置）。

Usage:
    python eval/eval_multiturn.py \
        --test-set eval/multiturn_test_set_v1.json \
        --jsonl eval/output/multiturn_v1.jsonl \
        --summary eval/output/multiturn_v1_summary.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(_PROJECT_ROOT / ".env")

from openai import AsyncOpenAI

from rag_core.eval_metrics import paired_bootstrap_diff, recall_any, wilson_ci
from rag_core.llm import aux_extra_body, build_async_openai_client, resolve_llm_api_key
from rag_core.query_rewrite import (
    build_rewrite_messages,
    clean_rewrite_output,
)
from rag_core.search import (
    DEFAULT_MODEL,
    ENABLE_RERANK,
    FINAL_K,
    MIN_RERANK_SCORE,
    LocalEmbeddings,
    RECALL_K,
    build_bm25,
    hybrid_search_with_rerank,
    load_vectorstore,
)


def _rate(values: list[bool]) -> dict:
    n = len(values)
    hits = sum(1 for v in values if v)
    lo, hi = wilson_ci(hits, n) if n else (0.0, 0.0)
    return {
        "hits": hits,
        "n": n,
        "value": hits / n if n else None,
        "wilson_low": lo,
        "wilson_high": hi,
    }


async def rewrite_question(
    client: AsyncOpenAI,
    model: str,
    item: dict,
) -> tuple[str, str | None]:
    messages = build_rewrite_messages(item["question"], item.get("history", []))
    if messages is None:
        return item["question"], None
    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            max_tokens=256,
            extra_body=aux_extra_body(client),
        )
        content = resp.choices[0].message.content or ""
        return clean_rewrite_output(content, item["question"]), None
    except Exception as exc:  # noqa: BLE001
        return item["question"], f"{type(exc).__name__}: {exc}"


def _hit(results, gold_chunks, gold_sources) -> tuple[bool, list[str], list[str]]:
    ids = [d.metadata.get("chunk_id", "") for d in results]
    sources = [d.metadata.get("source", "") for d in results]
    if gold_chunks:
        return bool(recall_any(ids, gold_chunks)), ids, sources
    return bool(recall_any(sources, gold_sources)), ids, sources


async def main_async(args) -> int:
    api_key = resolve_llm_api_key()
    if not api_key:
        print("缺少 OPENCODE_API_KEY / DEEPSEEK_API_KEY", file=sys.stderr)
        return 1

    items = json.loads(Path(args.test_set).read_text(encoding="utf-8"))
    if args.limit:
        items = items[: args.limit]
    print(f"多轮测试集：{len(items)} 条")

    client = build_async_openai_client(
        api_key=api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL"),
    )
    model = args.rewrite_model or os.getenv("QUERY_REWRITE_MODEL") or "deepseek-chat"

    print("改写查询...")
    sem = asyncio.Semaphore(args.concurrency)
    rewritten = []

    async def one(item):
        async with sem:
            return await rewrite_question(client, model, item)

    rewritten = await asyncio.gather(*(one(item) for item in items))

    print("加载 embedding 和 FAISS 索引...")
    embedding = LocalEmbeddings(DEFAULT_MODEL)
    vectorstore = load_vectorstore(embedding=embedding)
    bm25, all_docs = build_bm25(vectorstore)
    print(f"索引：{len(all_docs)} chunk")

    rows = []
    for i, (item, (rewritten_q, rewrite_error)) in enumerate(zip(items, rewritten), 1):
        gold_chunks = item.get("gold_chunk_ids") or []
        gold_sources = item.get("gold_sources") or item.get("expected_sources") or []

        t0 = time.time()
        raw_results = await asyncio.to_thread(
            hybrid_search_with_rerank,
            item["question"],
            vectorstore=vectorstore,
            bm25=bm25,
            all_docs=all_docs,
        )
        raw_ms = (time.time() - t0) * 1000

        t0 = time.time()
        rw_results = await asyncio.to_thread(
            hybrid_search_with_rerank,
            rewritten_q,
            vectorstore=vectorstore,
            bm25=bm25,
            all_docs=all_docs,
        )
        rw_ms = (time.time() - t0) * 1000

        raw_hit, raw_ids, raw_sources = _hit(raw_results, gold_chunks, gold_sources)
        rw_hit, rw_ids, rw_sources = _hit(rw_results, gold_chunks, gold_sources)
        row = {
            "id": item.get("id"),
            "source": item.get("source"),
            "history": item.get("history", []),
            "question": item["question"],
            "rewritten_query": rewritten_q,
            "resolved_query": item.get("resolved_query"),
            "rewrite_changed": rewritten_q != item["question"],
            "rewrite_error": rewrite_error,
            "gold_chunk_ids": gold_chunks,
            "gold_sources": gold_sources,
            "raw_hit": raw_hit,
            "rewritten_hit": rw_hit,
            "raw_retrieved_ids": raw_ids,
            "rewritten_retrieved_ids": rw_ids,
            "raw_retrieved_sources": raw_sources,
            "rewritten_retrieved_sources": rw_sources,
            "raw_empty": not raw_results,
            "rewritten_empty": not rw_results,
            "raw_ms": raw_ms,
            "rewritten_ms": rw_ms,
        }
        rows.append(row)
        if i % 5 == 0:
            print(f"  {i}/{len(items)} raw={sum(r['raw_hit'] for r in rows)} "
                  f"rewritten={sum(r['rewritten_hit'] for r in rows)}", flush=True)

    raw_vec = [1.0 if r["raw_hit"] else 0.0 for r in rows]
    rw_vec = [1.0 if r["rewritten_hit"] else 0.0 for r in rows]
    diff = paired_bootstrap_diff(rw_vec, raw_vec, n=args.bootstrap)
    only_raw = [r for r in rows if r["raw_hit"] and not r["rewritten_hit"]]
    only_rw = [r for r in rows if r["rewritten_hit"] and not r["raw_hit"]]
    both = sum(1 for r in rows if r["raw_hit"] and r["rewritten_hit"])
    neither = sum(1 for r in rows if not r["raw_hit"] and not r["rewritten_hit"])

    summary = {
        "config": {
            "test_set": args.test_set,
            "n": len(rows),
            "rewrite_model": model,
            "rewrite_error": sum(1 for r in rows if r["rewrite_error"]),
            "rewrite_changed": sum(1 for r in rows if r["rewrite_changed"]),
            "recall_k": RECALL_K,
            "final_k": FINAL_K,
            "enable_rerank": ENABLE_RERANK,
            "min_rerank_score": MIN_RERANK_SCORE,
            "bootstrap": args.bootstrap,
        },
        "raw_hit": _rate([r["raw_hit"] for r in rows]),
        "rewritten_hit": _rate([r["rewritten_hit"] for r in rows]),
        "paired_diff_rewritten_minus_raw": diff,
        "counts": {
            "both": both,
            "only_raw": len(only_raw),
            "only_rewritten": len(only_rw),
            "neither": neither,
            "raw_empty": sum(1 for r in rows if r["raw_empty"]),
            "rewritten_empty": sum(1 for r in rows if r["rewritten_empty"]),
        },
    }

    jsonl_path = Path(args.jsonl)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary_path = Path(args.summary)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print("多轮 query rewrite 检索评估")
    print("=" * 70)
    print(f"raw hit:       {summary['raw_hit']['value']:.1%} "
          f"({summary['raw_hit']['hits']}/{summary['raw_hit']['n']}) "
          f"CI {summary['raw_hit']['wilson_low']:.1%}~{summary['raw_hit']['wilson_high']:.1%}")
    print(f"rewritten hit: {summary['rewritten_hit']['value']:.1%} "
          f"({summary['rewritten_hit']['hits']}/{summary['rewritten_hit']['n']}) "
          f"CI {summary['rewritten_hit']['wilson_low']:.1%}~{summary['rewritten_hit']['wilson_high']:.1%}")
    print(f"paired diff: {diff['mean_diff']:+.1%} "
          f"(95% CI {diff['ci_low']:+.1%}~{diff['ci_high']:+.1%}, p={diff['p_value']:.3f})")
    print(f"both={both}, only_raw={len(only_raw)}, only_rewritten={len(only_rw)}, neither={neither}")
    print(f"jsonl: {jsonl_path}")
    print(f"summary: {summary_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-set", default="eval/multiturn_test_set_v1.json")
    parser.add_argument("--rewrite-model", default="")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--jsonl", default="eval/output/multiturn_v1.jsonl")
    parser.add_argument("--summary", default="eval/output/multiturn_v1_summary.json")
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
