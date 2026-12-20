"""从 v3 独立问题生成多轮评估集：前置对话 + 依赖上下文的追问。

每条样本保留原独立问题作为 `resolved_query` 参考，以及原金标（gold_chunk_ids/gold_sources），
追问的答案目标不变，只是单独看依赖上下文。

Usage:
    python scripts/generate_multiturn_testset.py \
        --input eval/test_set_v3_gold.json \
        --output eval/multiturn_test_set_v1.json --n 40 --seed 42
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pickle
import random
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(_PROJECT_ROOT / ".env")

from openai import AsyncOpenAI

from rag_core.llm import aux_extra_body, build_async_openai_client, resolve_llm_api_key

PROMPT_TEMPLATE = """你是一个 RAG 多轮对话测试集生成助手。

下面给出一个独立问题（目标问题）和包含其答案的证据片段。请构造一轮前置对话和一条依赖上下文的追问：

要求：
1. `history` 是两条消息：[user, assistant]。前置对话围绕同一篇文档/同一主题，但问的是另一个侧面；助手回答基于证据片段，简短自然（不超过 80 字），不要直接回答目标问题。
2. `followup_question` 是用户紧接着的追问，询问的正是目标问题想知道的内容；但它必须依赖上一轮上下文：使用“它/这个/这种/刚才/那...”等指代词，或省略主语，使单独看这条追问时信息不完整。
3. `followup_question` 不能原样重复目标问题，也不能包含目标问题的全部关键词；结合 history 后意图应明确。
4. 不要输出解释，只输出一个 JSON 对象：
{{"history": [{{"role": "user", "content": "..."}}, {{"role": "assistant", "content": "..."}}], "followup_question": "..."}}

目标问题：
{question}

证据片段：
{evidence}
"""

CONTEXT_MARKERS = (
    "它", "这个", "这种", "该", "那", "这", "其", "前者", "后者",
    "上述", "刚才", "前面", "上面", "此", "同样",
)


def parse_json_object(content: str) -> dict:
    content = content.strip()
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()
    return json.loads(content)


def load_gold_contents(index_path: Path) -> dict[str, str]:
    obj = pickle.load(open(index_path, "rb"))
    docstore = obj[0] if isinstance(obj, tuple) else obj
    return {
        doc.metadata.get("chunk_id", ""): doc.page_content
        for doc in docstore._dict.values()
    }


def valid_followup(item: dict, resolved_query: str) -> bool:
    history = item.get("history")
    followup = str(item.get("followup_question", "")).strip()
    if not isinstance(history, list) or len(history) != 2:
        return False
    if not all(
        isinstance(m, dict)
        and m.get("role") in ("user", "assistant")
        and str(m.get("content", "")).strip()
        for m in history
    ):
        return False
    if not followup or followup == resolved_query or followup == history[0]["content"]:
        return False
    if not any(marker in followup for marker in CONTEXT_MARKERS):
        return False
    if len(followup) < 6 or len(followup) > 80:
        return False
    return True


async def generate_one(
    item: dict,
    gold_contents: dict[str, str],
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    model: str,
) -> dict | None:
    evidence = "\n\n".join(
        gold_contents.get(cid, "") for cid in item.get("gold_chunk_ids", [])
    ).strip()
    if not evidence:
        return None
    prompt = PROMPT_TEMPLATE.format(question=item["question"], evidence=evidence[:1500])
    for attempt in range(2):
        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7 if attempt == 0 else 0.3,
                    max_tokens=500,
                    extra_body=aux_extra_body(client),
                )
                parsed = parse_json_object(resp.choices[0].message.content or "")
            except Exception as exc:  # noqa: BLE001
                print(f"  [跳过] {item['question']!r}: {type(exc).__name__}: {exc}")
                continue
        if not valid_followup(parsed, item["question"]):
            continue
        return {
            "source": (item.get("expected_sources") or [""])[0],
            "history": [
                {"role": parsed["history"][0]["role"], "content": parsed["history"][0]["content"].strip()},
                {"role": parsed["history"][1]["role"], "content": parsed["history"][1]["content"].strip()},
            ],
            "question": parsed["followup_question"].strip(),
            "resolved_query": item["question"],
            "gold_chunk_ids": item.get("gold_chunk_ids", []),
            "gold_sources": item.get("gold_sources", item.get("expected_sources", [])),
            "expected_sources": item.get("expected_sources", []),
            "evidence_chunk_ids": item.get("evidence_chunk_ids", []),
            "generator_version": "multiturn-v1",
        }
    return None


async def main_async(args) -> int:
    api_key = resolve_llm_api_key()
    if not api_key:
        print("缺少 OPENCODE_API_KEY / DEEPSEEK_API_KEY", file=sys.stderr)
        return 1
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    candidates = [x for x in data if x.get("gold_chunk_ids")]
    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    gold_contents = load_gold_contents(Path(args.index_dir) / "index.pkl")

    client = build_async_openai_client(
        api_key=api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL"),
    )
    sem = asyncio.Semaphore(args.concurrency)
    tasks = [
        generate_one(item, gold_contents, client, sem, args.model)
        for item in candidates[: args.candidates]
    ]
    results = []
    for coro in asyncio.as_completed(tasks):
        row = await coro
        if row is not None:
            results.append(row)
            print(f"  [{len(results)}] {row['question']}")

    # 稳定 id + 输出顺序（取前 n 条）
    results.sort(key=lambda r: r["resolved_query"])
    results = results[: args.n]
    for i, row in enumerate(results, 1):
        row["id"] = f"mt-{i:03d}"

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"生成 {len(results)} 条 → {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="eval/test_set_v3_gold.json")
    parser.add_argument("--index-dir", default="faiss_index")
    parser.add_argument("--output", default="eval/multiturn_test_set_v1.json")
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--candidates", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--model", default=os.getenv("AGENT_MODEL", "deepseek-chat"))
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
