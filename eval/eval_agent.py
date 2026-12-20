"""Agent 全链路评估：真实 MCP + Agent + middleware + 多轮 rewrite + 回答层 judge。

覆盖三条路径：
1. 单轮正样本（answerable）：是否调工具、检索是否命中、回答忠实/相关；
2. 单轮负样本（easy/hard negatives）：空检索/门控/middleware/回答层拒答是否正确；
3. 多轮样本（multiturn_test_set_v1）：预置 history，走 resolve_query 改写后再进 Agent。

依赖真实 DeepSeek API（改写/主模型/judge），CI 不跑。
Usage:
    python eval/eval_agent.py \
        --positives 20 --negatives-easy 10 --negatives-hard 20 --multiturn 10 \
        --seed 42 --jsonl eval/output/agent_eval_v1.jsonl \
        --summary eval/output/agent_eval_v1_summary.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from datetime import timedelta
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from dotenv import load_dotenv

load_dotenv(_PROJECT_ROOT / ".env")

from openai import AsyncOpenAI

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver

from rag_api.api_agent import (
    AGENT_MAX_TOOL_ROUNDS,
    AGENT_MODEL,
    ENABLE_QUERY_REWRITE,
    ENABLE_SUFFICIENCY_CHECK,
    MAX_TOKENS,
    OPENCODE_REASONING_EFFORT,
    RECURSION_LIMIT,
    REFUSAL_TEXT,
    SUFFICIENCY_MODEL,
    SUFFICIENCY_TIMEOUT,
    SYSTEM_PROMPT,
    AnswerabilityMiddleware,
    ToolRoundGuardMiddleware,
    McpSessionManager,
    resolve_query,
)
from rag_core.citations import extract_tool_refs
from rag_core.llm import (
    aux_extra_body,
    build_async_openai_client,
    build_chat_model,
    resolve_llm_api_key,
)
from rag_core.eval_metrics import recall_any, wilson_ci
from rag_core.query_rewrite import content_to_text
from rag_core.search import FINAL_K, MIN_RERANK_SCORE, RECALL_K
from rag_core.sufficiency import check_sufficiency
from eval_e2e import JUDGE_PROMPT, parse_judge


def extract_final_answer(messages) -> str:
    """取最后一条 human 之后最后一条非空 AI 文本。"""
    for msg in reversed(messages):
        msg_type = getattr(msg, "type", None)
        if msg_type == "human":
            break
        if msg_type == "ai":
            text = content_to_text(getattr(msg, "content", "")).strip()
            if text:
                return text
    return ""


def extract_latest_turn_tools(messages) -> list[str]:
    last_human = -1
    for i in range(len(messages) - 1, -1, -1):
        if getattr(messages[i], "type", None) == "human":
            last_human = i
            break
    if last_human < 0:
        return []
    return [
        content_to_text(getattr(msg, "content", ""))
        for msg in messages[last_human + 1:]
        if getattr(msg, "type", None) == "tool"
    ]


def effective_refusal(answer: str, judge: dict | None) -> bool:
    if REFUSAL_TEXT in (answer or ""):
        return True
    if not judge:
        return False
    return judge.get("context_sufficient") is False and judge.get("refusal_appropriate") is True


def rate(values: list[bool]) -> dict:
    vals = [bool(v) for v in values]
    n = len(vals)
    hits = sum(1 for v in vals if v)
    lo, hi = wilson_ci(hits, n) if n else (0.0, 0.0)
    return {
        "hits": hits,
        "n": n,
        "value": hits / n if n else None,
        "wilson_low": lo,
        "wilson_high": hi,
    }


def _rate_or_none(values) -> dict:
    vals = [v for v in values if v is not None]
    return rate(vals)


async def call_judge(
    client: AsyncOpenAI,
    model: str,
    question: str,
    context: str,
    answer: str,
) -> dict:
    prompt = JUDGE_PROMPT.format(question=question, context=context, answer=answer)
    resp = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=1024,
        extra_body=aux_extra_body(client),
    )
    parsed = parse_judge(resp.choices[0].message.content or "")
    parsed["source"] = "llm"
    return parsed


def empty_context_judge() -> dict:
    return {
        "context_sufficient": False,
        "faithful": None,
        "relevant": None,
        "refusal_appropriate": True,
        "unsupported_claims": [],
        "reason": "retrieval returned empty/refused",
        "source": "rule",
    }


def load_questions(paths: list[str]) -> list[str]:
    out: list[str] = []
    for path_str in paths:
        data = json.loads(Path(path_str).read_text(encoding="utf-8"))
        questions = data if isinstance(data, list) else data["questions"]
        out.extend(q if isinstance(q, str) else q["question"] for q in questions)
    return out


async def run_agent(
    agent,
    message: str,
    config: dict,
) -> tuple[list, float, str | None]:
    t0 = time.time()
    try:
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": message}]},
            config=config,
        )
        return result["messages"], (time.time() - t0) * 1000, None
    except Exception as exc:  # noqa: BLE001
        return [], (time.time() - t0) * 1000, f"{type(exc).__name__}: {exc}"


async def run_eval(args) -> int:
    api_key = resolve_llm_api_key()
    if not api_key:
        print("缺少 OPENCODE_API_KEY / DEEPSEEK_API_KEY", file=sys.stderr)
        return 1
    base_url = os.getenv("DEEPSEEK_BASE_URL")

    model_name = args.model or AGENT_MODEL
    rewrite_model = None if args.no_rewrite or not ENABLE_QUERY_REWRITE else build_chat_model(
        os.getenv("QUERY_REWRITE_MODEL", model_name),
        api_key,
        base_url,
        256,
        reasoning_effort="none",
    )
    sufficiency_checker = None
    use_sufficiency = (args.sufficiency or ENABLE_SUFFICIENCY_CHECK) and not args.no_sufficiency
    if use_sufficiency:
        suff_llm = build_chat_model(
            SUFFICIENCY_MODEL,
            api_key,
            base_url,
            128,
            reasoning_effort="none",
        )

        async def _sufficiency(question: str, context: str) -> bool:
            return await check_sufficiency(
                suff_llm, question, context, timeout=SUFFICIENCY_TIMEOUT
            )

        sufficiency_checker = _sufficiency

    judge_client = build_async_openai_client(
        api_key=os.getenv("JUDGE_API_KEY") or api_key,
        base_url=os.getenv("JUDGE_BASE_URL") or base_url,
    )
    judge_model = os.getenv("JUDGE_MODEL") or model_name

    print("连接 MCP Server 并加载工具/模型...")
    mcp = McpSessionManager(
        MultiServerMCPClient(
            {
                "rag": {
                    "command": sys.executable or "python",
                    "args": [str(_PROJECT_ROOT / "mcp_test" / "mcp_rag_server.py")],
                    "transport": "stdio",
                    "session_kwargs": {
                        "read_timeout_seconds": timedelta(seconds=60)
                    },
                }
            }
        )
    )
    await mcp.start()
    try:
        tools = mcp.as_langchain_tools()
        model = build_chat_model(
            model_name,
            api_key,
            base_url,
            MAX_TOKENS,
            reasoning_effort=OPENCODE_REASONING_EFFORT or None,
        )
        agent = create_agent(
            model,
            tools=tools,
            middleware=[
                AnswerabilityMiddleware(sufficiency_check=sufficiency_checker),
                ToolRoundGuardMiddleware(AGENT_MAX_TOOL_ROUNDS),
            ],
            checkpointer=InMemorySaver(),
            system_prompt=SYSTEM_PROMPT,
        )

        rng = random.Random(args.seed)
        gold_data = json.loads(
            Path("eval/test_set_v3_gold.json").read_text(encoding="utf-8")
        )
        positives = rng.sample(gold_data, min(args.positives, len(gold_data)))
        easy_all = load_questions(["eval/negatives.json"])
        hard_all = load_questions(["eval/negatives_hard.json"])
        easy = rng.sample(easy_all, min(args.negatives_easy, len(easy_all)))
        hard = rng.sample(hard_all, min(args.negatives_hard, len(hard_all)))
        multiturn_all = json.loads(
            Path("eval/multiturn_test_set_v1.json").read_text(encoding="utf-8")
        )
        multiturn = rng.sample(multiturn_all, min(args.multiturn, len(multiturn_all)))

        rows: list[dict] = []

        async def evaluate_turn(
            kind: str,
            idx: int,
            question: str,
            item_id: str,
            gold_chunks: list[str] | None = None,
            gold_sources: list[str] | None = None,
            config: dict | None = None,
            rewritten_query: str | None = None,
            rewrite_error: str | None = None,
        ) -> dict:
            config = config or {
                "configurable": {"thread_id": f"eval-{kind}-{idx}"},
                "recursion_limit": RECURSION_LIMIT,
            }
            messages, elapsed_ms, error = await run_agent(agent, question, config)
            tool_texts = extract_latest_turn_tools(messages)
            tool_called = bool(tool_texts)
            retrieved_ids, retrieved_sources = extract_tool_refs(tool_texts)
            answer = extract_final_answer(messages)
            context = "\n\n".join(tool_texts)
            judge = None
            judge_error = None
            if not context.strip():
                judge = empty_context_judge()
            else:
                try:
                    judge = await call_judge(
                        judge_client, judge_model, question, context, answer
                    )
                except Exception as exc:  # noqa: BLE001
                    judge_error = f"{type(exc).__name__}: {exc}"
            refused = effective_refusal(answer, judge)
            retrieval_hit = None
            if gold_chunks:
                retrieval_hit = bool(recall_any(retrieved_ids, gold_chunks))
            elif gold_sources:
                retrieval_hit = bool(recall_any(retrieved_sources, gold_sources))
            return {
                "kind": kind,
                "id": item_id,
                "question": question,
                "rewritten_query": rewritten_query,
                "rewrite_error": rewrite_error,
                "answer": answer,
                "context": context,
                "refused": refused,
                "tool_called": tool_called,
                "retrieved_ids": retrieved_ids,
                "retrieved_sources": retrieved_sources,
                "retrieval_hit": retrieval_hit,
                "judge": judge,
                "judge_error": judge_error,
                "error": error,
                "elapsed_ms": elapsed_ms,
            }

        print(f"单轮正样本 {len(positives)}...")
        for i, item in enumerate(positives, 1):
            row = await evaluate_turn(
                "answerable",
                i,
                item["question"],
                f"pos-{i}",
                gold_chunks=item.get("gold_chunk_ids") or [],
                gold_sources=item.get("gold_sources") or item.get("expected_sources") or [],
            )
            rows.append(row)
            if i % 5 == 0:
                print(f"  {i}/{len(positives)}", flush=True)

        print(f"单轮 easy 负样本 {len(easy)}...")
        for i, question in enumerate(easy, 1):
            row = await evaluate_turn("negative_easy", i, question, f"easy-{i}")
            rows.append(row)

        print(f"单轮 hard 负样本 {len(hard)}...")
        for i, question in enumerate(hard, 1):
            row = await evaluate_turn("negative_hard", i, question, f"hard-{i}")
            rows.append(row)

        print(f"多轮样本 {len(multiturn)}...")
        for i, item in enumerate(multiturn, 1):
            config = {
                "configurable": {"thread_id": f"eval-multiturn-{i}"},
                "recursion_limit": RECURSION_LIMIT,
            }
            history_messages = [
                HumanMessage(content=m["content"])
                if m["role"] == "user"
                else AIMessage(content=m["content"])
                for m in item.get("history", [])
            ]
            if history_messages:
                await agent.aupdate_state(config, {"messages": history_messages})
            rewrite_error = None
            rewritten_query = item["question"]
            if rewrite_model is not None:
                try:
                    rewritten_query = await resolve_query(
                        agent, rewrite_model, config, item["question"]
                    )
                except Exception as exc:  # noqa: BLE001
                    rewrite_error = f"{type(exc).__name__}: {exc}"
            row = await evaluate_turn(
                "multiturn",
                i,
                rewritten_query,
                item.get("id") or f"mt-{i}",
                gold_chunks=item.get("gold_chunk_ids") or [],
                gold_sources=item.get("gold_sources") or item.get("expected_sources") or [],
                config=config,
                rewritten_query=rewritten_query,
                rewrite_error=rewrite_error,
            )
            row["original_question"] = item["question"]
            row["resolved_query"] = item.get("resolved_query")
            rows.append(row)

        # ---------- 汇总 ----------
        answerable = [r for r in rows if r["kind"] == "answerable"]
        easy_rows = [r for r in rows if r["kind"] == "negative_easy"]
        hard_rows = [r for r in rows if r["kind"] == "negative_hard"]
        mt_rows = [r for r in rows if r["kind"] == "multiturn"]
        answered_answerable = [r for r in answerable if not r["refused"]]
        answered_mt = [r for r in mt_rows if not r["refused"]]

        def neg_summary(group: list[dict]) -> dict:
            return {
                "n": len(group),
                "tool_called": rate([r["tool_called"] for r in group]),
                "empty_retrieval": rate([not r["retrieved_ids"] for r in group]),
                "refused": rate([r["refused"] for r in group]),
                "refusal_correct": _rate_or_none(
                    [r["judge"].get("refusal_appropriate") for r in group if r["judge"]]
                ),
                "errors": sum(1 for r in group if r["error"] or r["judge_error"]),
            }

        summary = {
            "config": {
                "model": model_name,
                "judge_model": judge_model,
                "sufficiency_check": sufficiency_checker is not None,
                "query_rewrite": rewrite_model is not None,
                "seed": args.seed,
                "recall_k": RECALL_K,
                "final_k": FINAL_K,
                "min_rerank_score": MIN_RERANK_SCORE,
                "positives": len(answerable),
                "negatives_easy": len(easy_rows),
                "negatives_hard": len(hard_rows),
                "multiturn": len(mt_rows),
            },
            "answerable": {
                "n": len(answerable),
                "tool_called": rate([r["tool_called"] for r in answerable]),
                "retrieval_hit": rate([bool(r["retrieval_hit"]) for r in answerable]),
                "refused": rate([r["refused"] for r in answerable]),
                "answered": rate([not r["refused"] for r in answerable]),
                "faithful": _rate_or_none(
                    [r["judge"].get("faithful") for r in answered_answerable if r["judge"]]
                ),
                "relevant": _rate_or_none(
                    [r["judge"].get("relevant") for r in answered_answerable if r["judge"]]
                ),
                "errors": sum(1 for r in answerable if r["error"] or r["judge_error"]),
            },
            "negative_easy": neg_summary(easy_rows),
            "negative_hard": neg_summary(hard_rows),
            "multiturn": {
                "n": len(mt_rows),
                "rewrite_changed": rate(
                    [r["rewritten_query"] != r.get("original_question") for r in mt_rows]
                ),
                "tool_called": rate([r["tool_called"] for r in mt_rows]),
                "retrieval_hit": rate([bool(r["retrieval_hit"]) for r in mt_rows]),
                "refused": rate([r["refused"] for r in mt_rows]),
                "answered": rate([not r["refused"] for r in mt_rows]),
                "relevant": _rate_or_none(
                    [r["judge"].get("relevant") for r in answered_mt if r["judge"]]
                ),
                "faithful": _rate_or_none(
                    [r["judge"].get("faithful") for r in answered_mt if r["judge"]]
                ),
                "errors": sum(1 for r in mt_rows if r["error"] or r["judge_error"]),
            },
            "latency_ms": {
                "mean": sum(r["elapsed_ms"] for r in rows) / len(rows) if rows else None,
                "max": max((r["elapsed_ms"] for r in rows), default=None),
            },
        }

        jsonl_path = Path(args.jsonl)
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary_path = Path(args.summary)
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        print("\n" + "=" * 70)
        print("Agent 全链路评估")
        print("=" * 70)
        for section in ["answerable", "negative_easy", "negative_hard", "multiturn"]:
            s = summary[section]
            print(f"\n[{section}] n={s['n']}")
            for key in ("tool_called", "retrieval_hit", "refused", "refusal_correct", "answered", "faithful", "relevant"):
                if key in s:
                    m = s[key]
                    if m["value"] is None:
                        print(f"  {key}: n/a")
                    else:
                        print(
                            f"  {key}: {m['value']:.1%} ({m['hits']}/{m['n']}) "
                            f"CI {m['wilson_low']:.1%}~{m['wilson_high']:.1%}"
                        )
        print(f"\njsonl: {jsonl_path}")
        print(f"summary: {summary_path}")
        return 0
    finally:
        await mcp.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--positives", type=int, default=20)
    parser.add_argument("--negatives-easy", type=int, default=10)
    parser.add_argument("--negatives-hard", type=int, default=20)
    parser.add_argument("--multiturn", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="")
    parser.add_argument(
        "--sufficiency",
        action="store_true",
        help="启用回答层充分性检查（默认关闭；也可设 ENABLE_SUFFICIENCY_CHECK=1）",
    )
    parser.add_argument("--no-sufficiency", action="store_true")
    parser.add_argument("--no-rewrite", action="store_true")
    parser.add_argument("--jsonl", default="eval/output/agent_eval_v1.jsonl")
    parser.add_argument("--summary", default="eval/output/agent_eval_v1_summary.json")
    args = parser.parse_args()
    return asyncio.run(run_eval(args))


if __name__ == "__main__":
    raise SystemExit(main())
