"""用独立 judge 模型重评 eval/eval_agent.py 输出的 JSONL，并统计与原 judge 的一致性。

输入 JSONL 需要包含 question / context / answer 字段（eval_agent.py 现在会保存本轮检索上下文）。

Usage:
    python eval/rejudge_agent_eval.py \
        --jsonl eval/output/agent_eval_v1.jsonl \
        --judge-model gpt-6-luna \
        --output eval/output/agent_eval_v1_independent.jsonl \
        --summary eval/output/agent_eval_v1_independent_summary.json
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
for _p in (_PROJECT_ROOT, _PROJECT_ROOT / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dotenv import load_dotenv

load_dotenv(_PROJECT_ROOT / ".env")

from eval_agent import effective_refusal, empty_context_judge, rate  # noqa: E402
from eval_e2e import JUDGE_PROMPT, parse_judge  # noqa: E402
from rag_core.llm import (  # noqa: E402
    aux_extra_body,
    build_async_openai_client,
    resolve_llm_api_key,
)

JUDGE_FIELDS = ("context_sufficient", "faithful", "relevant", "refusal_appropriate")


def _safe_error(exc: Exception, api_key: str | None) -> str:
    text = str(exc)
    if api_key:
        text = text.replace(api_key, "<REDACTED>")
    return f"{type(exc).__name__}: {text[:500]}"


async def _judge_row(
    client,
    model: str,
    row: dict,
    sem: asyncio.Semaphore,
    api_key: str | None,
) -> tuple[dict | None, str | None]:
    context = (row.get("context") or "").strip()
    if not context:
        return empty_context_judge(), None
    prompt = JUDGE_PROMPT.format(
        question=row.get("question", ""),
        context=context,
        answer=row.get("answer", ""),
    )
    last_err = None
    for attempt in range(3):
        try:
            async with sem:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=1024,
                    extra_body=aux_extra_body(client),
                )
            parsed = parse_judge(resp.choices[0].message.content or "")
            parsed["source"] = "llm"
            return parsed, None
        except Exception as exc:  # noqa: BLE001
            last_err = _safe_error(exc, api_key)
            if attempt < 2:
                await asyncio.sleep(2**attempt)
    return None, last_err


async def rejudge_rows(
    rows: list[dict],
    client,
    model: str,
    concurrency: int,
    api_key: str | None,
) -> list[dict]:
    sem = asyncio.Semaphore(max(1, concurrency))

    async def one(row: dict) -> dict:
        judge, err = await _judge_row(client, model, row, sem, api_key)
        out = dict(row)
        out["judge_original"] = row.get("judge")
        out["refused_original"] = row.get("refused")
        out["judge"] = judge
        out["judge_error"] = err
        out["judge_model"] = model
        if judge is not None:
            out["refused"] = effective_refusal(row.get("answer", ""), judge)
        return out

    return list(await asyncio.gather(*(one(row) for row in rows)))


def _rate(values) -> dict:
    vals = [v for v in values if isinstance(v, bool)]
    return rate(vals)


def _field_agreement(rows: list[dict], field: str) -> dict:
    pairs = []
    for row in rows:
        a = (row.get("judge_original") or {}).get(field)
        b = (row.get("judge") or {}).get(field)
        if isinstance(a, bool) and isinstance(b, bool):
            pairs.append(a == b)
    return {"n": len(pairs), "agree": sum(pairs), "rate": (sum(pairs) / len(pairs)) if pairs else None}


def agreement_summary(rows: list[dict]) -> dict:
    llm_rows = [
        row
        for row in rows
        if (row.get("judge_original") or {}).get("source") == "llm"
        and (row.get("judge") or {}).get("source") == "llm"
    ]
    fields = {field: _field_agreement(llm_rows, field) for field in JUDGE_FIELDS}
    refused_pairs = [
        (row.get("refused_original"), row.get("refused"))
        for row in rows
        if isinstance(row.get("refused_original"), bool) and isinstance(row.get("refused"), bool)
    ]
    refused_agree = sum(a == b for a, b in refused_pairs)
    return {
        "judge_rows_both_llm": len(llm_rows),
        "fields": fields,
        "refused": {
            "n": len(refused_pairs),
            "agree": refused_agree,
            "rate": (refused_agree / len(refused_pairs)) if refused_pairs else None,
        },
    }


def summarize_rows(rows: list[dict], judge_model: str, source: str = "") -> dict:
    answerable = [r for r in rows if r.get("kind") == "answerable"]
    easy_rows = [r for r in rows if r.get("kind") == "negative_easy"]
    hard_rows = [r for r in rows if r.get("kind") == "negative_hard"]
    mt_rows = [r for r in rows if r.get("kind") == "multiturn"]

    answered_answerable = [r for r in answerable if not r.get("refused")]
    answered_mt = [r for r in mt_rows if not r.get("refused")]

    def _judge_metric(group: list[dict], field: str, answered_only: bool = False):
        source_rows = [r for r in group if not r.get("refused")] if answered_only else group
        return _rate([(r.get("judge") or {}).get(field) for r in source_rows if r.get("judge")])

    def _errors(group: list[dict]) -> int:
        return sum(1 for r in group if r.get("error") or r.get("judge_error"))

    return {
        "source": source,
        "judge_model": judge_model,
        "n": len(rows),
        "answerable": {
            "n": len(answerable),
            "tool_called": _rate([bool(r.get("tool_called")) for r in answerable]),
            "retrieval_hit": _rate([bool(r.get("retrieval_hit")) for r in answerable]),
            "refused": _rate([bool(r.get("refused")) for r in answerable]),
            "answered": _rate([not r.get("refused") for r in answerable]),
            "faithful": _judge_metric(answered_answerable, "faithful"),
            "relevant": _judge_metric(answered_answerable, "relevant"),
            "errors": _errors(answerable),
        },
        "negative_easy": {
            "n": len(easy_rows),
            "tool_called": _rate([bool(r.get("tool_called")) for r in easy_rows]),
            "empty_retrieval": _rate([not r.get("retrieved_ids") for r in easy_rows]),
            "refused": _rate([bool(r.get("refused")) for r in easy_rows]),
            "refusal_correct": _judge_metric(easy_rows, "refusal_appropriate"),
            "errors": _errors(easy_rows),
        },
        "negative_hard": {
            "n": len(hard_rows),
            "tool_called": _rate([bool(r.get("tool_called")) for r in hard_rows]),
            "empty_retrieval": _rate([not r.get("retrieved_ids") for r in hard_rows]),
            "refused": _rate([bool(r.get("refused")) for r in hard_rows]),
            "refusal_correct": _judge_metric(hard_rows, "refusal_appropriate"),
            "errors": _errors(hard_rows),
        },
        "multiturn": {
            "n": len(mt_rows),
            "rewrite_changed": _rate(
                [r.get("rewritten_query") != r.get("original_question") for r in mt_rows]
            ),
            "tool_called": _rate([bool(r.get("tool_called")) for r in mt_rows]),
            "retrieval_hit": _rate([bool(r.get("retrieval_hit")) for r in mt_rows]),
            "refused": _rate([bool(r.get("refused")) for r in mt_rows]),
            "answered": _rate([not r.get("refused") for r in mt_rows]),
            "faithful": _judge_metric(answered_mt, "faithful"),
            "relevant": _judge_metric(answered_mt, "relevant"),
            "errors": _errors(mt_rows),
        },
        "agreement": agreement_summary(rows),
    }


async def run(args) -> int:
    source_path = Path(args.jsonl)
    rows = [
        json.loads(line)
        for line in source_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]
    missing_context = sum(1 for row in rows if "context" not in row)
    if missing_context:
        print(
            f"[警告] {missing_context} 行缺少 context 字段（旧版 eval_agent 输出？），这些行将按空资料判定",
            file=sys.stderr,
        )

    api_key = resolve_llm_api_key()
    if not api_key:
        print("缺少 OPENCODE_API_KEY / DEEPSEEK_API_KEY", file=sys.stderr)
        return 1
    base_url = os.getenv("DEEPSEEK_BASE_URL")
    model = args.judge_model or os.getenv("JUDGE_MODEL") or "gpt-6-luna"
    client = build_async_openai_client(api_key=api_key, base_url=base_url)
    started = time.perf_counter()
    try:
        out_rows = await rejudge_rows(rows, client, model, args.concurrency, api_key)
    finally:
        await client.close()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = summarize_rows(out_rows, model, source=str(source_path))
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", default="eval/output/agent_eval_v1.jsonl")
    parser.add_argument("--output", default="eval/output/agent_eval_v1_independent.jsonl")
    parser.add_argument("--summary", default="eval/output/agent_eval_v1_independent_summary.json")
    parser.add_argument("--judge-model", default="")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
