"""引用语义核验：判断回答里的 [source#chunk_id] 是否真的得到被引用资料支撑。

输入为 eval_agent.py 输出的 JSONL（需包含 question / context / answer）。
每条回答抽取引用的 ref，从 context 中取出对应 chunk，再用独立 LLM judge 判
"该来源是否支撑回答中该引用对应的陈述"（区别于 citations.py 只查存在性）。

Usage:
    python eval/verify_citations.py \
        --jsonl eval/output/agent_eval_v1.jsonl \
        --judge-model gpt-6-luna \
        --jsonl-out eval/output/agent_eval_v1_citations.jsonl \
        --summary eval/output/agent_eval_v1_citations_summary.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (_PROJECT_ROOT, _PROJECT_ROOT / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dotenv import load_dotenv

load_dotenv(_PROJECT_ROOT / ".env")

from rag_core.citations import extract_refs_from_answer  # noqa: E402
from rag_core.llm import (  # noqa: E402
    aux_extra_body,
    build_async_openai_client,
    resolve_llm_api_key,
)

_REF_HEADER_RE = re.compile(r"\[([^\]\n]+)#([0-9a-f]{16})\]\s*")

CITATION_SYSTEM_PROMPT = (
    "你是 RAG 引用核验器。给定用户问题、模型回答、以及回答中被引用的资料原文，"
    "判断每个引用来源是否真的支撑回答中该引用对应的陈述。\n"
    "判定标准：\n"
    "1. supported=true：被引用资料的原文包含该引用附近结论所需的事实依据。\n"
    "2. supported=false：来源不存在、内容不相关、与结论矛盾，或只沾边但不能支撑该结论。\n"
    "3. 只核验该引用标记对应的陈述（通常为该标记所在句子/句群）是否被该来源支撑；"
    "不要因为回答中其他引用对应的陈述未被该来源覆盖就判 false。\n"
    "4. 不要用资料以外的知识；不确定时判 false。\n"
    '只输出一个 JSON 对象：{"citations": [{"ref": "...", "supported": true/false, "reason": "一句话理由"}]}'
)


def split_context_chunks(context: str) -> dict[str, str]:
    """把 tool 返回文本按 [source#chunk_id] 头切成 {ref: 原文}。"""
    text = context or ""
    matches = list(_REF_HEADER_RE.finditer(text))
    chunks: dict[str, str] = {}
    for i, match in enumerate(matches):
        ref = f"{match.group(1)}#{match.group(2)}"
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if ref not in chunks:
            chunks[ref] = body
    return chunks


def resolve_placeholders(refs: list[str], chunks: dict[str, str]) -> list[str]:
    """把 `source#<chunk_id>` 占位引用按上下文中唯一 chunk_id 映射为真实 ref。"""
    by_chunk: dict[str, list[str]] = {}
    for ref in chunks:
        source, _, cid = ref.rpartition("#")
        by_chunk.setdefault(cid, []).append(ref)
    out: list[str] = []
    for ref in refs:
        source, _, cid = ref.rpartition("#")
        matched = by_chunk.get(cid, [])
        actual = matched[0] if source == "source" and len(matched) == 1 else ref
        if actual not in out:
            out.append(actual)
    return out


def _extract_json_value(text: str) -> Any:
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = text.find("{", idx)
        if start < 0:
            return None
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(obj, dict) and "citations" in obj:
            return obj
        idx = end


def parse_citation_verdict(
    content: str,
    refs: list[str],
    default_supported: bool | None = None,
) -> list[dict]:
    """解析核验输出；对缺失 ref 填 default。返回稳定顺序的 ref 条目。"""
    text = (content or "").strip()
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
    obj = _extract_json_value(text)
    found: dict[str, tuple[bool | None, str]] = {}
    found_by_chunk: dict[str, list[tuple[bool | None, str]]] = {}
    if isinstance(obj, dict):
        for item in obj.get("citations") or []:
            if not isinstance(item, dict):
                continue
            ref = str(item.get("ref", "")).strip().strip("[]").strip()
            value = item.get("supported")
            if isinstance(value, str):
                low = value.strip().lower()
                value = True if low in ("true", "yes", "是", "1") else (
                    False if low in ("false", "no", "否", "0") else None
                )
            if not isinstance(value, bool):
                value = None
            reason = str(item.get("reason", ""))[:300]
            found[ref] = (value, reason)
            cid = ref.rpartition("#")[2]
            if cid:
                found_by_chunk.setdefault(cid, []).append((value, reason))
    out = []
    for ref in refs:
        if ref in found:
            supported, reason = found[ref]
        else:
            # judge 可能回显回答里的占位 ref（source#chunk_id），按 chunk_id 对齐
            cid = ref.rpartition("#")[2]
            matched = found_by_chunk.get(cid, [])
            if len(matched) == 1:
                supported, reason = matched[0]
            else:
                supported, reason = default_supported, "judge 未返回该 ref 的结论"
        out.append({"ref": ref, "supported": supported, "reason": reason})
    return out


def build_citation_messages(question: str, answer: str, cited_chunks: dict[str, str]) -> list[dict]:
    refs_text = "\n\n".join(f"[{ref}]\n{text}" for ref, text in cited_chunks.items())
    return [
        {"role": "system", "content": CITATION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"问题：\n{question}\n\n"
                f"模型回答：\n{answer}\n\n"
                f"被引用的资料原文：\n{refs_text or '（无）'}\n\n"
                "请逐条判断并只输出 JSON。"
            ),
        },
    ]


async def _verify_row(
    client,
    model: str,
    row: dict,
    sem: asyncio.Semaphore,
    api_key: str | None,
) -> dict:
    answer = row.get("answer") or ""
    raw_refs = [r["ref"] for r in extract_refs_from_answer(answer)]
    context_chunks = split_context_chunks(row.get("context") or "")
    refs = resolve_placeholders(raw_refs, context_chunks)
    base = {
        "id": row.get("id"),
        "kind": row.get("kind"),
        "refs": refs,
        "raw_refs": raw_refs,
        "placeholder_refs_resolved": sum(
            1 for raw, fixed in zip(raw_refs, refs) if raw != fixed
        ) if len(raw_refs) == len(refs) else 0,
        "citations": [],
        "error": None,
    }
    if not refs:
        base["status"] = "no_citations"
        return base

    valid_refs = [ref for ref in refs if ref in context_chunks]
    invalid_refs = [ref for ref in refs if ref not in context_chunks]
    verdicts: list[dict] = [
        {"ref": ref, "supported": False, "reason": "引用不在本轮检索上下文中（invalid ref）"}
        for ref in invalid_refs
    ]
    if valid_refs:
        cited_chunks = {ref: context_chunks[ref][:1500] for ref in valid_refs}
        messages = build_citation_messages(
            row.get("question", ""), answer[:4000], cited_chunks
        )
        content = None
        last_err = None
        for attempt in range(3):
            try:
                async with sem:
                    resp = await client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=0,
                        max_tokens=1024,
                        extra_body=aux_extra_body(client),
                    )
                content = resp.choices[0].message.content or ""
                break
            except Exception as exc:  # noqa: BLE001
                msg = str(exc)
                if api_key:
                    msg = msg.replace(api_key, "<REDACTED>")
                last_err = f"{type(exc).__name__}: {msg[:500]}"
                if attempt < 2:
                    await asyncio.sleep(2**attempt)
        if content is None:
            base["status"] = "error"
            base["error"] = last_err
            base["citations"] = verdicts + [
                {"ref": ref, "supported": None, "reason": "核验调用失败"}
                for ref in valid_refs
            ]
            return base
        verdicts.extend(parse_citation_verdict(content, valid_refs))
    base["status"] = "checked"
    order = {ref: i for i, ref in enumerate(refs)}
    base["citations"] = sorted(verdicts, key=lambda item: order.get(item["ref"], 999))
    return base


def summarize_rows(rows: list[dict]) -> dict:
    total = len(rows)
    with_refs = sum(1 for r in rows if r.get("refs"))
    no_refs = total - with_refs
    supported = unsupported = unknown = 0
    errors = 0
    for row in rows:
        if row.get("status") == "error":
            errors += 1
        for item in row.get("citations") or []:
            value = item.get("supported")
            if value is True:
                supported += 1
            elif value is False:
                unsupported += 1
            else:
                unknown += 1
    decided = supported + unsupported
    return {
        "rows": total,
        "rows_with_citations": with_refs,
        "rows_without_citations": no_refs,
        "total_cited_refs": supported + unsupported + unknown,
        "supported": supported,
        "unsupported": unsupported,
        "unknown": unknown,
        "support_rate": (supported / decided) if decided else None,
        "row_errors": errors,
    }


async def run(args) -> int:
    source = Path(args.jsonl)
    rows = [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]
    api_key = resolve_llm_api_key()
    if not api_key:
        print("缺少 OPENCODE_API_KEY / DEEPSEEK_API_KEY", file=sys.stderr)
        return 1
    model = args.judge_model or os.getenv("JUDGE_MODEL") or "gpt-6-luna"
    client = build_async_openai_client(
        api_key=api_key, base_url=os.getenv("DEEPSEEK_BASE_URL")
    )
    sem = asyncio.Semaphore(max(1, args.concurrency))
    started = time.perf_counter()
    try:
        results = list(
            await asyncio.gather(*(_verify_row(client, model, row, sem, api_key) for row in rows))
        )
    finally:
        await client.close()

    out_jsonl = Path(args.jsonl_out)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    summary = summarize_rows(results)
    summary.update(
        {
            "source": str(source),
            "judge_model": model,
            "elapsed_seconds": round(time.perf_counter() - started, 1),
        }
    )
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", default="eval/output/agent_eval_v1.jsonl")
    parser.add_argument("--jsonl-out", default="eval/output/agent_eval_v1_citations.jsonl")
    parser.add_argument("--summary", default="eval/output/agent_eval_v1_citations_summary.json")
    parser.add_argument("--judge-model", default="")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
