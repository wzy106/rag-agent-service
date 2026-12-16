"""从 MCP 检索工具输出中解析引用（[source#chunk_id]）。"""
from __future__ import annotations

import re

TOOL_REF_RE = re.compile(r"\[([^\]\n]+)#([0-9a-f]{16})\]")


def extract_tool_refs(tool_texts: list[str]) -> tuple[list[str], list[str]]:
    """返回 (chunk_ids, sources)，保持出现顺序并去重。"""
    ids: list[str] = []
    sources: list[str] = []
    seen: set[tuple[str, str]] = set()
    for text in tool_texts:
        for source, chunk_id in TOOL_REF_RE.findall(text or ""):
            key = (source, chunk_id)
            if key in seen:
                continue
            seen.add(key)
            sources.append(source)
            ids.append(chunk_id)
    return ids, sources


def extract_citations(tool_texts: list[str]) -> list[dict]:
    """返回结构化引用列表：[{"source", "chunk_id", "ref"}]。"""
    ids, sources = extract_tool_refs(tool_texts)
    return [
        {"source": source, "chunk_id": chunk_id, "ref": f"{source}#{chunk_id}"}
        for source, chunk_id in zip(sources, ids)
    ]


def extract_refs_from_answer(answer: str) -> list[dict]:
    """提取回答正文里出现的 [source#chunk_id] 引用标记（去重保序）。"""
    refs: list[dict] = []
    seen: set[str] = set()
    for source, chunk_id in TOOL_REF_RE.findall(answer or ""):
        ref = f"{source}#{chunk_id}"
        if ref in seen:
            continue
        seen.add(ref)
        refs.append({"source": source, "chunk_id": chunk_id, "ref": ref})
    return refs


def validate_citations(tool_texts: list[str], answer: str) -> tuple[list[dict], list[dict]]:
    """对照本轮检索结果校验回答引用：

    - 返回 (citations, invalid_citations)；
    - citations 每项带 `cited` 标记（回答正文是否引用该来源）；
    - invalid_citations 是回答里出现但不在本轮检索结果中的引用标记。
    """
    citations = extract_citations(tool_texts)
    answer_refs = extract_refs_from_answer(answer)
    answer_ref_set = {r["ref"] for r in answer_refs}
    retrieved_ref_set = {c["ref"] for c in citations}
    for item in citations:
        item["cited"] = item["ref"] in answer_ref_set
    invalid = [r for r in answer_refs if r["ref"] not in retrieved_ref_set]
    return citations, invalid
