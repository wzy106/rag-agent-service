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


def normalize_answer_refs(answer_refs: list[dict], citations: list[dict]) -> list[dict]:
    """把模型误写的占位引用 `[source#<chunk_id>]` 按唯一 chunk_id 映射回真实来源。

    仍只映射本轮检索结果里存在且唯一的 chunk_id；映射不到则原样保留，会被判为 invalid。
    """
    by_chunk: dict[str, list[str]] = {}
    for item in citations:
        by_chunk.setdefault(item["chunk_id"], []).append(item["ref"])
    out: list[dict] = []
    for item in answer_refs:
        matched = by_chunk.get(item["chunk_id"], [])
        if item.get("source") == "source" and len(matched) == 1:
            source = matched[0].rsplit("#", 1)[0]
            out.append({"source": source, "chunk_id": item["chunk_id"], "ref": matched[0]})
        else:
            out.append(item)
    return out


def validate_citations(tool_texts: list[str], answer: str) -> tuple[list[dict], list[dict]]:
    """对照本轮检索结果校验回答引用：

    - 返回 (citations, invalid_citations)；
    - citations 每项带 `cited` 标记（回答正文是否引用该来源）；
    - invalid_citations 是回答里出现但不在本轮检索结果中的引用标记；
    - 模型误写 `[source#<chunk_id>]` 时按唯一 chunk_id 归一到真实来源。
    """
    citations = extract_citations(tool_texts)
    answer_refs = normalize_answer_refs(extract_refs_from_answer(answer), citations)
    answer_ref_set = {r["ref"] for r in answer_refs}
    retrieved_ref_set = {c["ref"] for c in citations}
    for item in citations:
        item["cited"] = item["ref"] in answer_ref_set
    invalid = [r for r in answer_refs if r["ref"] not in retrieved_ref_set]
    return citations, invalid
