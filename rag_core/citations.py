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
