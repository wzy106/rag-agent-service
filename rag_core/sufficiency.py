"""回答层充分性检查：工具返回了资料，但是否真的足以回答问题？

第二级门控（reranker 分数）只能拦住部分 near-domain 负样本；残余漏网时资料
“主题相关但缺少关键事实”。这里用 LLM-as-checker 在生成前再判一次：
- sufficient=false → 直接拒答
- 解析/调用失败 → fail-open（返回 True，不阻断主流程）
"""
from __future__ import annotations

import asyncio
import json

from rag_core.query_rewrite import content_to_text

SUFFICIENCY_SYSTEM_PROMPT = (
    "你是 RAG 资料充分性检查器。给定用户问题和检索到的资料，判断资料是否足以直接回答问题。\n"
    "判定标准：\n"
    "1. sufficient=true：资料中包含回答所需的关键事实（具体数字、版本、步骤、结论等），可以直接据此作答。\n"
    "2. sufficient=false：资料只是主题相关或字面相似，但缺少问题所需的具体信息；或资料讨论的是其它版本/对象；或资料相互矛盾。\n"
    "3. 不要依赖资料以外的知识；不确定时判 false。\n"
    '只输出一个 JSON 对象：{"sufficient": true 或 false, "reason": "一句话理由"}'
)


def build_sufficiency_messages(question: str, context: str) -> list[dict]:
    context = (context or "").strip()
    return [
        {"role": "system", "content": SUFFICIENCY_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"用户问题：\n{question}\n\n"
                f"检索资料：\n{context[:4000]}\n\n"
                "请判断资料是否足以回答该问题，只输出 JSON。"
            ),
        },
    ]


def _extract_json_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def parse_sufficiency_output(content, default: bool = True) -> bool:
    """解析 checker 输出；无法解析时返回 default（fail-open=True）。"""
    text = content_to_text(content).strip()
    if not text:
        return default
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
    obj_text = _extract_json_object(text)
    if obj_text is not None:
        try:
            obj = json.loads(obj_text)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            value = obj.get("sufficient")
            if isinstance(value, bool):
                return value
            if isinstance(value, str):
                lowered = value.strip().lower()
                if lowered in ("true", "yes", "是", "1"):
                    return True
                if lowered in ("false", "no", "否", "0"):
                    return False
            return default
    lowered = text.lower()
    if '"sufficient": false' in lowered or '"sufficient":false' in lowered:
        return False
    if '"sufficient": true' in lowered or '"sufficient":true' in lowered:
        return True
    return default


async def check_sufficiency(llm, question: str, context: str, timeout: float = 5.0) -> bool:
    """调用 LLM checker；异常/超时由调用方处理（middleware 会 fail-open）。"""
    messages = build_sufficiency_messages(question, context)
    resp = await asyncio.wait_for(llm.ainvoke(messages), timeout=timeout)
    return parse_sufficiency_output(getattr(resp, "content", resp), default=True)
