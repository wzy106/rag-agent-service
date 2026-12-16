"""多轮 query rewrite：把依赖上下文的追问改写成可独立检索的查询。

线上 Agent 路径与离线多轮评估共用同一份 prompt 和清洗逻辑，
保证「评估测的改写就是线上用的改写」。
"""
from __future__ import annotations

MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_CHARS = 400
MAX_QUERY_CHARS = 300

REWRITE_SYSTEM_PROMPT = (
    "你是检索查询改写器。你的任务是把用户的最新问题改写成不依赖对话上下文的独立检索查询。\n"
    "要求：\n"
    "1. 根据最近对话解析代词、省略和指代，补全必要的主题或对象。\n"
    "2. 保留原问题的意图和关键实体，不要回答问题，不要添加对话中没有的信息。\n"
    "3. 只输出改写后的查询文本，不要解释，不要加引号或任何前缀。"
)


def content_to_text(content) -> str:
    """把消息 content（str / content blocks 列表）归一化为纯文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _role_of(message) -> str | None:
    if isinstance(message, dict):
        role = message.get("role") or message.get("type")
    else:
        role = getattr(message, "type", None)
    return str(role).lower() if role else None


def _text_of(message) -> str:
    content = message.get("content", "") if isinstance(message, dict) else getattr(message, "content", "")
    return content_to_text(content).strip()


def format_history(
    messages,
    max_messages: int = MAX_HISTORY_MESSAGES,
    max_chars: int = MAX_HISTORY_CHARS,
) -> str:
    """提取最近对话的 human/ai 文本；跳过工具消息/系统消息/空内容。"""
    turns: list[str] = []
    for message in messages:
        role = _role_of(message)
        if role in ("human", "user"):
            label = "用户"
        elif role in ("ai", "assistant"):
            label = "助手"
        else:
            continue
        text = _text_of(message)
        if not text:
            continue
        if len(text) > max_chars:
            text = text[:max_chars] + "…"
        turns.append(f"{label}：{text}")
    if not turns:
        return ""
    return "\n".join(turns[-max_messages:])


def build_rewrite_messages(question: str, history_messages) -> list[dict] | None:
    """构造改写请求消息；没有历史或问题为空时返回 None（无需改写）。"""
    question = (question or "").strip()
    if not question:
        return None
    history = format_history(history_messages)
    if not history:
        return None
    user_prompt = (
        f"最近对话：\n{history}\n\n"
        f"用户最新问题：{question}\n\n"
        "独立检索查询："
    )
    return [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def clean_rewrite_output(content, fallback: str) -> str:
    """清洗模型输出；空/异常过长时回退原问题。"""
    text = content_to_text(content).strip()
    if not text:
        return fallback
    line = text.splitlines()[0].strip()
    for prefix in ("独立检索查询：", "独立检索查询:", "独立查询：", "查询：", "改写后的查询："):
        if line.startswith(prefix):
            line = line[len(prefix):].strip()
    line = line.strip().strip("\"'“”‘’`").strip()
    if not line or len(line) > MAX_QUERY_CHARS:
        return fallback
    return line
