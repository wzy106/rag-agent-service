"""导出 /feedback 中的差评/好评记录为 bad case JSONL，供人工复核和评估集扩充。

Usage:
    python scripts/export_feedback_badcases.py \
        --rating down --limit 100 \
        --output eval/output/feedback_badcases.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(_PROJECT_ROOT / ".env")

import aiomysql

from rag_core.feedback_export import feedback_row_to_badcase


async def export(rating: str, limit: int, output: Path) -> int:
    pool = await aiomysql.create_pool(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", "root123"),
        db=os.getenv("MYSQL_DATABASE", "agent"),
        charset="utf8mb4",
        minsize=1,
        maxsize=2,
        connect_timeout=5,
        autocommit=True,
    )
    try:
        async with pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT id, owner, thread_id, question, answer, comment, created_at "
                    "FROM feedback WHERE rating = %s ORDER BY id DESC LIMIT %s",
                    (rating, limit),
                )
                rows = await cur.fetchall()
    finally:
        pool.close()
        await pool.wait_closed()

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for row in rows:
            record = feedback_row_to_badcase(row, rating=rating)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rating", choices=["up", "down"], default="down")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output", default="eval/output/feedback_badcases.jsonl")
    args = parser.parse_args()
    count = asyncio.run(export(args.rating, args.limit, Path(args.output)))
    print(f"导出 {count} 条 {args.rating} 反馈 → {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
