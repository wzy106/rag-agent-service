"""把人工复核通过的反馈 bad case 合并进评估集（默认输出到新文件，不覆盖原测试集）。

流程：
1. `scripts/export_feedback_badcases.py` 导出 JSONL；
2. 人工复核后在记录里标注 `"status": "approved"` 并补充 `gold_chunk_ids`（可选 `gold_sources`）；
3. 运行本脚本合并进测试集（按 question 去重，并校验 gold chunk_id 属于当前 docs/ 索引）。

Usage:
    python scripts/merge_reviewed_feedback.py \
        --input eval/output/feedback_badcases.jsonl \
        --base eval/test_set_v3_gold.json \
        --output eval/test_set_v3_with_feedback.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag_core.feedback_export import reviewed_feedback_to_test_item
from rag_core.ingestion import load_documents, split_documents


def chunk_source_map(docs_dir: Path) -> dict[str, str]:
    chunks = split_documents(load_documents(docs_dir))
    return {
        chunk.metadata["chunk_id"]: chunk.metadata["source"]
        for chunk in chunks
        if chunk.metadata.get("chunk_id")
    }


def merge_items(
    base_items: list[dict],
    reviewed_records: list[dict],
    chunk_sources: dict[str, str],
) -> tuple[list[dict], dict]:
    seen_questions = {str(item.get("question", "")).strip() for item in base_items}
    merged = list(base_items)
    stats = {"reviewed_total": len(reviewed_records), "added": 0, "skipped_unapproved": 0,
             "skipped_invalid": 0, "skipped_duplicate": 0}
    for record in reviewed_records:
        if record.get("status") != "approved":
            stats["skipped_unapproved"] += 1
            continue
        item = reviewed_feedback_to_test_item(record, chunk_sources)
        if item is None:
            stats["skipped_invalid"] += 1
            continue
        if item["question"] in seen_questions:
            stats["skipped_duplicate"] += 1
            continue
        seen_questions.add(item["question"])
        merged.append(item)
        stats["added"] += 1
    return merged, stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="人工复核后的反馈 JSONL")
    parser.add_argument("--base", default="eval/test_set_v3_gold.json", help="原始测试集（--no-base 置空）")
    parser.add_argument("--output", default="eval/test_set_v3_with_feedback.json")
    parser.add_argument("--docs-dir", default="docs")
    args = parser.parse_args()

    reviewed = [
        json.loads(line)
        for line in Path(args.input).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    base_items = json.loads(Path(args.base).read_text(encoding="utf-8")) if args.base else []
    if not isinstance(base_items, list):
        raise SystemExit("--base 测试集必须是 JSON 数组")
    merged, stats = merge_items(base_items, reviewed, chunk_source_map(Path(args.docs_dir)))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats | {"total": len(merged), "output": str(out_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
