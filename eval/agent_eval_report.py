"""生成 Agent 评估汇总报告：基线 + 多 seed + 消融 + 多 judge 一致性 + 引用语义核验。

Usage:
    python eval/agent_eval_report.py \
        --baseline eval/output/agent_eval_v2_summary.json \
        --seed seed42=eval/output/agent_eval_v2_summary.json \
        --seed seed7=eval/output/agent_eval_v2_seed7_summary.json \
        --seed seed13=eval/output/agent_eval_v2_seed13_summary.json \
        --ablation sufficiency=eval/output/agent_eval_v2_sufficiency_summary.json \
        --ablation no_rewrite=eval/output/agent_eval_v2_norewrite_summary.json \
        --citation-summary eval/output/agent_eval_v2_citations_summary.json \
        --judge gpt-6-luna=eval/output/agent_eval_v2.jsonl \
        --judge deepseek-v4.1-flash=eval/output/agent_eval_v2_self_judge.jsonl \
        --judge claude-haiku-5-5=eval/output/agent_eval_v2_claude_judge.jsonl \
        --output eval/output/agent_eval_v2_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

FIELDS = ("context_sufficient", "faithful", "relevant", "refusal_appropriate")


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_rows(path: str | Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def extract_run(summary: dict) -> dict:
    """提取单个运行的可比指标（保留 summary 中的各项数值与置信区间）。"""
    keys = ("answerable", "negative_easy", "negative_hard", "multiturn")
    return {
        "config": summary.get("config", {}),
        "metrics": {section: summary.get(section, {}) for section in keys},
        "latency_ms": summary.get("latency_ms", {}),
    }


def _judge_map(rows: list[dict]) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    for row in rows:
        judge = row.get("judge") or {}
        out[(row.get("kind", ""), row.get("id", ""))] = judge
    return out


def pairwise_agreement(model_rows: dict[str, list[dict]]) -> dict:
    """对每个模型对的 judge 字段做一致率统计（只比较两边都是 bool 的样本）。"""
    maps = {name: _judge_map(rows) for name, rows in model_rows.items()}
    names = list(model_rows)
    pairs: dict[str, dict] = {}
    for i, name_a in enumerate(names):
        for name_b in names[i + 1:]:
            keys = sorted(set(maps[name_a]) & set(maps[name_b]))
            fields = {}
            for field in FIELDS:
                total = agree = 0
                for key in keys:
                    va = maps[name_a][key].get(field)
                    vb = maps[name_b][key].get(field)
                    if isinstance(va, bool) and isinstance(vb, bool):
                        total += 1
                        agree += int(va == vb)
                fields[field] = {
                    "n": total,
                    "agree": agree,
                    "rate": (agree / total) if total else None,
                }
            pairs[f"{name_a} vs {name_b}"] = fields
    return pairs


def parse_named(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"参数应为 name=path：{item!r}")
        name, path = item.split("=", 1)
        out[name.strip()] = path.strip()
    return out


def build_report(args) -> dict:
    baseline = load_json(args.baseline)
    seeds = parse_named(args.seed)
    ablations = parse_named(args.ablation)
    judges = parse_named(args.judge)
    report = {
        "baseline": {"path": args.baseline, **extract_run(baseline)},
        "seeds": {
            name: {"path": path, **extract_run(load_json(path))}
            for name, path in seeds.items()
        },
        "ablations": {
            name: {"path": path, **extract_run(load_json(path))}
            for name, path in ablations.items()
        },
        "citation_semantic": (
            load_json(args.citation_summary) if args.citation_summary else None
        ),
        "judge_agreement": (
            pairwise_agreement({name: load_rows(path) for name, path in judges.items()})
            if judges
            else None
        ),
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--seed", action="append", default=[], help="name=summary.json")
    parser.add_argument("--ablation", action="append", default=[], help="name=summary.json")
    parser.add_argument("--citation-summary", default="")
    parser.add_argument("--judge", action="append", default=[], help="name=jsonl")
    parser.add_argument("--output", default="eval/output/agent_eval_v2_report.json")
    args = parser.parse_args()
    report = build_report(args)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"report: {out}")
    print("seeds:", list(report["seeds"]))
    print("ablations:", list(report["ablations"]))
    if report["judge_agreement"]:
        print("judge pairs:", list(report["judge_agreement"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
