"""Reranker 延迟与质量基准：torch max_length/thread 配置 + 可选 ONNX 后端。

使用 rerank_experiment_v3.json 的候选集（20 条/query），按 torch 输出分数对比
top1/top5 一致性，用于判断是否值得切换后端/量化。

Usage:
    python eval/benchmark_rerank.py --sample 6 \
        --output eval/output/rerank_benchmark_v1.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(_PROJECT_ROOT / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from sentence_transformers import CrossEncoder


def load_samples(n: int):
    obj = pickle.load(open(_PROJECT_ROOT / "faiss_index" / "index.pkl", "rb"))
    docstore = obj[0] if isinstance(obj, tuple) else obj
    docs = {d.metadata["chunk_id"]: d.page_content for d in docstore._dict.values()}
    data = json.loads(
        (_PROJECT_ROOT / "eval/output/rerank_experiment_v3.json").read_text(encoding="utf-8")
    )["items"]
    pos = [x for x in data if x["kind"] == "answerable" and x["ranked"]]
    return [
        [(x["question"], docs.get(cid, "")) for cid in x["candidate_ids"]]
        for x in pos[:n]
    ]


def compare(base_scores, other_scores):
    top1 = top5 = 0
    diffs = []
    for a, b in zip(base_scores, other_scores):
        ha = sorted(range(len(a)), key=lambda i: float(a[i]), reverse=True)
        hb = sorted(range(len(b)), key=lambda i: float(b[i]), reverse=True)
        top1 += int(ha[0] == hb[0])
        top5 += len(set(ha[:5]) & set(hb[:5]))
        diffs.extend(abs(float(x) - float(y)) for x, y in zip(a, b))
    return {
        "top1_same": top1,
        "avg_top5_overlap": top5 / len(base_scores),
        "mean_abs_diff": sum(diffs) / len(diffs) if diffs else None,
        "max_abs_diff": max(diffs) if diffs else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=6)
    parser.add_argument("--output", default="eval/output/rerank_benchmark_v1.json")
    args = parser.parse_args()

    pairs_list = load_samples(args.sample)
    results = {"config": {"sample_queries": len(pairs_list), "candidates_per_query": 20},
               "torch": {}, "onnx": {}}

    base_scores = None
    base_time = None
    for threads, max_length in [(14, 512), (14, 384), (14, 256), (8, 512), (4, 512)]:
        torch.set_num_threads(threads)
        model = CrossEncoder(
            "BAAI/bge-reranker-base", max_length=max_length, backend="torch"
        )
        t0 = time.time()
        with torch.inference_mode():
            scores = [model.predict(pairs) for pairs in pairs_list]
        per_query = (time.time() - t0) / len(pairs_list)
        key = f"threads={threads},max_length={max_length}"
        entry = {"per_query_s": round(per_query, 3)}
        if base_scores is None:
            base_scores, base_time = scores, per_query
            entry["is_baseline"] = True
        else:
            entry.update(compare(base_scores, scores))
            entry["speedup"] = round(base_time / per_query, 2)
        results["torch"][key] = entry
        print(key, entry, flush=True)

    onnx_dir = _PROJECT_ROOT / "hf_cache/onnx/bge-reranker-base"
    if (onnx_dir / "model.onnx").exists():
        import onnxruntime as ort

        tokenizer = CrossEncoder(
            "BAAI/bge-reranker-base", max_length=512, backend="torch"
        ).tokenizer
        for name, path in [
            ("fp32", onnx_dir / "model.onnx"),
            ("int8", onnx_dir / "model.int8.onnx"),
        ]:
            if not path.exists():
                continue
            so = ort.SessionOptions()
            so.intra_op_num_threads = 14
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(path), sess_options=so, providers=["CPUExecutionProvider"]
            )
            t0 = time.time()
            scores = []
            for pairs in pairs_list:
                enc = tokenizer(
                    [q for q, _ in pairs],
                    [d for _, d in pairs],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="np",
                )
                logits = sess.run(
                    ["logits"],
                    {
                        "input_ids": enc["input_ids"],
                        "attention_mask": enc["attention_mask"].astype(np.int64),
                    },
                )[0]
                scores.append(1 / (1 + np.exp(-logits.reshape(-1))))
            per_query = (time.time() - t0) / len(pairs_list)
            entry = {"per_query_s": round(per_query, 3), "speedup": round(base_time / per_query, 2)}
            entry.update(compare(base_scores, scores))
            results["onnx"][name] = entry
            print("onnx", name, entry, flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
