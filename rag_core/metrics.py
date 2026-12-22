"""Prometheus 指标封装：支持单进程与多 worker（PROMETHEUS_MULTIPROC_DIR）聚合。

- 单进程：每个 MetricsRegistry 使用独立的 CollectorRegistry，render() 输出文本。
- 多进程：需在启动 Python 前设置 PROMETHEUS_MULTIPROC_DIR（prometheus_client 约定，
  uvicorn 多 worker 时各进程写到共享目录），/metrics 通过 MultiProcessCollector 聚合。
"""
from __future__ import annotations

import os
import threading

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest, multiprocess

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0)


class MetricsRegistry:
    def __init__(self) -> None:
        self._registry = CollectorRegistry()
        self._counters: dict[str, tuple[Counter, tuple[str, ...]]] = {}
        self._histograms: dict[str, tuple[Histogram, tuple[str, ...]]] = {}
        # prometheus_client 自身线程安全，但「查 dict → 首次创建 metric」不是原子的：
        # 两个线程同时首次注册同名指标会触发 CollectorRegistry 重复注册异常。
        self._lock = threading.RLock()

    @staticmethod
    def _label_names(labels: dict) -> tuple[str, ...]:
        return tuple(sorted(labels))

    def inc(self, name: str, amount: float = 1.0, **labels) -> None:
        label_names = self._label_names(labels)
        with self._lock:
            entry = self._counters.get(name)
            if entry is None:
                metric = Counter(name, f"Counter {name}", labelnames=label_names, registry=self._registry)
                self._counters[name] = (metric, label_names)
            else:
                metric, existing = entry
                if existing != label_names:
                    raise ValueError(f"metric {name} label names mismatch: {existing} vs {label_names}")
            child = metric.labels(**{k: str(v) for k, v in labels.items()}) if label_names else metric
            child.inc(amount)

    def observe(self, name: str, value: float, **labels) -> None:
        label_names = self._label_names(labels)
        with self._lock:
            entry = self._histograms.get(name)
            if entry is None:
                metric = Histogram(
                    name,
                    f"Histogram {name}",
                    labelnames=label_names,
                    buckets=BUCKETS,
                    registry=self._registry,
                )
                self._histograms[name] = (metric, label_names)
            else:
                metric, existing = entry
                if existing != label_names:
                    raise ValueError(f"metric {name} label names mismatch: {existing} vs {label_names}")
            child = metric.labels(**{k: str(v) for k, v in labels.items()}) if label_names else metric
            child.observe(float(value))

    @staticmethod
    def multiprocess_enabled() -> bool:
        return bool(
            os.environ.get("PROMETHEUS_MULTIPROC_DIR")
            or os.environ.get("prometheus_multiproc_dir")
        )

    def render(self) -> str:
        with self._lock:
            if self.multiprocess_enabled():
                # 各 worker 的 mmap 文件由 MultiProcessCollector 聚合；registry 内容不参与
                registry = CollectorRegistry()
                multiprocess.MultiProcessCollector(registry)
                return generate_latest(registry).decode("utf-8")
            return generate_latest(self._registry).decode("utf-8")


METRICS = MetricsRegistry()
