"""轻量线程安全指标注册表（Prometheus 文本格式导出，无第三方依赖）。"""
from __future__ import annotations

import threading

BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)


def _escape(value) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(labels: tuple[tuple[str, str], ...], extra: dict | None = None) -> str:
    items = list(labels)
    if extra:
        items.extend(extra.items())
    if not items:
        return ""
    inner = ",".join(f'{k}="{_escape(v)}"' for k, v in items)
    return "{" + inner + "}"


def _norm_labels(labels: dict) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((str(k), str(v)) for k, v in labels.items()))


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._histograms: dict[
            tuple[str, tuple[tuple[str, str], ...]], dict
        ] = {}

    def inc(self, name: str, amount: float = 1.0, **labels) -> None:
        key = (name, _norm_labels(labels))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + amount

    def observe(self, name: str, value: float, **labels) -> None:
        key = (name, _norm_labels(labels))
        with self._lock:
            hist = self._histograms.get(key)
            if hist is None:
                hist = {
                    "count": 0,
                    "sum": 0.0,
                    "buckets": [0] * (len(BUCKETS) + 1),
                }
                self._histograms[key] = hist
            value = float(value)
            hist["count"] += 1
            hist["sum"] += value
            for i, bound in enumerate(BUCKETS):
                if value <= bound:
                    hist["buckets"][i] += 1
                    break
            else:
                hist["buckets"][-1] += 1

    def render(self) -> str:
        with self._lock:
            counters = dict(self._counters)
            histograms = {k: {**v, "buckets": list(v["buckets"])} for k, v in self._histograms.items()}

        lines: list[str] = []
        counter_names = sorted({name for name, _ in counters})
        for name in counter_names:
            lines.append(f"# TYPE {name} counter")
            entries = sorted(
                ((labels, value) for (n, labels), value in counters.items() if n == name),
                key=lambda item: item[0],
            )
            for labels, value in entries:
                lines.append(f"{name}{_labels(labels)} {value:g}")

        hist_names = sorted({name for name, _ in histograms})
        for name in hist_names:
            lines.append(f"# TYPE {name} histogram")
            entries = sorted(
                ((labels, value) for (n, labels), value in histograms.items() if n == name),
                key=lambda item: item[0],
            )
            for labels, hist in entries:
                cumulative = 0
                for i, bound in enumerate(BUCKETS):
                    cumulative += hist["buckets"][i]
                    lines.append(
                        f"{name}_bucket{_labels(labels, {'le': str(bound)})} {cumulative}"
                    )
                cumulative += hist["buckets"][-1]
                lines.append(
                    f"{name}_bucket{_labels(labels, {'le': '+Inf'})} {cumulative}"
                )
                lines.append(f"{name}_sum{_labels(labels)} {hist['sum']:g}")
                lines.append(f"{name}_count{_labels(labels)} {hist['count']}")
        return "\n".join(lines) + ("\n" if lines else "")


METRICS = MetricsRegistry()
