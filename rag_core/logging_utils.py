"""结构化 JSON 日志（单行 JSON 写 stderr，便于日志系统采集）。"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone


def log_event(event: str, level: str = "info", **fields) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "event": event,
    }
    record.update(fields)
    print(
        json.dumps(record, ensure_ascii=False, default=str),
        file=sys.stderr,
        flush=True,
    )


def elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
