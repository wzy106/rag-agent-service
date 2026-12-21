"""LangGraph checkpointer 后端选择（SQLite / Postgres）与过期 checkpoint 清理。

- sqlite：本地开发默认，单进程（AsyncSqliteSaver）；
- postgres：多 worker/多副本生产使用（AsyncPostgresSaver + POSTGRES_DSN）；
- 清理：LangGraph 的 checkpoint_id 是时间有序的 UUIDv6，按 thread 取 MAX(checkpoint_id)
  与「当前时间 - TTL」生成的 UUIDv6 下界比较，调用 checkpointer.adelete_thread 删除
  checkpoints / writes(/blobs) 全部记录（幂等，可重复执行）。
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

# UUIDv6 时间戳纪元：1582-10-15T00:00:00Z 到 1970-01-01T00:00:00Z 的秒数
_UUID_EPOCH_OFFSET_SECONDS = 12219292800
_UUID_TICKS_PER_SECOND = 10_000_000  # 100ns


def uuid6_cutoff_id(cutoff_ts: float) -> str:
    """生成指定 Unix 时间戳对应的 UUIDv6 风格字符串（可用于 checkpoint_id 字典序比较）。

    UUIDv6 把 60-bit 时间戳放在最高位，因此字符串字典序与时间顺序一致。
    第 4 段固定为 8000（variant=10xx 的最小值），确保同时间戳下不会大于真实 UUID。
    """
    ticks = int((cutoff_ts + _UUID_EPOCH_OFFSET_SECONDS) * _UUID_TICKS_PER_SECOND)
    time_hi = (ticks >> 28) & 0xFFFFFFFF
    time_mid = (ticks >> 12) & 0xFFFF
    time_low = ticks & 0xFFF
    return f"{time_hi:08x}-{time_mid:04x}-6{time_low:03x}-8000-000000000000"


_PG_SETUP_LOCK_KEY = 76420101


async def _setup_postgres_serialized(saver: Any) -> None:
    """多 worker 并发启动时串行化 setup（Postgres advisory lock 防迁移重复插入）。"""
    conn = getattr(saver, "conn", None)
    if conn is None or not hasattr(conn, "cursor"):
        await saver.setup()
        return
    async with conn.cursor() as cur:
        await cur.execute("SELECT pg_advisory_lock(%s)", (_PG_SETUP_LOCK_KEY,))
    try:
        await saver.setup()
    finally:
        async with conn.cursor() as cur:
            await cur.execute("SELECT pg_advisory_unlock(%s)", (_PG_SETUP_LOCK_KEY,))


@asynccontextmanager
async def open_checkpointer(
    backend: str = "sqlite",
    *,
    data_dir: Path | None = None,
    postgres_dsn: str | None = None,
) -> AsyncIterator[Any]:
    """打开 checkpointer 并执行幂等 setup（建表/迁移）。"""
    normalized = (backend or "sqlite").strip().lower()
    if normalized == "postgres":
        if not postgres_dsn:
            raise ValueError("CHECKPOINTER_BACKEND=postgres 需要配置 POSTGRES_DSN")
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        async with AsyncPostgresSaver.from_conn_string(postgres_dsn) as saver:
            await _setup_postgres_serialized(saver)
            yield saver
        return
    if normalized == "sqlite":
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        base_dir = data_dir or Path(__file__).resolve().parent.parent / "data"
        base_dir.mkdir(parents=True, exist_ok=True)
        async with AsyncSqliteSaver.from_conn_string(str(base_dir / "checkpoints.db")) as saver:
            await saver.setup()
            yield saver
        return
    raise ValueError(f"不支持的 CHECKPOINTER_BACKEND: {backend!r}（可选 sqlite/postgres）")


def _row_thread_latest(row: Any) -> tuple[str, str] | None:
    if isinstance(row, dict):
        thread_id = row.get("thread_id")
        latest = row.get("latest")
    else:
        thread_id, latest = row[0], row[1]
    if thread_id is None or latest is None:
        return None
    return str(thread_id), str(latest)


async def _list_thread_latest(checkpointer: Any, backend: str) -> list[tuple[str, str]]:
    """查询每个 thread 的最新 checkpoint_id（用于判断最后活跃时间）。"""
    normalized = (backend or "sqlite").strip().lower()
    lock = getattr(checkpointer, "lock", None)

    async def _query_sqlite() -> list[Any]:
        conn = getattr(checkpointer, "conn", None)
        if conn is None:
            raise TypeError("sqlite checkpointer 缺少 conn 属性")
        cur = await conn.execute(
            "SELECT thread_id, MAX(checkpoint_id) AS latest FROM checkpoints GROUP BY thread_id"
        )
        try:
            return await cur.fetchall()
        finally:
            await cur.close()

    async def _query_postgres() -> list[Any]:
        conn = getattr(checkpointer, "conn", None)
        if conn is None:
            raise TypeError("postgres checkpointer 缺少 conn 属性")

        async def _run(c: Any) -> list[Any]:
            async with c.cursor() as cur:
                await cur.execute(
                    "SELECT thread_id, MAX(checkpoint_id) AS latest FROM checkpoints GROUP BY thread_id"
                )
                return await cur.fetchall()

        if hasattr(conn, "cursor"):
            return await _run(conn)
        # psycopg_pool.AsyncConnectionPool
        async with conn.connection() as pooled_conn:
            return await _run(pooled_conn)

    async def _run() -> list[Any]:
        if normalized == "postgres":
            return await _query_postgres()
        if normalized == "sqlite":
            return await _query_sqlite()
        raise ValueError(f"不支持的 checkpointer backend: {backend!r}")

    if lock is not None:
        async with lock:
            rows = await _run()
    else:
        rows = await _run()
    return [item for item in (_row_thread_latest(r) for r in rows) if item is not None]


async def cleanup_expired_checkpoints(
    checkpointer: Any,
    backend: str,
    ttl_days: float,
    *,
    now: float | None = None,
) -> int:
    """删除超过 ttl_days 未更新的 thread 的全部 checkpoints/writes；返回删除的 thread 数。

    ttl_days <= 0 时禁用清理。`now` 可注入便于测试（Unix 时间戳）。
    """
    if ttl_days <= 0:
        return 0
    now_ts = time.time() if now is None else float(now)
    cutoff = uuid6_cutoff_id(now_ts - float(ttl_days) * 86400)
    expired = [tid for tid, latest in await _list_thread_latest(checkpointer, backend) if latest < cutoff]
    for thread_id in expired:
        await checkpointer.adelete_thread(thread_id)
    return len(expired)


async def checkpoint_cleanup_loop(
    checkpointer: Any,
    backend: str,
    ttl_days: float,
    interval_seconds: float,
) -> None:
    """后台周期清理循环（被 lifespan 创建并在关闭时 cancel）。"""
    while True:
        try:
            deleted = await cleanup_expired_checkpoints(checkpointer, backend, ttl_days)
            if deleted:
                print(f"[checkpointer] 清理过期 thread {deleted} 个（ttl={ttl_days}d）")
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - 清理失败不影响主服务
            print(f"[checkpointer] 清理失败（不影响服务）：{type(e).__name__}: {e}")
        await asyncio.sleep(max(1.0, interval_seconds))
