"""Checkpointer 后端选择与过期清理的单元测试（SQLite 临时库，不依赖 Postgres）。"""
import asyncio
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from rag_api.settings import Settings
from rag_core.checkpointing import (
    cleanup_expired_checkpoints,
    open_checkpointer,
    uuid6_cutoff_id,
)

OLD_ID = "1f1c2046-74a2-6590-8000-000000000000"  # 2026-10-07 附近
NEW_ID = "ffffffff-ffff-6fff-8000-000000000000"


def test_uuid6_cutoff_is_time_ordered_and_matches_checkpoint_prefix():
    t0 = datetime(2026, 10, 7, 4, 5, 59, 376629, tzinfo=timezone.utc).timestamp()
    cutoff = uuid6_cutoff_id(t0)
    assert cutoff.startswith("1f1c2046-74a2-6")
    assert uuid6_cutoff_id(t0 - 86400) < cutoff < uuid6_cutoff_id(t0 + 86400)


def test_settings_checkpointer_backend_validation():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, checkpointer_backend="postgres", postgres_dsn=None)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, checkpointer_backend="mysql")
    ok = Settings(
        _env_file=None,
        checkpointer_backend="postgres",
        postgres_dsn="postgresql://agent:pass@localhost:5432/agent",
        checkpoint_ttl_days=7,
    )
    assert ok.checkpoint_ttl_days == 7


def test_cleanup_expired_checkpoints_sqlite(tmp_path):
    now = datetime(2026, 12, 21, tzinfo=timezone.utc).timestamp()

    async def scenario():
        async with open_checkpointer("sqlite", data_dir=tmp_path) as saver:
            for tid, cid in (("old-thread", OLD_ID), ("new-thread", NEW_ID)):
                await saver.conn.execute(
                    "INSERT INTO checkpoints "
                    "(thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (tid, "", cid, None, "msgpack", b"", b""),
                )
                await saver.conn.execute(
                    "INSERT INTO writes "
                    "(thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (tid, "", cid, "task", 0, "channel", "msgpack", b""),
                )
            await saver.conn.commit()

            assert await cleanup_expired_checkpoints(saver, "sqlite", 0, now=now) == 0
            deleted = await cleanup_expired_checkpoints(saver, "sqlite", 30, now=now)
            assert deleted == 1

            cur = await saver.conn.execute("SELECT thread_id FROM checkpoints")
            assert [r[0] for r in await cur.fetchall()] == ["new-thread"]
            await cur.close()
            cur = await saver.conn.execute("SELECT thread_id FROM writes")
            assert [r[0] for r in await cur.fetchall()] == ["new-thread"]
            await cur.close()

    asyncio.run(scenario())


def test_open_checkpointer_rejects_unknown_backend(tmp_path):
    async def scenario():
        with pytest.raises(ValueError):
            async with open_checkpointer("redis", data_dir=tmp_path):
                pass

    asyncio.run(scenario())
