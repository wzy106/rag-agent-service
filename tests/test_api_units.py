"""错误映射、限流（含 fail-open）等不依赖模型的单元测试。"""
import asyncio

import pymysql
import pytest
import redis
from fastapi import HTTPException

from rag_api import api_agent as m


class _FakeRedis:
    def __init__(self):
        self.counts = {}

    async def eval(self, script, numkeys, key, *args):
        self.counts[key] = self.counts.get(key, 0) + 1
        ttl = int(args[0]) if args else 60
        return [self.counts[key], ttl]


# ---------- 友好错误映射 ----------

def test_friendly_error_maps_known_types():
    class AuthError(Exception):
        status_code = 401

    class RateError(Exception):
        status_code = 429

    assert "认证失败" in m.friendly_error(AuthError())
    assert "频繁" in m.friendly_error(RateError())
    assert "超时" in m.friendly_error(asyncio.TimeoutError())
    assert "存储" in m.friendly_error(pymysql.err.OperationalError(2003, "down"))
    assert "服务暂时不可用" in m.friendly_error(ValueError("boom"))


def test_friendly_error_does_not_leak_internal_details():
    msg = m.friendly_error(RuntimeError("api_key=sk-secret /path/to/secret"))
    assert "sk-secret" not in msg and "/path/to/secret" not in msg


# ---------- 限流 ----------

def test_rate_limit_blocks_after_quota(monkeypatch):
    fake = _FakeRedis()
    monkeypatch.setattr(m, "RATE_LIMIT_PER_MINUTE", 3)
    monkeypatch.setattr(m, "_get_redis", lambda: fake)
    for _ in range(3):
        asyncio.run(m.rate_limit("tenant-a"))   # 配额内放行
    with pytest.raises(HTTPException) as ei:
        asyncio.run(m.rate_limit("tenant-a"))
    assert ei.value.status_code == 429
    assert ei.value.headers["Retry-After"] == "60"


def test_rate_limit_is_per_tenant(monkeypatch):
    fake = _FakeRedis()
    monkeypatch.setattr(m, "RATE_LIMIT_PER_MINUTE", 1)
    monkeypatch.setattr(m, "_get_redis", lambda: fake)
    asyncio.run(m.rate_limit("tenant-a"))
    asyncio.run(m.rate_limit("tenant-b"))       # 不同租户各有配额，不应抛
    with pytest.raises(HTTPException):
        asyncio.run(m.rate_limit("tenant-a"))


def test_rate_limit_fails_open_when_redis_down(monkeypatch):
    class _BrokenRedis:
        async def eval(self, *args):
            raise redis.exceptions.ConnectionError("redis down")

    monkeypatch.setattr(m, "_get_redis", lambda: _BrokenRedis())
    asyncio.run(m.rate_limit("tenant-a"))       # Redis 挂了应放行，不抛异常


def test_rate_limit_key_does_not_leak_secret(monkeypatch):
    fake = _FakeRedis()
    monkeypatch.setattr(m, "_get_redis", lambda: fake)
    asyncio.run(m.rate_limit(m.principal_of("key_alice")))
    assert all("key_alice" not in key for key in fake.counts)


# ---------- 生产默认密钥 fail-closed ----------

def test_api_keys_fail_closed_in_production(monkeypatch):
    monkeypatch.setattr(m, "_ALLOW_INSECURE_DEFAULTS", False)
    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        m._load_api_keys()

    monkeypatch.setenv("API_KEY", "dev-key-change-me")
    with pytest.raises(RuntimeError):
        m._load_api_keys()

    monkeypatch.setenv("API_KEY", "real-secret")
    assert m._load_api_keys() == ["real-secret"]


def test_api_keys_allow_dev_default_in_development(monkeypatch):
    monkeypatch.setattr(m, "_ALLOW_INSECURE_DEFAULTS", True)
    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    assert m._load_api_keys() == ["dev-key-change-me"]


# ---------- MySQL 异步池 ----------

def test_ensure_table_creates_conversations_and_feedback(api):
    module, sink = api
    asyncio.run(module.ensure_table())
    sqls = [q[0] for q in sink["queries"]]
    assert any("CREATE TABLE IF NOT EXISTS conversations" in sql for sql in sqls)
    assert any("CREATE TABLE IF NOT EXISTS feedback" in sql for sql in sqls)


def test_close_mysql_pool_closes_and_resets(api):
    module, _ = api

    class _Pool:
        closed = False
        waited = False

        def close(self):
            self.closed = True

        async def wait_closed(self):
            self.waited = True

    pool = _Pool()
    module._mysql_pool = pool
    asyncio.run(module._close_mysql_pool())
    assert pool.closed and pool.waited
    assert module._mysql_pool is None
