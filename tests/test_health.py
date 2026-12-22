"""健康/就绪探针与请求 ID 的单元测试。"""
import pytest

from rag_api import api_agent as m


def test_healthz_ok(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_readyz_not_ready_without_mcp(api, client):
    r = client.get("/readyz")
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["agent"] is False


def test_readyz_ready_when_agent_and_mcp_ready(api, client, monkeypatch):
    class _FakeManager:
        ready = True

    monkeypatch.setattr(m, "mcp_manager", _FakeManager())

    async def fake_mysql_ok():
        return True

    monkeypatch.setattr(m, "_check_mysql", fake_mysql_ok)

    async def fake_redis_ok():
        return False

    monkeypatch.setattr(m, "_check_redis", fake_redis_ok)

    r = client.get("/readyz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready"
    assert body["checks"] == {"agent": True, "mysql": True, "redis": False}


@pytest.mark.parametrize("ping_ok", [True, False])
def test_readyz_uses_mcp_ping(api, client, monkeypatch, ping_ok):
    class _PingManager:
        ready = True

        async def ping(self):
            return ping_ok

    monkeypatch.setattr(m, "mcp_manager", _PingManager())

    async def fake_mysql_ok():
        return True

    monkeypatch.setattr(m, "_check_mysql", fake_mysql_ok)

    async def fake_redis_ok():
        return True

    monkeypatch.setattr(m, "_check_redis", fake_redis_ok)

    r = client.get("/readyz")
    assert r.status_code == (200 if ping_ok else 503)
    assert r.json()["checks"]["agent"] is ping_ok


def test_readyz_pings_even_when_manager_not_ready(api, client, monkeypatch):
    """manager.ready=False 时也要调用 ping，让失效 session 有机会后台重建。"""
    calls = {"n": 0}

    class _Manager:
        ready = False

        async def ping(self):
            calls["n"] += 1
            return False

    monkeypatch.setattr(m, "mcp_manager", _Manager())

    async def fake_mysql_ok():
        return True

    async def fake_redis_ok():
        return True

    monkeypatch.setattr(m, "_check_mysql", fake_mysql_ok)
    monkeypatch.setattr(m, "_check_redis", fake_redis_ok)

    r = client.get("/readyz")
    assert r.status_code == 503
    assert r.json()["checks"]["agent"] is False
    assert calls["n"] == 1


def test_request_id_header_passthrough_and_generated(client):
    r = client.get("/", headers={"X-Request-ID": "req-123"})
    assert r.headers["x-request-id"] == "req-123"

    r2 = client.get("/")
    assert r2.headers.get("x-request-id")
    assert r2.headers["x-request-id"] != "req-123"
