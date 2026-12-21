"""Docker 构建 + compose 启动冒烟（本地/手动 CI 使用，需要 Docker 与本地 hf_cache）。

验证点：
1. 镜像构建成功，且镜像内默认用户 uid=10001（非 root）/HEALTHCHECK 存在；
2. compose 启动 mysql/redis/agent-api 后容器为 healthy；
3. /healthz /readyz /metrics /demo 可访问，且 readyz 返回 ready；
4. 可选 --chat-smoke + --api-key：真实走 /chat、/chat/stream（SSE）、/history、/feedback；
5. 结束后默认 docker compose down 清理（--keep 保留）。

宿主机端口可覆盖（默认 3306/6379/8000，避免与本机其他服务冲突）：
    python scripts/docker_smoke.py --http-port 8001 --mysql-port 3307 --redis-port 6380
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request


def run(
    cmd: list[str],
    check: bool = True,
    capture: bool = False,
    env: dict | None = None,
) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True, capture_output=capture, env=env)


def compose_env(args) -> dict:
    env = os.environ.copy()
    env["MYSQL_HOST_PORT"] = str(args.mysql_port)
    env["REDIS_HOST_PORT"] = str(args.redis_port)
    env["POSTGRES_HOST_PORT"] = str(args.postgres_port)
    env["MCP_HOST_PORT"] = str(args.mcp_port)
    env["API_HOST_PORT"] = str(args.http_port)
    return env


def http_json(
    url: str,
    timeout: float = 5.0,
    *,
    method: str = "GET",
    headers: dict | None = None,
    body: dict | None = None,
) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def http_text(url: str, timeout: float = 5.0) -> tuple[int, str, str]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        ctype = resp.headers.get("content-type", "")
        return resp.status, ctype, resp.read().decode("utf-8")


def wait_healthy(names: list[str], timeout: int) -> None:
    deadline = time.time() + timeout
    pending = set(names)
    while pending and time.time() < deadline:
        for name in list(pending):
            proc = subprocess.run(
                ["docker", "inspect", "--format", "{{.State.Health.Status}}", name],
                text=True,
                capture_output=True,
            )
            status = (proc.stdout or "").strip()
            if proc.returncode == 0 and status == "healthy":
                print(f"  {name}: healthy")
                pending.remove(name)
        if pending:
            time.sleep(3)
    if pending:
        raise SystemExit(f"容器未在 {timeout}s 内 healthy: {sorted(pending)}")


def chat_smoke(
    base_url: str, api_key: str, question: str, thread_id: str, mcp_base_url: str = ""
) -> None:
    """真实跑一轮 JSON / SSE 对话 + 历史 + 反馈（验证 MCP/LLM/MySQL/Postgres 全链路）。"""
    auth = {"Authorization": f"Bearer {api_key}"}
    json_headers = {"Content-Type": "application/json", **auth}

    status, hist = http_json(
        f"{base_url}/history?thread_id={thread_id}&limit=5", headers=auth
    )
    if status != 200:
        raise SystemExit(f"/history 初始读取失败: {status} {hist}")

    status, resp = http_json(
        f"{base_url}/chat",
        timeout=180,
        method="POST",
        headers=json_headers,
        body={"message": question, "thread_id": thread_id},
    )
    if status != 200 or not resp.get("reply"):
        raise SystemExit(f"/chat 失败: {status} {resp}")
    print("  /chat ok:", str(resp["reply"])[:60].replace("\n", " "))

    # SSE：读取完整流，检查 token/done 且无 error 事件
    req = urllib.request.Request(
        f"{base_url}/chat/stream",
        data=json.dumps({"message": question, "thread_id": thread_id}).encode("utf-8"),
        method="POST",
        headers=json_headers,
    )
    with urllib.request.urlopen(req, timeout=180) as resp_s:
        ctype = resp_s.headers.get("content-type", "")
        body = resp_s.read().decode("utf-8")
    if "text/event-stream" not in ctype:
        raise SystemExit(f"/chat/stream Content-Type 异常: {ctype}")
    if "event: token" not in body or "event: done" not in body:
        raise SystemExit(f"/chat/stream 缺少 token/done 事件: {body[:300]}")
    if "event: error" in body:
        raise SystemExit(f"/chat/stream 返回 error 事件: {body[:300]}")
    print("  /chat/stream ok: SSE token + done")

    status, fb = http_json(
        f"{base_url}/feedback",
        method="POST",
        headers=json_headers,
        body={
            "thread_id": thread_id,
            "rating": "up",
            "question": question,
            "answer": str(resp["reply"])[:2000],
            "comment": "docker smoke",
        },
    )
    if status != 200 or fb.get("status") != "ok":
        raise SystemExit(f"/feedback 失败: {status} {fb}")

    status, hist = http_json(
        f"{base_url}/history?thread_id={thread_id}&limit=20", headers=auth
    )
    if status != 200 or len(hist.get("messages", [])) < 4:
        raise SystemExit(f"/history 未看到两轮记录（应至少 4 条）: {status} {hist}")
    print("  /history ok: 两轮问答记录已写入 MySQL")

    status, _, metrics_text = http_text(f"{base_url}/metrics")
    if status != 200 or "rag_chat_requests_total" not in metrics_text:
        raise SystemExit("/metrics 缺少业务指标")
    if "rag_mcp_calls_total" not in metrics_text:
        raise SystemExit("/metrics 缺少 API 侧 MCP 调用指标（rag_mcp_calls_total）")

    if mcp_base_url:
        status, _, mcp_metrics = http_text(f"{mcp_base_url}/metrics")
        if status != 200 or "rag_mcp_tool_calls_total" not in mcp_metrics:
            raise SystemExit("MCP /metrics 缺少 rag_mcp_tool_calls_total")
        print("  MCP 独立服务 metrics ok")

    # Postgres checkpointer：对话后应已有 checkpoint 记录
    proc = subprocess.run(
        [
            "docker",
            "exec",
            "agent-postgres",
            "sh",
            "-c",
            'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -tAc "SELECT count(*) FROM checkpoints"',
        ],
        text=True,
        capture_output=True,
    )
    count = (proc.stdout or "").strip()
    if proc.returncode != 0 or not count.isdigit() or int(count) <= 0:
        raise SystemExit(f"Postgres 未写入 checkpoint: rc={proc.returncode} out={proc.stdout!r} err={proc.stderr[-300:]!r}")
    print(f"  Postgres checkpoints ok: {count} rows")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-stack", action="store_true", help="只验证镜像构建与非 root")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--http-port", type=int, default=8000)
    parser.add_argument("--mysql-port", type=int, default=3306)
    parser.add_argument("--redis-port", type=int, default=6379)
    parser.add_argument("--postgres-port", type=int, default=5432)
    parser.add_argument("--mcp-port", type=int, default=8001)
    parser.add_argument(
        "--chat-smoke",
        action="store_true",
        help="额外用真实 API Key 走 /chat、/chat/stream、/history、/feedback",
    )
    parser.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    parser.add_argument("--question", default="MMR 是什么？")
    parser.add_argument("--thread-id", default="docker-smoke")
    parser.add_argument(
        "--apt-mirror",
        default=os.getenv("DOCKER_APT_MIRROR", ""),
        help="可选 Debian 镜像源（国内网络可传 https://mirrors.tuna.tsinghua.edu.cn）",
    )
    parser.add_argument(
        "--pip-index",
        default=os.getenv("DOCKER_PIP_INDEX", ""),
        help="可选 PyPI 镜像源（国内网络可传 https://pypi.tuna.tsinghua.edu.cn/simple）",
    )
    args = parser.parse_args()

    if subprocess.run(["docker", "compose", "version"], capture_output=True).returncode != 0:
        print("需要 Docker Compose", file=sys.stderr)
        return 1
    env = compose_env(args)
    base_url = f"http://127.0.0.1:{args.http_port}"
    mcp_base_url = f"http://127.0.0.1:{args.mcp_port}"

    if not args.skip_build:
        build_cmd = ["docker", "build", "-t", "rag-agent:smoke"]
        if args.apt_mirror:
            build_cmd += ["--build-arg", f"APT_MIRROR={args.apt_mirror}"]
        if args.pip_index:
            build_cmd += ["--build-arg", f"PIP_INDEX_URL={args.pip_index}"]
        build_cmd.append(".")
        run(build_cmd)

    out = run(
        ["docker", "run", "--rm", "--entrypoint", "id", "rag-agent:smoke"],
        capture=True,
    )
    if "uid=10001" not in out.stdout:
        raise SystemExit(f"镜像默认用户不是 uid 10001: {out.stdout.strip()}")
    print("镜像非 root 用户校验通过：", out.stdout.strip())

    health = subprocess.run(
        ["docker", "inspect", "--format", "{{json .Config.Healthcheck}}", "rag-agent:smoke"],
        text=True,
        capture_output=True,
    )
    if health.returncode != 0 or health.stdout.strip() in ("", "null"):
        raise SystemExit("镜像缺少 HEALTHCHECK 配置")
    print("HEALTHCHECK 配置存在")

    if args.skip_stack:
        return 0

    try:
        run(
            [
                "docker",
                "compose",
                "up",
                "-d",
                "--no-build",
                "mysql",
                "redis",
                "postgres",
                "mcp-rag",
                "agent-api",
            ],
            env=env,
        )
        wait_healthy(
            ["agent-mysql", "agent-redis", "agent-postgres", "agent-mcp", "agent-api"],
            args.timeout,
        )
        status, ready = http_json(f"{base_url}/readyz")
        if status != 200 or ready.get("status") != "ready":
            raise SystemExit(f"/readyz 未就绪: {status} {ready}")
        for path in ("/healthz", "/metrics", "/demo"):
            with urllib.request.urlopen(f"{base_url}{path}", timeout=5) as resp:
                if resp.status != 200:
                    raise SystemExit(f"{path} 返回 {resp.status}")
        status, mcp_health = http_json(f"{mcp_base_url}/healthz")
        if status != 200 or mcp_health.get("status") != "ok":
            raise SystemExit(f"MCP /healthz 异常: {status} {mcp_health}")
        uid = run(["docker", "exec", "agent-api", "id", "-u"], capture=True).stdout.strip()
        if uid != "10001":
            raise SystemExit(f"运行中容器 uid 不是 10001: {uid}")
        print(
            f"Compose 冒烟通过：readyz/healthz/metrics/demo/MCP healthz 正常，容器 uid=10001，"
            f"host ports={args.http_port}/{args.mysql_port}/{args.redis_port}/"
            f"{args.postgres_port}/{args.mcp_port}"
        )
        if args.chat_smoke:
            if not args.api_key:
                raise SystemExit("--chat-smoke 需要 --api-key 或环境变量 API_KEY")
            chat_smoke(
                base_url, args.api_key, args.question, args.thread_id, mcp_base_url=mcp_base_url
            )
            print("Chat/SSE/History/Feedback/MCP/Postgres 全链路冒烟通过")
        return 0
    finally:
        if not args.keep:
            subprocess.run(
                ["docker", "compose", "down"],
                check=False,
                text=True,
                capture_output=True,
                env=env,
            )


if __name__ == "__main__":
    raise SystemExit(main())
