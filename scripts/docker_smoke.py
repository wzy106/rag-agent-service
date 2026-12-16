"""Docker 构建 + compose 启动冒烟（本地/手动 CI 使用，需要 Docker 与本地 hf_cache）。

验证点：
1. 镜像构建成功，且镜像内默认用户 uid=10001（非 root）；
2. compose 启动 mysql/redis/agent-api 后容器为 healthy；
3. /healthz /readyz /metrics /demo 可访问，且 readyz 返回 ready；
4. 结束后默认 docker compose down 清理（--keep 保留）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request


def run(cmd: list[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True, capture_output=capture)


def http_json(url: str, timeout: float = 5.0) -> tuple[int, dict]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-stack", action="store_true", help="只验证镜像构建与非 root")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    if subprocess.run(["docker", "compose", "version"], capture_output=True).returncode != 0:
        print("需要 Docker Compose", file=sys.stderr)
        return 1

    if not args.skip_build:
        run(["docker", "build", "-t", "rag-agent:smoke", "."])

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
        run(["docker", "compose", "up", "-d", "--no-build", "mysql", "redis", "agent-api"])
        wait_healthy(["agent-mysql", "agent-redis", "agent-api"], args.timeout)
        status, ready = http_json("http://127.0.0.1:8000/readyz")
        if status != 200 or ready.get("status") != "ready":
            raise SystemExit(f"/readyz 未就绪: {status} {ready}")
        for path in ("/healthz", "/metrics", "/demo"):
            with urllib.request.urlopen(f"http://127.0.0.1:8000{path}", timeout=5) as resp:
                if resp.status != 200:
                    raise SystemExit(f"{path} 返回 {resp.status}")
        uid = run(["docker", "exec", "agent-api", "id", "-u"], capture=True).stdout.strip()
        if uid != "10001":
            raise SystemExit(f"运行中容器 uid 不是 10001: {uid}")
        print("Compose 冒烟通过：readyz/healthz/metrics/demo 正常，容器 uid=10001")
        return 0
    finally:
        if not args.keep:
            subprocess.run(
                ["docker", "compose", "down"],
                check=False,
                text=True,
                capture_output=True,
            )


if __name__ == "__main__":
    raise SystemExit(main())
