# ---------- Stage 1: 构建依赖 ----------
FROM python:3.12-slim AS builder
WORKDIR /app

# 可选 Debian 镜像源：默认官方源；国内网络可 --build-arg APT_MIRROR=https://mirrors.tuna.tsinghua.edu.cn
ARG APT_MIRROR=http://deb.debian.org

# 安装编译工具（只在 builder 阶段存在）
RUN if [ "$APT_MIRROR" != "http://deb.debian.org" ]; then \
        sed -i "s|http://deb.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources; \
    fi \
    && apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖清单（直接依赖锁定版本）
COPY requirements.lock .

# 可选 PyPI 镜像源：默认阿里云；国内网络可 --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/

# PyTorch CPU wheel 单独安装（--no-deps）：避免 pip 从 PyTorch 索引慢速下载 numpy/sympy 等依赖
RUN TORCH_SPEC=$(grep '^torch==' requirements.lock | tr -d '\r') \
    && pip install --no-cache-dir --no-deps --prefix=/install \
        --index-url https://download.pytorch.org/whl/cpu \
        --trusted-host download.pytorch.org \
        "$TORCH_SPEC" \
    && grep -v -E '^torch==|^--extra-index-url' requirements.lock | tr -d '\r' > /tmp/requirements-rest.lock \
    && PYTHONPATH=/install/lib/python3.12/site-packages \
       pip install --no-cache-dir --prefix=/install \
        -r /tmp/requirements-rest.lock \
        -i "${PIP_INDEX_URL}" \
        --trusted-host mirrors.aliyun.com \
        --trusted-host pypi.tuna.tsinghua.edu.cn \
        --timeout 300 \
        --retries 10

# ---------- Stage 2: 运行时 ----------
FROM python:3.12-slim
WORKDIR /app

# 从 builder 拷贝已装好的依赖，不带走编译工具链
COPY --from=builder /install /usr/local

# 模型缓存走 volume 挂载，不再在构建期下载
ENV HOME=/home/app
ENV HF_HOME=/home/app/.cache/huggingface
ENV HF_ENDPOINT=https://hf-mirror.com

# 复制知识库文档（MCP Server 启动时从这里加载）
COPY docs/ ./docs/

# 复制公共检索模块（MCP Server 和评估脚本共用）
COPY rag_core/ ./rag_core/

# 复制 FAISS 索引（避免容器内重新 embedding）
COPY faiss_index/ ./faiss_index/

# 复制 MCP Server 代码
COPY mcp_test/mcp_rag_server.py ./mcp_test/mcp_rag_server.py

# 复制 FastAPI 服务代码
COPY rag_api/api_agent.py ./rag_api/api_agent.py
COPY rag_api/settings.py ./rag_api/settings.py
COPY rag_api/client.html ./rag_api/client.html

# 非 root 运行（uid 10001）；数据/模型缓存目录需对 uid 10001 可写
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --home-dir /home/app --no-create-home --shell /usr/sbin/nologin app \
    && mkdir -p /app/data /home/app/.cache/huggingface \
    && chown -R app:app /app /home/app
USER app

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

EXPOSE 8000

# 多 worker：默认 1；compose 设置 UVICORN_WORKERS=2 + PROMETHEUS_MULTIPROC_DIR（启动前清空目录）
CMD ["sh", "-c", "if [ -n \"$PROMETHEUS_MULTIPROC_DIR\" ]; then mkdir -p \"$PROMETHEUS_MULTIPROC_DIR\" && rm -f \"$PROMETHEUS_MULTIPROC_DIR\"/*; fi; exec uvicorn rag_api.api_agent:app --host 0.0.0.0 --port 8000 --workers ${UVICORN_WORKERS:-1}"]