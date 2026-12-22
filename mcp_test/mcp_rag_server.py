import os
import sys
import time
from pathlib import Path

# ===== 确保能找到项目根的 rag_core 包（本地/容器都适用）=====
# Python 启动时 sys.path[0] 是脚本所在目录（mcp_test/），不是项目根，
# 所以需要手动把项目根加进去。
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ===== 从公共模块导入（import 时会自动设置 HF_HOME + HF_HUB_OFFLINE）=====
from rag_core.search import (
    LocalEmbeddings,
    build_bm25,
    hybrid_search_with_rerank,
    DEFAULT_MODEL,
    DEFAULT_INDEX_DIR,
    RECALL_K,
    FINAL_K,
    ENABLE_RERANK,
    MIN_RERANK_SCORE,
)
from rag_core.ingestion import ensure_index
from rag_core.mcp_guard import MCPGuardMiddleware, load_mcp_guard_config
from rag_core.metrics import METRICS
from rag_core.tracing import setup_tracing, start_span

import anyio
from fastmcp import FastMCP
from starlette.middleware import Middleware
from starlette.responses import JSONResponse, PlainTextResponse

print(f"[RAG Server] HF_HOME={os.environ.get('HF_HOME')}", file=sys.stderr)


# ===== 初始化 embedding =====
embedding = LocalEmbeddings(DEFAULT_MODEL)


# ===== 加载或构建 FAISS 索引 =====
docs_dir = _PROJECT_ROOT / "docs"
vectorstore = ensure_index(DEFAULT_INDEX_DIR, docs_dir, embedding)
print(f"[RAG Server] 索引就绪（{len(vectorstore.index_to_docstore_id)} chunk）", file=sys.stderr)


# ===== 构建 BM25 索引 =====
bm25, all_docs = build_bm25(vectorstore)
print(f"[RAG Server] BM25 索引构建完成，{len(all_docs)} 个 chunk", file=sys.stderr)
print(
    f"[RAG Server] 检索配置：recall_k={RECALL_K}, final_k={FINAL_K}, "
    f"rerank={'on' if ENABLE_RERANK else 'off'}, min_rerank_score={MIN_RERANK_SCORE}",
    file=sys.stderr,
)


# ===== MCP Server =====
mcp = FastMCP("RAG Knowledge Server")


@mcp.tool
async def search_knowledge(query: str) -> str:
    """从知识库中检索与问题相关的信息，返回最相关的文档片段。"""
    tool_name = "search_knowledge"
    METRICS.inc("rag_mcp_tool_calls_total", tool=tool_name)
    started = time.perf_counter()
    try:
        with start_span(
            "mcp.tool.search_knowledge",
            {"mcp.tool.name": tool_name, "mcp.query.length": len(query)},
        ):
            # 两阶段检索：混合检索召回 Top-N（配置 RECALL_K）→ Reranker 精排 Top-3。
            # 检索是 CPU 密集的同步逻辑，丢到线程池执行，避免阻塞 MCP server 的事件循环
            # （否则并发的工具调用会被串行化）。
            results = await anyio.to_thread.run_sync(
                lambda: hybrid_search_with_rerank(
                    query,
                    vectorstore=vectorstore,
                    bm25=bm25,
                    all_docs=all_docs,
                    verbose=True,
                )
            )
    except Exception:
        METRICS.inc("rag_mcp_tool_errors_total", tool=tool_name)
        raise
    finally:
        METRICS.observe(
            "rag_mcp_tool_duration_seconds", time.perf_counter() - started, tool=tool_name
        )

    # 降级：没有相关结果
    if not results:
        METRICS.inc("rag_mcp_empty_results_total", tool=tool_name)
        return "知识库中没有找到相关信息。"
    METRICS.inc("rag_mcp_results_returned_total", len(results), tool=tool_name)

    return "\n\n".join(
        f"[{doc.metadata['source']}#{doc.metadata.get('chunk_id', '')}]\n{doc.page_content}"
        for doc in results
    )


@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(_request):
    return JSONResponse({"status": "ok", "service": "rag-mcp"})


@mcp.custom_route("/metrics", methods=["GET"])
async def metrics_endpoint(_request):
    return PlainTextResponse(
        METRICS.render(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


if __name__ == "__main__":
    setup_tracing(service_name=os.getenv("OTEL_SERVICE_NAME", "rag-mcp"))
    transport = os.getenv("MCP_TRANSPORT", "stdio").strip().lower()
    if transport in ("http", "streamable-http", "streamable_http"):
        host = os.getenv("MCP_HOST", "0.0.0.0")
        port = int(os.getenv("MCP_PORT", "8001"))
        path = os.getenv("MCP_PATH", "/mcp")
        allowed_hosts = ["mcp-rag", "localhost", "127.0.0.1"]
        extra = os.getenv("MCP_ALLOWED_HOSTS", "")
        allowed_hosts.extend(h.strip() for h in extra.split(",") if h.strip())
        guard_config = load_mcp_guard_config()
        print(
            f"[RAG Server] HTTP/streamable-http 监听 {host}:{port}{path}",
            file=sys.stderr,
        )
        print(
            f"[RAG Server] 边界护栏：auth={'on' if guard_config.auth_token else 'off'}，"
            f"rate_limit={guard_config.rate_limit_per_minute}/min（仅 {path}）",
            file=sys.stderr,
        )
        mcp.run(
            transport="streamable-http",
            host=host,
            port=port,
            path=path,
            allowed_hosts=allowed_hosts,
            middleware=[
                Middleware(
                    MCPGuardMiddleware,
                    auth_token=guard_config.auth_token,
                    rate_limit_per_minute=guard_config.rate_limit_per_minute,
                    protected_path=path,
                )
            ],
        )
    else:
        mcp.run()
