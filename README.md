# RAG Agent 服务

基于 LangChain + LangGraph + MCP + RAG 的 Agent 服务，支持 SSE 事件流式输出与引用下发、多轮记忆持久化、多轮 query rewrite、Agent 路径拒答、API Key 多租户鉴权、Redis 限流、MySQL 异步连接池、反馈收集、Docker 部署，并自带一套可复现的评估体系（267 条 v3 测试集：evidence chunk + 多金标 + source/chunk 双粒度 + 端到端 LLM-as-judge + 40 条多轮改写测试集）。

## 架构

```text
客户端
    ↓ HTTP POST /chat/stream  （带 Bearer token）
FastAPI（api_agent.py）
    ↓ verify_key 鉴权通过
    ↓ rate_limit 限流检查
    ↓ 有历史时 resolve_query 多轮改写（指代/省略 → 独立查询；失败回退原问题）
    ↓ agent.astream() / ainvoke()
LangChain Agent（ReAct 循环 + 护栏中间件）
    ↓ 工具调用
MCP Client ──streamable-http──→ MCP 独立服务（mcp-rag:8001/mcp；本地默认回退 stdio 子进程）
                            ↓
                    rag_core/search.py（公共混合检索）
                            ↓
                    第一级门控：向量距离阈值 0.96（拦截明显离题）
                            ↓ 通过
                    混合检索召回 Top-20（FAISS 向量 + BM25 + 加权 RRF，617 chunk）
                            ↓
                    Rerank 精排 Top-5（bge-reranker-base, CrossEncoder）
                            ↓
                    第二级门控：可答性（reranker top-1 < 0.45 → 返回空，视为资料不足）
                            ↓ 通过
                    检索结果返回给 Agent
                            ↓
            工具返回空 → AnswerabilityMiddleware jump_to=end 固定拒答
                            ↓ 有资料
            回答层充分性检查（LLM checker；false → 拒答，失败/超时 fail-open）
                            ↓ 充分
                        DeepSeek 生成回答（资料不足时按 system prompt 拒答）
    ↓ SSE 事件流：token / tool / citations / error / done
客户端

鉴权层：
- API Key 通过 Bearer token 传入
- Header + Depends 做依赖注入，鉴权逻辑和业务逻辑解耦
- API_KEY / API_KEYS 从环境变量读，不写死在代码里
- 认证 ≠ 授权：`verify_key` 只负责认证并返回租户 id（principal），具体能读到哪些数据由各接口按 principal 过滤

限流层：
- Redis 固定窗口限流（Lua 原子脚本，`INCR` + `EXPIRE` 整体执行，避免 key 丢 TTL 后永久限流）
- `redis.asyncio` 异步客户端，不阻塞事件循环
- 按 API Key 限流，默认 20 次/分钟；429 带 `Retry-After`
- Redis 不可用时放行（fail-open），限流不能成为新的单点故障

记忆层：
- LangGraph checkpointer（唯一真相源）
- SQLite（`AsyncSqliteSaver`，本地默认单进程）或 PostgreSQL（`AsyncPostgresSaver`，docker compose 默认，支持多 worker/多副本）
- 过期清理：thread 最后活跃超过 `CHECKPOINT_TTL_DAYS`（默认 30 天）删除其 checkpoints/writes
- SummarizationMiddleware：消息数达到阈值时摘要压缩较早历史，只保留最近 N 条，防止无限增长
- MySQL 只做展示层（给 /history 接口用）

缓存层：
- 暂时没有缓存。历史版本用过 Redis 缓存，key 格式 chat:{thread_id}:v{context_version}:{md5}，
  但实测发现 context_version 每轮 +2，命中率结构性为 0，属于负优化，已删除。
```

## 核心功能

- **持久化记忆**：LangGraph checkpointer；本地默认 SQLite（`AsyncSqliteSaver`），docker compose 默认 PostgreSQL（`AsyncPostgresSaver`）+ 多 worker；支持过期 checkpoint 清理（`CHECKPOINT_TTL_DAYS`）
- **API Key 鉴权**：`/chat`、`/chat/stream`、`/history` 都需要 Bearer token（仅 `/`、`/healthz`、`/readyz` 公开）；支持多 key，每个 key 一个租户，会话与历史互相隔离
- **Redis 限流**：按 API Key 限流，20 次/分钟（Lua 原子脚本固定窗口 + `redis.asyncio`，fail-open）
- **RAG 检索增强**：本地 embedding（BAAI/bge-small-zh-v1.5）+ FAISS 持久化
- **两阶段检索**：混合检索召回 Top-N（`RAG_RECALL_K`，默认 20）→ Rerank 精排 Top-`RAG_FINAL_K`（默认 5）
- **可答性门控**：向量距离阈值（0.96）+ reranker top-1 分数阈值（`RAG_MIN_RERANK_SCORE`，默认 0.45）两级判断资料是否充足
- **检索缓存与并发控制**：精确 query 缓存（LRU，线程安全）+ Rerank 并发上限 + 懒加载双检锁
- **索引新鲜度校验**：`index_manifest.json` 记录 docs 内容指纹 + embedding 模型名；不一致自动重建，防索引漂移
- **混合检索**：向量 + BM25 + 加权 RRF（向量 0.7 / BM25 0.3）；同分按 `chunk_id` 稳定排序，结果跨进程确定
- **Rerank 精排**：bge-reranker-base（CrossEncoder）；效果按 candidate recall@20 / final recall@5 分阶段评估（见「RAG 评估」）
- **公共检索模块**：`rag_core/search.py`，服务端和评估脚本共用同一份 `hybrid_search`
- **降级策略**：向量距离阈值（0.96）+ reranker 分数门控；注意它只 gate 检索，不 gate 生成（见「已知不足」）
- **MCP 独立服务**：工具独立成 streamable-http 服务（compose 中的 `mcp-rag:8001`，可配置 `MCP_URL`），本地/评估可回退 stdio 子进程；**常驻 session + 断线自动重建**（调用失败时重建 session 并重试一次，并发单飞重建；MCP session 的打开/保持/关闭在独立 owner 任务中，传输层失败只取消 owner 任务而不影响 API worker；`/readyz` 通过 `send_ping` 探活并在未就绪时触发后台重连；HTTP 重连无需重载模型，修复 stdio 子进程重启 35~44s 的问题）；MCP 服务自带 `/healthz`、`/metrics`（`rag_mcp_tool_*`），API 侧 `mcp.call_tool` span 通过 JSON-RPC `_meta` 里的 `traceparent` 透传到 MCP 服务的 `tools/call` / `mcp.tool.search_knowledge` span（FastMCP 原生读取 `request_ctx.meta`，不依赖 HTTP 头）；服务边界支持可选 Bearer 鉴权（`MCP_AUTH_TOKEN`，空=关闭；设置后 `/mcp` 缺失/错误 token 返回 401，`/healthz` `/metrics` 免鉴权）与进程内固定窗口限流（`MCP_RATE_LIMIT_PER_MINUTE` 默认 60，0 关闭；仅 `/mcp`，按 token sha256 摘要或 client host 分桶，超限 429 + `Retry-After`），API 客户端自动附带 `Authorization` 头，指标 `rag_mcp_auth_failures_total` / `rag_mcp_rate_limited_total`
- **检索可配置**：候选数 `RAG_RECALL_K`（默认 20）、返回数 `RAG_FINAL_K`（默认 5）、可答性阈值 `RAG_MIN_RERANK_SCORE`（默认 0.45）、精排截断 `RAG_RERANK_MAX_LENGTH`、精排开关 `RAG_ENABLE_RERANK`、并发 `RAG_RERANK_CONCURRENCY`、缓存 `RAG_RETRIEVAL_CACHE_SIZE`
- **SSE 事件协议**：`event: token / tool / citations / error / done`，每个事件独立 data JSON；引用下发 `{"source","chunk_id","ref"}`，前端按事件解析（支持跨 chunk/多字节缓冲）
- **多轮 query rewrite**：有历史时把指代/省略追问改写成独立检索查询（`ENABLE_QUERY_REWRITE`，默认开；首轮跳过、超时/失败回退原问题）；MySQL 展示层仍保存用户原话
- **Agent 路径拒答 + 工具轮次护栏**：`ToolRoundGuardMiddleware` 用 `wrap_model_call`（不新增图节点）限制单轮最多 `AGENT_MAX_TOOL_ROUNDS`（默认 2，需 4×值+4 ≤ `RECURSION_LIMIT`）轮工具调用，超出后在同节点用 `tools=[]` + 收束指令再调一次模型（只基于已检索资料作答/不足拒答），失败/为空/仍产生 tool_calls 才回退固定中文收束文本；两个指标 `rag_tool_round_guard_answered_total` / `rag_tool_round_guard_fallback_total` 区分；API 层再兜底捕获 `GraphRecursionError` 返回友好降级文本，不暴露 500；`AnswerabilityMiddleware` 在检索工具返回空结果时 `jump_to=end` 直接注入「根据现有资料无法回答。」，不再调用模型；工具返回非空资料时可显式开启 LLM 充分性检查（`ENABLE_SUFFICIENCY_CHECK=1`，默认关闭待校准，失败 fail-open）再拦一道；系统提示同时约束“资料不足不得凭先验回答”；流式从最终状态兜底取拒答
- **MCP 工具输出带 chunk_id**：返回 `[source#chunk_id]`，非流式 `/chat` 返回 `citations`，流式在 `citations` 事件下发
- **MySQL 展示层（异步连接池）**：`aiomysql` 连接池（`MYSQL_POOL_SIZE`，默认 5）承载对话历史与反馈；`/history` 只查自己租户的记录；写历史失败只记日志不阻断回答；启动期建表失败不阻断启动，首次访问时延迟重试
- **反馈闭环**：`POST /feedback` 按租户记录 `up/down`、问题、回答与评论，供后续 bad case 回流评估集
- **可用的演示页**：`rag_api/client.html` 支持配置 API 地址/Key/thread_id、SSE 流式渲染、工具状态、引用来源展示、加载多轮历史与反馈提交
- **引用校验**：系统提示要求回答标注 `[source#chunk_id]`；API 返回 `citations[*].cited` 与 `invalid_citations`（引用不存在来源的标记）
- **可观测性闭环**：结构化 JSON 访问日志（含 `request_id`/`trace_id`）+ `/metrics` Prometheus 指标 + 可选 OpenTelemetry OTLP 追踪（`X-Trace-ID` 响应头）；指标 path 使用路由模板（未知路径聚合 `<unmatched>`，避免高基数标签）、注册表线程安全、未捕获异常也记 500、可选 `METRICS_TOKEN` 保护 `/metrics`；MCP 独立服务暴露 `/metrics`（Prometheus 第二个抓取 job）并通过 JSON-RPC `_meta` 的 `traceparent` 把服务端 span 挂到 API 请求同一条 trace；配套 Prometheus 抓取/告警规则、Grafana 仪表盘、Jaeger 的可选 monitoring compose 栈（2026-12-22 本地实跑：两个 target up、14 条规则 health=ok、Grafana 数据源查询有数据、Jaeger 跨服务同一 traceId、`McpServiceDown` 告警 pending→firing；延迟告警按路由分 5s/30s/20s）；多 worker 指标聚合使用 `PROMETHEUS_MULTIPROC_DIR`（compose 默认 2 workers）
- **部署安全硬化**：CORS 白名单（production 禁止 `*`）、容器非 root（uid 10001）、MySQL/Redis 仅绑定 `127.0.0.1`、Docker `HEALTHCHECK`、`pydantic-settings` 启动校验、`requirements.lock` 直接依赖锁定；MCP 独立服务支持可选 Bearer 鉴权与边界限流（默认空 token 本地兼容，生产需配置 `MCP_AUTH_TOKEN`）
- **工程门禁**：CI 运行 `ruff check .` + `mypy`（全部 17 个运行时模块，含 `api_agent.py` / `search.py` / `ingestion.py` / `checkpointing.py` / `mcp_guard.py`）+ 单元测试；`scripts/docker_smoke.py` 与手动 `Docker Smoke` workflow 校验镜像构建、非 root 用户、HEALTHCHECK 与 compose 配置（workflow 第一步用 `.env.example` 生成占位 `.env` 并校验 compose 配置，失败可在秒级暴露，随后才构建镜像；最小权限 + 按 ref 并发取消）；2026-12-22 托管 runner 实跑成功（run `51037139713` 修复后通过，加固版 run `51068046044` 约 6m18s 全步骤通过）
- **Agent 护栏**：`recursion_limit`（默认 12，完整中间件栈下的步数预算）+ `max_tokens`（默认 2000）+ `AGENT_MODEL`，均可用环境变量覆盖；防止死循环和 Token 爆炸；系统提示声明工具资料是数据而非指令，降低间接提示注入风险
- **健康检查与请求追踪**：`/healthz` 存活、`/readyz` 就绪（核心检查 Agent/MCP，MCP 支持 `send_ping` 探活；MySQL/Redis 只报告）；`X-Request-ID` 透传/生成并记录访问日志
- **友好错误处理**：异常映射为可读提示，不泄漏 API key、路径等内部信息
- **RAG 评估**：267 条 v3 测试项（evidence chunk + 多金标），5 种策略对比 + candidate/final 分阶段指标 + 随机基线 + Wilson/bootstrap 置信区间
- **LLM 提供方适配**：OpenAI 兼容端点（示例 OpenCode Go `deepseek-v4.1-flash`）；自动注入自定义 `User-Agent` 与 `x-opencode-session`，支持每租户线程稳定会话标识
- **测试集自动生成**：脚本用 DeepSeek API 批量生成带 evidence chunk 的问题
- **阈值标定**：easy/hard 负样本距离分布 + PR 曲线，分别报告 FPR / FDR
- **端到端评估**：LLM-as-judge 评 faithfulness / relevance / refusal，并输出「检索命中 × 回答忠实」2×2 交叉表
- **Docker 部署**：多阶段构建，镜像 2.51 GB（CONTENT 538 MB），一键启动；compose 含 MySQL/Redis/PostgreSQL/MCP 独立服务/多 worker API；已通过真实 Docker 五容器全栈冒烟（含 `/chat`、SSE、`/history`、`/feedback`、Postgres checkpointer、MCP metrics、多 worker 指标聚合与重启持久化）

## 目录结构

| 文件夹 | 内容 |
|---|---|
| `rag_api/` | FastAPI + Agent 服务（核心） |
| `rag_core/search.py` | 公共检索模块（含 Rerank，服务端 + 评估脚本共用） |
| `mcp_test/mcp_rag_server.py` | RAG MCP Server（`mcp_test/` 仅保留该生产入口） |
| `docs/` | 知识库文档（98 篇 markdown，按主题分 5 个子目录） |
| `docs/langchain/` | LangChain 组件教程（12 篇） |
| `docs/notes/` | 项目笔记（15 篇） |
| `docs/notes_interview/` | 面试题逐个拆分（25 篇） |
| `docs/readme/` | README 按章节拆分（13 篇） |
| `docs/stories/` | 踩坑故事（33 篇） |
| `eval/` | RAG 评估脚本 + v3 测试集 + 多金标 + 阈值标定 + 端到端/Agent 评估 + 手工留出集 + 独立 judge 重评 + 引用语义核验 |
| `eval/output/` | 检索/标定/端到端评估结果（JSON + 图） |
| `scripts/` | 工具脚本（拆分笔记、生成测试集、多金标、建索引） |
| `tests/` | pytest 测试（单元 + 集成） |
| `.github/workflows/` | GitHub Actions CI |
| `faiss_index/` | FAISS 索引（617 chunk，已提交进 Git） |
| `hf_cache/` | HuggingFace 模型缓存（embedding + reranker，volume 挂载） |
| `data/` | checkpoints.db 持久化目录（volume 挂载，不提交） |

## 启动

### 本地开发

```bash
# 1. 启动 MySQL + Redis
docker compose -f docker-compose.db.yml up -d

# 2. 启动 API 服务
cd rag_api
uvicorn api_agent:app --reload
```

访问 http://127.0.0.1:8000/docs

### Docker 部署

```bash
# 1. 首次使用前：本地下载模型到 hf_cache/
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-small-zh-v1.5', cache_dir='hf_cache/hub')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-base', cache_dir='hf_cache/hub')"

# 2. 构建并启动（首次约 5~10 分钟；国内网络可在 .env 设置 DOCKER_APT_MIRROR / DOCKER_PIP_INDEX 换镜像源）
# compose 默认启动：mysql / redis / postgres / mcp-rag（独立 MCP 服务）/ agent-api（2 workers + Postgres checkpointer）
docker compose up --build -d

# 3. 后续启动（镜像已存在，几秒）
docker compose up -d

# 4. 查看日志
docker compose logs -f agent-api
docker compose logs -f mcp-rag

# 5. 停止（保留容器，最快下次启动）
docker compose stop

# 6. 彻底清理（删容器和网络，保留数据卷）
docker compose down
```

### 开发期 volume 挂载

`docker-compose.yml` 里 `agent-api` 与 `mcp-rag` 挂载了代码/语料/索引/模型缓存目录（开发期改代码 restart 即可）：

```yaml
volumes:
  - ./hf_cache:/home/app/.cache/huggingface
  - ./data:/app/data                # SQLite 回退模式用；compose 默认 Postgres checkpointer
  - ./rag_api:/app/rag_api
  - ./mcp_test:/app/mcp_test
  - ./rag_core:/app/rag_core
  - ./docs:/app/docs
  - ./faiss_index:/app/faiss_index
```

> 镜像以非 root 用户 `app`（uid 10001）运行，并带 `HEALTHCHECK`（探测 `/healthz`）；Linux 宿主机需确保挂载目录可写：`sudo chown -R 10001:10001 hf_cache data`。MySQL/Redis/PostgreSQL/MCP 端口只在 `127.0.0.1` 暴露；`.env` 配置 `CORS_ORIGINS` 白名单（production 下禁止 `*`）。容器使用 `requirements.lock` 安装已锁定版本的直接依赖（含 `torch==2.14.1+cpu`、`langgraph-checkpoint-postgres==3.3.0`、`psycopg[binary]==3.3.10`）。
>
> 多 worker：compose 默认 `UVICORN_WORKERS=2` + `PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus_multiproc`；对话记忆走 Postgres checkpointer（`CHECKPOINTER_BACKEND=postgres` + `POSTGRES_DSN`），SQLite 仅适合单 worker/本地开发。MCP 服务是独立容器（`mcp-rag`，streamable-http `:8001/mcp`，自带 `/healthz`、`/metrics`），API 通过 `MCP_URL` 连接；本地不设置 `MCP_URL` 时回退 stdio 子进程（兼容评估脚本/无容器开发）。

### 可选监控栈（Prometheus + Grafana + Jaeger）

```bash
# 与主 compose 叠加启动监控栈
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up -d

# 访问（均只绑定 127.0.0.1）
# Prometheus: http://127.0.0.1:9090  (告警规则: monitoring/alerts.yml)
# Grafana:    http://127.0.0.1:3000  (admin / ${GRAFANA_PASSWORD:-admin}，预置 RAG Agent Overview 仪表盘)
# Jaeger:     http://127.0.0.1:16686 (monitoring overlay 会为 agent-api 与 mcp-rag 打开 OTEL_TRACING_ENABLED=1 并指向 Jaeger OTLP)

# Docker 冒烟脚本（本地需要 Docker daemon 与 hf_cache；--skip-stack 只验镜像）
# 全栈 + 真实对话：--chat-smoke 需 .env/环境变量 API_KEY，覆盖 /chat、/chat/stream(SSE)、/history、/feedback、
#   MCP 独立服务 metrics、Postgres checkpointer 行数
python scripts/docker_smoke.py [--skip-build] [--skip-stack] [--keep] \
  [--chat-smoke] [--http-port 8000 --mysql-port 3306 --redis-port 6379 --postgres-port 5432 --mcp-port 8001] \
  [--apt-mirror https://mirrors.tuna.tsinghua.edu.cn] [--pip-index https://pypi.tuna.tsinghua.edu.cn/simple]
```

> 2026-12-21 本地 Docker Desktop（Linux engine）五容器实测：`--chat-smoke` 全链路通过——镜像 2.51 GB / CONTENT 538 MB、非 root uid 10001、HEALTHCHECK；`agent-mysql`/`agent-redis`/`agent-postgres`/`agent-mcp`/`agent-api` 五容器 healthy；`/readyz` agent/mysql/redis 均 true，`/healthz` `/metrics` `/demo` 与 MCP `/healthz` 200；`agent-api` 以 `--workers 2` 运行（两个 uvicorn worker + `/tmp/prometheus_multiproc` 两份 counter/histogram mmap 文件聚合）；真实 `/chat` + `/chat/stream`（SSE token/done）+ MySQL `/history` + `/feedback`；Postgres 写入 thread `ddd26fba85a3c49a:docker-smoke`（14 条 checkpoint，后累计 24 条）；MCP `/metrics` 出现 `rag_mcp_tool_calls_total`，API `/metrics` 出现 `rag_mcp_calls_total`；`docker compose restart agent-api` 后仍 healthy 且历史保留；Postgres 过期清理实测删除旧 thread 1 个、保留当前 thread。端口冲突时可用 `--http-port/--mysql-port/--redis-port/--postgres-port/--mcp-port` 覆盖（本次因本机 3306/6379/8000 被占用，使用 18080/13306/16379/15432/18001）。监控 overlay 已于 2026-12-22 在本地 Docker Desktop 实跑（8 容器：Prometheus 两个 target up、12 条规则 health=ok、Grafana datasource 查询有数据、Jaeger 跨服务 trace 同一 traceId、`McpServiceDown` pending→firing→清除），详见 `P0_OPTIMIZATION_NOTES.md` 第二十二章；GitHub 托管 runner 上的手动 `Docker Smoke` workflow 已实跑（2026-12-22：首次 run `51033715293` 失败于 compose config——clean checkout 缺 gitignored `.env`；workflow 在校验前 `cp .env.example .env` 后，run `51037139713` 成功，约 6m06s，build 5m34s，非 root/HEALTHCHECK/compose config/非 root import 全通过）。

> 2026-12-22 监控 overlay 实跑补充（本地 Docker Desktop Linux engine，8 容器）：修复 ① 跨服务 trace 断链（MCP SDK 后台任务丢失 ContextVar；改走 JSON-RPC `_meta` + FastMCP 原生 `request_ctx.meta`，移除服务端 `TraceContextMiddleware` 与 httpx hook）；② Grafana provisioning datasource 未写 `uid`，与 dashboard 写死的 `Prometheus` 不一致导致面板报 Data source not found（补 `uid: Prometheus`）。顺带发现：`agent-mcp` 停机约 96s 期间两个 uvicorn worker 退出并由 supervisor 重启（`/readyz` 间歇 503），该问题已在同日 P10.2 通过 owner 任务隔离修复并实测（停 MCP 时 worker PID 不变、恢复后自动重连）；`HighHttpLatencyP95` 5s 阈值对非流式 `/chat` 过于敏感，已在同日 P10.3 修复指标口径并分路由调阈（`HighHttpLatencyP95` 排除 `/chat`/`/chat/stream` 保持 5s；新增 `HighChatLatencyP95` 30s 与 `HighStreamFirstTokenP95` 20s；新增 `rag_stream_first_token_seconds` 真实首 token 指标；规则 12→14；面板按路由/流式首包拆分）。

> 多 worker 部署时若需聚合指标：在启动 Python 之前设置 `PROMETHEUS_MULTIPROC_DIR`（目录需存在/可写并在启动前清空），`/metrics` 会用 `MultiProcessCollector` 聚合各 worker 的 mmap 指标文件。

好处：**改代码不用 rebuild**。改完 `rag_api/api_agent.py` 只要：

```bash
docker compose restart agent-api
```

改 `docs/` 或 `faiss_index/` 也是 restart 就行，不用 build。

**收尾（生产冻结）时**：把 `rag_api`、`mcp_test`、`rag_core`、`docs`、`faiss_index` 这几个挂载注释掉，重新 `docker compose build`，镜像就是自包含的。

## 接口

| 方法 | 路径 | 鉴权 | 限流 | 说明 |
|---|---|---|---|---|
| GET | `/` | 否 | 否 | 健康检查（静态） |
| GET | `/healthz` | 否 | 否 | 存活探针（进程能响应即 ok） |
| GET | `/readyz` | 否 | 否 | 就绪探针：Agent/MCP 不可用返回 503；MySQL/Redis 只报告不阻断 |
| GET | `/demo` | 否 | 否 | 同源演示页（`client.html`） |
| GET | `/metrics` | 可选（`METRICS_TOKEN`） | 否 | Prometheus 文本格式指标；设置 `METRICS_TOKEN` 后需 `Authorization: Bearer <token>` |
| POST | `/chat` | ✅ Bearer token | 20/分钟 | 普通对话（thread_id 必填） |
| POST | `/chat/stream` | ✅ Bearer token | 20/分钟 | 流式对话（SSE） |
| GET | `/history` | ✅ Bearer token | 否 | 查看对话历史（只返回**自己租户**的记录） |
| POST | `/feedback` | ✅ Bearer token | 20/分钟 | 反馈（`rating`: `up`/`down`，可带 question/answer/comment） |

### 鉴权格式

所有需要鉴权的接口，请求头里带：

```text
Authorization: Bearer <API_KEY>
```

- 不带 → 401 `{"detail": "缺少 Authorization 头"}`
- 格式不对 → 401 `{"detail": "Authorization 格式错误..."}`
- token 不对 → 403 `{"detail": "API Key 无效"}`
- token 正确 → 正常返回

**多租户**：`API_KEYS` 支持逗号分隔的多个 key，**每个 key 是一个独立租户**：

- 鉴权通过后返回的是该 key 对应的租户 id（`sha256(key)[:16]`），**不是 key 本身**
- 记忆（LangGraph checkpointer）按 `"{租户}:{thread_id}"` 命名空间隔离——同一个 `thread_id` 在不同 key 下互不影响
- 对话历史（MySQL）带 `owner` 列，`/history` 只返回 `owner = 当前租户` 的记录

> 只有单个 `API_KEY` 时，所有持有者同属一个租户——真隔离需要一 key 一人。

### 限流格式

按租户（API Key）限流，默认 20 次/分钟。超限返回：

```json
{"detail": "请求过于频繁，每分钟最多 20 次，请稍后再试"}
```

限流配额通过环境变量 `RATE_LIMIT_PER_MINUTE` 配置。**Redis 不可用时放行**（fail-open），限流不会成为新的单点故障。

### 请求示例

```bash
# 普通对话（带鉴权 + thread_id 区分会话）
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-secret-key-here" \
  -d '{"message": "MCP 是什么？", "thread_id": "user_001"}'

# 流式对话
curl -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-secret-key-here" \
  -d '{"message": "MCP 是什么？", "thread_id": "user_001"}'

# 查看历史（需要鉴权；只返回自己租户的该 thread_id 的记录）
curl "http://127.0.0.1:8000/history?thread_id=user_001" \
  -H "Authorization: Bearer your-secret-key-here"
```

### 多轮对话演示

```bash
# 第一轮
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-secret-key-here" \
  -d '{"message": "MMR 是什么？", "thread_id": "test_001"}'

# 第二轮（用代词指代）
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-secret-key-here" \
  -d '{"message": "它和普通相似度检索有什么区别？", "thread_id": "test_001"}'

# 重启服务后再问，仍能理解"它"指 MMR
# docker compose down && docker compose up -d 后依然成立（checkpoints volume 持久化）
```

### SSE 事件协议与演示页

`/chat/stream` 返回 `text/event-stream`，按事件类型下发：

```text
event: token
data: {"text": "根据现有资料，"}

event: tool
data: {"name": "search_knowledge", "calls": 1, "empty": false}

event: citations
data: {"items": [{"source": "notes/01.md", "chunk_id": "0123456789abcdef", "ref": "notes/01.md#0123456789abcdef", "cited": true}], "invalid_refs": []}

event: done
data: {"thread_id": "user_001", "elapsed_ms": 1234.5}

# 出错时：
event: error
data: {"error": "服务暂时不可用，请稍后再试"}
event: done
data: {"thread_id": "user_001", "elapsed_ms": 12.3, "error": true}
```

- `/chat` 非流式响应为 `{"reply": "...", "thread_id": "...", "citations": [...], "invalid_citations": [...]}`。系统提示要求回答在结论后用 `[source#chunk_id]` 标注来源；`citations[*].cited` 表示回答正文是否显式引用了该检索结果，`invalid_citations` 是回答里出现但不在本轮检索结果中的引用。
- 演示页：服务启动后打开 `http://127.0.0.1:8000/demo`（或本地直接打开 `rag_api/client.html`），填写 API 地址、API Key、thread_id 即可流式对话、查看引用并提交 `up/down` 反馈；支持「加载历史」查看 `thread_id` 的多轮上下文。
- 反馈回流：`python scripts/export_feedback_badcases.py --rating down --limit 100 --output eval/output/feedback_badcases.jsonl` 把差评导出为待人工复核的 bad case JSONL。
- 反馈接口示例：

```bash
curl -X POST http://127.0.0.1:8000/feedback \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-secret-key-here" \
  -d '{"thread_id":"user_001","rating":"down","question":"...","answer":"...","comment":"资料不足"}'
```

## 环境变量

复制 `.env.example` 为 `.env`，填写：

```env
OPENCODE_API_KEY=oc_sk_xxx
DEEPSEEK_BASE_URL=https://opencode.ai/inference/go/openai/v1
AGENT_MODEL=deepseek-v4.1-flash
OPENCODE_REASONING_EFFORT=none
QUERY_REWRITE_MODEL=deepseek-v4.1-flash
SUFFICIENCY_MODEL=deepseek-v4.1-flash
MYSQL_PASSWORD=your_mysql_password
API_KEY=your-secret-key-here
RATE_LIMIT_PER_MINUTE=20
```

> **OpenCode Go 接入说明**：`DEEPSEEK_*` 是沿用下来的变量名，实际可指向任意 OpenAI 兼容 Chat Completions 端点；当前示例用 OpenCode Go（`https://opencode.ai/inference/go/openai/v1`，模型 `deepseek-v4.1-flash`，支持 tools/1M context）。OpenCode Go 网关要求自定义 `User-Agent` 与 `x-opencode-session`（缺失会返回 `400 MissingSessionID`），`rag_core/llm.py` 用 httpx request event hook 自动注入：`User-Agent: rag-agent-service/1.0`，`x-opencode-session` 按当前租户线程映射（非 ASCII/含空格线程标识取 SHA-256 前 32 位）；评估/生成脚本共用同一客户端构造器。API Key（`oc_sk_...`）填到项目根目录 `.env` 的 `OPENCODE_API_KEY=`；`DEEPSEEK_API_KEY` 仅作为旧变量回退。独立变量名可避免系统里残留的旧 `DEEPSEEK_API_KEY` 环境变量（优先级高于 `.env`）把新 key 顶掉。OpenCode Go 上 `deepseek-v4.1-flash` 默认开启 reasoning：主 Agent 由 `OPENCODE_REASONING_EFFORT` 控制（默认 `none`，防止多轮工具调用循环/耗尽 `max_tokens`，需要深度思考可设 `low/high/max`）；judge/改写/充分性/测试集生成等结构化辅助任务固定发 `reasoning_effort: none`（仅 OpenCode Go 端点），避免 `reasoning_content` 占满 `max_tokens` 导致 `content` 为空。如切回 DeepSeek 官方，只需改 `DEEPSEEK_BASE_URL`、模型名与 key 变量，`reasoning_effort` 自动不发。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `OPENCODE_API_KEY` | — | **推荐填写**：LLM API 密钥（OpenCode Go 填 `oc_sk_...`）；优先于 `DEEPSEEK_API_KEY` 且不受旧系统环境变量覆盖 |
| `DEEPSEEK_API_KEY` | — | 旧变量名兼容回退（仅当 `OPENCODE_API_KEY` 为空时使用） |
| `DEEPSEEK_BASE_URL` | — | OpenAI 兼容 API 地址（OpenCode Go：`https://opencode.ai/inference/go/openai/v1`；DeepSeek 官方：`https://api.deepseek.com/v1`） |
| `OPENCODE_REASONING_EFFORT` | `none` | 仅 OpenCode Go 生效：主 Agent 的 `reasoning_effort`（`none` 关闭 reasoning；可设 `low/high/max`） |
| `ANSWER_MODEL` | `deepseek-chat` | 端到端评估的回答模型（可选；OpenCode Go 示例配置为 `deepseek-v4.1-flash`） |
| `JUDGE_MODEL` | `deepseek-chat` | LLM-as-judge 模型（可选；评估脚本建议换不同家族模型降低自评偏好，OpenCode Go 示例 `gpt-6-luna`） |
| `JUDGE_API_KEY` | 复用 `DEEPSEEK_API_KEY` | judge 的 API key（可选） |
| `JUDGE_BASE_URL` | 复用 `DEEPSEEK_BASE_URL` | judge 的 base URL（可选） |
| `MYSQL_PASSWORD` | `root123` | MySQL 密码 |
| `API_KEY` | `dev-key-change-me` | 接口鉴权用的 Bearer token（单租户） |
| `API_KEYS` | — | 逗号分隔的多个 key，每个 key 一个独立租户；设置后优先于 `API_KEY` |
| `APP_ENV` | `development` | `production` 下拒绝默认 key 启动且 CORS 禁止 `*` |
| `CORS_ORIGINS` | `http://localhost:8000,http://127.0.0.1:8000` | CORS 允许来源（逗号分隔；production 必须显式白名单） |
| `MAX_MESSAGE_CHARS` | `8000` | 单条用户消息最大长度（超出返回 422） |
| `HISTORY_TRIGGER_MESSAGES` | `20` | 历史消息达到该数时触发摘要压缩 |
| `HISTORY_KEEP_MESSAGES` | `10` | 摘要后保留最近多少条消息（必须小于触发阈值） |
| `MYSQL_POOL_SIZE` | `5` | MySQL 连接池最大连接数（aiomysql，池懒加载） |
| `RATE_LIMIT_PER_MINUTE` | `20` | 每分钟限流配额（按租户计） |
| `AGENT_MODEL` | `deepseek-chat` | Agent 使用的对话模型（OpenCode Go 示例：`deepseek-v4.1-flash`） |
| `RECURSION_LIMIT` | `12` | Agent 最大递归步数（完整中间件栈下容纳 2 轮工具调用 + 最终回答） |
| `AGENT_MAX_TOOL_ROUNDS` | `2` | 单轮最多允许几轮带 tool_calls 的模型回复；超出由 `ToolRoundGuardMiddleware` 收束；需满足 `4*AGENT_MAX_TOOL_ROUNDS+4 <= RECURSION_LIMIT`（默认 2/12） |
| `MAX_TOKENS` | `2000` | 单次生成最大 token 数 |
| `ENABLE_QUERY_REWRITE` | `1` | 置 `0` 关闭多轮 query rewrite（无历史/首轮自动跳过） |
| `QUERY_REWRITE_MODEL` | 复用 `AGENT_MODEL` | 查询改写模型 |
| `QUERY_REWRITE_TIMEOUT` | `5` | 查询改写超时（秒），超时回退原问题 |
| `ENABLE_SUFFICIENCY_CHECK` | `0` | 置 `1` 开启回答层充分性检查（工具返回资料后二次判断；默认关闭，待评估校准） |
| `SUFFICIENCY_MODEL` | 复用 `AGENT_MODEL` | 充分性检查模型 |
| `SUFFICIENCY_TIMEOUT` | `5` | 充分性检查超时（秒），超时/报错 fail-open 放行 |
| `OTEL_TRACING_ENABLED` | `0` | 置 `1` 开启 OpenTelemetry OTLP 追踪（需安装 SDK，默认关闭） |
| `OTEL_SERVICE_NAME` | `rag-agent` | 追踪 service.name |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://localhost:4318/v1/traces` | OTLP HTTP 导出地址（monitoring overlay 指向 Jaeger） |
| `METRICS_TOKEN` | — | 可选；设置后 `/metrics` 需要 `Authorization: Bearer <METRICS_TOKEN>`（Prometheus 抓取需同步配置鉴权） |
| `PROMETHEUS_MULTIPROC_DIR` | — | 多 worker 指标聚合目录（需在启动 Python 前设置并清空；compose 中为 `/tmp/prometheus_multiproc`） |
| `MCP_URL` | — | MCP 独立服务地址（如 `http://mcp-rag:8001/mcp`，`streamable_http`）；不设则用本地 stdio 子进程 |
| `MCP_AUTH_TOKEN` | — | 可选；设置后 `mcp-rag` 的 `/mcp` 需要 `Authorization: Bearer <token>`，API 连接时自动附带；空=不启用鉴权（`/healthz` `/metrics` 始终免鉴权） |
| `MCP_RATE_LIMIT_PER_MINUTE` | `60` | MCP 服务边界限流（仅 `/mcp`，启用鉴权时按 token sha256 摘要分桶，否则按 client host；`0` 关闭） |
| `CHECKPOINTER_BACKEND` | `sqlite` | `sqlite`（本地单进程）或 `postgres`（多 worker，需 `POSTGRES_DSN`；compose 默认 postgres） |
| `POSTGRES_DSN` | — | Postgres 连接串（`postgresql://user:pass@host:5432/db`）；`CHECKPOINTER_BACKEND=postgres` 时必填 |
| `CHECKPOINT_TTL_DAYS` | `30` | thread 最后活跃超过 N 天删除其 checkpoints/writes（`0` 关闭） |
| `CHECKPOINT_CLEANUP_INTERVAL_MINUTES` | `60` | 后台清理周期（分钟） |
| `RAG_RECALL_K` | `20` | 混合检索粗排召回候选数；2026-12-21 扫描：30 使 chunk any +2.2pp（p=0.064）但 rerank 约 1.6×，默认保持 20 |
| `RAG_QUERY_PREFIX` | 空 | Query 侧 embedding 指令前缀；2026-12-21 实测 BGE 中文官方前缀使候选召回 -1.1pp、正样本空检索 0.4%→3.0%，保持空 |
| `RAG_FINAL_K` | `5` | 精排后返回条数（漏斗实验：3→5 使 chunk any +9.0pp） |
| `RAG_MIN_RERANK_SCORE` | `0.45` | 可答性门控：reranker top-1 分数低于此值视为资料不足；`off` 关闭 |
| `RAG_RERANK_MAX_LENGTH` | `512` | Reranker 输入截断长度（token） |
| `RAG_ENABLE_RERANK` | `1` | 置 `0` 关闭精排，直接返回粗排 Top-K |
| `RAG_RERANK_CONCURRENCY` | `1` | Rerank 同时推理数量上限（CPU 核少建议 1） |
| `RAG_RETRIEVAL_CACHE_SIZE` | `256` | 精确 query 检索缓存条数（LRU，`0` 关闭） |

**Docker 容器额外环境变量**（由 docker-compose.yml 注入）：

| 变量 | 值 | 说明 |
|---|---|---|
| `MYSQL_HOST` | `mysql` | 容器内用服务名，不用 localhost |
| `REDIS_HOST` | `redis` | 容器内用服务名，本地开发用 `localhost` |
| `REDIS_PORT` | `6379` | Redis 端口 |
| `HF_HOME` | `/home/app/.cache/huggingface` | 模型缓存目录 |
| `HF_ENDPOINT` | `https://hf-mirror.com` | 国内镜像 |
| `HF_HUB_OFFLINE` | `1` | 离线模式 |
| `TRANSFORMERS_OFFLINE` | `1` | 离线模式 |
| `DATA_DIR` | `/app/data` | SQLite 回退模式 checkpoints 目录（compose 默认 Postgres） |
| `MCP_URL` | `http://mcp-rag:8001/mcp` | 独立 MCP 服务（streamable-http） |
| `MCP_AUTH_TOKEN` | `${MCP_AUTH_TOKEN:-}` | 同时传给 `mcp-rag` 与 `agent-api`；不设/空=不启用鉴权 |
| `MCP_RATE_LIMIT_PER_MINUTE` | `${MCP_RATE_LIMIT_PER_MINUTE:-60}` | MCP 服务边界限流（仅 `/mcp`） |
| `MCP_TRANSPORT` | `streamable-http` | MCP 服务传输方式（`mcp-rag` 容器；默认 stdio 兼容本地/eval） |
| `MCP_PORT` | `8001` | MCP 服务端口（容器内） |
| `CHECKPOINTER_BACKEND` | `postgres` | compose 默认使用 Postgres checkpointer（多 worker） |
| `POSTGRES_DSN` | `postgresql://agent:...@postgres:5432/agent` | 由 compose 按 `POSTGRES_USER/PASSWORD/DB` 拼装 |
| `UVICORN_WORKERS` | `2` | API worker 数（多 worker 依赖 Postgres checkpointer + `PROMETHEUS_MULTIPROC_DIR`） |
| `API_KEY` | `${API_KEY:-dev-key-change-me}` | 从宿主机 `.env` 读，读不到用默认值 |
| `API_KEYS` | `${API_KEYS:-}` | 多租户 key 列表，从宿主机 `.env` 读 |
| `RATE_LIMIT_PER_MINUTE` | `${RATE_LIMIT_PER_MINUTE:-20}` | 从宿主机 `.env` 读，读不到用默认值 |

## 可观测性

### 结构化日志

所有应用日志为单行 JSON 写 stderr（`rag_core/logging_utils.py`），请求中间件输出示例：

```json
{"ts": "2026-12-16T10:00:00.000+00:00", "level": "info", "event": "http_request", "method": "POST", "path": "/chat/stream", "route": "/chat/stream", "status": 200, "elapsed_ms": 412.3, "request_id": "a1b2c3d4e5f6", "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736"}
```

- `path` 是原始请求路径（便于排查），`route` 是匹配到的路由模板；未匹配路由（404/预检等）在日志里 `route="<unmatched>"`。
- 未捕获异常也会以 `status=500` 记录日志/指标后再抛出，由 FastAPI 返回 500。

### Prometheus 指标（`GET /metrics`）

| 指标 | 类型 | 说明 |
|---|---|---|
| `rag_http_requests_total{method,path,status}` | counter | HTTP 请求计数；`path` 是**路由模板**，未知路径统一为 `<unmatched>`（防标签高基数） |
| `rag_http_request_duration_seconds` | histogram | 请求耗时（流式接口为返回响应头时间） |
| `rag_chat_requests_total{channel}` | counter | 对话请求（json/stream） |
| `rag_stream_first_token_seconds` | histogram | `/chat/stream` 首 token 延迟（TTFT：进入路由到首个 `token` 事件；与 HTTP duration 的响应建立耗时区分） |
| `rag_stream_chunks_total` | counter | 流式 token chunk 数 |
| `rag_tool_round_limit_total` / `rag_tool_round_guard_answered_total` / `rag_tool_round_guard_fallback_total` / `rag_agent_recursion_fallback_total` | counter | 工具轮次护栏触发 / 护栏收束调用给出回答 / 收束回退固定文本 / API 层 GraphRecursionError 兜底降级 |
| `rag_rate_limited_total` / `rag_redis_fail_open_total` | counter | 限流命中 / Redis 降级放行 |
| `rag_query_rewrite_total` / `_changed_total` / `_failed_total` | counter | 多轮改写尝试/生效/失败 |
| `rag_sufficiency_checks_total` / `_insufficient_total` / `_errors_total` | counter | 充分性检查（开启时才有数据） |
| `rag_citations_returned_total` / `rag_invalid_citations_total` | counter | 引用下发 / 回答引用非法来源 |
| `rag_empty_retrieval_total` / `rag_refusal_total` / `rag_no_tool_call_total` | counter | 空检索 / 拒答 / 未调用检索 |
| `rag_feedback_total{rating}` | counter | 用户反馈 |
| `rag_mcp_calls_total{tool}` / `rag_mcp_call_retries_total` / `rag_mcp_call_errors_total` / `rag_mcp_call_duration_seconds` | counter/histogram | API 侧 MCP 代理调用次数 / 重试 / 最终失败 / 耗时 |
| `rag_mcp_tool_calls_total{tool}` / `rag_mcp_tool_errors_total` / `rag_mcp_tool_duration_seconds{tool}` | counter/histogram | **MCP 独立服务**（`mcp-rag:8001/metrics`）工具调用/错误/耗时 |
| `rag_mcp_auth_failures_total` / `rag_mcp_rate_limited_total` | counter | MCP 服务边界 401 鉴权失败 / 429 限流次数（无 label，低基数） |
| `rag_mcp_empty_results_total` / `rag_mcp_results_returned_total` | counter | MCP 服务空检索 / 返回文档数 |

配套文件：`monitoring/prometheus.yml`（两个抓取 job：`rag-agent` 与 `rag-mcp`）、`monitoring/alerts.yml`（14 条：5xx 比例、非 LLM 路由 P95>5s、非流式 `/chat` P95>30s、流式首包 TTFT P95>20s、限流/Redis 降级、空检索率、拒答率、改写失败、非法引用、充分性错误、MCP 错误率/P95/服务不可达）、`monitoring/grafana/dashboards/rag-agent.json`（延迟面板按路由分曲线 + 流式 TTFT p95）。

- 指标注册表带锁：并发首次注册同名指标不会触发 `Duplicated timeseries`。
- 访问保护：设置环境变量 `METRICS_TOKEN` 后，`/metrics` 需要 `Authorization: Bearer <METRICS_TOKEN>`（常量时间比较）；未设置时保持开放（本地/内网默认）。启用后需同步在 Prometheus 抓取配置里加 `authorization`。

### OpenTelemetry 追踪

- `rag_core/tracing.py` 提供可选 tracing：`OTEL_TRACING_ENABLED=1` 时初始化 `TracerProvider` 并通过 OTLP HTTP 导出；未安装 SDK/未开启时自动 no-op，不影响启动。
- 中间件为每个请求创建 `http.request` span（`http.request.method` / `url.path` / `http.response.status_code` / `request.id`），响应返回 `X-Trace-ID`，访问日志同步写入 `trace_id`。
- monitoring overlay 会把 `OTEL_EXPORTER_OTLP_ENDPOINT` 指向 Jaeger 的 OTLP HTTP 端点，可在 Jaeger UI 查看 `/chat` 及下游 span；MCP 子进程 span 尚未接入（见已知不足）。

## 测试

```bash
pip install -r requirements-dev.txt

pytest -m "not integration"   # 单元测试：快，不需要模型
pytest -m integration         # 集成测试：需要本地 HF 模型 + FAISS 索引
pytest                        # 全部
```

| 层级 | 覆盖内容 | 需要模型 |
|---|---|---|
| 单元（`test_auth.py` / `test_api_units.py`） | 鉴权、租户隔离、`/history` 越权、`thread_id` 校验、错误映射、限流（含 fail-open/Retry-After）、生产默认密钥 fail-closed、MySQL 池建表/关闭 | 否 |
| 单元（`test_chunking.py` / `test_eval_metrics.py` / `test_hybrid_search_units.py`） | chunk_id/section_path、重复内容不塌缩、召回/MRR/nDCG/CI | 否 |
| 单元（`test_index_consistency.py` / `test_manifest.py`） | 提交的 FAISS 索引与 docs chunk_id 集合一致；manifest 指纹/模型校验与当前 docs 一致；POSIX 路径排序；manifest 新鲜但索引文件损坏时自动重建 | 否 |
| 单元（`test_search_cache.py`） | 检索缓存命中/LRU、Reranker 并发单例加载、Rerank 并发上限、可答性门控接收/拦截与阈值解析、Query 侧 embedding 前缀只加 query 不加文档 | 否 |
| 单元（`test_stream.py` / `test_health.py`） | SSE 事件协议（token/tool/citations/error/done）、渐进产出、输入校验、MySQL 合并写入、引用解析、`/feedback`、MCP session 重建/并发单飞重连/加载失败回收/ping、MCP HTTP/stdio 连接配置切换、MCP `_meta` trace 上下文注入/调用期透传、MCP session owner 任务隔离与断线恢复、未就绪 ping 触发后台重连、`/chat/stream` 首 token 延迟指标只记一次、MySQL 建表失败重试、演示页反馈面板隐藏规则、健康/就绪探针、请求 ID | 否 |
| 单元（`test_checkpointing.py`） | SQLite/Postgres checkpointer 后端选择与 Settings 校验、UUIDv6 时间序、过期 thread 清理（SQLite 临时库删除 checkpoints/writes） | 否 |
| 单元（`test_tool_guard.py`） | wrap_model_call 工具轮次护栏（轮次计数/历史轮隔离/最终回答放行）、越限后 tools=[] 收束调用基于已有资料回答、收束失败/仍调工具回退固定文本、真实 `create_agent` 循环模型同步/异步收束、完整中间件栈 2 轮在 limit=12 通过、Settings `4×轮次+4 ≤ RECURSION_LIMIT` 校验、`GraphRecursionError` 映射与 `/chat` `/chat/stream` 降级 | 否 |
| 单元（`test_query_rewrite.py` / `test_query_rewrite_api.py`） | 历史格式化/改写消息构造/输出清洗；多轮改写生效、首轮跳过、失败回退、流式使用改写、DB 存原话 | 否 |
| 单元（`test_agent_refusal.py`） | middleware 空检索拒答、历史轮次不误伤、真实 `create_agent` 图跳转（假模型只调 1 次）、非空结果正常作答、流式从 state 兜底拒答、异步充分性拦截/fail-open | 否 |
| 单元（`test_sufficiency.py` / `test_agent_eval_helpers.py`） | 充分性 prompt 构造、JSON 解析（含字符串内花括号/额外文字/空格）与默认值、checker 调用、评估脚本的工具引用/最终回答/拒答判定/Wilson 速率计算 | 否 |
| 单元（`test_observability.py`） | 指标注册表/Prometheus 文本渲染/线程安全、路由模板标签与 `<unmatched>` 聚合、未捕获异常 500 记录、`METRICS_TOKEN` 鉴权、JSON 结构化日志、`/metrics`、CORS 白名单、Settings 生产校验、引用校验、反馈导出 | 否 |
| 单元（`test_llm.py`） | OpenCode Go 客户端适配：session id 规范化（非 ASCII/空格哈希）、自定义 `User-Agent` + `x-opencode-session` event hook、ChatOpenAI/AsyncOpenAI 构造、按租户线程设置并重置 session、`OPENCODE_API_KEY` 优先于旧 `DEEPSEEK_API_KEY`、`reasoning_effort` 仅对 OpenCode Go 生效 | 否 |
| 单元（`test_eval_rejudge.py` / `test_feedback_merge.py`） | 独立 judge 重评一致性统计、三 judge 两两一致率与评估汇总报告提取、引用语义核验解析与汇总、复核反馈转换并并入评估集的校验（approved/金标/去重） | 否 |
| 单元（`test_retrieval_param_sweep.py` / `test_hf_home.py`） | 检索参数扫描的候选重排/门控/阈值扫描纯函数；HF 缓存目录探测优先级（容器路径→仓库 `hf_cache`→用户 HOME→`/root`）与空目录回退 | 否 |
| 单元（`test_mcp_guard.py`） | MCP 边界中间件：空 token 兼容、Bearer 缺失/错误 401 与 `WWW-Authenticate`、`/healthz` `/metrics` 免鉴权且不占配额、固定窗口限流与 `Retry-After`/key 隔离/线程安全/0 关闭、鉴权失败不耗配额、指标累加、API 连接配置仅在设置 token 时附带 Authorization | 否 |
| 集成（`test_search_integration.py`） | 索引加载、元数据、`hybrid_search` 返回数、距离阈值降级、精排开关 | 是 |

当前本地验证：**199 单元 + 4 集成 = 203 passed**（2026-12-23 复核；集成测试需本地模型与索引；2026-12-22 监控 overlay 8 容器实跑 + MCP 停机恢复 + 告警分路由调优 + MCP 鉴权/限流实测见上）。
- 接口测试用**打桩**（假 Agent / 假 MySQL / 假 Redis），不依赖真实 LLM 或数据库
- **CI**：`.github/workflows/ci.yml`，push / PR 时跑 `ruff check .`、`mypy`（17 个运行时模块，含 `rag_core/mcp_guard.py`）、单元测试（集成测试需下载模型，CI 跳过）
- **Docker Smoke**：`.github/workflows/docker-smoke.yml`（手动 `workflow_dispatch`，`permissions: contents: read` + 按 ref `concurrency` 取消重复运行）第一步先用 `cp .env.example .env` 生成占位配置并校验 compose（base + monitoring），再构建镜像、校验非 root uid 10001 / HEALTHCHECK 与非 root import；GitHub 托管 runner 首次 run `51033715293` 在 clean checkout 上因缺 `.env` 失败，修复后 run `51037139713`（2026-12-22，约 6m06s）与加固版 run `51068046044`（约 6m18s）均全步骤 success；本地 `scripts/docker_smoke.py --chat-smoke` 已实测全栈（2026-12-21）
- `rag_core.search` 对 sentence-transformers 做懒加载，没装 torch 时也能导入跑纯函数测试
- 测试用的 API key 固定为 `key_alice` / `key_bob`，不读真实 `.env`

## RAG 评估

> 口径提示：本节数字仅作对外摘要；原始证据以 `eval/output/*.json` 与评估脚本/代码为准，环境变量与默认值以 `rag_api/settings.py`、`.env.example` 为准。历史口径保留在 `P0_OPTIMIZATION_NOTES.md` / `LESSONS_LEARNED.md` 中。

**267 条 v3 测试项**（覆盖 89 篇文档 / 617 chunk），5 种策略对比。新数字来自 `eval/output/retrieval_v3.json`（`k=5`，`final_k=5`，可答性门控 0.45）：

| 策略 | source strict | source relaxed | chunk any | chunk all | candidate@20 | precision | MRR | nDCG@5 | diversity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 普通相似度 | 70.4% | 70.4% | 55.4% | 49.8% | n/a | 0.121 | 0.359 | 0.393 | 4.04 |
| MMR | 60.7% | 61.4% | 40.4% | 33.3% | n/a | 0.083 | 0.288 | 0.293 | 4.41 |
| MMR + 按来源去重 | 66.3% | 67.0% | 39.7% | 32.2% | n/a | 0.079 | 0.285 | 0.287 | **4.94** |
| 混合检索（向量+BM25+RRF） | 73.4% | 74.2% | 59.6% | 53.9% | n/a | 0.128 | 0.406 | 0.436 | 3.96 |
| **混合检索 + Rerank + 可答性门控** | **74.5%** | **74.9%** | **65.5%** | **61.0%** | **77.9%** | **0.141** | **0.494** | **0.516** | 3.55 |
| **随机基线** | **5.3%** | **6.1%** | **0.9%** | — | — | — | — | — | — |

**关键发现**：
- 表格是 `k=5` 的当天结果；非 rerank 策略的指标随 `k` 增大而上升（旧 `k=3` 表格不再直接可比）。可答性门控在本轮拒绝了 26/267 条正样本查询（资料不足 → 空结果），所以上表是「门控后」的部署效果。
- **source 级比 chunk 级高 9.0 个点**（Rerank：74.5% vs 65.5%）——只报 source 会高估真实能力。
- **候选阶段比最终阶段高 12.4 个点**（candidate@20 77.9% vs final@5 65.5%）；漏斗无门控实验里，final@3 59.9% → final@5 68.9%（**+9.0pp**），而门控为了拒答额外付出约 3.4pp 的命中代价。
- **Rerank vs 混合检索**：chunk any **+6.0%**（95% CI +1.5% ~ +10.5%，p=0.009，显著）；source strict **+1.1%**（95% CI -3.4% ~ +5.2%，p=0.659，**不显著**）。同一个改动，不同粒度给出不同结论。
- **Rerank vs 普通相似度**：chunk any **+10.1%**（95% CI +4.9% ~ +15.4%，p<0.001）；source strict +4.1%（p=0.134，不显著）。
- **MMR 在精确匹配任务上吃亏**：chunk any 40.4%，低于相似度 55.4%；但多样性更高（4.41）。
- **多金标确实有影响**：source relaxed 比 strict 高 0.3–1.5 个点；v3 中 11/267（4.1%）的样本在别的 source 有 ≥0.8 的近重复可答块。

**检索漏斗（无门控，rerank 排序；`eval/output/rerank_analysis_v3.json`）**：

| final_k | chunk any | chunk all | source strict | precision | nDCG@k |
|---:|---:|---:|---:|---:|---:|
| 1 | 41.2% | 34.8% | 48.3% | 0.412 | 0.412 |
| 2 | 55.4% | 49.1% | 64.8% | 0.288 | 0.480 |
| 3 | 59.9% | 53.9% | 69.3% | 0.211 | 0.502 |
| **5** | **68.9%** | **64.0%** | **78.3%** | **0.148** | **0.541** |
| 7 | 71.9% | 67.8% | 81.6% | 0.111 | 0.553 |
| 10 | 75.7% | 71.2% | 85.0% | 0.083 | 0.565 |

- 候选 recall@20 = **77.9%**（208/267）；把 `final_k` 从 3 提到 5 是收益/成本最优的一跳（rerank 已给 20 个候选打分，多返回 2 条不增加推理成本，只增加约 2 个 chunk 的上下文）。
- 107 条 miss 中只有 7 条与已命中 chunk 同节相邻 → 邻居/父文档扩展收益上限低，本轮未采用；51/107 的金标其实已在 Top-20 候选里，被精排截断。

### 检索参数扫描（2026-12-21：recall_k × 混合权重 × 门控阈值）

`eval/retrieval_param_sweep.py` 对候选层（267 条 v3 + 40 条手工留出集 + 45 条负样本）与精排层做参数矩阵；精排复用 `rerank_experiment_v3.json` 已有分数、仅多 worker 补算新增 `(query, chunk)` 对。结果在 `eval/output/retrieval_param_sweep_v3.json`，延迟复测在 `eval/output/retrieval_param_latency_v3.json`：

| 配置 | recall_k | 权重 | 候选召回 | chunk any | source strict | 无门控 chunk any | 正样本接受@0.45 | easy FPR | hard FPR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `r20_w70/30`（当前默认） | 20 | 0.7/0.3 | 77.9% | **65.5%** | 74.5% | 68.9% | 90.3% | 0.0% | 10.0% |
| `r30_w70/30` | 30 | 0.7/0.3 | 83.5% | 67.8% | 76.8% | 70.8% | 91.0% | 0.0% | 10.0% |
| `r40_w70/30` | 40 | 0.7/0.3 | 86.9% | 67.8% | 77.5% | 71.2% | 91.8% | 0.0% | 15.0% |
| `r20_w80/20` | 20 | 0.8/0.2 | 77.9% | 65.9% | 74.9% | 69.3% | 90.6% | 0.0% | 10.0% |
| `r20_w60/40` | 20 | 0.6/0.4 | 76.4% | 62.9% | 74.2% | 66.3% | 90.3% | 0.0% | 10.0% |
| `r20_w50/50` | 20 | 0.5/0.5 | 76.8% | 64.4% | 76.8% | 67.0% | 90.6% | 0.0% | 10.0% |

- **`recall_k=30`**：候选召回 +5.6pp，chunk any +2.2pp（+6 条，配对 bootstrap 95% CI 0.0%~+4.5%，p=0.064，未达显著），source strict +2.2pp；留出集 40 条仍是 39/40=97.5%（无退化也无提升）；rerank 延迟约 **1.6×**（同 query 交替复测：k=20 7.17s、k=30 11.63s、k=40 14.62s；绝对耗时受当前主机状态影响，相对倍率同轮可比）。
- **`recall_k=40`**：候选召回继续 +3.4pp，但 v3 chunk any 仍 67.8%（多出的候选不再转化为 top-5 命中），source strict 77.5%；0.45 下 hard FPR 升到 **15.0%（3/20）**，延迟约 2.0× → 不划算。
- **权重**：0.7/0.3 的 chunk any 最高；0.8/0.2 只 +0.4pp（噪声）；0.6/0.4 显著变差（-2.6pp，p<0.001）；0.5/0.5 以 chunk any -1.1pp 换 source strict +2.2pp（粒度 trade-off，不采用）。
- **结论**：保持默认 `RAG_RECALL_K=20`、权重 0.7/0.3、门控 0.45；追求质量可设 `RAG_RECALL_K=30`（若切换需重新做阈值标定：目标规则点从 0.46 移到 0.54；0.45 下 hard FPR 仍为 10%）。`recall_k=10` 候选召回仅 68.9%，不建议再降。父子文档 / chunk size 实验尚未做。

### Query 侧 BGE 指令前缀实验（2026-12-21，负结果）

`eval/query_prefix_experiment.py`（结果 `eval/output/query_prefix_v3.json`，`recall_k=20`、词/向量权重 0.7/0.3）：只给 query 侧 embedding 加 BGE 中文官方指令「为这个句子生成表示以用于检索相关文章：」，文档索引与金标完全不动：

| 变体 | v3 候选召回 | v3 候选 source | 正样本距离门控空结果 | 负样本距离拦截空结果 | 留出集候选召回 |
|---|---:|---:|---:|---:|---:|
| baseline（空前缀） | **77.9%** | **88.8%** | **0.4%** | 55.6% | 100% |
| BGE 指令前缀 | 76.8% | 87.6% | 3.0% | 60.0% | 100% |

- 前缀让候选召回 -1.1pp、候选 source -1.2pp，且正样本空检索从 0.4% 升到 3.0%（距离阈值 0.96 误拦更多正样本）；负样本距离拦截略改善（55.6%→60.0%）。
- 候选召回是精排上界且已经下降，**未继续做精排/未进入父子文档改造**；默认保持 `RAG_QUERY_PREFIX=""`（代码保留可选开关）。说明模型卡“可用指令”不代表在自有中文短问题语料上一定增益。

> **可复现**：
> ```bash
> python eval/eval_retrieval.py \
>   --test-set eval/test_set_v3_gold.json --k 5 --bootstrap 2000 \
>   --json eval/output/retrieval_v3.json
>
> # 漏斗 + reranker 分数门控标定（4 worker 并行，约 7 分钟）
> python eval/rerank_experiment.py --workers 4 \
>   --output eval/output/rerank_experiment_v3.json
> python eval/analyze_rerank.py \
>   --experiment eval/output/rerank_experiment_v3.json \
>   --threshold 0.45 --output eval/output/rerank_analysis_v3.json
>
> # 检索参数扫描（复用 rerank 分数缓存；可加 --skip-rerank 只跑候选层）
> python eval/retrieval_param_sweep.py --workers 4 \
>   --score-cache eval/output/retrieval_param_scores_v3.json \
>   --output eval/output/retrieval_param_sweep_v3.json
> python eval/retrieval_param_sweep.py --latency-only \
>   --configs r20_w70/30,r30_w70/30,r40_w70/30 --latency-sample 6 \
>   --output eval/output/retrieval_param_latency_v3.json
>
> # Query 侧 BGE 指令前缀实验（候选层；--rerank 可继续精排）
> python eval/query_prefix_experiment.py --output eval/output/query_prefix_v3.json
> ```

### 端到端评估（80 正 + 20 负）

`eval/eval_e2e.py` 跑“检索 + 生成 + LLM-as-judge”。**当前口径（v2，2026-12-20 复跑）**：回答模型 `deepseek-v4.1-flash`、独立 judge `gpt-6-luna`（非 DeepSeek 家族）、辅助请求 `reasoning_effort=none`、澄清后的 `JUDGE_PROMPT`；结果在 `eval/output/e2e_v2_summary.json`（`final_k=5` + 可答性门控 0.45）

| 指标 | 值 | 95% CI |
|---|---:|---|
| 可回答问题 n | 80 | — |
| 实际作答 | 63 | — |
| 有效拒答（资料不足） | 17（21.3%） | — |
| 其中：空检索（门控/距离拦截） | 12 | — |
| faithfulness（作答项） | **98.4%**（62/63） | 91.5% ~ 99.7% |
| relevance（作答项） | **96.8%**（61/63） | 89.1% ~ 99.1% |
| unsupported claim rate | 1.6%（1/63） | 0.3% ~ 8.5% |
| 负样本拒答准确率 | **100.0%**（20/20） | 83.9% ~ 100% |
| 负样本空检索（门控/距离拦截） | 19/20 | — |

**2×2 交叉表（检索命中 × 回答忠实）**：

| | faithful=True | faithful=False |
|---|---:|---:|
| retrieval_hit=True | 42 | 1 |
| retrieval_hit=False | 20 | 0 |

**怎么读这组数**：
- 新模型/独立 judge 下不再是 100% 上界：63 条作答中 62 条忠实、61 条相关，1 条 `retrieval_hit=True` 但回答不被判忠实；20 条检索未命中 gold 的回答仍被判忠实（可能命中近重复/等价 chunk 或基于其他检索块，faithfulness ≠ correctness）。
- 作答 63 / 拒答 17，其中 12 条正样本因空检索被门控拒答；负样本 19/20 被检索层直接拦截，拒答正确率 100%。
- **历史口径（v1，旧 `deepseek-chat` 回答+judge，`eval/output/e2e_summary.json`）**：60 作答 / 20 拒答、faithfulness 100%（60/60）、relevance 100%；保留作为历史对比，不再作为当前对外口径。
- 端到端是直接 RAG 链路，不含 MCP 工具选择、多轮改写与 Agent 循环；后三者见下方。

**延迟（本机 CPU，v2 实测；本轮机器负载下检索较慢）**：检索 P50 7.6s / P95 9.2s（同一脚本此前空闲时段 P50 约 2.0s，CPU 负载/热节流影响大）；生成 P50 1.4s；judge P50 1.3s。

> **可复现**：
> ```bash
> python eval/eval_e2e.py \
>   --test-set eval/test_set_v3_gold.json \
>   --negatives eval/negatives.json eval/negatives_hard.json \
>   --answerable 80 --negative 20 --seed 42 --concurrency 3 \
>   --jsonl eval/output/e2e_v2.jsonl --summary eval/output/e2e_v2_summary.json
> ```

### 多轮 query rewrite 评估（40 条）

`scripts/generate_multiturn_testset.py` 用 DeepSeek 从 v3 测试项生成 **40 条多轮样本**：每条含前置 `history`（user/assistant 一轮）和依赖上下文的 `followup_question`（必须含指代/省略，如“那它为什么……”），并保留原独立问题为 `resolved_query` 及原金标。**新口径（v2，2026-12-20 复跑）**：改写模型 `deepseek-v4.1-flash`、`reasoning_effort=none`、澄清后的辅助 prompt；结果在 `eval/output/multiturn_v2_summary.json` / `multiturn_v2.jsonl`（`final_k=5`、门控 0.45）：

| 检索查询 | 命中率（chunk any） | 95% CI |
|---|---:|---|
| raw 追问（单独检索） | **37.5%**（15/40） | 24.2% ~ 53.0% |
| 改写后独立查询 | **85.0%**（34/40） | 70.9% ~ 92.9% |

- **配对 bootstrap**：改写后 - raw = **+47.5%**（95% CI +32.5% ~ +62.5%，p<0.001）。
- 结构：both=15，only_raw=0，only_rewritten=19，neither=6；改写 API 失败 0 次，40/40 条都产生改写；空检索 15→2；与旧 v1（`deepseek-chat`）结果一致。
- **怎么读**：这证明“多轮指代直接检索会大幅退化、改写能补回来”；它只评估检索命中，不评估改写后的最终回答质量；测试集与改写出自同一模型家族，存在生成偏置；样本 40 条，CI 仍宽（±13~15pp）。旧 v1 文件（`multiturn_v1_*`）保留为历史口径。

> **可复现**：
> ```bash
> python scripts/generate_multiturn_testset.py \
>   --input eval/test_set_v3_gold.json \
>   --output eval/multiturn_test_set_v1.json --n 40 --seed 42
> python eval/eval_multiturn.py \
>   --test-set eval/multiturn_test_set_v1.json \
>   --jsonl eval/output/multiturn_v2.jsonl \
>   --summary eval/output/multiturn_v2_summary.json
> ```

### Agent 全链路评估（`eval/eval_agent.py`）

之前的端到端评估是「直接 RAG 链路」；`eval/eval_agent.py` 改为跑**真实 MCP + Agent + middleware + 多轮 rewrite**，覆盖：

- **单轮正样本**（默认 20）：`tool_called`、从 ToolMessage 的 `[source#chunk_id]` 解析出的 `retrieval_hit`、`refused`/`answered`、LLM judge `faithful/relevant`；
- **单轮负样本**（easy 10 + hard 20）：`refused`、`refusal_correct`、空检索比例、工具调用率；
- **多轮样本**（默认 10，来自 `multiturn_test_set_v1.json`）：用 `InMemorySaver` + `aupdate_state` 预置 history，再走 `resolve_query` 改写进入 Agent，统计改写变化/命中/回答/拒答；
- 支持 `--sufficiency` 开启回答层充分性检查（默认关闭），`--no-sufficiency`、`--no-rewrite` 做消融；输出逐条 JSONL + 汇总 JSON（Wilson CI）。

#### 全量结果（v2 当前口径：新模型 + 澄清 prompt + 工具护栏，60 条）

主模型 `deepseek-v4.1-flash`（`OPENCODE_REASONING_EFFORT=none`）、独立 judge `gpt-6-luna`、澄清后的 `SYSTEM_PROMPT`/`JUDGE_PROMPT`、`ToolRoundGuardMiddleware(2)`（越限后 `tools=[]` 收束作答，失败回退固定文本）+ `RECURSION_LIMIT=12`。结果在 `eval/output/agent_eval_v2.jsonl` / `agent_eval_v2_summary.json`：

| 分组 | n | 关键指标 | 95% CI |
|---|---:|---|---|
| 单轮正样本 | 20 | tool_called **100%**、answered **100%**、retrieval_hit **70.0%**、faithful **90.0%**（18/20）、relevant **100%**（20/20） | hit 48.1%~85.5%；faithful 69.9%~97.2%；relevant 83.9%~100% |
| easy 负样本 | 10 | empty_retrieval **100%**、refused **100%**、refusal_correct **100%** | 72.2%~100% |
| hard 负样本 | 20 | empty_retrieval **65.0%**（13/20）、refused **100%**、refusal_correct **100%** | empty 43.3%~81.9% |
| 多轮样本 | 10 | rewrite_changed **100%**、tool_called **100%**、retrieval_hit **80.0%**、answered **100%**、faithful/relevant **100%**（10/10） | hit 49.0%~94.3%；faithful/relevant 72.2%~100% |
| 延迟 | 60 | 本轮与 seed7/消融并行跑，均值 18.0s / 最大 48.2s（CPU 争用；勿与单跑 10.7s 直接比） | — |

- **errors 0**（60 条全部正常落盘）。
- **占位引用 0 条**（v1 为 7 条/22 个引用）；澄清 `SYSTEM_PROMPT` 后全部输出真实 source 路径。
- **护栏**：本轮 seed42/seed7 基线均未触发（模型正常 2 轮内完成）；v2 `--sufficiency` 中触发 1 次并成功走 `tools=[]` 收束调用给出回答（无固定提示回退）。历史 v2（固定提示版护栏）pos-18 触发时给出固定文本、judge relevant=False；现在的收束调用专门改善这一点，回退分支由单测覆盖。
- **历史对比（v1，澄清 prompt 与护栏前，`agent_eval_v1_*`）**：正样本 hit 65.0%、faithful 95.0%、relevant 100%；多轮 hit 80%、answered 90%、faithful/relevant 100%；硬负样本 empty 55%。旧结果保留作历史。

#### 消融与 seed 方差（v2 口径）

| 变体 | 正样本（20） | hard 负样本（20） | 多轮（10） | errors |
|---|---|---|---|---|
| 基线 seed=42 | tool 100%、hit 70.0%、faithful 90.0%、relevant 100% | empty 65.0%、拒答/正确 100% | rewrite_changed 100%、hit 80.0%、refused 0%、answered 100%、faithful/relevant 100% | 0 |
| 基线 seed=7 | tool 100%、hit 65.0%、faithful 90.0%、relevant 100% | empty 65.0%、拒答/正确 100% | rewrite_changed 100%、hit 90.0%、refused 10%、answered 90%、faithful 88.9%（8/9）、relevant 100% | 0 |
| 基线 seed=13 | tool 100%、hit **55.0%**、refused 20%、answered 80%、faithful 93.8%（15/16）、relevant 100% | empty 55.0%、拒答/正确 100% | rewrite_changed 100%、hit 90.0%、refused 10%、answered 90%、faithful 88.9%、relevant 100% | 0 |
| `--sufficiency` seed=42 | tool 100%、hit 70.0%、refused 0%、faithful 100%、relevant 100% | empty 65.0%、拒答/正确 100% | rewrite_changed 100%、hit 80.0%、refused 10%、answered 90%、faithful/relevant 100% | 0 |
| `--no-rewrite` seed=42 | tool 100%、hit 75.0%、refused 5%（1/20）、answered 95%、faithful 89.5%、relevant 100% | empty 65.0%、拒答/正确 100% | rewrite_changed 0%、hit 70.0%、refused 10%、answered 90%、faithful/relevant 100% | 0 |

- **`--sufficiency`**：没有新增拒答收益（easy/hard 都 100% 拒答；正样本 refused 0%）；正样本 faithful 20/20（基线 18/20）但属单次非确定性；与基线并行跑延迟均值 17.97→18.76s；护栏触发 1 次且 `tools=[]` 收束调用成功。结论：**仍保持默认关闭**。
- **`--no-rewrite`**：多轮 rewrite_changed 0%，retrieval_hit 80%→70%、answered 100%→90%、refused 0%→10%，与 v1 及 40 条离线多轮评估方向一致 → **保留 rewrite**。正样本小差异（refused 1 条）来自非确定性/模型行为，不是开关直接作用。
- **seed 方差（seed 42/7/13）**：answerable hit **70% / 65% / 55%**、faithful 90%/90%/93.8%、relevant 均 100%；easy empty 100%/90%/100%（拒答正确均 100%）；hard empty 65%/65%/55%（拒答正确均 100%）；多轮 hit 80%/90%/90%、answered 100%/90%/90%、faithful 100%/88.9%/88.9%、relevant 均 100%。errors 均 0、占位引用均 0；seed13 护栏触发 2 次（收束调用路径）。n=60（各组 10~20）下 hit 波动 15pp、answered 波动 20pp，CI 仍宽——**单次/单 seed 结果不可过度解读，应按 seed 范围报告**。
- **v1 历史消融**（澄清前，`agent_eval_v1_{sufficiency,norewrite}*`）：`--sufficiency` 无增益且 pos-18 触发 1 次 GraphRecursionError；`--no-rewrite` 多轮 hit 70%/answered 80%；reasoning `none` vs `low` 5 条正样本 hit 2/5→5/5 但 faithful 5/5→4/5、延迟 18.9→32.0s，默认仍 `none`。详见 P0 第十六/十七章。

#### 评估可信度补充：独立 judge / 引用语义核验 / 人工留出集

- **独立 judge 对照（v2，`eval/rejudge_agent_eval.py` → `agent_eval_v2_self_judge_summary.json`）**：同 60 条回答用 `deepseek-v4.1-flash` 重评，与独立 judge `gpt-6-luna` 对比：
  - `context_sufficient`、`relevant`、`refusal_appropriate`、`refused` 一致率均 **60/60（100%）**；`faithful` **58/60（96.7%）**；
  - 独立 judge 更严格：faithful **90.0%（18/20）** vs 自评 **100%（20/20）**（2 条正样本分歧）；
  - 澄清 `JUDGE_PROMPT` 后 `refusal_appropriate` 在“资料足够且正常作答”行不再分歧（v1 为 49/60=81.7%）；
  - **三模型家族对照**（另加 Anthropic `claude-haiku-5-5` 重评，`agent_eval_v2_claude_judge_summary.json`）：两两一致率——gpt↔deepseek faithful 96.7%；gpt↔claude faithful/relevant 98.3%；deepseek↔claude faithful 95.0%、relevant 98.3%；所有配对 context/refusal_appropriate/refused 均 100%。Claude 更严格：answerable faithful **85%**（17/20）、relevant 95%（19/20）；gpt 90%/100%，自评 deepseek 100%/100%。
  - 人工复核 4 条分歧（`agent_eval_v2_manual_spotcheck.json`）：pos-7（1/MRR 反推名次）与 pos-17（2×2 四象限自行推导）Claude/gpt 判不忠实合理，自评偏松；pos-4 Claude 判 relevant=False 过严；pos-15 Claude 指出轻微口径混合、部分成立。
  - 局限：三个模型仍是同一 OpenCode Go 网关/账号下的不同厂商模型，不是外部 API/人工标注。
- **引用语义核验（v2，`eval/verify_citations.py` → `agent_eval_v2_citations_summary.json`）**：
  - 30 条作答行、86 个 `[source#chunk_id]` 引用；独立 judge 判 **84/86（97.7%）** 被原文支撑，2 条不支持（如 pos-7 把 MRR 的“1/MRR 还原名次”说得超出原文）。
  - v2 占位引用 `[source#chunk_id]` **0 条**（v1 7 条/22 个）；`rag_core.citations.normalize_answer_refs` 仍保留按唯一 chunk_id 归一兜底；其余 30 条为拒答/负样本无引用。
- **人工留出集（扩展到 40 条，手工编写）**：`eval/holdout_manual_v2.json`（v1 12 条保留）覆盖更多 docs 主题，不与 v3 测试集共享问题生成流程：
  - 结果 `eval/output/retrieval_holdout_v2.json`：Rerank + 门控 **source strict / chunk any 97.5%（39/40，CI 87.1%~99.6%）**；混合检索/普通相似度 95.0%/92.5%、MMR 85.0%/80.0%、随机基线 source strict 4.7% / chunk any 1.6%。
  - v1（12 条）历史结果 100%（12/12，CI 75.7%~100%）保留 `retrieval_holdout_v1*`。
  - 局限：只评检索、不评回答；40 条 CI 仍不窄，且仍是对同一 docs 语料；作为“非 LLM 生成题干”的补充信号，不替代外部人工留出集。
- **人工抽检**：v1 8 条（`agent_eval_v1_manual_spotcheck.json`）：6 条一致通过；1 条（pos-17）独立 judge 发现自评 judge 漏掉的过度概括；1 条（mt-007）独立 judge rubric 自相矛盾。v2 4 条三-judge 分歧（`agent_eval_v2_manual_spotcheck.json`）见上。
- **综合报告**：`eval/agent_eval_report.py` 把基线、3 个 seed、v2 消融、三 judge 两两一致率与引用语义核验汇总为 `eval/output/agent_eval_v2_report.json`（引用语义核验正式纳入常规报告）。
- **反馈自动回流**：`scripts/merge_reviewed_feedback.py` 支持把复核记录标注 `status=approved` + `gold_chunk_ids` 后并入测试集（校验 chunk_id 属于当前 docs/索引、按 question 去重、默认新文件）；暂无真实复核数据未执行。

> 复现：
> ```bash
> # 基线（v2：新模型 + 澄清 prompt + 护栏）
> python eval/eval_agent.py --positives 20 --negatives-easy 10 --negatives-hard 20 --multiturn 10 \
>   --seed 42 --jsonl eval/output/agent_eval_v2.jsonl --summary eval/output/agent_eval_v2_summary.json
> # 独立 judge 重评对照
> python eval/rejudge_agent_eval.py --jsonl eval/output/agent_eval_v2.jsonl \
>   --judge-model deepseek-v4.1-flash --output eval/output/agent_eval_v2_self_judge.jsonl \
>   --summary eval/output/agent_eval_v2_self_judge_summary.json
> # 引用语义核验
> python eval/verify_citations.py --jsonl eval/output/agent_eval_v2.jsonl \
>   --judge-model gpt-6-luna --jsonl-out eval/output/agent_eval_v2_citations.jsonl \
>   --summary eval/output/agent_eval_v2_citations_summary.json
> # 人工留出集检索评估（v2 40 条）
> python eval/eval_retrieval.py --test-set eval/holdout_manual_v2.json --k 5 --bootstrap 2000 \
>   --json eval/output/retrieval_holdout_v2.json --jsonl eval/output/retrieval_holdout_v2.jsonl
> # 综合报告（含引用语义核验/三 judge 一致率/seed/消融）
> python eval/agent_eval_report.py --baseline eval/output/agent_eval_v2_summary.json \
>   --seed seed42=eval/output/agent_eval_v2_summary.json --seed seed7=eval/output/agent_eval_v2_seed7_summary.json \
>   --seed seed13=eval/output/agent_eval_v2_seed13_summary.json \
>   --ablation sufficiency=eval/output/agent_eval_v2_sufficiency_summary.json \
>   --ablation no_rewrite=eval/output/agent_eval_v2_norewrite_summary.json \
>   --citation-summary eval/output/agent_eval_v2_citations_summary.json \
>   --judge gpt-6-luna=eval/output/agent_eval_v2.jsonl \
>   --judge deepseek-v4.1-flash=eval/output/agent_eval_v2_self_judge.jsonl \
>   --judge claude-haiku-5-5=eval/output/agent_eval_v2_claude_judge.jsonl \
>   --output eval/output/agent_eval_v2_report.json
> ```

### Reranker 延迟基准（本地，无 API）

`eval/benchmark_rerank.py` 用 `rerank_experiment_v3.json` 的候选集（6 条 query × 20 候选）对比后端/配置，结果在 `eval/output/rerank_benchmark_v1.json`：

| 配置 | 每 query 耗时 | 相对基线 | top1 一致 | top5 重合 | 结论 |
|---|---:|---:|---:|---:|---|
| torch threads=14, max_length=512 | **1.447s** | 1.00x | 6/6 | 5.0/5 | 基线（保持默认） |
| torch 14, max_length=384 | 1.428s | 1.01x | 6/6 | 5.0/5 | 文本未触及截断，无收益 |
| torch 14, max_length=256 | 1.528s | 0.95x | 6/6 | 5.0/5 | 无收益 |
| torch 8 / 4 线程 | 2.207s / 2.431s | 0.66x / 0.60x | 6/6 | 5.0/5 | 更慢 |
| ONNX Runtime FP32 | 1.800s | 0.80x | 6/6 | 5.0/5 | 更慢，不采用 |
| ONNX Runtime INT8 | 1.479s | 0.98x | 6/6 | 4.33/5 | 分数漂移（max diff 0.35），不采用 |

结论：保持 torch 默认后端与 `RAG_RERANK_MAX_LENGTH=512`，不切换 ONNX/INT8，现有 `MIN_RERANK_SCORE=0.45` 门控标定继续有效（生产分数未变）；优化重点放在精确 query 缓存与并发上限。复现：

```bash
python eval/benchmark_rerank.py --sample 6 --output eval/output/rerank_benchmark_v1.json
```

## 测试集自动生成

`eval/test_set_v3.json` 里的 267 条测试项由脚本自动生成，v2 保留用于历史对比：

**流程**：
1. 遍历索引 chunk，按 source 分组
2. 每篇文档挑 2 个最长 chunk
3. 调 DeepSeek API 生成 3 个问题，并让模型标注 evidence（哪些 chunk 真正包含答案）
4. 写入 `expected_sources` + `evidence_chunk_ids` + `evidence_coverage_mode`
5. `scripts/label_gold.py` 用 3-gram Jaccard ≥ 0.8 扩展近重复块，生成 `gold_chunk_ids` / `gold_sources`

**脚本**：

```bash
python scripts/generate_testset.py --output eval/test_set_v3.json
python scripts/label_gold.py --test-set eval/test_set_v3.json
```

**成本**：约 ¥0.2–0.5（98 篇 × 1 次 API 调用）

## 阈值标定（两级门控）

检索层有两道串联门控：

1. **向量距离阈值 `MAX_DISTANCE=0.96`**：拦截明显离题的 query；
2. **Reranker 分数阈值 `MIN_RERANK_SCORE=0.45`**：对通过第一道门的候选做精排后，若 top-1 分数仍低于阈值，视为资料不足（返回空结果 → 拒答）。

两者都衡量**检索层是否接受 query**，不是端到端幻觉率。

### 第一级：向量距离阈值（617 chunk，100 正 + 45 负）

| 负样本组 | n | FPR @ 0.96 | 说明 |
|---|---:|---:|---|
| easy（天气/菜谱/电影） | 25 | **4.0%**（1/25） | 明显离题 |
| hard（版本号/新特性/价格） | 20 | **95.0%**（19/20） | 近域但库内没有 |
| combined | 45 | **44.4%**（20/45） | — |

在 100 正 + 45 负上：**Precision 0.833、Recall 1.000、F1 0.909**。F1 最大点是 0.87，但 hard FPR 仍有 60%：**单一距离阈值无法区分“近域但库内没有”的问题**，所以需要第二级 reranker 分数门控。

### 第二级：Reranker 分数门控（267 正 + 45 负）

`eval/rerank_experiment.py` 记录每条 query 的候选与 bge-reranker-base 分数（0~1）；`eval/analyze_rerank.py` 做阈值扫描。选阈值规则：**正样本接受率 ≥ 90% 的前提下，负样本误放行最少**；扫描最优点 0.46，线上取整 0.45（两者都是 241/267 正样本接受、2/45 负样本放行）。

| 指标 | 仅距离阈值 0.96 | + Reranker 门控 0.45 |
|---|---:|---:|
| 正样本接受率 | 99.6%（266/267） | **90.3%**（241/267） |
| easy 负样本 FPR | 4.0%（1/25） | **0.0%**（0/25） |
| hard 负样本 FPR | 95.0%（19/20） | **10.0%**（2/20） |
| combined 负样本 FPR | 44.4%（20/45） | **4.4%**（2/45） |
| final hit@5（chunk any，/267） | 68.9%（184） | 65.5%（175） |

**怎么读**：
- 门控拒绝 26 条正样本，其中只有 6 条在 `k=3` / 9 条在 `k=5` 时本可命中 gold → 付出约 3.4pp 的 chunk hit 代价，换来 hard FPR 95%→10%、easy FPR 4%→0%；接受样本的 hit@5 从 68.9% 提升到条件命中率 **72.6%**。
- Wilson 95% CI：正样本接受率 86.1%~93.3%；combined 负样本 FPR 1.2%~14.8%；hard FPR 2.8%~30.1%（n=20，样本小）。
- 残余漏网 hard 负样本 2 条：`FastAPI 4.0 的路线图是什么？`（0.831）、`RAGAS 0.3 的 faithfulness 指标怎么实现？`（0.632）——说明门控减少但不能消灭“近域但库内没有”，仍需生成/回答层的充分性判断或 graph 拒答分支。
- 关闭方式：`RAG_MIN_RERANK_SCORE=off`；`RAG_ENABLE_RERANK=0` 时没有精排分数，第二级门控自动不生效。
- 阈值是在测试集上标定的，且负样本只有 45 条；属于同分布校准，不代表真实流量分布。

**口径**：
- `FPR = FP/(FP+TN)`：负样本被接受的比例
- `FDR = FP/(TP+FP)`：被接受结果里负样本占的比例，依赖抽样基率
- `1 - precision` 不是“幻觉率”；旧文档的“幻觉率 1%”说法已修正

**复现**：

```bash
# 第一级：向量距离
python eval/calibrate_distance.py \
  --positives eval/test_set_v3_gold.json \
  --negatives eval/negatives.json eval/negatives_hard.json \
  --output eval/output/calibration_v3.json

# 第二级：reranker 分数门控（输出 eval/output/rerank_analysis_v3.json）
python eval/rerank_experiment.py --workers 4 \
  --output eval/output/rerank_experiment_v3.json
python eval/analyze_rerank.py \
  --experiment eval/output/rerank_experiment_v3.json \
  --threshold 0.45 --output eval/output/rerank_analysis_v3.json
```

## 技术栈

- **Agent 编排**：LangChain 1.4 + LangGraph 1.2
- **模型**：DeepSeek（OpenAI 兼容协议）
- **工具协议**：MCP（FastMCP 3.4.8）
- **Embedding**：bge-small-zh-v1.5（512 维，双塔）
- **Rerank**：bge-reranker-base（CrossEncoder）
- **检索**：sentence-transformers + FAISS + BM25 + 加权 RRF
- **鉴权**：Bearer token + FastAPI Depends（多 key 多租户隔离）
- **限流**：Redis 固定窗口（Lua 原子脚本 + `redis.asyncio`）
- **测试**：pytest（单元 + 集成）+ GitHub Actions CI
- **降级**：向量距离阈值（0.96）+ Reranker 分数门控（0.45）
- **记忆持久化**：AsyncSqliteSaver
- **展示层**：MySQL（aiomysql 异步连接池）
- **服务**：FastAPI + Uvicorn
- **部署**：Docker + Docker Compose（多阶段构建，2.51 GB / CONTENT 538 MB）
- **流式**：SSE（`token / tool / citations / error / done` 事件 + 引用下发）

## 设计决策

| 决策 | 原因 |
|---|---|
| 记忆统一到 LangGraph checkpointer | 避免 InMemorySaver + MySQL 双源打架 |
| checkpoints 挂载到宿主机 | `docker compose down` 后记忆不丢 |
| 删掉 Redis 缓存 | 命中率结构性为 0，是负优化 |
| 检索层降级（距离阈值） | 比 Prompt 软约束更可靠 |
| 错误映射为友好提示 | `str(e)` 可能泄漏 API key、路径等 |
| 混合检索加权 RRF | 等权 RRF 实测反而比纯向量差 |
| 抽公共 `hybrid_search` 到 `rag_core/` | 服务端和评估脚本共用一份代码 |
| `MAX_DISTANCE` 标定为 0.96 | 通过距离分布 + PR 曲线；只用于拦截明显离题 query，hard 负样本仍会通过 |
| **chunk_id + section_path** | **稳定 ID 用 source + section + content hash，避免重复内容互相覆盖** |
| **source/chunk 双粒度 + 多金标** | **source 任意块命中会高估，单金标会低估；近重复扩展为 gold_chunk_ids/gold_sources** |
| **端到端 LLM-as-judge** | **检索命中不代表回答忠实；用 2×2 交叉表区分检索问题和生成问题** |
| **评估脚本拆 `main()`** | **可被 pytest 导入，加纯函数单测和索引一致性测试** |
| **API Key 鉴权** | **用 Depends 依赖注入，鉴权逻辑和业务逻辑解耦** |
| **Redis 限流** | **按 API Key 限流，Lua 原子脚本固定窗口 + `redis.asyncio`，fail-open** |
| **检索结果缓存** | **精确 query 缓存（key 含配置），只在重复查询时命中，避免历史聊天缓存命中率为 0 的问题** |
| **索引 manifest** | **docs 指纹 + embedding 模型名；运行时发现不一致自动重建，防静默漂移** |
| **可答性门控** | **距离阈值 + reranker 分数阈值两级判断；阈值由正/负样本标定，不拍脑袋** |
| **final_k 5** | **漏斗实验：候选@20 77.9% → final@3 59.9% → final@5 68.9%（无门控）；rerank 已打分，多返回几条几乎不增计算成本** |
| **Rerank 并发上限** | **CPU 推理线程过多会互相抢核，排队反而更快** |
| **健康探针分开** | **存活（liveness）看进程，就绪（readiness）看核心依赖；MySQL/Redis 非核心不阻断流量** |
| **SSE 事件化** | **按 `token/tool/citations/error/done` 区分事件，引用随答案下发，前端可渐进渲染与展示来源** |
| **反馈接口** | **`POST /feedback` + `feedback` 表按租户存储，bad case 可回流评估集；前端演示页支持一键反馈** |
| **MySQL 异步连接池** | **`aiomysql.create_pool` 懒加载，替换同步 pymysql + `to_thread`；`MYSQL_POOL_SIZE` 可配** |
| **Reranker 基准负结果** | **ONNX/INT8/降 max_length/降线程实测均无收益或分数漂移，保持 torch 默认并记录基准** |
| **pydantic-settings 配置** | **环境变量统一建模与启动期校验（范围/关系/CORS 生产约束），减少分散的 os.getenv** |
| **非 root + HEALTHCHECK + 端口收敛** | **容器以 uid 10001 运行，DB/Redis 只绑 127.0.0.1，镜像自带 /healthz 探针** |
| **可观测性** | **结构化 JSON 访问日志 + `/metrics`（HTTP 延迟直方图、限流/改写/充分性/引用/反馈指标）** |
| **低基数指标标签** | **HTTP 指标 `path` 用路由模板、未知路径聚合 `<unmatched>`，不让任意 URL 撑爆时间序列；未捕获异常也记 500；注册表加锁防并发首次注册冲突** |
| **指标接口保护** | **可选 `METRICS_TOKEN`（Bearer 常量时间比较）；默认开放保持本地/内网抓取零配置** |
| **MCP 故障域** | **并发失败单飞重建（generation 去重）、打开失败回收 session、`/readyz` 用 `send_ping` 探活；避免 N 个请求各重启一次子进程** |
| **MySQL 非核心降级** | **启动期建表失败只告警不阻断；首次访问延迟重试建表，仍失败则由保存侧吞掉/读取侧 503** |
| **索引容错** | **manifest 匹配但 `load_local` 失败（损坏/版本不兼容）自动重建；docs 按 POSIX 相对路径排序消除跨平台顺序差异** |
| **间接提示注入防护** | **系统提示声明工具资料是数据不是指令，忽略资料中要求改规则/泄露提示/调用其他工具的内容** |
| **工具循环护栏** | **wrap_model_call 按单轮 tool_calls 轮数限流（默认 2 轮，需 4×值+4 ≤ `RECURSION_LIMIT`=12）；超出后 tools=[] 收束调用基于已有资料作答，失败才回退固定文本；不新增图节点；API 层 GraphRecursionError 降级 200** |
| **LLM 网关头适配** | **OpenCode Go 等 OpenAI 兼容网关要求自定义 UA 与会话头：httpx event hook + ContextVar 在发请求时注入，ChatOpenAI 与 AsyncOpenAI 共用；会话 id 哈希保证 header-safe** |
| **密钥变量优先级与 reasoning 控制** | **`OPENCODE_API_KEY` 独立变量避免旧系统环境变量覆盖 `.env`；`deepseek-v4.1-flash` 结构化辅助任务固定 `reasoning_effort=none`，主 Agent 由 `OPENCODE_REASONING_EFFORT` 配置（默认 none）** |
| **引用校验 + 反馈回流** | **系统提示要求 `[source#chunk_id]`；API 校验 cited/invalid_citations；`export_feedback_badcases.py` 导出差评** |
| **Prometheus + Grafana + Jaeger 监控栈** | **Prometheus 抓取/告警规则、Grafana 仪表盘预置、Jaeger OTLP 收集器作为可选 compose overlay；多 worker 指标走 MultiProcessCollector** |
| **OpenTelemetry 可选追踪** | **默认 no-op，`OTEL_TRACING_ENABLED=1` 启用；中间件创建 http.request span，返回 X-Trace-ID 并写入 JSON 日志** |
| **mypy + Docker Smoke 门禁** | **CI 的 mypy 扩到全部 17 个运行时模块；手动 workflow 校验镜像非 root/HEALTHCHECK/compose 配置** |
| **Agent 路径拒答** | **工具空结果时 middleware `jump_to=end` 注入固定拒答；非空资料再过 LLM 充分性检查（fail-open）；非空但不足由 system prompt 约束** |
| **回答层充分性** | **reranker 分数门控后仍可能放过 near-domain 资料；生成前用 LLM-as-checker 判资料是否包含关键事实，失败不阻断主流程** |
| **多轮 query rewrite** | **指代/省略改写后才能检索命中（raw 37.5%→改写 85.0%）；有历史才触发、失败回退原问题；线上与评估共用 prompt** |
| **开发期 volume 挂载** | **改代码不用 rebuild，迭代秒级** |
| Docker 多阶段构建 | 镜像从 3.51 GB 降到 2.51 GB（CONTENT 538 MB，2026-12-21 实测） |
| CPU 版 torch | 下载量从 5 GB 降到 600 MB |

## 已知不足

> 口径提示：本节作为对外已知不足汇总；涉及数字/阈值时以 `eval/output/*.json`、代码与配置为准；`PROJECT_NOTES.md` §0.3 与 `CLAUDE.md` §5 为面试/本地导航摘要。

- 语料是项目自述（98 篇笔记/面试题/踩坑故事），测试集也由这些 chunk 生成；v3 的 evidence chunk + 多金标只能修正“同一答案在别的文档”，不能消除“自己考自己”的外部效度问题。
- source 级和 chunk 级要同时报告：source 任意块命中会高估，单金标会低估；两者都不能单独代表真实能力。
- 阈值是检索层接受率，不是端到端幻觉率：一级距离阈值（0.96）实测 easy FPR 4%、hard FPR 95%；叠加二级 reranker 分数门控（0.45）后 combined FPR 4.4%、hard FPR 10%，但正样本接受率降到 90.3%，且仍有 2 条 hard 负样本漏网。
- 检索参数扫描（2026-12-21）显示 `recall_k` 20→30 仅 +2.2pp chunk any（p=0.064，未显著、留出集无变化）且 rerank 约 1.6× 延迟；`recall_k=40` 无额外 chunk 收益、hard FPR 升到 15%、约 2× 延迟；权重调整无正收益 → 默认保持 20 / 0.7/0.3 / 0.45。Query 侧 BGE 指令前缀实测为负结果（候选召回 77.9%→76.8%、正样本空检索 0.4%→3.0%），保持空前缀。检索上限仍是 chunk any 65.5%；父子文档、chunk 大小/overlap 尚未实验。
- 两级门控只 gate 检索，不 gate 生成：返回空时工具说“没有找到”，Agent 仍可能靠先验继续生成；真正拒答需要 graph 分支或回答层充分性检查。
- 第一级距离阈值只看向量 top-1，且在 BM25/RRF 之前判断；关键词强相关但向量距离大的 query 会被提前拒绝。
- 可答性阈值是在 267 正 + 45 负的同分布测试集上标定的（负样本量小）；换语料/换 reranker 需要重新标定。
- Agent 全链路 v2（60 条，新模型 + 澄清 prompt + 工具护栏）按 3 个 seed 报告：seed42/7/13 正样本 retrieval_hit 70%/65%/55%、faithful 90%/90%/93.8%、relevant 均 100%；answered 100%/100%/80%（seed13 2 次护栏收束调用）；easy/hard 负样本拒答 100%（hard empty 65%/65%/55%）；多轮 hit 80%/90%/90%、faithful 100%/88.9%/88.9%；errors 均 0、占位引用均 0。seed 间波动大（hit 55~70%、answered 80~100%），n 小 CI 宽，必须按范围报告。
- 回答层充分性检查默认关闭（`ENABLE_SUFFICIENCY_CHECK=0`）：v2 `--sufficiency` 仍无新增拒答收益（负样本本就 100% 拒答），并行延迟 17.97→18.76s；护栏 1 次触发成功收束；保持默认关闭，若开启需先证明边际收益。
- 多轮 rewrite 每轮有历史时多一次 LLM 调用（首轮跳过）；改写后的查询进入 LangGraph 记忆，MySQL 展示层保存用户原话——两层内容可能不完全一致。
- 多轮评估集 40 条由 LLM 基于同一知识库生成，存在自产自测/生成偏置；v2 已用 OpenCode Go 复跑（与旧 v1 结果一致：37.5%→85.0%），仍同模型族生成/改写。
- LLM-as-judge 已做三模型家族对照（`gpt-6-luna` / `deepseek-v4.1-flash` / `claude-haiku-5-5`）：两两 faithful 一致率 96.7%/98.3%/95.0%，relevant 98.3~100%，context/refusal_appropriate/refused 均 100%；Claude 最严格（answerable faithful 85%、relevant 95%），自评最宽松（100%）；仍同属 OpenCode Go 网关/账号，非外部 API/人工标注。`refusal_appropriate` 澄清 prompt 后一致率由 v1 81.7% 升到 100%。
- MySQL 已切 `aiomysql` 异步连接池（`MYSQL_POOL_SIZE=5`）；历史/反馈仍属展示与采集层，写失败只记日志不影响问答；启动期建表失败不阻断启动，首次访问时重试
- `requirements.lock` 锁定直接依赖版本（含 `torch==2.14.1+cpu`、`langgraph-checkpoint-postgres==3.3.0`、`psycopg[binary]==3.3.10` 及可观测性依赖）；传递依赖仍由 pip 解析，尚未做全量哈希锁定
- 多 worker 依赖 Postgres checkpointer（compose 默认 `UVICORN_WORKERS=2` + `PROMETHEUS_MULTIPROC_DIR`，SQLite 仍仅适合单 worker 本地开发）；过期清理按 `CHECKPOINT_TTL_DAYS` 周期执行（多 worker 并发执行但删除幂等）。MCP 已拆独立 streamable-http 服务（自带 `/metrics`，服务端 span 通过 JSON-RPC `_meta` 接续 API trace）；监控 overlay 已于 2026-12-22 实跑（8 容器，见上）；MCP 已支持可选 Bearer 鉴权与进程内固定窗口限流（默认空 token 兼容本地，生产需配置 `MCP_AUTH_TOKEN`；限流为单 MCP 进程内实现，多副本需共享存储/网关限流；`/healthz` `/metrics` 免鉴权），Grafana 仪表盘未加 MCP 面板；MCP 停机期间请求快速返回 500 友好错误（不排队），恢复由 `/readyz`/ping/下一次请求触发后台重连（owner 任务隔离已保证 API worker 不退出）；延迟告警已按路由分档（非 LLM 5s / `/chat` 30s / 流式首包 20s，基于小样本实测校准，线上需按真实流量继续标定）
- Docker 五容器全栈冒烟已在本地 Docker Desktop（Linux engine）实测通过（2026-12-21，`scripts/docker_smoke.py --chat-smoke`）：镜像 2.51 GB / CONTENT 538 MB、非 root uid 10001、HEALTHCHECK、mysql/redis/postgres/mcp-rag/agent-api 全部 healthy、agent-api `--workers 2` + `PROMETHEUS_MULTIPROC_DIR` 两份 worker mmap 聚合、真实 `/chat`/`/chat/stream`（SSE token/done）/MySQL `/history`/`/feedback`、Postgres checkpointer 写入与重启持久化、MCP 独立服务 `/healthz` `/metrics`（`rag_mcp_tool_calls_total`）与 API 侧 `rag_mcp_calls_total`、Postgres 过期 thread 清理实测；GitHub 托管 runner 的 `Docker Smoke` 已于 2026-12-22 实跑成功（run `51037139713`，见上；监控 overlay 亦已在本地实跑）
- `mypy` 已覆盖 17 个运行时模块（`rag_api/api_agent.py`、`rag_api/settings.py`、全部 `rag_core/*.py` 含 `checkpointing.py`/`mcp_guard.py`、`mcp_test/mcp_rag_server.py`）；`eval/`、`scripts/`、`tests/` 仍不在 mypy 目标内
- `/metrics` 可通过 `METRICS_TOKEN` 加 Bearer 鉴权（默认未设置=开放），`/demo` 仍是公开静态页，生产需反代/隔离；Grafana 默认密码仍需修改
- SSE 协议已从旧版 `data: {"text"}` + `[DONE]` 改为具名事件（`token/tool/citations/error/done`），旧客户端需要同步适配
- 线上引用校验只能发现“回答引用了不存在的来源”或占位引用，不能保证每条结论都被引用或引用与结论语义一致；离线 `eval/verify_citations.py` v2 的 86 个引用中 84 个有原文支撑（97.7%，2 条不支持），已纳入 `eval/agent_eval_report.py` 综合报告但尚未接入线上主流程
- 反馈导出 `export_feedback_badcases.py` 产出 JSONL；P9 新增 `scripts/merge_reviewed_feedback.py`（人工标注 `approved` + `gold_chunk_ids` 后并入测试集，校验/去重），但尚无真实复核数据，未实际执行
- `deepseek-v4.1-flash` 的 reasoning：默认关闭（`OPENCODE_REASONING_EFFORT=none`）；5 条正样本配对实验里 `low` 使 retrieval_hit 2/5→5/5 但 faithful 5/5→4/5、平均延迟 18.9s→32.0s，样本太小且与默认设置不同，未据此改默认；需要质量优先时可显式设 `low` 并做全量配对
- 评估运行时的模型非确定性：`temperature=0` 下同题两次作答仍 29/29 文本不同，单次消融（sufficiency/no-rewrite）差异不能完全归因于开关本身；需多次重复/更大样本
- **Rerank 基准**（`eval/benchmark_rerank.py`，6 条样本×20 候选）：torch 14 线程/512 约 1.45s/query；降 `max_length` 无收益（文本未触及截断），降线程更慢；ONNX FP32 0.80x、INT8 0.98x 且 INT8 分数漂移（top5 重合 4.33/5）→ 未采用，保持 torch 默认与现有阈值
- 第三方 LLM 网关（如 OpenCode Go）的模型可用性、配额与是否要求客户端头取决于其订阅策略；`User-Agent`/`x-opencode-session` 与 `reasoning_effort` 适配已用真实 key 做最小冒烟（非流式/流式/工具调用/judge/改写/充分性），但 API Key 不入仓库（`.env` 已忽略）；切换提供方或模型后需重新验证。注意 `reasoning_effort=none` 是 OpenCode Go + deepseek-v4.1-flash 实测结论，其他模型可能不同
- **Rerank 单次精排 CPU 上约 2~7 秒**（20 候选，不同机器/负载实测）；精确 query 缓存命中时跳过粗排与精排；首次/未命中仍承担该耗时
- 检索缓存是**进程内精确匹配**，不跨进程共享；多副本部署时各自预热
- 索引 manifest 校验只比对 docs 指纹和模型名，不检测词表/切分配置变化（改切分参数需手动重建）
- 流式过滤、错误路径、MCP session 重建有假对象单测覆盖，但未用真实模型跑流式集成测试；`create_agent` 主流程仍依赖集成/手工验证

## 学习路径

ReAct → LangChain → LangGraph → RAG → MCP → FastAPI → Docker → 鉴权 → 限流 → 开发期 volume 挂载