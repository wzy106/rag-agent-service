# RAG Agent 项目复盘笔记（全景手册）

> **文档定位**：项目全景手册，面试前先通读这一份，把"项目是什么、怎么做、为什么这么做、数据是多少"串成一条线。
> **配套文档**（导航见 `NOTES_INDEX.md`；阅读顺序：本文 → `P0_OPTIMIZATION_NOTES.md` → `LESSONS_LEARNED.md` → `INTERVIEW_DRILL.md`）：
> - `P0_OPTIMIZATION_NOTES.md`：P0–P10.4 工程迭代日志与过程证据（问题 → 原因 → 修复 → 知识点 → 验证）；原始事实数字以 `eval/output/*.json`、代码/测试与 `rag_api/settings.py`/`.env.example` 为准。
> - `LESSONS_LEARNED.md`：踩坑故事库 + 面试主线话术（回答"你是怎么一步步改好的"）。
> - `INTERVIEW_DRILL.md`：闭卷自测题 + 追问链（面试前最后过一遍，本地 gitignore）。
> - `README.md`：对外说明（接口、环境变量、复现命令、已知不足），数字为派生引用。
> - `CLAUDE.md`：本地 AI 协作约定（不入库，已 gitignore）；`docs/` 是冻结的 RAG 语料（98 篇，与 `faiss_index` 指纹绑定，不要随手改）。
>
> 最后更新：2026-12-23（核对 P0–P10.4 口径与 203 passed / mypy 17 模块实测；本文为面试综合派生说明，数字以 `eval/output/*.json` 与代码/配置为准，历史数值保留原始语境）。

---

## 0. 最新口径速览（先看这里）

### 0.1 当前系统一句话版本

用户 `POST /chat` 或 `/chat/stream`（Bearer token）→ FastAPI 鉴权 + Redis 限流 → 有历史时多轮 query rewrite → LangChain Agent（ReAct + middleware）→ MCP 常驻 session 调 `search_knowledge`（独立 streamable-http 服务 `mcp-rag:8001`，本地可回退 stdio）→ 公共检索 `rag_core/search.py`：
**向量距离阈值 0.96 → 混合检索（向量 + BM25 + 加权 RRF，召回 Top-20）→ bge-reranker-base 精排 Top-5 → reranker 分数门控 0.45** → 返回带 `[source#chunk_id]` 的片段 → 空检索 middleware 直接拒答（可选回答层充分性检查，默认关闭）→ DeepSeek 生成 → 引用校验 → SSE 具名事件流式返回（`token/tool/citations/error/done`）。记忆用 LangGraph checkpointer 持久化（本地默认 SQLite，compose 用 Postgres + 多 worker + TTL 清理）；MySQL（`aiomysql` 连接池）只做历史展示与反馈采集。

### 0.2 当前关键数字（面试统一口径）

> 口径提示：本表仅作面试摘要；原始数字以 `eval/output/*.json`、代码/配置和实测为准，`README.md` 只作对外引用；历史数值见 `LESSONS_LEARNED.md` / `P0_OPTIMIZATION_NOTES.md` 并保留历史口径。

| 项目 | 当前值 | 说明 |
|---|---|---|
| 知识库 | 98 篇 Markdown / **617 chunk** | 5 个子目录：langchain 12、notes 15、notes_interview 25、readme 13、stories 33 |
| 测试集 | **267 条** v3（覆盖 89 篇） | evidence chunk + 近重复多金标（`test_set_v3_gold.json`） |
| 随机基线（v3，k=5） | source strict 5.3% / source relaxed 6.1% / chunk any 0.9% | 组合公式精确计算 |
| 检索主结果（Rerank + 门控，k=5） | source strict **74.5%** / source relaxed 74.9% / chunk any **65.5%** / chunk all 61.0% / candidate@20 **77.9%** | `eval/output/retrieval_v3.json` |
| 门控 1（向量距离 0.96） | 100 正 + 45 负：P=0.833、R=1.000、F1=0.909；easy FPR 4.0%、hard FPR **95.0%**、combined 44.4% | `eval/output/calibration_v3.json` |
| 门控 2（rerank top-1 ≥ 0.45） | 正样本接受 90.3%（241/267）；easy FPR 0.0%、hard FPR **10.0%**（2/20）、combined 4.4%；final hit@5（chunk any）65.5% | `eval/output/rerank_analysis_v3.json` |
| 端到端（80 正 + 20 负，v2 新口径） | 63 作答 / 17 有效拒答（12 空检索）；faithfulness **98.4%**（62/63，CI 91.5~99.7%）、relevance **96.8%**（61/63）；负样本拒答 100%（20/20，19/20 空检索） | `eval/output/e2e_v2_summary.json`（旧 `e2e_summary.json` 为旧模型 v1 口径） |
| Agent 全链路 v2（60 条×3 seed，新模型+澄清 prompt+工具护栏，独立 judge gpt-6-luna） | seed42/7/13：正样本 hit **70% / 65% / 55%**、faithful 90% / 90% / 93.8%、relevant 均 100%、answered 100% / 100% / 80%（seed13 护栏收束 2 次）；easy/hard 拒答正确 100%（hard empty 65% / 65% / 55%）；多轮 hit 80% / 90% / 90%、faithful 100% / 88.9% / 88.9%；errors/占位引用均 0；`--sufficiency` 无增益，`--no-rewrite` 多轮 hit 80→70%/answered 100→90% | `eval/output/agent_eval_v2_report.json` / `agent_eval_v2_summary.json` / `agent_eval_v2_seed{7,13}_summary.json` |
| 多轮改写（40 条，v2 新口径） | 直接检索 raw 命中 37.5%（15/40）→ 改写后 **85.0%**（34/40）；配对差 +47.5%（95% CI +32.5~+62.5，p<0.001）；与 v1 一致 | `eval/output/multiturn_v2_summary.json`（旧 v1 保留） |
| 三 judge / 手工留出集 | 三模型家族（gpt-6-luna / deepseek-v4.1-flash / claude-haiku-5-5）两两 faithful 一致 96.7% / 98.3% / 95.0%、relevant 98.3~100%、context/refusal_appropriate/refused 100%（Claude 最严：answerable faithful 85%）；手工留出集扩到 **40 条**：Rerank+门控 source strict/chunk any **97.5%**（39/40，CI 87.1~99.6%） | `agent_eval_v2_claude_judge_summary.json` / `holdout_manual_v2.json` / `retrieval_holdout_v2.json` / `agent_eval_v2_report.json` |
| Reranker 延迟基准 | torch 14 线程/512：**1.447s/query**（6×20）；ONNX FP32 0.80x、INT8 0.98x 且分数漂移 → 保持 torch 默认 | `eval/output/rerank_benchmark_v1.json` |
| 测试 / 门禁 | **199 单元 + 4 集成 = 203**；`ruff` + `mypy`（17 个运行时模块）+ CI；Docker 五容器全栈冒烟已实测 | 单元测试分钟级，集成需本地模型 |

> **历史数字说明**：旧笔记里的 57.0% / 60.6% / 59.9% / 249 条 / 583 chunk / "高估 8~14 点" / "幻觉率 1%" 都是历史迭代口径（k=3、无门控、v2 测试集），保留在 `LESSONS_LEARNED.md` 的故事里作为演进记录；**原始数字以 `eval/output/*.json` 与代码/配置为准，本表与 README 仅作摘要引用**。

### 0.3 已知限制 / 未完成（主动说，别等着被问穿）

1. **P9.1–P9.3 评估与护栏更新**：60 条 Agent v2（新模型+澄清 prompt+工具护栏收束调用+`recursion_limit=12`）与 v2 消融、seed42/7/13 已完成，errors 均 0、占位引用 0；护栏越限后 `tools=[]` 收束作答（`--sufficiency` 中触发 1 次成功，无固定提示回退）；`--sufficiency` 无增益保持关闭，`--no-rewrite` 多轮 hit/answered 各降 10pp 保留 rewrite；3 seed hit 波动 55~70%、answered 80~100%，CI 仍宽；三 judge 家族一致率 faithful 95~98.3%、手工留出集扩到 40 条（97.5%），仍同 docs 语料/同网关，外部效度有限。
2. **Docker 全栈与 GitHub 托管 runner 均已实测**：2026-12-21 本地 Docker Desktop（Linux engine）跑通 `scripts/docker_smoke.py --chat-smoke`：镜像构建 + 非 root uid 10001 + HEALTHCHECK、mysql/redis/agent-api 三容器 healthy、`/readyz`（agent/mysql/redis 均 true）、真实 `/chat` + SSE `/chat/stream` + `/history`（MySQL 4 条）+ `/feedback`、checkpointer 落 `data/checkpoints.db`、重启 `agent-api` 后仍 healthy 且历史保留；监控 overlay 已于 2026-12-22 实跑（8 容器，见下方与 `P0_OPTIMIZATION_NOTES.md` 第二十二章）；GitHub 托管 runner 的 `Docker Smoke` 首次实跑 run `51033715293` 暴露 clean checkout 缺 `.env` 后，在 workflow 校验前 `cp .env.example .env`，复跑 run `51037139713`（head `5f94352`）约 6m06s 全步骤 success（build 5m34s、uid 10001/HEALTHCHECK、compose config、非 root import）；后续加固 `b871c9a` 把 compose 配置校验前移到构建之前并加最小权限/并发取消，run `51068046044` 约 6m18s 通过。
3. **持久化/多 worker**：已接入 Postgres checkpointer（`AsyncPostgresSaver`，compose 默认）、多 worker（`UVICORN_WORKERS=2` + `PROMETHEUS_MULTIPROC_DIR`）与过期 thread 清理（`CHECKPOINT_TTL_DAYS`/`CHECKPOINT_CLEANUP_INTERVAL_MINUTES`）；本地默认仍 SQLite 单进程。尚未做：多副本压测/连接池调优、Postgres 高可用。
4. **MCP 独立服务**：已拆为 streamable-http 独立容器（`mcp-rag:8001`，自带 `/healthz` `/metrics` 与 `rag_mcp_tool_*` 指标；服务端 span 通过 JSON-RPC `_meta` 的 `traceparent` 接续 API trace，Jaeger 已实看同一 traceId；stdio 保留为本地/eval 回退）；已加服务边界可选 Bearer 鉴权（`MCP_AUTH_TOKEN`，空=关闭；设置后 `/mcp` 401、`/healthz` `/metrics` 免鉴权）与进程内固定窗口限流（`MCP_RATE_LIMIT_PER_MINUTE` 默认 60，0 关闭；仅 `/mcp`，超限 429+`Retry-After`），指标 `rag_mcp_auth_failures_total`/`rag_mcp_rate_limited_total`；API 侧自动附带 Authorization 头。尚未做：独立扩缩容（限流为单进程内存实现，多副本需共享存储/网关限流）、Grafana 面板补充 MCP 图表；MCP session 已放独立 owner 任务，`agent-mcp` 停机只会让 owner 任务退出、API worker 不退出（2026-12-22 P10.2 实测），停机期间请求快速返回 500 友好错误，`/readyz`/ping/下一次请求触发后台重连。
5. **评估外部效度**：语料/测试集/多轮集来自项目自身笔记 + LLM 生成；已补人工留出集 40 条与三模型家族 judge 对照，但三者同属 OpenCode Go 网关/账号、留出集仍同 docs 语料，外部 API/人工标注仍未做；多轮集仅 40 条；`eval_agent` 未进 CI。
6. **工程门禁缺口**：mypy 已覆盖 17 个运行时模块（`api_agent.py` / `settings.py` / 全部 `rag_core/*.py` 含 `checkpointing.py`/`mcp_guard.py` / `mcp_rag_server.py`），但 `eval/`、`scripts/`、`tests/` 尚未纳入；`requirements.lock` 只锁直接依赖，传递依赖未全量哈希锁定。
7. **产品/安全收尾**：引用校验只检查来源存在/未被引用，未做语义支撑核验；`/metrics` 可选 `METRICS_TOKEN`（默认未设置=开放，生产需开启并同步 Prometheus 抓取鉴权）、`/demo` 仍公开需隔离；Grafana 默认密码需改；反馈到评估集仍是手动导出；前端无浏览器 E2E。
8. **检索上限**：带门控最终 chunk 命中 65.5%（候选@20 77.9%）；2026-12-21 参数扫描已测 `recall_k=10/20/30/40/60` 与权重 0.7/0.3 附近：`recall_k=30` 仅 +2.2pp chunk any（p=0.064，不显著、留出集 97.5% 无变化）且 rerank 约 1.6×；`recall_k=40` 无额外 chunk 收益、hard FPR 15%、约 2×；权重 0.7/0.3 仍最优 → 默认保持 20。Query 侧 BGE 官方指令前缀也是负结果（候选召回 77.9%→76.8%、候选 source 88.8%→87.6%、正样本距离门控空结果 0.4%→3.0%），保持空前缀。父子文档/chunk 大小尚未实验；CPU reranker 冷查询约 1.4~7s（本机当前实测波动更大）；不要盲目上 ONNX/INT8（实测无收益或漂移）。

---

## 一、项目简介

### 30 秒版本

基于 **LangChain 1.4 + LangGraph 1.2 + MCP + RAG** 的 Agent 服务，用 FastAPI 提供 HTTP 接口，支持 SSE 具名事件流式输出、引用下发与校验、反馈采集、API Key 多租户鉴权、Redis 原子限流、MySQL 异步连接池、持久化记忆、Docker 容器化部署，并配一套可复现的评估体系（98 篇文档 / 617 chunk，v3 267 条测试集：evidence chunk + 多金标 + source/chunk 双粒度 + 置信区间 + 端到端 LLM-as-judge + 40 条多轮改写集 + Agent 全链路评估脚本）。

### 2 分钟版本（按面试主线）

1. **检索**：向量距离门控 0.96 → 混合检索（向量 + BM25 + 加权 RRF，Top-20）→ bge-reranker-base 交叉编码器精排 Top-5 → reranker 分数门控 0.45；结果带稳定 `[source#chunk_id]`。
2. **Agent**：LangChain `create_agent` + `AnswerabilityMiddleware`（空检索 `jump_to=end` 固定拒答；可选充分性检查默认关）+ `ToolRoundGuardMiddleware`（wrap_model_call，无额外图节点；单轮最多 `AGENT_MAX_TOOL_ROUNDS=2` 轮工具调用，超出后用 `tools=[]`+收束指令再调一次模型基于已有资料作答/拒答，失败才回退固定文本；需 4×值+4 ≤ `RECURSION_LIMIT`）+ `SummarizationMiddleware`（20 条触发摘要、保留 10 条）+ `recursion_limit=12`（完整中间件栈：before_model 节点也计步）/ `max_tokens=2000`。
3. **多轮**：LangGraph checkpointer 唯一记忆真相源（本地 SQLite `AsyncSqliteSaver`；compose 用 Postgres `AsyncPostgresSaver` 支持多 worker + 过期清理）；有历史时用独立 rewriter 把指代/省略追问改写成独立查询（失败回退原问题），MySQL 只做展示层。
4. **产品化**：SSE `token/tool/citations/error/done`；回答引用 `[source#chunk_id]` 并由 API 校验 cited / invalid_refs；`/feedback` 采集 up/down；`/demo` 演示页；`/history` 租户隔离。
5. **工程化**：pydantic-settings 配置、CORS 白名单、非 root 容器（uid 10001）+ HEALTHCHECK + DB/Redis 只绑 127.0.0.1、requirements.lock、JSON 日志、Prometheus 指标（多 worker 聚合）、Grafana/Prometheus/Jaeger 可选栈、OTel 可选追踪、ruff/mypy/pytest/CI/Docker Smoke。
6. **评估**：267 条 v3 测试集、source/chunk 双粒度、多金标、Wilson/bootstrap CI、两级门控标定、端到端 judge、多轮改写评估、Reranker 基准（含负结果）。

---

## 二、架构与完整数据流

```text
客户端（浏览器 / curl / client.html）
    ↓ POST /chat 或 /chat/stream（Bearer token；/chat/stream 为 SSE）
FastAPI（rag_api/api_agent.py）
    ↓ verify_key：校验 key → principal = sha256(key)[:16]（认证 + 租户身份）
    ↓ rate_limit：redis.asyncio + Lua 原子 INCR/EXPIRE（按租户 20 次/分钟，fail-open）
    ↓ 有历史时 resolve_query：LLM 改写指代追问为独立查询（ENABLE_QUERY_REWRITE=1，超时/失败回退）
    ↓ create_agent（LangGraph）：
    │    ToolRoundGuardMiddleware：单轮工具调用超 3 轮 → 补 ToolMessage + 收束提示 jump_to=end；
    │    AnswerabilityMiddleware：空检索 → jump_to=end 固定拒答；
    │        非空且开启充分性检查（默认关）→ LLM-as-checker，false 拒答，故障 fail-open
    │    SummarizationMiddleware：历史 20 条触发摘要压缩，保留 10 条
    │    ReAct 循环：调 DeepSeek → 决定是否调工具
    ↓ 工具调用：MCP Client（常驻 session，断线自动重建并重试一次）
    ↓ stdio 跨进程
MCP Server（mcp_test/mcp_rag_server.py）
    ↓ search_knowledge → rag_core/search.py（公共检索，服务端和评估共用）
    ├─ 第一级门控：向量 top-1 L2 距离 > 0.96 → 返回空
    ├─ 混合检索粗排 Top-20：向量 + BM25（jieba）→ 加权 RRF（向量 0.7 / BM25 0.3, k=60）
    ├─ Rerank 精排：bge-reranker-base（CrossEncoder，max_length=512，并发上限 1）→ Top-5（RAG_FINAL_K=5）
    ├─ 第二级门控：rerank top-1 分数 < 0.45（RAG_MIN_RERANK_SCORE）→ 返回空
    └─ 输出片段带 [source#chunk_id]（检索缓存：精确 query LRU 256 条，key 含配置）
    ↓ 工具结果回到 Agent
    ├─ 空结果（"知识库中没有找到相关信息"）→ middleware 直接注入拒答，不再调用模型
    └─ 非空 → DeepSeek 生成（system prompt 约束只依据资料、标注 [source#chunk_id]）
    ↓ 回答 + 本轮 ToolMessage → rag_core/citations.validate_citations()
    ↓ 流式：SSE event: token / tool / citations / error / done
    ↓ 非流式：{"reply", "thread_id", "citations", "invalid_citations"}
    ↓ 展示/采集层：MySQL（aiomysql 连接池）写 conversations / feedback（失败只记日志，不阻断回答）
客户端

存储与状态：
- Agent 记忆：LangGraph AsyncSqliteSaver → ./data/checkpoints.db（volume 挂载；唯一真相源）
- MySQL：conversations（按 owner=principal + thread_id 过滤）、feedback（up/down）
- Redis：rate:{principal} 固定窗口计数
- FAISS：faiss_index/（index.faiss + index.pkl + index_manifest.json 指纹）

知识库：
- 98 篇 markdown / 617 chunk，全部带稳定 chunk_id + section_path
- 5 个子目录：langchain 12、notes 15、notes_interview 25、readme 13、stories 33
- docs/ 是冻结语料：改 docs/ 需要重建索引并重跑评估；工程笔记放在项目根目录，不进语料
```

### 状态隔离

- 对话记忆 key：`f"{principal}:{thread_id}"`，不同 API key 即使传同一个 `thread_id` 也互不可见。
- MySQL 历史/反馈：按 `owner = principal` 过滤；`/history` 只返回调用方租户的数据。
- `thread_id` 必填（1~48 字符），无默认值，避免"所有人挤进 user_001"。

---

## 三、技术栈

| 层 | 技术 |
|---|---|
| Agent 编排 | LangChain 1.4 + LangGraph 1.2（`create_agent` + middleware + checkpointer） |
| 模型 | DeepSeek（OpenAI 兼容协议）；rewrite/sufficiency 模型可独立配置 |
| 工具协议 | MCP（FastMCP 3.4.7，compose streamable-http 独立服务，本地可回退 stdio；常驻 session + 断线重连） |
| Embedding | bge-small-zh-v1.5（512 维双塔，本地离线） |
| Rerank | bge-reranker-base（CrossEncoder，278M 参数，约 1.1 GB） |
| 检索 | sentence-transformers + FAISS（IndexFlatL2）+ BM25（jieba）+ 加权 RRF + Rerank |
| 门控 | 向量距离阈值 0.96 + reranker top-1 分数阈值 0.45 + 空检索 middleware 拒答（可选充分性检查） |
| 鉴权 | Bearer token + FastAPI Depends（多 key 多租户隔离，prod fail-closed，恒时比较） |
| 限流 | Redis 固定窗口（Lua 原子脚本 + `redis.asyncio`，按租户 20 次/分钟，fail-open） |
| 配置 | pydantic-settings（`rag_api/settings.py`，启动期校验） |
| 记忆持久化 | SQLite `AsyncSqliteSaver`（本地默认单进程）或 Postgres `AsyncPostgresSaver`（compose 默认、多 worker）；过期 thread 清理 |
| 展示/采集层 | MySQL 8 + aiomysql 异步连接池（`MYSQL_POOL_SIZE=5`） |
| 服务 | FastAPI + Uvicorn |
| 流式 | SSE 具名事件（`token / tool / citations / error / done`） |
| 可观测性 | 单行 JSON 日志 + Prometheus 指标（`prometheus_client`，支持多进程）+ 可选 OpenTelemetry/OTLP + Grafana/Jaeger |
| 工程门禁 | pytest（单元 + 集成）+ ruff + mypy（17 个运行时模块）+ GitHub Actions + Docker Smoke |
| 部署 | Docker 多阶段构建 + Compose（mysql/redis/postgres/mcp-rag/agent-api 2 workers，非 root uid 10001、HEALTHCHECK、2.51 GB / CONTENT 538 MB）+ monitoring overlay |

---

## 四、核心功能地图

### 4.1 检索与生成

- **两阶段检索**：混合检索召回 Top-20 → Rerank 精排 Top-5（`RAG_RECALL_K` / `RAG_FINAL_K` 可配）。
- **两级可答性门控**：向量距离 0.96 + reranker 分数 0.45；阈值来自正负样本标定，不是拍脑袋。
- **混合检索**：向量 + BM25 + 加权 RRF（向量 0.7 / BM25 0.3，k=60）；同分按 `chunk_id` 稳定排序。
- **Rerank 精排**：bge-reranker-base 懒加载（双检锁）、跨进程可复用、并发信号量上限（默认 1）。
- **检索缓存**：精确 query LRU 缓存（默认 256，key 包含 recall/final/阈值等配置，避免历史聊天缓存命中率为 0 的问题）。
- **索引新鲜度**：`index_manifest.json` 记录 docs 指纹 + embedding 模型名；不一致自动重建/显式 `build_index.py --force`。
- **引用输出**：MCP 工具输出 `[source#chunk_id]`，系统 prompt 要求模型按此标注引用，API 做 cited / invalid_refs 校验。

### 4.2 Agent 可靠性

- **空检索拒答**：`AnswerabilityMiddleware` 在工具结果全为空时 `jump_to=end` 注入「根据现有资料无法回答。」，不再调用模型。
- **回答层充分性检查**（P4，**默认关闭待校准**）：非空资料过 LLM-as-checker，false 同样拒答；超时 5s、失败 fail-open；`ENABLE_SUFFICIENCY_CHECK=1` 显式开启。
- **多轮 query rewrite**（默认开）：有历史时把指代/省略追问改写成独立检索查询；首轮跳过、失败回退原问题；线上与评估共用 `rag_core/query_rewrite.py`。
- **护栏**：`recursion_limit=12`、`AGENT_MAX_TOOL_ROUNDS=2`（wrap_model_call 超轮次收束，需 4×值+4 ≤ `RECURSION_LIMIT`；API 层再捕获 `GraphRecursionError` 返回 200 友好降级文本）、`max_tokens=2000`、`MAX_MESSAGE_CHARS=8000`。
- **记忆窗口**：`SummarizationMiddleware` 20 条消息触发摘要，保留最近 10 条（阈值关系由 settings 启动校验）。
- **MCP 稳定性与边界护栏**：常驻 session（子进程只拉起一次）、断线自动重建并重试一次、60s 读超时、启动预热；MCP 服务边界可选 Bearer 鉴权（`MCP_AUTH_TOKEN`，常量时间比较 token 摘要，401 JSON+`WWW-Authenticate`）与进程内固定窗口限流（`MCP_RATE_LIMIT_PER_MINUTE` 默认 60，鉴权时按 token sha256 摘要分桶否则按 client host，429+`Retry-After`；`/healthz` `/metrics` 免鉴权不占配额）。

### 4.3 存储与状态

- **LangGraph checkpointer 唯一真相源**：SQLite `AsyncSqliteSaver` → `./data/checkpoints.db`（本地默认）/ Postgres `AsyncPostgresSaver`（compose 多 worker）；后台按 `CHECKPOINT_TTL_DAYS` 清理过期 thread。
- **MySQL 展示/采集层**：`conversations`（对话历史）+ `feedback`（评价）；aiomysql 懒加载连接池、`autocommit=False` 显式 commit、写失败不阻断回答；`/history` 租户隔离。
- **Redis 限流**：异步客户端 + Lua 原子脚本，解决 `INCR`/`EXPIRE` 非原子导致永久限流；Redis 故障 fail-open。
- **反馈回流**：`POST /feedback` 落库 → `scripts/export_feedback_badcases.py` 导出 JSONL 待人工复核并入评估集。

### 4.4 API 与产品化

- **SSE 具名事件协议**：`event: token|tool|citations|error|done`，`data:` 为 JSON（旧版 `data: {"text"}` + `[DONE]` 已废弃）。
- **`/demo` 演示页**：`rag_api/client.html` 同源提供，支持配置地址/Key/thread_id、流式渲染、工具状态、引用（含 invalid 警告）、历史加载、反馈按钮。
- **`/healthz` / `/readyz`**：存活探针看进程；就绪探针看 Agent/MCP（核心），MySQL/Redis 只报告不阻断。
- **请求追踪**：`X-Request-ID` 透传/生成；结构化访问日志含 request_id / trace_id。
- **引用校验**：`/chat` 返回 `citations` + `invalid_citations`；SSE `citations` 事件含 `items`（带 `cited` 标记）+ `invalid_refs`。
- **友好错误**：`friendly_error` 按异常类型/状态码映射，不泄漏 API key/路径/SQL。

### 4.5 安全与工程化

- **认证 ≠ 授权**：`verify_key` 只做认证并返回 principal；各接口按 principal 做数据隔离；生产环境禁止默认 key（fail-closed），支持 `API_KEYS` 多租户。
- **配置与部署硬化**：pydantic-settings 统一配置/启动校验；CORS 白名单（生产禁止 `*`）；非 root 容器 uid 10001；HEALTHCHECK；DB/Redis 只绑 127.0.0.1；`depends_on: service_healthy`；requirements.lock 直接依赖锁定（含 `torch==2.14.1+cpu`）。
- **可观测性**：单行 JSON 日志；Prometheus `/metrics`（HTTP 计数/延迟直方图、限流、改写、充分性、引用、反馈、空检索/拒答等业务指标；path 用路由模板，未知路径聚合 `<unmatched>`；注册表线程安全；可选 `METRICS_TOKEN` 鉴权）；多 worker 用 `PROMETHEUS_MULTIPROC_DIR` + MultiProcessCollector；`monitoring/`（抓取/告警/Grafana 仪表盘）+ `docker-compose.monitoring.yml`（Prometheus/Grafana/Jaeger）；可选 OTel（默认关闭）。
- **门禁**：pytest 199 单元 + 4 集成；ruff；mypy（17 个运行时模块）；GitHub Actions CI；`scripts/docker_smoke.py`（本地五容器 `--chat-smoke` 全链路已实测）+ 手动 Docker Smoke workflow（GitHub 托管 runner 已实跑）。
- **仓库清理**：已删除早期学习/临时脚本（`first_test/`、`langchain_test/`、`langgraph_test/`、`stream_test/`、`rag_api/test/`、`usage_log.md`、`mcp_test/` 非生产脚本），`mcp_test/` 仅保留 `mcp_rag_server.py`；`docs/` 语料不动。

---

## 五、RAG 链路详解

### 5.1 文档加载与稳定 chunk

- `rag_core/ingestion.py` 的 `load_documents` 用 `rglob("*.md")` 递归扫描 `docs/`，`source` 为相对路径（如 `notes_interview/q01_xxx.md`），避免子目录同名冲突。
- 索引与评估共用 `split_documents`（`chunking.py` + `ingestion.py`），切分参数：`chunk_size=300`、`chunk_overlap=50`、`separators=["\n\n", "\n", "。", "！", "？", " ", ""]`。
- **稳定 `chunk_id`**：由 `source + section_path + 内容 hash` 派生（16 位 hex）；重复内容不会互相覆盖，跨重建保持一致；`section_path` 记录 Markdown 标题路径，便于引用定位。
- 当前 98 篇 → 617 chunk；`faiss_index/index_manifest.json` 记录 docs 指纹与模型名，`tests/test_index_consistency.py` 校验索引与 docs 的 chunk_id 集合一致。

### 5.2 Embedding 与 FAISS 持久化

- 本地 `BAAI/bge-small-zh-v1.5`（512 维，双塔），封装为 LangChain `Embeddings`；完全离线，不耗 API。
- `rag_core/search.py` 的 `load_vectorstore` / `rag_core/ingestion.py` 的 `ensure_index`：索引存在则从磁盘加载（`index.faiss` + `index.pkl`），否则按 docs 重建并写 manifest。
- `HF_HOME` 探测优先级：显式 `$HF_HOME` > `/home/app/.cache/huggingface`（容器挂载）> 仓库 `hf_cache` > 用户 `~/.cache/huggingface` > `/root/.cache/huggingface`（候选均要求非空）；在 import `sentence_transformers` 前完成，MCP（独立服务或 stdio）与 API 都能找到模型。
- 索引重建命令：`python scripts/build_index.py --force`（会同时更新 manifest；改 docs/ 后必须同步重建并重跑评估）。

### 5.3 混合检索（向量 + BM25 + 加权 RRF）

入口 `rag_core/search.py::hybrid_search`：

1. 向量检索 `similarity_search_with_score(query, k=recall_k*3)`（默认 `recall_k=20` → 各取 60 候选）；
2. **第一级门控**：top-1 L2 距离 `> MAX_DISTANCE(0.96)` → 直接返回空（拦截明显离题）；
3. `jieba` 分词 + BM25Okapi 打分，取 Top `recall_k*3` 候选；
4. 加权 RRF：
   ```
   RRF_score(doc) = Σ weight / (k + rank)     # k=60, vector_weight=0.7, bm25_weight=0.3
   ```
   RRF 用**排名**融合，规避向量距离与 BM25 分数量纲不可比；等权（0.5/0.5）实测反而比纯向量差，故给更可靠的向量路 0.7。同分按 `chunk_id` 稳定排序，保证跨进程结果确定；内容完全重复的块默认只保留 RRF 最高副本（`dedupe_content=True`）。
5. 返回 Top-`recall_k`（默认 20）候选给精排。

**为什么需要混合检索**：纯向量对关键词/术语/代码符号不敏感；BM25 补字面匹配。v3 测试集上混合检索（无门控/k=5）source strict 73.4%、chunk any 59.6%，高于普通相似度 70.4% / 55.4%。

### 5.4 Rerank 精排 + 第二级门控

- 模型：`BAAI/bge-reranker-base`（CrossEncoder）；输入 `(query, doc)` 对，输出 0~1 相关性分数。
- 懒加载 + 双检锁单例；`RAG_RERANK_CONCURRENCY`（默认 1）控制并发推理，避免 CPU 线程互抢；`RAG_RERANK_MAX_LENGTH=512`。
- `rerank_with_scores(query, docs, top_k)` 返回 `(doc, score)`，按分数降序 + `chunk_id` 稳定排序；取 Top-`final_k`（默认 5）。
- **第二级门控**：top-1 reranker 分数 `< MIN_RERANK_SCORE(0.45)` → 返回空（视为资料不足）；`RAG_MIN_RERANK_SCORE=off` 可关闭；`RAG_ENABLE_RERANK=0` 时没有精排分数，第二级门控自动不生效。
- 结果通过 MCP 工具返回 `[source#chunk_id]` 标记片段，供模型引用与评估解析。

**两阶段理由**：交叉编码器要对每个 `(query, doc)` 做一次前向；617 chunk 全量跑单查询要数分钟。双塔向量粗排毫秒级先筛到 20，再精排 20 条，兼顾召回与延迟/精度。

**性能基线（`eval/benchmark_rerank.py`，6 query × 20 候选）**：torch 14 线程 / max_length=512 为 1.447s/query；降到 384/256 文本未触及截断无收益；降到 8/4 线程更慢（2.207/2.431s）；ONNX FP32 0.80x、INT8 0.98x 且 INT8 分数漂移（top5 重合 4.33/5，max diff 0.351）。结论：保持 torch 默认后端与 512，不切 ONNX/INT8；现有 0.45 门控标定继续有效（生产打分逻辑未变）。冷查询仍约 1.4~7s，有效优化是精确 query 缓存 + 并发上限 + 启动预热。

### 5.5 多轮 query rewrite

- 触发条件：`ENABLE_QUERY_REWRITE=1`（默认）且有历史消息；首轮直接跳过。
- `resolve_query(agent, rewriter, config, message)`：从 checkpointer 取最近历史 → `build_rewrite_messages` 构造改写 prompt → 独立 `rewriter` 模型（默认复用 `AGENT_MODEL`，`max_tokens=256`、timeout 5s）→ `clean_rewrite_output` 清洗（去掉解释、引号、多余格式）；任何失败（读历史失败/超时/报错）回退原问题，不阻断主流程。
- 线上与评估共用 `rag_core/query_rewrite.py`，避免评估与部署分叉。
- 评估结果（40 条，`eval/eval_multiturn.py`，`final_k=5` + 门控 0.45）：raw 追问 chunk any 37.5% → 改写后 85.0%；配对 bootstrap +47.5%（95% CI +32.5~+62.5，p<0.001）；both=15、only_rewritten=19、neither=6；raw 空检索 15 → 改写后 2。
- 边界：只评估检索命中，不是最终回答质量；40 条小样本、同模型族生成有偏置；改写有额外一次 LLM 调用。

### 5.6 拒答链路与引用

**拒答分三层**（从确定性到概率性）：

1. **检索层两级门控**：距离 0.96 + reranker 0.45，资料不足直接返回空（不把噪声交给模型）。
2. **Agent middleware 确定性拒答**：`AnswerabilityMiddleware` 只看最后一条 human 之后的 ToolMessage；全部为空 → `jump_to=end` 注入固定拒答，模型一次都不用再调。历史轮次的空结果不会误伤新问题。
3. **回答层充分性检查（可选，默认关闭）**：非空资料再让 LLM-as-checker 判断资料是否包含回答所需关键事实；false 同样拒答；超时/报错 fail-open；`parse_sufficiency_output` 兼容 JSON/fenced JSON/字符串 bool，解析失败默认放行（true）。

**引用**：

- `SYSTEM_PROMPT` 规则 3：在结论后标注 `[source#chunk_id]`，只引用工具返回过的来源。
- `rag_core/citations.py`：`extract_tool_refs` / `extract_citations` 解析工具输出；`extract_refs_from_answer` 提取回答中的引用；`validate_citations` 返回 `(citations, invalid_citations)`，每项带 `cited: bool`；回答中出现但不在本轮检索结果的引用进入 `invalid_refs`。
- 注意这是**引用存在性校验，不是语义支撑核验**（不能证明引用内容真的支撑结论）。

### 5.7 评估方法（详见第六节）

- 检索层：`eval/eval_retrieval.py`（多策略对比、source/chunk 双粒度、Wilson CI、bootstrap、随机基线）。
- 漏斗与门控：`eval/rerank_experiment.py` + `eval/analyze_rerank.py`；第一级 `eval/calibrate_distance.py`。
- 端到端：`eval/eval_e2e.py`（检索 + 生成 + LLM judge，2×2 交叉表）。
- 多轮：`eval/eval_multiturn.py`（raw vs rewritten 配对比较）。
- Agent 全链路：`eval/eval_agent.py`（真实 MCP + Agent + middleware + rewrite + judge；60 条基线/消融已完成）。
- 性能基准：`eval/benchmark_rerank.py`。

---

## 六、评估体系与最新结果

### 6.1 测试集与指标口径

- **v3 测试集**：267 条、覆盖 89 篇文档；`scripts/generate_testset.py` 让模型标注 evidence chunk，`scripts/label_gold.py` 用 3-gram Jaccard ≥ 0.8 扩展近重复块，生成 `gold_chunk_ids` / `gold_sources`；0.8 阈值下 11/267（4.1%）样本在别的 source 有近重复可答块，24 条多 evidence。
- **双粒度**：`source strict`（期望 source 任一命中）、`source relaxed`（扩展 source）、`chunk any`（任一 gold chunk 命中）、`chunk all`（全部 gold chunk 命中）、`candidate@20`（粗排候选召回）；另报 precision / MRR / nDCG@5 / diversity。
- **置信区间**：比例用 Wilson CI；配对差异用 bootstrap（2000 次）。
- **随机基线**：组合公式精确计算 `P(命中) = 1 - C(N-n, k) / C(N, k)`，无模拟方差。
- **口径纪律**：`source` 与 `chunk` 必须同时报告；阈值是检索层接受率不是幻觉率；FPR = FP/(FP+TN)，FDR = FP/(TP+FP)；不要用"准确率"混淆 precision/recall/FPR。

### 6.2 检索评估结果（`eval/output/retrieval_v3.json`，k=5、final_k=5、门控 0.45）

> 口径提示：下表为面试摘要；原始数字以 `eval/output/retrieval_v3.json` 及评估脚本为准，不手改产物。

| 策略 | source strict | source relaxed | chunk any | chunk all | candidate@20 | precision | MRR | nDCG@5 | diversity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 普通相似度 | 70.4% | 70.4% | 55.4% | 49.8% | n/a | 0.121 | 0.359 | 0.393 | 4.04 |
| MMR | 60.7% | 61.4% | 40.4% | 33.3% | n/a | 0.083 | 0.288 | 0.293 | 4.41 |
| MMR + 按来源去重 | 66.3% | 67.0% | 39.7% | 32.2% | n/a | 0.079 | 0.285 | 0.287 | 4.94 |
| 混合检索（向量 + BM25 + RRF） | 73.4% | 74.2% | 59.6% | 53.9% | n/a | 0.128 | 0.406 | 0.436 | 3.96 |
| **混合检索 + Rerank + 可答性门控** | **74.5%** | **74.9%** | **65.5%** | **61.0%** | **77.9%** | **0.141** | **0.494** | **0.516** | 3.55 |
| 随机基线 | 5.3% | 6.1% | 0.9% | — | — | — | — | — | — |

关键发现：

- 门控拒绝 26/267 条正样本（返回空），上表是**门控后的部署表现**；无门控同口径 chunk any 为 68.9%，门控付出约 3.4pp 命中代价，换来 hard FPR 95%→10%。
- **source 级比 chunk 级高 9.0 个点**（74.5% vs 65.5%）——只报 source 会高估真实能力。
- **候选@20 比 final@5 高 12.4 个点**（77.9% vs 65.5%）——瓶颈在粗排召回之后的精排截断；漏斗实验里 51/107 条 miss 的 gold 已在 Top-20 候选内。
- **Rerank + 门控 vs 混合检索**：chunk any **+6.0%**（95% CI +1.5%~+10.5%，p=0.009，显著）；source strict +1.1%（p=0.659，不显著）——同一改动不同粒度结论不同。
- **Rerank + 门控 vs 普通相似度**：chunk any **+10.1%**（95% CI +4.9%~+15.4%，p<0.001）；source strict +4.1%（p=0.134，不显著）。
- **MMR 在精确匹配任务上吃亏**：chunk any 40.4% < 相似度 55.4%，但多样性最高（4.41）；多样性导向与精确率是 trade-off。
- 随机基线从早期 30 条/2 篇语料的 84.1% 降到 5.3%（source strict）/0.9%（chunk any），判别空间才真正打开。

### 6.3 检索漏斗与 final_k（无门控，`eval/output/rerank_analysis_v3.json`）

| final_k | chunk any | chunk all | source strict | precision | nDCG@k |
|---:|---:|---:|---:|---:|---:|
| 1 | 41.2% | 34.8% | 48.3% | 0.412 | 0.412 |
| 2 | 55.4% | 49.1% | 64.8% | 0.288 | 0.480 |
| 3 | 59.9% | 53.9% | 69.3% | 0.211 | 0.502 |
| **5** | **68.9%** | **64.0%** | **78.3%** | **0.148** | **0.541** |
| 7 | 71.9% | 67.8% | 81.6% | 0.111 | 0.553 |
| 10 | 75.7% | 71.2% | 85.0% | 0.083 | 0.565 |

- 候选 recall@20 = 77.9%（208/267）；`final_k` 3→5 是收益/成本最优一跳：rerank 已对 20 个候选打分，多返回 2 条几乎不增加推理成本，只多约 2 个 chunk 上下文。
- 107 条 miss 中只有 7 条与已命中 chunk 同节相邻 → 邻居/父文档扩展收益上限低，本轮未采用。

### 6.3.1 检索参数扫描（recall_k × 混合权重 × 门控阈值，2026-12-21）

`eval/retrieval_param_sweep.py`（结果 `eval/output/retrieval_param_sweep_v3.json`、延迟 `eval/output/retrieval_param_latency_v3.json`）：先做候选层扫描（9 配置 × 352 query：267 v3 正 + 40 留出集 + 45 负），再用复用 `rerank_experiment_v3.json` 已有 5720 对分数 + 补算 7614 对新增 (query, chunk) 的方式做精排/门控矩阵。

| 配置 | recall_k | 权重 | 候选召回 | chunk any | source strict | 无门控 chunk any | 正样本接受@0.45 | easy FPR | hard FPR | rerank 相对延迟 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r20_w70/30（默认） | 20 | 0.7/0.3 | 77.9% | 65.5% | 74.5% | 68.9% | 90.3% | 0.0% | 10.0% | 1.00× |
| r30_w70/30 | 30 | 0.7/0.3 | 83.5% | 67.8% | 76.8% | 70.8% | 91.0% | 0.0% | 10.0% | 1.62× |
| r40_w70/30 | 40 | 0.7/0.3 | 86.9% | 67.8% | 77.5% | 71.2% | 91.8% | 0.0% | 15.0% | 2.04× |
| r20_w80/20 | 20 | 0.8/0.2 | 77.9% | 65.9% | 74.9% | 69.3% | 90.6% | 0.0% | 10.0% | — |
| r20_w60/40 | 20 | 0.6/0.4 | 76.4% | 62.9% | 74.2% | 66.3% | 90.3% | 0.0% | 10.0% | — |
| r20_w50/50 | 20 | 0.5/0.5 | 76.8% | 64.4% | 76.8% | 67.0% | 90.6% | 0.0% | 10.0% | — |

- 候选层：recall_k 10/20/30/40/60 候选召回 68.9%/77.9%/83.5%/86.9%/91.4%；权重 0.7/0.3 候选召回最高（0.8/0.2 同召回但 source 更低；0.5/0.5 source strict 91.4% 最高但 chunk 召回 76.8%）。
- `recall_k=30`：v3 chunk any +2.2pp（175→181，配对 bootstrap 95% CI 0.0~+4.5pp，p=0.064，未达 0.05 显著）；source strict +2.2pp（p=0.140）；留出集 39/40=97.5% 与基线完全相同。门控 0.45 下 hard FPR 仍 2/20；目标规则最优点 0.54（241 正/2 负）但 0.45 已接受 243 正/2 负，无需降阈值。
- `recall_k=40`：相对 r30 候选召回 +3.4pp 但没有转化为更多 top-5 命中（chunk any 同为 67.8%）；source strict 77.5%；0.45 下 hard FPR 升到 15%（3/20）；延迟约 2× → 不采用。
- 权重：0.8/0.2 仅 +0.4pp（p=0.857）；0.6/0.4 显著变差 -2.6pp（p<0.001）；0.5/0.5 chunk any -1.1pp 但 source strict +2.2pp（p=0.113，粒度 trade-off）。
- 延迟：同 query 交替复测 6 条（14 线程）：k20 7.17s / k30 11.63s（1.62×）/ k40 14.62s（2.04×）；本机当前绝对延迟比 2026-12-16 基准 1.447s/query 慢约 5×（主机负载/状态差异），故只采信同轮相对倍率；首轮内联测到的 r40 5.31s < r30 13.16s 属主机漂移，已丢弃并用交替复测结果替换。
- 结论：**默认保持 `RAG_RECALL_K=20`、0.7/0.3、门控 0.45**；质量优先可设 `RAG_RECALL_K=30`（+5.6pp 候选召回 / +2.2pp chunk any，约 1.6× rerank 延迟，未达统计显著）。父子文档 / chunk 参数 / query 侧 bge 前缀未做。
- 顺带修复：HF 缓存探测优先级回归（`~/.cache/huggingface` 只有 embedding 导致 reranker 加载失败）；增量扫描脚本现在支持 `--score-cache` 分数缓存、逐 query 进度与 `--latency-only` 交替延迟复测。

### 6.3.2 Query 侧 BGE 指令前缀实验（负结果，2026-12-21）

`eval/query_prefix_experiment.py`（`eval/output/query_prefix_v3.json`）：只给 query 侧 embedding 加 BGE 中文官方指令「为这个句子生成表示以用于检索相关文章：」，文档索引/金标不动；`recall_k=20`、权重 0.7/0.3。

| 变体 | v3 候选召回 | v3 候选 source | 正样本距离门控空 | 负样本距离拦截空 | 留出集候选召回 |
|---|---:|---:|---:|---:|---:|
| baseline（空前缀） | **77.9%** | **88.8%** | **0.4%** | 55.6% | 100% |
| BGE 指令前缀 | 76.8%（-1.1pp） | 87.6%（-1.2pp） | 3.0% | 60.0% | 100% |

- 前缀让向量距离分布整体偏移：8 条正样本被 0.96 距离门控提前拦掉（空结果 0.4%→3.0%），候选召回/候选 source 都略降；负样本空率略升（55.6%→60.0%）但得不偿失。
- 候选召回是精排上界且已下降，**未继续做精排与父子文档改造**；默认 `RAG_QUERY_PREFIX=""`（保留可选环境变量/参数，见 `rag_core/search.py` `LocalEmbeddings.query_prefix`）。
- 知识点：模型卡的 “suggest to add instruction / 不加只轻微下降” 是通用建议，必须在自有数据分布上实测；改 query 表示会同时影响向量距离门控阈值，不能只看向量召回。

### 6.4 两级可答性门控标定

**第一级：向量距离 `MAX_DISTANCE=0.96`**（`eval/output/calibration_v3.json`，100 正 + 45 负）：

| 负样本组 | n | FPR @ 0.96 |
|---|---:|---:|
| easy（天气/菜谱/电影等明显离题） | 25 | 4.0%（1/25） |
| hard（近域但库内没有：版本/新特性/价格） | 20 | 95.0%（19/20） |
| combined | 45 | 44.4%（20/45） |

- 100 正 + 45 负上 P=0.833、R=1.000、F1=0.909；F1 最大点 0.87，但 hard FPR 仍有 60%。
- 结论：单一距离阈值只能拦明显离题，**不能替代充分性判断**；阈值是检索层接受率，不是幻觉率。

**第二级：reranker top-1 分数 `MIN_RERANK_SCORE=0.45`**（267 正 + 45 负，规则：正样本接受率 ≥ 90% 下负样本误放行最少；扫描最优点 0.46，线上取整 0.45）：

| 指标 | 仅距离 0.96 | + reranker 门控 0.45 |
|---|---:|---:|
| 正样本接受率 | 99.6%（266/267） | **90.3%**（241/267） |
| easy FPR | 4.0%（1/25） | **0.0%**（0/25） |
| hard FPR | 95.0%（19/20） | **10.0%**（2/20） |
| combined FPR | 44.4%（20/45） | **4.4%**（2/45） |
| final hit@5（chunk any, /267） | 68.9%（184） | 65.5%（175） |

- 残余 2 条 hard 负样本：`FastAPI 4.0 的路线图是什么？`（0.831）、`RAGAS 0.3 的 faithfulness 指标怎么实现？`（0.632）→ 门控减少但不能消灭"近域但库内没有"，所以还需要 Agent 路径拒答/回答层充分性（后者待校准）。
- Wilson 95% CI：正样本接受率 86.1%~93.3%；combined FPR 1.2%~14.8%；hard FPR 2.8%~30.1%（n=20，样本小）。
- 阈值在同分布测试集上标定、负样本仅 45 条，不代表真实流量分布。

### 6.5 端到端评估（80 正 + 20 负，新口径 `eval/output/e2e_v2_summary.json`）

`eval/eval_e2e.py` 跑直接 RAG 链路；v2 使用 `deepseek-v4.1-flash` 作答、独立 judge `gpt-6-luna`、`reasoning_effort=none`、澄清后的 `JUDGE_PROMPT`：

| 指标 | 值 | 95% CI |
|---|---:|---|
| 可回答问题 n | 80 | — |
| 实际作答 | 63 | — |
| 有效拒答（资料不足） | 17（21.3%） | — |
| 其中空检索（门控/距离拦截） | 12 | — |
| faithfulness（作答项） | 98.4%（62/63） | 91.5%~99.7% |
| relevance（作答项） | 96.8%（61/63） | 89.1%~99.1% |
| unsupported claim rate | 1.6%（1/63） | 0.3%~8.5% |
| 负样本拒答准确率 | 100.0%（20/20） | 83.9%~100% |
| 负样本空检索 | 19/20 | — |

2×2 交叉表（检索命中 × 回答忠实）：True/True **42**、True/False **1**、False/True **20**。

- 新模型 + 独立 judge 下不再是 100% 上界：63 作答中 1 条检索命中但被判不忠实、2 条相关度不过；20 条未命 gold chunk 的回答仍被判忠实（可能命中近重复/等价块），faithfulness ≠ correctness。
- 历史口径（v1，旧 `deepseek-chat` 回答+judge，`e2e_summary.json`）：60 作答 / 20 拒答、faithfulness/relevance 100%；保留对比，不再作当前对外口径。
- 延迟（v2，本机当前负载）：检索 P50 7.6s / P95 9.2s（此前空闲时段约 2.0s，CPU 负载敏感）；生成 P50 1.4s；judge P50 1.3s。

### 6.6 多轮 query rewrite 评估（40 条，新口径 `multiturn_v2_summary.json`）

v2（改写模型 `deepseek-v4.1-flash`、reasoning none、澄清辅助 prompt）与 v1 结果一致：raw 37.5% → rewritten 85.0%（chunk any，Wilson CI 24.2~53.0% vs 70.9~92.9%）；配对 +47.5%（95% CI +32.5~+62.5，p<0.001）；改写错误 0 次、40/40 实际发生改写；both=15、only_raw=0、only_rewritten=19、neither=6；空检索 15→2。旧 v1 文件（`multiturn_v1_*`，`deepseek-chat`）保留历史对比。

边界：只评估检索命中；不评估改写后最终回答；测试集/改写同模型族有偏置；40 条 CI 宽约 ±13~15pp。

### 6.7 Agent 全链路评估（`eval/eval_agent.py`）

- 真实组件：`McpSessionManager` 启动 `mcp_rag_server.py` 加载工具；`create_agent` + `AnswerabilityMiddleware` + `ToolRoundGuardMiddleware(2)` + `InMemorySaver` + `deepseek-v4.1-flash`（reasoning none）；多轮样本先 `aupdate_state` 预置 history 再走 `resolve_query` 改写。`RECURSION_LIMIT=12`（完整栈步数预算），`AGENT_MAX_TOOL_ROUNDS=2`。
- 覆盖：正样本（20）、负样本（easy 10 + hard 20）、多轮（10）；支持 `--sufficiency` / `--no-rewrite` 消融；比例 Wilson CI；错误写 `error` 字段而非伪装拒答；JSONL 保存每轮检索 `context` 供重评/引用核验。

**v2 当前口径（2026-12-20，澄清 `SYSTEM_PROMPT`/`JUDGE_PROMPT` + 工具护栏，`agent_eval_v2_summary.json`）**
- 单轮正样本 n=20：tool_called **100%**、answered **100%**、retrieval_hit **70.0%**（CI 48.1~85.5%）、faithful **90.0%**（18/20）、relevant **100%**（20/20）、errors 0；
- easy n=10：empty_retrieval/refused/refusal_correct 均 100%；hard n=20：empty_retrieval 65%（13/20）、refused/refusal_correct 100%；
- 多轮 n=10：rewrite_changed 100%、tool_called 100%、retrieval_hit 80%、answered 100%、faithful/relevant 100%、errors 0；延迟（与 seed7 并行跑，CPU 争用）均值 18.0s / 最大 48.2s；
- 占位引用 **0 条**（v1 7 条/22 个）；基线 seed42/seed7 护栏均未触发。
- **seed 方差（seed=42/7/13，`agent_eval_v2_seed7/13_summary.json`）**：answerable hit **70%/65%/55%**、faithful 90%/90%/93.8%、relevant 均 100%、answered 100%/100%/80%（seed13 refused 20%，护栏触发 2 次收束调用）；easy empty 100%/90%/100%（拒答正确均 100%）；hard empty 65%/65%/55%（拒答正确均 100%）；多轮 hit 80%/90%/90%、faithful 100%/88.9%/88.9%、relevant 均 100%。errors 均 0、占位引用 0；**波动 hit 55~70%、answered 80~100%，单次结果不可过度解读**。
- **v2 消融（seed=42）**：
  - `--sufficiency`（`agent_eval_v2_sufficiency_summary.json`）：正样本 tool/hit 70%/refused 0%/faithful 100%/relevant 100%；easy/hard 拒答 100%；多轮 hit 80%、refused 10%、answered 90%、faithful/relevant 100%；errors 0；护栏触发 1 次且 `tools=[]` 收束调用成功产出回答（无固定提示回退）。无新增拒答收益 → 继续默认关闭。
  - `--no-rewrite`（`agent_eval_v2_norewrite_summary.json`）：正样本 hit 75%、refused 5%（1/20）、answered 95%、faithful 89.5%、relevant 100%；easy/hard 拒答 100%；多轮 rewrite_changed 0%、hit 70%、refused 10%、answered 90%、faithful/relevant 100%；errors 0 → 保留 rewrite（多轮 hit -10pp / answered -10pp，与 v1 及离线 40 条同向）。
- **v2 三 judge 模型家族对照**（gpt-6-luna / deepseek-v4.1-flash / claude-haiku-5-5，`agent_eval_v2_claude_judge_summary.json`）：两两 faithful 一致率 96.7% / 98.3% / 95.0%，relevant 98.3~100%，context/refusal_appropriate/refused 均 100%；Claude 最严格（answerable faithful 85%、relevant 95%），自评 deepseek 100%/100%，gpt 90%/100%。人工复核 4 条分歧（`agent_eval_v2_manual_spotcheck.json`）：pos-7 1/MRR 反推名次、pos-17 四象限自行推导 → 自评偏松；pos-4 Claude 过严；pos-15 轻微口径混合。三模型仍同网关/账号。
- **v2 引用语义核验**：30 条作答行 86 个引用，**84/86=97.7%** 有原文支撑，2 条不支持；占位引用 0。已纳入 `eval/agent_eval_report.py` 综合报告（`agent_eval_v2_report.json`：基线+3 seed+消融+三 judge 一致率+引用核验）。

**v1 历史口径与消融（澄清 prompt/护栏与默认 limit 12 之前，`agent_eval_v1_*` / `*_sufficiency` / `*_norewrite`）**
- v1 基线：正样本 tool/answered 100%、hit 65%、faithful 95%、relevant 100%；hard empty 55%、拒答 100%；多轮 hit 80%、answered 90%、faithful/relevant 100%；延迟 12.7s。
- `--sufficiency`：正样本 tool 19/20、hit 12/20、refused 1/20（pos-18 GraphRecursionError，非检查器误拒）、faithful 18/19、errors 1；hard empty 65%、拒答/正确 100%；多轮同基线；延迟 13.7s（max41.5s）。无额外拒答收益 → 保持默认关闭。
- `--no-rewrite`：多轮 rewrite_changed 0%、hit 70%、refused 20%、answered 80%、faithful/relevant 100%；延迟 12.4s、errors 0 → 保留 rewrite。
- 单次消融受温度 0 非确定性影响（29/29 作答文本变化）；`reasoning none vs low` 5 条正样本：hit 2/5→5/5、faithful 5/5→4/5、延迟 18.9→32.0s，小样本默认仍 none。
- v1 独立 judge 对照：context/faithful/relevant 98.3%、refused 100%、refusal_appropriate 81.7%；v1 引用语义核验：80/82=97.6%，7 条回答/22 个占位引用（已加 `normalize_answer_refs` 兜底）。

**其他可信度补强**
- 手工留出集扩展到 **40 条**（`eval/holdout_manual_v2.json`，v1 12 条保留）：Rerank+门控 **source strict/chunk any 97.5%（39/40，CI 87.1~99.6%）**；混合检索/普通相似度 95.0%/92.5%、MMR 85.0%/80.0%、随机基线 source strict 4.7%/chunk any 1.6%（`eval/output/retrieval_holdout_v2.json`）。只测检索；n=40 CI 仍不窄且仍同 docs 语料。
- 人工抽检 8 条（v1，`agent_eval_v1_manual_spotcheck.json`）：6 条一致通过；独立 judge 抓到 pos-17 过度概括；mt-007 暴露 rubric 矛盾。
- 反馈并入：`scripts/merge_reviewed_feedback.py` 支持 approved+gold_chunk_ids 合并（校验/去重/默认新文件），暂无真实复核数据未执行。

```bash
python eval/eval_agent.py --positives 20 --negatives-easy 10 --negatives-hard 20 --multiturn 10 \
  --seed 42 --jsonl eval/output/agent_eval_v2.jsonl --summary eval/output/agent_eval_v2_summary.json
python eval/rejudge_agent_eval.py --jsonl eval/output/agent_eval_v2.jsonl \
  --judge-model deepseek-v4.1-flash --output eval/output/agent_eval_v2_self_judge.jsonl \
  --summary eval/output/agent_eval_v2_self_judge_summary.json
python eval/verify_citations.py --jsonl eval/output/agent_eval_v2.jsonl \
  --judge-model gpt-6-luna --jsonl-out eval/output/agent_eval_v2_citations.jsonl \
  --summary eval/output/agent_eval_v2_citations_summary.json
```

### 6.8 评估局限（主动说）

1. **语料自源**：`docs/` 是本项目笔记/面试题/踩坑故事，测试集由这些 chunk + LLM 生成；evidence + 多金标只能修正"答案在别的文档"，不能消除"自己考自己"的外部效度问题。
2. **judge 同源已有缓解但非根治**：默认主模型 deepseek-v4.1-flash，三家族对照 `gpt-6-luna`/`claude-haiku-5-5`/自评 `deepseek-v4.1-flash`：两两 faithful 一致 95.0~98.3%、context/refusal_appropriate/refused 100%；Claude 最严格（answerable faithful85%、relevant95%），自评最宽松（100%）；三者仍同属 OpenCode Go 网关/账号，外部 API/人工标注仍未做。`refusal_appropriate` 澄清 prompt 后一致率 100%。
3. **阈值同分布**：门控阈值在 267 正 + 45 负上标定，负样本量小；换语料/换 reranker 后端需重标定。
4. **小样本/seed 波动**：多轮 40 条、端到端正/负 80/20、hard 负 20 条；Agent 3 seed 间 hit 55~70%、answered 80~100%，CI 宽；手工留出集扩到 40 条。
5. **Agent 全链路 v2 与 v2 消融/多 seed 已完成，sufficiency 仍默认关闭**：seed42/seed7 基线 errors 0、占位引用 0；v2 `--sufficiency` 无增益（护栏触发 1 次收束成功）、`--no-rewrite` 多轮 hit/answered 各 -10pp；详见 6.7。
6. **端到端是直接 RAG 链路**：不含 MCP 工具选择、多轮改写与 Agent 循环；`eval_agent.py` v2 60 条结果见 6.7；`eval_e2e`/`eval_multiturn` 已按新模型口径复跑（v2 输出），旧 v1 文件保留历史对比；直接 RAG 评估仍不等于 Agent 全链路。

---

## 七、工程化：存储 / 限流 / 配置 / API / 流式

### 7.1 记忆与 MySQL（单一真相源 + 展示/采集层）

**为什么两套存储分工**：

| 组件 | 角色 | 原因 |
|---|---|---|
| LangGraph `AsyncSqliteSaver` | Agent 记忆唯一真相源 | 框架统一管理消息状态，避免手动拼历史导致格式混用/重复累积 |
| MySQL `conversations` | 历史展示层（`/history`） | 用户查阅历史、按租户隔离；写失败只记日志，不阻断回答 |
| MySQL `feedback` | 反馈采集层（`/feedback`） | up/down + 问题/回答/评论，供 bad case 回流 |

- 路径由 `DATA_DIR` 决定（容器 `/app/data`，本地 `rag_api/data`），compose 挂 `./data:/app/data`，`docker compose down` 后记忆不丢。
- `SummarizationMiddleware`：`HISTORY_TRIGGER_MESSAGES=20` 触发摘要，`HISTORY_KEEP_MESSAGES=10` 保留最近消息；settings 校验 keep < trigger；避免 token/延迟/DB 无限增长。
- MySQL 用 `aiomysql.create_pool`（lazy 双检锁，`MYSQL_POOL_SIZE=5`，`connect_timeout=5`，`autocommit=False`），写操作显式 `commit()`；lifespan 关闭时 `pool.close()` + `wait_closed()`。
- `save_exchange` 合并写入 human+ai 同一事务，减少连接/提交次数；`ensure_table()` 幂等建 `conversations` 与 `feedback`；启动期建表失败只告警不阻断启动，首次访问时延迟重试。
- MCP session 常驻且单飞重连（并发失败只重建一次）；打开失败回收子进程；`/readyz` 通过 `send_ping` 探活；索引 manifest 新鲜但加载失败会自动重建。
- `/history` 查询带 `owner = principal`，按 `id` 稳定排序（同秒不飘），`limit` 夹在 1~100。

### 7.2 Redis 限流（P0 落地细节）

- 客户端：`redis.asyncio.Redis`（非阻塞事件循环），超时 2s。
- **Lua 原子脚本**：`INCR` 与 `TTL/EXPIRE` 整体在 Redis 单线程执行；若 `INCR` 与 `EXPIRE` 分两条命令，进程在中间崩溃会留下无 TTL 的 key，租户被永久限流。脚本同时对 `ttl < 0` 的历史脏 key 补 `EXPIRE`。
- 维度：按 `principal`（不是原始 key，避免日志泄漏密钥），key 为 `rate:{principal}`；窗口 60s；超限返回 429 + `Retry-After`（剩余 TTL）。
- **fail-open**：Redis 连接异常只记日志并放行 + 指标 `rag_redis_fail_open_total`；限流是保护措施，不能成为新单点。
- `/chat`、`/chat/stream`、`/feedback` 限流；`/history` 不限流（展示层流量小）。

### 7.3 鉴权、租户隔离与输入边界

- `verify_key`：缺 Header / 非 Bearer → 401；key 不在列表 → 403；匹配用 `hmac.compare_digest` 恒时比较；返回 `principal_of(key) = sha256(key)[:16]`（不含密钥本身）。
- **生产 fail-closed**：`APP_ENV=production` 时未配置 `API_KEY/API_KEYS` 启动直接报错；配置了默认 `dev-key-change-me` 也报错。开发环境允许默认 key 并打印警告。
- 多 key：`API_KEYS=key_alice,key_bob`，每个 key 一个租户；`API_KEYS` 优先于 `API_KEY`。
- 输入边界：`Message` 字符串约束（1~`MAX_MESSAGE_CHARS=8000`，空白裁剪）→ 超长 422；`thread_id` 1~48 必填；`FeedbackRequest` 各字段有长度上限、`rating` 仅 `up/down`。
- 隔离：记忆 key `principal:thread_id`；MySQL 历史/反馈按 `owner` 过滤。

- **LLM 提供方适配**：`rag_core/llm.py` 统一构造 ChatOpenAI/AsyncOpenAI，httpx event hook 注入 `User-Agent: rag-agent-service/1.0` 与 `x-opencode-session`（按租户线程，非 ASCII/空格哈希）；OpenCode Go 端点 `https://opencode.ai/inference/go/openai/v1`，模型 `deepseek-v4.1-flash`（OpenAI 兼容 + tools/1M context）；API Key 填 `.env` 的 `OPENCODE_API_KEY`（优先于旧 `DEEPSEEK_API_KEY` 与旧系统环境变量）；`reasoning_effort` 仅 OpenCode Go 发送：辅助任务固定 none、主 Agent 由 `OPENCODE_REASONING_EFFORT` 控制（默认 none）。

### 7.4 配置（pydantic-settings）

`rag_api/settings.py::Settings` 统一读取 `.env`/环境变量：

- 字段覆盖：`APP_ENV`、DeepSeek/模型、护栏（`RECURSION_LIMIT=12/AGENT_MAX_TOOL_ROUNDS=2/MAX_TOKENS`，校验 4×轮次+4 ≤ limit）、输入/历史窗口、query rewrite、sufficiency、限流、MySQL/连接池、Redis、DATA_DIR、CORS。
- 校验：`Field(ge=1)`、`gt=0`；`model_validator` 检查 `HISTORY_KEEP_MESSAGES < HISTORY_TRIGGER_MESSAGES`；`cors_origin_list` 在 production 拒绝空或 `*`；rewrite/sufficiency 模型缺省回退 `AGENT_MODEL`。
- `api_agent.py` 从 `settings` 派生模块常量（保留模块级名字，测试用 monkeypatch，如 `m.RATE_LIMIT_PER_MINUTE`、`m.ENABLE_QUERY_REWRITE`）。

### 7.5 API 一览

| 方法 | 路径 | 鉴权/限流 | 说明 |
|---|---|---|---|
| GET | `/` | 无 | 存活简单信息 |
| GET | `/healthz` | 无 | 存活探针：进程能响应即 ok |
| GET | `/readyz` | 无 | 就绪探针：Agent/MCP 为核心；MySQL/Redis 只报告不阻断；核心未就绪 503 |
| GET | `/metrics` | 可选（`METRICS_TOKEN`） | Prometheus 文本指标（`prometheus_client`） |
| GET | `/demo` | 无 | 同源返回 `client.html` 演示前端 |
| POST | `/chat` | Bearer + 限流 | 一次性回答：`{reply, thread_id, citations, invalid_citations}` |
| POST | `/chat/stream` | Bearer + 限流 | SSE 具名事件流 `token/tool/citations/error/done` |
| GET | `/history?thread_id=&limit=` | Bearer | 只返回本租户该 thread 记录，limit 夹 1~100 |
| POST | `/feedback` | Bearer + 限流 | `{thread_id, rating: up\|down, question?, answer?, comment?}` → 写 feedback 表 |

### 7.6 SSE 真流式与事件协议

- `iter_answer_text(agent, message, config)` 从 `agent.astream(..., stream_mode="messages")` 过滤：跳过 ToolMessage、跳过带 `tool_call_chunks` 的 AI chunk；其余 AI 文本立即逐块产出——**不依赖"是否调用过工具"的布尔状态机**，所以纯文本回答也能真流式，工具调用前的说明文字也不会丢。
- 事件格式：`event: <type>\ndata: <json>\n\n`：
  - `token`：`{"text": "..."}` 逐 token；
  - `tool`：`{"name":"search_knowledge","calls":N,"empty":bool}`（从最终 state 的 ToolMessage 解析）；
  - `citations`：`{"items":[{source, chunk_id, ref, cited}], "invalid_refs":[...]}`（仅当有引用时发）；
  - `error`：`{"error":"..."}`（友好错误，不泄漏内部信息）；
  - `done`：`{"thread_id","elapsed_ms","error"?: true}`。
- **中间件拒答不走 token 流**：流结束后若没有 token，`_last_state_answer` 从最终 state 的最后一条 AI 消息取固定拒答并作为 token 发出。
- **工具轮次护栏**：`ToolRoundGuardMiddleware.wrap_model_call/awrap_model_call` 在模型节点内部（不新增图节点）统计最后一条 human 之后的 AI tool_calls 轮数；超过 `AGENT_MAX_TOOL_ROUNDS=2` 时不执行这批工具，而是用 `tools=[]` + 收束指令在**同节点**再调一次模型，只基于已检索资料回答或拒答；若收束调用失败/为空/仍含 tool_calls，回退固定 `LOOP_GUARD_TEXT`。指标 `rag_tool_round_guard_answered_total` / `rag_tool_round_guard_fallback_total`；API 层 `/chat`、`/chat/stream` 还捕获 `GraphRecursionError` 返回 200 降级文本（流式 `done` 带 `fallback: true`），不暴露 500。
- **客户端断连**：`except asyncio.CancelledError` 只记录不 yield，`finally` 只做清理；绝不在 `finally` 中 yield（避免 `GeneratorExit` / `RuntimeError`）。
- 非流式 `/chat` 同步返回 `citations` / `invalid_citations`。

### 7.7 错误处理

`friendly_error(e)` 按异常类型 + HTTP 状态码映射（401 认证失败、429 请求过频、超时、MySQL 不可用等），不返回 `str(e)`，避免泄漏 API key/路径/SQL；服务端完整异常打日志。`/history` 读失败返回 503；回答过程中 MySQL 写失败只记日志不影响回答；Redis 故障 fail-open。

---

## 八、可观测性

1. **结构化日志**（`rag_core/logging_utils.py`）：单行 JSON 写 stderr，覆盖 `ts/level/event` + 请求字段（method/path/status/elapsed_ms/request_id/trace_id）。中间件生成/透传 `X-Request-ID`，并在响应头返回 `X-Trace-ID`。
2. **Prometheus 指标**（`rag_core/metrics.py`，基于 `prometheus_client`）：
   - HTTP：`rag_http_requests_total{method,path,status}`、`rag_http_request_duration_seconds`（`path` 是路由模板，未匹配路径聚合为 `<unmatched>`；未捕获异常也记 `status=500`）；
   - 对话：`rag_chat_requests_total{channel}`、`rag_stream_chunks_total`、`rag_stream_first_token_seconds`（`/chat/stream` 首 token 延迟 TTFT；HTTP duration 对 StreamingResponse 只覆盖响应建立）；
   - 限流：`rag_rate_limited_total`、`rag_redis_fail_open_total`；
   - 改写：`rag_query_rewrite_total/_changed_total/_failed_total`；
   - 充分性：`rag_sufficiency_checks_total/_insufficient_total/_errors_total`；
   - 引用/反馈：`rag_citations_returned_total`、`rag_invalid_citations_total`、`rag_feedback_total{rating}`；
   - 业务结果：`rag_empty_retrieval_total`、`rag_refusal_total`、`rag_no_tool_call_total`、`rag_tool_round_limit_total`、`rag_agent_recursion_fallback_total`。
   - 标签必须低基数（不把 thread_id/query/原始 URL 当标签）；注册表带锁防并发首次注册冲突。
   - **多 worker 聚合**：设置 `PROMETHEUS_MULTIPROC_DIR`（启动 Python 前，目录存在可写且清空）时 `render()` 用 `MultiProcessCollector`；单进程用独立 `CollectorRegistry`。
   - **访问保护**：设置 `METRICS_TOKEN` 后 `/metrics` 需要 `Authorization: Bearer <token>`（常量时间比较）；未设置时保持开放。
   - **就绪探活**：`/readyz` 在 MCP 对象可用时调用 `send_ping` 往返探活，子进程卡死返回 503。
3. **监控栈**（可选）：
   - `monitoring/prometheus.yml`：15s 抓取 `agent-api:8000/metrics`，加载告警规则；
   - `monitoring/alerts.yml`（14 条）：5xx 比例、非 LLM 路由 HTTP P95>5s、非流式 `/chat` P95>30s、流式首包 TTFT P95>20s、限流尖峰、Redis fail-open、空检索率、拒答率、改写失败、非法引用、充分性错误、MCP 错误率/P95/服务不可达；
   - `monitoring/grafana/provisioning` + `rag-agent.json` 仪表盘；
   - `docker-compose.monitoring.yml`：Prometheus + Grafana（11.3.0）+ Jaeger（all-in-one 1.62.0），端口只绑 127.0.0.1；给 agent-api 开 OTel 并指向 Jaeger OTLP。
4. **OpenTelemetry**（`rag_core/tracing.py`，默认关闭）：`OTEL_TRACING_ENABLED=1` 时初始化 `TracerProvider` 并通过 OTLP HTTP 导出；未装 SDK/未开启为 no-op，不影响启动；中间件创建 `http.request` span（method/path/status/request.id）；`X-Trace-ID` 与日志 `trace_id` 关联。
5. **边界**：MCP 已拆独立 streamable-http 服务并暴露 `/metrics`（Prometheus `rag-mcp` job 抓取），服务端 span 通过 JSON-RPC `_meta` 的 `traceparent` 接续 API trace（2026-12-22 实跑验证，见 `P0_OPTIMIZATION_NOTES.md` 第 22 章）；MCP 服务边界支持可选 Bearer 鉴权（`MCP_AUTH_TOKEN` 默认空=关闭，生产需配置）与进程内固定窗口限流（默认 60/min，单 MCP 进程内有效；多副本需共享存储/网关限流），指标 `rag_mcp_auth_failures_total`/`rag_mcp_rate_limited_total`；告警 14 条：延迟已按路由分档（非 LLM 路由 HTTP P95>5s；非流式 `/chat` P95>30s；流式首包 TTFT P95>20s；`rag_stream_first_token_seconds` 为真实首 token 指标），阈值基于本机小样本实测，线上需按真实分布复标定；Grafana 默认密码需改、仪表盘未加 MCP 面板；`/metrics` 可用 `METRICS_TOKEN` 保护但默认开放、`/demo` 仍公开，生产需隔离/鉴权；`agent-mcp` 重启已不再导致 API worker 退出（2026-12-22 P10.2 owner 任务隔离），停机期间请求快速返回 500 友好错误，`/readyz` 在未就绪时调用 ping 触发后台单飞重连。

---

## 九、Docker 与部署

### 9.1 当前 Dockerfile 要点（非 root 多阶段）

```dockerfile
# Stage 1: builder —— 只负责编译/装依赖
FROM python:3.12-slim AS builder
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock .
RUN pip install --no-cache-dir --prefix=/install -r requirements.lock \
    -i https://mirrors.aliyun.com/pypi/simple/ \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --trusted-host mirrors.aliyun.com --trusted-host download.pytorch.org \
    --timeout 300 --retries 10

# Stage 2: runtime —— 不带编译器，非 root 运行
FROM python:3.12-slim
WORKDIR /app
COPY --from=builder /install /usr/local
ENV HOME=/home/app
ENV HF_HOME=/home/app/.cache/huggingface
ENV HF_ENDPOINT=https://hf-mirror.com
COPY docs/ ./docs/
COPY rag_core/ ./rag_core/
COPY faiss_index/ ./faiss_index/
COPY mcp_test/mcp_rag_server.py ./mcp_test/mcp_rag_server.py
COPY rag_api/api_agent.py ./rag_api/api_agent.py
COPY rag_api/settings.py ./rag_api/settings.py
COPY rag_api/client.html ./rag_api/client.html
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --home-dir /home/app --no-create-home \
       --shell /usr/sbin/nologin app \
    && mkdir -p /app/data /home/app/.cache/huggingface \
    && chown -R app:app /app /home/app
USER app
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"
EXPOSE 8000
CMD ["sh", "-c", "...清空 PROMETHEUS_MULTIPROC_DIR...; exec uvicorn rag_api.api_agent:app --host 0.0.0.0 --port 8000 --workers ${UVICORN_WORKERS:-1}"]
```

> Dockerfile 构建依赖：torch CPU wheel 从 PyTorch index 单独 `--no-deps` 安装，其余依赖从镜像源装（去掉 `--extra-index-url`），避免 pip 从 PyTorch index 慢速拉 numpy/sympy（之前一次完整构建约 60 分钟，拆分后 pip 阶段约 5.4 分钟）。

### 9.2 Compose 要点

- `mysql`：`mysql:8`，端口 `127.0.0.1:${MYSQL_HOST_PORT:-3306}:3306`，密码 `${MYSQL_PASSWORD:-root123}`，healthcheck `mysqladmin ping`；
- `redis`：`redis:7`，端口 `127.0.0.1:${REDIS_HOST_PORT:-6379}:6379`，healthcheck `redis-cli ping`；
- `postgres`：`postgres:16-alpine`，端口 `127.0.0.1:${POSTGRES_HOST_PORT:-5432}:5432`，库/用户 `${POSTGRES_DB:-agent}`/`${POSTGRES_USER:-agent}`，healthcheck `pg_isready`；`agent-api` 的 `POSTGRES_DSN` 与之对齐；
- `mcp-rag`：复用 `rag-agent:smoke` 镜像，独立容器运行 `python mcp_test/mcp_rag_server.py`（`MCP_TRANSPORT=streamable-http`，容器内 8001，宿主机映射 `127.0.0.1:${MCP_HOST_PORT:-8001}:8001`），带 `/healthz`、`/metrics` custom route，不传 LLM 密钥（只传检索配置 env 与 `MCP_AUTH_TOKEN`/`MCP_RATE_LIMIT_PER_MINUTE`）；
- `agent-api`：build `.`、固定 `image: rag-agent:smoke`、`env_file: .env`，注入 `MYSQL_HOST=mysql`、`REDIS_HOST=redis`、`MCP_URL=http://mcp-rag:8001/mcp`、`MCP_AUTH_TOKEN`、`CHECKPOINTER_BACKEND=postgres`、`POSTGRES_DSN`、`UVICORN_WORKERS=2`、`PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus_multiproc`、`HF_HOME=/home/app/.cache/huggingface` 等；`depends_on` 用 `condition: service_healthy`（mysql/redis/postgres/mcp-rag）；
- 卷：`./hf_cache:/home/app/.cache/huggingface`、`./data:/app/data`（SQLite 回退）；开发期额外挂载 `rag_api/mcp_test/rag_core/docs/faiss_index`（mcp-rag 挂 `rag_core/mcp_test/docs/faiss_index/hf_cache`；改代码 `restart` 即可）；
- 非 root 挂载权限：Linux 宿主机需 `sudo chown -R 10001:10001 hf_cache data`。
- 监控 overlay：`docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up -d`（同时给 `mcp-rag` 打开 OTel 指向 Jaeger；Prometheus 增加 `rag-mcp` 抓取 job）。
- 本地 DB/Redis 单独启动：`docker compose -f docker-compose.db.yml up -d`。

### 9.3 部署排障与已知阻塞

- 镜像：3.51 GB → 历史口径 2.42 GB；2026-12-21 实测 `rag-agent:smoke` DISK USAGE **2.51 GB** / CONTENT SIZE **538 MB**（多阶段去编译器 + CPU 版 torch 下载量 5 GB→600 MB + 模型下载移出构建期走 volume；新增 Postgres checkpointer 依赖后比 2.49/533 略增）。
- 历史踩坑：C 盘满导致 `unpigz corrupted`；Docker 数据迁 D 盘；compose 变量插值 `MYSQL_ROOT_PASSWORD` 与 API 的 `MYSQL_PASSWORD` 一致；Windows wheel 不能给 Linux 容器用；HF 缓存路径探测（用户 HOME 缓存可能只有 embedding，排在仓库缓存后）；checkpoints 必须挂目录而不是文件；**host 端口 3306/6379/8000 可能被其他本地服务占用 → compose 已支持 `MYSQL_HOST_PORT/REDIS_HOST_PORT/POSTGRES_HOST_PORT/MCP_HOST_PORT/API_HOST_PORT` 与 smoke 脚本端口参数覆盖**；**httpx AsyncClient 的 request event hooks 必须是 async 函数**（同步 hook 会报 `object NoneType can't be used in 'await' expression`，导致 MCP HTTP 会话启动失败）。
- 构建镜像源：Dockerfile 支持 `--build-arg APT_MIRROR=... PIP_INDEX_URL=...`（compose 读 `.env` 的 `DOCKER_APT_MIRROR` / `DOCKER_PIP_INDEX`；`docker_smoke.py` 用 `--apt-mirror` / `--pip-index`）；本机默认 `deb.debian.org` 下载 build-essential 超过 10 分钟，切清华镜像 + 拆分 torch 安装后完整构建约 5.5 分钟。
- 当前验证状态（2026-12-21 **五容器已实测**）：本地 Docker Desktop Linux engine 执行 `python scripts/docker_smoke.py --skip-build --chat-smoke --keep --http-port 18080 --mysql-port 13306 --redis-port 16379 --postgres-port 15432 --mcp-port 18001` 通过——镜像 2.51GB/538MB、uid 10001、HEALTHCHECK；`agent-mysql`/`agent-redis`/`agent-postgres`/`agent-mcp`/`agent-api` 全部 healthy；`/readyz` = `{"status":"ready","checks":{"agent":true,"mysql":true,"redis":true}}`；`/healthz` `/metrics` `/demo` 与 MCP `/healthz` 200；agent-api 以 `--workers 2` 运行（`docker top` 两个 worker + `/tmp/prometheus_multiproc/counter_10.db`、`counter_11.db`、`histogram_*.db` 聚合）；真实 `/chat` + `/chat/stream`（SSE `token`+`done`）+ `/history`（MySQL）+ `/feedback`；Postgres `checkpoints/checkpoint_blobs/checkpoint_writes/checkpoint_migrations` 建表成功，thread `ddd26fba85a3c49a:docker-smoke` 写入 14 条（复跑累计 24 条）；MCP `/metrics` 有 `rag_mcp_tool_calls_total{tool="search_knowledge"}` 3、`rag_mcp_results_returned_total` 5、`rag_mcp_empty_results_total` 2；API `/metrics` 有 `rag_mcp_calls_total`/`rag_mcp_call_duration_seconds`、`rag_chat_requests_total`；`docker compose restart agent-api` 后 healthy、`/history` 仍返回 8 条（含历史 volume 数据）；Postgres 过期清理实测：手工插入旧 thread（UUIDv6 2026-10-07）后运行 `cleanup_expired_checkpoints(..., ttl_days=30)` 返回 deleted=1，旧 thread 消失、当前 thread 14 条保留；`docker compose down` 清理干净。运行期 `docker stats`：agent-api ~382MiB、mcp-rag ~458MiB、postgres ~28MiB、mysql ~436MiB、redis ~7MiB。未验证：监控 overlay 已于 2026-12-22 实跑（8 容器、两个 target up、12 规则 health=ok、Grafana 查询有数据、Jaeger 跨服务 trace 同一 traceId、`McpServiceDown` pending→firing→清除；同时修复 `_meta` trace 透传与 Grafana datasource uid），GitHub 托管 runner 的 `Docker Smoke` 已实跑（run `51037139713` 成功，约 6m06s；首次 run `51033715293` 因 clean checkout 缺 `.env` 失败，workflow 加 `cp .env.example .env` 后通过）。

---

## 十、工程门禁与仓库约定

| 项 | 当前状态 |
|---|---|
| 测试 | pytest：199 单元 + 4 集成 = 203；单元用假 Agent/MySQL 池/Redis，分钟级；集成需 hf_cache 模型与 faiss_index |
| Lint / 类型 | `ruff check .` 全过；`mypy` 覆盖 17 个运行时模块（`rag_api/api_agent.py`、`rag_api/settings.py`、全部 `rag_core/*.py` 含 `llm.py`/`checkpointing.py`/`mcp_guard.py`、`mcp_test/mcp_rag_server.py`）；脚本/`eval/`/测试未覆盖 |
| CI | `.github/workflows/ci.yml`：push/PR 跑 ruff + mypy + 单元测试（集成跳过） |
| Docker Smoke | `scripts/docker_smoke.py`（build → id=10001 → HEALTHCHECK → compose 全栈健康/探针 → 可选 `--chat-smoke` `/chat`/SSE/`/history`/`/feedback` → 清理）+ 手动 workflow（第一步校验 compose 配置再构建镜像，最小权限 + 按 ref 并发取消；2026-12-22 托管 runner run `51068046044` 通过）；2026-12-21 本地 `--chat-smoke` 全链路实测通过 |
| 依赖锁定 | `requirements.lock` 锁定直接依赖（含 `torch==2.14.1+cpu`、`prometheus-client==0.27.0`、OTel 1.46.1）；`requirements-dev.txt` 锁定 pytest/httpx/ruff/mypy；传递依赖未全量哈希锁定 |
| 仓库清理 | 已删 `first_test/`、`langchain_test/`、`langgraph_test/`、`stream_test/`、`rag_api/test/`、`usage_log.md`、`mcp_test/` 非生产脚本；`mcp_test/` 仅 `mcp_rag_server.py`；`.dockerignore`/`pyproject.toml` 失效项同步清理 |
| 语料冻结 | `docs/` 是 RAG 语料（98 篇 / 617 chunk），与 `faiss_index/index_manifest.json` 指纹绑定；改 docs 必须重建索引并重跑评估；根目录笔记不进语料；`scripts/split_notes.py` 会覆盖 docs，勿随意运行 |

---

## 十一、面试高频问答（按主题）

### A. 基础与架构

#### 1. 为什么用 MCP，而不是普通 `@tool`？

- 普通 `@tool` 与 Agent 同进程、硬编码；MCP 把工具独立成 Server（compose 中为 streamable-http 独立服务，本地可回退 stdio 跨进程通信），任何 MCP Client 可调用。
- 好处：工具与 Agent 解耦、可独立部署/重启/复用/跨语言；代价是运维复杂度与性能（子进程环境变量传递、session 管理）。
- 本项目使用常驻 session：`MultiServerMCPClient` + `load_mcp_tools(session)`，且有断线重建，不是每次调用重开子进程。

#### 2. 完整数据流？

`/chat` 或 `/chat/stream` → verify_key（principal）→ rate_limit（Redis Lua）→ 有历史时 resolve_query 改写 → Agent（AnswerabilityMiddleware + ToolRoundGuardMiddleware + SummarizationMiddleware + checkpointer）→ MCP 常驻 session（streamable-http 独立服务）→ search_knowledge → 距离门控 0.96 → 混合检索 Top-20 → Rerank Top-5 → reranker 门控 0.45 → `[source#chunk_id]` → 空结果 middleware 拒答 / 非空生成 → 引用校验 → SSE 具名事件 / JSON 响应 → MySQL 展示层。记忆由 LangGraph checkpointer 持久化（SQLite/Postgres）。

#### 3. 为什么 RAG，不直接微调？

1. **知识更新**：改文档→重建索引，微调要重训；2. **可溯源**：返回 `source#chunk_id` 和 citations，微调不能；3. **成本**：本地 embedding 192MB + 离线；4. **可控拒答**：检索层门控 + middleware 拒答。微调适合改风格/格式/领域语感，RAG 管"说什么"，可以叠加。

#### 4. 为什么要 Docker？镜像怎么从 3.51GB 到 2.42GB？

环境一致/隔离/一条命令启动/可复现。三招：多阶段构建去掉 build-essential；CPU 版 torch 砍掉 CUDA 全家桶（下载 5GB→600MB）；模型移出构建期走 volume。另加部署硬化：非 root uid 10001、HEALTHCHECK、DB/Redis 只绑 127.0.0.1、requirements.lock。

### B. 检索与多想一步

#### 5. chunk_size 怎么定？

`chunk_size=300`、`overlap=50`，分隔符 `\n\n → \n → 。！？ → 空格`。理由：中文短句语义密度高，300 字符约一段；overlap 15% 防止边界切断；中文加句号/问号/叹号。诚实说：**没有系统网格搜索**，是经验值 + 效果观察，是可改进点。

#### 6. MMR 是什么？

Maximal Marginal Relevance：`λ·Sim(query,chunk) - (1-λ)·max Sim(chunk,已选)`（默认 λ=0.5）。它在 **chunk 级**做多样性，不是文档级；同文档差异大的 chunk 也可能都选。项目里 MMR 多样性最高但精确匹配吃亏（v3 chunk any 40.4% vs 相似度 55.4%），想按来源去重需额外做 `diverse_by_source`。

#### 7. 混合检索与 RRF？

向量检索语义相似但对关键词/术语不敏感；BM25 字面匹配强但不懂语义。加权 RRF：`Σ weight/(k+rank)`（k=60，向量 0.7 / BM25 0.3）。RRF 用**排名**融合，绕开不同检索器分数量纲不可比的问题。等权 0.5/0.5 实测反而比纯向量差——较弱一路被拉高话语权。同分按 `chunk_id` 稳定排序保证确定性。

#### 8. Rerank 为什么要两阶段？实测多少？

交叉编码器要把 `(query, doc)` 拼一起 token 级交互，每个候选一次前向；617 chunk 全量单查询要几分钟，不可行。双塔独立编码可预计算毫秒级，先筛 20，再精排 5。实测 CPU 20 候选约 1.45s（基准 6 query；冷查询 1.4~7s，负载高可达 13s）。Reranker 模型约 1.1GB/278M 参数，懒加载 + 双检锁 + 并发上限 1。

#### 9. 检索不到内容怎么办？（拒答三层）

- 检索层两级门控：距离 0.96（拦明显离题）→ reranker top-1 < 0.45 视为资料不足返回空；
- Agent middleware：空检索 `jump_to=end` 注入「根据现有资料无法回答。」，不再调用模型；
- 可选充分性检查（默认关）：非空资料再 LLM-as-checker，false 拒答，失败 fail-open；
- prompt 规则与引用要求是最后软约束。
- 真实取舍：hard FPR 95%→10%，正样本接受率 90.3%；残余 2 条 hard 负样本说明不能消灭近域负样本，需要充分性/更强模型。

#### 10. `MAX_DISTANCE=0.96` 和 `MIN_RERANK_SCORE=0.45` 怎么定的？

- 第一级：100 正 + 45 负（easy 25 + hard 20）算 top-1 距离分布 + 扫 101 个阈值；0.96 在 100 正上覆盖上界且优于 1.0；但 hard 负样本 FPR 仍 95% → 引入第二级。
- 第二级：`rerank_experiment.py` 记录 267 正 + 45 负的 rerank 分数，`analyze_rerank.py` 扫阈值；规则为正样本接受率 ≥ 90% 下负样本误放行最少，扫描最优 0.46、线上取 0.45；hard FPR 10%，combined 4.4%。
- 口径诚实：阈值是检索层接受率不是幻觉率；在同分布测试集标定、负样本量小，换语料/reranker 要重标定；`RAG_MIN_RERANK_SCORE=off` 可关。
- 不能只用距离阈值：第一级 F1 最大点 0.87 时 hard FPR 仍 60%——近域但库内没有的问题需要语义/回答层判断。

#### 11. 多轮追问为什么直接检索不行？query rewrite 怎么评估？

指代/省略追问缺少独立语义（"那它为什么……"），直接检索命中率 37.5%。`resolve_query` 从 checkpointer 读最近历史，用独立 rewriter 生成独立查询，失败/超时回退原问题；与评估共用 prompt/清洗。评估要配对比较 raw vs rewritten：40 条样本 raw 37.5% → 改写 85.0%，配对 bootstrap 差 +47.5%（p<0.001）；同时记录 both/only_rewritten/neither 与改写失败数，避免"没改写成功所以没变化"的误读。边界：只评检索命中、同模型生成偏置、40 条 CI 宽。

#### 12. 怎么防止 Agent 死循环 / Token 爆炸 / 记忆膨胀？

- `recursion_limit=12`（默认，完整中间件栈可容纳 2 轮工具调用 + 最终回答）：超过抛异常，友好错误返回 / 护栏优先收束；
- `max_tokens=2000`；
- `SummarizationMiddleware`：20 条触发摘要、保留 10 条；
- 输入 `MAX_MESSAGE_CHARS=8000`；空检索 middleware 提前结束少一轮模型调用；系统 prompt 约束简洁。
- 话术：护栏分确定性（空检索跳转、递归/长度上限）→ 语义级（充分性检查）→ 软约束（system prompt）。

### C. 评估

#### 13. RAG 评估用了什么指标 / 方法？

- 检索：source strict/relaxed、chunk any/all、candidate@20、precision、MRR、nDCG@5、diversity；Wilson CI + 配对 bootstrap；随机基线组合公式精确算。
- 门控：FPR/FDR（按 easy/hard/combined 分组），不是"幻觉率"。
- 端到端：LLM-as-judge 评 faithfulness / relevance / unsupported claim / refusal，2×2（retrieval_hit × faithful）区分检索问题与生成问题。
- 多轮：raw vs rewritten 配对检索命中率。
- Agent：`eval_agent.py` 真实 MCP + Agent + middleware + multi-turn + judge（待跑）。

#### 14. 为什么同时报 source 级和 chunk 级？

source 级只要同文档任一 chunk 命中就算对，会高估（v3：74.5% vs chunk any 65.5%，差 9.0pp）；但单凭 source 也会因为近重复/多 answer 文档低估，所以用 evidence chunk + 近重复多金标（3-gram Jaccard ≥ 0.8）扩展 `gold_chunk_ids/gold_sources`，同时报 strict/relaxed 与 chunk any/all。**同一个改动在 source 级可能不显著、chunk 级显著**（Rerank vs 混合：source +1.1% p=0.659 vs chunk +6.0% p=0.009）。

#### 15. 随机基线有什么用？

没有基线就不知道 57% 是高还是低。组合公式 `1 - C(N-n,k)/C(N,k)` 精确算期望命中（不是模拟）。早期 2 篇/30 条时基线 84.1%，所有策略近 100% 是天花板效应；扩语料+测试集后基线降到 3.0%（旧口径）/ v3 5.3%（source strict）/0.9%（chunk any），Rerank 等差异才显现。它也说明"测试集大小/语料规模决定评估可信度"。

#### 16. 你的评估有什么局限？

主动说：① 语料/测试集同源 + LLM 生成，人工留出集仅 12 条手工检索题，独立 judge 仅换模型家族（同网关）；② 阈值同分布标定、负样本小；③ 多轮 40 条/端到端 80+20/Agent 60 条样本 CI 宽，seed42/seed7 波动 0~10pp、LLM 温度 0 仍非确定；④ v2 端到端 63 作答/17 拒答、faithful 98.4%，旧 v1 100% 仅保留历史；⑤ v2 引用语义核验 84/86=97.7%，仍有 2 条结论超出引用原文；⑥ 检索/标注仍是瓶颈（faithfulness ≠ correctness）。

#### 17. 端到端 / 多轮 / Agent 评估结果怎么报？

按第六节：端到端 v2 63 作答/17 拒答，faithfulness 98.4%/relevance 96.8%、负样本拒答 100%；多轮 37.5%→85.0%；Agent 全链路 v2 60 条（seed42）：正样本 faithful 90%/relevant 100%、negative easy/hard 拒答 100%、多轮 hit 80%/answered/faithful/relevant 100%；errors 0、占位引用 0；seed7 对照 hit 65%/多轮 hit 90%/answered 90%；v2 sufficiency 无增益（护栏触发 1 次收束成功）、no-rewrite 多轮 hit 70%/answered 90%；独立 judge 一致 faithful 96.7%、引用语义 84/86=97.7%；诚实说明单次/小样本/同网关 judge 局限。

### D. 记忆与 Agent 机制

#### 18. 多轮记忆怎么实现？为什么不用 MySQL 存记忆？

LangGraph checkpointer 唯一真相源：本地 SQLite 持久化 `./data/checkpoints.db`，compose 用 Postgres `AsyncPostgresSaver` 支持多 worker（每请求只传当前轮消息，Agent 自动按 thread_id 加载历史）；容器重建/重启靠持久化保留。MySQL 只做展示层：早期手动从 MySQL 拼历史与 checkpointer state 打架（消息格式混用、历史重复累积）；统一后展示层与状态层解耦。SummarizationMiddleware 控制历史窗口。

#### 19. InMemorySaver vs PostgresSaver vs AsyncSqliteSaver？

InMemory 进程内存、重启丢，适合测试；Sqlite 持久化到文件，单机/单 worker 本地开发方便；Postgres 多实例共享，适合生产多 worker（已接入：compose 默认 `AsyncPostgresSaver` + 多 worker + TTL 清理；本地默认 SQLite 单进程）。

#### 20. thread_id 跨用户会串吗？认证和授权的区别？

- 修过真实越权（IDOR）：原来 `thread_id` 默认 `user_001` + 单共享 key + `/history` 无鉴权 → 任何人可按 thread_id 读别人会话。
- 现在：`thread_id` 必填；`API_KEYS` 多 key 每 key 一租户；记忆 key `principal:thread_id` 结构性隔离；历史表 `owner=principal` 过滤；`hmac.compare_digest` 恒时比较；生产禁止默认 key（fail-closed）。
- **认证（你是谁）≠ 授权（你能读什么）**：给 `/history` 挂 Depends 只是认证，根因是系统没有"身份"；必须引入租户身份并在数据层过滤。水平越权 vs 垂直越权、401 vs 403、限流 fail-open vs 鉴权 fail-closed 都要能区分。

### E. 安全、API 与流式

#### 21. API Key 鉴权 + 限流怎么设计？

见 7.3、7.2：`Header` + `Depends` 依赖注入；401 缺凭证 / 403 无效 key；principal = sha256(key)[:16]；多 key 租户隔离；限流按 principal，`redis.asyncio` + Lua 原子 `INCR/EXPIRE`，60s 固定窗口，20 次/分钟，429 + Retry-After，fail-open（Redis 故障不能拖垮主流程）；Redis 崩溃/脏 key 不能永久拉黑租户。

#### 22. 为什么用 `incr + expire` 会有坑？怎么修？

两条命令非原子：`INCR` 后进程崩溃/网络异常未执行 `EXPIRE`，key 永不过期，计数只增不减 → 租户被永久限流。修法：Lua 脚本把 `INCR` + `TTL` + 条件 `EXPIRE` 在 Redis 单线程原子执行；对历史 `ttl<0` 的 key 补过期时间；异步客户端避免阻塞事件循环。

#### 23. SSE 流式怎么实现的？为什么旧版是"假流式"？

- 旧版用 `saw_tool/pending/started` 布尔状态机，只有调用过工具后才向外 yield，纯文本回答要等 Agent 全部结束才一次性吐出 → 假流式。
- 现在用 `stream_mode="messages"`，过滤 ToolMessage 与带 `tool_call_chunks` 的 AI chunk，其余文本立即产出（`iter_answer_text`），不依赖"是否调用过工具"。
- 协议升级为具名事件 `event: token|tool|citations|error|done` + JSON data；客户端按空行切帧并缓冲跨 chunk 内容（TextDecoder `{stream:true}` 防多字节截断）；`citations` 解析自最终 state 的 ToolMessage（不经 token 回调）。
- 断连：`CancelledError` 不 yield；`finally` 只清理不 yield，避免 `GeneratorExit`/`RuntimeError`。

#### 24. 错误信息怎么处理？

`friendly_error` 用异常类型 + HTTP 状态码映射友好提示，不把 `str(e)` 返回客户端（防泄漏 API key/路径/SQL）；日志记完整异常。不要用自然语言子串匹配（`"rate" in msg` 会误匹配 generate/operate）。

#### 25. MySQL 为什么用 aiomysql 连接池？展示层怎么容错？

同步 PyMySQL 在 async 路径阻塞事件循环，之前只能 `to_thread`，每次新建连接无复用。现在 `aiomysql.create_pool` 懒加载（双检锁）、`MYSQL_POOL_SIZE=5`、`autocommit=False` 显式 commit、lifespan 优雅关闭；`save_exchange` 合并写两行；展示层写失败只打日志不阻断回答，读失败返回 503。

#### 26. 配置和部署怎么硬化？

- pydantic-settings 统一模型/范围/关系校验（keep < trigger）；生产 CORS 禁 `*`；生产无 key/默认 key 启动即失败。
- Docker：非 root uid 10001、HOME/HF_HOME 改 `/home/app`、HEALTHCHECK `/healthz`、镜像只 COPY 需要的文件（含 settings.py/client.html）；compose：DB/Redis 只绑 `127.0.0.1`、healthcheck + `depends_on: service_healthy`、密码变量统一；requirements.lock 锁直接依赖 + CPU torch；启动日志/环境变量文档同步。

### F. 性能、评估工程与运维

#### 27. 最难定位的性能问题？

MCP 每次工具调用 35~44s。读 `langchain_mcp_adapters` 源码发现 `client.get_tools()` 文档写着每次 tool call 新建 session——等于每次重开子进程 + 重载 torch/embedding/FAISS/BM25/reranker。改 `client.session()` + `load_mcp_tools` 常驻 session：44s → 12.9/7.3/7.3s；再修工具同步函数为 async + `anyio.to_thread` 避免阻塞 MCP server 事件循环；加读超时与启动预热。教训：**不要相信没测过的数字**（旧文档 2~3s / 50~100ms 都是错的）；演进：P0 加断线自动重建。

#### 28. 并发高怎么优化？现在还有什么瓶颈？

已做：全程 async（Agent astream/ainvoke、MCP 工具 async + 线程池）、MCP 独立 HTTP 服务 + 常驻 session、Redis 异步限流 Lua、aiomysql 池、检索精确 query LRU 缓存、Rerank 并发上限 + 懒加载双检锁、模型预热、Postgres checkpointer + 多 worker + 过期清理、Prometheus 多进程指标聚合。瓶颈：CPU 上 Rerank 1.4~7s 是延迟大头；限流固定窗口有边界 2× 突发，可换滑动窗口/令牌桶（当前规模够用）。Rerank 优化别盲目上 ONNX/INT8（已实测无收益/漂移），有效的是缓存 + 并发控制 + 预热。

#### 29. 缓存怎么从"删掉"到"重新加上"？

早期 Redis 聊天缓存 key 含 `context_version`（MySQL 行数），每轮 +2 → 命中率结构性 0，删掉。P1 重新设计为**精确 query 的进程内 LRU 缓存**（默认 256，key = query + recall_k/final_k/阈值等配置 + 开关），只对完全相同的检索查询复用结果，不依赖对话版本；进程级（多副本各自预热），命中跳过粗排/精排；缓存 API 与测试保证阈值变化不会命中旧结果。面试可讲：不是"缓存不好"，是原来的 key 假设错了；加缓存前先算命中率与失效条件。

#### 30. Reranker 性能基准（负结果）？

6 query × 20 候选：torch 14 线程/512 1.447s 为基线；max_length 384/256 无收益（文本未触及截断）；8/4 线程更慢（2.2/2.4s）；ONNX FP32 0.80x 更慢；INT8 0.98x 且分数漂移（top5 重合 4.33/5，max diff 0.35）→ 不采用。保持 torch 默认与 512，现有 0.45 门控标定继续有效；换后端必须重标定。教训：先测量再优化、负结果也写进仓库、max_length 是上限不是耗时。

#### 31. 测试与 CI 体系？可测试性问题？

单元测试 199 个：FastAPI 假 Agent/假 MySQL 池/假 Redis，覆盖鉴权、租户隔离、校验、限流、SSE 协议、引用、middleware 拒答、query rewrite、settings/CORS、指标/日志（含线程安全、路由模板、500 记录、METRICS_TOKEN）、tracing（InMemorySpanExporter）、OpenCode Go 网关头/session/ChatOpenAI+AsyncOpenAI 构造、MCP 单飞重连/回收/ping/HTTP-stdio 配置切换/MCP `_meta` trace 上下文注入与调用期透传/owner 任务隔离与断线恢复/未就绪 ping 触发后台重连/MCP 边界鉴权与限流（401/429/隔离/指标/API 自动带 Bearer 头）、`/chat/stream` 首 token 延迟指标只记一次、MySQL 建表重试、chunk_id/manifest/索引一致性/索引自愈/POSIX 排序、HF_HOME 探测优先级、检索参数扫描纯函数、Query 侧 embedding 前缀只加 query 不加文档、三 judge 一致率/评估报告提取、checkpointer 后端校验/UUIDv6/过期 thread 清理；集成 4 个需要本地模型/索引并打 `integration` marker，CI 跳过。CI：ruff + mypy（17 个运行时模块）+ pytest 单元；Docker Smoke 手动 workflow；本地 `scripts/docker_smoke.py --chat-smoke` 已实测五容器全栈，2026-12-22 监控 overlay 8 容器实跑。早期发现 `eval/`/`scripts/` import 即执行无法测试 → 拆 `main()`/纯函数，可测试性是设计出来的；降级测试用阈值 `-1.0` 确定性触发。

#### 32. 可观测性怎么做的？

三支柱：logs（单行 JSON stderr，request_id/trace_id，含原始 path 与路由模板 route）、metrics（prometheus_client，低基数标签：path 用路由模板、未知路径 `<unmatched>`；注册表带锁；histogram bucket 累计；多 worker `PROMETHEUS_MULTIPROC_DIR` + MultiProcessCollector；可选 `METRICS_TOKEN`；MCP 独立服务 `/metrics` 暴露 `rag_mcp_tool_*`、边界 `rag_mcp_auth_failures_total`/`rag_mcp_rate_limited_total`，API 侧 `rag_mcp_calls_total`/`rag_mcp_call_duration_seconds`）、traces（可选 OTel OTLP，默认 no-op；中间件 http.request span；API 侧 `mcp.call_tool` span 通过 JSON-RPC `_meta` 的 `traceparent` 透传，FastMCP 从 `request_ctx.meta` 读取父上下文并建 `tools/call search_knowledge`/`mcp.tool.search_knowledge` span，Jaeger 已实看同一 traceId；X-Trace-ID 响应头与日志关联）。配套 Prometheus 两个抓取 job（`rag-agent`、`rag-mcp`）/14 条告警规则/Grafana provisioning+仪表盘（延迟按路由 + 流式 TTFT p95）/Jaeger overlay；2026-12-22 实跑验证 targets up、规则 health=ok、Grafana 查询有数据、`McpServiceDown` pending→firing→清除。注意 `/metrics` 不是监控系统，必须有采集/告警/展示；`config -q` 也不代表监控可用。

#### 33. 如果让你重做，会改什么？

按优先级：① 用新模型口径重跑旧 `eval_e2e`/`eval_multiturn`，并补人工留出集/多次重复消融（已完成 v2）；② 多 worker/Postgres checkpointer + 过期清理（已完成）；③ MCP 拆独立 HTTP 服务并接入指标/追踪、边界鉴权/限流（已完成）；④ 评估外部效度（独立 judge/人工留出集/多轮扩充，部分完成）；⑤ 检索质量（父子文档/chunk 参数；recall_k/权重/query 前缀已测）；⑥ 工程门禁扩大（mypy 已覆盖 17 个运行时模块，待补脚本/eval/tests；传递依赖哈希锁；Docker Smoke 已在 GitHub 托管 runner 实跑）；⑦ 产品安全收尾（引用语义核验、/metrics 已有可选 token 但 `/demo` 生产隔离、Grafana 密码、反馈自动回流、前端 E2E）；⑧ 用 uv/lock 管理依赖（当前已锁直接依赖）。

---

## 十二、项目数据速查

> 口径提示：本表仅作面试速查；原始数字以 `eval/output/*.json`、代码/配置与实测为准；`README.md` 为对外派生引用。

| 项 | 值 |
|---|---|
| 知识库 | 98 篇 / 617 chunk（langchain 12、notes 15、notes_interview 25、readme 13、stories 33） |
| 测试集 | v3 267 条（89 篇，多金标）；多轮集 40 条 |
| 向量模型 | bge-small-zh-v1.5（512 维，192MB）；Reranker bge-reranker-base（278M，约 1.1GB） |
| 检索参数 | `RAG_RECALL_K=20`、`RAG_FINAL_K=5`、RRF k=60 / 0.7 / 0.3、`RAG_RERANK_MAX_LENGTH=512`、`RAG_RERANK_CONCURRENCY=1`、`RAG_RETRIEVAL_CACHE_SIZE=256` |
| 门控 | `MAX_DISTANCE=0.96`、`RAG_MIN_RERANK_SCORE=0.45`、空检索固定拒答、充分性检查 `ENABLE_SUFFICIENCY_CHECK=0`（默认关） |
| 检索结果（v3） | source strict 74.5% / source relaxed 74.9% / chunk any 65.5% / chunk all 61.0% / candidate@20 77.9% / precision 0.141 / MRR 0.494 / nDCG@5 0.516 / diversity 3.55 |
| 端到端 | v2 新口径：80 正+20 负，63 作答、17 拒答（12 空检索）；faithfulness 98.4%、relevance 96.8%、负样本拒答 100%（v1 旧模型 100%） |
| Agent 全链路（v2 60 条×3 seed） | hit 70/65/55%、faithful 90/90/93.8%、relevant 均 100%、answered 100/100/80%；easy/hard 拒答 100%；多轮 hit 80/90/90%、faithful 100/88.9/88.9%；errors 0、占位引用 0；`--sufficiency` 无增益、`--no-rewrite` 多轮 hit 70/answered 90；三 judge 一致 faithful 95~98.3%；引用语义 84/86=97.7% | `agent_eval_v2_report.json` / `agent_eval_v2_summary.json` |
| 多轮 | raw 37.5% → 改写 85.0%（40 条，配对 +47.5%，p<0.001；v2 复跑一致） |
| 阈值标定 | 第一级 100 正+45 负（easy FPR 4%、hard 95%）；第二级 267 正+45 负（接受 90.3%、easy 0%、hard 10%、combined 4.4%） |
| 护栏 | `recursion_limit=12`、`AGENT_MAX_TOOL_ROUNDS=2`（wrap_model_call 超轮次收束，需 4×值+4 ≤ limit；GraphRecursionError API 降级）、`max_tokens=2000`、`MAX_MESSAGE_CHARS=8000`、历史 20 触发摘要/保留 10 |
| 限流 | `RATE_LIMIT_PER_MINUTE=20` 按租户，Lua 原子固定窗口 60s，fail-open，429 Retry-After |
| 存储 | LangGraph checkpointer（本地 SQLite `./data/checkpoints.db`；compose Postgres `AsyncPostgresSaver` + TTL 清理）；MySQL conversations/feedback（aiomysql pool=5）；Redis 限流 |
| 接口 | GET `/` `/healthz` `/readyz` `/metrics` `/demo` `/history`；POST `/chat` `/chat/stream` `/feedback` |
| SSE | 具名事件 `token/tool/citations/error/done`；`citations` items cited + invalid_refs |
| 测试 / 门禁 | 199 单元 + 4 集成 = 203；ruff；mypy 17 个运行时模块；CI；Docker 五容器 `--chat-smoke` 已实测（2026-12-21），GitHub 托管 runner Docker Smoke 已实跑 |
| 镜像 | 2.51 GB（CONTENT 538 MB）；非 root uid 10001；HEALTHCHECK；DB/Redis 绑 127.0.0.1 |
| 观测 | JSON 日志；`/metrics` prometheus_client（低基数路由模板、线程安全、可选 `METRICS_TOKEN`、multiproc 支持）；Prometheus/Grafana/Jaeger overlay；OTel 默认关 |
| 笔记同步提交 | `b103dd0`（后续修订见 `git log`；仓库清理 `58acf52` / 文档同步 `563ac0e`；本地 CLAUDE/INTERVIEW_DRILL 不入库） |

---

## 十三、可演示操作

```bash
# 本地基础依赖
docker compose -f docker-compose.db.yml up -d
cd rag_api && uvicorn api_agent:app --reload
# 演示页：http://127.0.0.1:8000/demo  |  文档：/docs

# 鉴权：不带 token 401 / 错误 token 403 / 正确 200
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"message":"MMR 是什么？","thread_id":"demo-1"}'

# SSE 具名事件流
curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"message":"MMR 是什么？","thread_id":"demo-1"}'

# 多轮改写：第二轮用代词
curl -s -X POST http://127.0.0.1:8000/chat ... -d '{"message":"那它和普通相似度有什么区别？","thread_id":"demo-1"}'

# 历史与反馈
curl -s "http://127.0.0.1:8000/history?thread_id=demo-1" -H "Authorization: Bearer $API_KEY"
curl -s -X POST http://127.0.0.1:8000/feedback \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"thread_id":"demo-1","rating":"down","question":"...","answer":"...","comment":"..."}'

# 探针 / 指标 / 演示页
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8000/readyz
curl -s http://127.0.0.1:8000/metrics | head

# 限流演示：连打 21 次，前 20 次 200，第 21 次 429（带 Retry-After）
# 降级演示：问"今天天气怎么样？" → 空检索 → 固定拒答
# 持久化演示：问一轮 → docker compose down → up -d → 用代词追问仍能理解

# 评估与基准（注意 API 余额/耗时）
python eval/eval_retrieval.py --test-set eval/test_set_v3_gold.json --k 5 --bootstrap 2000 --json eval/output/retrieval_v3.json
python eval/rerank_experiment.py --workers 4 --output eval/output/rerank_experiment_v3.json
python eval/analyze_rerank.py --experiment eval/output/rerank_experiment_v3.json --threshold 0.45 --output eval/output/rerank_analysis_v3.json
python eval/calibrate_distance.py --positives eval/test_set_v3_gold.json --negatives eval/negatives.json eval/negatives_hard.json --output eval/output/calibration_v3.json
python eval/eval_e2e.py --test-set eval/test_set_v3_gold.json --negatives eval/negatives.json eval/negatives_hard.json --answerable 80 --negative 20 --seed 42 --concurrency 3
python eval/eval_multiturn.py --test-set eval/multiturn_test_set_v1.json --jsonl eval/output/multiturn_v1.jsonl --summary eval/output/multiturn_v1_summary.json
python eval/benchmark_rerank.py --sample 6 --output eval/output/rerank_benchmark_v1.json

# 反馈 bad case 导出
python scripts/export_feedback_badcases.py --rating down --limit 100 --output eval/output/feedback_badcases.jsonl

# 测试 / 静态检查 / Docker 冒烟
python -m pytest -m "not integration" -q
python -m pytest -m integration -q
ruff check . && mypy
docker compose -f docker-compose.yml config -q
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml config -q
python scripts/docker_smoke.py --skip-build --skip-stack
python scripts/docker_smoke.py --chat-smoke --keep   # 真实全栈（需 .env 的 API_KEY；国内网络可加 --apt-mirror/--pip-index）
```

---

## 十四、RAG 延伸知识点

### 向量检索与距离

- embedding 把文本映射为高维向量（bge-small-zh-v1.5 为 512 维），语义相近方向接近。
- 归一化后 `||v||=||u||=1`，有 `||v-u||² = 2 - 2(v·u) = 2 - 2cos`，因此 **L2 距离与余弦单调对应**，可用 L2 排序；`MAX_DISTANCE=0.96` 是 L2 距离口径。FAISS 用 `IndexFlatL2` 暴力精确搜索，617 条规模毫秒级，百万级才需要 IVF/HNSW。
- bge 模型 query 侧是否加指令前缀是可优化点；当前 query/doc 都未加，应诚实说明。

### 向量库 / Embedding / Rerank 选型

| 向量库 | 定位 |
|---|---|
| InMemoryVectorStore | 内存，重启丢，适合测试 |
| FAISS | 索引库，快/轻量，需手动持久化（本项目选它） |
| Chroma | 向量数据库，自动持久化、元数据过滤 |
| Milvus / pgvector | 分布式亿级 / PG 扩展复用 |

| Embedding | 维度 | 特点 |
|---|---|---|
| bge-small-zh-v1.5 | 512 | 轻量中文好（本项目） |
| bge-base-zh-v1.5 / large | 768 / 1024 | 更准更慢更大 |
| text-embedding-3-small | 1536 | OpenAI 付费 |

| Rerank | 参数/大小 | 特点 |
|---|---|---|
| bge-reranker-base | 278M / 1.1GB | 本项目，中英双语，CPU 1.4~7s/20 候选 |
| bge-reranker-large | 560M / 2.2GB | 更准更慢 |
| bge-reranker-v2-m3 | 568M / 2.3GB | 多语言新版 |
| Cohere Rerank | 闭源 API | 需付费 |

### 双塔 vs 交叉编码器

- 双塔：query/doc 独立编码，可预计算，快但粗，用于大规模召回。
- 交叉编码器：`(query, doc)` 拼一起过模型，token 级交互，准但没法预计算，用于小规模精排。
- 两阶段：粗排 Top-20 → 精排 Top-5；`final_k` 是召回/上下文成本取舍。

### 混合检索 / RRF / MMR / 切分

- BM25：TF-IDF 改进，关键词匹配强；中文需 jieba 分词。
- RRF 用排名融合，规避量纲不同；加权版本让更可靠路权重更高；加权实验说明等权不总是更好。
- MMR 是 chunk 级多样性，不保证来源不同；按来源去重需要额外逻辑（`diverse_by_source`）。
- 切分策略：固定长度 / 递归字符（本项目 300/50 + 中英文分隔符）/ 语义切分 / 按 Markdown 结构切；太大混合主题 embedding 被平均，太小语义不完整。
- 评估指标：召回/精确/MRR/nDCG/多样性 + 随机基线 + 置信区间 + 端到端 faithfulness/relevance；阈值指标用 FPR/FDR；`1 - precision` 不是幻觉率。

### 工程化速查

- SSE 帧以空行结束，客户端要按帧缓冲并处理 UTF-8 多字节；事件协议升级是破坏性变更。
- asyncio：同步 I/O 必须移出事件循环；Redis/MySQL 用原生异步客户端 + 连接池；取消/断连时不要在 finally yield。
- Redis 原子性：多条命令组合需 Lua/事务；限流 fail-open、鉴权 fail-closed。
- 依赖/构建：CPU torch 省 90% 下载；wheel 平台相关；Docker 数据位置不要占 C 盘；dev volume vs 生产 COPY。
- 可测试性：import 时执行是设计缺陷；纯函数抽离便于单测；集成 marker 隔离重依赖；CI 是回归门禁。
- 文档即数据：`docs/` 语料与索引指纹强绑定，改文档必须重建索引并重跑评估。

---

## 十五、踩坑索引、迭代时间线与后续路线

### 15.1 踩坑索引（详细故事见 `LESSONS_LEARNED.md`，工程细节见 `P0_OPTIMIZATION_NOTES.md`）

| 类别 | 相关记录 |
|---|---|
| 模型 API / 依赖 / 网络 | LESSONS 故事 1–3 |
| 异步编程 / 生命周期 | LESSONS 4–5；P0 #1–3 |
| 流式输出 / 协议 | LESSONS 6；P0 #1；P3/P5 SSE 章节 |
| Docker / 磁盘 / 构建 | LESSONS 7、21–27、33；P6 配置/部署硬化 |
| MCP 协议 / session 性能 / 重连 | LESSONS 8；故事 26；性能故事；P0 #4 |
| 检索算法（RRF/MMR/Rerank/门控） | LESSONS 9–10、29–31；P0 P2 章节 |
| 评估可信度 / 测试集 / 语料 | LESSONS 15、28–31；P0 P2/P3/P4 |
| 记忆 / checkpointer / 摘要 | LESSONS 12–13、16–17；P0 #8 |
| 安全（错误泄漏/鉴权/越权/密钥） | LESSONS 18、32；P0 #5、#7 |
| 缓存演进 | LESSONS 19；P1 精确 query LRU 缓存 |
| 限流 | LESSONS 34；P0 #3（Lua 原子 + asyncio） |
| 配置 / 可观测性 / 门禁 | P0 P6/P7；`monitoring/` |
| 仓库清理 / 文档冻结 | P0 第十三章 |
| 依赖/环境/打包 | LESSONS 20、23–25；P6 requirements.lock |

### 15.2 迭代时间线

- **2026-10-08 ~ 10-14**：Docker 部署闭环（2.42GB）、抽公共模块 + 随机基线、两轮阈值标定（1.1→1.0→0.96）、Rerank 精排、扩语料/测试集、notes/07 拆题、API Key 鉴权、开发期 volume、Redis 限流。
- **2026-10-16 ~ 10-17**：MCP 常驻 session 修复 44s 慢问题；错误泄漏与越权修复；pytest/CI 起步；v3 267 条 + 617 chunk + 多金标 + source/chunk 双粒度 + 端到端 judge（旧口径 source 69.3% / chunk 59.9%）。
- **P0 稳定性**：真 SSE 流式、异步 Redis/MySQL、Lua 限流、MCP 断线重建、生产 fail-closed key、输入边界、`/history` 稳定排序、摘要窗口。
- **P1 性能/架构**：精确 query LRU 缓存、Rerank 并发上限、懒加载双检锁、`RAG_FINAL_K` 可配、index manifest、`/healthz` `/readyz`、`X-Request-ID`。
- **P2 可答性门控**：`final_k` 3→5；reranker 分数门控 0.45；重跑检索/端到端（当前数字：chunk any 65.5%、hard FPR 95%→10%、候选@20 77.9%）。
- **P3 Agent 拒答 + 多轮改写**：`AnswerabilityMiddleware`、`resolve_query`、40 条多轮集（37.5%→85.0%）。
- **P4 回答层充分性 + Agent 评估脚本**：`rag_core/sufficiency.py`、`eval_agent.py`；P9 已完成 60 条基线与消融（默认仍关）；MCP 输出 `[source#chunk_id]`。
- **P5 产品化**：SSE 具名事件 + 引用校验 + `/feedback` + `/demo` + `client.html`；aiomysql 连接池；Reranker 基准负结果。
- **P6 硬化 + 可观测性**：pydantic-settings、CORS 白名单、非 root/HEALTHCHECK/端口收敛、requirements.lock、JSON 日志 + `/metrics`、反馈导出。
- **P7 观测闭环 + 门禁**：prometheus_client 多进程、Prometheus/Grafana/Jaeger、OTel 可选追踪、mypy、Docker Smoke workflow。
- **2026-12-18 仓库清理与文档同步**：`58acf52` 删除早期学习/临时脚本并清理配置；`563ac0e` 记录清理并同步 README；`b103dd0` 将 `PROJECT_NOTES.md` / `LESSONS_LEARNED.md` / `P0_OPTIMIZATION_NOTES.md` 对齐 P0–P7（`INTERVIEW_DRILL.md` 与 `CLAUDE.md` 仅本地更新，不入库；根目录笔记不进 `docs/` 语料，索引不动）。
- **2026-12-20 P9.2 护栏收束质量 + v2 消融/多 seed**：`ToolRoundGuardMiddleware` 越限后先 `tools=[]`+收束指令再调一次模型基于已有资料作答/拒答（失败才回退固定提示），指标 `rag_tool_round_guard_answered_total`/`_fallback_total`。v2 基线 seed42：正样本 faith90/rel100、多轮 faith/relevant100、errors0、占位引用0；seed7 对照 hit65/多轮 hit90/answered90/faith88.9；v2 `--sufficiency` 无增益（护栏触发1次收束成功）、`--no-rewrite` 多轮 hit80→70/answered100→90；v2 独立 judge 一致率 context/relevant/refusal_appropriate/refused 100%、faithful96.7%；引用语义 84/86=97.7%；165 单元测试。
- **2026-12-20 P9.1 工具轮次护栏 + 新口径复跑**：`ToolRoundGuardMiddleware`（wrap_model_call，不新增图节点；`AGENT_MAX_TOOL_ROUNDS=2`）拦截单轮重复工具循环；`RECURSION_LIMIT` 10→12（完整中间件栈 before_model 节点也计步）+ Settings 校验 `4×轮次+4 ≤ limit`；`GraphRecursionError` 在 `/chat`、`/chat/stream` 降级 200/中文提示。e2e v2：63 作答/17 拒答、faithful 98.4%/relevance 96.8%；multiturn v2：37.5%→85.0% 同 v1；Agent v2：errors 0、护栏触发 1（pos-18）、占位引用 0、faithful 90%/relevant 95%、多轮 hit 80%/answered 100%；v2 独立 judge 重评一致率 context/relevant/refusal_appropriate/refused 100%、faithful 93.3%（自评 95% vs 独立 90%）；引用语义核验 87/88=98.9%。163 单元测试。
- **2026-12-20 P9 全量 Agent 评估 + 可信度补强**：60 条基线（独立 judge gpt-6-luna）正样本 faithful 95%/hit 65%、负样本拒答 100%、多轮 hit 80%；`--sufficiency` 无增益且 1 次 GraphRecursionError；`--no-rewrite` 多轮 hit 70%/answered 80%；独立 vs 自评一致率 context/faithful/relevant 98.3%、refused 100%；引用语义支撑 80/82=97.6%，归一 22 个占位引用；12 条手工留出集 Rerank 100%；8 条人工抽检；154 单元测试。
- **2026-12-20 OpenCode Go 适配（真实 key 已验证）**：新增 `rag_core/llm.py` 统一构造 ChatOpenAI/AsyncOpenAI，httpx event hook 注入自定义 UA + `x-opencode-session`，`/chat` `/chat/stream` 按 `principal:thread_id` 设置 ContextVar；`.env`/`.env.example` 切到 `https://opencode.ai/inference/go/openai/v1` + `deepseek-v4.1-flash`；发现旧 HKCU 环境变量 `DEEPSEEK_API_KEY` 优先级高于 `.env`，新增 `OPENCODE_API_KEY` 独立变量优先（`Settings.llm_api_key`、`resolve_llm_api_key()`）；发现 `deepseek-v4.1-flash` 默认 reasoning 会占满 judge 600 token 并让 Agent 触碰 recursion limit，OpenCode Go 下辅助任务固定 `reasoning_effort=none`、主 Agent 默认 `OPENCODE_REASONING_EFFORT=none`（可配 low/high/max）；真实 key 冒烟通过（ChatOpenAI 非流式/流式、tools function calling、AsyncOpenAI、judge/改写/充分性、`eval_agent` 1 条全链工具调用+judge 正常）；新增 12 个测试（单测 147，mypy 15 模块）。
- **2026-12-20 P8 加固**：指标低基数路由模板 + 未捕获异常记 500 + 可选 `METRICS_TOKEN`；MCP 并发单飞重连/打开失败回收/`send_ping` 就绪探活；MySQL 展示层启动非致命 + 延迟重试建表；索引损坏自愈 + POSIX 路径排序；充分性 JSON 解析稳健化；前端反馈面板 `[hidden]` 失效修复；系统提示补充资料非指令；mypy 扩至 15 个运行时模块（147 单元 + 4 集成）。
- **2026-12-21 P9.3 + Docker/MySQL/Redis 全栈实测**：评估可信度补强（seed13；三 judge 家族 claude-haiku-5-5，两两 faithful 一致 96.7%/98.3%/95.0%；40 条手工留出集 Rerank+门控 97.5%；`eval/agent_eval_report.py` 生成 `agent_eval_v2_report.json`）；本地 Docker Desktop 跑通 `scripts/docker_smoke.py --chat-smoke`（镜像 2.49GB / CONTENT 533MB、uid 10001、HEALTHCHECK、三容器 healthy、真实 `/chat` + SSE `/chat/stream` + MySQL 历史 4 条/反馈 1 条 + Redis 限流 key + checkpointer `data/checkpoints.db` + 重启恢复）；`rag_core/search.py` HF_HOME 候选非空探测；Dockerfile 镜像源 build args / compose 端口覆盖；168 单元 + 4 集成 = 172。
- **2026-12-21 检索参数扫描（负结果/取舍）**：`eval/retrieval_param_sweep.py` 扫描 recall_k 10~60 × 权重 0.7/0.3 附近 × 门控 0.45，结果 `eval/output/retrieval_param_sweep_v3.json` + `retrieval_param_latency_v3.json`；`recall_k=30` 仅 +2.2pp chunk any（p=0.064，留出集无变化）且 rerank 1.62×；`recall_k=40` 无额外 chunk 收益、hard FPR 15%、2.04×；0.7/0.3 权重最优（0.6/0.4 -2.6pp）→ 保持默认 20/0.45（30 作为质量优先可选）；修复 HF_HOME 候选优先级回归，`eval_retrieval.py`/`rerank_experiment.py` 增加参数 CLI，测试 168→174。
- **2026-12-21 Query 侧 BGE 指令前缀实验（负结果）**：`eval/query_prefix_experiment.py` 给 query 加 BGE 中文官方指令，不改索引；结果候选召回 77.9%→76.8%、候选 source 88.8%→87.6%、正样本距离门控空结果 0.4%→3.0%、留出集 100%→100% → 不再精排/不做父子文档，默认 `RAG_QUERY_PREFIX=""`；`LocalEmbeddings` 增加 `query_prefix` 参数与 `RAG_QUERY_PREFIX` 环境变量，测试 +1 → 175 单元。
- **2026-12-21 P10 生产化：Postgres checkpointer/多 worker + MCP 独立服务化（2026-12-21）**：新增 `rag_core/checkpointing.py`（SQLite/Postgres 后端 + advisory lock 串行 setup + UUIDv6 过期 thread 清理）；compose 新增 `postgres:16-alpine`、`mcp-rag` 独立 streamable-http 服务（`mcp_test/mcp_rag_server.py` 支持 HTTP、`/healthz` `/metrics`、`TraceContextMiddleware` + `rag_mcp_tool_*` 指标）、`agent-api` 2 workers + `PROMETHEUS_MULTIPROC_DIR` + `MCP_URL` + `POSTGRES_DSN`；API 侧 httpx hook 注入 `traceparent`、`mcp.call_tool` span 与 `rag_mcp_calls_total`；Prometheus 增加 `rag-mcp` job，告警 9→12；Dockerfile 拆分 torch CPU 安装（构建 60min→~5.5min）与多 worker CMD；修复 httpx async event hook；实测五容器全栈 + 重启 + Postgres 过期清理删除旧 thread；182 单元 + 4 集成 = 186，mypy 16 模块。（注：其中 HTTP 头 `traceparent` 透传在 12-22 实跑中失效，已改为 JSON-RPC `_meta`，见下条）
- **2026-12-22 监控 overlay 实跑 + 跨服务追踪修正**：本地 8 容器（主栈 5 + Prometheus/Grafana/Jaeger）实跑；修复 ① 跨服务 trace 断链——MCP SDK streamable-http 后台 `post_writer` 任务复制会话建立时 ContextVar，httpx hook 拿不到当前 `mcp.call_tool` 上下文，且服务端 `TraceContextMiddleware` 的 initialize span 被长会话任务组继承导致 FastMCP 忽略 `_meta`；最终改走 JSON-RPC `_meta` 注入 `traceparent`（manager 级 `_trace_headers` + `_trace_lock` 串行 + 包装 `session.call_tool`），移除服务端中间件与客户端 httpx hook，Jaeger 同一 traceId 含 `http.request → mcp.call_tool → tools/call search_knowledge → mcp.tool.search_knowledge`；② Grafana provisioning datasource 补显式 `uid: Prometheus`（与 dashboard 7 个 panel 一致，Grafana `/api/ds/query` 查询有数据）；验证两个 Prometheus target up、12 条规则 health=ok、`McpServiceDown` 约 80s pending→firing→清除、多轮 SSE（token/tool/citations/done）正常；新增发现：`agent-mcp` 停机约 96s 时两个 API worker 退出并被 supervisor 重启、`/readyz` 间歇 503（已在 P10.2 修复，见下条）；`HighHttpLatencyP95` 5s 阈值对非流式 `/chat` 过敏感；测试 +1 → 183 单元 + 4 集成 = 187。
- **2026-12-22 P10.2 MCP owner 任务隔离（修复停机拖垮 API worker）**：根因是 MCP SDK 的 `ClientSession`/`streamable_http_client` 在进入 CM 的任务里建 anyio task group，连接失败子任务异常会取消宿主任务；原先 session 在 FastAPI lifespan 任务里 `__aenter__`，MCP 停机时 ping/工具调用失败直接取消 lifespan → uvicorn worker 退出。方案：`McpSessionManager._owner` 独立 `asyncio.Task` 负责 `__aenter__/load_mcp_tools/等待 stop/同任务 __aexit__`，传输层取消只杀 owner 并清空 session/tools；`_open_locked/_close_locked` 统一管理 owner 生命周期与 generation；`call` 未就绪先重建；`ping` 未就绪时调用 `_schedule_reconnect()` 启后台单飞重建；`/readyz` 即使 `ready=False` 也调用 `ping` 触发恢复；新增 3 个测试（owner 隔离恢复、未就绪 ping 触发重连、readyz 未就绪仍 ping）→ 186 单元 + 4 集成 = 190。实测两次停 `agent-mcp`（第一次期间探针+`/chat`，第二次仅停机后直接 chat）：worker PID 全程不变、无 `Child process died`/`Application startup failed`；停机时 `/readyz` 503、`/chat` 6.9s 返回 500 友好错误；`mcp-rag` 恢复后无需重启 API，`/readyz` 回 200（后台重连）、`/chat` 成功（16.5s/5 citations）。
- **2026-12-22 P10.3 延迟告警按路由调优 + 真实流式首包指标**：发现 `HighHttpLatencyP95` 5s 对所有路由一视同仁，而非流式 `/chat` 正常 8~17s（LLM+检索）会误报 pending；同时发现 `/chat/stream` 的 `rag_http_request_duration_seconds` 实际只覆盖响应建立（Starlette `StreamingResponse` 先发 `http.response.start` 再迭代 generator，实测 2 次 P95≈7~24ms），不是首 token 时间。方案：`chat_stream` 在首个 token 事件前记录 `rag_stream_first_token_seconds`（TTFT，只记一次，含护栏/空回答回退分支）；`BUCKETS` 增加 `20.0`；告警拆分 3 条（规则 12→14）：`HighHttpLatencyP95` 排除 `/chat|/chat/stream` 仍 >5s、`HighChatLatencyP95` `/chat` >30s、`HighStreamFirstTokenP95` TTFT >20s；Grafana 面板改为按路由 p50/p95 + `stream TTFT p95` 曲线；新增 1 个单测（多 token 只记一次）→ 187 单元 + 4 集成 = 191。实测（干净重建 8 容器，2 次流式 + 2 次 `/chat`）：流式 HTTP duration P95≈0.007s 而 TTFT 2 次合计 20.14s（均值 10.07s）、P95 15.26s < 20s；`/chat` p95 9.75s < 30s，快速路由仅 `/healthz` p95≈0.01s；14 条规则 `health=ok`、活动告警为空（不再因正常 `/chat` pending）；Grafana datasource 查询 200。
- **2026-12-22 P10.4 MCP 服务边界鉴权/限流 + GitHub 托管 runner Docker Smoke 实跑**：新增 `rag_core/mcp_guard.py` 纯 ASGI 中间件（可独立单测）：`MCP_AUTH_TOKEN` 空=关闭，设置后仅 `/mcp` 要唯一 Bearer 头（期望值只存 SHA-256、双方摘要 `hmac.compare_digest`，缺失/错误 401 JSON+`WWW-Authenticate`，计 `rag_mcp_auth_failures_total`）；`MCP_RATE_LIMIT_PER_MINUTE` 默认 60/0 关闭，进程内固定窗口 60s（鉴权时按 `token:<sha256>` 否则 `ip:<host>` 分桶，线程安全+过期清理+4096 key 上限，429 JSON+`Retry-After`，计 `rag_mcp_rate_limited_total`，鉴权失败不占配额）；`/healthz` `/metrics` 免鉴权不占配额；API `_mcp_connection_config` 仅在 `MCP_URL`+token 非空时加 `Authorization: Bearer` 头，stdio/空 token 兼容；`Settings`/compose/`.env.example`/`pyproject.toml`（mypy 17 模块）同步；新增 `tests/test_mcp_guard.py` 12 测试 → 199 单元 + 4 集成 = 203。本地 compose 实测（token+30/min）：`/mcp` 无/错 token 401（失败计数 2）、正确 token 进入 FastMCP；API `/readyz` 200、`/chat` 13.5s 成功（5 citations），MCP `rag_mcp_tool_calls_total=3`；连续 45 次 POST `/mcp` 前 17 次 400 校验、后 28 次 429（首个 `Retry-After: 33`），`rag_mcp_rate_limited_total=28`。CI runner：首次 `Docker Smoke` run `51033715293`（head `59e7ccc`）镜像构建（8m11s）/非 root/HEALTHCHECK 成功，失败于 `compose config`（clean checkout 无 gitignored `.env`，`env_file: .env` 报错，import step 被跳过）；`.github/workflows/docker-smoke.yml` 校验前 `cp .env.example .env`；推送 commit `36269ea`（MCP 鉴权）+ `5f94352`（workflow 修复）后复跑 run `51037139713`（head `5f94352`）约 6m06s 全步骤 success（build 5m34s、uid 10001/HEALTHCHECK、base+monitoring compose config、非 root import）。
- **GitHub**：https://github.com/wzy106/rag-agent-service

### 15.3 剩余路线（与 `P0_OPTIMIZATION_NOTES.md` 第十四章一致）

1. API 余额恢复后补跑 `eval_agent.py`（60 条 + `--sufficiency`/`--no-rewrite` 消融），校准充分性 prompt 再决定是否开启。
2. MCP 独立 HTTP 服务（已完成，2026-12-21）的后续：独立扩缩容、Grafana MCP 面板；服务边界鉴权/限流已完成（2026-12-22 P10.4：可选 `MCP_AUTH_TOKEN` + 进程内固定窗口限流，多副本需共享存储/网关限流）；监控三件套已于 2026-12-22 实跑；MCP 停机拖垮 API worker 已由 owner 任务隔离修复（2026-12-22 P10.2）；延迟告警已按路由拆分为 5s/30s/20s 并新增真实 TTFT 指标（2026-12-22 P10.3），线上需按真实流量复标定阈值。
3. Postgres checkpointer 支持多 worker（已完成，2026-12-21）的后续：多副本/连接池压测、高可用。
4. 工程门禁补全：全量传递依赖哈希 lock；mypy 已扩到 17 个运行时模块（含 checkpointing.py/mcp_guard.py），脚本/eval/测试待补；Docker 五容器冒烟（2026-12-21）本地已跑通，GitHub 托管 runner 的 `Docker Smoke` 已于 2026-12-22 实跑成功（run `51037139713`，首次缺 `.env` 已通过 workflow `cp .env.example .env` 修复）。
5. 检索质量：父子文档/chunk 大小；残余 hard 负样本校准（recall_k/权重扫描已完成，query 侧 BGE 前缀已测为负结果，均保持默认 20/0.7/0.3/空前缀）。
6. 评估可信度：独立 judge、人工留出集、多轮集扩充。
7. 产品闭环：反馈 JSONL 人工复核后自动并入评估集；引用语义核验；前端 Playwright 冒烟。
8. 安全/部署：密钥管理/TLS/反代、Grafana 默认密码、其余告警阈值按线上分布调优（延迟告警已分路由调优）。
