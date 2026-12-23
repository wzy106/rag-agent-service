# 项目踩坑与复盘

> 记录项目开发过程中遇到的问题、分析过程和解决方案。
> 每个故事按"问题 → 分析 → 方案 → 收获"结构。
> **文档定位**：踩坑故事库 + 面试主线话术（回答"你是怎么一步步改好的"）。
> 配套：`PROJECT_NOTES.md`（全景手册/当前口径）、`P0_OPTIMIZATION_NOTES.md`（P0–P10 工程迭代日志与过程证据）、`INTERVIEW_DRILL.md`（闭卷自测）；原始事实数字以 `eval/output/*.json`、代码/测试与 `rag_api/settings.py`/`.env.example` 为准，README 只作对外引用。
> 最后更新：2026-12-23（核对 P0–P10.4、监控 overlay 8 容器实跑、MCP owner 隔离/边界鉴权限流与 GitHub 托管 runner Docker Smoke；历史故事保留当时口径）。

## 当前状态速览（2026-12-23 核对，先看这里）

> 下方故事 1–35 保留当时语境（很多数字是 v2/早期口径，例如 57.0%、249 条、583 chunk、"幻觉率 1%"），作为迭代记录；**本节与 README/PROJECT 只是摘要，原始数字以 `eval/output/*.json`、代码/测试、`rag_api/settings.py`/`.env.example` 为准；history 见 `P0_OPTIMIZATION_NOTES.md`**。

**当前评估口径（v3）**

1. **索引/测试集**：98 篇 → **617 chunk**；v3 **267 条**（89 篇，evidence chunk + 近重复多金标，3-gram Jaccard ≥ 0.8）。
2. **检索（final_k=5、两级门控 0.96/0.45）**：source strict **74.5%** / source relaxed 74.9% / chunk any **65.5%** / chunk all 61.0% / candidate@20 **77.9%**；随机基线 source strict 5.3% / chunk any 0.9%。**source 比 chunk 高 9.0pp**，只报 source 会高估。2026-12-21 参数扫描：`recall_k=30` 仅 +2.2pp chunk any（p=0.064 不显著、留出集 97.5% 无变化）且 rerank 约 1.6×；`recall_k=40` 无额外 chunk 收益、hard FPR 15%、约 2×；权重 0.7/0.3 最优 → 默认保持 20（详见故事 55）。Query 侧 BGE 指令前缀实测负结果（候选召回 77.9%→76.8%、正样本空检索 0.4%→3.0%，保持空前缀；详见故事 56）。
3. **两级门控**：第一级距离 0.96：easy FPR 4.0%、hard FPR **95.0%**（拦不住近域负样本）；第二级 reranker 分数 0.45：正样本接受 90.3%，easy FPR 0.0%、hard FPR **10.0%**、combined 4.4%。阈值是检索层接受率，不是"幻觉率"。
4. **端到端（80 正 + 20 负，v2 新口径）**：63 作答 / 17 拒答（12 空检索）；faithfulness **98.4%**（62/63，CI 91.5~99.7%）、relevance **96.8%**（61/63）、负样本拒答 100%（20/20，19/20 空检索）；2×2：42 hit+faithful / 1 hit+unfaithful / 20 miss+faithful。旧 v1（`deepseek-chat` 回答+judge）60/20、100% 是历史上界，不再混用。
5. **多轮改写（40 条，v2 新口径）**：raw 37.5% → 改写 85.0%（chunk any，配对 +47.5%，p<0.001）；与 v1 一致。
6. **Agent 全链路评估（v2，60 条×3 seed，新模型+澄清 prompt+工具护栏）**：seed42/7/13 正样本 tool 均 100%、hit **70% / 65% / 55%**、faithful 90% / 90% / 93.8%、relevant 均 100%、answered 100% / 100% / 80%（seed13 2 次护栏收束）；easy/hard 拒答正确均 100%（hard empty 65% / 65% / 55%）；多轮 hit 80% / 90% / 90%、faithful 100% / 88.9% / 88.9%；errors/占位引用均 0。v2 `--sufficiency` 无增益（护栏触发 1 次并成功用 tools=[] 收束作答）、`--no-rewrite` 多轮 hit 80→70%/answered 100→90%；三模型家族 judge 两两一致率 faithful 96.7% / 98.3% / 95.0%、context/refusal_appropriate/refused 100%；引用语义 84/86=97.7%；手工留出集扩到 40 条（Rerank+门控 97.5%）；综合报告 `eval/output/agent_eval_v2_report.json`。详见故事 51–53。
7. **Reranker 基准**：torch 14 线程/512 = 1.447s/query；ONNX FP32 0.80x、INT8 0.98x 且分数漂移 → 保持 torch 默认；现有 0.45 门槛标定继续有效。

**P0–P7 与清理新增了什么**（细节见 `P0_OPTIMIZATION_NOTES.md`，精炼故事见本文"P0–P7 补编"故事 36–47）

- **P0 稳定性**：真 SSE 流式（不依赖 tool 布尔状态机）；异步限流（`redis.asyncio` + Lua 原子 `INCR/EXPIRE`）；MySQL 超时/合并写入；MCP session 断线自动重建；生产默认 key fail-closed；输入边界；`/history` 稳定排序；`SummarizationMiddleware` 记忆窗口。
- **P1 性能/架构**：精确 query LRU 缓存（key 含配置）；Rerank 并发信号量；懒加载双检锁；`RAG_FINAL_K` 可配；`index_manifest.json` 新鲜度校验；`/healthz` `/readyz`；`X-Request-ID`。
- **P2 门控**：`final_k` 3→5；reranker 分数门控 `RAG_MIN_RERANK_SCORE=0.45`；完整重跑检索/端到端评估。
- **P3 拒答 + 改写**：`AnswerabilityMiddleware` 空检索 `jump_to=end` 固定拒答；`resolve_query` 多轮改写；40 条多轮评估集。
- **P4 充分性 + Agent 评估**：`rag_core/sufficiency.py`（默认关）；`eval/eval_agent.py`（P9/P9.1 已完成 60 条 + 消融 + 新口径复跑）；MCP 输出 `[source#chunk_id]`。
- **P9/P9.1**：OpenCode Go 适配（独立 `OPENCODE_API_KEY`、UA/session 头、reasoning none）；`ToolRoundGuardMiddleware`（wrap_model_call，默认 2 轮）+ `RECURSION_LIMIT=12` + `GraphRecursionError` API 降级；全量与新口径评估。
- **P5 产品化**：SSE 具名事件 `token/tool/citations/error/done`；引用 cited/invalid 校验；`/feedback` + feedback 表；`/demo` + `client.html`；aiomysql 连接池；Reranker 基准负结果。
- **P6 硬化 + 可观测性**：pydantic-settings；CORS 白名单；非 root uid 10001 + HEALTHCHECK + DB/Redis 绑 127.0.0.1；requirements.lock（CPU torch）；JSON 日志 + `/metrics`；反馈 bad case 导出。
- **P7 观测闭环 + 门禁**：`prometheus_client` + 多进程聚合；Prometheus 告警/Grafana 仪表盘/Jaeger overlay；可选 OTel（默认关，`X-Trace-ID`）；CI mypy；Docker Smoke 脚本 + 手动 workflow。
- **仓库清理**：删除早期学习/临时脚本（`first_test/`、`langchain_test/`、`langgraph_test/`、`stream_test/`、`rag_api/test/`、`usage_log.md`、`mcp_test/` 非生产脚本），`mcp_test/` 只留生产 `mcp_rag_server.py`；`docs/` 语料冻结不动。
- **当前门禁**：199 单元 + 4 集成 = 203；`ruff` + `mypy`（17 个运行时模块）；CI；Docker 五容器全栈已于 2026-12-21 实测通过（mysql/redis/postgres/mcp-rag/agent-api 2 workers + 真实对话/SSE/MySQL/Postgres checkpointer/过期清理/MCP metrics/重启持久化，见故事 54、57），GitHub 托管 runner 的 Docker Smoke 已实跑（见故事 62）。

**历史故事 → 当前状态对照**（防止被旧数字误导）

| 历史故事 | 当时结论 | 现在（2026-12） |
|---|---|---|
| 故事 6 流式 | `saw_tool` 布尔状态机 + `data: {"text"}` + `[DONE]` | P0 真流式 `iter_answer_text`；P5 具名事件 `token/tool/citations/error/done` + 引用 |
| 故事 12 / 19 缓存 | Redis 缓存命中率结构性 0，删掉 | P1 重新引入**精确 query LRU**（检索结果缓存，key 含配置），不依赖对话版本 |
| 故事 14 / 29 阈值 | `MAX_DISTANCE=0.96`；"幻觉率约 1%" | P2 加第二级 reranker 0.45；P3 空检索 middleware 拒答；P4 可选充分性（默认关）；口径改为 FPR/FDR |
| 故事 15 / 30 / 31 评估 | 249 条 / 583 chunk / source 单粒度 / 57.0% | v3 267 条 / 617 chunk / 多金标 / source+chunk 双粒度 / CI；当前 chunk any 65.5%、candidate@20 77.9% |
| 故事 13 / 16 / 17 记忆 | AsyncSqliteSaver + MySQL 展示层 | 另加 `SummarizationMiddleware`（20 触发 / 保留 10）+ 租户命名空间 |
| 故事 32 安全 | 多 key 租户隔离 + thread_id 必填 | 另加生产 fail-closed key、输入边界、pydantic-settings、CORS 白名单 |
| 故事 34 限流 | 同步 `incr + expire` | P0 改 `redis.asyncio` + Lua 原子脚本（防永久无 TTL），429 Retry-After |
| 故事 35 测试/CI | 23 个用例、无 lint | 199 单元 + 4 集成；ruff + mypy（17 模块）+ CI；Docker 五容器全栈与托管 runner Docker Smoke 已实测 |
| 故事 28/33 Docker | 2.42GB、volume 开发 | 非 root uid 10001 + HEALTHCHECK + DB/Redis 127.0.0.1 + requirements.lock + monitoring overlay；2026-12-21 全栈实测（镜像 2.49GB / CONTENT 533MB） |

## 快速索引

| 类别 | 对应故事 |
|---|---|
| 模型 API 限制 | 故事 1 |
| 依赖冲突 | 故事 2 |
| 网络问题 | 故事 3 |
| 异步编程 | 故事 4、5、37 |
| 流式与协议 | 故事 6、8、36、45 |
| 构建优化 | 故事 7、26、33、19 |
| 检索算法 | 故事 9、10、30、42 |
| 生产级意识 | 故事 11、40 |
| 功能演进回归 | 故事 12、19、41 |
| 幻觉治理 / 拒答 | 故事 14、24、42、43、44 |
| 评估方法 | 故事 15、28–31、42、43 |
| 记忆持久化 | 故事 13、16、17、40 |
| 架构重构 | 故事 17、47 |
| 安全防护 | 故事 18、32、40、47 |
| 缓存正确性 | 故事 19、41 |
| 依赖管理 | 故事 20、47 |
| **磁盘与 Docker 环境** | **故事 21、22、47** |
| **依赖下载与平台兼容** | **故事 23、24、25** |
| **模型缓存与容器** | **故事 26** |
| **checkpoints 持久化** | **故事 27** |
| **评估代码分叉** | **故事 28** |
| **阈值拍脑袋定 / 重标定** | **故事 29、42** |
| **Rerank 收益与基准** | **故事 30、41、46** |
| **测试集太小判别力不足** | **故事 31** |
| **接口裸奔 / 越权** | **故事 32** |
| **改代码每次 rebuild** | **故事 33** |
| **限流未落地 → Lua 原子** | **故事 34、38** |
| **测试与 CI → 工程门禁** | **故事 35、47** |
| **P0–P7 补编** | **故事 36–47** |
| **P8/P9 可观测性、评估可信度与工具护栏** | **故事 48–53** |
| **Docker 全栈、参数扫描、监控与延迟告警** | **故事 54–56、58、60** |
| **P10 多 worker、MCP owner 隔离、边界安全与 Docker Smoke** | **故事 57、59、61、62** |

---

## 迭代故事（面试主线）

> 项目不是一次做成的，是**一轮轮改出来的**。下面 14 条按"**起点 → 怎么发现的 → 迭代成了什么 → 认知**"提炼。
> 面试时用它串主线；细节去查对应的编号故事。
>
> **为什么单拎出来**：细节故事是按"坑"编号的（东一个西一个），但面试官想听的是**"你是怎么一步步变好的"**——那是另一条线。

### 1. 阈值：从"拍脑袋"到"标定"
- **起点**：`MAX_DISTANCE = 1.1`，随手定的，说不出依据
- **怎么发现的**：发现幻觉率 9.1%，但**没人能解释这个数哪来的**
- **迭代**：正负样本距离分布 → 扫 101 个阈值画 PR 曲线 → 取 F1 最大点 → 1.0；语料扩大后**重标定** → 0.96
- **认知**：阈值不该"调"出来，该"标定"出来；**单个阈值不够**：0.96 只能拦明显离题，hard 负样本 FPR 95%，后来在 P2 加第二级 reranker 分数门控 0.45 才把 hard FPR 压到 10%（→ 故事 29、42）

### 2. 测试集：从"全是 100%"到"有判别力"
- **起点**：2 篇文档 / 30 条测试项——所有策略召回率都接近 100%，看起来完美
- **怎么发现的**：算了下**随机基线 = 84.1%**——随便抽 3 个 chunk 就能命中 84%
- **迭代**：语料扩到 98 篇 / 617 chunk、测试集升级到 v3 **267 条**（evidence chunk + 多金标，194→249→267 的历史见故事 31）→ 随机基线降到 source strict **5.3%** / chunk any **0.9%**；并改为 source/chunk 双粒度 + Wilson/bootstrap CI
- **认知**：**没有随机基线的指标是自欺**。天花板效应会淹没所有策略差异——Rerank 的增益从旧小语料的"+0.04 精确率"（被淹没）变成 v3 的 chunk any **+6.0%**（p=0.009，source 仍不显著）（→ 故事 31、42）

### 3. 检索：从"单一"到"两阶段"
- **起点**：纯向量相似度检索
- **怎么发现的**：口语化提问和文档术语之间有语义鸿沟；MMR 在精确匹配任务上吃亏（v2 37.8%，v3 chunk any 40.4% vs 相似度 55.4%）
- **迭代**：加 BM25 → **等权 RRF 反而比纯向量差** → 加权 0.7/0.3 → 再加 CrossEncoder 精排成两阶段 → v3 下加 reranker 分数门控（P2）
- **认知**：**等权融合是陷阱**（较弱的一路被拉高了话语权）；双塔快但粗、交叉编码器精但慢 → 组合兼顾（→ 故事 9、10、30、42）

### 4. 记忆：从"双源打架"到"单一真相源"
- **起点**：`InMemorySaver`（重启就丢）+ **手动从 MySQL 读历史拼进 messages**
- **怎么发现的**：两套记忆和 checkpointer 的 state **打架**——消息格式混用、历史重复累积
- **迭代**：统一到 LangGraph checkpointer（`AsyncSqliteSaver` 持久化）；MySQL **降级为展示层**；P0 加 `SummarizationMiddleware`（20 触发 / 保留 10）与租户命名空间 `principal:thread_id`
- **认知**：**记忆只能有一个真相源**；一致性 bug 比性能 bug 更难查（→ 故事 16、17）

### 5. 缓存：从"加上"到"删掉"，再到"精确查询缓存"
- **起点**：加了 Redis 缓存，key 里带 `context_version`（MySQL 行数）
- **怎么发现的**：实测 `context_version` **每轮 +2**，同一问题第二次必然 miss，命中率**结构性为 0**
- **迭代 1（2026-10）**：删掉（→ 故事 12、19）
- **迭代 2（P1）**：重新设计为**精确 query 的进程内 LRU 缓存**（默认 256，key = query + recall_k/final_k/阈值/开关等配置），只缓存检索结果，不依赖对话上下文版本；命中时跳过粗排与精排（→ 故事 41）
- **认知**：**加缓存前先算命中率与失效条件**。"优化"可能是负优化——**删代码也是迭代**；但换个 key 设计（只缓存确定性检索结果），缓存又能正确生效。

### 6. 性能：从"每次重开子进程"到"常驻 session"再到"有基准的优化"
- **起点**：用 `client.get_tools()`；文档还写着"MCP Server 常驻"——**一条没验证过的假设**
- **怎么发现的**：计时发现**每次工具调用 35~44 秒**；读库源码发现它"每次调用都新建 session"（等于重开子进程 + 重载全部模型）
- **迭代**：改 `client.session()` + `load_mcp_tools` 常驻；工具改 async + `anyio.to_thread`；加读超时 + 启动预热；P0 加断线自动重建（→ 故事 39）
- **继续优化（P1/P5）**：精确 query LRU 缓存 + Rerank 并发上限 + 懒加载双检锁；先做基准（`eval/benchmark_rerank.py`）再决定 ONNX/INT8——实测无收益/分数漂移，保持 torch 默认（→ 故事 41、46）
- **认知**：**不要相信没测过的数字**——文档里"单次 2~3 秒""Rerank 50~100ms"全是假的，实测差 1~2 个数量级；**负结果也要可复现**（→ 故事 26、35）

### 7. 安全：从"裸奔"到"授权"再到"安全默认值"
- **起点**：接口完全无鉴权
- **迭代 1**：加 API Key——但**只做了认证**（只判断"key 对不对"，不知道"是谁"）
- **怎么发现的**：`/history` 无鉴权 + `thread_id` 有默认值 → **任何人按 thread_id 就能读别人的会话**（IDOR / 水平越权）
- **迭代 2**：`/history` 加鉴权 + `thread_id` 必填 + 多 key 租户隔离 + 恒时比较
- **迭代 3（P0/P6）**：生产环境默认 key **fail-closed**（不配 key / 用 `dev-key-change-me` 启动直接失败）；输入长度边界（消息 8000、thread_id 1~48、feedback 字段上限）；pydantic-settings 启动校验；CORS 白名单（prod 禁 `*`）；容器非 root + DB/Redis 只绑 127.0.0.1（→ 故事 40、47）
- **认知**：**认证 ≠ 授权**。给接口挂个 `Depends` 是"假修"——根因是**系统里没有"身份"概念**；安全默认值要 fail-closed，辅助能力（限流）才 fail-open。

### 8. 工程化：从"零测试"到"有 CI"再到"有门禁与可观测性"
- **起点**：所有验证都是手工的（起服务 + curl + 肉眼）
- **怎么发现的**：写测试时发现 `eval/`、`scripts/` **import 时就执行**——根本没法被 pytest 导入
- **迭代**：分单元/集成两层 + 打桩（假 Agent/MySQL/Redis）+ GitHub Actions；后续补齐 SSE 事件协议、引用、middleware 拒答、SSE 重建、settings/CORS、指标/日志/tracing 等单测
- **迭代（P6/P7）**：121 单元 + 4 集成 = 125；ruff + mypy（8 模块渐进式）；JSON 日志 + `/metrics` + Prometheus/Grafana/Jaeger + 可选 OTel；`scripts/docker_smoke.py` + 手动 workflow（→ 故事 47）
- **认知**：**可测试性是设计出来的**；CI 是"作品"和"工程"的分界线；**可观测性不是加日志，而是让线上状态可度量、可告警**；门禁要渐进式（先覆盖纯逻辑模块，别让既有错误一次阻塞）。

### 9. 部署：从 3.51GB 到 2.42GB，再到可安全运行

- **起点**：默认 CUDA 版 torch + 在构建期下载模型
- **怎么发现的**：构建要 33 分钟、镜像 3.5GB，而且 C 盘被撑爆了
- **迭代**：多阶段构建 + CPU 版 torch（下载量 5GB → 600MB）+ 模型挂 volume 运行时下载
- **硬化（P6）**：非 root uid 10001（HOME/HF_HOME 改 `/home/app`）、HEALTHCHECK、DB/Redis 绑 127.0.0.1、compose healthcheck + `depends_on: service_healthy`、`requirements.lock` 锁直接依赖 + CPU torch；监控栈用独立 overlay（→ 故事 47）
- **认知**：**构建期不该做运行时的事**；镜像/容器安全默认值（非 root、最小端口暴露、健康探针）和可复现依赖与"能跑"一样重要（→ 故事 21、22、33）

### 10. 代码组织：从"两套代码"到"共用一份"
- **起点**：评估脚本和服务端**各写一份**检索逻辑
- **怎么发现的**：意识到评估和服务端可能**分叉**——评估说好、线上却差
- **迭代**：抽 `rag_core/search.py`，服务端和评估脚本共用同一份；后续把 `query_rewrite`、`evaluation` 逻辑也共享（`rag_core/query_rewrite.py`、`eval/eval_multiturn.py` 复用线上 prompt）
- **认知**：**评估跑的就是部署的代码**，否则指标没有意义（→ 故事 28）

### 11. 流式与产品化：从"假流式"到具名事件
- **起点**：旧实现用 `saw_tool/pending/started` 布尔状态机，只有调用过工具才输出；协议只有 `data: {"text"}` + `[DONE]`
- **怎么发现的**：不调工具时模型已经生成完才一次性吐出（假流式）；前端无法区分 token/工具/引用/错误，`client.html` 连鉴权和 `thread_id` 都没带
- **迭代（P0/P5）**：改 `stream_mode="messages"` + 语义过滤（跳过 ToolMessage / tool_call_chunks）真流式；事件协议升级 `token/tool/citations/error/done`；引用从最终 state 解析并做 cited/invalid 校验；重写 `client.html` + `/demo` 同源；加 `/feedback`（→ 故事 36、45）
- **认知**：**协议是契约**，破坏性升级就要同步前端/测试；流式过滤应按消息语义而不是状态机；非 token 信息要从最终 state 补发。

### 12. 质量门控：从"单一阈值"到"分层拒答 + 多轮改写"
- **起点**：只有 `MAX_DISTANCE=0.96`，hard 负样本 FPR 95%；多轮追问直接检索命中 37.5%
- **怎么发现的**：漏斗/门控实验 + 端到端 2×2 分析；多轮评估 raw vs rewritten 配对
- **迭代（P2/P3/P4）**：`final_k` 3→5 + reranker 分数门控 0.45；`AnswerabilityMiddleware` 空检索 `jump_to=end` 固定拒答；`resolve_query` 多轮改写（失败回退原问题）；可选充分性检查（默认关，402 阻塞校准）（→ 故事 42、43、44）
- **认知**：**分层护栏**（确定性 → 语义级 → prompt 软约束）比把一切塞进 prompt 可靠；**阈值只是检索层接受率，不是幻觉率**；改写评估要用配对比较说明"净收益"。

### 13. 可观测性：从"print"到监控闭环
- **起点**：全部 `print` 文本日志；没有任何指标，不知道延迟/限流/空检索/拒答比率
- **迭代（P6/P7）**：单行 JSON 日志（request_id/trace_id）；`/metrics` 先手写后改 `prometheus_client`（支持 `PROMETHEUS_MULTIPROC_DIR` 多进程聚合）；业务指标 + 9 条告警 + Grafana 仪表盘 + Jaeger/OTel 可选追踪（→ 故事 47）
- **认知**：可观测性三支柱（logs/metrics/traces）各司其职；标签必须低基数；多 worker 指标聚合有进程模型约束（环境变量要在启动 Python 前设置）；`/metrics` 只是开始，告警/仪表盘才是闭环。

### 14. 仓库治理：删掉学习脚本，冻结检索语料
- **起点**：根目录残留 `first_test/`、`langchain_test/`、`langgraph_test/`、`stream_test/`、`rag_api/test/`、`usage_log.md`，`mcp_test/` 有 9 个一次性脚本（含硬编码 MySQL 密码），靠 ruff exclude / .dockerignore 掩盖
- **迭代**：删除这些与生产无关的文件，`mcp_test/` 只留 `mcp_rag_server.py`；同步清理 `.dockerignore`/`pyproject.toml` 失效排除项；**保留 `docs/`**（语料与 index manifest 指纹绑定，改 docs 必须重建索引并重跑评估）
- **认知**：仓库本身也是作品集；死代码应删除而不是藏起来；当文档同时是 RAG 语料时，"改文档"不是零成本操作，根目录笔记与 `docs/` 语料必须分离（→ 故事 47）

### 面试主线话术（把这些串成一段）

> "这个项目不是一次做成的——我迭代了十余轮，前后有 35 个踩坑故事 + P0–P7 八轮系统优化。最典型的四条线：
> ① **评估线**：我一开始只有 2 篇文档、30 条测试项，所有策略看起来都是 100%，直到算了随机基线发现是 **84%**——才意识到是天花板效应。扩语料到 98 篇、测试集到 v3 **267 条 / 617 chunk** 后，基线降到 source strict **5.3%**、chunk any **0.9%**，而且我同时报 source/chunk 双粒度和 Wilson/bootstrap CI；随后用漏斗实验把 final_k 3→5，再加 reranker 分数门控 0.45，把 hard 负样本 FPR 从 95% 降到 10%，代价是正样本接受率 90.3%、chunk any 65.5%——这是显式取舍。
> ② **安全线**：我先加了 API Key 鉴权，但后来意识到那**只做了认证、没做授权**——`/history` 没鉴权加上 `thread_id` 有默认值，等于任何人能读别人的会话（IDOR）。修的时候才明白，根因是系统里没有'身份'概念；后来 P0/P6 又补了生产默认 key fail-closed、输入边界、CORS 白名单和容器非 root。
> ③ **性能与可靠性线**：旧文档写着'单次请求 2~3 秒'，但我没测过；真去计时发现**每次 MCP 工具调用要 35~44 秒**——根因是每次调用重开子进程重载模型。改常驻 session 后降到 7 秒，再加断线自动重建、精确 query LRU 缓存、并发上限和启动预热；Reranker 也做了基准，ONNX/INT8 反而更慢/分数漂移，所以保留 torch 默认。
> ④ **产品与工程线**：把假流式修成真流式并升级 SSE 具名事件（token/tool/citations/error/done），加引用校验、反馈闭环、演示页；把同步 Redis/MySQL 换成异步 + Lua 原子限流 + aiomysql 池；再补 JSON 日志、Prometheus/Grafana/Jaeger 可观测性、mypy/Docker Smoke 门禁和仓库清理。
> **共同点**：都不是'我加了个功能'，而是**'我发现原来那样是错的，然后有证据地改对了'**；数字以 `eval/output/*.json` 为准，阻塞（曾出现的 DeepSeek 402、Docker daemon 未启动，现均已解除）也诚实写在 README 里。"

---

## 故事 1：DeepSeek 不支持 json_schema

### 问题
做结构化输出时，用 LangChain 的 `with_structured_output` 报错：
```text
Error code: 400 - This response_format type is unavailable now
```

### 分析
LangChain 默认用 `json_schema` 模式强制模型输出结构化数据，但 DeepSeek 的 API 不支持这个模式。

### 方案
改用 `PydanticOutputParser`：
1. `parser.get_format_instructions()` 生成格式说明
2. 通过 `.partial()` 注入 system prompt
3. 模型输出 JSON 字符串
4. `parser` 本地解析为 Pydantic 对象

### 为什么这么选
- **兼容性最好**：不依赖模型 API 对 `json_schema` 的支持
- **原理透明**：提示词工程 + 本地解析，完全可控
- **可切换**：如果将来换模型支持 `json_schema`，可以随时切回

### 收获
模型 API 的差异需要用适配层来屏蔽，不能假设所有模型都支持相同特性。

---

## 故事 2：fastmcp 和 langchain-mcp-adapters 版本冲突

### 问题
装 `langchain-mcp-adapters` 后，原本能跑的 `fastmcp` 突然报错：
```text
ImportError: cannot import name 'AuthorizationCodeResult' from 'mcp.shared.auth'
```

### 分析
- `langchain-mcp-adapters` 要求 `mcp<2.0.0`
- `fastmcp 4.0.10` 要求 `mcp>=2.0.0`
- pip 把 `mcp` 从 2.2.0 降级到 1.30.0，导致 fastmcp 坏了

### 方案
降级 fastmcp：
```cmd
pip install "fastmcp<4.0"
```
装到 `fastmcp 3.4.7`，和 `mcp 1.30.0` 兼容。

### 为什么这么选
- **降级成本低**：3.4.7 的 API 和 4.x 几乎一样，代码不用改
- **生态兼容**：`langchain-mcp-adapters` 是官方的，不能换
- **长期方案**：用虚拟环境隔离不同项目的依赖

### 收获
全局环境下的依赖冲突是常见问题。生产项目必须用虚拟环境隔离依赖。

---

## 故事 3：HuggingFace 联网卡住

### 问题
跑 RAG 时，加载本地 embedding 模型卡住：
```text
[WinError 10060] 由于连接方在一段时间后没有正确答复...
Retrying in 1s [Retry 1/5].
```

### 分析
`SentenceTransformer` 默认会去 huggingface.co 检查模型更新。国内网络连不上，重试 5 次后崩溃。

### 方案
设两个环境变量：
```python
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
```
强制离线，只用本地缓存。

### 为什么这么选
- **本地已有模型**：之前下载过 `bge-small-zh-v1.5`，不需要联网
- **零成本**：两行环境变量，不用改其他代码
- **稳定**：开发阶段完全离线，不受网络影响

### 收获
第三方库的默认行为（自动联网检查）在国内网络环境下需要显式关闭，环境变量是最轻量的方式。

---

## 故事 4：uvicorn --reload 下调 asyncio.run 报错

### 问题
在 FastAPI 模块顶层调用 `asyncio.run(load_tools())` 加载 MCP 工具，报错：
```text
RuntimeError: asyncio.run() cannot be called from a running event loop
```

### 分析
- uvicorn 启动后已经在一个事件循环里
- 模块顶层代码在 import 时执行，此时事件循环正在运行
- `asyncio.run()` 不能嵌套调用

### 方案
改用 FastAPI 的 `lifespan` 生命周期钩子：
```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    client = MultiServerMCPClient({...})
    async with client.session("rag") as session:      # 常驻 session
        tools = await load_mcp_tools(session)
        agent = create_agent(model, tools=tools)
        yield
    print("[关闭] 服务停止")

app = FastAPI(lifespan=lifespan)
```

### 为什么这么选
- **官方推荐**：lifespan 是 FastAPI 替代废弃的 `on_event` 的标准方案
- **异步友好**：在事件循环里执行，可以 `await`
- **生命周期清晰**：yield 之前是启动逻辑，之后是关闭逻辑

### 收获
异步框架下，初始化逻辑应该放在生命周期钩子里，而不是模块顶层。

> **后续订正（2026-10-16）**：上面的示例用了 `client.get_tools()`——后来发现它**每次工具调用都会新建 session**，等于每次调用都重新拉起 MCP 子进程并重载全部模型，实测**每次工具调用 35~44 秒**。已改为**常驻 session**（`async with client.session("rag") as session:` + `load_mcp_tools(session)`），子进程整个服务生命周期只 spawn 一次。

---

## 故事 5：MCP 工具同步调用报错

### 问题
Agent 调 MCP 工具时，报错：
```text
StructuredTool does not support sync invocation.
```

### 分析
- MCP 工具是异步的（跨进程 stdio 通信）
- 但 Agent 默认用 `agent.invoke()` 和 `agent.stream()`，是同步调用
- 同步方法调异步工具，不兼容

### 方案
改用异步版本：
```python
# 之前
result = agent.invoke({...})
for chunk in agent.stream({...}):

# 之后
result = await agent.ainvoke({...})
async for chunk in agent.astream({...}):
```

### 为什么这么选
- **FastAPI 本身就是异步的**：用异步版本更自然
- **性能更好**：异步不阻塞事件循环，支持更高并发
- **必须的**：MCP 工具只有异步接口，没有同步选项

### 收获
异步工具调用链必须全程异步，不能混用同步和异步。

---

## 故事 6：流式输出吞进中间步骤

> **后续更新（P0/P5）**：布尔状态机已在 P0 替换为 `iter_answer_text` 语义过滤（`stream_mode="messages"`，跳过 ToolMessage 与 `tool_call_chunks`），不调工具也能真流式；P5 协议从 `data: {"text"}` + `[DONE]` 升级为具名事件 `token/tool/citations/error/done` 并下发引用。→ 详见故事 36、45 与 `P0_OPTIMIZATION_NOTES.md` P0 #1、P5 10.1。

### 问题
SSE 流式输出时，用户看到了不该看到的内容：
```text
data: {"text": "I"}
data: {"text": "'ll"}
data: {"text": " look"}
data: {"text": " that"}
data: {"text": " up"}
...
data: {"text": "- MCP 是模型上下文协议..."}   ← 工具返回结果也被吐出来了
```

### 分析
Agent 的执行过程分两段：
1. **工具调用前**：模型输出英文思考（"I'll look that up..."）→ 不该给用户看
2. **工具调用后**：模型生成最终中文回答 → 该给用户看

`astream` 会把所有 token 都吐出来，包括中间步骤。

### 方案
用 `saw_tool` 标志区分两段：
```python
saw_tool = False
pending = []

async for chunk in agent.astream(...):
    if msg_chunk.type == "tool":
        saw_tool = True       # 分界线
        pending = []          # 清空中间步骤
        continue
    if saw_tool:
        yield f"data: {json.dumps({'text': msg_chunk.content})}\n\n"   # 实时输出
    else:
        pending.append(msg_chunk.content)   # 缓存，不输出
```

### 为什么这么选
- **用户体验**：只显示最终回答，不显示内部思考
- **设计权衡**：RAG 场景（有工具调用）完全正常；纯聊天场景（无工具）会先缓存再一次性输出，打字机效果打折，但可接受

### 收获
流式接口需要区分"内部过程"和"用户可见内容"，不能简单地把所有 token 都转发。

### 已知不足
如果模型在工具调用后不再输出文本（比如工具结果直接就是答案），`started` 永远是 False，只发 `[DONE]`，用户看到空白。**加兜底**：`if not started and not pending: yield fallback`。

---

## 故事 7：Docker 构建慢

### 问题
第一次 `docker compose up --build` 花了 **19 分钟**。

### 分析
Dockerfile 把所有步骤写在一起，每次构建都要重新装依赖、下载模型。

### 方案
利用 Docker 层缓存，把不常变的部分放前面：
```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .                              # 先复制依赖清单
RUN pip install -r requirements.txt                  # 装依赖（这层缓存）
ENV HF_ENDPOINT=https://hf-mirror.com
RUN python -c "...SentenceTransformer(...)"          # 下载模型（这层缓存）
COPY mcp_test/mcp_rag_server.py ./mcp_test/          # 再复制代码
COPY rag_api/api_agent.py ./rag_api/
```

### 为什么这么选
- **层缓存**：代码改了不影响依赖层，第二次构建几秒
- **镜像可复现**：模型和依赖都打包进镜像，换机器一致

### 收获
Dockerfile 的指令顺序影响构建效率。把变化频率低的放前面，充分利用层缓存。

### 更新（2026-10-08）
本次构建又踩了新坑——把模型下载放在构建期会导致网络不稳定时构建失败。**最终方案**：模型下载移出构建期，改由运行时 volume 挂载 `hf_cache`。详见故事 26。

### 更新（2026-10-13）
代码 COPY 进镜像导致"改一行就 rebuild"，磁盘也越吃越多。**最终方案**：开发期 volume 挂载代码/语料/索引，改代码 `docker compose restart` 即可。详见故事 33。

---

## 故事 8：MCP Server 里的 print 看不到

### 问题
在 `mcp_rag_server.py` 里加 `print("[RAG Server] 索引构建完成")`，跑起来完全看不到输出。

### 分析
MCP 用 stdio 通信，`stdout` 被协议占用。`print` 默认输出到 `stdout`，被协议管道拦截了。

### 方案
改成输出到 `stderr`：
```python
import sys
print("[RAG Server] 索引构建完成", file=sys.stderr)
```

### 为什么这么选
- **stderr 不被占用**：MCP 只用 stdout 通信，stderr 是自由的
- **改一行就行**：不用重构日志系统

### 收获
使用 stdio 通信的协议，日志必须走 stderr，否则会被协议吞掉。这是理解 MCP 底层机制的一个切入点。

---

## 故事 9：等权 RRF 反而更差

### 问题
做混合检索时，等权 RRF（向量 0.5 / BM25 0.5）的召回率比纯向量检索**还低**：
- 纯向量：100%
- 等权混合：97%

### 分析
失败案例："PydanticOutputParser 怎么用？"
- 期望命中 `my_langchain_notes.md`
- 实际命中 `my_project_notes.md` × 3

**原因**：`my_project_notes.md` 里也提到了 PydanticOutputParser，BM25 看到关键词就把它排前面。RRF 奖励"两路都出现"的文档，BM25 的错误被放大，Top-3 全被 `my_project_notes.md` 垄断。

### 方案
加权 RRF：
```python
vector_weight = 0.7
bm25_weight = 0.3
score += vector_weight / (rrf_k + vector_ranks[content])
score += bm25_weight / (rrf_k + bm25_ranks[content])
```

### 为什么这么选
- **向量检索更可靠**：语义匹配比关键词匹配更少误判
- **权重是超参数**：0.7/0.3 是我调出来的，可以按数据调整
- **不是非黑即白**：不是"用混合检索"，而是"怎么用混合检索"

### 效果
- 等权：97%
- 加权：100%

### 收获
混合检索不一定比纯向量好，关键是权重调优。任何"组合方案"都要评估它的边际收益，而不是盲目叠加。

### 更新（2026-10-12）
在 249 条测试集上，混合检索召回率 **52.6%** > 纯相似度 50.6%（**+2.0%**）。说明加权 RRF 的价值在**更大的测试集**上被验证了。

---

## 故事 10：MMR 是 chunk 级多样性

### 问题
以为 MMR 会强制"Top-3 来自不同文档"，但实际结果里出现了两个 `langchain.md`。

### 分析
MMR 公式：
```
MMR = λ × 相关性 - (1-λ) × 与已选 chunk 的最大相似度
```

**它惩罚的是"和已选 chunk 相似的新 chunk"，不是"和已选 chunk 同文档的新 chunk"。**

所以同一文档里差异大的两个 chunk，MMR 也会都选。

### 方案
接受这个事实，理解 MMR 的边界。如果需要"文档级多样性"，加一层按 source 去重的后处理：
```python
def diverse_by_source(query, k=3):
    results = vectorstore.max_marginal_relevance_search(query, k=k*3, fetch_k=10)
    seen = set()
    out = []
    for doc in results:
        src = doc.metadata["source"]
        if src not in seen:
            out.append(doc)
            seen.add(src)
            if len(out) == k:
                break
    return out
```

### 为什么这么选
- **MMR 的设计目标**：内容多样性，不是来源多样性
- **没有对错**：看下游需求——要内容多样用 MMR，要来源多样加去重

### 收获
理解算法的时候要看它的公式和目标，不能凭感觉假设它的行为。MMR 的公式决定了它是 chunk 级多样性。

### 更新（2026-10-12）
在 249 条测试集上，MMR 召回率只有 **37.8%**（低于相似度 50.6%）——**在"精确匹配"任务上吃亏**。但多样性 2.79（高于相似度 2.63）。**这就是"多样性导向"的代价**。

---

## 故事 11：Agent 可能死循环或 Token 爆炸

### 问题
Agent 在复杂任务下可能**无限调用工具**，或者**单次输出过长**，浪费 Token。

比如用户问一个模糊的问题，模型可能反复检索、反复思考，陷入循环。

### 分析
- LangGraph 的 Agent 本质是循环：调模型 → 调工具 → 调模型 → ...
- 如果模型判断一直"需要调工具"，循环永远不结束
- 单次输出也没有上限，模型可能生成很长的回答

### 方案
两道护栏：

```python
RECURSION_LIMIT = 10    # 最大循环次数
MAX_TOKENS = 2000       # 单次输出上限

model = ChatOpenAI(
    ...,
    max_tokens=MAX_TOKENS,   # 护栏 1：限制输出长度
)

agent = create_agent(model, tools=tools, ...)

# 护栏 2：每次调用带 recursion_limit
config = {"recursion_limit": RECURSION_LIMIT}
result = await agent.ainvoke({...}, config=config)
```

### 为什么这么选
- **`recursion_limit=10`**：正常 RAG 最多循环 2~3 次（调一次工具 + 生成回答），10 是安全上限
- **`max_tokens=2000`**：覆盖绝大多数回答，异常长回答会被截断
- **异常处理**：护栏触发后抛异常，被 `try/except` 捕获，以 SSE 格式返回友好错误，服务不崩

### 收获
**Agent 是循环结构，必须有终止条件。** 任何循环都要考虑"什么时候停"，否则会有资源耗尽风险。这是生产级 Agent 的基本要求。

---

## 故事 12：多轮对话下的缓存串台

> **后续更新（P1）**：旧 Redis 聊天缓存删除后，P1 以**精确 query 的进程内 LRU 检索缓存**回归（key = query + recall_k/final_k/阈值等配置，与上下文版本解耦；默认 256 条，命中跳过粗排/精排）。→ 故事 41。

### 问题
加了多轮对话记忆后，Redis 缓存的 key 还是只按 query 的 MD5：

```python
key = f"chat:{hashlib.md5(query.encode()).hexdigest()}"
```

**结果**：会话 A 问"它是什么"拿到答案 X，缓存；会话 B 问"它是什么"直接返回 X，但会话 B 里的"它"可能是完全不同的东西。

### 分析
- 加多轮对话前：同一问题答案永远一样，缓存 key 只按 query 没问题
- 加多轮对话后：同一问题在**不同上下文**里答案不同
- 缓存 key 不带 thread_id → 会话之间**串台**

### 方案
缓存 key 带上 thread_id：

```python
def get_cached(thread_id: str, query: str):
    key = f"chat:{thread_id}:{hashlib.md5(query.encode()).hexdigest()}"
    return r.get(key)

def set_cache(thread_id: str, query: str, answer: str, ttl: int = 3600):
    key = f"chat:{thread_id}:{hashlib.md5(query.encode()).hexdigest()}"
    r.set(key, answer, ex=ttl)
```

### 为什么这么选
- **按会话隔离**：每个用户的缓存互不影响
- **仍保留 MD5**：避免中文/特殊字符问题，固定长度
- **代价**：缓存命中率下降（因为按会话分桶），但正确性优先

### 收获
**加新功能时，要检查它是否影响已有设计的假设。** 加多轮对话前，"同一 query 同一答案"是成立的；加了之后这个假设不成立，缓存设计就要跟着改。这是**功能演进引发的设计回归**。

### 已知不足
见故事 19。

---

## 故事 13：InMemorySaver 的局限

> **后续更新（P0）**：记忆增加 `SummarizationMiddleware` 窗口（20 条消息触发摘要、保留最近 10 条，settings 校验 keep < trigger），防止历史无限膨胀；记忆 key 为 `principal:thread_id`（租户隔离）。

### 问题
用 `InMemorySaver` 做多轮对话记忆，功能正常，但有个根本问题：**服务重启后，所有会话记忆丢失。**

### 分析
- `InMemorySaver` 把记忆存在**进程内存**里
- 服务重启 → 内存清空 → 用户的历史对话全没了
- 用户回到会话里问"它是什么"，Agent 完全不知道上下文

### 方案
**开发测试**：用 `InMemorySaver`，简单够用。

**生产环境**：换持久化的 Checkpointer：

| 方案 | 特点 |
|---|---|
| `AsyncSqliteSaver` | 存本地 SQLite 文件，轻量，适合单机 |
| `AsyncPostgresSaver` | 存 PostgreSQL，官方推荐，多实例共享 |
| `AsyncRedisSaver` | 存 Redis，快，适合已有 Redis 的项目 |

改动很小，只需换 `checkpointer` 和导入：

```python
# 开发
from langgraph.checkpoint.memory import InMemorySaver
memory = InMemorySaver()

# 单机部署
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
async with AsyncSqliteSaver.from_conn_string("checkpoints.db") as saver:
    agent = create_agent(model, tools=tools, checkpointer=saver, ...)

# 生产
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
async with AsyncPostgresSaver.from_conn_string("postgresql://...") as saver:
    agent = create_agent(model, tools=tools, checkpointer=saver, ...)
```

**接口完全一致**，业务代码不用改。

### 为什么这么选
- **开发用 InMemorySaver**：零配置，跑起来就行
- **单机部署用 AsyncSqliteSaver**：一个文件搞定，重启不丢
- **生产用 AsyncPostgresSaver**：多实例共享，高可用

### 收获
**开发和生产的技术选型经常不同。** 开发追求"跑得快、配得少"；生产追求"稳、持久、可扩展"。面试时能说清"我用 InMemorySaver 开发，单机用 AsyncSqliteSaver，生产会换 AsyncPostgresSaver"，比只会用一个方案强得多。

---

## 故事 14：检索不到内容怎么避免幻觉

> **后续更新（P2/P3/P4）**：现在是两层检索门控（距离 0.96 + reranker 分数 0.45，hard FPR 95%→10%）+ `AnswerabilityMiddleware` 空检索 `jump_to=end` 固定拒答；回答层充分性检查已实现但默认关闭（402 未校准）。口径改为 FPR/FDR，不再叫"幻觉率"。→ 故事 42、43、44。

### 问题
RAG 系统在知识库中找不到相关内容时，如果直接把不相关的片段塞给 LLM，模型可能基于这些片段产生幻觉，编造听起来合理的答案。

### 分析
- LLM 有"必须回答"的倾向，即使输入不相关
- Prompt 里写"只使用资料中的信息"能缓解，但不能完全避免
- **根本解法**：检索层先判断"有没有相关内容"，没有就不调 LLM

### 方案
在 `hybrid_search` 里加距离阈值：

```python
MAX_DISTANCE = 0.96

def hybrid_search(query, k=3, max_distance=MAX_DISTANCE):
    results_with_scores = vectorstore.similarity_search_with_score(query, k=k*3)
    best_distance = results_with_scores[0][1]

    if best_distance > max_distance:
        return []   # 降级

    # 正常 RRF 合并
    ...
```

`search_knowledge` 工具处理空结果：

```python
if not results:
    return "知识库中没有找到相关信息。"
```

### 阈值怎么定（实测数据）

| 类别 | 距离范围 |
|---|---|
| 正常问题 | 0.58 ~ 0.89 |
| 乱码 | 1.15 |
| 无关问题 | 1.27 ~ 1.34 |

**选 1.1**：正常问题全过，无关问题全拦。

### 为什么用向量距离，不用 RRF 分数
- RRF 分数范围窄（0.005~0.02），无法区分好坏
- 向量 L2 距离直接反映语义相似度，范围 0~2，好判断

### 收获
**降级策略比"更好的 Prompt"更可靠。** Prompt 是软约束，模型可能不遵守；降级是硬约束，在代码层就拦住了。生产级 RAG 必须有两层防护：Prompt 防幻觉 + 检索层降级。

### 更新（2026-10-10）
上面"选 1.1"是拍脑袋定的，只有几条样例，没有统计支撑。**当时方案**：通过正负样本距离分布 + PR 曲线标定为 1.0。详见故事 29。

### 更新（2026-10-12）
语料从 550 chunk 扩到 583 chunk 后，已重新标定 `MAX_DISTANCE = 0.96`。新标定结果：P=0.990、R=1.000、F1=0.995；正样本 100 条（test_set_v2.json，seed=42）。详见故事 29。

---

## 故事 15：RAG 评估不能只看召回率

> **后续更新（v3/P2）**：已升级到 267 条 v3 测试集 + 617 chunk + 多金标 + source/chunk 双粒度 + Wilson/bootstrap CI；当前 Rerank+门控（k=5）source strict 74.5%、chunk any 65.5%、candidate@20 77.9%。下方 249 条 / 583 chunk / 57.0% 为 v2 历史口径。→ 故事 42、`PROJECT_NOTES.md` 第六节。

### 问题
一开始评估 RAG 只用召回率。但召回率有个问题：**只要期望文档出现在 Top-3 里就算命中**，不管它排第 1 还是第 3，也不管 Top-3 里其他两条是不是相关。

### 分析
单看召回率会漏掉这些信息：
- **精确率**：Top-K 里有几条是真正相关的
- **MRR**：第一个正确结果排多前
- **多样性**：结果覆盖了多少不同来源

### 方案
加三个指标：

```python
def evaluate_full(search_fn, name, k=3):
    hit = 0
    precision_sum = 0
    mrr_sum = 0

    for item in test_set:
        results = search_fn(item["question"], k)
        sources = [doc.metadata["source"] for doc in results]

        # 召回率：期望文档有没有出现
        if any(exp in sources for exp in item["expected_sources"]):
            hit += 1

        # 精确率：Top-k 里有多少是期望文档
        if sources:
            relevant = sum(1 for s in sources if s in item["expected_sources"])
            precision_sum += relevant / len(sources)

        # MRR：第一个正确结果的排名倒数
        for rank, s in enumerate(sources, 1):
            if s in item["expected_sources"]:
                mrr_sum += 1 / rank
                break

    n = len(test_set)
    print(f"召回率：{hit/n:.0%}")
    print(f"精确率：{precision_sum/n:.2f}")
    print(f"MRR：{mrr_sum/n:.2f}")
```

### 实测结果（**249 条测试集，98 篇文档 / 583 chunk**）

| 策略 | 召回率 | 精确率 | MRR | 多样性 |
|---|---|---|---|---|
| 普通相似度 | 50.6% | 0.23 | 0.39 | 2.63 |
| MMR | 37.8% | 0.15 | 0.33 | 2.79 |
| MMR + 去重 | 40.6% | 0.14 | 0.34 | **3.00** |
| 混合检索 | 52.6% | 0.24 | 0.42 | 2.57 |
| **混合检索 + Rerank** | **57.0%** | **0.25** | **0.47** | 2.56 |
| 随机基线 | **3.0%** | — | — | — |

### 关键发现
- **随机基线从 84.1% 降到 3.0%**：语料从 2 篇扩到 98 篇后，判别空间从 15.9 个点扩到 54.0 个点
- **精确率和多样性呈 trade-off**：想要多角度信息，就要接受部分结果不直接相关
- **MMR 在精确匹配上吃亏**：召回率只有 37.8%，但多样性最高
- **选策略看业务**：追求精确用混合+Rerank，需要多角度用 MMR+去重

### 收获
**单一指标会误导。** 只看召回率以为三种策略一样好，加上精确率和多样性才看出它们的 trade-off。**评估 RAG 要多个指标一起看。**

### 更新（2026-10-12）
上面的数字已更新为 **249 条测试集 + 98 篇文档 / 583 chunk** 的新版本。**判别空间从 15.9 个点扩到 54.0 个点**，各策略的差异才真正显现。详见故事 31。

### 已知不足
- **文档级召回而非 chunk 级**：用 `source`（相对路径）判断命中，同一文档的多个 chunk 算命中。粒度还可以更细
- **source 级评估可能高估效果**：估计高估 8~14 个百分点；后续需要 chunk 级标注或人工复核
- **chunk 级标注成本高**：需要人工标注每个问题的"正确 chunk id"，耗时大
- **没有端到端指标**：检索对了不等于回答对了。应该加 LLM-as-judge 或人工标注的 answer correctness

---

## 故事 16：InMemorySaver 重启丢记忆

### 问题
用 `InMemorySaver` 做多轮对话，功能正常。但服务重启后，用户的历史对话全没了。

### 分析
- `InMemorySaver` 把记忆存在**进程内存**里
- 服务重启 → 内存清空 → 用户的历史对话全没了
- 用户回来问"它是什么"，Agent 完全不知道上下文

### 方案
把 `InMemorySaver` 换成 **`AsyncSqliteSaver`**，让 LangGraph 的 checkpointer 直接做持久化。

```python
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    checkpoint_path = str(Path(__file__).resolve().parent / "checkpoints.db")
    async with AsyncSqliteSaver.from_conn_string(checkpoint_path) as saver:
        agent = create_agent(
            model, tools=tools,
            checkpointer=saver,   # 持久化 saver
            system_prompt="..."
        )
        yield
```

调用时只传当前问题，**不手动拼历史**：

```python
config = {"configurable": {"thread_id": thread_id}}
result = await agent.ainvoke(
    {"messages": [{"role": "user", "content": payload.message}]},
    config=config
)
```

### 关键设计
- **checkpointer 管历史**：Agent 自动从 SQLite 按 thread_id 加载
- **只传当前一轮**：不手动拼 `history + [当前问题]`
- **`async with` 包裹**：保证服务停止时正确关闭 SQLite 连接

### 验证
1. 第一轮问"MMR 是什么？"
2. **重启服务**
3. 第二轮问"它和普通相似度有什么区别？" → 仍能理解"它" ✅

### 收获
**让框架做框架的事。** LangGraph 的 checkpointer 就是设计来管状态的，不要在外面手动糊一层。生产环境可以无缝升级到 `AsyncPostgresSaver`，业务代码完全不用改。

### 更新（2026-10-08）
上面的验证只覆盖了**进程重启**，没覆盖**容器重建**。`docker compose down` 后容器销毁，`checkpoints.db` 也丢了。详见故事 27。

---

## 故事 17：双源记忆打架（架构重构）

> **后续更新（P0）**：在单一 checkpointer 之上加了 `SummarizationMiddleware`（20 条触发 / 保留 10 条）与租户命名空间 `principal:thread_id`；MySQL 仍只做展示/反馈层（aiomysql 连接池，写失败不阻断回答）。

### 问题
在故事 16 之前，我用的是"两层记忆"方案：短期 `InMemorySaver` + 长期 MySQL 手动加载。看起来很美，但**两个源会打架**。

### 分析
代码里同时有：

```python
memory = InMemorySaver()                          # 源 1：LangGraph checkpointer
history = load_recent_history(thread_id)          # 源 2：MySQL 手动加载
messages = history + [{"role": "user", ...}]      # 源 3：手动拼 messages
result = await agent.ainvoke({"messages": messages}, config=config)
```

**三个具体问题**：

**问题 A：消息格式混用**
- `InMemorySaver` 存的是 LangChain 的 `HumanMessage`/`AIMessage` 对象
- 手动拼的是 OpenAI 的 `{"role": "user"}` dict
- 两种格式在 state 里混着

**问题 B：历史重复累积**
- `InMemorySaver` 已经在按 `thread_id` 累积 state
- 传入的 messages 会再叠加一遍（取决于 reducer 实现）

**问题 C：消息对不完整**
- `LIMIT rounds*2` 可能把 `AIMessage(tool_calls=...)` 和对应的 `ToolMessage` 截断
- OpenAI 协议要求 `tool_calls` 和 `tool_call_id` 必须成对出现
- 这种 state 在下次请求时可能直接触发 400

### 方案
**统一到 LangGraph 的 checkpointer 做唯一真相源**，MySQL 降级为展示层。

| 角色 | 之前 | 之后 |
|---|---|---|
| 记忆源 | InMemorySaver + MySQL 手动拼 | **AsyncSqliteSaver（唯一真相源）** |
| MySQL | 记忆源 | **展示层**（给 /history 用） |
| 消息格式 | OpenAI dict 手动拼 | 统一交给 LangGraph |
| 手动加载历史 | ✅ 有 | ❌ 没有 |

**代码改动**：
1. `InMemorySaver` → `AsyncSqliteSaver`
2. 删掉 `load_recent_history` 函数
3. `/chat` 和 `/chat/stream` 只传 `{"messages": [{"role": "user", ...}]}`

### 为什么这么选
- **单一真相源**：一份历史只由一个组件管，不打架
- **符合框架意图**：LangGraph 的 checkpointer 就是干这个的
- **可平滑升级**：Sqlite → Postgres → Redis，接口不变

### 收获
**架构问题比功能 bug 更值得重视。** "两个源同时管历史"看起来能用，但埋着消息格式混用、历史重复、协议违规等隐患。**一旦发现职责重叠，就要立即统一到单一真相源。**

这也印证了一个原则：**让框架做框架的事。** 不要因为"我能自己写"就在外面糊一层，那只会让架构越来越乱。

---

## 故事 18：错误信息泄漏（安全防护）

### 问题
最初在流式接口的异常处理里，直接把异常字符串返回给客户端：

```python
except Exception as e:
    yield f"data: {json.dumps({'error': f'服务出错了：{str(e)}'})}\n\n"
```

**这有安全隐患**：`str(e)` 可能包含 API key、文件路径、SQL 结构、内部 IP 等敏感信息。

### 分析
- 异常堆栈通常包含**上游服务返回的原文**，比如 `Authentication Fails, Your api key: ****0cb1 is invalid`
- 如果直接给客户端，攻击者能通过报错探测系统结构
- 比如 `Connection refused to 10.0.1.5:3306` 暴露内网 IP
- 比如 SQL 语法错误暴露表结构和字段名

### 方案（初版）
**服务端记录完整异常，客户端只看到友好提示。**

```python
def friendly_error(e: Exception) -> str:
    msg = str(e).lower()
    if "authentication" in msg or "401" in msg or "api key" in msg:
        return "模型服务认证失败，请联系管理员"
    if "timeout" in msg or "timed out" in msg:
        return "请求超时，请稍后再试"
    if "rate" in msg or "429" in msg:
        return "请求过于频繁，请稍后再试"
    if "connection" in msg or "connect" in msg:
        return "服务暂时不可用，请稍后再试"
    return "服务暂时不可用，请稍后再试"
```

### 新问题：子串匹配的误判
这个初版用**子串匹配**判断异常类型，但 `"rate" in msg` 会误匹配：

| 原始异常 | 被误判为 |
|---|---|
| `failed to generate response` | 请求过于频繁（因为 `generate` 里有 `rate`） |
| `cannot operate on closed file` | 请求过于频繁（因为 `operate` 里有 `rate`） |
| `separate connection failed` | 请求过于频繁（因为 `separate` 里有 `rate`） |

**根本问题**：用自然语言子串匹配，边界情况多，不可靠。

### 方案（修正版）
**用异常类型 + HTTP 状态码判断，不做自然语言子串匹配。**

```python
def friendly_error(e: Exception) -> str:
    status = getattr(e, "status_code", None)  # openai 异常带这个
    if status == 401:
        return "模型服务认证失败，请联系管理员"
    if status == 429:
        return "请求过于频繁，请稍后再试"
    if isinstance(e, asyncio.TimeoutError):
        return "请求超时，请稍后再试"
    if isinstance(e, pymysql.MySQLError):
        return "存储服务暂时不可用，请稍后再试"
    return "服务暂时不可用，请稍后再试"
```

在接口里：

```python
try:
    ...
except Exception as e:
    # 服务端记录完整异常（含堆栈），方便排查
    print(f"[错误] {type(e).__name__}: {str(e)}")
    # 客户端只看到友好提示
    raise HTTPException(status_code=500, detail=friendly_error(e))
```

### 为什么这么选
- **安全**：不泄漏 API key、内网 IP、SQL 结构等
- **准确**：用异常类型 + 状态码，不会误判
- **可排查**：服务端日志保留完整信息，运维能定位问题

### 收获
**生产环境的异常处理必须分层**：
- **服务端日志**：完整异常 + 堆栈，方便排查
- **客户端响应**：映射后的友好提示，不泄漏内部信息

**更重要的教训**：用**结构化判断**（异常类型、状态码）而不是**自然语言匹配**（子串）。自然语言的边界情况太多，总有误判。

---

## 故事 19：缓存 key 不含上下文（缓存正确性）

> **后续更新（P1）**：删除上下文版本缓存后，P1 重新设计了**精确 query 的 LRU 检索缓存**（只缓存粗排+精排的检索结果，key 含 query 与检索配置；默认 256，`RAG_RETRIEVAL_CACHE_SIZE=0` 关闭；算法升级为实际使用的 `hashlib`/LRU 并带单测）。原来的教训仍成立：缓存 key 的设计假设必须跟着数据模型走，命中率/失效条件先算清。→ 故事 41。

### 问题
加了多轮对话后，缓存 key 从"只按 query"改成"按 thread_id + query"：

```python
key = f"chat:{thread_id}:{hashlib.md5(query.encode()).hexdigest()}"
```

看起来解决了会话隔离问题，但**仍有一个正确性 bug**：

**场景**：
```text
第 1 轮：用户问 "MMR 是什么？" → 答案 A → 缓存 key = chat:user1:abc123
第 2 轮：用户问 "它和普通相似度有什么区别？" → 答案 B
第 3 轮：用户又问 "MMR 是什么？"
        → 命中缓存 key chat:user1:abc123 → 返回答案 A
        → 但此时上下文变了（多了第 2 轮），答案应该不一样
```

**根因**：上下文没进 key，同一个 query 在不同上下文里命中同一缓存。

### 分析
- 多轮对话下，**答案依赖上下文**，不只是 query
- 上下文变了（新增了对话历史），同样的 query 应该重新生成
- 只按 query 做 key，等于假设"同一问题答案永远一样"，这个假设在**多轮对话**下不成立
- 这和故事 12（串台问题）是**同一类问题的不同表现**：
  - 故事 12：跨会话串台，靠 `thread_id` 解决
  - 故事 19：同会话上下文错配，靠"上下文版本号"解决

### 方案（初版）
把**上下文版本号**也加进 key：

```python
def get_context_version(thread_id: str) -> int:
    """获取该会话的上下文版本号（= MySQL 里的消息数）"""
    conn = pymysql.connect(...)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM conversations WHERE thread_id = %s",
                (thread_id,)
            )
            count = cur.fetchone()[0]
    finally:
        conn.close()
    return count

def get_cached(thread_id: str, query: str, context_version: int):
    key = f"chat:{thread_id}:v{context_version}:{hashlib.md5(query.encode()).hexdigest()}"
    return r.get(key)

def set_cache(thread_id: str, query: str, answer: str, context_version: int, ttl: int = 3600):
    key = f"chat:{thread_id}:v{context_version}:{hashlib.md5(query.encode()).hexdigest()}"
    r.set(key, answer, ex=ttl)
```

**缓存 key 四段结构**：

| 段 | 作用 |
|---|---|
| `chat:` | 命名空间隔离 |
| `thread_id` | 防止跨会话串台 |
| `v{context_version}` | 防止同会话上下文错配 |
| `{md5}` | query 的 MD5 |

### 实测验证

```text
第一次：[缓存写入] MMR 是什么？ (v0)
第二次：[缓存写入] MMR 是什么？ (v2)   ← 版本变了，缓存没命中
```

第二次问同一个问题，因为 `context_version` 从 `v0` 变成 `v2`，**缓存 key 不一样，所以没命中，重新调了 Agent**。

### 新问题：命中率结构性为 0
看起来"正确性优先"，但**实际是缓存彻底失效**：

- `context_version` 来自 MySQL 行数
- 每轮对话往 MySQL 写 2 行（human + ai）
- 所以版本号每轮 **+2**
- 同一个问题问第二次，key 一定不一样，**必然 miss**

**结论**：这个缓存的命中率结构性为 0。除了增加两次 MySQL 查询开销，没有任何收益。

### 最终方案：删掉缓存
既然命中率为 0，缓存就是纯负优化。**直接删掉。**

```python
# 删掉的代码：
# import redis
# import hashlib
# r = redis.Redis(...)
# def get_context_version(...)
# def get_cached(...)
# def set_cache(...)

# 简化为：
@app.post("/chat")
async def chat(payload: ChatRequest):
    thread_id = payload.thread_id

    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}

    try:
        result = await agent.ainvoke({...}, config=config)
        answer = result["messages"][-1].content
    except Exception as e:
        raise HTTPException(500, detail=friendly_error(e))

    try:
        save_conversation(thread_id, "human", payload.message)
        save_conversation(thread_id, "ai", answer)
    except Exception as e:
        print(f"[MySQL 写入失败] {type(e).__name__}: {str(e)}")

    return ChatResponse(reply=answer)
```

### 为什么最终选择删缓存
- **命中率为 0**：加了个寂寞
- **破坏双源一致性**：缓存命中时写 MySQL，但 agent 的 checkpointer 没走
- **负优化**：增加 2 次 MySQL 查询开销
- **正确性 bug**：如果 context_version 算错，会返回错误答案

**删掉比修更简单、更干净。**

### 收获
**缓存设计要跟着数据模型演进。** 从单轮对话到多轮对话，缓存的假设从"query → 答案"变成"query + context → 答案"。**假设变了，key 的结构就要跟着改。**

**但更重要的是**：**缓存不是免费午餐。** 加缓存前先算账：
- 命中率是多少？
- 每次 miss 的代价 vs 每次命中的收益？
- 缓存维护成本（key 设计、失效策略、一致性）？

**如果命中率结构性为 0，缓存就是负优化。删掉是最优解。**

这也是**功能演进引发设计回归**的又一个例子：
- 加多轮对话 → 故事 12 发现串台 → 加 thread_id
- 加多轮对话 → 故事 19 发现上下文错配 → 加 context_version
- 加 context_version → 发现命中率 0 → **删掉整个缓存**

**每次加功能，都要回头检查一遍所有假设，包括"加这个功能到底值不值"。**

---

## 故事 20：requirements.txt 从未在干净环境验证

### 问题
项目里 `pip install` 装了一堆包，但 `requirements.txt` 只写了最初那 10 个。

在干净 venv 里跑 `pip install -r requirements.txt` 后，`python -c "import rag_api.api_agent"` 立刻报错：
```text
ModuleNotFoundError: No module named 'redis'
```

### 分析
代码里实际 import 的第三方包有 18 个，`requirements.txt` 里只声明了 10 个。**缺 8 个**：

| 缺失包 | 被谁 import |
|---|---|
| `redis` | api_agent.py |
| `pymysql` | api_agent.py |
| `langchain-community` | mcp_rag_server.py（FAISS） |
| `langchain-text-splitters` | mcp_rag_server.py（切分） |
| `langgraph-checkpoint-sqlite` | api_agent.py（AsyncSqliteSaver） |
| `aiosqlite` | AsyncSqliteSaver 的底层依赖 |
| `jieba` | mcp_rag_server.py（中文分词） |
| `rank-bm25` | mcp_rag_server.py（BM25） |

**根因**：开发过程中逐个 `pip install` 补包，**忘了同步回 `requirements.txt`**。

### 杀伤力
- 面试官 clone 下来，`pip install -r requirements.txt` 装到一半就报错
- Docker 构建时，容器里缺 `redis`，`uvicorn` 一 import 就崩
- CI 流水线同理（**2026-10-16 补充**：CI 已落地，`pip install -r requirements-dev.txt` 会把这类缺失暴露在 push 阶段）

**这是"项目能不能在别人机器上跑"的最底线问题。**

### 方案
1. 遍历项目里所有 `.py` 文件，提取所有 `import` 语句
2. 映射到对应的 pip 包名（注意：import 名里的下划线 `_` 通常要换成连字符 `-`）
3. 补全 `requirements.txt`
4. **在干净 venv 里验证**：
   ```cmd
   python -m venv .venv-test
   .venv-test\Scripts\activate
   pip install -r requirements.txt
   python -c "import rag_api.api_agent; print('导入成功')"
   ```

### 修复后的清单（18 个）

```text
fastapi>=0.136.0
uvicorn>=0.48.0
langchain>=1.4.0
langchain-openai>=1.6.0
langchain-mcp-adapters>=0.3.0
langchain-community>=0.4.0
langchain-text-splitters>=1.0.0
langgraph>=1.2.0
langgraph-checkpoint-sqlite>=2.0.0
aiosqlite>=0.20.0
fastmcp>=3.4.0,<4.0.0
sentence-transformers>=5.5.0
faiss-cpu>=1.14.0
python-dotenv>=1.2.0
pymysql>=1.1.0
jieba>=0.42.0
rank-bm25>=0.2.2
```

（`redis` 现在正式用于限流，不再是"预留"）

### 为什么这个问题容易被忽略
- 开发时，**你机器上碰巧有**这些包（之前手动装过）
- 所以你本地能跑，感觉不到问题
- 但换机器就崩

**依赖清单必须经过干净环境验证，否则就是装饰品。**

### 收获
**每装一个新包，立刻 `pip freeze` 或手动补进 `requirements.txt`。** 更好的做法是用 `uv` 或 `poetry`，它们在装包时自动维护依赖清单，不需要手动同步。

**面试时能讲**：
> "我之前踩过一个坑：项目里 `pip install` 装了一堆包，但 `requirements.txt` 只写了最初那 10 个。后来在一个干净 venv 里跑 `pip install -r requirements.txt`，立刻发现 `redis`、`pymysql`、`jieba`、`rank-bm25` 这些都没声明。修法是把所有 `.py` 文件的 import 语句扫一遍，映射到 pip 包名，补全清单，再在新环境里验证。这件事让我意识到：依赖清单必须经过干净环境验证，否则就是装饰品。"

---

## 故事 21：Docker 构建报 `unpigz corrupted`（2026-10-08）

### 问题
Docker 构建到 `exporting to image` / `unpacking to image` 阶段突然失败：

```text
#16 exporting to image
#16 unpacking to docker.io/library/agent-agent-api:latest
#16 ERROR: failed to extract layer sha256:f7dfae7ab81225ebfe4b866133d90a08b596073e07813dcada89a0823070199d: 
    exit status 1: unpigz: skipping: <stdin>: corrupted -- incomplete deflate data
failed to solve: Unavailable: error reading from server: EOF
```

### 分析
- 报错位置在 `unpacking`（写盘阶段），不是编译阶段 → **不是代码问题，是环境问题**
- 报错关键词 `corrupted -- incomplete deflate data` → 写入被截断
- 第一反应查磁盘：
  ```powershell
  Get-PSDrive C
  # 结果：C 盘 200 GB，Free 0.00 GB ← 命中
  wsl -d docker-desktop df -h
  # 结果：/mnt/host/c 200.0G 200.0G 0 100% ← 确认
  ```
- Docker 解压镜像层时要往 C 盘写数据，**C 盘一个字节都写不进去**，管道被截断

### 方案
1. **清 C 盘**（管理员 PowerShell）：
   ```powershell
   cleanmgr /sageset:1    # 弹出窗口，全勾
   cleanmgr /sagerun:1

   Remove-Item "C:\Windows\SoftwareDistribution\Download\*" -Recurse -Force
   Remove-Item "$env:TEMP\*" -Recurse -Force
   Remove-Item "$env:USERPROFILE\.cache\huggingface" -Recurse -Force
   pip cache purge
   ```
   清出约 10 GB。

2. **把 Docker 数据迁到 D 盘**（见故事 22）。

### 为什么是"磁盘满"而不是"改代码"
`unpigz corrupted` 和 `incomplete deflate data` 这种错误，**永远是 I/O 层面的问题**，不是程序 bug。看到这类错误，排查顺序应该是：
1. 磁盘空间
2. 磁盘 I/O 故障（坏道、文件系统损坏）
3. 网络传输中断（如果在 pull 阶段）
4. Docker 缓存损坏

**先查磁盘，再查别的。**

### 收获
**Docker 构建失败的第一排查项是磁盘空间。** 尤其在中国 Windows 环境下，C 盘经常被一堆缓存、Docker 虚拟磁盘、HuggingFace 模型吃满。**磁盘满时，各种"看似离奇"的构建报错都可能是写盘失败导致的。**

---

## 故事 22：Docker 数据从 C 盘迁到 D 盘（2026-10-08）

### 问题
故事 21 里，清出 10 GB 后 C 盘还是不够——因为 **Docker 的 WSL2 虚拟磁盘 (`ext4.vhdx`) 默认存在 C 盘**，占了 **55.7 GB**。每次构建镜像都会往这个 vhdx 里写，越写越大。

### 分析
- Docker Desktop 在 Windows 上用 WSL2 后端
- WSL2 的虚拟磁盘默认在 `C:\Users\<user>\AppData\Local\Docker\wsl\`
- 这个 vhdx 是**动态扩容**的，但**不会自动缩容**——删了的镜像不会立即释放空间
- 加上 Docker 构建缓存，很容易撑到几十 GB

### 方案
**Docker Desktop 内置了 GUI 迁移功能**：

1. 托盘图标 → Docker Desktop → **Settings** → **Resources** → **Advanced**
2. 找到 **Disk image location**
3. 改成 `D:\Docker`（提前手动建好目录）
4. 点 **Apply & Restart**
5. 等它自动迁移 vhdx（几分钟到十几分钟）

**结果**：
```
C 盘：10.20 GB → 65.25 GB
D:\Docker：55.73 GB
```

### 为什么不用其他方法
- **`wsl --export` + `wsl --import`**：能迁，但会丢 Docker 的元数据，镜像/容器可能全没
- **`Optimize-VHD`**：Windows Home 版没有 Hyper-V 模块，跑不了
- **`docker system prune -a`**：只清镜像和缓存，不动 vhdx 本身
- **GUI 迁移**：官方路径，保留数据，不动 Docker 状态

### 顺手：项目也搬到 D 盘
```cmd
Move-Item "C:\Users\wzyls\Desktop\Agent" "D:\Projects\Agent"
```
失败（被 Docker 进程占用）时用 `robocopy`：
```cmd
robocopy "C:\Users\wzyls\Desktop\Agent" "D:\Projects\Agent" /E /MOVE /R:0 /W:0
```

### 收获
**Docker 数据默认在 C 盘，长期使用会撑爆系统盘。** 装机时第一件事就是改 Disk image location 到其他盘。C 盘紧张时，这个操作能一步腾出几十 GB。

**面试时能讲**：
> "我遇到过 Docker 构建报 `unpigz corrupted`，一开始以为是网络问题，后来查 C 盘发现已经 0 字节。根因是 Docker 的 WSL2 虚拟磁盘默认在 C 盘，占了 55 GB。解决方案是在 Docker Desktop 的 Settings 里改 Disk image location 到 D 盘，一键迁移，C 盘从 10 GB 恢复到 65 GB。"

---

## 故事 23：pip 清华源突然超时（2026-10-08）

### 问题
改完 Dockerfile 重新构建，pip 下载突然开始超时：

```text
ReadTimeoutError: HTTPSConnectionPool(host='pypi.tuna.tsinghua.edu.cn', port=443): 
Read timed out.
```

**但"之前明明不超时"** —— 之前同样用清华源，构建成功过。

### 分析
分两层看：

**第一层：为什么"之前不超时"？**
- 之前构建的镜像里，`RUN pip install` 这一层的 hash 命中缓存
- Docker 看到这一层和上次完全一样，直接 `CACHED`
- **pip 根本没走网络**，所以不会超时

**第二层：为什么"这次超时"？**
- 我改 Dockerfile 时把 pip 命令从：
  ```
  pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  ```
  改成：
  ```
  pip install --no-cache-dir --prefix=/install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  ```
- **多了 `--prefix=/install` 五个字**，Docker 认为"命令变了"，缓存失效
- 必须从零下载所有依赖，包括 **CUDA 全家桶 3~5 GB**
- 清华源在下载超大包（triton 248 MB、cudnn 500 MB）时容易超时

### 方案
1. **换阿里云源**（比清华稳定）：
   ```
   -i https://mirrors.aliyun.com/pypi/simple/
   --trusted-host mirrors.aliyun.com
   ```
2. **加超时和重试参数**：
   ```
   --timeout 300
   --retries 10
   ```
3. **根本解法**：用 CPU 版 torch（见故事 24），下载量从 5 GB 砍到 600 MB

### 收获
**"为什么之前不超时？"要分两层思考**：
- 表层：网络抖动
- 深层：Docker 层缓存失效，让之前"不联网"的操作变成了"联网"

**改 Dockerfile 里任何命令的细微参数，都可能导致整层缓存失效。** 改之前想清楚：这一层是不是高频变动？能不能拆出来？

**另一个教训**：不要默认"之前能用现在也能用"。**"之前能用"往往只是因为缓存命中了。**

---

## 故事 24：CPU 版 torch vs CUDA 版（2026-10-08）

### 问题
用默认的 `pip install torch` 会拉**CUDA 全家桶**：

| 包 | 大小 |
|---|---|
| torch | ~900 MB |
| triton | 248 MB |
| nvidia-cudnn-cu13 | ~500 MB |
| nvidia-nccl-cu13 | ~200 MB |
| nvidia-nvshmem-cu13 | ~100 MB |
| nvidia-cusparselt-cu13 | ~100 MB |
| **合计** | **3~5 GB** |

**下载 5 GB 在镜像源上很容易超时。**

### 分析
- 本项目只用 **bge-small-zh-v1.5**（24 MB 小模型）做 embedding
- RAG 检索走 FAISS（CPU）
- LLM 推理走 DeepSeek API（云端，不在容器里跑）
- **容器里唯一用 torch 的地方就是 embedding，CPU 毫秒级**
- **装 CUDA 全家桶是杀鸡用牛刀**

### 方案
在 `requirements.txt` 顶部加两行：
```
--extra-index-url https://download.pytorch.org/whl/cpu
torch
```

**原理**：PyTorch 官方 CPU 源里 torch 版本是 `2.x.x+cpu`。按 PEP 440 版本规则，`2.9.0+cpu > 2.9.0`，**pip 会自动选 CPU 版**。

### 效果对比

| 项目 | CUDA 版 | CPU 版 |
|---|---|---|
| torch | 900 MB + 一堆 CUDA 依赖 | **126 MB** |
| triton | 248 MB | **不装** |
| nvidia-cudnn-cu13 | ~500 MB | **不装** |
| nvidia-nccl-cu13 | ~200 MB | **不装** |
| nvidia-nvshmem-cu13 | ~100 MB | **不装** |
| **总下载量** | **3~5 GB** | **~600 MB** |
| **镜像大小** | 3.51 GB | **2.42 GB** |

### 为什么这么选
- **性能需求**：本项目用不到 GPU，CPU 版完全够用
- **下载稳定**：600 MB 在 300 秒超时内稳定完成
- **镜像小**：少了 1.1 GB
- **构建快**：从 33 分钟降到 5~10 分钟

### 收获
**装依赖前先问："这个项目真的需要 GPU 吗？"** 很多 RAG / Agent 项目只是用 embedding 模型，CPU 完全够用。**默认装 CUDA 版 = 拉 5 GB 垃圾进镜像。**

**面试时能讲**：
> "我把 torch 从默认的 CUDA 版换成 CPU 版，下载量从 5 GB 砍到 600 MB，镜像从 3.5 GB 瘦到 2.4 GB。因为我们项目只用 bge-small 做 embedding，24 MB 的小模型在 CPU 上毫秒级，根本不需要 GPU。改法是在 requirements.txt 顶部加一行 `--extra-index-url https://download.pytorch.org/whl/cpu`。"

---

## 故事 25：Windows wheel 不能给 Linux 容器用（2026-10-08）

### 问题
为了避开容器内 pip 下载超时，我想先在 Windows 宿主机下载所有 wheel 到 `wheelhouse/`，再让容器离线安装。

宿主机跑：
```cmd
pip download -r requirements.txt -d wheelhouse -i https://mirrors.aliyun.com/pypi/simple/
```

下完了，`dir wheelhouse` 显示 100+ 个 whl。看文件名：
```
torch-2.14.1+cpu-cp314-cp314-win_amd64.whl
faiss_cpu-1.15.1-cp314-cp314-win_amd64.whl
pywin32-312-cp314-cp314-win_amd64.whl
...
```

### 分析
**三个维度都不匹配**：

| 维度 | Windows 宿主机 | Linux 容器 |
|---|---|---|
| 操作系统 | `win_amd64` | `manylinux*` |
| Python 版本 | `cp314`（本机 3.14） | `cp312`（容器 3.12） |
| ABI | Windows ABI | Linux ABI |

wheel 文件名后缀解读：
```
torch-2.14.1+cpu-cp314-cp314-win_amd64.whl
                ^^^^^  ^^^^^  ^^^^^^^^
                CPython 3.14  Windows amd64
```

**Docker 容器里**：
- 平台是 Linux（`manylinux`）
- Python 3.12（`cp312`）
- **一个都装不上**

### 方案
**放弃 wheelhouse 方案，回到容器内直接下载**（配合故事 23 的阿里云源 + 故事 24 的 CPU 版 torch，下载量降到 600 MB，能过）。

**如果非要本地下 wheel 给容器用**，必须用 `--platform` 明确指定：
```cmd
pip download -r requirements.txt -d wheelhouse ^
    --platform manylinux2014_x86_64 ^
    --platform manylinux_2_17_x86_64 ^
    --platform manylinux_2_28_x86_64 ^
    --platform any ^
    --python-version 3.12 ^
    --only-binary=:all: ^
    --timeout 300 --retries 10
```

### 为什么容易踩
- 开发时"下个 wheel 而已"看起来很简单
- 但 pip 默认下载**当前平台**的 wheel
- 宿主机是 Windows/Python 3.14，容器是 Linux/Python 3.12
- **两个环境的 wheel 不通用**

### 收获
**别在宿主机给容器下 wheel**——这是**跨平台工具链陷阱**。除非明确用 `--platform` + `--python-version` 指定目标平台，否则宿主机下下来的都是"自己用得上、容器用不了"的 whl。

**面试时能讲**：
> "为了避开容器内 pip 超时，我试过在 Windows 宿主机下载 wheel 让容器离线安装。结果发现宿主机 Python 3.14 下载的是 `win_amd64` + `cp314` 的 wheel，而容器是 Linux + Python 3.12，需要 `manylinux` + `cp312`，一个都装不上。后来我明白了：wheel 是平台相关的，跨平台必须用 `--platform` 明确指定。"

---

## 故事 26：MCP Server 硬编码 HF 缓存路径（2026-10-08）

### 问题
Docker 容器启动后，`/chat` 请求立刻报错：

```text
FileNotFoundError: [Errno 2] No such file or directory: 
'/root/.cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5/snapshots'
```

MCP Server 启动失败 → 子进程崩溃 → `Connection closed` → FastAPI startup failed。

### 分析
看 `mcp_rag_server.py` 第 24 行：

```python
model_path = str(next(
    (Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-small-zh-v1.5" / "snapshots")
    .iterdir()
))
```

**代码硬编码了 HF 缓存路径**，直接去 `snapshots/` 目录里找模型文件。这要求：
1. 该目录必须存在
2. 里面必须有 hash 命名的子目录
3. 子目录里有 `config.json`、`model.safetensors` 等文件

**为什么容器里没有这个目录？**
- Dockerfile 里我删了构建期下载模型那行 `RUN python -c "...SentenceTransformer..."`（避网络超时）
- 改成运行时 volume 挂载：`./hf_cache:/root/.cache/huggingface`
- **但宿主机 `hf_cache/` 是空的** —— 从没跑过下载命令

### 方案（第一版：临时修）

**宿主机先把模型下到 `hf_cache/`**：

```cmd
cd /d D:\Projects\Agent
set HF_HOME=D:\Projects\Agent\hf_cache
set HF_ENDPOINT=https://hf-mirror.com
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-small-zh-v1.5')"
```

下载 192 MB（包含 13 个文件）。**因为 volume 挂载，容器内 `/root/.cache/huggingface/` 就能看到这些文件。**

### 方案（最终版：三级探测，2026-10-08）

**问题升级**：本地修好后，容器里又崩了。原因：
- MCP Server 是 `api_agent.py` 用 stdio 拉起的**子进程**
- `MultiServerMCPClient` 起子进程时，环境变量**可能不完整传递**
- 容器里 `HF_HOME` 为空时，代码 fallback 到项目内 `hf_cache/`（容器里不存在）

**改成三级探测**：

```python
import os
import sys
from pathlib import Path

# ===== HF 环境初始化（必须在 sentence_transformers 之前）=====
def _resolve_hf_home() -> str:
    if os.environ.get("HF_HOME"):           # 1. 显式环境变量
        return os.environ["HF_HOME"]
    container_default = Path("/root/.cache/huggingface")
    if container_default.exists():          # 2. 容器默认挂载点
        return str(container_default)
    return str(Path(__file__).resolve().parent.parent / "hf_cache")   # 3. 本地开发

_HF_HOME = _resolve_hf_home()
os.environ["HF_HOME"] = _HF_HOME
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ... import 之后

class LocalEmbeddings(Embeddings):
    def __init__(self, model_name):
        # 让 HF 自己根据 HF_HOME 解析缓存
        self.model = SentenceTransformer(model_name)

embedding = LocalEmbeddings("BAAI/bge-small-zh-v1.5")
```

**同时 compose 里加环境变量双保险**：

```yaml
environment:
  - HF_ENDPOINT=https://hf-mirror.com
  - HF_HOME=/root/.cache/huggingface
  - HF_HUB_OFFLINE=1
  - TRANSFORMERS_OFFLINE=1
```

### 收获
**不要在代码里硬编码缓存路径。** 让库自己处理缓存逻辑（HF 的 `snapshot_download` 或 `SentenceTransformer` 都会自动管理）。硬编码路径的问题：
- 换环境就失效
- 依赖精确的目录结构
- 出错了不容易发现

**第二个教训**：**Dockerfile 里删了某行 RUN，要检查这行原本"副作用"（下载模型）有没有别的补偿机制。** 我删了 `RUN python -c "...下载模型..."`，改成 volume 挂载，但**忘了让用户先下载**。

**第三个教训**：**MCP 子进程的环境变量可能不完整。** 这是 fastmcp + langchain-mcp-adapters 底层 stdio 传输的一个特点。用**多级探测**（环境变量 > 容器默认路径 > 项目内路径）绕过。

**面试时能讲**：
> "我 Docker 化时把模型下载从构建期移到运行时 volume 挂载。但改完启动容器报 `FileNotFoundError: snapshots 目录不存在`。根因是 MCP Server 硬编码了 HF 缓存路径，而且子进程的环境变量可能不完整。我改成三级探测：环境变量 > 容器默认挂载点 `/root/.cache/huggingface` > 项目内 `hf_cache/`。这样本地和容器都能跑。"

---

## 故事 27：checkpoints.db 无 volume，容器重建丢记忆（2026-10-08）

### 问题
README 宣传"服务重启不丢历史"，但**只在进程重启场景下成立**。`docker compose down` 后：
- 容器销毁
- `rag_api/checkpoints.db` 随之消失
- 用户的历史对话全丢

**这是一个很容易忽略的边界**：restart ≠ down。

### 分析
原 `docker-compose.yml` 只挂了一个 volume：
```yaml
volumes:
  - ./hf_cache:/root/.cache/huggingface   # 只挂了 HF 缓存
  # 缺 checkpoints volume
```

`api_agent.py` 里的路径：
```python
checkpoint_path = str(Path(__file__).resolve().parent / "checkpoints.db")
```
**落在源码目录里，宿主机看不到。**

### 方案

**① 宿主机建目录：**
```cmd
mkdir D:\Projects\Agent\data
```

**② 改 `api_agent.py`：**
```python
# checkpointer 持久化路径：优先用 DATA_DIR（容器里由 compose 设定），
# 否则用 rag_api/data/（本地开发）
data_dir = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parent / "data"))
data_dir.mkdir(parents=True, exist_ok=True)
checkpoint_path = str(data_dir / "checkpoints.db")
async with AsyncSqliteSaver.from_conn_string(checkpoint_path) as saver:
    ...
```

**③ 改 `docker-compose.yml`：**
```yaml
environment:
  - DATA_DIR=/app/data
volumes:
  - ./hf_cache:/root/.cache/huggingface
  - ./data:/app/data       # 新增
```

**④ 把旧的 db 挪到新位置：**
```cmd
move rag_api\checkpoints.db data\checkpoints.db
```

**⑤ `.gitignore` 加 `data/`：**
```
data/
```

### 验证
```cmd
:: 1. 问一个问题
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -H "Authorization: Bearer your-secret-key-here" -d "{\"message\": \"MMR 是什么？\", \"thread_id\": \"p0b_test\"}"

:: 2. 完全销毁容器
docker compose down

:: 3. 重建
docker compose up -d

:: 4. 用代词问
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -H "Authorization: Bearer your-secret-key-here" -d "{\"message\": \"它和普通相似度有什么区别？\", \"thread_id\": \"p0b_test\"}"
```

**第 4 步能理解"它"= MMR → 记忆持久化生效。**

**宿主机 `data/checkpoints.db` 大小会实时变化，证明写入生效。**

### 为什么挂目录，不挂文件
**不要**用这种写法：
```yaml
- ./checkpoints.db:/app/rag_api/checkpoints.db      # ❌ 危险
```

**原因**：如果宿主机 `./checkpoints.db` 不存在，Docker **会创建一个同名目录**挂进去，导致 SQLite 打不开。挂目录比挂文件稳。

### 收获
**Docker 持久化有三个层次，缺一不可**：
1. **代码层**：用环境变量（`DATA_DIR`）决定路径，不用硬编码
2. **compose 层**：volume 挂载到宿主机
3. **git 层**：`.gitignore` 忽略运行时文件（`data/`）

**"服务重启不丢"这句话要拆开看**：
- `docker compose restart` → 只重启进程，容器不销毁，DB 还在容器里 ✅
- `docker compose down` → 销毁容器，DB 一起消失 ❌
- `docker compose down && up` → 除非有 volume，否则记忆全丢

**面试时能讲**：
> "Docker 化的一个坑是 checkpoints 持久化。`AsyncSqliteSaver` 默认把 DB 写在容器内部，`docker compose down` 就全丢了。我的做法是用 `DATA_DIR` 环境变量决定路径，compose 里把 `./data` 挂到 `/app/data`。本地开发 fallback 到 `rag_api/data/`。验证过：`docker compose down` 后 `up -d`，用代词问，Agent 还能回忆起上一轮。"

---

## 故事 28：评估代码和部署代码分叉（2026-10-09）

### 问题
项目里有两份 `hybrid_search`：
- `mcp_test/mcp_rag_server.py`：有 `max_distance` 降级
- `eval/hybrid_search_test.py`：没有降级

**所以 README 里"混合检索加权 RRF"的数字，描述的不是部署的系统。**

更糟的是：评估脚本没有随机基线。"三种策略都是 100% 召回率"看起来很漂亮，但没有对照系——不知道这个 100% 含金量是多少。

### 分析
**为什么会出现分叉**：开发时"顺手复制一份改改"最省事，不用考虑模块化。这在单个文件里没问题，但一旦有**多个消费方**（服务端 + 评估脚本 + 未来的测试），分叉就变成隐藏 bug。

**为什么必须修**：
- 面试官问"你 README 里的数字怎么来的"，答不出可复现的脚本就是扣分
- 招聘方最关心的不是"结果多好"，而是"结果可信吗"
- 无随机基线 = 不知道自己离天花板有多远

### 方案

**① 抽公共模块 `rag_core/search.py`**：
```python
# rag_core/search.py
def hybrid_search(query, vectorstore, bm25, all_docs, k=3, ...):
    ...
```
服务端和评估都 `from rag_core.search import hybrid_search`。

**② Dockerfile 加 COPY**：
```dockerfile
COPY rag_core/ ./rag_core/
```

**③ `mcp_rag_server.py` 加 sys.path hack**（脚本在 `mcp_test/` 子目录，找不到项目根的 `rag_core`）：
```python
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag_core.search import hybrid_search, ...
```

**④ 评估脚本加随机基线**（组合公式精确计算，不用模拟）：
```python
from math import comb
from collections import Counter

def random_baseline(test_set, all_docs, k=3):
    """
    从全部 chunk 里随机抽 k 个，算 source 级召回率期望。
    P(至少命中一个期望 source) = 1 - C(N - n_expected, k) / C(N, k)
    """
    n_total = len(all_docs)
    source_counts = Counter(doc.metadata["source"] for doc in all_docs)

    total = 0.0
    for item in test_set:
        n_expected = sum(source_counts.get(s, 0) for s in item["expected_sources"])
        prob = 1 - comb(n_total - n_expected, k) / comb(n_total, k)
        total += prob
    return total / len(test_set)
```

**⑤ 删掉旧的 `eval/hybrid_search_test.py`。**

### 效果（30 条测试集时的数字）

跑 `python eval/eval_retrieval.py`：
```
[随机基线] 召回率：84.1%

策略                              召回率      精确率      MRR      多样性
普通相似度                        100.0%     0.87     0.96     1.37
MMR                              100.0%     0.83     0.97     1.43
MMR + 按来源去重                  100.0%     0.77     0.97     1.57
混合检索（向量+BM25+RRF）          96.7%     0.86     0.94     1.30
```

### 更新（2026-10-12）
**后来扩语料 + 扩测试集**，随机基线降到 **3.0%**，判别空间从 15.9 个点扩到 **54.0 个点**。详见故事 31。

### 收获
**任何被多个消费方引用的逻辑，都要抽公共模块。** 复制粘贴在当时省事，但埋下"两份实现漂移"的雷。

**评估脚本必须能自己跑出所有报出的数字。** 别人 clone 项目后跑一条命令，能验证 README 里每张表的每个数字——这是"可信"的最基本要求。

**随机基线是评估的地板，不是天花板。** 没有地板就无法判断"100% 召回"到底含金量多高。

**面试时能讲**：
> "我评估脚本和服务端各写了一份 hybrid_search，参数还不一样——评估那份缺距离降级。发现后把检索逻辑抽到 rag_core/search.py，两边都 import，Dockerfile 也加了 COPY。同时给评估脚本加了随机基线，用组合公式精确计算。"

---

## 故事 29：`MAX_DISTANCE` 阈值拍脑袋定（2026-10-10，更新于 2026-10-12）

> **后续更新（P2）**：0.96 只是第一级门控；第二级用 reranker top-1 分数 0.45（267 正 + 45 负标定），将 hard 负样本 FPR 从 95% 降到 10%、combined 从 44.4% 降到 4.4%，代价是正样本接受率 90.3%、chunk any 65.5%。当前 `calibration_v3.json` 用 100 正（v3 gold）+ 45 负：正样本距离 0.296~0.887、easy 负 0.813~1.420、hard 负 0.623~0.991，0.96 下 P/R/F1 = 0.833/1.000/0.909（下方"正 0.363~0.958、负 0.813~1.420"是旧 v2 100 正 + 25 负口径）。旧"幻觉率 1%"说法已废弃，统一用 FPR/FDR。→ 故事 42。

### 问题
降级阈值 `MAX_DISTANCE = 1.1` 是早期凭感觉定的——跑了几条样例，正常问题距离 0.58~0.89，无关问题 1.15~1.34，中间取个约数。**没有任何统计支撑，也没有评估覆盖。**

面试官问"为什么是 1.1"，只能说"实测差不多在这"，答不出"为什么不是 1.0 或 1.2"。

### 分析
**"拍脑袋定超参数"是常见的工程债**：
- 单点验证（跑几条样例）看起来够用，但样本量太小，受偶发因素影响大
- 没有正负样本对照，不知道"距离分布是否真的能分开两类"
- 没有 PR 曲线，不知道阈值在哪个点上是权衡最优
- 阈值变了没有回归测试，改了不知道好坏

**为什么必须标定**：
- 阈值直接决定"系统什么时候拒答"——这是 RAG 幻觉防护的最后一关
- 面试时"我做了标定实验"和"我拍脑袋定的"是两个量级的回答
- 标定脚本本身也是"可复现性"的一部分

### 方案

**① 构造正负样本**：
- 正样本 100 条：从 `test_set_v2.json` 抽样，seed=42
- 负样本 25 条：手动造"知识库明显没有"的问题（天气、美食、电影、体育等）
- 存成 `eval/negatives.json`

**② 对每条问题算 `best_distance`**：
```python
def best_distance(query):
    results = vectorstore.similarity_search_with_score(query, k=1)
    return results[0][1] if results else float("inf")
```

**③ 画距离分布直方图**：
- 正样本蓝色，负样本红色，叠加看重叠
- 结果：正样本 0.363~0.958（中位数 0.709），负样本 0.813~1.420（中位数 1.176）
- **重叠区 [0.813, 0.958]**——判别力天花板，任何阈值都必然有误判

**④ 扫 101 个阈值（0.5~1.5）算 P/R/F1**：
```python
def evaluate_threshold(thr):
    tp = sum(1 for d in pos_dists if d <= thr)
    fp = sum(1 for d in neg_dists if d <= thr)
    fn = len(pos_dists) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1
```

**⑤ 选阈值**：

| 阈值 | P | R | F1 | 说明 |
|---|---|---|---|---|
| 1.10（原值） | 0.909 | 1.000 | 0.952 | 幻觉率 9.1% |
| 1.00（旧标定） | 0.967 | 0.967 | 0.967 | 幻觉率 3.3%，漏答 3.3% |
| **0.96（当前）** | **0.990** | **1.000** | **0.995** | **幻觉率约 1.0%，漏答 0%** |

**为什么选 0.96 而不是旧 1.00**：
- 正样本距离上界是 0.958，取 0.96 可以全收正样本
- 比 1.0 更紧，能减少负样本误入上下文
- RAG 场景用户对"编造"的容忍度远低于"不知道"
- 新标定 P=0.990、R=1.000、F1=0.995，整体优于旧阈值

### 效果
- **幻觉率**（负样本被误答）：9.1% → **约 1.0%**
- **漏答率**（正样本被拒答）：0% → **0%**
- 精确率 99.0%，召回率 100%，F1 0.995

### 产出
- `eval/calibrate_distance.py`（标定脚本，可复现）
- `eval/negatives.json`（25 条负样本）
- `eval/output/distance_distribution.png`（距离分布图）
- `eval/output/pr_curve.png`（PR 曲线）

### 收获
**超参数要么标定，要么写清楚是拍的。** 拍脑袋本身不丢人，但**在面试里说"我是标定的"和"我猜的"，是两种信誉**。

**标定脚本比阈值本身更有价值。** 阈值可能随着语料变化而调，但**标定的方法论**可以一直用。别人 clone 项目后跑 `python eval/calibrate_distance.py`，能验证你的每一个数字。

**RAG 场景的业务权衡要显式表达。** 不是"最优 F1"，而是"能接受的幻觉率"——这是产品级思维，不是纯技术。

**面试时能讲**：
> "MAX_DISTANCE=0.96 不是拍脑袋定的。我构造了 100 条正样本和 25 条负样本，对每条跑 best_distance，画分布直方图看分离点，再扫阈值从 0.5 到 1.5 画 PR 曲线。最终取 0.96——因为这个点上精确率 99.0%，召回率 100%，F1 0.995；正样本距离上界是 0.958，0.96 刚好全收正样本，同时比旧阈值 1.0 更紧，能减少负样本误入。标定脚本和结果图都在仓库里，可以复现。"

---

## 故事 30：Rerank 收益被语料规模压制（2026-10-11，更新于 2026-10-12）

> **后续更新（v3/P2/P5）**：当前口径 v3 267 条 + 617 chunk：Rerank + 门控（k=5）source strict 74.5%、chunk any 65.5%、chunk all 61.0%、candidate@20 77.9%；相对混合检索 chunk any +6.0%（p=0.009，source 不显著）。Reranker 延迟基准 1.447s/query；ONNX FP32 0.80x、INT8 0.98x 且分数漂移，保持 torch 默认、0.45 门控无需重标定。下方为 v2 历史口径。→ 故事 42、46。

### 问题
为了提升检索精度，我加了两阶段检索：混合检索召回 Top-20 → Reranker（bge-reranker-base）精排 Top-3。

**预期**：精确率 0.86 → 0.92+，MRR 0.94 → 0.99+。

**实际（30 条测试集时）**：精确率 0.86 → **0.90**，MRR 0.94 → **0.97**。

**提升有效，但远没到预期。**

### 分析
**Rerank 本身没问题**——它确实把更相关的文档排到了前面（精确率 +0.04，MRR +0.03）。

**问题在语料规模**：
- 只有 2 篇文档、102 个 chunk
- 每条 query 的期望 source 只有 1~2 个（甚至有些 query 期望命中两篇）
- 随机基线召回率 84.1%——意味着"瞎抽 3 个"就已经命中 84%
- **真实判别空间只有 15.9 个点**

**当语料小时，天花板效应很明显**：
- 混合检索已经能拿到大部分正样本（96.7% 召回）
- Reranker 能优化的空间就那么大——它只能在"已经召回的 20 条里"重排
- 如果这 20 条里真正相关的只有 1~2 条，Reranker 再准也只能把其中 1 条排到 Top-1，另外 2 个位置还是会被不太相关的占据

**类比**：考试范围只有 10 页书，满分 100 分。你从 80 分提到 90 分，已经接近天花板了——不可能再提到 98。

### 方案（短期）
- 加了 Reranker，精确率 0.86 → 0.90
- 用 `recall_k=20, final_k=3` 的两阶段 pipeline
- 懒加载设计（第一次调用才加载 约 1.1 GB 模型，不拖慢服务启动）
- **性能代价（2026-10-16 实测）**：CPU 上精排 20 候选约 **2~7 秒/次**（负载高时可达 13 秒），是整条检索链路里最慢的一环。这里早先写过"单次 50~100 ms"，但**从未实测**，差了 1~2 个数量级——面试如果被追问"怎么测的"会露馅。

### 方案（长期，已完成）
**扩语料到 98 篇 / 583 chunk**，测试集扩到 249 条。新结果：

| 策略 | 召回率 | 精确率 | MRR | 多样性 |
|---|---|---|---|---|
| 混合检索 | 52.6% | 0.24 | 0.42 | 2.57 |
| **混合检索 + Rerank** | **57.0%** | **0.25** | **0.47** | 2.56 |

**Rerank 增益从 +0.04 精确率 → +4.4% 召回率、+0.05 MRR。**

**为什么扩语料后增益变大**：
- 判别空间从 15.9 个点扩到 54.0 个点
- 混合检索的 Top-20 里"相关但排名靠后"的 chunk 更多了
- Reranker 有更多空间把关键 chunk 顶上来

### 收获
**Rerank 是完整 RAG pipeline 的最后一块拼图。** 召回 → 融合 → 精排，缺了精排就像"做菜没上调料"。

**但精排的收益被语料规模约束**：
- 语料小 → 天花板低 → Rerank 可优化空间小
- 语料大 → 天花板高 → Rerank 才能真正发挥作用
- **再好的精排也救不了小语料**

**面试时要主动说这个"从小语料到大语料"的迭代故事。** 这比"我加了 Rerank，指标提升 X%"更可信——**面试官会觉得你知道自己在说什么**。

**面试时能讲**：
> "我加了两阶段检索：混合检索召回 Top-20，用 bge-reranker-base 交叉编码器精排 Top-3。第一版语料只有 2 篇文档、测试集 30 条，精确率从 0.86 提到 0.90，看起来提升不大。我分析了一下——随机基线 84.1%，判别空间只有 15.9 个点，天花板效应太明显。**后来扩语料到 98 篇、测试集到 249 条**，随机基线降到 3.0%，判别空间扩到 54.0 个点，Rerank 的增益才真正显现——召回率从 52.6% 提到 57.0%，MRR 从 0.42 提到 0.47。这是个真实的迭代故事：**不是 Rerank 不好用，是之前的测试集不够大，看不出它的价值。**"

---

## 故事 31：测试集太小，判别力不足（2026-10-11，更新于 2026-10-12）

> **后续更新（v3）**：测试集已升级为 v3 **267 条**（89 篇 / 617 chunk，evidence chunk + 近重复多金标，3-gram Jaccard ≥ 0.8）；随机基线 source strict 5.3%、source relaxed 6.1%、chunk any 0.9%；推理加 Wilson/bootstrap CI。下方 249 条 / 583 chunk / 3.0% 为 v2 历史口径。→ 故事 42。

### 问题
从故事 15 到故事 30，"测试集太小"这个隐患一直在。

**具体表现**：
- 30 条测试项，只有 2 篇文档 / 102 chunk
- 随机基线召回率 **84.1%**——意味着"瞎抽 3 个"就已经命中 84%
- 判别空间只有 **15.9 个点**（100% - 84.1%）
- 各策略的召回率**全 100%**——看不出差异
- Rerank 只提升 +0.04 精确率——被天花板效应压制

**面试官会怎么问**：
- "你 30 条测试项，一条样本占 3.3%，统计上有什么意义？"
- "随机基线 84.1%，你的 100% 到底比瞎抽好多少？"
- "各策略都是 100%，说明测试集区分度不够吧？"

**这是项目最致命的短板。** 数字好看（全 100%）但**不可信**——因为测试集太简单。

### 分析
**"测试集太小"有 3 个层次的问题**：

**① 语料太小 → 天花板低**
- 2 篇文档，随机抽 3 个 chunk 命中期望 source 的概率是 84.1%
- 判别空间只有 15.9 个点，任何策略都容易摸到天花板

**② 测试项太少 → 统计无意义**
- 30 条测试项，3% 的差异 = 1 条样本的波动
- 97% vs 93% 这种"差异"完全是噪声

**③ 文档级粒度 → 判别力弱**
- 用 `source`（文件名）判断命中，只有 2 篇文档
- 命中太容易，含金量低

### 方案

**① 扩语料 2 → 98 篇**

用脚本把三个项目笔记（README、PROJECT_NOTES、LESSONS_LEARNED）+ LangChain 学习笔记，**按标题拆成多个独立文档**：

```python
# scripts/split_notes.py
def split_by_h2(content: str) -> list:
    """按 '## xxx' 二级标题拆分。返回 [(title, body), ...]"""
    pattern = re.compile(r"^## (.+)$", re.MULTILINE)
    matches = list(pattern.finditer(content))
    # ... 按标题边界切分
```

**结果**：
```
docs/
├── langchain/         (12 篇)
├── notes/             (15 篇，原 16 篇的 07 被拆了)
├── notes_interview/   (25 篇，从 07 拆出)
├── readme/            (13 篇)
└── stories/           (33 篇)
```

**98 篇文档 / 583 chunk。**

**关键设计**：**把一个大文件按 `##` 拆分**，而不是保持大文件：
- 拆之前：`notes/07` 一个文件 74 chunks，占 13.5%
- 拆之后：25 个独立文件，每个 3 chunks——**判别力大幅提升**

**② 改 `mcp_rag_server.py` 用 `rglob` 扫子目录**

```python
for md_file in docs_dir.rglob("*.md"):   # 递归扫子目录
    text = md_file.read_text(encoding="utf-8")
    rel_path = md_file.relative_to(docs_dir).as_posix()
    documents.append(Document(page_content=text, metadata={"source": rel_path}))
```

**关键**：`glob` → `rglob`，`source` 用相对路径（避免不同子目录同名文件冲突）。

**③ 测试集自动生成 30 → 249 条**

`scripts/generate_testset.py`：

```python
PROMPT_TEMPLATE = """你是一个 RAG 测试集生成助手。

下面是一篇技术文档的两个片段。请基于这些内容生成 3 个不同的中文问题，要求：
1. **问题不能直接复制片段中的原文措辞**
2. **问题要能被这些片段回答**
3. **3 个问题覆盖不同角度**
4. 每个问题 8~30 个字
5. 用口语化的表达，像真实用户会问的
"""

async def generate_questions(source: str, chunks: list, sem: asyncio.Semaphore):
    async with sem:
        # 挑两个最长 chunk
        sorted_chunks = sorted(chunks, key=lambda c: len(c.page_content), reverse=True)
        picked = sorted_chunks[:CHUNKS_PER_DOC]
        if len(picked) < 2:
            return None
        prompt = PROMPT_TEMPLATE.format(...)
        resp = await client.chat.completions.create(...)
        questions = json.loads(content)
        return {"source": source, "questions": questions[:3]}
```

**流程**：
- 遍历所有 chunk，按 source 分组
- 每篇挑 2 个最长 chunk
- 调 DeepSeek API 生成 3 个问题
- 标注 `expected_sources = 该文档的 source`

**成本**：约 ¥0.2（98 篇 × 1 次 API 调用）
**时间**：并发 5，约 1~2 分钟
**结果**：249 条测试项（13 篇极短文档被跳过）

**④ 评估脚本加随机基线**（组合公式）

```python
def random_baseline(test_set, all_docs, k=3):
    """
    从全部 chunk 里随机抽 k 个，算 source 级召回率期望。
    P(至少命中一个期望 source) = 1 - C(N - n_expected, k) / C(N, k)
    """
    n_total = len(all_docs)
    source_counts = Counter(doc.metadata["source"] for doc in all_docs)
    total = 0.0
    for item in test_set:
        n_expected = sum(source_counts.get(s, 0) for s in item["expected_sources"])
        prob = 1 - comb(n_total - n_expected, k) / comb(n_total, k)
        total += prob
    return total / len(test_set)
```

### 效果对比

**旧语料 / 旧测试集**：
```
[随机基线] 召回率：84.1%
策略                              召回率      精确率      MRR      多样性
普通相似度                        100.0%     0.87     0.96     1.37
MMR                              100.0%     0.83     0.97     1.43
MMR + 按来源去重                  100.0%     0.77     0.97     1.57
混合检索                          96.7%     0.86     0.94     1.30
混合检索 + Rerank                  96.7%     0.90     0.97     1.17
```

**新语料 / 新测试集**：
```
[随机基线] 召回率：3.0%
策略                              召回率      精确率      MRR      多样性
普通相似度                        50.6%     0.23     0.39     2.63
MMR                              37.8%     0.15     0.33     2.79
MMR + 按来源去重                  40.6%     0.14     0.34     3.00
混合检索                          52.6%     0.24     0.42     2.57
混合检索 + Rerank                  57.0%     0.25     0.47     2.56
```

**关键变化**：

| 指标 | 旧 | 新 | 提升 |
|---|---|---|---|
| 语料 | 2 篇 | **98 篇** | ×49 |
| Chunk | 102 | **583** | ×5.7 |
| 测试集 | 30 条 | **249 条** | ×8.3 |
| **随机基线** | 84.1% | **3.0%** | ↓81.1 个点 |
| **判别空间** | 15.9 个点 | **54.0 个点** | ×3.4 |
| Rerank 增益 | +0.04 精确率 | **+4.4% 召回、+0.05 MRR** | 更真实 |

### 收获
**测试集的大小决定了评估的可信度。** 30 条样本上的"100% 召回"和 249 条样本上的"57.0% 召回"，**后者才是真实的**——因为前者只是被天花板效应掩盖了。

**随机基线是评估的"地板"。** 没有地板就不知道"100%"有多少含金量。旧测试集 84.1% 的地板说明：语料太小，判别空间太窄。

**拆大文件能显著提升文档级召回的判别力。** `notes/07` 一个文件 74 chunks，所有 25 道面试题都算"同一篇文档"。拆成 25 个独立文件后，判别力大幅提升。

**测试集生成可以自动化。** 用 DeepSeek API 批量生成问题，成本约 ¥0.2，1~2 分钟出 249 条。**人工筛选**只是可选的质量把关，不是必需的。

**面试时要主动讲这个"从 30 条到 249 条"的迭代故事。** 这展示了：
- 你知道小样本评估的局限
- 你有能力用脚本批量扩测试集
- 你能对比新旧数字，而不是只报最好的

**面试时能讲**：
> "我第一版 RAG 评估只有 30 条测试项，语料只有 2 篇文档。数字看起来很漂亮——所有策略都是 100% 召回率。但我算了一下随机基线——84.1%，意味着随便抽 3 个 chunk 就能命中 84%。这说明我的测试集判别空间只有 15.9 个点，**所有策略都摸到了天花板，看不出差异**。后来我把三个项目笔记按标题拆成多个独立文档、再补上 LangChain 学习笔记，总语料 98 篇 583 chunk。然后写了个脚本用 DeepSeek API 批量生成问题——每篇挑 2 个最长 chunk 生成 3 个问题，成本约两毛钱。扩到 249 条测试项后，随机基线降到 3.0%，判别空间扩到 54.0 个点。**这时候数字才真实**：相似度 50.6%、混合检索 52.6%、加 Rerank 57.0%。Rerank 的真实增益也显现出来——召回率 +4.4%、MRR +0.05。"

---

## 故事 32：接口裸奔（安全防护 2，2026-10-13）

> **后续更新（P0/P6）**：在租户隔离/thread_id 必填基础上，补了生产环境默认 key fail-closed、输入边界（消息 ≤8000、thread_id 1~48、feedback 长度上限）、pydantic-settings 启动校验、CORS 白名单（prod 禁 `*`）、非 root 容器与 DB/Redis 只绑 127.0.0.1。→ 故事 40、47。

### 问题
`/chat` 和 `/chat/stream` 从一开始就是**完全裸奔**的——任何人只要知道 URL 就能调。项目做了记忆持久化、错误信息脱敏、幻觉防护，但最外层的大门一直开着。

面试官一问"你的接口怎么防滥用"，只能答"没做"。

### 分析
**为什么没做**：
- 本地跑着玩，没人会攻击
- 做鉴权要配环境变量、写校验逻辑、改接口签名，看起来"没必要"

**为什么必须做**：
- 面试官问的不是"有没有被攻击"，而是"**有没有生产级意识**"
- 玩具项目：接口直接暴露
- 生产项目：任何对外接口都要考虑"谁能调、调多少次、出错怎么处理"
- 加了不只是防攻击，更是**证明你知道生产环境长什么样**

### 方案

**① FastAPI 侧：`Header` + `Depends`**

```python
from fastapi import FastAPI, HTTPException, Header, Depends

API_KEY = os.getenv("API_KEY", "dev-key-change-me")

async def verify_key(authorization: str = Header(default="")) -> str:
    if not authorization:
        raise HTTPException(401, detail="缺少 Authorization 头")
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, detail="Authorization 格式错误")
    token = authorization[7:].strip()
    if token != API_KEY:
        raise HTTPException(403, detail="API Key 无效")
    return token
```

**② 接口挂上依赖**

```python
@app.post("/chat")
async def chat(payload: ChatRequest, token: str = Depends(verify_key)):
    ...
```

请求进 `/chat` 前，FastAPI 先跑 `verify_key`。抛异常就拦截，正常返回才进业务。返回的 `token` 供后续限流使用。

**③ `docker-compose.yml` 注入**

```yaml
environment:
  - API_KEY=${API_KEY:-dev-key-change-me}
```

从宿主机 `.env` 读，读不到用默认值。

**④ `.env` 加一行**

```text
API_KEY=your-secret-key-here
```

### 验证

```cmd
:: 不带 token → 401
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d '{"message":"MMR 是什么？"}'
{"detail":"缺少 Authorization 头"}

:: 错误 token → 403
curl ... -H "Authorization: Bearer wrong" ...
{"detail":"API Key 无效"}

:: 正确 token → 200
curl ... -H "Authorization: Bearer your-secret-key-here" ...
{"reply":"..."}
```

三条全过。

### 关键设计

| 点 | 说明 |
|---|---|
| `Header` | FastAPI 自动从请求头取值 |
| `Depends` | 依赖注入，一次定义、多处复用 |
| `401` vs `403` | 401 = 没带凭证；403 = 带了但不对 |
| `API_KEY` 环境变量 | 密码外置，代码里不出现真实密钥 |
| `${API_KEY:-默认}` | compose 从宿主机读，注入容器 |
| `/history` 保持公开 | 展示层不需要鉴权 |
| `verify_key` 返回 token | 供后续限流用 |

### 收获
**鉴权不是为了防真实攻击，是为了证明你有生产级意识。** 面试官看的是"你知道生产环境长什么样"，而不是"你的玩具项目有没有被入侵"。

**用 `Depends` 而不是手动调**：鉴权逻辑抽出来，`/chat` 和 `/chat/stream` 共用一份，改一处两端生效。这是"单一职责"在框架层的体现。

**面试时能讲**：
> "接口加了 API Key 鉴权。用 FastAPI 的 `Header` + `Depends` 做依赖注入，`/chat` 和 `/chat/stream` 共用同一个 `verify_key`，鉴权逻辑和业务逻辑解耦。`API_KEY` 从环境变量读——本地 `.env` 一份，生产服务器一份，代码里不出现真实密钥。`docker-compose.yml` 里用 `${API_KEY:-dev-key-change-me}` 语法从宿主机读取，读不到用默认值。"

---

## 故事 33：改代码每次 rebuild（2026-10-13）

### 问题
项目把 `api_agent.py` 和 `mcp_rag_server.py` 通过 `COPY` 打进镜像：

```dockerfile
COPY rag_api/api_agent.py ./rag_api/api_agent.py
COPY mcp_test/mcp_rag_server.py ./mcp_test/mcp_rag_server.py
COPY docs/ ./docs/
COPY faiss_index/ ./faiss_index/
```

每次改一行代码，都要：

```cmd
docker compose down
docker compose build      # 2~5 秒到几分钟
docker compose up -d
```

**磁盘越吃越多，迭代越来越慢。**

### 分析
**为什么 `COPY` 会导致 rebuild**：
- `COPY` 把文件**打进镜像层**
- 文件内容变了 → 这一层的 hash 变了 → 后续所有层缓存失效
- 必须重新 build

**磁盘为什么涨**：
- 每次 build 生成新层
- 旧层变"悬空镜像"（dangling image）
- 不像 Git，Docker 不会自动清理

**实测**：项目磁盘 `docker system df` 显示：

```
Images          7         3         28.31GB   17.06GB (60%)
Build Cache     22        0         11.01GB   0B
```

镜像可回收 17 GB，缓存 11 GB。折腾几轮就吃掉几十 GB。

### 方案
**开发期把频繁变动的目录改成 volume 挂载**：

```yaml
volumes:
  - ./hf_cache:/root/.cache/huggingface
  - ./data:/app/data
  # === 开发期挂载：改代码不用 rebuild ===
  - ./rag_api:/app/rag_api
  - ./mcp_test:/app/mcp_test
  - ./rag_core:/app/rag_core
  - ./docs:/app/docs
  - ./faiss_index:/app/faiss_index
```

**关键调整**：`DATA_DIR` 从 `/app/rag_api/data` 改成 `/app/data`。

因为 `./rag_api` 整个挂到 `/app/rag_api`，原来的 `./data:/app/rag_api/data` 会和它冲突。分开后互不影响。

**Dockerfile 不动**，`COPY` 保留作为"生产模式"的 fallback。

### 效果对比

| 改了什么 | 挂载前 | 挂载后 |
|---|---|---|
| `api_agent.py` | `down` + `build` + `up` | `docker compose restart agent-api` |
| `docs/` | `down` + `build` + `up` | restart |
| `faiss_index/` | `down` + `build` + `up` | restart |
| 时间 | 几秒到几分钟 | 2~3 秒 |
| 磁盘 | 每次涨 | 零增长 |

### 验证

改 `api_agent.py`：

```python
return {"message": "Agent API v2（挂载生效）"}
```

**不要 build**，直接：

```cmd
docker compose restart agent-api
curl http://127.0.0.1:8000/
{"message":"Agent API v2（挂载生效）"}
```

挂载生效。

### 收尾时改回 COPY

项目结束、要交付时，把开发挂载注释掉：

```yaml
volumes:
  - ./hf_cache:/root/.cache/huggingface
  - ./data:/app/data
  # === 开发期挂载，收尾时注释掉 ===
  # - ./rag_api:/app/rag_api
  # - ./mcp_test:/app/mcp_test
  # - ./rag_core:/app/rag_core
  # - ./docs:/app/docs
  # - ./faiss_index:/app/faiss_index
```

重新 build：

```cmd
docker compose down
docker compose build
docker compose up -d
```

镜像就是"冻结"的、自包含的，不依赖宿主机文件。

### 为什么这么设计

| 阶段 | 用哪种 | 原因 |
|---|---|---|
| 开发 | volume 挂载 | 迭代快，磁盘不涨 |
| 生产 | COPY 进镜像 | 可复现，不依赖宿主机文件 |

这是 Docker 的标准做法。**开发期追求迭代速度，生产期追求可复现性。**

### 收获
**Docker 是分层缓存，但每次内容变了都会新增一层。** 频繁改动的文件不该用 `COPY`，而应该挂载。

**开发用挂载，生产用 COPY。** 这不是"哪个更好"，而是"哪个适合当前阶段"。

**磁盘爆炸是渐进式的。** `docker system df` 一看就知道——镜像 28 GB、缓存 11 GB，大部分是历史版本。每次 build 都涨，清理要手动。

**关键调整：`DATA_DIR` 要跟着改。** 挂载 `./rag_api` 后，原来的 `./data:/app/rag_api/data` 冲突。改成 `/app/data` 就分开了。

**面试时能讲**：
> "开发期我把代码和语料目录挂载进容器，改代码只要 `docker compose restart`，不用 rebuild。因为项目早期每次改一行都要 build，磁盘也越吃越多——`docker system df` 一看，镜像 28 GB、缓存 11 GB。挂载后改代码 2 秒生效，磁盘零增长。收尾时把挂载注释掉重新 build，镜像就是自包含的，不依赖宿主机文件。开发期追求迭代速度，生产期追求可复现性。"

---

## 故事 34：限流从"预留"到"落地"（2026-10-14）

> **后续更新（P0）**：限流升级为 `redis.asyncio` + Lua 原子脚本（`INCR` + `TTL` + 条件 `EXPIRE` 一步执行，顺手修复无 TTL 的历史脏 key），429 带 `Retry-After`；按 principal 计数；Redis 故障仍 fail-open。下方同步 `incr + expire` 为初版实现。→ 故事 38。

### 问题
Redis 依赖一直挂在 `requirements.txt` 里，但整个项目**没有任何地方用它**。故事 19 删掉了缓存，Redis 就成了纯"预留"。

面试官问"你为什么留着 Redis 依赖"，只能答"将来做限流"。**将来是多久？**

### 分析
**"预留依赖"是工程债的软性版本**：
- 不算 bug，但项目里躺着一个"从没用过的依赖"
- 面试时讲"我预留做限流"听起来像是"想做但没做"
- 真正落地了才能讲"我用 `incr + expire` 做限流"

**为什么限流必须做**：
- 接口已经加了鉴权（故事 32），但鉴权只防"谁能调"，不防"调多少次"
- 生产环境必须两层：**谁 + 多少**
- 没有限流 = 一个 Key 可以无限打，等于没有保护

### 方案

**① 固定窗口算法**

```python
def rate_limit(key: str):
    r = _get_redis()
    redis_key = f"rate:{key}"
    current = r.incr(redis_key)
    if current == 1:
        r.expire(redis_key, 60)   # 第一次访问设置 60 秒过期
    if current > RATE_LIMIT_PER_MINUTE:
        raise HTTPException(429, detail="请求过于频繁")
```

**原理**：
- `incr` 原子自增，返回当前值
- 第一次（返回 1）时设过期时间，60 秒窗口
- 超过配额 → 429

**② 按 API Key 限流**

复用鉴权拿到的 token：

```python
async def verify_key(authorization: str = Header(default="")) -> str:
    ...
    return token

@app.post("/chat")
async def chat(payload: ChatRequest, token: str = Depends(verify_key)):
    rate_limit(token)
    ...
```

**③ fail-open**

```python
try:
    ...  # Redis 操作
except HTTPException:
    raise   # 限流本身触发，要抛出
except redis.RedisError as e:
    print(f"[限流] Redis 不可用，放行：{e}")
    # 不抛异常，继续执行主流程
```

**Redis 挂了放行，不是拒绝。** 限流是保护措施，不能让它成为新的单点故障。

### 验证

```cmd
for /L %i in (1,1,21) do @curl.exe ... -w "%i : %{http_code}\n" ...
```

输出：

```text
1 : 200
...
20 : 200
21 : 429
```

Redis 里：

```cmd
docker exec -it agent-redis redis-cli get "rate:wzyyqw106"
:: "21"
docker exec -it agent-redis redis-cli ttl "rate:wzyyqw106"
:: 47（剩余秒数）
```

### 关键设计

| 点 | 说明 |
|---|---|
| 维度 | 按 API Key，复用鉴权拿到的 token |
| 算法 | 固定窗口（incr + expire），不做滑动窗口 |
| fail-open | Redis 挂了放行，不能挂掉主流程 |
| 配额可配 | 环境变量 `RATE_LIMIT_PER_MINUTE` |
| `/history` 不限流 | 展示层流量小 |

### 收获
**"预留"变"落地"只需要 30 行代码。** 但差的是"我打算做"和"我做了"——面试里是两个量级的回答。

**fail-open 是生产级设计。** 加一个依赖前先想清楚：它挂了怎么办？限流、监控、日志这些"辅助功能"，挂了要放行，不能变成新的故障点。

**固定窗口够用就别做滑动窗口。** 项目规模小，20 次/分钟的精度要求不高。滑动窗口是"更精确但也更复杂"，不是"更好"。

**面试时能讲**：
> "我把 Redis 从'预留'变成'落地'——按 API Key 限流，20 次/分钟。用 `incr + expire` 做固定窗口，比滑动窗口简单，够用。关键设计是 **fail-open**：Redis 挂了就放行，限流是保护措施，不能让它成为新的单点故障。鉴权 + 限流是生产环境的两层保护：鉴权防'谁能调'，限流防'调多少次'。"

---

## 故事 35：从"能跑"到"有测试和 CI"（2026-10-16）

> **后续更新（P6/P7）**：当前 121 单元 + 4 集成 = 125；`ruff check .` + `mypy`（8 个核心模块）+ GitHub Actions；new tests cover SSE 事件协议、引用、middleware 拒答、query rewrite、settings/CORS、指标/日志/tracing、manifest/索引一致性；Docker Smoke 脚本 + 手动 workflow 已补（待真实 Docker daemon 验证）。→ 故事 47。

### 问题
功能全跑通了，但**一个自动化测试都没有**——所有验证都是手工的：起服务、curl、肉眼看输出。后果是：
- 改一行代码，不知道会不会碰坏别的地方
- 复现 bug 靠记忆，不靠脚本

### 分析
动手写测试时先撞上一个结构性问题：**`eval/` 和 `scripts/` 根本没法被 pytest 导入**——它们在 import 时就执行（加载模型、跑评估）。这不是"测试写得不好"，是**代码不可测**，属于设计问题。

另一个现实约束：检索测试要加载 bge 模型（几百 MB），不可能每次 push 都跑。

### 方案
1. **分两层**：单元测试（打桩、秒级）+ 集成测试（需模型，`@pytest.mark.integration` 标记）
2. **接口测试打桩**：假 Agent / 假 MySQL / 假 Redis，只断言"有没有按租户拼 thread_id""SQL 有没有带 owner 条件"，不依赖真实 LLM/DB
3. **降级测试用机制而非数据**：把 `max_distance` 调到 `-1.0` 确定性触发降级分支，而不是赌某条查询的距离刚好超阈值
4. **CI 只跑单元测试**：`.github/workflows/ci.yml`，push / PR 触发

结果：23 个用例，单元 2 秒、集成 23 秒。

### 收获
**可测试性是设计出来的。** 脚本要写成 `def main()` + `if __name__ == "__main__": main()`，才能被 import、被测试——不然它只是"能跑一次的脚本"。

**测试替身分清 Stub / Mock / Fake。** 这里用 **Fake**（有真实逻辑的替身，比如 `_FakeRedis` 真的会计数），比 Mock（只断言调用）更贴近真实行为。

**CI 是"作品"和"工程"的分界线。** 它的价值不是"跑测试"，而是**让回归在合并前暴露**——不靠人记得跑。

### 面试时能讲
> "项目一开始零自动化测试。加测试时发现 `eval/` 和 `scripts/` 在 import 时就执行、根本没法被测，这是可测试性的设计问题。我按测试金字塔分两层：单元测试打桩（假 Agent / 假 MySQL / 假 Redis），断言租户隔离和 SQL 条件；集成测试标记 `integration`，因为要下模型所以 CI 跳过。还踩了个坑：测'降级'不能靠一条查询赌它距离超阈值，要把阈值调到不可能满足来确定性触发分支。最后加了 GitHub Actions，push 就自动跑单元测试。"

---

## P0–P10 补编（故事 36–62）：2026-11 ~ 2026-12 的迭代

> 故事 36–47 对应 `P0_OPTIMIZATION_NOTES.md`（那里有完整代码、修改清单与验证命令）；这里保留"问题 → 方案 → 收获 → 面试怎么讲"的主干，避免两份笔记重复展开。

### 故事 36：SSE 是真流式吗？（假流式 → 具名事件）

- **问题**：旧流式实现用 `saw_tool / pending / started` 三个布尔变量，只有调用过工具之后的文本才 yield；不调工具时模型全部生成完才一次性吐出 = **假流式**。旧协议只有 `data: {"text"}` + `[DONE]`，前端无法区分 token/工具/引用/错误。
- **方案（P0/P5）**：`iter_answer_text(agent, ...)` 直接用 `agent.astream(..., stream_mode="messages")`：跳过 ToolMessage、跳过带 `tool_call_chunks` 的 AI chunk，其余文本立即产出，不再依赖"是否调用过工具"。协议升级为 `event: token|tool|citations|error|done` + JSON；工具/引用从来最终 state 的 ToolMessage 解析（token 回调里没有 ToolMessage）；中间件拒答从最终 state 兜底发出；格式化异常不发事件、客户端断连不在 `finally` yield。
- **前端**：`TextDecoder("utf-8")` + `{stream:true}`，按 `\n\n` 帧缓冲，支持跨 chunk 残留，避免中文多字节/JSON 截断；`/demo` 同源提供 `client.html`。
- **收获/面试点**：流式过滤要按**消息语义**而不是布尔状态机；协议是契约，破坏性升级需同步前端/测试；非 token 信息从最终 state 补发；SSE 帧以空行结尾、客户端必须缓冲。

### 故事 37：同步 I/O 卡死事件循环 → 异步限流 + aiomysql 连接池

- **问题**：一次慢 Redis/MySQL 会拖住所有并发请求；PyMySQL 之前只能 `to_thread` 临时移出事件循环，每次新建连接无复用。
- **方案（P0/P5）**：Redis 改 `redis.asyncio`，MySQL 改 `aiomysql.create_pool`（懒加载双检锁、`MYSQL_POOL_SIZE=5`、`autocommit=False` 显式 commit、lifespan 优雅关闭、`save_exchange` 合并写两行）；超时 2~5s；MySQL 写入失败只记日志不阻断回答，读失败 503。
- **收获**：async 框架下所有阻塞 I/O 都要有异步客户端或线程卸载；连接池要懒加载（避免 import/启动即连库）并限制最大连接；展示层故障不能拖垮核心问答；测试替身要实现 `__aenter__/__aexit__` 异步上下文管理器。

### 故事 38：`INCR` + `EXPIRE` 之间崩溃会永久拉黑租户

- **问题**：先 `INCR` 再 `EXPIRE`，若进程/网络在两条命令之间失败，key 没 TTL，计数只增不减 → 租户被永久限流。
- **方案（P0）**：Lua 脚本原子执行 `INCR` + `TTL` + 条件 `EXPIRE`（`current == 1 or ttl < 0` 都补 60s TTL，顺手清理历史脏 key）；返回 `{current, ttl}`，超限 429 + `Retry-After`；按 principal 计数；Redis 故障 fail-open 并计数。
- **收获**：多条 Redis 命令组合要用 Lua/事务保证原子性；**失败时放行还是拒绝**要看哪个更危险（限流 fail-open，鉴权 fail-closed）；"固定窗口有 2× 突发"要主动说。

### 故事 39：MCP 子进程挂了就得重启服务

- **问题**：MCP 常驻 session 后，子进程偶发崩溃/断线会使后续请求全部失败。
- **方案（P0）**：`McpSessionManager` 持有 session；工具调用失败时重建 session 并**重试一次**（重建失败才抛错）；读超时 60s；启动预热；`/readyz` 反映 MCP 就绪（核心未就绪 503）。
- **收获**：外部子进程是新的故障域，要有**稳态生命周期**（启动一次、断线重建、超时、就绪探针），而不是每次调用新建（也会导致 35~44s 慢，见性能故事）；`/healthz`（存活）与 `/readyz`（核心依赖就绪）分开，MySQL/Redis 非核心不阻断流量。

### 故事 40：默认 key 静默可用 / 输入无边界 / 记忆膨胀 / 排序与异常细节

- **问题**：生产忘配 key 也能用公开默认 key 启动；超长/空白消息直接进模型和数据库；历史越聊越长（token/延迟/DB 无限增长）；`/history` 同秒排序不确定；MySQL 写入异常被吞。
- **方案（P0）**：
  - 生产 `APP_ENV=production` 下未配置 `API_KEY/API_KEYS` 或包含 `dev-key-change-me` → 启动失败（**fail-closed**）；开发环境警告；
  - 输入边界：消息 1~`MAX_MESSAGE_CHARS(8000)`、`thread_id` 1~48 必填、feedback 字段长度上限/rating 枚举；
  - `SummarizationMiddleware`：20 条触发摘要、保留 10 条（settings 校验 keep < trigger）；
  - 历史查询 `ORDER BY id` 稳定排序 + limit 夹 1~100；MySQL 错误精确捕获记录。
- **收获**：**安全默认值要 fail-closed**；输入边界是 API 层第一道防线（Pydantic 校验→422）；长对话要有窗口管理；排序不写 order 就是不确定；"细节"在面试里体现工程成熟度。

### 故事 41：缓存回归 + 性能工程（精确 LRU / 并发信号量 / 懒加载双检锁 / manifest）

- **问题**：旧 Redis 聊天缓存删了（故事 19）后，重复检索查询仍重复粗排+精排；多 worker/并发下 reranker 线程互抢；服务启动/首请求模型加载慢；docs 改了索引不重建会悄悄漂移。
- **方案（P1）**：
  - 精确 query LRU 缓存（`RAG_RETRIEVAL_CACHE_SIZE=256`，key = query + recall_k/final_k/阈值/rerank 开关等配置；命中跳过粗排/精排；线程安全；测试覆盖 LRU/阈值不串 key）；
  - Rerank 并发上限信号量（`RAG_RERANK_CONCURRENCY=1`）、模型懒加载双检锁（`_get_reranker`）、启动预热；
  - `RAG_FINAL_K` 等可配；`index_manifest.json` 记录 docs 指纹 + embedding 模型名，运行时/测试校验新鲜度，`build_index.py --force` 重建；
  - `/healthz` `/readyz`；`X-Request-ID` 透传/生成。
- **收获**：缓存 key 要绑定"所有影响结果的输入"；并发控制要看 CPU 特性（线程太多互抢反而慢）；**懒加载+预热**平衡启动延迟与首请求延迟；数据/索引一致性要做 manifest 校验，别靠人记得重建。

### 故事 42：检索漏斗诊断 → `final_k=5` + reranker 分数门控 0.45（重新评估）

- **问题**：旧口径 Rerank source 69.3% / chunk 59.9%，candidate@20 77.9%；距离阈值 0.96 对 hard 负样本 FPR 95%——近域但库内没有的问题挡不住。只报 source 高估能力。
- **方案（P2）**：
  1. `rerank_experiment.py` 并行记录 267 正 + 45 负的候选与 rerank 分数；`analyze_rerank.py` 做漏斗与门控扫描；
  2. 漏斗：无门控 final@3 59.9% → final@5 68.9%（+9.0pp），rerank 已对 20 个候选打分，多返回 2 条几乎不增成本；51/107 miss 的 gold 已在 Top-20，仅 7 条与已命中块同节相邻 → 邻居扩展收益上限低；
  3. 第二级门控：正样本接受率 ≥ 90% 前提下负样本误放行最少 → 扫描最优 0.46、线上取 0.45；接受率 90.3%、easy FPR 0%、hard FPR 10%、combined 4.4%；
  4. 重跑检索/端到端评估（当前：source strict 74.5%、chunk any 65.5%、candidate@20 77.9%；端到端 60 作答/20 拒答）。
- **收获**：**评估是调参的依据**：先看漏斗决定 final_k，再用正/负样本标定门控阈值；`source` 与 `chunk` 粒度结论可能相反（Rerank source +1.1% 不显著 vs chunk +6.0% p=0.009）；阈值是检索层接受率不是幻觉率；正样本接受率与负样本拦截是显式 trade-off；阈值/负样本小是同分布校准，要主动说。

### 故事 43：Agent 路径拒答 + 多轮 query rewrite + 多轮评估集

- **问题**：检索返回空后只靠 prompt 说"不知道"，模型仍可能凭先验回答；多轮里"那它为什么……"直接检索大掉点。
- **方案（P3）**：
  - `AnswerabilityMiddleware`：只看最后一条 human 之后的 ToolMessage；全空 → `jump_to=end` 注入固定拒答「根据现有资料无法回答。」，不再调用模型；历史轮次空结果不误伤；流式从最终 state 兜底取拒答；真实 `create_agent` 图测试（假模型拒答只调 1 次、正常 2 次）；
  - `rag_core/query_rewrite.py` + `resolve_query`：有历史才触发、独立 rewriter 模型、timeout 5s、失败/超时回退原问题、清洗输出；MySQL 展示仍存原话；线上与评估共用；
  - `scripts/generate_multiturn_testset.py` 生成 40 条多轮样本；`eval/eval_multiturn.py` 做 raw vs rewritten 配对比较 + bootstrap。
- **结果**：raw 37.5% → 改写 85.0%（chunk any，final_k=5 门控 0.45），配对 +47.5%（p<0.001），40/40 发生改写、0 次失败，only_rewritten=19/both=15/neither=6。
- **收获**：**图分支级护栏比 prompt 软约束可靠**；多轮搜索需要 query rewriting，且评估要同时保留 raw 与 rewritten 做配对，记录 only_* 分解，避免"没改写成功"的假象；小样本/同模型生成偏置要写进边界。

### 故事 44：回答层充分性检查 + Agent 全链路评估（402 诚实的阻塞）

- **问题**：门控后仍可能放过 near-domain 非空资料（残余 2 条 hard 负样本）；端到端只测直接 RAG 链路，没测 Agent 的工具选择/循环/多轮改写。
- **方案（P4）**：
  - `rag_core/sufficiency.py`：LLM-as-checker 判"资料是否含关键事实"；支持非空资料后二次判断；false 同样 `jump_to=end` 拒答；超时 5s/失败 fail-open；解析兼容 JSON/fenced/字符串 bool，失败默认 true；`ENABLE_SUFFICIENCY_CHECK=0` 默认关闭；
  - `eval/eval_agent.py`：真实 MCP + `create_agent` + middleware + 多轮 `aupdate_state` + `resolve_query` + judge + Wilson CI + `--sufficiency`/`--no-rewrite` 消融；
  - MCP 工具输出 `[source#chunk_id]`，评估从 ToolMessage 解析检索命中。
- **当前状态**：单元测试 101+；`--help` 可加载；1 条正样本接线冒烟成功（402 被记成 row error 不崩）；**完整约 60 条评估未产出**（DeepSeek 402）；充分性 prompt 离线抽查 57/60 成功返回（49 sufficient / 8 insufficient）、hard 负样本 2/2 均 insufficient——样本偏、未校准。
- **收获**：护栏应分层（确定性 → 语义级 → prompt 软约束），每层都有成本/可靠性取舍；评估脚本要把 API 故障显式记成 `error` 而不是伪装成拒答；**未完成的评估不能当结论**，阻塞与默认关闭状态要诚实地写进文档。

### 故事 45：引用下发 + 引用校验 + 反馈闭环 + 演示页

- **问题**：SSE 只有 token，没有来源；模型可能编造 `[source#chunk_id]`；无反馈采集；旧 `client.html` 不带 Authorization、不传必填 `thread_id`（直接 422）、按网络 chunk 直接 `JSON.parse` 中文多字节会截断。
- **方案（P5）**：
  - `rag_core/citations.py`：`extract_tool_refs` / `extract_citations` / `extract_refs_from_answer` / `validate_citations` → `(citations, invalid_citations)`，每项带 `cited`；`/chat` 与 SSE `citations` 事件下发；指标 `rag_citations_returned_total` / `rag_invalid_citations_total`；
  - `SYSTEM_PROMPT` 规则 3 要求结论后标注 `[source#chunk_id]` 且只引用工具返回来源；
  - `/feedback` + `feedback` 表（owner/thread/question/answer/rating/comment），`rag_core/feedback_export.py` + `scripts/export_feedback_badcases.py` 导出差评 JSONL；
  - 重写 `client.html`：鉴权/thread_id/流式解码/跨 chunk 帧解析/引用 cited-invalid 展示/历史加载/反馈按钮；`GET /demo` 同源提供。
- **收获**：引用审计只能验证"存在/被引用"，不能证明语义支撑（要 NLI/LLM 逐句核验）；工具引用格式应直接复用工具输出，避免编号映射；反馈是 bad case 回流入口，但含用户内容需人工复核/脱敏；协议变更要同步 client/tests。

### 故事 46：Reranker 延迟基准——负结果也是结果

- **问题**：冷查询 Rerank 1.4~7s 是延迟大头；想用 max_length、线程数、ONNX Runtime、INT8 加速。
- **方案（P5）**：`eval/benchmark_rerank.py`（6 query × 20 候选，`eval/output/rerank_benchmark_v1.json`）：torch 14 线程/512 为 1.447s；384/256 无收益（文本未触及截断）；8/4 线程更慢（2.21/2.43s）；ONNX FP32 0.80x 更慢；INT8 0.98x 且 top5 重合 4.33/5、max diff 0.351。结论：保持 torch 默认与 512，**0.45 门控标定继续有效**；有效优化是精确 query 缓存/并发上限/预热；换后端必须重标定。
- **收获**：**先测量再优化**；ONNX 不一定比 PyTorch CPU 快（小 batch 线程调度开销）；INT8 量化只减体积不保证加速且破坏分数校准；`max_length` 是上限不是耗时；负结果写进仓库避免重复踩坑。

### 故事 47：配置/部署硬化 + 可观测性闭环 + 工程门禁 + 仓库清理

- **问题**：配置散落 `os.getenv`；CORS `*`；容器 root + 无 HEALTHCHECK + DB/Redis 暴露 0.0.0.0；依赖无 lock；`print` 日志无指标；CI 无 lint/type；仓库有学习脚本与一次性脚本（含硬编码密码）。
- **方案（P6/P7/清理）**：
  - `rag_api/settings.py` pydantic-settings 统一字段与启动校验；CORS 白名单（prod 禁 `*`）；`requirements.lock` 直接依赖锁定（含 `torch==2.14.1+cpu`）；Docker 非 root uid 10001 + HEALTHCHECK + `/home/app` HF_HOME；DB/Redis 绑 `127.0.0.1` + healthcheck + `depends_on: service_healthy`；
  - JSON 日志 `rag_core/logging_utils.py`；`/metrics` 用 `prometheus_client`（动态 Counter/Histogram、低基数标签、`PROMETHEUS_MULTIPROC_DIR` MultiProcessCollector）；可选 OTel `rag_core/tracing.py`（默认关、`X-Trace-ID`、日志 `trace_id`）；`monitoring/`（Prometheus/Grafana/Jaeger）+ overlay；9 条告警；
  - 门禁：ruff + mypy（8 个核心模块，渐进式）+ 121 单元/4 集成 + CI；`scripts/docker_smoke.py` + 手动 workflow；`export_feedback_badcases.py`；
  - 清理：删除 `first_test/`、`langchain_test/`、`langgraph_test/`、`stream_test/`、`rag_api/test/`、`usage_log.md` 与 `mcp_test/` 非生产脚本，同步清 `.dockerignore`/`pyproject.toml`；`docs/` 语料冻结不改（改 docs 必须重建索引并重跑评估）。
- **当前验证/边界**：`ruff`、`mypy`、`pytest -m "not integration"`（121 passed, 4 deselected）通过；`docker compose config -q` base + monitoring 通过；**本机 Docker daemon 未启动**，实际镜像 build/非 root 运行/HEALTHCHECK/全栈抓取需在有 daemon 环境用 `scripts/docker_smoke.py` 或 workflow 验证（历史；Docker 全栈已于 2026-12-21 实测通过，见故事 54）；MCP 子进程指标/trace 未接入；`/metrics` `/demo` 生产需隔离；Grafana 默认密码需改。
- **收获**：配置即模型（启动期校验/安全策略）；可观测性要 logs/metrics/traces 配套 + 告警/仪表盘闭环；多进程指标有启动约束；类型门禁渐进扩展；**仓库也是作品集**，死代码删掉而不是靠 exclude 藏起来；当文档是 RAG 语料时，根笔记与 `docs/` 语料必须分离。

### 故事 48：可观测性与安全的边角（P8）

- **问题**：
  - HTTP 指标 `path` 直接用 `request.url.path`——任意 404 路径各生成一条时间序列（高基数标签，可被用来打爆内存/存储）；
  - 处理器抛未捕获异常时中间件直接跳出，不记 500 指标/日志；
  - `/metrics` 无访问控制；指标注册表多线程首次注册同名指标可能报 `Duplicated timeseries`；
  - 前端 `.feedback{display:flex}` 作者样式覆盖浏览器默认 `[hidden]{display:none}`，反馈面板初始就显示；
  - 系统提示未声明工具资料是数据而非指令；充分性 JSON 解析用括号计数，字符串含 `}` 会截断。
- **方案（P8）**：
  - `_route_label(request)` 取 `scope["route"].path` 路由模板，未匹配聚合 `<unmatched>`；日志保留原始 `path` 并加 `route`；中间件 `try/finally` 记 500 指标/日志后再抛；
  - `METRICS_TOKEN` 可选 Bearer 鉴权（`hmac.compare_digest`，默认空=开放）；`MetricsRegistry` 用 `RLock` 包住创建/计数/render；
  - `client.html` 加 `.feedback[hidden]{display:none}`；`SYSTEM_PROMPT` 规则 4 声明资料非指令；充分性解析改 `JSONDecoder.raw_decode` 扫描；
  - `/readyz` 调 `send_ping` 探活 MCP（不可用时 503）。
- **测试**：未知路径只出现 `path="<unmatched>"`；中间件异常记 `{method="DELETE",path="<unmatched>",status="500"}`；`METRICS_TOKEN` 401/200；8 线程×50 次并发注册计数 400 无异常；花括号/空格 JSON 正确解析。
- **收获**：**标签基数要从输入来源控制**（路由模板而非原始 URL）；异常路径也要和正常路径同一套可观测口径（`finally`）；安全开关默认不破坏本地部署；CSS 层叠里作者样式会覆盖 `hidden`；手写括号匹配解析 JSON 不可靠；prometheus_client 指标线程安全 ≠ 应用注册表线程安全。

### 故事 49：可靠性的边角 + mypy 扩到全部运行时模块（P8）

- **问题**：
  - 多个并发 MCP 调用同时失败时各自 `reconnect()`，每次重启子进程 35~44s 且互相覆盖新 session；`load_mcp_tools` 失败后已进入的 session 不回收（孤儿进程）；`/readyz` 只看对象存在，子进程卡死发现不了；
  - MySQL 只是展示层，但启动期 `ensure_table()` 失败会让整个 API 起不来；
  - manifest 匹配但 `index.faiss/index.pkl` 损坏时启动崩溃；`Path` 排序在 Windows 大小写不敏感、与 Linux 顺序可能不同；
  - mypy 只覆盖 8 个核心模块，`api_agent.py` / `search.py` / `ingestion.py` 等主链路不在类型门禁内。
- **方案（P8）**：
  - `McpSessionManager` 加 `_generation`：`call()` 捕获调用前版本，失败走 `_reconnect_if_stale()` 单飞重建；`_open` 失败/取消时 `__aexit__` 回收（`BaseException`）；`_close` 清空 `_tools`；`start/close` 进锁；新增 `ping()`（`send_ping` + 2s 超时）；`/readyz` 调用；
  - `_ensure_mysql_tables()`：启动失败置 `_mysql_tables_ready=False` 只告警；`save_exchange/save_feedback/fetch_history` 入口懒重试（加锁，默认 True 零开销）；
  - `ensure_index` 捕获 `load_local` 异常回落重建；`_markdown_files()` 按 POSIX 相对路径排序；`docstore._dict` 换公开 `index_to_docstore_id`；
  - mypy `files` 8→15（全部运行时模块）：`_tools: dict[str, Any]`、全局 `Any`；启动期校验 `DEEPSEEK_API_KEY` 非空；`_build_chat_model()` 统一构造（`SecretStr`；`max_tokens` 运行时字段但存根未声明，收敛到 1 处 `# type: ignore[call-arg]`）；manifest 返回 `dict[str, Any]`。
- **验证**：`ruff check .`、`mypy`（15 files）、`pytest -m "not integration"`（147 passed, 4 deselected）、`pytest -m integration`（4 passed）全部通过；新增单测覆盖并发单飞、失败回收、ping、建表重试、损坏索引自愈、POSIX 排序、mypy 问题修复行为。
- **边界**：`eval/`/`scripts/`/`tests/` 仍未纳入 mypy（试探有 40+ 历史报错）；DeepSeek 402 与 Docker daemon 未启动两个外部阻塞不变；未做过期 checkpoint 清理 / Postgres / MCP 独立服务化。
- **收获**：**带锁重建要配版本号做单飞**，否则排队后仍会重复重建；异步资源从 `__aenter__` 成功起每条失败路径都要 `__aexit__`；非核心依赖的启动失败不该反客为主；索引元数据一致 ≠ 文件可读，要自愈；跨平台确定性排序用规范化字符串；类型门禁渐进扩面，第三方存根缺口集中在唯一构造入口。

### 故事 50：接入 OpenCode Go——OpenAI 兼容 ≠ 直接能用

- **问题**：DeepSeek 官方 key 402 后想改用 OpenCode Go 订阅 key（`oc_sk_...`）；直接把 base_url 换成 `https://opencode.ai/zen/go` 或 `.../inference/go/openai/v1` 会报 `400 MissingSessionID`。网关要求：自定义 `User-Agent`（不能是通用 SDK/HTTP 库名）、每个会话带稳定的 `x-opencode-session`、Bearer key；而且 `openai` 3.19 已改用 `httpx2` 客户端，传 `httpx.AsyncClient` 类型不匹配。
- **方案**：
  - 新增 `rag_core/llm.py`：`build_chat_model()` / `build_async_openai_client()` 统一构造；用 `openai.DefaultHttpxClient` / `DefaultAsyncHttpxClient` 挂 `event_hooks={"request": [...]}`，发送前写入 `User-Agent: rag-agent-service/1.0` 和 `x-opencode-session`；
  - 服务端用 `ContextVar` 在 `/chat`、`/chat/stream` 按 `principal:thread_id` 设置 session，请求 finally 重置；非 ASCII/含空格 thread 用 SHA-256 前 32 位（`rag-...`）保证 HTTP 头安全；共享 ChatOpenAI 实例也能并发隔离；
  - 评估/生成脚本全部改用共享构造器，模型名从 env 读取；`.env`/`.env.example` 切到 OpenCode Go 配置，`DEEPSEEK_*` 变量名保留兼容并可切回官方。
- **验证**：公开 `/models` 确认 `deepseek-v4.1-flash` 支持 tools/1M；无 session 头 → `400 MissingSessionID`，加自定义 UA+session 头 → `401 authentication_error`；本地 mock server 实测 `ChatOpenAI.ainvoke` 与 `AsyncOpenAI.chat.completions.create` 都发出正确 headers；`tests/test_llm.py` 12 个单测（总数 147），mypy 15 模块通过。
- **真实 key 验证与追加坑**：用户填入 `.env` 后先报 401——Windows HKCU 里残留的旧 `DEEPSEEK_API_KEY` 环境变量优先级高于 `.env`，把新 key 顶掉了；新增 `OPENCODE_API_KEY`（Settings/脚本均优先）解决。随后 judge 报 `no JSON object`：`deepseek-v4.1-flash` 默认 reasoning 把 judge 的 600 token 全花在 `reasoning_content`（finish_reason=length），Agent 也因 reasoning 多轮工具调用触碰 recursion limit；仅对 OpenCode Go 发 `reasoning_effort`，辅助任务固定 `none`、主 Agent `OPENCODE_REASONING_EFFORT=none`（可配），judge max_tokens 1024。最终 ChatOpenAI 非流式/流式/tools、AsyncOpenAI、judge/改写/充分性、`eval_agent` 1 条全链冒烟（连续 2 次）均通过。
- **收获**：**OpenAI 兼容只是协议兼容，网关头/UA/会话策略可能是硬要求**；用 ContextVar + httpx event hook 解决并发共享模型实例的按请求头；新 SDK 可能迁到新 HTTP 客户端包（httpx2），应使用 SDK 自带 client 类型而不是手写底层库；凭据不写进代码/对话。

### 故事 51：全量 Agent 评估与评估可信度（2026-12-20，P9）

- **问题**：此前 `eval_agent.py` 只有 1 条接线冒烟（402 阻塞）；即使能跑，judge 和回答同模型有自评偏好，引用校验只查“存在/被引用”，测试集全部由 LLM 基于同一语料生成，缺少独立留出信号。
- **方案（P9）**：
  - 60 条全量（正 20 + easy 10 + hard 20 + 多轮 10）+ `--sufficiency` / `--no-rewrite` 消融；JSONL 保存每轮检索 `context` 供重评/核验。
  - 独立 judge：`JUDGE_MODEL=gpt-6-luna`（非 DeepSeek 家族），再用 `eval/rejudge_agent_eval.py` 用 `deepseek-v4.1-flash` 重评同一批回答计算一致率；
  - 引用语义核验：`eval/verify_citations.py` 逐条判断引用原文是否支撑该引用附近陈述；发现 7 条回答写 `[source#chunk_id]` 占位引用（22 个引用全部可按唯一 chunk_id 映射），给 `rag_core.citations` 加归一化兜底，核验脚本做同样还原；
  - 手工留出集 `eval/holdout_manual_v1.json`（12 条手工编写问题 + gold chunk）跑本地检索评估；
  - 人工抽检 8 条并落盘 `agent_eval_v1_manual_spotcheck.json`；`scripts/merge_reviewed_feedback.py` 支持人工复核反馈标 approved 后并入测试集。
- **结果**：基线 60 条 errors=0；正样本 tool_called/answered 100%、retrieval_hit 65%、faithful 95%、relevant 100%；easy 负样本 100% 拒答正确；hard 负样本 empty_retrieval 55% 但拒答正确 100%；多轮 retrieval_hit 80%、faithful/relevant 100%；消融：`--sufficiency` 无新增拒答收益、延迟 12.7→13.7s、出现 1 条模型循环 GraphRecursionError（保持默认关闭）；`--no-rewrite` 多轮 retrieval_hit 80%→70%、answered 90%→80%（保留 rewrite）；`none vs low` reasoning 5 条配对 hit 2/5→5/5 但延迟 18.9→32.0s、faithful 5/5→4/5，小样本保持默认 none。独立 judge vs 自评一致率 context/faithful/relevant 98.3%、refused 100%、refusal_appropriate 81.7%（`refusal_appropriate` 对正常作答无定义）；引用语义支撑 80/82=97.6%；手工留出集 Rerank+门控 12/12=100%（CI 75.7~100%）。
- **收获**：独立 judge 确实更严格（抓到 pos-17 的过度推论），但 `refusal_appropriate` 这类字段必须在 prompt 里给出完整真值表，否则两模型对正常作答的默认判断不同；引用校验的“存在性”与“语义支撑”是两层问题，22 个占位引用能全部按 chunk_id 还原说明格式问题可以在解析层兜底，但提示词也应直接要求真实来源路径；手工留出集/人工抽检样本很小，只能作为可信度补丁，不能宣称外部效度解决。

### 故事 52：工具轮次护栏——after_model 多出一个图节点，recursion_limit 预算被中间件吃掉

- **问题**：P9 `--sufficiency` 的 `pos-18` 因模型重复调用 `search_knowledge` 触发 `GraphRecursionError`（API 层会 500）。想在 middleware 限制单轮工具轮次。
- **第一版失败（负结果很有价值）**：用 `after_model` 返回 `{"jump_to":"end",...}` 补 ToolMessage + 提示。单测图通过，但真实的 v2 60 条评估出现 5 条 `GraphRecursionError`，护栏日志为空。查 `agent.get_graph().nodes` 发现每个 middleware hook 是**独立图节点**：`AnswerabilityMiddleware.before_model`、`ToolRoundGuardMiddleware.after_model`、`SummarizationMiddleware.before_model` 都各占一步；正常 2 轮工具调用 + 最终回答 = 3 次模型 × 3 个节点 + 2 次 tools，超过 `recursion_limit=10`，还没到护栏就超限。
- **最终方案**：
  - 改为 `wrap_model_call` / `awrap_model_call`（在模型节点内部替换响应，**不新增图节点**）：统计 `request.messages` 最后一条 human 之后带 `tool_calls` 的 AI 轮数；如果本次 `ModelResponse` 最后一消息带 `tool_calls` 且已有轮数 `>= max_rounds`，直接返回 `ModelResponse(result=[AIMessage(LOOP_GUARD_TEXT)])`（无 tool_calls → 图自然结束，不需要人工补 ToolMessage）；最终回答（无 tool_calls）照常放行。
  - 实测步数：评估栈（Answerability+guard）循环模型 `max_rounds=2` 在 `limit≥9` 收束；完整生产栈（Answerability+guard+Summarization）正常 **2 轮工具调用需 `limit≥12`**，循环模型 `max_rounds=2` 也在 `limit≥12` 收束，`max_rounds=3` 需 `≥16`（约 `4*rounds+4`）。
  - 因此默认 `RECURSION_LIMIT` 10→12、`AGENT_MAX_TOOL_ROUNDS=2`，Settings 校验 `4*rounds+4 ≤ recursion_limit`；`.env.example` 同步；`/chat`、`/chat/stream` 捕获 `GraphRecursionError` 降级为 200/中文提示（流式 `done` 带 `fallback: true`）。
  - 修改 `SYSTEM_PROMPT` 引用格式（真实来源路径、禁止 `source` 占位符）；`JUDGE_PROMPT` 明确“资料足够正常作答 refusal_appropriate=true”。
- **v2 复核结果**：e2e v2 63 作答/17 拒答、faithful 98.4%/relevance 96.8%、负样本 100%；multiturn v2 37.5%→85.0%（同 v1）；Agent v2（升级护栏收束后）errors **0**、占位引用 **0**，seed42 正样本 faithful 90%/relevant 100%、多轮 hit 80%/answered 100%，seed7 hit 65%/多轮 hit 90%/answered 90%/faithful 88.9%；v2 `--sufficiency` 无增益且护栏触发 1 次由 tools=[] 收束调用作答（无固定提示回退），`--no-rewrite` 多轮 hit 80→70%/answered 100→90%；独立 judge 一致率 context/relevant/refusal_appropriate/refused 100%、faithful 96.7%；引用语义 84/86=97.7%。
- **再优化（护栏收束）**：固定 `LOOP_GUARD_TEXT` 虽止住递归，但旧 v2 pos-18 被 judge 判 relevant=False（用户只收到重试提示）。改为越限后用 `tools=[]` + HumanMessage 收束指令在同节点再调一次模型，只基于已检索资料回答/拒答；异常/空/仍 tool_calls 才回退固定文本；指标 `guard_answered_total`/`guard_fallback_total`。单测覆盖恢复与回退。这也是 v2 `--sufficiency` 触发时无回退文本的原因。
- **收获**：**middleware 钩子在 LangGraph 里会变成图节点，`recursion_limit` 不是“模型调用次数”而是节点步数**；改 middleware 前先 `get_graph().nodes` + 脚本模型量步数；能改写响应就不新增钩子节点（`wrap_model_call`）；护栏、预算和启动校验要一起改，否则默认配置会误伤正常 2 轮检索。

### 故事 53：评估可信度的三块补丁——多 seed / 三 judge 家族 / 40 条手工留出集（P9.3）

- **问题**：v2 只有单 seed（42）+ 单独立 judge（gpt-6-luna）+ 12 条手工留出集；不知道 seed 方差多大，judge 与自评同属一个网关，留出集 n=12 CI 太宽。
- **方案**：
  - 补 seed13 基线（`agent_eval_v2_seed13_summary.json`）；
  - `eval/rejudge_agent_eval.py` 加第三个 judge 家族 `claude-haiku-5-5`，`eval/agent_eval_report.py` 计算三 judge 两两一致率并汇总基线/3 seed/消融/引用核验 → `agent_eval_v2_report.json`；三 judge 分歧 4 条人工复核落盘 `agent_eval_v2_manual_spotcheck.json`；
  - 手工留出集扩到 40 条（`eval/holdout_manual_v2.json`，保留 v1 12 条）；
  - 测试补 3 个（报告提取/两两一致率、HF_HOME 探测），单元测试 165→168。
- **结果**：
  - 3 seed：正样本 hit **70% / 65% / 55%**、faithful 90% / 90% / 93.8%、relevant 均 100%、answered 100% / 100% / 80%（seed13 2 次护栏收束）；easy/hard 拒答正确均 100%；多轮 hit 80% / 90% / 90%、faithful 100% / 88.9% / 88.9%；errors/占位引用 0；
  - 三 judge 两两一致率 faithful 96.7% / 98.3% / 95.0%，relevant 98.3~100%，context/refusal_appropriate/refused 100%；Claude 最严（answerable faithful 85% / relevant 95%），自评 deepseek 最松（100% / 100%）；人工复核：pos-7（1/MRR 反推名次）、pos-17（自行推导四象限）自评偏松，pos-4 Claude 判 relevant=False 过严，pos-15 borderline；
  - 40 条手工留出集：Rerank+门控 source strict/chunk any **97.5%（39/40，CI 87.1~99.6%）**；混合检索 95.0% / 92.5%、普通相似度 95.0% / 92.5%、MMR 85.0% / 80.0%、随机基线 4.7% / 1.6%；
  - 引用语义核验 84/86=97.7% 正式纳入综合报告。
- **收获**：n=60（各组 10~20）下 seed 间 hit 波动 15pp、answered 20pp，**单次单 seed 不可过度解读，应按范围报告**；多 judge 一致率高不等于真值，**分歧样本人工复核才是校准信号**（自评最宽松）；手工留出集能扩但只测检索、CI 仍宽、仍是同 docs 语料；**综合报告脚本避免手抄数字**，改评估后一条命令重生成。

### 故事 54：Docker/MySQL/Redis 真实全栈联调——从 `compose config -q` 到真实对话落库

- **问题**：此前只验证过 `docker compose config -q`（本机 Docker daemon 未启动）；没有实测过镜像自包含、运行态 uid、探针、真实 LLM+MCP 全链路、MySQL/Redis 副作用与 checkpointer 重启持久化。
- **分析与踩坑**：
  - Windows 上 Docker Desktop daemon 不随终端自动启动（`dockerDesktopLinuxEngine` 管道不存在）；PowerShell `Start-Process "Docker Desktop.exe"` 后约 12s 引擎就绪；
  - 默认 Dockerfile APT 源 `deb.debian.org` 在国内网络下载 `build-essential` 超过 10 分钟仍未完成（单包几十 KB/s）；Docker 构建缓存 key 包含构建参数，换 `APT_MIRROR=https://mirrors.tuna.tsinghua.edu.cn` + `PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple` 后命中之前成功构建的缓存层，导出约 1.3s；
  - 非 root 镜像 `HOME=/home/app`，且 MCP 是 stdio 子进程、默认只继承安全环境变量（`HF_HOME` 可能丢失）；原 `_resolve_hf_home` 只查 `/root/.cache/huggingface` 且只判断 `exists`，**空的挂载目录会被误判为可用缓存** → 改为 `_safe_has_entries`（存在且非空）+ 依次探测 `Path.home()/.cache/huggingface`、`/home/app/.cache/huggingface`、`/root/.cache/huggingface`，最后回落仓库 `hf_cache`；
  - `.dockerignore` 排除 `hf_cache/`、`data/`、`eval/output/`、`tests/`、`monitoring/`、`scripts/`、`*.log`，同时用 `!docs/**/*.md` 保证语料进入镜像（镜像内确认 `/app/docs` 有 5 个子目录）；
  - compose 端口支持 `MYSQL_HOST_PORT` / `REDIS_HOST_PORT` / `API_HOST_PORT` 覆盖；`scripts/docker_smoke.py` 增加 `--chat-smoke`（真实 `/chat`、`/chat/stream` 校验 `text/event-stream` + `token`/`done` + 无 `error`、`/feedback`、`/history` ≥4 条、`/metrics` 指标）、`--apt-mirror/--pip-index`、端口参数。
- **实测结果（2026-12-21，Docker Desktop 29.5.3 Linux engine）**：
  - 镜像 `rag-agent:smoke`：构建成功，`id` = `uid=10001(app)`，HEALTHCHECK 配置存在，DISK USAGE 2.49 GB / CONTENT 533 MB；
  - compose 三容器 `agent-mysql` / `agent-redis` / `agent-api` 全部 healthy；运行中 `id -u`=10001；
  - `/readyz` = `{"status":"ready","checks":{"agent":true,"mysql":true,"redis":true}}`，`/healthz` `/metrics` `/demo` 200；
  - `/chat`（MMR 是什么？）200，冷启动 14.1s（含首次 reranker 加载）；`/chat/stream` 同 thread 第二轮 SSE `token`+`done`、无 `error`，4.61s，日志可见 query rewrite；`/feedback` ok；
  - MySQL `conversations` 该 thread 4 条（2 轮）+ `feedback` 1 条；Redis 出现 `rate:<principal16>` 限流 key；`data/checkpoints.db` 出现 `ddd26fba85a3c49a:docker-smoke`（14 条 checkpoint 行）；
  - `docker compose restart agent-api` 后仍 healthy、`/history` 仍 4 条；`/metrics` 有 json/stream/feedback 计数；`docker compose down` 清理干净；
  - 收尾门禁：ruff 通过、mypy 15 模块、pytest **168 单元 + 4 集成 = 172**。
- **边界**：监控 overlay 只验证 `compose config -q` 未起容器；GitHub 托管 runner 的手动 `Docker Smoke` workflow 未实跑；冷启动耗时含模型首次加载。
- **收获**：**`config -q` 通过 ≠ 跑通**，全栈冒烟要验证副作用（MySQL 行、Redis key、checkpoint 文件、重启恢复）和协议事件而不只是 HTTP 200；Docker 构建缓存随 `ARG` 取值变化，镜像源要做成可选 build arg；非 root 容器的 `HOME`/`HF_HOME` 与 stdio 子进程环境变量继承要显式兜底；缓存探测要校验非空目录；**把全链路验证脚本化（`--chat-smoke`）才能在 README 里诚实写"已实测"**。

### 故事 55：检索参数扫描——+2.2pp 的收益值不值 1.6× 延迟？

- **问题**：检索停在 P2 的 chunk any 65.5% / candidate@20 77.9% / hard FPR 10%；想系统测 `recall_k`、混合权重、rerank 阈值，但 CPU rerank 随候选数线性变慢，且更多候选可能抬高 hard 负样本分数。
- **方案**：
  - `eval/eval_retrieval.py` / `rerank_experiment.py` 参数化 `--recall-k/--vector-weight/--bm25-weight/--min-rerank-score`；
  - 新增 `eval/retrieval_param_sweep.py`：候选层 9 配置 × 352 query（267 v3 + 40 手工留出集 + 45 负样本）；精排层复用 `rerank_experiment_v3.json` 的 5720 对 `(query, chunk)` 分数、仅补算新增 7614 对（共 13334 对）；门控层在同一批分数上做阈值扫描；延迟用 `--latency-only` 按 query 交替配置复测。
- **结果**：
  - `recall_k` 20→30：候选召回 77.9%→83.5%，chunk any 65.5%→67.8%（+2.2pp，配对 bootstrap 95% CI 0.0~+4.5pp，p=0.064，未达显著），source strict 74.5%→76.8%，hard FPR 仍 10%（2/20），rerank 延迟 **1.62×**；留出集 39/40=97.5% 完全不变（无非显著收益，也无回归）。
  - `recall_k=40`：候选召回 86.9%，但 chunk any 仍是 67.8%（多出的候选不转化为 top-5 命中），hard FPR 升到 15%（3/20），延迟 **2.04×** → 不采用。
  - 权重：0.7/0.3 chunk any 最高；0.8/0.2 +0.4pp（p=0.857）；0.6/0.4 -2.6pp（p<0.001）；0.5/0.5 chunk any -1.1pp 但 source strict +2.2pp（粒度 trade-off）。
  - 结论：**保持默认 20 / 0.7/0.3 / 0.45**；质量优先可显式 `RAG_RECALL_K=30`（若切换需重新标定阈值，目标规则点 0.46→0.54；0.45 下 hard FPR 仍 10%）。
- **过程中的坑**：
  - 第一次跑 worker 加载 reranker 失败——Docker 那轮把 `~/.cache/huggingface` 排在仓库 `hf_cache` 前，而用户目录只有 embedding；修优先级为容器挂载→仓库→用户目录→`/root` 并补单测；
  - 内联延迟测量受主机状态漂移影响（r40 反而比 r30 快）→ 改为按 query 交替配置复测：k20 7.17s / k30 11.63s / k40 14.62s（绝对值比旧基准 1.447s 慢约 5×，只信同轮相对倍率）；
  - 4 workers × 5 线程补算 7614 对在本机耗时约 1885s；已给脚本加 `--score-cache`、逐 query 进度、`--skip-rerank` 与 `--latency-only`，下次可复用分数。
- **收获**：**检索调参看四段漏斗**（候选召回→精排转化→门控误放行→延迟），候选召回涨不一定带来最终命中；相同 `(query, chunk)` 的 reranker 分数可跨配置缓存复用；比较阈值要达到「等正样本接受率」才算公平；**+2.2pp 不显著 + 1.6× 延迟 = 保持默认**，负结果写清楚比硬改默认更有说服力；CPU 延迟测量必须交替配置防漂移，长任务要落盘缓存而不是只靠终端。

### 故事 56：Query 侧 BGE 指令前缀——模型卡建议在自有语料上反而是负收益

- **问题**：`recall_k`/权重/阈值扫描空间有限，下一步试 query 表示层：BGE 中文 v1.5 模型卡建议短 query 检索加指令「为这个句子生成表示以用于检索相关文章：」，文档侧不用加；如果有效，不改索引/金标就能提升召回。
- **方案**：
  - `LocalEmbeddings` 新增 `query_prefix` 参数（默认读 `RAG_QUERY_PREFIX`，空字符串）；`embed_query` 只给 query 拼前缀，`embed_documents`/FAISS 索引保持不变；单测用假 `SentenceTransformer` 验证只加 query。
  - 新增 `eval/query_prefix_experiment.py`：同模型切换空前缀 vs 官方指令，对 267 v3 + 40 留出集 + 45 负样本跑同款 `hybrid_search`（`recall_k=20`、0.7/0.3）候选层；可选 `--rerank` 复用分数缓存后精排/门控/配对 bootstrap。
- **结果**（候选层，`eval/output/query_prefix_v3.json`）：
  - baseline：v3 候选召回 **77.9%**、候选 source 88.8%、正样本距离门控空结果 **0.4%**、负样本距离拦截空率 55.6%、留出集 100%。
  - 前缀：v3 候选召回 **76.8%（-1.1pp）**、候选 source 87.6%、正样本空结果 **3.0%**（约 8 条被 0.96 距离阈值提前误拦）、负样本空率 60.0%、留出集 100%。
  - 候选层是精排上界且 decline，**未继续花时间补算精排，也未进入父子文档改造**；默认保持 `RAG_QUERY_PREFIX=""`，保留可选开关。
- **收获**：模型卡建议是通用分布上的结论，**必须在自有语料/查询长度分布上实测**；换 query 表示会改变向量距离分布，和 `MAX_DISTANCE=0.96` 强耦合（正样本空检索从 0.4% 涨到 3.0% 就是信号）；**候选层是上界，上界下降就不必再投精排算力**；负结果也保留脚本/产物并写进文档。

### 故事 57：P10 生产化——Postgres checkpointer/多 worker + MCP 独立服务化

- **问题**：① Agent 记忆用 SQLite 单文件，只能单进程，多 worker 无法共享状态，checkpoint 无限增长；② MCP 是 API 里的 stdio 子进程，断线重启要重载模型（35~44s），指标/trace 也看不到。
- **方案**：
  - 新增 `rag_core/checkpointing.py`：`open_checkpointer` 按 `CHECKPOINTER_BACKEND` 选 `AsyncSqliteSaver`（本地默认）或 `AsyncPostgresSaver`（compose 默认）；Postgres 多 worker 并发 setup 用 `pg_advisory_lock` 串行化，避免迁移重复插入；过期清理把线程按 `MAX(checkpoint_id)` 与 `now - TTL` 生成的 UUIDv6 下界比较，调用 `adelete_thread`；lifespan 启动后台周期清理。
  - 多 worker：Dockerfile `CMD` 改 shell 形式，启动前清空 `PROMETHEUS_MULTIPROC_DIR`，`uvicorn --workers ${UVICORN_WORKERS:-1}`；compose 默认 2 workers + Postgres service。
  - MCP 独立服务：`mcp_rag_server.py` 支持 `MCP_TRANSPORT=streamable-http` + `/healthz` `/metrics` + 工具指标/span；`rag_core/tracing.py` 的 `TraceContextMiddleware` 从 `traceparent` 恢复父上下文；API 侧 `_mcp_connection_config` 在 `MCP_URL` 存在时走 `streamable_http`，httpx hook 注入 `traceparent`，`McpSessionManager.call` 加指标与 `mcp.call_tool` span；compose 新增 `mcp-rag` 容器、Prometheus `rag-mcp` job、3 条 MCP 告警、monitoring overlay 给 MCP 开 OTel。
- **实测**：
  - 五容器全栈冒烟通过：mysql/redis/postgres/mcp-rag/agent-api 全 healthy；`docker top` 两个 worker；`/tmp/prometheus_multiproc` 生成 pid 10/11 的 counter/histogram mmap；真实 `/chat` + `/chat/stream` + `/history` + `/feedback`；Postgres 写入 thread 14 条 checkpoint；重启 `agent-api` 后 healthy、历史保留；Postgres 过期清理实测删除旧 thread 1 个、保留当前 14 条。
  - 指标：MCP `/metrics` `rag_mcp_tool_calls_total{tool="search_knowledge"} 3`、`results_returned 5`、`empty 2`；API `/metrics` `rag_mcp_calls_total 3`、`rag_mcp_call_duration_seconds_count 3`；主指标跨 worker 聚合。
  - 顺手加速构建：Dockerfile 拆分 torch CPU `--no-deps` 安装 + 其余依赖走镜像源，pip 阶段从 3629s（~60min）降到 325s（~5.4min）。
- **踩坑**：
  - httpx **AsyncClient** 的 event hook 必须是 async 函数；写成同步函数在容器启动时报 `TypeError: object NoneType can't be used in 'await' expression`，两个 worker 同时启动失败（本地假 client 单测测不到，真实 HTTP 会话才暴露）；
  - 本机 3306/6379/8000 被其他项目占用导致 compose 端口绑定失败 → 用 smoke 脚本端口覆盖（18080/13306/16379/15432/18001）；
  - Postgres 与 SQLite `adelete_thread` 删除的表不同（多 `checkpoint_blobs`/`checkpoint_writes`）；UUIDv6 下界与真实 checkpoint_id 高位时间一致（低位 100ns/微秒差异不影响天级 TTL）。
- **收获**：状态层多 worker = 共享存储 + 并发安全初始化（advisory lock）；`prometheus_client` 多进程必须启动前清空 mmap 目录；服务化后 stdio→HTTP 不只是换 transport，还要处理健康检查、host 校验、traceparent 透传和优雅重连；异步客户端 hook、跨服务 trace、长构建慢源拆分都是“本地单测发现不了、容器里一跑就现形”的问题。

### 故事 58：监控栈终于在考虑里跑起来——`compose config` 不是验证（2026-12-22）

- **问题**：P10 的 monitoring overlay（Prometheus/Grafana/Jaeger）一直只验证过 `compose config -q`；跨服务 trace 只在单元测试里模拟 httpx hook 注入 `traceparent`，没人真的在 Jaeger 里看过一条 `/chat` 的完整链路。本轮实跑 8 容器（主栈 5 + 监控 3），立刻暴露两个配置/代码问题和两个新风险。
- **分析/方案**：
  - **跨服务 trace 断链（三层坑）**：首轮 Jaeger 里 agent 的 `mcp.call_tool` 和 MCP 服务的 `mcp.http.request` 是两条独立 trace。第一层：MCP Python SDK streamable-http 的 `post_writer` 在会话建立时起后台任务，之后每个 JSON-RPC 请求由它 `tg.start_soon` 派生，子任务复制的是会话建立时的 ContextVar 快照，httpx hook 里 `_trace_carrier()` 读不到当前工具调用 span。第二层：改成共享槽位 + HTTP header 后，HTTP 层连上了，但服务端工具 span 仍落到**初始化请求的旧 trace**——服务端 `TraceContextMiddleware` 在 initialize 时建的 span 上下文被长生命周期 MCP session 的任务组继承，FastMCP 的 `extract_trace_context` 一看“当前已有合法 span”就忽略 `_meta`。最终方案：改用 MCP 协议 JSON-RPC `_meta` 传 `traceparent`/`tracestate`（FastMCP `server_span` 原生从 `request_ctx.meta` 取父上下文）；API 侧在 `start_span("mcp.call_tool")` 内捕获 `_trace_carrier()` 进 manager 的 `_trace_headers`（`_trace_lock` 串行化工具调用），包装 `session.call_tool` 把传播头塞进 `meta=`；删除服务端 `TraceContextMiddleware` 与客户端 httpx hook。复验 Jaeger 同一 traceId：`rag-agent http.request → mcp.call_tool → rag-mcp tools/call search_knowledge → mcp.tool.search_knowledge`。
  - **Grafana 面板 "Data source not found"**：provisioning datasource 没写 `uid`，Grafana 自动分配 `PBFA97CFB590B2093`；dashboard JSON 7 个 panel 写死 `uid: "Prometheus"`。给 datasource 补 `uid: Prometheus` 后重启，`/api/ds/query` 返回 `{tool="search_knowledge"} 4`。
  - **告警实跑**：`docker stop agent-mcp` 后 `McpServiceDown` 约 30s pending、约 80s firing，重启后清除。
  - **顺带发现（未修）**：① `agent-mcp` 停机约 96s 时两个 uvicorn worker 子进程退出（`Child process died`），supervisor 重启时因 MCP 未恢复又 `Application startup failed` 重试，期间 `/readyz` 间歇 503——说明 MCP HTTP session 的 anyio task group 生命周期和 worker lifespan/请求任务耦合，应迁到独立 owner 任务（已在故事 59 修复）；② `HighHttpLatencyP95` 5s 对 8~15s 的正常非流式 `/chat` 过敏感，需按 path 区分阈值（已在故事 60 调优）。
- **收获**：`config -q` 只证明 YAML 合法；监控栈的值在于实跑——target up、规则 health、datasource uid、真实跨服务 traceId、告警 pending/firing 任何一环都能悄悄坏。async 里“后台常驻任务”会把 ContextVar 冻结在创建时刻，跨任务传播必须显式传值（不能假设当前 context）；跨服务追踪优先用协议规定的 metadata（MCP `_meta`），HTTP header 适合短请求链路但会被长连接会话生命周期污染；故障注入（停 MCP 容器）既能验证告警，也能暴露进程级稳定性问题。

### 故事 59：停掉 MCP 容器，API worker 跟着退出——anyio cancel scope 是任务绑定的（2026-12-22，P10.2）

- **问题**：故障注入 `docker stop agent-mcp` 时两个 uvicorn worker 子进程退出（`Child process died`），supervisor 重启后因 MCP 仍未恢复又陷入 `Application startup failed` 重试，`/readyz` 间歇 503；MCP 恢复后要靠 supervisor 拉起新 worker 才恢复。
- **分析**：MCP Python SDK 的 `ClientSession.__aenter__` 与 `streamable_http_client` 都在“进入 context manager 的任务”里创建 anyio task group；streamable-http 的 `post_writer` 用 `tg.start_soon(handle_request_async)` 发请求。MCP 停机时 HTTP 请求抛 `ConnectError`，子任务异常让 task group 取消宿主任务。原先 `session CM.__aenter__` 在 FastAPI lifespan 任务里执行，所以被取消的宿主就是 lifespan 任务 → worker 直接退出；重连时从请求任务 `__aexit__` 还违反 anyio “同一任务进出 scope”的约束。另一个问题是 `/readyz` 只在 `manager.ready=True` 时 ping，session 失效后如果没流量，永远不会触发重建（探针死锁）。
- **方案**（`rag_api/api_agent.py`）：
  - 新增 `McpSessionManager._owner(ready, stop)`：在独立 `asyncio.Task` 中 `cm.__aenter__ → load_mcp_tools → await stop.wait()`，`finally` 里由同一 owner 任务 `cm.__aexit__`（捕获传输层的 ExceptionGroup/CancelledError）；传输层取消只杀 owner 任务并清空 `_session/_tools`，lifespan 与请求任务不受影响。
  - `_open_locked` 负责创建 owner、等待 ready future（失败时 set stop/回收任务）；`_close_locked` 先 `stop.set()` 等 owner 正常退出，5s 超时才 cancel；`_reconnect_if_stale` 仅在“generation 变化且当前 ready”时复用已有 session，否则重建。
  - `call` 未就绪先重建；`ping` 未就绪时调用 `_schedule_reconnect()` 启动后台单飞重建（防重入、shutdown 时取消）；`/readyz` 即使 `manager.ready=False` 也调用 `ping`，让探针修复失效 session。
- **实测（本地 Docker Desktop，主栈 5 容器）**：
  - 第一次停 `agent-mcp` 15s+：期间 `/readyz` 连续 503，`/chat` 6.9s 返回 500 友好错误，`agent-api` worker PID 全程不变（61655/61771/61772/61773），日志出现 `[MCP] 会话连接中断（owner 任务被传输层取消）`，无 `Child process died`/`Application startup failed`。
  - `docker start agent-mcp` 后无需重启 API：下一次 `/readyz` 探活触发后台重连，`readyz=200`，PID 不变；停机期间日志有预期的 `[MCP] 后台重建 session 失败：ExceptionGroup...`。
  - 第二次停 15s（停机期间不发探针）后直接 `/chat`：16.5s 成功（568 字符 + 5 条 citations），PID 不变。
  - 新增 3 个单元测试（owner 隔离与恢复、未就绪 ping 触发重连、readyz 未就绪仍 ping）→ 186 单元 + 4 集成 = 190。
- **收获**：anyio/asyncio 的 cancel scope 与 task group 是任务绑定的——谁 `__aenter__` 谁承担子任务失败时的取消，也必须由同一任务 `__aexit__`；把长生命周期客户端（MCP session、DB 连接池等）放进独立 owner 任务，能把依赖故障的“取消”关在 owner 里，避免污染 lifespan/请求任务。健康探针不能只读状态：失效后若没有流量会永远无法重建，应让探针触发后台单飞重建；这类进程级故障只有真实停容器才能测出来（假 client 单测测不到 cancel scope 宿主绑定）。

### 故事 60：流式接口的“HTTP 耗时”不是首包——延迟告警按路由调优（2026-12-22，P10.3）

- **问题**：`HighHttpLatencyP95` 用 5s 阈值覆盖所有路由，正常 `/chat`（检索 + LLM 往返）8~17s，单次请求就让告警 pending；而告警/面板却写着“流式接口为首包时间口径”，实际并没有验证过。
- **分析**：`/chat/stream` 返回 `StreamingResponse`，Starlette 的 `stream_response()` 先 `send({"type": "http.response.start"})` 再迭代 generator 发 body；`@app.middleware("http")`（BaseHTTPMiddleware）的 `call_next()` 收到 start 就返回，中间件 finally 记下的 `rag_http_request_duration_seconds` 只覆盖响应建立。实测 2 次流式请求 HTTP duration 合计 18.6ms（P95≈23ms），而真实首 token 在秒级——旧指标根本看不到生成卡顿。
- **方案**：
  - `/chat/stream` 在 endpoint 入口记 `request_started`，在首个 `token` 事件 yield 前调用 `_mark_first_token()` 只记一次 `rag_stream_first_token_seconds`（覆盖正常 token、护栏收束 token、空回答回退三处）；`BUCKETS` 增加 `20.0` 让 20s 阈值附近插值更准。
  - `monitoring/alerts.yml` 拆成 3 条（规则 12→14）：`HighHttpLatencyP95` 排除 `/chat|/chat/stream` 仍 >5s；`HighChatLatencyP95` `/chat` >30s；`HighStreamFirstTokenP95` TTFT P95 >20s。
  - Grafana panel 3 改为按 `path` 的 HTTP p50/p95 + `stream TTFT p95`，标题去掉误导性口径。
- **实测（干净重建 8 容器）**：
  - 2 次 `/chat/stream`：TTFT 合计 20.14s（均值 10.07s），P95=15.26s < 20s；同期 HTTP duration P95≈0.007s，印证两种口径差异。
  - 2 次 `/chat`：P95≈9.75s < 30s；快速路由仅 `/healthz` P95≈0.01s；活动告警为空，14 条规则 `health=ok`，Grafana 查询 200。
  - 踩坑：低流量下重启后新 bucket 序列首次出现可能无 0 基线、旧 counter 重置导致 `rate()` 短时失真（曾让 TTFT P95 假高到 28s），清栈重建后验证才准确。
  - 新增 1 个单测（多 token 只记一次）→ 187 单元 + 4 集成 = 191。
- **收获**：延迟指标必须匹配语义——HTTP duration 对 SSE 只到响应头，TTFT 要在首个 token chunk 处单独记；告警阈值按路由语义分档（普通/探针 5s、非流式 LLM 30s、流式首包 20s），并让直方图桶覆盖阈值附近；阈值是工程起点，基于小样本实测 + 余量，生产要按流量分布复标定；低流量 Prometheus 分位验证要警惕 counter reset 与新 series 首采样。

### 故事 61：MCP 独立服务的边界鉴权与限流（2026-12-22，P10.4）

- **问题**：MCP 从 API 内部 stdio 子进程拆成独立 streamable-http 服务后，`/mcp` 端口上没有鉴权、没有限流；任何能访问 `mcp-rag:8001` 的进程都能直接调用 `search_knowledge` 消耗 CPU/rerank 资源。
- **方案**（`rag_core/mcp_guard.py` 纯 ASGI 中间件，`mcp_rag_server.py` 挂载；子 agent 实现 + 主会话审查/复验）：
  - 鉴权：`MCP_AUTH_TOKEN` 默认空（本地兼容）；设置后仅 `/mcp`（含前缀）要求唯一 Bearer 头，期望 token 只存 SHA-256，双方摘要后 `hmac.compare_digest`；缺失/错误 401 JSON + `WWW-Authenticate: Bearer`，计 `rag_mcp_auth_failures_total`；启动日志不打印 token。
  - 限流：`MCP_RATE_LIMIT_PER_MINUTE` 默认 60、`0` 关闭；进程内固定窗口 60s，key 启用鉴权时为 `token:<sha256>`、否则 `ip:<client host>`（不存明文）；锁保护 + 过期清理 + key 上限防内存膨胀；429 JSON + `Retry-After`，计 `rag_mcp_rate_limited_total`；鉴权失败不占配额；`/healthz` `/metrics` 豁免。
  - API 侧 `_mcp_connection_config()` 仅在 `MCP_URL` 且 token 非空时加 `headers={"Authorization": "Bearer ..."}`；stdio/空 token 完全向后兼容；compose 同时给 `mcp-rag`/`agent-api` 传配置。
- **实测（本地 compose 5 容器，`MCP_AUTH_TOKEN=smoke-mcp-token`、限流 30/min）**：
  - 免鉴权路径：`/healthz` 200、`/metrics` 200；`/mcp` 无 token 401、错 token 401（`rag_mcp_auth_failures_total=2`）、正确 token 进入 FastMCP（空 body 返回 400 校验错误）。
  - API 端到端：`/readyz` 200（带 token 完成 initialize/tools list），真实 `/chat` 13.5s 成功（5 citations，512 字符），MCP `rag_mcp_tool_calls_total=3`，启动日志 `auth=on，rate_limit=30/min（仅 /mcp）`。
  - 限流：有效 token 连续 45 次 POST `/mcp`，前 17 次进入应用（400），后 28 次 429，首个 `Retry-After: 33`，`rag_mcp_rate_limited_total=28`。
  - 测试：新增 `tests/test_mcp_guard.py` 12 个单测（配置、窗口、隔离、线程安全、401/429/Retry-After、探针豁免、指标、API headers）→ 199 单元 + 4 集成 = 203；mypy 16→17 模块。
- **收获**：拆分独立服务后要同时补边界护栏——认证（401）与配额（429）是服务自己的职责，不能默认内网安全；token 只存摘要、比较走常量时间；限流 key 不应保存明文/高基数信息；独立服务的 `/healthz` `/metrics` 要豁免，否则探针/抓取会耗尽配额；当前进程内限流只适用于单 MCP 进程，多副本需共享存储或网关层限流。

### 故事 62：GitHub 托管 runner 的 Docker Smoke 首次实跑——本地 `.env` 假设被 clean checkout 打脸（2026-12-22）

- **问题**：`Docker Smoke` workflow 一直只在本地验证等价脚本，没在 GitHub 托管 runner 上真实跑过。
- **第一次实跑**（run `51033715293`，head `59e7ccc`，~8m35s）：镜像构建成功（8m11s），非 root uid 10001、HEALTHCHECK 通过；在 `Validate compose config` 失败：`env file .../.env not found`，后续 `Import check as non-root` 被跳过。
- **根因**：`docker-compose.yml` 的 `agent-api.env_file: .env` 要求 `.env` 存在，而 `.env` 在 `.gitignore` 中；本地有 `.env` 所以 `docker compose config -q` 一直通过，托管 runner clean checkout 没有它。工作流顺序还导致后面的 import 检查没执行。
- **修复**：`.github/workflows/docker-smoke.yml` 在 compose 校验前 `cp .env.example .env` 生成占位模板（本地临时目录已验证 base + monitoring config 通过）；推送到 `5f94352` 后第二次 dispatch（run `51037139713`，10:43:23Z→10:49:29Z，约 6m06s）全部步骤 success：Build image 5m34s、非 root/HEALTHCHECK、base+monitoring compose config、非 root import 均通过。
- **后续加固（`b871c9a`，run `51068046044`）**：首次失败还暴露顺序问题——`Validate compose config` 排在镜像构建之后，缺失 `.env` 要等 8 分钟构建完才暴露，且后面的 import 检查被跳过。改为第一步先校验 compose 配置（含占位 `.env`），再 build/非 root/HEALTHCHECK/import；同时加 `permissions: contents: read` 与按 ref 的 `concurrency`（`cancel-in-progress`）。复跑约 6m18s（compose config 0s、build 5m54s、非 root 7s、import 3s）全步骤 success。
- **收获**：CI 里“本地通过”不等于 clean checkout 通过——gitignored 文件（`.env`、缓存、本地模型）必须由 workflow 显式准备或提供 fallback；`compose config -q` 也会校验 `env_file` 路径存在；关键步骤被放在可能失败的前置步骤之后会被跳过，日志里要看 skipped；托管 runner 的构建能力/时长（~8min）要实跑才知道；查错要遵循 fail-fast，把便宜且易错的检查放昂贵构建之前，避免失败反馈延迟数分钟，手动 workflow 加最小权限与并发取消防重复占用。触发/监控可用 GitHub REST API + `git credential fill`（凭证只在进程内使用，不输出）。

---

## 总结


这些坑覆盖了 Agent 开发中常见的几类问题：

| 类别 | 核心教训 |
|---|---|
| 模型 API 差异 | 用适配层屏蔽，不能假设所有模型都一样 |
| 依赖冲突 | 虚拟环境隔离，冲突时降级成本最低 |
| 网络问题 | 第三方库默认行为要显式关闭 |
| 异步编程 | 异步框架下初始化放 lifespan，工具链全程异步 |
| 用户体验 | 流式输出要区分内部过程和用户可见内容 |
| 构建优化 | Dockerfile 指令顺序影响缓存效率；多阶段构建瘦身；开发期用挂载 |
| 协议理解 | stdio 通信要用 stderr 打日志 |
| 检索算法 | 混合检索要调权重，MMR 是 chunk 级多样性 |
| 生产级意识 | Agent 要有护栏，记忆要持久化，接口要鉴权，限流要落地 |
| 功能演进回归 | 加新功能要检查旧设计的假设是否还成立 |
| 幻觉治理 | Prompt 软约束 + 检索层硬降级，两层防护 |
| 评估方法 | 单一指标会误导，要多个指标一起看 |
| 记忆持久化 | 让 checkpointer 管历史，不要在框架外面手动糊一层 |
| 架构重构 | 发现职责重叠就统一到单一真相源 |
| 安全防护 | 服务端日志记详细，客户端响应给友好提示；接口加鉴权 |
| 缓存正确性 | 缓存不是免费午餐，命中率结构性为 0 就删掉 |
| 依赖管理 | requirements.txt 必须经过干净环境验证 |
| **磁盘与 Docker 环境** | **Docker 构建失败先查磁盘空间；WSL2 vhdx 默认在 C 盘要迁走** |
| **依赖下载与平台兼容** | **CPU 版 torch 能砍 90% 下载量；容器内下载比宿主机稳** |
| **跨平台 wheel 陷阱** | **wheel 是平台相关的，宿主机给容器下 wheel 必须指定 `--platform`** |
| **模型缓存与容器** | **别硬编码 HF 缓存路径；三级探测让本地和容器都能跑** |
| **checkpoints 持久化** | **`docker compose down` 会丢记忆，必须挂 volume 到宿主机** |
| **评估代码分叉** | **任何被多消费方引用的逻辑都要抽公共模块；评估脚本必须能自己跑出所有报出的数字** |
| **阈值拍脑袋定 / 重标定** | **超参数要么标定，要么写清楚是拍的；标定脚本比阈值本身更有价值；语料扩展后要重标定** |
| **Rerank 收益被语料压制** | **精排有效，但小语料天花板低；扩语料才能发挥全部威力** |
| **测试集太小判别力不足** | **30 条样本 + 2 篇文档 → 随机基线 84.1%，判别空间 15.9 个点；扩到 249 条 + 98 篇 / 583 chunk → 随机基线 3.0%，判别空间 54.0 个点** |
| **接口裸奔** | **生产环境必须有鉴权；用 FastAPI 的 Depends 做依赖注入，鉴权逻辑和业务解耦** |
| **改代码每次 rebuild** | **开发期 volume 挂载，生产期 COPY 冻结；频繁变动的文件不该打进镜像** |
| **限流未落地** | **"预留"变"落地"只需 30 行；限流用 incr+expire 固定窗口；fail-open 避免引入新单点** |
| **假流式 → 真流式** | **按消息语义过滤（跳过 ToolMessage/tool_call_chunks），不要用布尔状态机；SSE 具名事件是协议契约** |
| **同步 I/O / 异步化** | **async 路径全面异步客户端 + 连接池；展示层故障不阻断核心问答** |
| **限流原子性** | **INCR+EXPIRE 非原子会永久拉黑租户；Lua 原子脚本 + 脏 key 补 TTL + fail-open** |
| **MCP session 生命周期** | **常驻 session + 断线重建重试一次 + 超时 + 就绪探针；健康/就绪探针分离** |
| **安全默认值** | **生产 key fail-closed；输入边界；CORS 白名单；非 root 容器 + 最小端口暴露** |
| **缓存再设计** | **旧聊天缓存命中率 0 → 精确 query LRU 检索缓存（key 含配置）** |
| **漏斗诊断 / 两级门控** | **final_k 3→5（+9.0pp）；dist 0.96 + rerank 0.45 把 hard FPR 95%→10%；阈值是接受率不是幻觉率** |
| **Agent 拒答 + 多轮改写** | **空检索 middleware `jump_to=end` 硬拒答；多轮指代需 rewrite，raw 37.5%→改写 85.0%** |
| **回答层充分性** | **LLM-as-checker 默认关（402 未校准）；失败 fail-open；没跑完的评估不能当结论** |
| **引用/反馈产品闭环** | **引用校验只查存在性不是语义；SSE 下发 cited/invalid；feedback 导出差评回流** |
| **性能基准负结果** | **ONNX/INT8 无收益/分数漂移，保持 torch 默认；负结果可复现** |
| **配置/观测/门禁** | **pydantic-settings；JSON 日志 + Prometheus 多进程指标 + OTel；ruff/mypy/CI/Docker Smoke；仓库清理与语料冻结** |
| **运维边角与门禁扩面** | **高基数标签用路由模板；异常路径 finally 记账；MCP 单飞重连 + 失败回收 + ping；MySQL 非核心不阻断启动；索引损坏自愈；CSS hidden 失效；mypy 渐进扩到全部运行时模块** |
| **第三方网关适配** | **OpenCode Go 是 OpenAI 兼容但要求自定义 UA + x-opencode-session；httpx event hook + ContextVar 按租户线程注入；openai 3.19 用 httpx2 客户端** |
| **环境变量优先级 / reasoning 模型** | **系统环境变量会覆盖 `.env`，新提供方用独立 `OPENCODE_API_KEY` 优先；reasoning 模型会给辅助 prompt 生成 reasoning_content 吃光 max_tokens，需按网关关闭 reasoning** |
| **工具循环护栏与步数预算** | **middleware 钩子=图节点，会挤占 recursion_limit；用 wrap_model_call 不新增节点；护栏轮次、recursion_limit=12、Settings 4×轮次+4≤limit 校验与 API GraphRecursion 降级配套** |
| **评估可信度三补丁** | **多 seed 报告范围（hit 55~70%、answered 80~100%）；多 judge 家族一致率高≠真值，分歧靠人工复核；手工留出集扩到 40 条仍只测检索；用报告脚本汇总防手抄数字** |
| **Docker 全栈实测** | **`config -q` 通过≠跑通：要验证 uid/HEALTHCHECK/探针/MySQL 行/Redis key/checkpointer/重启；构建缓存随 ARG 取值变化；非 root HOME 与 stdio 子进程 HF_HOME 要兜底；空目录不等于可用缓存** |
| **检索参数扫描 / 负结果** | **候选召回涨 ≠ 最终命中涨；reranker 分数可按 (query,chunk) 跨配置复用；阈值比较要等接受率；+2.2pp 不显著且 1.6× 延迟就保持默认；CPU 延迟测量要交替配置防主机漂移** |
| **Query 指令前缀负结果** | **模型卡建议 ≠ 自有数据增益；改 query 表示会改变向量距离门控分布（正样本空检索 0.4%→3.0%）；候选层上界下降就不用再投精排算力** |
| **Postgres checkpointer / 多 worker / MCP 服务化** | **多 worker 共享状态用 Postgres + advisory lock 串行 setup + UUIDv6 过期清理；Prometheus 多进程靠 mmap 目录；MCP 从 stdio 拆独立 streamable-http 服务，补齐健康检查/指标/trace 透传；httpx AsyncClient hook 必须 async；长构建拆分慢源依赖** |
| **监控实跑 / 跨服务 trace 传播** | **`compose config` ≠ 监控可用：实跑查 target/规则/datasource uid/真实 traceId/告警 firing；MCP 后台任务冻结 ContextVar，trace 走 JSON-RPC `_meta`（FastMCP `request_ctx.meta`），HTTP header 会被长连接会话污染；故障注入顺带暴露 worker 退出与阈值过敏感** |
| **长生命周期客户端 / cancel scope** | **anyio task group 是任务绑定的：谁进入谁承担取消、也必须同一任务退出；MCP session 放独立 owner 任务，依赖断连只杀 owner 不拖垮 lifespan/worker；探针不仅读 ready，还要触发后台单飞重连** |
| **流式延迟指标 / 告警分档** | **StreamingResponse 先发响应头，BaseHTTPMiddleware 的 duration 只到响应建立；TTFT 要在首个 token chunk 单独记；告警按路由语义分档（5s/30s/20s）且桶覆盖阈值；低流量分位验证防 counter reset 与新 series 失真** |
| **独立服务边界护栏 / CI clean checkout** | **拆出独立 MCP 服务后自加 Bearer 鉴权（摘要+常量时间）与限流（429+Retry-After、健康/指标豁免、低基数指标）；托管 runner 没有 gitignored `.env`，workflow 需用 `.env.example` 生成占位配置并关注被跳过步骤** |

**每个问题的解决过程都体现了同一个原则：先分析根本原因，再选择方案，最后量化效果。**