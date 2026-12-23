# NOTES_INDEX — 项目笔记索引

> 核对日期：2026-12-23 ｜ 维护：待指定唯一负责人
> 用途：根目录笔记的唯一导航，回答“去哪找当前事实、历史证据、面试口径与代码入口”。
> 规则：原始证据优先于派生说明，派生说明优先于历史叙事；文档冲突时以 A 级来源为准。**本索引不复制具体事实数字**，避免自身漂移。
> 警告：`docs/` 是冻结的 RAG 检索语料（C 级旧口径），检索仍可能命中其中的旧数字/旧结论，**不得作为当前事实依据**。
> 维护边界：不改根笔记文件名与章节编号；不碰 `docs/`、`faiss_index/`、`eval/output/`；不运行 `scripts/split_notes.py`（旧语料生成器，不是同步工具）。

## 1. 证据等级

| 标记 | 含义 | 典型来源 |
|---|---|---|
| A | 原始事实源 | 代码、测试、`rag_api/settings.py`、`.env.example`、`eval/output/*.json`、实际命令结果 |
| B | 现行派生说明 | `README.md`、`PROJECT_NOTES.md`；引用 A，不另立数字 |
| H | 历史/过程/叙事 | `P0_OPTIMIZATION_NOTES.md`、`LESSONS_LEARNED.md`；旧数字仅作历史语境 |
| C | 冻结检索语料 | `docs/`；只作检索来源，不反映当前实现 |
| L | 本地未入库 | `CLAUDE.md`、`INTERVIEW_DRILL.md`（均已 gitignore） |

## 2. 文件角色

| 文件 | 读它解决什么 | 入库 | 等级 |
|---|---|---|---|
| [README.md](./README.md) | 对外架构、接口、启动、评估摘要、已知不足 | 是 | B |
| [PROJECT_NOTES.md](./PROJECT_NOTES.md) | 面试全景、原理串讲、高频问答与数字摘要 | 是 | B/H |
| [P0_OPTIMIZATION_NOTES.md](./P0_OPTIMIZATION_NOTES.md) | P0–P10 迭代过程、问题分析、验证证据与负结果 | 是 | H |
| [LESSONS_LEARNED.md](./LESSONS_LEARNED.md) | 踩坑故事、分析过程、面试主线 | 是 | H |
| [CLAUDE.md](./CLAUDE.md) | 本地 AI 协作约定、目录/命令、修改红线 | 否 | L |
| [INTERVIEW_DRILL.md](./INTERVIEW_DRILL.md) | 闭卷自测题、追问链 | 否 | L |
| `docs/` | 冻结 RAG 检索语料 | 是 | C |

## 3. 主题定位

| 主题 | 等级/状态 | 权威位置（先看） | 入口 | 关键词 |
|---|---|---|---|---|
| 架构与数据流 | A/B 现行 | [rag_core/](./rag_core/)、[rag_api/api_agent.py](./rag_api/api_agent.py) | README.md、PROJECT_NOTES.md | Agent、MCP、RAG、SSE |
| 接口/鉴权/限流 | A/B 现行 | [rag_api/api_agent.py](./rag_api/api_agent.py)、[tests/](./tests/) | README.md §接口 | API Key、Redis、429、SSE |
| 检索/精排/门控/缓存 | A/B 现行 | [rag_core/search.py](./rag_core/search.py)、[tests/](./tests/)、[eval/output/](./eval/output/) | README.md §RAG 评估 | hybrid_search、RRF、rerank、门控 |
| 评估结果与阈值 | A 现行 | [eval/output/](./eval/output/)、[eval/](./eval/) | README.md §RAG 评估 | recall、chunk、source、judge、bootstrap |
| 多轮记忆与改写 | A/B 现行 | [rag_api/api_agent.py](./rag_api/api_agent.py)、[rag_core/query_rewrite.py](./rag_core/query_rewrite.py)、[rag_core/checkpointing.py](./rag_core/checkpointing.py) | README.md、PROJECT_NOTES.md | thread_id、checkpointer、rewrite |
| 配置与默认值 | A 现行 | [rag_api/settings.py](./rag_api/settings.py)、[.env.example](./.env.example) | CLAUDE.md §关键设计 | 环境变量、默认值、校验 |
| 检索参数扫描/负结果 | A/H 已记录 | [eval/output/](./eval/output/)、[P0_OPTIMIZATION_NOTES.md](./P0_OPTIMIZATION_NOTES.md) | README.md 摘要 | recall_k、权重、前缀实验、负结果 |
| 部署、MCP 服务与可观测性 | A/B 现行 | [docker-compose.yml](./docker-compose.yml)、[Dockerfile](./Dockerfile)、[monitoring/](./monitoring/)、[mcp_test/mcp_rag_server.py](./mcp_test/mcp_rag_server.py) | README.md §启动/§可观测性 | Docker、MCP、Postgres、Prometheus |
| 工程门禁 | A 现行 | [tests/](./tests/)、[pyproject.toml](./pyproject.toml)、[.github/workflows/](./.github/workflows/) | CLAUDE.md §常用命令 | ruff、mypy、pytest、CI、Docker Smoke |
| 迭代过程与知识点 | H 历史 | [P0_OPTIMIZATION_NOTES.md](./P0_OPTIMIZATION_NOTES.md) | P0–P10 章节 | 问题、方案、知识点、验证 |
| 踩坑故事与面试主线 | H 叙事 | [LESSONS_LEARNED.md](./LESSONS_LEARNED.md) | 故事编号、快速索引 | 复盘、面试叙事 |
| 面试综合与高频问答 | B/H 派生 | [PROJECT_NOTES.md](./PROJECT_NOTES.md) | PROJECT_NOTES.md §十一 | 速查、口径、追问 |
| 面试闭卷自测 | L 本地 | [INTERVIEW_DRILL.md](./INTERVIEW_DRILL.md) | 28 问、附 1–3 | 闭卷自测、追问链 |

## 4. 旧口径定位（只列位置，不抄旧值）

| 主题 | 旧口径可能在哪里 | 现行以哪里为准 |
|---|---|---|
| 评估数字、阈值、检索参数 | `docs/`、PROJECT 旧章节、P0 旧章节、LESSONS 旧文 | `eval/output/*.json`、`rag_core/search.py`、`rag_api/settings.py` |
| 环境变量与默认值 | `docs/readme/`、README/CLAUDE 旧摘要 | `rag_api/settings.py`、`.env.example` |
| 测试数、mypy 模块数、CI/部署状态 | CLAUDE、INTERVIEW、README 旧摘要 | 实际命令结果、`tests/`、`.github/workflows/` |
| MCP 追踪/部署/持久化实现 | `docs/`、README/PROJECT/LESSONS 历史段 | 代码、compose、Dockerfile、现行 README |

## 5. 维护流程与命名约定

1. 代码/配置/评估变更：先更新 A 级证据，再同步 README/PROJECT/CLAUDE 的派生说明。
2. 过程记录：向 `P0_OPTIMIZATION_NOTES.md` 或 `LESSONS_LEARNED.md` 追加新章节，不改旧数字；旧结论保留并标“历史口径”。
3. 只有权威位置、入口或关键词变化时才改本索引；本索引不写具体数字。核对日期按批次更新。
4. 根目录笔记保持现有大写下划线文件名和章节编号（`P{n}`、`故事 N`）；不改名、不按日期命名。
5. 未来新增长专题（`notes/` 分册待确认后再启用）：放 `notes/<area>/<topic>.md`，主题名使用项目术语，日期写在正文头部而非文件名。
6. 提交前检查：相对链接存在；`docs/`、`faiss_index/`、`eval/output/` 无变更；`CLAUDE.md` 仍 ignored；`INTERVIEW_DRILL.md` 仍 ignored。
