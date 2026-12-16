# P0 问题修复笔记：从「能跑」到「像样」

> 本文记录一次针对项目的 P0（最高优先级）修复：每个问题都按
> **哪里坏了 → 为什么坏 → 怎么修 → 涉及什么知识点 → 怎么验证** 的顺序展开。
> 修复后单元测试从 41 个增加到 55 个，全部通过：

```bash
pytest -m "not integration" -q
# 55 passed, 4 deselected
```

> 说明：笔记放在项目根目录而不是 `docs/`，因为 `docs/` 是 RAG 知识库语料，
> 改动它会导致提交的 FAISS 索引与文档不一致（CI 的 `test_index_consistency` 会失败），
> 还会改变评估集对应关系。这篇笔记属于工程记录，不进检索语料。

---

## 一、总览

| # | 问题 | 现象一句话 | 修复文件 | 核心知识点 |
|---|---|---|---|---|
| 1 | SSE 是「假流式」 | 不调工具时回答要等模型全部生成完才一次性吐出 | `rag_api/api_agent.py` | SSE、流式语义、LangChain content blocks |
| 2 | 同步 I/O 卡死事件循环 | 一次慢 Redis/MySQL 能拖住所有并发请求 | `rag_api/api_agent.py` | asyncio 事件循环、线程卸载、超时 |
| 3 | 限流可能永久拉黑租户 | `INCR` 和 `EXPIRE` 之间崩溃，key 永不过期 | `rag_api/api_agent.py` | Redis 原子性、Lua 脚本、fail-open |
| 4 | MCP 子进程挂了只能重启 | 子进程一死，后续请求全部 500 | `rag_api/api_agent.py` | MCP 生命周期、代理模式、自动重建 |
| 5 | 默认密钥静默可用 | 生产忘配 key 也能用公开默认 key 启动 | `rag_api/api_agent.py` | fail-closed、安全默认值 |
| 6 | Compose 密码不一致 | 改了 `.env` 的密码，API 连不上 MySQL | `docker-compose.yml` | Compose 变量插值 vs env_file |
| 7 | 输入没有边界 | 超长 / 空白消息直接进模型和数据库 | `rag_api/api_agent.py` | Pydantic 校验、边界防护 |
| 8 | 多轮记忆无限膨胀 | 历史越聊越长，token、延迟、DB 只增不减 | `rag_api/api_agent.py` | 上下文窗口、摘要中间件 |
| 9 | 细节：排序不确定 / 吞异常 | 同秒消息顺序乱；MySQL 错误被静默忽略 | `rag_api/api_agent.py` | SQL 稳定排序、精确捕获 | 

---

## 二、逐项详解

### 1. SSE 是「假流式」：等全部生成完才一次性吐出

#### 哪里坏了

旧代码在 `chat_stream` 里维护了一个 `saw_tool` 布尔状态机：

```python
saw_tool = False
pending = []
async for chunk in agent.astream(..., stream_mode="messages"):
    msg_chunk, metadata = chunk
    if msg_chunk.type == "tool":
        saw_tool = True
        pending = []
        continue
    if saw_tool:
        yield ...              # 只有调过工具之后的文字才实时吐
    else:
        pending.append(msg_chunk.content)   # 调工具前的文字全攒着
```

看起来没问题，实际上有 3 个 bug：

1. **模型直接回答（不调工具）时完全不流式**：所有 token 都进了 `pending`，
   循环结束才一次性 `for text in pending: yield`。用户盯着空屏等完整答案出来。
2. **工具调用前的说明文字会被丢弃**：一旦遇到 `tool` 消息，`pending = []` 把话说了一半的文本清空了。
3. **content 可能是列表**：LangChain 1.x 的 `msg_chunk.content` 可能是 content blocks
   （`[{"type": "text", "text": "..."}]`），`full_answer += msg_chunk.content` 会直接 `TypeError`。

#### 通俗理解

SSE 的意义在于「边做菜边上菜」：第一个字生成出来就应该送到用户屏幕上。
旧代码像服务员先把所有菜端进后厨挡板后面，等客人点了 10 道菜才一次性端出来——名义上是流式，实际体验是批处理。

#### 怎么修

把「消息流 → 回答文本流」抽成独立函数 `iter_answer_text`，不再依赖“有没有调过工具”：

```python
async def iter_answer_text(agent, message: str, config: dict):
    async for msg_chunk, _metadata in agent.astream(
        {"messages": [{"role": "user", "content": message}]},
        config=config,
        stream_mode="messages",
    ):
        # 工具返回的内容不是给用户看的回答
        if getattr(msg_chunk, "type", None) == "tool":
            continue
        # 工具调用参数增量（tool call chunks）也不是回答
        if getattr(msg_chunk, "tool_call_chunks", None):
            continue
        text = _chunk_text(getattr(msg_chunk, "content", ""))
        if text:
            yield text
```

`_chunk_text` 统一处理字符串和 content blocks 列表：

```python
def _chunk_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""
```

另外给 SSE 响应补上反代相关响应头：

```python
return StreamingResponse(
    event_generator(),
    media_type="text/event-stream",
    headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",   # 防止 nginx 等反向代理缓冲整个响应
    },
)
```

#### 涉及的知识点

- **SSE 协议格式**：每条事件以 `data: <内容>\n\n` 结束，双换行是帧分隔符；
  流式响应必须是 `text/event-stream`。`data: [DONE]` 是常见的结束标记。
- **流式的真实含义**：不是“接口返回一个长字符串”，而是**首字节时间（TTFT）**
  和**渐进式到达**。把结果攒到最后一次性 flush，等于没有流式。
- **反向代理缓冲**：nginx 默认会缓冲上游响应，需要 `X-Accel-Buffering: no`
  或关闭 `proxy_buffering`，否则流式会被代理“攒”成大块。
- **LangChain 1.x 消息内容形态**：`content` 可能是 `str`，也可能是 content blocks 列表；
  写通用处理函数是必要的防御。
- **`stream_mode="messages"`**：LangGraph 的 `agent.astream` 会产出
  `(message_chunk, metadata)` 元组；`ToolMessage.type == "tool"`，
  AI 消息的工具调用增量体现在 `tool_call_chunks`。
- **不要用布尔状态机耦合输出逻辑**：输出“什么算回答”应该看**消息语义**，
  而不是“是否发生过工具调用”这种间接状态。

#### 怎么验证

新增 `tests/test_stream.py`：

- `test_direct_answer_streams_progressively`：假 Agent 每产出一个 chunk，
  断言只消费 1 个源 chunk 就已经产出第一段文本，证明不是结束后统一刷出。
- `test_tool_messages_and_tool_call_chunks_are_filtered`：工具消息和工具调用增量被过滤。
- `test_content_blocks_are_normalized`：列表形态 content 被正确拼接。
- HTTP 层测试验证 SSE 帧顺序、`[DONE]`、错误帧不泄漏内部信息、响应头生效。

---

### 2. 同步 I/O 卡死 async 事件循环

#### 哪里坏了

`/chat`、`/chat/stream` 都是 `async def` 端点，但内部直接调用：

- `redis.Redis(...).incr()` / `.expire()`：**同步** Redis 客户端，超时配置 2 秒；
- `pymysql.connect(...)`：**同步** MySQL 客户端，且 `_connect()` 没有设置任何超时；
- 一次请求调用 `save_conversation` 两次：新建两个连接、两次提交。

#### 通俗理解

asyncio 的事件循环像**只有一条车道的收费站**。所有请求都是这条车道上的车，
每辆车都必须快速让出车道（遇到 `await` 才会让下一辆走）。
同步网络 I/O 不 `await`，相当于一辆车停在窗口前等对方找零——后面所有车全部堵死。
最糟糕的是 `_connect()` 没设超时：对方网络不通时，这辆车可能永远停在那里。

#### 怎么修

1. Redis 换异步客户端：`from redis import asyncio as aioredis`，
   `rate_limit` 改成 `async def`，端点里 `await rate_limit(principal)`。
2. MySQL 保留 pymysql（暂不换驱动），但做三件事：
   - `_connect()` 增加 `connect_timeout=5, read_timeout=10, write_timeout=10`；
   - 两条消息合并成一次连接、一个事务、一条多行 INSERT：

```python
def save_exchange(owner: str, thread_id: str, user_message: str, ai_message: str):
    conn = _connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO conversations (owner, thread_id, role, content) "
                "VALUES (%s, %s, %s, %s), (%s, %s, %s, %s)",
                (owner, thread_id, "human", user_message,
                 owner, thread_id, "ai", ai_message),
            )
        conn.commit()
    finally:
        conn.close()
```

   - 在 async 路径通过 `await asyncio.to_thread(save_exchange, ...)` 丢到线程池执行；
     `ensure_table` 在 lifespan 里同样用 `asyncio.to_thread`。

3. lifespan 关闭阶段调用 `_close_redis()` 释放异步客户端（`aclose()`）。

#### 涉及的知识点

- **事件循环与协作式调度**：async 函数只有运行到 `await` 才会让出控制权；
  同步阻塞调用会独占整个线程，阻塞**所有**协程。
- **`asyncio.to_thread`**：把同步函数提交到默认线程池执行，事件循环可以去处理别的请求。
  它适合“没有异步驱动、调用不频繁”的场景（如这里每请求一次写入）。
  真正的生产解是 `aiomysql` / SQLAlchemy async + 连接池，避免每请求建连的开销。
- **超时是分布式系统里的安全带**：所有外部依赖（Redis、MySQL、LLM、MCP）
  都必须显式设置连接/读写超时。没有超时的网络调用等于没有耗尽时间的等待。
- **合并写入**：两条 INSERT 合并为一条多行 INSERT，减少一次网络往返，
  同时放在同一个事务里保证成对写入（不会出现只有 human 没有 ai 的半截记录）。

> 备注：当前仍是 `to_thread` + 每请求新建连接；下一步 P1 再升级连接池/异步驱动。
> 但事件循环被同步调用堵死这个 P0 风险已经解除。

---

### 3. 限流器可能把一个租户永久拉黑

#### 哪里坏了

旧实现：

```python
current = r.incr(redis_key)
if current == 1:
    r.expire(redis_key, 60)
if current > RATE_LIMIT_PER_MINUTE:
    raise HTTPException(status_code=429, ...)
```

问题在于 `INCR` 和 `EXPIRE` 是两条独立命令。如果进程恰好在这两条命令之间崩溃/被杀：

- key 已经存在，计数为 1；
- `EXPIRE` 没执行，key 的 TTL 是 `-1`（永不过期）；
- 之后每次请求 `INCR` 都让计数继续涨，超过 20 后**这个租户永远收到 429**。

另外旧实现还有两个小问题：429 没有 `Retry-After`；同步 Redis 阻塞事件循环（问题 2 已覆盖）。

#### 通俗理解

这就像打卡机记录“你迟到了 1 次”，但没安排“下个月清零”。
如果负责贴清零通知的人刚好晕倒没贴上，你 1 次迟到会永远挂在头上。

#### 怎么修

用 Lua 脚本让「计数 + 首次设置过期时间 + 返回 TTL」在 Redis 单线程里原子执行：

```lua
local current = redis.call('INCR', KEYS[1])
local ttl = redis.call('TTL', KEYS[1])
if current == 1 or ttl < 0 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
    ttl = tonumber(ARGV[1])
end
return {current, ttl}
```

```python
async def rate_limit(principal: str):
    try:
        r = _get_redis()
        current, ttl = await r.eval(
            _RATE_LIMIT_LUA, 1, f"rate:{principal}", RATE_LIMIT_WINDOW_SECONDS
        )
        if int(current) > RATE_LIMIT_PER_MINUTE:
            raise HTTPException(
                status_code=429,
                detail=f"请求过于频繁，每分钟最多 {RATE_LIMIT_PER_MINUTE} 次，请稍后再试",
                headers={"Retry-After": str(max(int(ttl), 1))},
            )
    except HTTPException:
        raise
    except RedisError as e:
        print(f"[限流] Redis 不可用，放行：{type(e).__name__}: {e}")
```

注意 `if current == 1 or ttl < 0`：`ttl < 0` 顺手修复了历史脏 key（已经丢了过期时间的），
下次访问时自动补上 TTL，实现**自愈**。

#### 涉及的知识点

- **原子性与竞态条件**：多命令序列在崩溃/并发下可能只执行一半。
  Redis 的 Lua 脚本在单线程中整体执行，不会被其他命令插入，是经典的原子操作方案
  （其他方案：`MULTI/EXEC` 事务、`SET key 1 EX 60 NX` + 单独计数等）。
- **固定窗口限流**：窗口内先到先得，边界处可能出现 2 倍突发；
  更平滑的方案是滑动窗口/令牌桶，但固定窗口实现简单、够用。
- **fail-open 的取舍**：Redis 挂了时限流放行，因为限流只是保护措施，
  不能成为新的单点故障。对应地，如果业务要求强安全（如计费），就要选择 fail-closed 并降级提示。
- **`Retry-After` 响应头**：HTTP 语义上告诉客户端多久后可以重试，
  比让客户端盲目重试更友好。
- **Redis 中 `TTL` 返回 -1** 表示 key 永久存在，**-2** 表示 key 不存在。

#### 怎么验证

- 假 Redis 实现 `async def eval(...)`，测试配额内放行、超限 429、`Retry-After: 60`；
- 不同租户配额隔离；
- Redis 抛 `ConnectionError` 时 fail-open 不抛异常；
- 限流 key 不含原始 API key（不泄漏密钥）。

---

### 4. MCP 子进程挂了，服务就得重启

#### 哪里坏了

`lifespan` 里只做了一次：

```python
async with client.session("rag") as session:
    tools = await load_mcp_tools(session)
    agent = create_agent(..., tools=tools, ...)
    yield
```

session 绑定在 `agent.tools` 上。MCP Server 是 stdio 子进程，
如果它崩溃、被系统杀掉，或者某次调用触发 `read_timeout_seconds=60`：

- 旧 session 的管道已断，但没有任何代码重建它；
- 后续所有 `/chat`、`/chat/stream` 都 500，只能重启服务恢复。

#### 通俗理解

餐厅只有一个传菜员（MCP 子进程），开业时叫来一次。
如果传菜员中途晕倒，厨房（Agent）还在，但再也没人能去后厨拿菜；
所有人只能干等，除非把整个餐厅关掉重开（重启服务）。

#### 怎么修

引入 `McpSessionManager` + **代理工具**：

- Manager 持有当前 session 的上下文管理器和工具字典，用 `asyncio.Lock` 串行化重连；
- `as_langchain_tools()` 用 `StructuredTool.from_function` 创建**代理工具**，
  `name / description / args_schema` 与原 MCP 工具完全一致（模型看到的工具清单不变），
  但调用时转发给 `manager.call`，动态取当前 session 的工具；
- `call` 失败时打印日志、重建 session 并重试一次；
- 关闭时 `wait_for(__aexit__, timeout=5)` 防止死子进程卡住关闭流程。

```python
class McpSessionManager:
    async def call(self, name: str, args: dict):
        tool = self._get(name)
        try:
            return await tool.ainvoke(args)
        except Exception as e:
            print(f"[MCP] 工具 {name} 调用失败，重建 session 后重试一次：{type(e).__name__}: {e}")
            await self.reconnect()
            return await self._get(name).ainvoke(args)

    def as_langchain_tools(self) -> list[StructuredTool]:
        proxies = []
        for name, tool in self._tools.items():
            async def _call(_name=name, **kwargs):
                return await self.call(_name, kwargs)
            proxies.append(
                StructuredTool.from_function(
                    coroutine=_call,
                    name=tool.name,
                    description=tool.description or tool.name,
                    args_schema=tool.args_schema,
                )
            )
        return proxies
```

#### 涉及的知识点

- **stdio 传输的进程生命周期**：MCP stdio 模式下客户端 spawn 子进程，靠管道通信；
  子进程退出/管道断开后，旧 session 不可恢复，必须重新 spawn。
- **手动管理异步上下文管理器**：`cm.__aenter__()` / `cm.__aexit__()` 可以把
  `async with` 的生命周期拆开，托管到长生命周期对象里。
- **代理模式（Proxy）**：Agent 持有的工具对象保持不变（schema 稳定），
  内部指向的 session 可变。这解耦了“工具定义”与“运行时连接”。
- **`asyncio.Lock` 防止惊群重连**：并发请求同时失败时，串行化重建，
  避免同时 spawn 多个子进程、重复加载模型。
- **重试的边界**：这里只读检索工具重试一次是安全的；如果未来接入有副作用的工具，
  应只对传输层错误重试，并引入幂等键。
- **优雅关闭**：关闭子进程可能卡住（子进程已死但 `__aexit__` 等待响应），
  用 `asyncio.wait_for` 设上限。

#### 怎么验证

`tests/test_stream.py` 中的 `test_mcp_manager_rebuilds_session_and_retries`：
假客户端第一次 session 里的工具抛异常，断言 manager 重连了一次，
第二次调用返回 `ok:MMR`，且客户端总共被打开 2 次 session。

---

### 5. 默认 API Key：门没锁，钥匙还挂在门上

#### 哪里坏了

旧代码：

```python
_RAW_KEYS = os.getenv("API_KEYS") or os.getenv("API_KEY", "dev-key-change-me")
```

如果生产部署忘了配环境变量，服务会**静默使用公开的默认 key** 正常启动，
任何知道 `dev-key-change-me` 的人都能调用接口。

#### 通俗理解

保险柜出厂带一把通用钥匙，说明书上写着“请务必换锁”，
但程序不会拒绝用通用钥匙开门。正确的做法是：生产环境下，没换锁就**拒绝营业**。

#### 怎么修

引入 `APP_ENV`，区分开发和生产：

```python
DEFAULT_API_KEY = "dev-key-change-me"
_APP_ENV = os.getenv("APP_ENV", "development").lower()
_ALLOW_INSECURE_DEFAULTS = _APP_ENV in ("dev", "development", "test")

def _load_api_keys() -> list[str]:
    raw = os.getenv("API_KEYS") or os.getenv("API_KEY")
    if not raw:
        if not _ALLOW_INSECURE_DEFAULTS:
            raise RuntimeError("生产环境必须显式配置 API_KEY 或 API_KEYS")
        raw = DEFAULT_API_KEY
        print("[启动] 警告：未配置 API_KEY，使用开发默认 key（仅限本地开发）")
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    if not keys:
        raise RuntimeError("API_KEY / API_KEYS 不能为空")
    if not _ALLOW_INSECURE_DEFAULTS and DEFAULT_API_KEY in keys:
        raise RuntimeError("生产环境禁止使用默认 API key（dev-key-change-me）")
    return keys
```

`docker-compose.yml` 增加 `APP_ENV=${APP_ENV:-development}`，`.env.example` 与 README 同步说明。

#### 涉及的知识点

- **fail-closed vs fail-open**：安全相关配置的错误处理要 fail-closed（拒绝启动/拒绝请求）；
  可用性相关的保护（如限流 Redis）才适合 fail-open。两者方向相反，按“出错的后果”选择。
- **安全默认值**：默认值应该是安全的；开发便利用显式开关（`APP_ENV`）解锁。
- **启动期配置校验**：配置错误在启动时暴露比运行时才发现好；
  当前 `_load_api_keys` 在模块导入时执行，测试里必须在 import 之前设置环境变量（见 `tests/conftest.py` 的注释）。
- **进阶方向**：用 `pydantic-settings` 统一配置模型、启动时校验并打印脱敏配置；
  密钥轮换目前需要重启（模块级读取），未来可改为从配置中心/密钥管理动态加载。

---

### 6. Docker Compose 改了密码反而连不上

#### 哪里坏了

`docker-compose.yml` 里 MySQL 硬编码：

```yaml
environment:
  MYSQL_ROOT_PASSWORD: root123
```

但 README 让用户在 `.env` 设置 `MYSQL_PASSWORD`，`agent-api` 通过 `env_file: .env`
读到的是**新密码**，而 MySQL 容器初始化仍用 `root123`——一改 `.env` 密码，API 直接认证失败。

#### 通俗理解

你在门口告示写“今天门禁密码改成 8888”（`.env`），
结果锁匠给门装密码时看的是自己小本本上的“1234”（硬编码）。两边各说各话。

#### 怎么修

```yaml
environment:
  # 与宿主机 .env 的 MYSQL_PASSWORD 保持一致，避免改了密码后 API 连不上
  MYSQL_ROOT_PASSWORD: ${MYSQL_PASSWORD:-root123}
  MYSQL_DATABASE: agent
```

#### 涉及的知识点

- **Compose 变量插值 vs env_file**：`${VAR}` 插值的来源是 shell 环境和项目目录的 `.env`
  文件；`env_file` 是把变量注入**容器内部**的运行时环境，不参与 compose 文件自身的插值。
  两者别混淆。
- **默认值语法**：`${MYSQL_PASSWORD:-root123}` 未设置或为空时用 `root123`，兼容本地快速启动。
- 验证方法：`docker compose config` 可打印最终解析结果，改完后先检查渲染后的值。
- **注意**：MySQL 只在数据卷为空时用 `MYSQL_ROOT_PASSWORD` 初始化；
  已有 `mysql_data` 卷时改密码需要进库 `ALTER USER` 或清理卷（本地开发可 `docker compose down -v`）。

---

### 7. 输入没有边界

#### 哪里坏了

```python
class ChatRequest(BaseModel):
    message: str
    thread_id: ThreadId
```

`message` 没有长度/空白约束：可以传 100 万字、可以传 `"   "`，
直接进入 Agent 上下文和 MySQL。超长输入会放大 token 成本、延迟，甚至拖垮模型侧。

#### 怎么修

用 Pydantic v2 的 `StringConstraints` 做边界校验：

```python
MAX_MESSAGE_CHARS = int(os.getenv("MAX_MESSAGE_CHARS", "8000"))

ThreadId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=48)]
Message = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE_CHARS)]

class ChatRequest(BaseModel):
    message: Message
    thread_id: ThreadId
```

`/history` 的查询参数也加约束：

```python
def get_history(
    thread_id: Annotated[str, Query(min_length=1, max_length=48)],
    limit: int = 20,
    principal: str = Depends(verify_key),
):
```

统一 `StreamRequest` 为 `ChatRequest`（原来两个模型重复定义）。

#### 涉及的知识点

- **Pydantic v2 `StringConstraints`**：`strip_whitespace` 先去除首尾空白，
  再校验最小/最大长度，所以 `"   "` 会被判定为空串并返回 422。
- **API 边界校验**：所有外部输入在进入业务逻辑前应校验（长度、格式、范围），
  这是防止拒绝服务（DoS）和成本放大的第一道防线。
- **FastAPI 422**：Pydantic 校验失败由 FastAPI 自动映射为 422 Unprocessable Entity，
  比 500 更准确。

---

### 8. 多轮记忆无限膨胀

#### 哪里坏了

LangGraph checkpointer 会保存完整对话历史，每次请求把**完整历史**发给模型。
同时 `checkpoints.db` 只增不减。聊 100 轮后：

- 每次请求的输入 token 线性增长；
- 延迟和成本跟着涨；
- 内存/磁盘里的 checkpoint 持续累积。

#### 通俗理解

每次开会都把过去所有会议纪要逐字念一遍——一开始还快，
开到第 50 次会，光念纪要就要一天。正确做法是：把旧纪要浓缩成摘要，只保留最近几次发言。

#### 怎么修

在 `create_agent` 上挂 LangChain 1.x 的 `SummarizationMiddleware`：

```python
HISTORY_TRIGGER_MESSAGES = int(os.getenv("HISTORY_TRIGGER_MESSAGES", "20"))
HISTORY_KEEP_MESSAGES = int(os.getenv("HISTORY_KEEP_MESSAGES", "10"))
if HISTORY_KEEP_MESSAGES >= HISTORY_TRIGGER_MESSAGES:
    raise ValueError("HISTORY_KEEP_MESSAGES 必须小于 HISTORY_TRIGGER_MESSAGES")

agent = create_agent(
    model,
    tools=tools,
    middleware=[
        SummarizationMiddleware(
            model=model,
            trigger=("messages", HISTORY_TRIGGER_MESSAGES),
            keep=("messages", HISTORY_KEEP_MESSAGES),
        )
    ],
    checkpointer=saver,
    system_prompt=...,
)
```

达到 20 条消息时，中间件把较早历史压缩成一条摘要消息，保留最近 10 条，
且自动保证不拆散 AI/Tool 消息对；checkpoint 里存的是压缩后的状态。

#### 涉及的知识点

- **上下文窗口与成本模型**：LLM 的输入 token 是每次都要重复付费的；
  历史线性增长会让成本/延迟线性甚至更快增长，且过长的上下文会分散模型注意力。
- **LangChain/LangGraph Middleware**：`before_model` 钩子在每次调用模型前处理 state；
  `SummarizationMiddleware` 内部用 `token_counter` 判断触发条件，
  并用 `with_retry` 重试摘要生成；它注册了 transformer 把摘要模型的输出
  从 `run.messages` 和流式消息中过滤掉，避免用户看到“摘要过程”的 token。
- **摘要 vs 滑窗裁剪**：滑窗（直接删旧消息）便宜但丢信息；摘要会多一次 LLM 调用，
  但保留语义。两者可以按场景组合，触发阈值和保留窗口需要配合业务调。
- **剩余问题**：checkpointer 文件中过期线程的清理还没做（P1）；
  以及摘要本身也是一次模型调用，成本要纳入预算。

---

### 9. 两个顺手修掉的小坑

#### 9.1 `/history` 同秒内顺序不确定

旧 SQL：`ORDER BY created_at DESC`。`created_at` 是秒级 TIMESTAMP，
同一秒写入的 `human` 和 `ai` 两条记录谁先谁后没有保证。

```sql
-- 修复后
ORDER BY id DESC LIMIT %s
```

**知识点**：排序键必须能唯一确定顺序；时间精度不够时用自增主键做 tie-breaker。
分页场景同样需要 `(created_at, id)` 稳定排序，否则翻页会重复/漏数据。

#### 9.2 `ensure_table` 吞掉所有 OperationalError

旧代码：

```python
try:
    cur.execute(ddl)
except pymysql.err.OperationalError:
    pass
```

补列时忽略“列/索引已存在”是合理的（MySQL 错误码 1060/1061），
但连接断开、权限不足也是 `OperationalError`，被静默吞掉只会让问题延后爆发。

修复为只忽略幂等 DDL 错误码，其他错误必须抛出：

```python
_MYSQL_DUP_DDL_ERRORS = {1060, 1061}

try:
    cur.execute(ddl)
except pymysql.err.OperationalError as e:
    if e.args and e.args[0] in _MYSQL_DUP_DDL_ERRORS:
        continue
    raise
```

**知识点**：异常捕获要尽可能精确；宽泛 `except` 会把真实故障伪装成“正常幂等”。

---

## 三、本次修改清单

| 文件 | 修改内容 |
|---|---|
| `rag_api/api_agent.py` | 异步 Redis + Lua 原子限流；MySQL 超时 + 合并写入 + 线程卸载；`iter_answer_text` 重写流式；`McpSessionManager` 自动重建；`APP_ENV` + fail-closed 密钥校验；输入约束；`SummarizationMiddleware`；`/history` 稳定排序；`ensure_table` 精确捕获 |
| `docker-compose.yml` | MySQL 密码改为 `${MYSQL_PASSWORD:-root123}`；增加 `APP_ENV` 传递 |
| `.env.example` | 新增 `APP_ENV`、`MAX_MESSAGE_CHARS`、记忆窗口环境变量说明 |
| `README.md` | 同步限流/记忆/MCP/流式说明，更新环境变量表与已知不足 |
| `tests/conftest.py` | 假 Redis 改为异步 `eval` |
| `tests/test_api_units.py` | 限流测试改异步；新增 `Retry-After`、生产 fail-closed 密钥测试 |
| `tests/test_stream.py` | 新增 14 个测试：流式过滤/渐进产出/content blocks、SSE 端点、输入校验、排序 SQL、MCP session 重建 |

---

## 四、验证与复现

```bash
# 只跑单元测试（不需要模型/数据库）
python -m pytest -m "not integration" -q
# 55 passed, 4 deselected
```

集成测试（需要本地模型与索引，本次未改检索逻辑，可按需回归）：

```bash
pytest -m integration
```

---

## 五、下一步（P1 预留）

这些是本次 P0 之外、已经识别但尚未处理的事项：

1. MySQL 改 `aiomysql` / SQLAlchemy async + 连接池，去掉 `to_thread` 临时方案。
2. Rerank 延迟优化：检索缓存、并发上限、ONNX/int8、`final_k=5` 实验。
3. MCP Server 拆独立 HTTP 服务，API 侧超时/重试/熔断。
4. checkpoint 过期线程清理；多 worker 部署时换 Postgres checkpointer。
5. 索引 manifest 校验、`/healthz` `/readyz`、结构化日志与指标。
6. 配置统一到 `pydantic-settings`；依赖锁定 lockfile；CI 增加 lint 与评估回归门禁。
7. SSE 协议升级：`token / tool / citation / done / error` 事件类型 + 引用来源下发。
