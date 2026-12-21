"""
公共检索模块：服务端和评估脚本共用。

- LocalEmbeddings: 封装 bge-small 本地 embedding
- load_vectorstore: 加载 FAISS 索引
- build_bm25: 构建 BM25 索引
- hybrid_search: 混合检索（向量 + BM25 + 加权 RRF），含距离阈值降级
- diverse_by_source: MMR + 按 source 去重
- rerank: 用 bge-reranker-base 精排（CrossEncoder）
- hybrid_search_with_rerank: 混合检索召回 + Rerank 精排的完整 pipeline
"""
import os
import sys
import threading
from collections import OrderedDict
from pathlib import Path

# ===== HF 环境初始化（必须在 sentence_transformers 之前）=====
def _safe_exists(path: Path) -> bool:
    """Path.exists() can raise PermissionError for /root on CI runners."""
    try:
        return path.exists()
    except OSError:
        return False


def _safe_has_entries(path: Path) -> bool:
    """目录存在且非空（权限错误/空目录都按不可用处理）。"""
    if not _safe_exists(path):
        return False
    try:
        next(path.iterdir())
        return True
    except (OSError, StopIteration):
        return False


def _hf_home_candidates() -> list[Path]:
    """候选缓存目录（按优先级）。

    容器（非 root 镜像 HOME=/home/app，compose 把 hf_cache 挂到 /home/app/.cache/huggingface）
    与本地开发（仓库 hf_cache/ 同时有 embedding + reranker）都要命中完整缓存；
    MCP stdio 子进程默认只继承安全环境变量，HF_HOME 可能丢失，因此这里显式探测路径。
    用户 HOME 缓存放仓库缓存之后：本地 ~/.cache/huggingface 可能只有部分模型。
    """
    return [
        Path("/home/app/.cache/huggingface"),
        Path(__file__).resolve().parent.parent / "hf_cache",
        Path.home() / ".cache" / "huggingface",
        Path("/root/.cache/huggingface"),
    ]


def _resolve_hf_home() -> str:
    if os.environ.get("HF_HOME"):
        return os.environ["HF_HOME"]
    for candidate in _hf_home_candidates():
        if _safe_has_entries(candidate):
            return str(candidate)
    return str(Path(__file__).resolve().parent.parent / "hf_cache")

_HF_HOME = _resolve_hf_home()
os.environ["HF_HOME"] = _HF_HOME
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import jieba
from rank_bm25 import BM25Okapi
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS

from rag_core.chunking import derive_chunk_id, normalize_content


# 向量 L2 距离阈值，超过认为不相关（bge 归一化后范围 0~2）
# 通过 eval/calibrate_distance.py 标定（2026-10-12，新语料 576 chunk）：
# 正样本 100 条 + 负样本 25 条
# 阈值 0.96 是 F1 最大点：P=0.990, R=1.000, F1=0.995
# 相比 1.0（P=0.980, R=1.000），精确率 +1%
MAX_DISTANCE = 0.96

# 默认模型和索引位置
DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_INDEX_DIR = Path(__file__).resolve().parent.parent / "faiss_index"

# Rerank 模型
RERANKER_MODEL = "BAAI/bge-reranker-base"

# ===== 检索 / 精排配置（环境变量可覆盖）=====
# 服务端和评估脚本共用同一份配置，保证"评估跑的就是部署的代码"。

# 粗排召回候选数：Rerank 耗时与候选数近似线性，候选越少越快，但会伤召回率。
# 2026-12-21 扫描（eval/retrieval_param_sweep.py，267 v3 + 40 手工留出集 + 45 负样本）：
# k=20 候选召回 77.9% / chunk any 65.5% / hard FPR 10%；
# k=30 候选召回 83.5% / chunk any 67.8%（+2.2pp，p=0.064 不显著、留出集 97.5% 无变化），
#   rerank 延迟约 1.6×，weight 0.7/0.3 仍最优；k=40 无额外 chunk 收益、hard FPR 15%、约 2× 延迟。
# 故默认保留 20（质量优先可设 RAG_RECALL_K=30，需重做阈值标定）；k=10 候选仅 68.9%。
RECALL_K = int(os.getenv("RAG_RECALL_K", "20"))
# Reranker 输入截断长度（token），越大越准也越慢。
# 基准（eval/benchmark_rerank.py，2026-12-16）：当前候选文本长度未触及 256/384/512，
# 改小 max_length 无延迟收益；torch 14 线程最快；ONNX FP32/INT8 反而更慢且 INT8 分数漂移，
# 故保持 torch 后端与 512 默认值（换后端才需要重标定 MIN_RERANK_SCORE）。
RERANK_MAX_LENGTH = int(os.getenv("RAG_RERANK_MAX_LENGTH", "512"))
# 精排开关：置 0/false/no 则跳过 Rerank，直接返回粗排 Top-k（快速降级用）。
ENABLE_RERANK = os.getenv("RAG_ENABLE_RERANK", "1").lower() not in ("0", "false", "no")
# 精排后返回多少条：漏斗分析（2026-12-16，267 条 v3）final_k=3 时 chunk_any 59.9%，
# final_k=5 时 68.9%（rerank 已对 20 候选打分，多返回几条几乎不增加计算成本）。
FINAL_K = max(1, int(os.getenv("RAG_FINAL_K", "5")))
# Rerank 并发上限：CPU 推理线程开太多会互相抢核，反而不如排队
RERANK_CONCURRENCY = max(1, int(os.getenv("RAG_RERANK_CONCURRENCY", "1")))
# 检索结果缓存条数（精确 query 缓存；0 表示关闭）
RETRIEVAL_CACHE_SIZE = max(0, int(os.getenv("RAG_RETRIEVAL_CACHE_SIZE", "256")))
# Query 侧 embedding 指令前缀（只加到 query，不加到文档索引；空字符串=关闭）。
# 2026-12-21 实验（eval/query_prefix_experiment.py → eval/output/query_prefix_v3.json）：
# 加 BGE 中文官方指令「为这个句子生成表示以用于检索相关文章：」后，v3 候选召回 77.9%→76.8%、
# 候选 source 88.8%→87.6%、正样本距离门控空结果 0.4%→3.0%（负样本距离拦截 55.6%→60.0%），
# 留出集 100%→100% → 在本语料/短问题上略降召回，默认保持空字符串。
QUERY_PREFIX = os.getenv("RAG_QUERY_PREFIX", "")


def _parse_optional_score(name: str, default: float | None) -> float | None:
    raw = os.getenv(name)
    if raw is None:
        return default
    raw = raw.strip().lower()
    if raw in ("", "off", "none", "disabled"):
        return None
    return float(raw)


# 可答性门控：reranker top-1 分数低于该阈值视为资料不足（返回空结果 → 拒答）。
# 标定（267 正 + 45 负，2026-12-16）：正样本接受率 >= 90% 的前提下负样本误放行最少；
# 0.45 时正样本接受率 90.3%、negatives 误放行 2/45（easy 0/25，hard 2/20）。
# 置空 / off 可关闭门控（仅保留向量距离阈值）。
MIN_RERANK_SCORE = _parse_optional_score("RAG_MIN_RERANK_SCORE", 0.45)


class LocalEmbeddings(Embeddings):
    def __init__(self, model_name: str = DEFAULT_MODEL, query_prefix: str | None = None):
        # 懒加载：让 rag_core.search 在没装 torch 的环境里也能被导入（单测/CI）。
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers 需要 torch；请先安装 CPU 版 torch"
            ) from exc
        # 让 HF 自己根据 HF_HOME 解析缓存路径
        self.model_name = model_name
        self.query_prefix = QUERY_PREFIX if query_prefix is None else query_prefix
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        return self.model.encode(texts).tolist()

    def embed_query(self, text):
        return self.model.encode(f"{self.query_prefix}{text}").tolist()


def load_vectorstore(index_dir=None, embedding=None):
    """加载 FAISS 索引。index_dir 和 embedding 都可选（评估脚本可复用）。"""
    if index_dir is None:
        index_dir = DEFAULT_INDEX_DIR
    if embedding is None:
        embedding = LocalEmbeddings()
    return FAISS.load_local(
        str(index_dir),
        embedding,
        allow_dangerous_deserialization=True,
    )


def doc_key(doc) -> str:
    """Stable identity for RRF maps. Never use page_content as the key."""
    return derive_chunk_id(doc)


def build_bm25(vectorstore):
    """从 vectorstore 里取出所有 chunk，构建 BM25 索引。"""
    all_docs = list(vectorstore.docstore._dict.values())
    tokenized_corpus = [list(jieba.cut(doc.page_content)) for doc in all_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, all_docs


def hybrid_search(
    query,
    vectorstore,
    bm25,
    all_docs,
    k: int = 3,
    rrf_k: int = 60,
    vector_weight: float = 0.7,
    bm25_weight: float = 0.3,
    max_distance: float = MAX_DISTANCE,
    verbose: bool = False,
    dedupe_content: bool = True,
):
    """
    混合检索：向量 + BM25 + 加权 RRF，含距离阈值降级。

    verbose=True 时打印最佳向量距离和降级信息到 stderr（服务端用）。
    """
    # 向量检索（带距离分数）
    vector_results_with_scores = vectorstore.similarity_search_with_score(query, k=k * 3)

    if not vector_results_with_scores:
        return []

    # 降级判断：最佳向量距离太大 → 认为知识库中无相关内容。
    # 已知限制：这是 top-1 单点判断，且发生在 BM25/RRF 之前；关键词强相关
    # 但向量距离大的 query 会被提前拒绝。本轮保持行为不变，仅在评估里量化。
    best_distance = vector_results_with_scores[0][1]
    if verbose:
        print(f"[RAG] 最佳向量距离: {best_distance:.4f}", file=sys.stderr)

    if best_distance > max_distance:
        if verbose:
            print(f"[RAG] 降级触发（距离 {best_distance:.4f} > {max_distance}）", file=sys.stderr)
        return []

    # 拆出文档
    vector_results = [doc for doc, _ in vector_results_with_scores]
    vector_ranks = {doc_key(doc): i for i, doc in enumerate(vector_results)}

    # BM25 检索
    tokenized_query = list(jieba.cut(query))
    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_top_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True,
    )[: k * 3]
    bm25_ranks = {doc_key(all_docs[i]): rank for rank, i in enumerate(bm25_top_indices)}

    # 加权 RRF 合并（用稳定 chunk_id 做 key，避免相同内容跨文档互相覆盖）
    all_keys = set(vector_ranks.keys()) | set(bm25_ranks.keys())
    rrf_scores = {}
    for key in all_keys:
        score = 0.0
        if key in vector_ranks:
            score += vector_weight / (rrf_k + vector_ranks[key])
        if key in bm25_ranks:
            score += bm25_weight / (rrf_k + bm25_ranks[key])
        rrf_scores[key] = score

    # 分数相同时按 chunk_id 排序，保证跨进程结果确定（避免 set 遍历顺序影响并列项）
    ranked_keys = sorted(
        rrf_scores.keys(),
        key=lambda key: (-rrf_scores[key], key),
    )
    key_to_doc = {doc_key(doc): doc for doc in all_docs}
    for doc in vector_results:
        key_to_doc.setdefault(doc_key(doc), doc)

    if not dedupe_content:
        return [key_to_doc[key] for key in ranked_keys[:k] if key in key_to_doc]

    # 相同内容只保留 RRF 排名最高的副本，继续向后取满 k 条。
    out = []
    seen = set()
    for key in ranked_keys:
        doc = key_to_doc.get(key)
        if doc is None:
            continue
        fingerprint = normalize_content(doc.page_content)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        out.append(doc)
        if len(out) == k:
            break
    return out


def diverse_by_source(query, vectorstore, k: int = 3):
    """MMR + 按 source 去重（评估脚本用）。"""
    results = vectorstore.max_marginal_relevance_search(query, k=k * 3, fetch_k=10)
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


# ============================================================
# Rerank（精排）
# ============================================================

# 懒加载：第一次调用 rerank 时才加载模型，避免 import 时拖慢启动
_reranker = None
_reranker_lock = threading.Lock()
# 限制同时进行的 Rerank 推理数量，避免多请求把 CPU 打满互相拖慢
_rerank_semaphore = threading.BoundedSemaphore(RERANK_CONCURRENCY)


def _get_reranker():
    """懒加载 CrossEncoder（双检锁，避免首次并发调用重复加载模型）。"""
    global _reranker
    if _reranker is None:
        with _reranker_lock:
            if _reranker is None:
                from sentence_transformers import CrossEncoder
                print(f"[Reranker] 加载 {RERANKER_MODEL}（max_length={RERANK_MAX_LENGTH}）...", file=sys.stderr)
                _reranker = CrossEncoder(RERANKER_MODEL, max_length=RERANK_MAX_LENGTH)
                print("[Reranker] 加载完成", file=sys.stderr)
    return _reranker


def rerank_with_scores(query: str, docs: list, top_k: int = 3, verbose: bool = False) -> list:
    """Rerank 并返回 [(doc, score), ...]，按分数降序。"""
    if not docs:
        return []

    reranker = _get_reranker()
    # CrossEncoder 输入格式：[(query, doc_content), ...]
    pairs = [(query, doc.page_content) for doc in docs]
    with _rerank_semaphore:
        scores = reranker.predict(pairs)

    # 按分数降序排序（并列按 chunk_id 稳定排序），取 top_k
    ranked = sorted(
        zip(docs, scores),
        key=lambda item: (-float(item[1]), doc_key(item[0])),
    )

    if verbose:
        print(f"[Rerank] 候选 {len(docs)} 条 → Top-{top_k}", file=sys.stderr)
        for i, (doc, score) in enumerate(ranked[:top_k], 1):
            src = doc.metadata.get("source", "?")
            print(f"  [{i}] score={float(score):.4f} source={src}", file=sys.stderr)

    return [(doc, float(score)) for doc, score in ranked[:top_k]]


def rerank(query: str, docs: list, top_k: int = 3, verbose: bool = False) -> list:
    """用 bge-reranker-base 对候选 docs 精排，返回 top_k 个文档（保留旧接口）。"""
    return [doc for doc, _ in rerank_with_scores(query, docs, top_k=top_k, verbose=verbose)]


# ===== 检索结果缓存（精确 query，LRU + 线程安全） =====
_retrieval_cache: "OrderedDict[tuple, list]" = OrderedDict()
_retrieval_cache_lock = threading.Lock()


def clear_retrieval_cache():
    with _retrieval_cache_lock:
        _retrieval_cache.clear()


def _cache_key(query, recall_k, final_k, hybrid_kwargs, min_rerank_score=None):
    return (
        query,
        recall_k,
        final_k,
        ENABLE_RERANK,
        RERANK_MAX_LENGTH,
        min_rerank_score,
        tuple(sorted((k, repr(v)) for k, v in hybrid_kwargs.items())),
    )


def _cache_get(key):
    if RETRIEVAL_CACHE_SIZE <= 0:
        return None
    with _retrieval_cache_lock:
        value = _retrieval_cache.get(key)
        if value is not None:
            _retrieval_cache.move_to_end(key)
        return value


def _cache_put(key, value):
    if RETRIEVAL_CACHE_SIZE <= 0:
        return
    with _retrieval_cache_lock:
        _retrieval_cache[key] = value
        _retrieval_cache.move_to_end(key)
        while len(_retrieval_cache) > RETRIEVAL_CACHE_SIZE:
            _retrieval_cache.popitem(last=False)


def hybrid_search_with_rerank(
    query,
    vectorstore,
    bm25,
    all_docs,
    recall_k: int | None = None,
    final_k: int | None = None,
    verbose: bool = False,
    min_rerank_score: float | None = None,
    **hybrid_kwargs,
) -> list:
    """
    混合检索 + Rerank + 可答性门控（两阶段检索），带精确 query 缓存。

    流程：
        1. 查缓存（精确 query + 配置一致才命中）
        2. hybrid_search 粗排召回 recall_k 条（默认取配置 RECALL_K），含向量距离降级
        3. rerank 精排到 final_k 条（默认取配置 FINAL_K）；ENABLE_RERANK=0 时跳过
        4. 可答性门控：reranker top-1 分数低于阈值 → 视为资料不足，返回 []
           （min_rerank_score 为 None 时用配置 MIN_RERANK_SCORE；传 0.0 可显式放行）

    参数：
        recall_k: 粗排阶段保留多少条；None 时用配置 RECALL_K
        final_k: 精排后返回多少条；None 时用配置 FINAL_K
        verbose: 是否打印中间过程到 stderr
        min_rerank_score: 可答性门控阈值；None 时用配置
        **hybrid_kwargs: 传给 hybrid_search 的其他参数（rrf_k、权重等）
    """
    if recall_k is None:
        recall_k = RECALL_K
    if final_k is None:
        final_k = FINAL_K
    threshold = MIN_RERANK_SCORE if min_rerank_score is None else min_rerank_score

    key = _cache_key(query, recall_k, final_k, hybrid_kwargs, threshold)
    cached = _cache_get(key)
    if cached is not None:
        if verbose:
            print("[检索缓存] 命中（跳过粗排与精排）", file=sys.stderr)
        return list(cached)

    # 1. 粗排：混合检索召回
    candidates = hybrid_search(
        query,
        vectorstore=vectorstore,
        bm25=bm25,
        all_docs=all_docs,
        k=recall_k,
        verbose=verbose,
        **hybrid_kwargs,
    )

    if not candidates:
        results = []
    elif not ENABLE_RERANK:
        # 2. 精排：Reranker 打分（可用 ENABLE_RERANK=0 关闭，直接返回粗排 Top-k）
        if verbose:
            print("[Rerank] 已禁用（RAG_ENABLE_RERANK=0），返回粗排 Top-k", file=sys.stderr)
        results = candidates[:final_k]
    else:
        scored = rerank_with_scores(query, candidates, top_k=final_k, verbose=verbose)
        if threshold is not None and scored and scored[0][1] < threshold:
            if verbose:
                print(
                    f"[可答性门控] 拦截（top score {scored[0][1]:.4f} < {threshold}），视为资料不足",
                    file=sys.stderr,
                )
            results = []
        else:
            results = [doc for doc, _ in scored]

    _cache_put(key, results)
    return list(results)