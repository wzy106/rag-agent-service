"""检索缓存、Reranker 懒加载与并发限制的单元测试（不加载真实模型）。"""
import sys
import threading
import time
import types

import pytest
from langchain_core.documents import Document

from rag_core import search as s


@pytest.fixture(autouse=True)
def _clear_cache():
    s.clear_retrieval_cache()
    yield
    s.clear_retrieval_cache()


def _fake_docs(n=3):
    return [
        Document(page_content=f"doc-{i}", metadata={"source": f"{i}.md"})
        for i in range(n)
    ]


def test_retrieval_cache_avoids_recompute(monkeypatch):
    docs = _fake_docs(3)
    calls = {"hybrid": 0, "rerank": 0}

    def fake_hybrid(*args, **kwargs):
        calls["hybrid"] += 1
        return list(docs)

    def fake_rerank_with_scores(query, candidates, top_k=3, verbose=False):
        calls["rerank"] += 1
        return [(doc, 0.9 - i * 0.01) for i, doc in enumerate(candidates[:top_k])]

    monkeypatch.setattr(s, "ENABLE_RERANK", True)
    monkeypatch.setattr(s, "hybrid_search", fake_hybrid)
    monkeypatch.setattr(s, "rerank_with_scores", fake_rerank_with_scores)

    first = s.hybrid_search_with_rerank("query-1", object(), object(), object())
    second = s.hybrid_search_with_rerank("query-1", object(), object(), object())
    assert [d.page_content for d in first] == [d.page_content for d in second]
    assert (calls["hybrid"], calls["rerank"]) == (1, 1)

    # final_k 是缓存 key 的一部分：换配置必须重新算
    s.hybrid_search_with_rerank("query-1", object(), object(), object(), final_k=2)
    assert calls["hybrid"] == 2


def test_answerability_gate_rejects_low_top_score(monkeypatch):
    docs = _fake_docs(2)

    def fake_rerank_with_scores(query, candidates, top_k=3, verbose=False):
        return [(doc, 0.2 - i * 0.1) for i, doc in enumerate(candidates[:top_k])]

    monkeypatch.setattr(s, "ENABLE_RERANK", True)
    monkeypatch.setattr(s, "hybrid_search", lambda *a, **k: list(docs))
    monkeypatch.setattr(s, "rerank_with_scores", fake_rerank_with_scores)

    # top score 0.2 < 0.45 → 资料不足，返回空
    assert s.hybrid_search_with_rerank(
        "gate-low", object(), object(), object(), min_rerank_score=0.45
    ) == []
    # 调低阈值后同一 query 可通过（阈值也是缓存 key 的一部分）
    assert len(s.hybrid_search_with_rerank(
        "gate-low", object(), object(), object(), min_rerank_score=0.1
    )) == 2


def test_cache_is_bounded_lru(monkeypatch):
    monkeypatch.setattr(s, "RETRIEVAL_CACHE_SIZE", 2)
    s._cache_put(("k1",), [1])
    s._cache_put(("k2",), [2])
    s._cache_get(("k1",))          # 访问 k1，提升为最近使用
    s._cache_put(("k3",), [3])     # 应淘汰 k2

    assert s._cache_get(("k1",)) == [1]
    assert s._cache_get(("k2",)) is None
    assert s._cache_get(("k3",)) == [3]


def test_parse_optional_score_can_disable_gate(monkeypatch):
    monkeypatch.delenv("TEST_RERANK_SCORE", raising=False)
    assert s._parse_optional_score("TEST_RERANK_SCORE", 0.45) == 0.45

    monkeypatch.setenv("TEST_RERANK_SCORE", "0.3")
    assert s._parse_optional_score("TEST_RERANK_SCORE", 0.45) == 0.3

    for raw in ("off", "none", "", "disabled"):
        monkeypatch.setenv("TEST_RERANK_SCORE", raw)
        assert s._parse_optional_score("TEST_RERANK_SCORE", 0.45) is None


def test_reranker_loads_once_under_concurrency(monkeypatch):
    created = []

    class FakeCrossEncoder:
        def __init__(self, model_name, max_length=None):
            time.sleep(0.05)
            created.append(self)

    fake_module = types.SimpleNamespace(CrossEncoder=FakeCrossEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    monkeypatch.setattr(s, "_reranker", None)

    barrier = threading.Barrier(5)
    results = []

    def worker():
        barrier.wait()
        results.append(s._get_reranker())

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(created) == 1
    assert all(r is results[0] for r in results)


def test_rerank_concurrency_is_limited(monkeypatch):
    class SlowReranker:
        def __init__(self):
            self.active = 0
            self.max_active = 0
            self.lock = threading.Lock()

        def predict(self, pairs):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.1)
            with self.lock:
                self.active -= 1
            return [0.1 for _ in pairs]

    fake = SlowReranker()
    monkeypatch.setattr(s, "_reranker", fake)
    monkeypatch.setattr(s, "_rerank_semaphore", threading.BoundedSemaphore(1))

    barrier = threading.Barrier(3)

    def worker():
        barrier.wait()
        s.rerank("q", _fake_docs(2), top_k=1)

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert fake.max_active == 1


def test_local_embeddings_query_prefix(monkeypatch):
    """query 侧指令前缀只加到 query，不加到文档（不改变索引）。"""
    encoded = []

    class _Vec:
        def tolist(self):
            return [0.1, 0.2]

    class FakeModel:
        def __init__(self, model_name):
            self.model_name = model_name

        def encode(self, text):
            encoded.append(text)
            return _Vec()

    import sys as _sys
    import types as _types

    fake_module = _types.SimpleNamespace(SentenceTransformer=FakeModel)
    monkeypatch.setitem(_sys.modules, "sentence_transformers", fake_module)

    plain = s.LocalEmbeddings("fake-model", query_prefix="")
    plain.embed_query("MMR 是什么？")
    assert encoded[-1] == "MMR 是什么？"

    prefixed = s.LocalEmbeddings("fake-model", query_prefix="为这个句子生成表示以用于检索相关文章：")
    prefixed.embed_query("MMR 是什么？")
    assert encoded[-1] == "为这个句子生成表示以用于检索相关文章：MMR 是什么？"
    assert prefixed.query_prefix != ""
