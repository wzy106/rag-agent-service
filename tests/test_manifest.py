"""索引 manifest（docs 指纹 + embedding 模型）的单元测试。"""
from pathlib import Path

from rag_core.ingestion import (
    MANIFEST_FILE,
    build_manifest,
    docs_fingerprint,
    index_is_fresh,
    read_manifest,
    write_manifest,
)

ROOT = Path(__file__).resolve().parent.parent


def _make_docs(root: Path, files: dict[str, str]):
    for name, content in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def test_fingerprint_changes_with_content_and_path(tmp_path):
    docs = tmp_path / "docs"
    _make_docs(docs, {"a.md": "hello", "sub/b.md": "world"})
    fp1 = docs_fingerprint(docs)

    (docs / "a.md").write_text("hello2", encoding="utf-8")
    fp2 = docs_fingerprint(docs)
    assert fp1 != fp2

    (docs / "a.md").write_text("hello", encoding="utf-8")
    assert docs_fingerprint(docs) == fp1

    (docs / "a.md").rename(docs / "c.md")
    assert docs_fingerprint(docs) != fp1


def test_fingerprint_is_line_ending_agnostic(tmp_path):
    docs_lf = tmp_path / "lf"
    docs_crlf = tmp_path / "crlf"
    docs_lf.mkdir()
    docs_crlf.mkdir()
    (docs_lf / "a.md").write_bytes(b"line1\nline2\n")
    (docs_crlf / "a.md").write_bytes(b"line1\r\nline2\r\n")
    assert docs_fingerprint(docs_lf) == docs_fingerprint(docs_crlf)


def test_manifest_roundtrip_and_freshness(tmp_path):
    docs = tmp_path / "docs"
    _make_docs(docs, {"a.md": "hello"})
    index_dir = tmp_path / "index"

    assert not index_is_fresh(index_dir, docs, "model-a")   # manifest 不存在

    write_manifest(index_dir, build_manifest(docs, "model-a", chunk_count=1))
    assert (index_dir / MANIFEST_FILE).exists()
    assert read_manifest(index_dir)["chunk_count"] == 1
    assert index_is_fresh(index_dir, docs, "model-a")
    assert not index_is_fresh(index_dir, docs, "model-b")   # 嵌入模型变了

    (docs / "a.md").write_text("changed", encoding="utf-8")
    assert not index_is_fresh(index_dir, docs, "model-a")   # 文档变了


def test_committed_manifest_matches_current_docs():
    manifest = read_manifest(ROOT / "faiss_index")
    assert manifest is not None
    assert manifest["embedding_model"] == "BAAI/bge-small-zh-v1.5"
    assert index_is_fresh(ROOT / "faiss_index", ROOT / "docs", "BAAI/bge-small-zh-v1.5")
