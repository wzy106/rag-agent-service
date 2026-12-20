"""Document loading and FAISS index construction.

The splitter parameters are intentionally unchanged from the original inline
implementation in mcp_test/mcp_rag_server.py: only metadata is added.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_core.chunking import enrich_chunks

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
SEPARATORS = ["\n\n", "\n", "。", "！", "？", " ", ""]
MANIFEST_FILE = "index_manifest.json"


def _markdown_files(docs_dir: Path) -> list[Path]:
    """按 POSIX 相对路径排序：避免 Windows(PosixPath 大小写排序差异) 导致指纹/切分顺序不一致。"""
    return sorted(docs_dir.rglob("*.md"), key=lambda p: p.relative_to(docs_dir).as_posix())


def docs_fingerprint(docs_dir: str | Path) -> str:
    """docs/ 全量内容的确定性指纹（相对路径 + 原文），用于检测索引漂移。

    统一把 CRLF/CR 归一为 LF 再哈希：Windows 检出（git autocrlf）与 Linux CI
    检出的字节不同，但内容语义相同，不能用换行差异触发误报。
    """
    docs_dir = Path(docs_dir)
    digest = hashlib.sha256()
    for md_file in _markdown_files(docs_dir):
        rel_path = md_file.relative_to(docs_dir).as_posix()
        content = md_file.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        digest.update(rel_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(content)
        digest.update(b"\0")
    return digest.hexdigest()


def build_manifest(
    docs_dir: str | Path,
    embedding_model: str,
    chunk_count: int | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "docs_fingerprint": docs_fingerprint(docs_dir),
        "embedding_model": embedding_model,
    }
    if chunk_count is not None:
        manifest["chunk_count"] = int(chunk_count)
    return manifest


def write_manifest(index_dir: str | Path, manifest: dict[str, Any]) -> None:
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_manifest(index_dir: str | Path) -> dict[str, Any] | None:
    manifest_path = Path(index_dir) / MANIFEST_FILE
    if not manifest_path.exists():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def index_is_fresh(
    index_dir: str | Path,
    docs_dir: str | Path,
    embedding_model: str,
) -> bool:
    """索引 manifest 与当前 docs、embedding 模型是否一致。"""
    manifest = read_manifest(index_dir)
    if not manifest:
        return False
    if manifest.get("embedding_model") != embedding_model:
        return False
    return manifest.get("docs_fingerprint") == docs_fingerprint(docs_dir)


def load_documents(docs_dir: str | Path) -> list[Document]:
    docs_dir = Path(docs_dir)
    documents: list[Document] = []
    for md_file in _markdown_files(docs_dir):
        text = md_file.read_text(encoding="utf-8")
        rel_path = md_file.relative_to(docs_dir).as_posix()
        documents.append(Document(page_content=text, metadata={"source": rel_path}))
    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=SEPARATORS,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    docs_by_source = {doc.metadata["source"]: doc.page_content for doc in documents}
    return enrich_chunks(chunks, docs_by_source)


def build_vectorstore(docs_dir: str | Path, embedding: Embeddings) -> FAISS:
    documents = load_documents(docs_dir)
    chunks = split_documents(documents)
    return FAISS.from_documents(chunks, embedding)


def ensure_index(index_dir: str | Path, docs_dir: str | Path, embedding: Embeddings) -> FAISS:
    """加载索引；若 docs 指纹 / embedding 模型与 manifest 不一致则重建。

    索引文件存在且 manifest 匹配、但实际加载失败（文件损坏/版本不兼容）时
    也自动重建，而不是让服务启动直接崩溃。
    """
    index_dir = Path(index_dir)
    model_name = getattr(embedding, "model_name", "unknown")
    has_index = (
        (index_dir / "index.faiss").exists()
        and (index_dir / "index.pkl").exists()
    )
    if has_index and index_is_fresh(index_dir, docs_dir, model_name):
        try:
            return FAISS.load_local(
                str(index_dir),
                embedding,
                allow_dangerous_deserialization=True,
            )
        except Exception as e:
            print(
                f"[索引] 加载失败（{type(e).__name__}: {e}），自动重建索引",
                file=sys.stderr,
            )
    vectorstore = build_vectorstore(docs_dir, embedding)
    chunk_count = len(vectorstore.index_to_docstore_id)
    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))
    write_manifest(index_dir, build_manifest(docs_dir, model_name, chunk_count))
    return vectorstore
