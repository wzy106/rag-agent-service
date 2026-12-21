"""Regression tests for HF cache path resolution on non-root CI runners."""
import rag_core.search as search


class _PermissionDeniedPath:
    def exists(self):
        raise PermissionError(13, "Permission denied", "/root/.cache/huggingface")


def test_safe_exists_handles_permission_error():
    assert search._safe_exists(_PermissionDeniedPath()) is False


def test_resolve_hf_home_falls_back_when_root_is_inaccessible(monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setattr(search, "_safe_exists", lambda path: False)

    resolved = search._resolve_hf_home()

    assert resolved.endswith("hf_cache")


def test_resolve_hf_home_uses_user_home_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HOME", raising=False)
    fake_home = tmp_path / "home"
    cache = fake_home / ".cache" / "huggingface"
    (cache / "hub" / "models--BAAI--bge-small-zh-v1.5").mkdir(parents=True)
    monkeypatch.setattr(search.Path, "home", classmethod(lambda cls: fake_home))
    # 模拟仓库 hf_cache / 容器挂载目录都不存在（或为空），只保留用户 HOME 缓存
    monkeypatch.setattr(search, "_safe_has_entries", lambda path: path == cache)

    assert search._resolve_hf_home() == str(cache)


def test_hf_home_candidate_priority(monkeypatch, tmp_path):
    """容器挂载点 > 仓库 hf_cache > 用户 HOME 缓存 > /root（本地部分模型不抢优先级）。"""
    monkeypatch.delenv("HF_HOME", raising=False)
    fake_home = tmp_path / "home"
    monkeypatch.setattr(search.Path, "home", classmethod(lambda cls: fake_home))
    candidates = search._hf_home_candidates()
    names = [str(p) for p in candidates]
    assert names[0] == str(search.Path("/home/app/.cache/huggingface"))
    assert names[1].endswith("hf_cache")
    assert names[2] == str(fake_home / ".cache" / "huggingface")
    assert names[3] == str(search.Path("/root/.cache/huggingface"))


def test_resolve_hf_home_skips_empty_home_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HOME", raising=False)
    fake_home = tmp_path / "home"
    (fake_home / ".cache" / "huggingface").mkdir(parents=True)  # 空目录（比如未挂载 volume）
    monkeypatch.setattr(search.Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(search, "_safe_exists", lambda path: False)

    assert search._resolve_hf_home().endswith("hf_cache")
