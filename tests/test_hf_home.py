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

    assert search._resolve_hf_home() == str(cache)


def test_resolve_hf_home_skips_empty_home_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HOME", raising=False)
    fake_home = tmp_path / "home"
    (fake_home / ".cache" / "huggingface").mkdir(parents=True)  # 空目录（比如未挂载 volume）
    monkeypatch.setattr(search.Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(search, "_safe_exists", lambda path: False)

    assert search._resolve_hf_home().endswith("hf_cache")
