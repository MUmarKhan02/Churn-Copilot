"""Tests for the model registry."""
import pytest
from sklearn.dummy import DummyClassifier

from src.churn import registry


def bundle(threshold=0.5):
    return {"model": DummyClassifier().fit([[0], [1]], [0, 1]), "threshold": threshold}


def test_first_version_is_v1_and_current(tmp_path):
    assert registry.register(tmp_path, bundle(), {}) == "v1"
    assert registry.current_version(tmp_path) == "v1"


def test_second_version_is_not_promoted_automatically(tmp_path):
    registry.register(tmp_path, bundle(), {})
    registry.register(tmp_path, bundle(0.3), {})
    assert registry.list_versions(tmp_path) == ["v1", "v2"]
    assert registry.current_version(tmp_path) == "v1"


def test_promote_and_rollback(tmp_path):
    registry.register(tmp_path, bundle(), {})
    registry.register(tmp_path, bundle(0.3), {})
    registry.promote(tmp_path, "v2")
    assert registry.current_version(tmp_path) == "v2"
    registry.promote(tmp_path, "v1")
    assert registry.current_version(tmp_path) == "v1"


def test_unknown_version_cannot_be_promoted(tmp_path):
    registry.register(tmp_path, bundle(), {})
    with pytest.raises(ValueError):
        registry.promote(tmp_path, "v9")


def test_versions_sort_by_number_not_by_text(tmp_path):
    for _ in range(10):
        registry.register(tmp_path, bundle(), {})
    assert registry.list_versions(tmp_path)[-1] == "v10"


def test_changed_file_is_refused(tmp_path):
    registry.register(tmp_path, bundle(), {})
    with open(tmp_path / "v1" / "model.joblib", "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="checksum"):
        registry.load(tmp_path)


def test_load_returns_model_and_metadata(tmp_path):
    registry.register(tmp_path, bundle(0.3), {"a": 1}, notes="hello")
    loaded, meta = registry.load(tmp_path)
    assert loaded["threshold"] == 0.3 and meta["metrics"] == {"a": 1} and meta["notes"] == "hello"


def test_environment_warnings(tmp_path):
    registry.register(tmp_path, bundle(), {})
    _, meta = registry.load(tmp_path)
    assert registry.env_warnings(meta) == []
    meta["sklearn"] = "0.0.1"
    assert "sklearn" in registry.env_warnings(meta)[0]


def test_empty_registry_has_no_current_version(tmp_path):
    with pytest.raises(FileNotFoundError):
        registry.current_version(tmp_path)
