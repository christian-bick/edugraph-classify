"""Offline tests for the directory passed to the K–12 predictor build."""
import hashlib
from pathlib import Path

import pytest

from verify_k12 import REPOSITORY, REQUIRED, verify

REVISION = "3" * 40


@pytest.fixture
def release(tmp_path):
    files = {}
    for name in REQUIRED:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = path.name.encode()
        path.write_bytes(data)
        files[name] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return tmp_path, {"repository": REPOSITORY, "revision": REVISION, "files": files}


def test_pinned_release(release):
    verify(*release, REVISION)


def test_missing_directory(release):
    directory, receipt = release
    with pytest.raises(ValueError, match="regular release directory"):
        verify(directory / "missing", receipt, REVISION)


def test_linked_source(release, monkeypatch):
    directory, receipt = release
    # Avoid requiring a Windows Developer Mode session to create real links.
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == directory / "source")
    with pytest.raises(ValueError, match="regular release files"):
        verify(directory, receipt, REVISION)


@pytest.mark.parametrize("revision", ["main", "4" * 40])
def test_wrong_revision(release, revision):
    with pytest.raises(ValueError, match="immutable revision"):
        verify(*release, revision)


def test_required_head(release):
    directory, receipt = release
    del receipt["files"]["source/adapter/classifier_head.safetensors"]
    with pytest.raises(ValueError, match="Missing required"):
        verify(directory, receipt, REVISION)


def test_inconsistent_controls(release):
    directory, receipt = release
    receipt["files"]["source/prompt.json"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="controls differ"):
        verify(directory, receipt, REVISION)


def test_extra_file(release):
    directory, receipt = release
    (directory / "unexpected").write_bytes(b"")
    with pytest.raises(ValueError, match="Release files differ"):
        verify(directory, receipt, REVISION)


@pytest.mark.parametrize(("field", "corrupt", "error"), [("size", 1, "size"), ("sha256", "0" * 64, "SHA-256")])
def test_changed_weight(release, field, corrupt, error):
    directory, receipt = release
    receipt["files"]["model-Q4_K_M.gguf"][field] = corrupt
    with pytest.raises(ValueError, match=error):
        verify(directory, receipt, REVISION)
