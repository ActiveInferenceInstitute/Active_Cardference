"""Ensure benchmark receipts identify the loaded files rather than the caller's checkout."""

from collections.abc import Callable
from pathlib import Path

import pytest

from gnn_cards.bench import report


def _checkout(root: Path, git: Callable[..., str]) -> Path:
    package = root / "src/gnn_cards"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('# Package initializer.\n')
    (package / "runtime.json").write_text('{"runtime": 1}\n')
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "gnn-cards"\ndescription = "{root.name}"\n',
    )
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-qm", "Initial files")
    return package


def test_checkout_keeps_the_index_inside_the_temporary_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest,
) -> None:
    sentinel = tmp_path / "foreign.index"
    monkeypatch.setenv("GIT_INDEX_FILE", str(sentinel))
    checkout = tmp_path / "checkout"
    _checkout(checkout, request.getfixturevalue("git"))
    assert (checkout / ".git/index").is_file()
    assert not sentinel.exists()


def test_checkout_revision_requires_the_loaded_runtime_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git: Callable[..., str],
) -> None:
    checkout = tmp_path / "checkout"
    package = _checkout(checkout, git)
    unrelated = tmp_path / "other"
    _checkout(unrelated, git)
    revision = git(checkout, "rev-parse", "HEAD")
    monkeypatch.setattr(report, "_PACKAGE_ROOT", package)
    monkeypatch.chdir(unrelated)
    monkeypatch.setenv("GIT_DIR", str(unrelated / ".git"))

    clean = report.environment_manifest()
    assert clean.git_revision == revision
    assert clean.package_source_sha256 is not None
    assert report.git_revision(str(checkout)) == revision
    assert report.git_revision(str(unrelated)) is None

    runtime = package / "runtime.json"
    runtime.write_text('{"runtime": 2}\n')
    changed = report.environment_manifest()
    assert changed.git_revision is None
    assert changed.package_source_sha256 != clean.package_source_sha256

    runtime.write_text('{"runtime": 1}\n')
    (package / "untracked.py").write_text('# An untracked runtime file.\n')
    untracked = report.environment_manifest()
    assert untracked.git_revision is None
    assert untracked.package_source_sha256 != clean.package_source_sha256


def test_installed_package_records_metadata_and_source_hash_without_checkout_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git: Callable[..., str],
) -> None:
    _checkout(tmp_path, git)
    site = tmp_path / ".venv/lib/site-packages"
    installed = site / "gnn_cards"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text('# Installed package initializer.\n')
    metadata = site / "gnn_cards-1.2.3.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text('Name: gnn-cards\nVersion: 1.2.3\n')
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setattr(report, "_PACKAGE_ROOT", installed)
    monkeypatch.chdir(tmp_path)

    receipt = report.environment_manifest().to_dict()
    assert receipt["git_revision"] is None
    assert receipt["package_version"] == "1.2.3"
    assert len(receipt["package_source_sha256"]) == 64
    assert receipt["package_source_sha256"] == report.environment_manifest().package_source_sha256
