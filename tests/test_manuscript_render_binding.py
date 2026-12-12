"""Tests for the manuscript render binding contract."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from types import ModuleType

import pytest

DRIVER = Path(__file__).resolve().parents[1] / "scripts" / "manuscript" / "render.py"


def _load_driver() -> ModuleType:
    spec = importlib.util.spec_from_file_location("manuscript_render", DRIVER)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_binding_schema_is_frozen() -> None:
    driver = _load_driver()
    assert driver.BINDING_SCHEMA == "manuscript-render-binding-v1"
    assert driver.BINDING_RELATIVE == "output/reports/render_binding.json"


def test_artifact_mismatches_detects_tampering(tmp_path: Path) -> None:
    driver = _load_driver()
    artifact = tmp_path / "output" / "web" / "index.html"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("rendered", encoding="utf-8")
    binding = {
        "artifacts": {
            "output/web/index.html": {"sha256": driver._digest(artifact), "bytes": 8},
            "output/web/missing.html": {"sha256": "0" * 64},
        }
    }
    assert driver._artifact_mismatches(binding, tmp_path) == ["output/web/missing.html"]
    artifact.write_text("tampered", encoding="utf-8")
    assert driver._artifact_mismatches(binding, tmp_path) == [
        "output/web/index.html",
        "output/web/missing.html",
    ]


def test_artifact_mismatches_refuses_a_binding_without_artifacts() -> None:
    driver = _load_driver()
    assert driver._artifact_mismatches({}, Path("/nonexistent")) == ["<artifacts missing>"]
    assert driver._artifact_mismatches({"artifacts": {}}, Path("/nonexistent")) == [
        "<artifacts missing>"
    ]


def test_artifact_mismatches_refuses_symlink_escape(tmp_path: Path) -> None:
    driver = _load_driver()
    outside = tmp_path / "source.txt"
    outside.write_text("source", encoding="utf-8")
    (tmp_path / "output").mkdir()
    (tmp_path / "output" / "link").symlink_to(outside)
    record = {"sha256": driver._digest(outside), "bytes": outside.stat().st_size}
    binding = {"artifacts": {"output/link": record, "output/../source.txt": record}}
    assert driver._artifact_mismatches(binding, tmp_path) == [
        "output/link",
        "output/../source.txt",
    ]


def test_release_gate_requires_hydration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    driver = _load_driver()
    monkeypatch.setattr(driver, "REPO_ROOT", tmp_path)
    binding = tmp_path / driver.BINDING_RELATIVE
    binding.parent.mkdir(parents=True)
    surfaces = driver._expected_artifacts("active_cardference", hydrated=False)
    binding.write_text(
        json.dumps(
            {
                "schema_version": driver.BINDING_SCHEMA,
                "project": "working/active_cardference",
                "stages": ["render"],
                "artifacts": {path: {} for path in surfaces},
            }
        ),
        encoding="utf-8",
    )
    assert driver._require_current() == 2


def test_validate_only_preserves_binding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    driver = _load_driver()
    monkeypatch.setattr(
        driver, "_verify_lock", lambda _: {"repository": "template", "git_commit": "a"}
    )
    monkeypatch.setattr(driver, "_verify_mount", lambda *_: tmp_path)
    monkeypatch.setattr(driver, "_git", lambda *_: "1")
    monkeypatch.setattr(driver, "_require_clean_source", lambda: None)
    stages = []
    monkeypatch.setattr(
        driver, "_run_stage", lambda _root, _project, stage, _epoch, **_: stages.append(stage)
    )
    monkeypatch.setattr(
        driver, "_write_binding", lambda *_args, **_kwargs: pytest.fail("rebinding")
    )

    assert driver.main(["--template-root", str(tmp_path), "--stages", "validate"]) == 0
    assert stages == ["validate"]


def test_render_stages_share_the_pacific_date_before_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    driver = _load_driver()

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 11, 29, 6, tzinfo=UTC).astimezone(tz)

    monkeypatch.setattr(driver, "datetime", Clock)
    monkeypatch.setattr(driver, "REPO_ROOT", tmp_path)
    config = tmp_path / "config.yaml"
    config.write_text(
        'publication:\n  edition_label: "Preprint v1"\n  doi: "10.5281/zenodo.123"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(driver, "CONFIG_PATH", config)
    monkeypatch.setattr(
        driver, "_verify_lock", lambda _: {"repository": "template", "git_commit": "a"}
    )
    monkeypatch.setattr(driver, "_verify_mount", lambda *_: tmp_path)
    monkeypatch.setattr(driver, "_git", lambda *_: "1")
    monkeypatch.setattr(driver, "_require_clean_source", lambda: None)
    monkeypatch.setattr(driver, "_report_artifacts", lambda *_: None)
    events = []
    monkeypatch.setattr(
        driver, "_run_stage", lambda _root, _project, stage, epoch, **kw: events.append(
            (stage, kw["manuscript_date"], kw["skip_hydration"], epoch)
        )
    )
    pages = (tmp_path / "output/web/index.html",)

    def finish_html(_root, value, *, edition_label, doi):
        events.append(("HTML", value, edition_label, doi))
        return pages

    monkeypatch.setattr(driver, "_finish_web_edition", finish_html)
    monkeypatch.setattr(
        driver,
        "_install_web_assets",
        lambda template, config, rendered: events.append(("offline", template, config, rendered)),
    )

    def write_binding(*args, manuscript_date, hydrated):
        events.append(("binding", manuscript_date, hydrated))
        return {"source_commit": "1", "movement_since_previous": {}}

    monkeypatch.setattr(driver, "_write_binding", write_binding)
    assert driver.main([
        "--template-root", str(tmp_path), "--stages", "render,validate", "--skip-hydration"
    ]) == 0
    expected = date(2026, 11, 28)
    assert events == [
        ("render", expected, True, "1"),
        ("HTML", expected, "Preprint v1", "10.5281/zenodo.123"),
        ("offline", tmp_path, driver.CONFIG_PATH, pages),
        ("validate", expected, True, "1"),
        ("binding", expected, False),
    ]


def test_render_date_input_is_scoped_to_template_subprocess(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    driver = _load_driver()
    monkeypatch.setenv("TEXINPUTS", "/previous:")
    seen = []

    def render(_command, *, cwd, env, check):
        directory, preserved = env["TEXINPUTS"].split(os.pathsep, 1)
        assert preserved == "/previous:"
        assert env["SOURCE_DATE_EPOCH"] == "1795893610"
        path = Path(directory) / driver.DATE_INPUT
        assert path.read_text(encoding="utf-8") == "\\date{Preprint v1\\quad 2026-01-02}\n"
        seen.append(path)
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(driver.subprocess, "run", render)
    driver._run_stage(
        tmp_path, "active_cardference", "render", "1795893610",
        skip_hydration=False, manuscript_date=date(2026, 1, 2), edition_label="Preprint v1",
    )
    assert len(seen) == 1 and not seen[0].exists()


def test_web_edition_updates_the_title_block_and_figure_links(tmp_path: Path) -> None:
    driver = _load_driver()
    (tmp_path / "codemeta.json").write_text(json.dumps({"author": [{
        "affiliation": {"name": "Research & Education"},
        "@id": "https://orcid.org/0000-0001-6232-9096",
    }]}), encoding="utf-8")
    index = tmp_path / "output/web/index.html"
    index.parent.mkdir(parents=True)
    index.write_text(
        '<head></head><header id="title-block-header"><p class="author">Author</p></header>'
        '<main><h1 id="intro">1. Introduction</h1><p>Canonical text.</p></main>',
        encoding="utf-8",
    )
    composition = tmp_path / "output/reports/manuscript_composition.json"
    composition.parent.mkdir()
    composition.write_text(json.dumps({
        "schema_version": "template-manuscript-composition-v1",
        "ordered_inputs": [{"path": "docs/manuscript/01_introduction.md"}],
    }), encoding="utf-8")
    section = index.with_name("manuscript__01_introduction.html")
    section.write_text(
        '<head></head><main><h1 id="intro">Introduction</h1></main>', encoding="utf-8"
    )
    driver._finish_web_edition(tmp_path, date(2026, 11, 28))
    driver._finish_web_edition(
        tmp_path, date(2026, 11, 29), edition_label="Preprint v1", doi="10.5281/zenodo.123"
    )
    html = index.read_text(encoding="utf-8")
    assert 'datetime="2026-11-29"' in html
    assert "2026-11-28" not in html
    assert "Research &amp; Education" in html
    assert 'href="https://orcid.org/0000-0001-6232-9096"' in html
    assert '<p class="edition">Preprint v1</p>' in html
    assert 'href="https://doi.org/10.5281/zenodo.123"' in html
    assert html.count(driver.WEB_LINK_STYLE) == 1
    chapter = section.read_text(encoding="utf-8")
    assert driver.WEB_LINK_STYLE in chapter
    assert '<h1 id="intro">1. Introduction</h1><p>Canonical text.</p>' in chapter


def test_read_binding_rejects_missing_and_unreadable_content(tmp_path: Path) -> None:
    driver = _load_driver()
    path = tmp_path / "render_binding.json"
    assert driver._read_binding(path) is None
    path.write_text(json.dumps({"schema_version": driver.BINDING_SCHEMA}), encoding="utf-8")
    loaded = driver._read_binding(path)
    assert loaded is not None
    assert loaded["schema_version"] == "manuscript-render-binding-v1"
    path.write_text("{not json", encoding="utf-8")
    assert driver._read_binding(path) is None
    path.write_text("[]", encoding="utf-8")
    assert driver._read_binding(path) is None


def test_source_drift_excludes_output_and_is_empty_for_head() -> None:
    driver = _load_driver()
    assert driver._source_drift(driver.REPO_ROOT, "HEAD", "HEAD") == []


def test_output_exclude_pathspec_keeps_output_out_of_the_scope() -> None:
    driver = _load_driver()
    assert driver.OUTPUT_EXCLUDE == ":(exclude)output"
