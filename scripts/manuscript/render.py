#!/usr/bin/env python3
"""Render the Active Cardference manuscript through the locked Template producer.

The renderer lock in ``docs/manuscript/config.yaml`` is the source of truth: the
Template checkout must be the canonical ``docxology/template`` repository at
the locked 40-hex commit with a clean worktree, and this checkout must be
mounted at ``<template-root>/projects/working/<project>``. The driver pins
``SOURCE_DATE_EPOCH`` to this repository's HEAD commit time so the render is a
function of reviewed source and the recorded manuscript date. The displayed
date comes from the publication configuration or defaults to the current
Pacific date. It can be overridden for replay.

Usage:
    render.py --template-root /path/to/template
    render.py --template-root /path/to/template --check-only
    render.py --template-root /path/to/template --stages render,validate
    render.py --template-root /path/to/template --skip-hydration
    render.py --require-current

The driver is deliberately thin: it verifies the lock and the mount, then runs
the Template stages. The Template preflight enforces the same lock again at the
render boundary. Hydration (``scripts/z_generate_manuscript_variables.py``)
runs through the Template stage by default; ``--skip-hydration`` is the
source-current pass and refuses to run when an injected ``output/manuscript/``
already exists. A completed render writes ``output/reports/render_binding.json``
naming the source commit and tree it was minted against; ``--require-current``
is the release gate that refuses a binding which no longer describes the tree.
See ``docs/manuscript/guides/rendering_pipeline.md``.

Exit codes: ``0`` rendered and bound (or ``--check-only``/``--require-current``
passed); ``2`` refused by a gate (dirty source tree, existing injected tree
with ``--skip-hydration``, missing hydration receipt, stale binding); ``1``
preflight failure (lock, mount, or a stage that failed); otherwise the failing
stage's own exit code.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import subprocess
import sys
from contextlib import ExitStack
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NoReturn
from zoneinfo import ZoneInfo

if __package__:
    from .web_chapters import finish_web_chapters
else:
    # This driver is also loaded by absolute path by the render-binding checks.
    script_directory = str(Path(__file__).resolve().parent)
    if script_directory not in sys.path:
        sys.path.insert(0, script_directory)
    from web_chapters import finish_web_chapters

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "docs" / "manuscript" / "config.yaml"
DEFAULT_PROJECT = "active_cardference"
PROJECT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
STAGE_SCRIPTS = {
    "render": "scripts/pipeline/stage_03_render.py",
    "validate": "scripts/pipeline/stage_04_validate.py",
    "copy": "scripts/pipeline/stage_05_copy.py",
}
REQUIRED_LOCK_KEYS = ("repository", "git_commit", "git_tree_state")
HEX_COMMIT = re.compile(r"^[0-9a-f]{40}$")
CONFIG_LINE = re.compile(r"^\s+([a-z_]+):\s*(.+?)\s*$")
BINDING_RELATIVE = "output/reports/render_binding.json"
BINDING_SCHEMA = "manuscript-render-binding-v1"
HYDRATION_RECEIPT_RELATIVE = "output/reports/hydration_receipt.json"
HYDRATION_VARIABLES_RELATIVE = "output/data/manuscript_variables.json"
INJECTED_MANUSCRIPT_RELATIVE = "output/manuscript"
MAX_MOVED_COMMITS = 20
OUTPUT_EXCLUDE = ":(exclude)output"
DATE_INPUT = "cardference-render-date.tex"
MANUSCRIPT_TIME_ZONE = "America/Los_Angeles"
WEB_LINK_STYLE = (
    '<style id="cardference-link-colors">.figure-full-size-label {color: #b91c1c;}</style>'
)
WEB_TITLE_BLOCK = re.compile(
    r'(<header id="title-block-header">.*?)(?:<div class="cardference-publication">.*?</div>\n)?'
    r'(</header>)',
    re.DOTALL,
)
ORCID_PROFILE = re.compile(r"https://orcid\.org/([0-9]{4}-[0-9]{4}-[0-9]{4}-[0-9]{3}[0-9X])")
DOI = re.compile(r"10\.[0-9]{4,9}/[-._;()/:a-zA-Z0-9]+")
EDITION_LABEL = re.compile(r"[A-Za-z0-9]+(?:[ .-][A-Za-z0-9]+)*")


def _read_config_block(config_path: Path, block: str) -> dict[str, str]:
    """Read one block of simple publication or renderer scalars."""
    lines = config_path.read_text(encoding="utf-8").splitlines()
    start = next((index for index, line in enumerate(lines) if line.strip() == f"{block}:"), None)
    if start is None:
        return {}
    parent_indent = len(lines[start]) - len(lines[start].lstrip())
    child_indent = None
    values: dict[str, str] = {}
    for line in lines[start + 1 :]:
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(stripped)
        if indent <= parent_indent:
            break
        if child_indent is None:
            child_indent = indent
        if indent == child_indent and (match := CONFIG_LINE.fullmatch(line)):
            values[match[1]] = match[2].strip().strip('"').strip("'")
    return values


def _git(repo: Path, *args: str) -> str:
    """Run a git command in ``repo`` and fail closed on a non-zero exit."""
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed in {repo}: {result.stderr.strip()}")
    return result.stdout.strip()


def _verify_lock(template_root: Path) -> dict[str, str]:
    """Verify the producer checkout against the fail-closed renderer lock."""
    lock = _read_config_block(CONFIG_PATH, "template_renderer")
    missing = [key for key in REQUIRED_LOCK_KEYS if not lock.get(key)]
    if missing:
        raise SystemExit(f"renderer lock is missing keys: {', '.join(missing)}")
    commit = lock["git_commit"]
    if not HEX_COMMIT.match(commit):
        raise SystemExit(f"renderer lock git_commit is not a 40-hex commit: {commit!r}")
    if lock["git_tree_state"] != "clean":
        raise SystemExit("renderer lock requires git_tree_state: clean")
    if not (template_root / ".git").exists():
        raise SystemExit(f"not a git checkout: {template_root}")
    head = _git(template_root, "rev-parse", "HEAD")
    if head != commit:
        raise SystemExit(f"template checkout HEAD {head} does not match locked commit {commit}")
    origin = _git(template_root, "config", "--get", "remote.origin.url")
    if lock["repository"] not in origin:
        raise SystemExit(
            f"template origin {origin!r} does not match locked repository {lock['repository']!r}"
        )
    status = _git(template_root, "status", "--porcelain")
    if status:
        raise SystemExit("template checkout is not clean:\n" + status)
    return lock


def _verify_mount(template_root: Path, project: str) -> Path:
    """Verify the project mount is a real path resolving to this checkout."""
    mount = template_root / "projects" / "working" / project
    if not mount.exists():
        raise SystemExit(
            f"project mount missing: {mount}\n"
            "create it with:\n"
            f"  git -C {REPO_ROOT} worktree add {mount} -b <topic-branch> origin/main"
        )
    resolved = mount.resolve()
    if resolved != REPO_ROOT.resolve():
        raise SystemExit(
            f"project mount {mount} resolves to {resolved}, not this checkout "
            f"{REPO_ROOT.resolve()}\n"
            "render from the mounted checkout, or remount the project"
        )
    return mount


def _run_stage(
    template_root: Path,
    project: str,
    stage: str,
    source_date_epoch: str,
    *,
    skip_hydration: bool,
    manuscript_date: date,
    edition_label: str = "",
) -> None:
    """Run one Template stage with the pinned epoch and render-time date."""
    command = [
        "uv",
        "run",
        "--locked",
        "python",
        STAGE_SCRIPTS[stage],
        "--project",
        f"working/{project}",
    ]
    if stage == "render" and skip_hydration:
        command.append("--skip-manuscript-hydration")
    env = dict(os.environ)
    env["SOURCE_DATE_EPOCH"] = source_date_epoch
    print(f"== {stage}: {' '.join(command)}", flush=True)
    with ExitStack() as stack:
        if stage == "render":
            tex_inputs = Path(stack.enter_context(TemporaryDirectory(prefix="cardference-render-")))
            date_text = manuscript_date.isoformat()
            if edition_label:
                date_text = rf"{edition_label}\quad {date_text}"
            (tex_inputs / DATE_INPUT).write_text(
                rf"\date{{{date_text}}}" + "\n", encoding="utf-8"
            )
            env["TEXINPUTS"] = str(tex_inputs) + os.pathsep + env.get("TEXINPUTS", "")
        result = subprocess.run(command, cwd=template_root, env=env, check=False)
    if result.returncode != 0:
        print(f"stage {stage} failed with exit code {result.returncode}", file=sys.stderr)
        raise SystemExit(result.returncode)


def _refuse(message: str) -> NoReturn:
    """Stop the render with the gate exit code, naming the reason."""
    print(message, file=sys.stderr)
    raise SystemExit(2)


def _digest(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    """Return whether ``ancestor`` is reachable from ``descendant``."""
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "merge-base", "--is-ancestor", ancestor, descendant],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


def _read_binding(path: Path) -> dict[str, object] | None:
    """Read a render binding, treating unreadable content as absent."""
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _artifact_path(root: Path, relative: str) -> Path:
    """Resolve an artifact beneath this checkout's output directory."""
    path = root / relative
    if (
        not relative.startswith("output/")
        or ".." in Path(relative).parts
        or not path.resolve().is_relative_to(root.resolve() / "output")
    ):
        raise ValueError(f"artifact escapes output: {relative!r}")
    return path


def _finish_web_edition(
    root: Path, manuscript_date: date, *, edition_label: str = "", doi: str = ""
) -> tuple[Path, ...]:
    """Finish the local reader before Template validation."""
    code_meta = json.loads((root / "codemeta.json").read_text(encoding="utf-8"))
    details = []
    for author in code_meta["author"]:
        affiliation = author.get("affiliation", {}).get("name")
        if affiliation:
            details.append(f'<p class="affiliation">{html.escape(affiliation)}</p>')
        orcid = author.get("@id", "")
        if match := ORCID_PROFILE.fullmatch(orcid):
            details.append(f'<p class="orcid"><a href="{orcid}">ORCID {match[1]}</a></p>')
    if edition_label:
        details.append(f'<p class="edition">{html.escape(edition_label)}</p>')
    if doi:
        escaped_doi = html.escape(doi)
        details.append(
            f'<p class="doi"><a href="https://doi.org/{escaped_doi}">DOI {escaped_doi}</a></p>'
        )
    date_text = manuscript_date.isoformat()
    details.append(f'<p class="date"><time datetime="{date_text}">{date_text}</time></p>')
    details_html = "\n".join(['<div class="cardference-publication">', *details, "</div>", ""])
    index = _artifact_path(root, "output/web/index.html")
    composition = _artifact_path(root, "output/reports/manuscript_composition.json")
    pages = (index, *finish_web_chapters(index, composition))
    for page in pages:
        path = _artifact_path(root, page.relative_to(root).as_posix())
        original = path.read_text(encoding="utf-8")
        updated = original
        if WEB_LINK_STYLE not in updated:
            if updated.count("</head>") != 1:
                _refuse(f"expected one HTML head in {path}")
            updated = updated.replace("</head>", f"{WEB_LINK_STYLE}\n</head>", 1)
        if page == index:
            updated, count = WEB_TITLE_BLOCK.subn(
                lambda match: match[1] + details_html + match[2], updated
            )
            if count != 1:
                _refuse(f"expected one HTML publication title block in {path}")
        if updated != original:
            path.write_text(updated, encoding="utf-8")
    return pages


def _install_web_assets(template_root: Path, config: Path, pages: tuple[Path, ...]) -> None:
    """Apply the locked Template's local mode before validation and artifact binding."""
    # The locked pipeline drops web_asset_mode when it sets the project output paths.
    # Keep asset selection and publication in the pinned Template implementation.
    script = """
import sys
from pathlib import Path

import yaml

from infrastructure.rendering._web_assets import MATHJAX_URL, install_local_mathjax_assets
from infrastructure.rendering._web_io import write_if_changed
from infrastructure.rendering.config import RenderingConfig

config_file, *pages = map(Path, sys.argv[1:])
project_yaml = yaml.safe_load(config_file.read_text(encoding="utf-8"))
config = RenderingConfig.from_project_config(project_yaml)
if config.web_asset_mode == "local":
    for page in pages:
        content = page.read_text(encoding="utf-8")
        if MATHJAX_URL in content:
            install_local_mathjax_assets(page, repo_root=Path.cwd())
            content = page.read_text(encoding="utf-8")
        # MathJax prefixes bare dynamic paths with its component loader directory.
        for key, name in (("fontURL", "woff2"), ("dynamicPrefix", "dynamic")):
            asset = f"assets/mathjax-4.0.0/newcm/chtml/{name}"
            content = content.replace(
                f'{key}: "{asset}"',
                f'{key}: new URL("{asset}", document.baseURI).href',
            )
        write_if_changed(page, content)
"""
    command = ["uv", "run", "--locked", "--no-sync", "python", "-c", script]
    command.extend([str(config), *map(str, pages)])
    result = subprocess.run(command, cwd=template_root, check=False)
    if result.returncode:
        raise SystemExit(result.returncode)


def _artifact_mismatches(binding: dict[str, object], root: Path) -> list[str]:
    """Return the binding's artifacts whose bytes no longer match."""
    artifacts = binding.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        return ["<artifacts missing>"]
    mismatched: list[str] = []
    for relative, record in artifacts.items():
        try:
            path = _artifact_path(root, relative)
            if (
                not isinstance(record, dict)
                or not path.is_file()
                or path.stat().st_size != record.get("bytes")
                or _digest(path) != record.get("sha256")
            ):
                mismatched.append(relative)
        except (OSError, RuntimeError, ValueError):
            mismatched.append(relative)
    return mismatched


def _source_drift(root: Path, commit: str, head: str) -> list[str]:
    """Return tracked paths outside ``output/`` that differ since the binding."""
    result = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "diff",
            "--name-only",
            commit,
            head,
            "--",
            ".",
            OUTPUT_EXCLUDE,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"git diff failed in {root}: {result.stderr.strip()}")
    return [line for line in result.stdout.splitlines() if line]


def _uncommitted_source_changes(root: Path) -> list[str]:
    """Return uncommitted changes outside ``output/``."""
    status = _git(root, "status", "--porcelain", "--", ".", OUTPUT_EXCLUDE)
    return [line for line in status.splitlines() if line]


def _movement(previous: dict[str, object] | None, head: str) -> dict[str, object]:
    """Describe the commits that moved since the previous binding."""
    if previous is None:
        return {"previous_source_commit": None, "commits_since": None, "commits": []}
    previous_commit = str(previous.get("source_commit") or "")
    record: dict[str, object] = {
        "previous_source_commit": previous_commit or None,
        "previous_receipt_sha256": previous.get("receipt_sha256"),
        "previous_reachable": False,
        "commits_since": None,
        "commits": [],
    }
    if not HEX_COMMIT.match(previous_commit) or not _is_ancestor(previous_commit, head):
        return record
    record["previous_reachable"] = True
    record["commits_since"] = int(
        _git(REPO_ROOT, "rev-list", "--count", f"{previous_commit}..{head}")
    )
    listed = _git(REPO_ROOT, "log", "--format=%h %s", f"{previous_commit}..{head}").splitlines()
    record["commits"] = listed[:MAX_MOVED_COMMITS]
    record["commits_truncated"] = len(listed) > MAX_MOVED_COMMITS
    return record


def _expected_artifacts(project: str, *, hydrated: bool) -> tuple[str, ...]:
    surfaces = (
        f"output/pdf/{project}_combined.pdf",
        "output/web/index.html",
        "output/reports/rendered_provenance.json",
    )
    if hydrated:
        surfaces += (HYDRATION_RECEIPT_RELATIVE, HYDRATION_VARIABLES_RELATIVE)
    return surfaces


def _write_binding(
    project: str,
    lock: dict[str, str],
    stages: list[str],
    epoch: str,
    source_commit: str,
    *,
    hydrated: bool,
    manuscript_date: date,
) -> dict[str, object]:
    """Record the source commit and artifact digests this render is bound to."""
    binding_path = REPO_ROOT / BINDING_RELATIVE
    previous = _read_binding(binding_path)
    artifacts: dict[str, dict[str, object]] = {}
    for relative in _expected_artifacts(project, hydrated=hydrated):
        try:
            path = _artifact_path(REPO_ROOT, relative)
        except (OSError, RuntimeError, ValueError) as exc:
            _refuse(f"render cannot be bound: {exc}")
        if not path.is_file():
            _refuse(f"render cannot be bound because {relative} is missing")
        artifacts[relative] = {"sha256": _digest(path), "bytes": path.stat().st_size}
    commit_time = datetime.fromtimestamp(int(epoch), tz=UTC)
    binding: dict[str, object] = {
        "schema_version": BINDING_SCHEMA,
        "project": f"working/{project}",
        "source_commit": source_commit,
        "source_tree": _git(REPO_ROOT, "rev-parse", f"{source_commit}^{{tree}}"),
        "source_commit_subject": _git(REPO_ROOT, "log", "-1", "--format=%s", source_commit),
        "source_commit_time_utc": commit_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_date_epoch": epoch,
        "manuscript_date": manuscript_date.isoformat(),
        "template_renderer": {
            "repository": lock["repository"],
            "git_commit": lock["git_commit"],
            "git_tree_state": lock["git_tree_state"],
        },
        "stages": stages,
        "artifacts": artifacts,
        "receipt_sha256": artifacts.get("output/reports/rendered_provenance.json", {}).get(
            "sha256"
        ),
        "movement_since_previous": _movement(previous, source_commit),
    }
    binding_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(binding, indent=2, sort_keys=True) + "\n"
    binding_path.write_text(text, encoding="utf-8")
    return binding


def _require_clean_source() -> None:
    """Refuse an uncommitted tree so the binding names a reviewable commit."""
    dirty = _uncommitted_source_changes(REPO_ROOT)
    if dirty:
        _refuse(
            "source checkout is not clean outside output/; commit first so the "
            "binding names a reviewable commit:\n" + "\n".join(dirty)
        )


def _require_source_current() -> None:
    """Refuse the source-current pass when an injected tree is already present."""
    injected = REPO_ROOT / INJECTED_MANUSCRIPT_RELATIVE
    if injected.is_dir() and any(injected.glob("*.md")):
        _refuse(
            f"--skip-hydration refuses: {INJECTED_MANUSCRIPT_RELATIVE} already exists, so the "
            "renderer would consume a hydrated tree rather than the source tree.\n"
            "Remove the injected tree (it is regenerated) or render without --skip-hydration."
        )


def _require_current() -> int:
    """Fail unless the committed binding still describes this tree."""
    binding = _read_binding(REPO_ROOT / BINDING_RELATIVE)
    if binding is None:
        print(f"binding missing or unreadable: {BINDING_RELATIVE}", file=sys.stderr)
        return 2
    project = str(binding.get("project", "")).removeprefix("working/")
    stages = binding.get("stages")
    artifacts = binding.get("artifacts")
    if (
        binding.get("schema_version") != BINDING_SCHEMA
        or binding.get("project") != f"working/{project}"
        or not PROJECT_NAME.fullmatch(project)
        or not isinstance(stages, list)
        or "render" not in stages
        or not isinstance(artifacts, dict)
        or not set(_expected_artifacts(project, hydrated=True)).issubset(artifacts)
    ):
        print("binding does not describe a complete hydrated render", file=sys.stderr)
        return 2
    commit = str(binding.get("source_commit") or "")
    head = _git(REPO_ROOT, "rev-parse", "HEAD")
    if not HEX_COMMIT.match(commit) or not _is_ancestor(commit, head):
        print(f"binding source commit {commit or '<none>'} is not on HEAD {head}", file=sys.stderr)
        return 2
    if binding.get("source_tree") != _git(REPO_ROOT, "rev-parse", f"{commit}^{{tree}}"):
        print("binding source tree does not match the recorded commit", file=sys.stderr)
        return 2
    drift = _source_drift(REPO_ROOT, commit, head)
    dirty = _uncommitted_source_changes(REPO_ROOT)
    mismatched = _artifact_mismatches(binding, REPO_ROOT)
    if drift or dirty or mismatched:
        print("binding does not describe this tree:", file=sys.stderr)
        for path in drift:
            print(f"  source moved since binding: {path}", file=sys.stderr)
        for path in dirty:
            print(f"  uncommitted source change: {path}", file=sys.stderr)
        for path in mismatched:
            print(f"  artifact does not match binding: {path}", file=sys.stderr)
        return 2
    print(f"binding current: minted against {commit}, HEAD {head}")
    return 0


def _report_artifacts(project: str) -> None:
    """Print digests of the artifacts a completed render should have produced."""
    artifacts = (
        f"output/pdf/{project}_combined.pdf",
        "output/web/index.html",
        "output/reports/rendered_provenance.json",
        HYDRATION_RECEIPT_RELATIVE,
        HYDRATION_VARIABLES_RELATIVE,
        BINDING_RELATIVE,
    )
    print("artifacts:")
    for relative in artifacts:
        path = REPO_ROOT / relative
        if path.is_file():
            print(f"  {relative}  sha256:{_digest(path)}")
        else:
            print(f"  {relative}  MISSING")


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(
        description="Render the manuscript through the locked Template producer."
    )
    parser.add_argument(
        "--template-root",
        type=Path,
        default=None,
        help="checkout of the locked docxology/template producer "
        "(required unless --require-current)",
    )
    parser.add_argument(
        "--project",
        default=DEFAULT_PROJECT,
        help="project name under projects/working/ (default: %(default)s)",
    )
    parser.add_argument(
        "--stages",
        default="render,validate,copy",
        help="comma-separated subset of render,validate,copy (default: %(default)s)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="verify the lock and project mount, then exit",
    )
    parser.add_argument(
        "--source-date-epoch",
        default=None,
        help="override the pinned epoch (default: this repository's HEAD commit time)",
    )
    parser.add_argument(
        "--manuscript-date",
        type=date.fromisoformat,
        help="override the displayed YYYY-MM-DD date (default: configured date, then Pacific date)",
    )
    parser.add_argument(
        "--require-current",
        action="store_true",
        help="release gate: exit 2 unless the committed binding describes this tree",
    )
    parser.add_argument(
        "--skip-hydration",
        action="store_true",
        help="source-current pass: skip the project hydration step "
        "(refuses when output/manuscript/ already exists)",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.require_current:
        return _require_current()
    if args.template_root is None:
        parser.error("--template-root is required unless --require-current is set")
    if not PROJECT_NAME.fullmatch(args.project):
        parser.error("--project must be a single project name")
    template_root = args.template_root.expanduser().resolve()
    lock = _verify_lock(template_root)
    mount = _verify_mount(template_root, args.project)
    stages = [stage.strip() for stage in args.stages.split(",") if stage.strip()]
    unknown = [stage for stage in stages if stage not in STAGE_SCRIPTS]
    if unknown:
        raise SystemExit(f"unknown stages: {', '.join(unknown)}")
    source_commit = _git(REPO_ROOT, "rev-parse", "HEAD")
    epoch = args.source_date_epoch or _git(REPO_ROOT, "log", "-1", "--format=%ct", source_commit)
    if not epoch.isdigit():
        raise SystemExit(f"invalid SOURCE_DATE_EPOCH: {epoch!r}")

    print(f"lock ok: {lock['repository']} @ {lock['git_commit']}")
    print(f"project: {mount}")
    print(f"SOURCE_DATE_EPOCH: {epoch}")
    if args.check_only:
        return 0
    if not stages:
        parser.error("--stages must name at least one stage")
    _require_clean_source()
    if args.skip_hydration:
        _require_source_current()
    publication = _read_config_block(CONFIG_PATH, "publication")
    edition_label = publication.get("edition_label", "")
    if edition_label and not EDITION_LABEL.fullmatch(edition_label):
        _refuse("publication.edition_label contains unsupported characters")
    doi = publication.get("doi", "")
    if doi and not DOI.fullmatch(doi):
        _refuse("publication.doi must be a DOI without a resolver URL")
    configured_date = publication.get("manuscript_date", "")
    manuscript_date = args.manuscript_date
    if manuscript_date is None:
        try:
            manuscript_date = (
                date.fromisoformat(configured_date)
                if configured_date
                else datetime.now(ZoneInfo(MANUSCRIPT_TIME_ZONE)).date()
            )
        except ValueError:
            _refuse("publication.manuscript_date must be a YYYY-MM-DD date")
    if "render" in stages:
        print(f"Manuscript date: {manuscript_date.isoformat()} ({MANUSCRIPT_TIME_ZONE})")
    for stage in stages:
        _run_stage(
            template_root,
            args.project,
            stage,
            epoch,
            skip_hydration=args.skip_hydration,
            manuscript_date=manuscript_date,
            edition_label=edition_label,
        )
        if stage == "render":
            pages = _finish_web_edition(
                REPO_ROOT, manuscript_date, edition_label=edition_label, doi=doi
            )
            _install_web_assets(template_root, CONFIG_PATH, pages)
    if "render" not in stages:
        return 0
    _require_clean_source()
    if _git(REPO_ROOT, "rev-parse", "HEAD") != source_commit:
        _refuse("source commit changed during the render")
    binding = _write_binding(
        args.project,
        lock,
        stages,
        epoch,
        source_commit,
        hydrated=not args.skip_hydration,
        manuscript_date=manuscript_date,
    )
    _report_artifacts(args.project)
    print(f"hydration: {'skipped (source-current pass)' if args.skip_hydration else 'ran'}")
    movement = binding["movement_since_previous"]
    if isinstance(movement, dict) and movement.get("commits_since") is not None:
        print(f"moved since previous binding: {movement['commits_since']} commit(s)")
    print(f"binding: {BINDING_RELATIVE} minted against {binding['source_commit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
