#!/usr/bin/env python3
"""Check relative links, anchors, and the documentation index.

The repository has no docs site; markdown files are the documentation, so the
gate is a local resolver:

- every relative link in a tracked ``*.md`` file resolves to a tracked or
  untracked-but-present path;
- a ``#anchor`` on a markdown target names a heading in that file;
- every long-lived documentation file appears in
  ``docs/documentation-index.md``;
- every package directory directly under ``src/gnn_cards`` carries an
  ``AGENTS.md`` that names each of its modules, and the repository
  ``AGENTS.md`` registry names every such package and top-level module.

External URLs are not fetched (this repository is private and the gate runs
offline). Exit ``0`` when clean, ``1`` with one line per problem.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "docs" / "documentation-index.md"
PACKAGE = Path("src") / "gnn_cards"
GUIDE = "AGENTS.md"

INLINE_LINK = re.compile(r"!?\[[^\]]*\]\(\s*(<[^>]*>|[^)\s]+)(?:\s+[^)]*)?\)")
REFERENCE_LINK = re.compile(r"^ {0,3}\[[^\]]+\]:\s*(\S+)")
HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)\s*$")
EXPLICIT_ANCHOR = re.compile(r"\{#([A-Za-z0-9][\w-]*)\}\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


def markdown_files() -> list[Path]:
    """Return tracked and untracked-but-not-ignored markdown files."""
    result = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            "*.md",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return [ROOT / line for line in result.stdout.splitlines() if line]


def _strip_code(text: str) -> list[str]:
    """Return the file's lines with fenced and indented code fences marked."""
    lines: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
            lines.append("")
            continue
        lines.append("" if in_fence else line)
    return lines


def _slug(text: str) -> str:
    """Approximate GitHub's heading slug for a heading line."""
    text = EXPLICIT_ANCHOR.sub("", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*_~]", "", text)
    text = unicodedata.normalize("NFKD", text).lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    return re.sub(r"[\s]+", "-", text).strip("-")


def anchors(path: Path) -> set[str]:
    """Return the heading anchors a markdown file declares."""
    found: set[str] = set()
    seen: dict[str, int] = {}
    for line in _strip_code(path.read_text(encoding="utf-8", errors="replace")):
        match = HEADING.match(line)
        if match is None:
            continue
        explicit = EXPLICIT_ANCHOR.search(match.group(2))
        base = explicit.group(1) if explicit else _slug(match.group(2))
        count = seen.get(base, 0)
        seen[base] = count + 1
        found.add(base if count == 0 else f"{base}-{count}")
    return found


def links(path: Path) -> list[str]:
    """Return the raw local link targets declared by one markdown file."""
    targets: list[str] = []
    for line in _strip_code(path.read_text(encoding="utf-8", errors="replace")):
        for match in INLINE_LINK.finditer(line):
            target = match.group(1)
            targets.append(target[1:-1] if target.startswith("<") else target)
        reference = REFERENCE_LINK.match(line)
        if reference is not None:
            targets.append(reference.group(1))
    return targets


def _is_local(target: str) -> bool:
    return not (
        not target
        or target.startswith("#")
        or target.startswith("//")
        or SCHEME.match(target)
    )


def check_links(files: list[Path], root: Path) -> list[str]:
    """Return every unresolved relative link or anchor."""
    problems: list[str] = []
    for source in files:
        for target in links(source):
            if not _is_local(target):
                continue
            path_part, _, anchor = target.partition("#")
            path_part = unquote(path_part)
            resolved = (source.parent / path_part).resolve() if path_part else source
            if not resolved.exists():
                problems.append(
                    f"{source.relative_to(root)}: missing target {target!r}"
                )
                continue
            if (
                anchor
                and resolved.suffix == ".md"
                and resolved.is_file()
                and anchor not in anchors(resolved)
            ):
                problems.append(f"{source.relative_to(root)}: missing anchor {target!r}")
    return problems


def check_index(index: Path, root: Path) -> list[str]:
    """Return documentation files the flat index does not link."""
    declared = {
        (index.parent / unquote(target.partition("#")[0])).resolve()
        for target in links(index)
        if _is_local(target) and target.partition("#")[0]
    }
    problems: list[str] = []
    coverage = [*sorted((root / "docs").rglob("*.md")), *sorted(root.glob("*.md"))]
    for path in coverage:
        if path == index or path.is_relative_to(root / "docs" / "_build"):
            continue
        if path.resolve() not in declared:
            problems.append(
                f"{index.relative_to(root)}: does not link {path.relative_to(root)}"
            )
    return problems


def _modules(directory: Path) -> list[str]:
    """Return the module file names a guide has to name, in sorted order."""
    return sorted(
        path.name for path in directory.glob("*.py") if path.name != "__init__.py"
    )


def _names(text: str, name: str) -> bool:
    """Return whether ``name`` appears as a whole path component in ``text``."""
    return re.search(rf"(?<![\w.-]){re.escape(name)}(?![\w-])", text) is not None


def check_module_guides(root: Path) -> list[str]:
    """Return packages and modules that no agent guide describes.

    The rule is structural, so it holds for any package added later: a package
    is a directory directly under ``src/gnn_cards`` with an ``__init__.py``.
    Its guide has to name every module beside that file, and the repository
    registry has to name the package directory and every top-level module.
    """
    package = root / PACKAGE
    if not package.is_dir():
        return []
    registry = root / GUIDE
    registry_text = registry.read_text(encoding="utf-8") if registry.is_file() else ""
    problems: list[str] = []
    for name in _modules(package):
        entry = f"{PACKAGE.as_posix()}/{name}"
        if entry not in registry_text:
            problems.append(f"{GUIDE}: module registry does not name {entry}")
    for directory in sorted(path for path in package.iterdir() if path.is_dir()):
        if not (directory / "__init__.py").is_file():
            continue
        entry = f"{PACKAGE.as_posix()}/{directory.name}/"
        if entry not in registry_text:
            problems.append(f"{GUIDE}: module registry does not name {entry}")
        guide = directory / GUIDE
        if not guide.is_file():
            problems.append(f"{guide.relative_to(root)}: package guide is missing")
            continue
        text = guide.read_text(encoding="utf-8")
        for name in _modules(directory):
            if not _names(text, name):
                problems.append(f"{guide.relative_to(root)}: does not name {name}")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Check the documentation set and print one line per problem."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--index", type=Path, default=INDEX)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    files = [path for path in markdown_files() if path.is_file()]
    problems = check_links(files, root)
    if args.index.is_file():
        problems += check_index(args.index.resolve(), root)
    else:
        problems.append(
            f"{args.index.relative_to(root)}: documentation index is missing"
        )
    problems += check_module_guides(root)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"docs: {len(problems)} problem(s) in {len(files)} file(s)", file=sys.stderr)
        return 1
    print(f"docs: {len(files)} markdown files; links, index and module guides clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
