"""Committed golden results and their acceptance metadata."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from gnn_cards.core.provenance import git_output, package_checkout

__all__ = ["GOLDEN_DIR", "load_record", "parse_record_args", "record_path", "write_record"]

GOLDEN_DIR = Path(__file__).parent


def record_path(name: str) -> Path:
    """Return the committed path of one golden record."""
    if not name or "/" in name or name.startswith("."):
        raise ValueError(f"record name must be a plain name, got {name!r}")
    return GOLDEN_DIR / f"{name}.json"


def load_record(name: str) -> dict[str, Any]:
    """Read one committed golden record."""
    path = record_path(name)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"golden record {name!r} is not committed at {path}") from exc
    record: dict[str, Any] = json.loads(raw)
    return record


def parse_record_args(
    parser: argparse.ArgumentParser, argv: Sequence[str] | None, golden: Path,
) -> argparse.Namespace:
    """Add the common output flags and protect bundled records in installed packages."""
    parser.add_argument("--out", type=Path, help="write to PATH, or read PATH with --check")
    parser.add_argument("--check", action="store_true", help="compare without writing (default)")
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = golden
        args.check = True
    elif not args.check:
        package = GOLDEN_DIR.resolve().parents[1]
        target = args.out.resolve()
        if target.is_relative_to(package) or args.out.absolute().is_relative_to(package):
            root = package_checkout(package)
            if (
                root is None
                or not target.is_relative_to(package)
                or target != golden.resolve()
                or git_output(
                    root, "ls-files", "--error-unmatch", "--", target.relative_to(root).as_posix(),
                ) is None
            ):
                parser.error("--out cannot write packaged data; choose a path outside gnn_cards")
        args.out = target
    return args


def write_record(path: Path, record: dict[str, Any]) -> None:
    """Atomically write JSON, replacing an output link instead of modifying its inode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
