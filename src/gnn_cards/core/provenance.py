"""Identify a source checkout from the location of the running package."""

from __future__ import annotations

import os
import subprocess
import tomllib
from pathlib import Path


def git_output(directory: Path, *args: str) -> bytes | None:
    """Run a read-only Git query against the given directory."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
    try:
        result = subprocess.run(
            ["git", "--no-replace-objects", "-C", str(directory), *args],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def package_checkout(package: Path) -> Path | None:
    """Return the Git root only for the tracked Cardference source layout."""
    package = package.resolve()
    root = package.parent.parent
    if package.name != "gnn_cards" or package.parent.name != "src" or not (root / ".git").exists():
        return None
    toplevel = git_output(root, "rev-parse", "--show-toplevel")
    if toplevel is None or Path(os.fsdecode(toplevel.rstrip(b"\n"))).resolve() != root:
        return None
    initializer = (package / "__init__.py").relative_to(root).as_posix()
    if git_output(root, "ls-files", "--error-unmatch", "--", "pyproject.toml", initializer) is None:
        return None
    try:
        with (root / "pyproject.toml").open("rb") as config:
            project = tomllib.load(config)["project"]
    except (OSError, ValueError, KeyError):
        return None
    return root if isinstance(project, dict) and project.get("name") == "gnn-cards" else None
