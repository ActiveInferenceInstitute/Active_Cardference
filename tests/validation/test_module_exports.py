"""Every public name a validation module defines is part of its declared interface.

The rule is structural, so it holds for any module added later: a module that
declares ``__all__`` exports each top-level class, function, and constant
whose name does not start with an underscore, and exports nothing it does not
define or import.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "gnn_cards" / "validation"
MODULES = sorted(path for path in PACKAGE.glob("*.py") if path.name != "__init__.py")


def _defined(tree: ast.Module) -> list[str]:
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            names.append(node.name)
        elif isinstance(node, ast.Assign):
            names += [target.id for target in node.targets if isinstance(target, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.append(node.target.id)
    return [name for name in names if not name.startswith("_")]


@pytest.mark.parametrize("path", MODULES, ids=[path.stem for path in MODULES])
def test_public_names_are_exported(path: Path) -> None:
    module = importlib.import_module(f"gnn_cards.validation.{path.stem}")
    exported = getattr(module, "__all__", None)
    if exported is None:
        pytest.skip(f"{path.name} declares no __all__")
    missing = [name for name in _defined(ast.parse(path.read_text(encoding="utf-8")))
               if name not in exported]
    assert missing == [], f"{path.name} defines public names it does not export"
    assert [name for name in exported if not hasattr(module, name)] == []
    assert len(set(exported)) == len(exported)
