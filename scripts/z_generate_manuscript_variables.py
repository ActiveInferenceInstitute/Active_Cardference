#!/usr/bin/env python3
"""Hydrate manuscript tokens and write the renderer's injected manuscript tree.

Required entry point for the locked Template producer: stage 03 runs
``<project>/scripts/z_generate_manuscript_variables.py`` before rendering unless
it is invoked with ``--skip-manuscript-hydration``. This script is thin: the
producer lives in :mod:`scripts.manuscript.hydrate`, and the injection into
``output/manuscript/`` is the Template's shared implementation.

Exit codes:
    0   variables written (or ``--check`` passed) and the tree is token-free
    2   refused: a pinned receipt moved, or a token has no binding
    1   unexpected error
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_MANUSCRIPT = _PROJECT_ROOT / "scripts" / "manuscript"


def _template_repo_root(project_root: Path) -> Path | None:
    """Return the Template checkout this project is mounted inside, if any."""
    for parent in project_root.parents:
        if (parent / "infrastructure").is_dir() and (parent / "pyproject.toml").is_file():
            return parent
    return None


_TEMPLATE_ROOT = _template_repo_root(_PROJECT_ROOT)
for _extra in (_SCRIPTS_MANUSCRIPT, _TEMPLATE_ROOT):
    if _extra is not None and str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Hydrate the Cardference manuscript tokens")
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate the bindings and the prose without writing outputs",
    )
    args = parser.parse_args()

    import hydrate

    try:
        payload = hydrate.build(_PROJECT_ROOT)
    except hydrate.HydrationRefused as exc:
        print(f"hydration refused: {exc}", file=sys.stderr)
        return hydrate.EXIT_REFUSED
    if args.check:
        print(f"hydration check ok: {len(payload['variables'])} variable(s) bound")
        return 0

    hydrate.write_outputs(_PROJECT_ROOT, payload)
    try:
        write_resolved_manuscript_tree = hydrate.import_template_injector(_TEMPLATE_ROOT)
    except hydrate.HydrationRefused as exc:
        print(
            f"cannot inject the resolved manuscript tree (Template root {_TEMPLATE_ROOT}): {exc}",
            file=sys.stderr,
        )
        return 1
    write_resolved_manuscript_tree(_PROJECT_ROOT, payload["variables"])

    leftovers = hydrate.residual_tokens(_PROJECT_ROOT / "output" / "manuscript")
    if leftovers:
        print(
            "refusing: tokens survived hydration in output/manuscript: " + ", ".join(leftovers),
            file=sys.stderr,
        )
        return hydrate.EXIT_REFUSED
    print(f"variables: {hydrate.VARIABLES_RELATIVE}")
    print(f"receipt: {hydrate.RECEIPT_RELATIVE}")
    print("resolved manuscript: output/manuscript/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
