#!/usr/bin/env python3
"""The repository gate: one entry point, one definition per arm.

``./run.sh <arm>`` runs this module. CI calls the same arms, so the gate has a
single copy of every command. Arms are independent and can be run in any order:

    lint       ruff over the whole tree
    types      mypy (strict) over ``src/gnn_cards``
    test       fast suite: ``pytest -m "not slow and not gnn_runtime"``
    test-full  full suite: every test, including ``slow``/``golden``
    docs       relative-link, documentation-index, module-guide, and
               metric-receipt checks
    gnn        pinned GNN parser: runtime tests plus per-document conformance
    manuscript committed render binding still describes this tree
    metrics    committed ``docs/gate-metrics.md`` still describes this tree
    package    build and test isolated release artifacts
    all        lint, types, docs, test, gnn
    measure    run every routine arm once, time it, rewrite
               ``docs/gate-metrics.md``

``GATE_REQUIRE_PYMDP=1`` requires the NumPy/pymdp equivalence fixtures to run.
The ``gnn`` arm uses the installed upstream parser by default. An explicit
``GNN_RUNTIME_PYTHON`` selects another installed interpreter and ``GNN_ROOT``
selects a checkout of the pinned commit. The release checks are separate
from ``all`` and the measured receipt. ``metrics`` exits ``2``
when the recorded commit cannot be read, which is unknown and not a pass.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
FAST_JUNIT = CACHE / "gate" / "fast.xml"
FULL_JUNIT = CACHE / "gate" / "full.xml"
GNN_JUNIT = CACHE / "gate" / "gnn-runtime.xml"
GNN_RECEIPT_DIR = ROOT / "docs" / "_build" / "gnn"
METRICS = ROOT / "docs" / "gate-metrics.md"
PIN = ROOT / "specs" / "gnn-pin.json"

#: The conformance job ``.github/GNN.md`` must name, and the workflow that
#: declares it. The importer reader checks both against the pointer.
CONFORMANCE_WORKFLOW = ".github/workflows/ci.yml"
CONFORMANCE_JOB = "test"

EQUIVALENCE_TESTS = (
    "tests/aif/test_renderers.py::test_numpy_and_pymdp_renderers_agree",
    "tests/aif/test_renderers.py::test_numpy_and_pymdp_renderers_agree_over_a_sequence",
    "tests/aif/test_renderers.py::test_pymdp_adds_self_axes_in_factor_dependency_order",
)

ARMS = (
    "lint",
    "types",
    "docs",
    "test",
    "gnn",
    "test-full",
)

# ``all`` is the change-set gate. The manuscript arm verifies a committed render
# binding, so it only passes on a rendered tree; it is a release check, not part
# of ``all`` and not part of the measured receipt.
ALL_ARMS = ("lint", "types", "docs", "test", "gnn")
RELEASE_ARMS = ("manuscript", "metrics", "package")
# Paths whose content decides what the measured arms run. A change under any of
# them after the recorded commit makes the committed receipt describe another
# tree. Markdown is excluded wherever it lives: guides beside the code are
# documentation, like ``docs/``, and only the ``docs`` arm reads them.
# Rendered output is excluded because a render follows a measure.
METRICS_SCOPE = (
    "src",
    "tests",
    "scripts",
    "specs",
    "pyproject.toml",
    "uv.lock",
    "run.sh",
)
METRICS_EXCLUDE = ":(exclude,glob)**/*.md"
METRICS_COMMIT = re.compile(r"^- Commit: `([^`]+)`", flags=re.MULTILINE)


def _uv(*args: str) -> list[str]:
    """Run a tool from the locked environment without re-syncing it.

    ``uv sync --locked --extra dev`` is the documented install step. The arms
    assert that environment before running their checks.
    """
    return ["uv", "run", "--locked", "--no-sync", *args]


def _preflight() -> int:
    """Fail with the install command when the locked environment is incomplete."""
    commands = [
        (_uv("python", "-c", "import pytest"), "pytest"),
        (_uv("ruff", "--version"), "ruff"),
        (_uv("mypy", "--version"), "mypy"),
    ]
    for argv, name in commands:
        if subprocess.run(argv, cwd=ROOT, capture_output=True, check=False).returncode:
            print(
                f"gate: {name} is not available in the locked environment; run\n"
                "    uv sync --locked --extra dev",
                file=sys.stderr,
            )
            return 1
    return 0


def _run(
    argv: list[str], *, env: dict[str, str] | None = None, drop: tuple[str, ...] = ()
) -> int:
    """Run one arm command from the repository root, inheriting stdout.

    ``drop`` names inherited variables the command must not see.
    """
    merged = {key: value for key, value in os.environ.items() if key not in drop}
    if env:
        merged.update(env)
    return subprocess.run(argv, cwd=ROOT, env=merged, check=False).returncode


def _pytest(*args: str, junit: Path) -> list[str]:
    junit.parent.mkdir(parents=True, exist_ok=True)
    return _uv("pytest", *args, f"--junitxml={junit}")


def _cases(path: Path) -> dict[str, str]:
    """Map ``tests/...py::name`` to the recorded outcome for one junit file."""
    root = ET.parse(path).getroot()
    outcomes: dict[str, str] = {}
    for case in root.iter("testcase"):
        module = case.attrib.get("classname", "").replace(".", "/") + ".py"
        node = f"{module}::{case.attrib.get('name', '')}"
        if case.find("failure") is not None or case.find("error") is not None:
            outcome = "failed"
        elif case.find("skipped") is not None:
            outcome = "skipped"
        else:
            outcome = "passed"
        outcomes[node] = outcome
    return outcomes


def _totals(path: Path) -> dict[str, int]:
    suites = list(ET.parse(path).getroot().iter("testsuite"))
    return {
        "tests": sum(int(suite.attrib.get("tests", 0)) for suite in suites),
        "failures": sum(int(suite.attrib.get("failures", 0)) for suite in suites),
        "errors": sum(int(suite.attrib.get("errors", 0)) for suite in suites),
        "skipped": sum(int(suite.attrib.get("skipped", 0)) for suite in suites),
    }


def _check_equivalence(junit: Path, *, require: bool) -> int:
    """Fail when an equivalence test did not run, or was skipped in CI mode."""
    if not junit.is_file():
        print(f"gate: {junit} was not written", file=sys.stderr)
        return 1
    outcomes = _cases(junit)
    status = 0
    play_cases = tuple(
        "tests/aif/test_renderers.py::"
        "test_pymdp_renders_play_models_without_changing_declared_transitions"
        f"[{spec.name.removesuffix('_play.gnn.md')}]"
        for spec in _specs() if spec.name.endswith("_play.gnn.md")
    )
    for node in (*EQUIVALENCE_TESTS, *play_cases):
        outcome = outcomes.get(node)
        if outcome is None:
            print(f"gate: equivalence test did not run: {node}", file=sys.stderr)
            status = 1
        elif outcome == "failed":
            print(f"gate: equivalence test failed: {node}", file=sys.stderr)
            status = 1
        elif outcome == "skipped" and require:
            print(
                f"gate: equivalence test skipped while GATE_REQUIRE_PYMDP=1: {node}",
                file=sys.stderr,
            )
            status = 1
    return status


def _check_pinned_tests(junit: Path, *, expected: int | None) -> int:
    """Fail when the pinned-runtime selection is empty, skipped, or short."""
    if not junit.is_file():
        print(f"gate: {junit} was not written", file=sys.stderr)
        return 1
    totals = _totals(junit)
    if totals["tests"] == 0 or totals["skipped"]:
        print(
            "gate: pinned GNN integration is not proven: "
            f"tests={totals['tests']}, skipped={totals['skipped']}",
            file=sys.stderr,
        )
        return 1
    if expected is not None and totals["tests"] != expected:
        print(
            f"gate: expected {expected} pinned tests, ran {totals['tests']}",
            file=sys.stderr,
        )
        return 1
    return 0


def _pin_payload() -> dict[str, Any]:
    """Read the version selector. The upstream importer checks the pin schema."""
    return json.loads(PIN.read_text(encoding="utf-8"))


def _parser_version(python: Path) -> str | None:
    """Return the installed GNN version when the interpreter is available."""
    if not python.is_file():
        return None
    probe = subprocess.run(
        [str(python), "-c", "import gnn; print(gnn.__version__)"],
        capture_output=True,
        text=True,
        check=False,
    )
    return probe.stdout.strip() if probe.returncode == 0 else None


def _pinned_version() -> str:
    return str(_pin_payload()["tag"]).removeprefix("v")


def _pinned_parser() -> tuple[Path | None, Path]:
    """Select the locked interpreter or an explicit conformance environment."""

    root = os.environ.get("GNN_ROOT")
    checkout = Path(root).resolve() if root else None
    configured = os.environ.get("GNN_PYTHON" if checkout else "GNN_RUNTIME_PYTHON")
    interpreter = Path(configured or sys.executable).absolute()
    version = _parser_version(interpreter)
    if version != _pinned_version():
        raise SystemExit(
            f"gate: {interpreter} has gnn {version or 'missing'}, "
            f"the pin records {_pinned_version()}. Run uv sync --locked --extra dev."
        )
    return checkout, interpreter


GNN_SELECTION = ("GNN_ROOT", "GNN_PYTHON")


def _parser_environment(
    checkout: Path | None, interpreter: Path
) -> tuple[dict[str, str], tuple[str, ...], list[str]]:
    """Return ``(env, drop, selector)`` that pin one resolved parser mode.

    The mode chosen by the gate is the mode every step runs in.
    """
    if checkout is None:
        return (
            {"GNN_RUNTIME_PYTHON": str(interpreter)},
            GNN_SELECTION,
            ["--gnn-runtime", str(interpreter)],
        )
    return (
        {
            "GNN_ROOT": str(checkout),
            "GNN_PYTHON": str(interpreter),
            "GNN_RUNTIME_PYTHON": str(interpreter),
        },
        (),
        ["--gnn-root", str(checkout), "--python", str(interpreter)],
    )


def _specs() -> list[Path]:
    found = sorted(ROOT.glob("specs/*.gnn.md"))
    found += sorted((ROOT / "src" / "gnn_cards" / "gnn" / "templates").glob("*.gnn.md"))
    return found


def _arm_lint() -> int:
    return _run(_uv("ruff", "check", "."))


def _arm_types() -> int:
    return _run(_uv("mypy"))


def _arm_test() -> int:
    status = _run(
        _pytest("-m", "not slow and not gnn_runtime", "-q", junit=FAST_JUNIT),
    )
    if status != 0:
        return status
    return _check_equivalence(
        FAST_JUNIT, require=os.environ.get("GATE_REQUIRE_PYMDP") == "1"
    )


def _arm_test_full() -> int:
    env, drop, _selector = _parser_environment(*_pinned_parser())
    return _run(_pytest("-q", junit=FULL_JUNIT), env=env, drop=drop)


def _docs(*, require_metrics: bool) -> int:
    status = _run(_uv("python", "scripts/check_docs_links.py"))
    if status != 0:
        return status
    return _verify_metrics() if require_metrics else 0


def _arm_docs() -> int:
    return _docs(require_metrics=True)


def _arm_gnn() -> int:
    checkout, interpreter = _pinned_parser()
    # The estate's one pin reader, run from the environment that already holds
    # the pinned revision. It checks the pin, the pointer, and every committed
    # specification with the parser the pin names; this repository keeps no
    # second copy of that logic.
    status = _run(
        [
            str(interpreter),
            "-m",
            "gnn.importers",
            "check",
            "--repo",
            ".",
            "--require-pointer",
            "--workflow",
            CONFORMANCE_WORKFLOW,
            "--job",
            CONFORMANCE_JOB,
            "--typecheck",
        ]
    )
    if status != 0:
        print("gate: the GNN importer check failed", file=sys.stderr)
        return status
    env, drop, selector = _parser_environment(checkout, interpreter)
    status = _run(
        _pytest(
            "-m",
            "gnn_runtime and not slow",
            "-q",
            junit=GNN_JUNIT,
        ),
        env=env,
        drop=drop,
    )
    if status != 0:
        return status
    status = _check_pinned_tests(GNN_JUNIT, expected=None)
    if status != 0:
        return status
    GNN_RECEIPT_DIR.mkdir(parents=True, exist_ok=True)
    for spec in _specs():
        receipt = GNN_RECEIPT_DIR / f"{spec.name.removesuffix('.gnn.md')}.json"
        status = _run(
            _uv(
                "python",
                "scripts/validate_gnn_spec.py",
                *selector,
                "--spec",
                str(spec),
                "--receipt",
                str(receipt),
                "--json",
            ),
            drop=drop,
        )
        if status != 0:
            print(f"gate: GNN conformance failed for {spec}", file=sys.stderr)
            return status
    return 0


def _arm_manuscript() -> int:
    pdf = ROOT / "output/pdf/active_cardference_combined.pdf"
    tracked = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--error-unmatch", "--", str(pdf.relative_to(ROOT))],
        capture_output=True,
        text=True,
        check=False,
    )
    if tracked.returncode == 0:
        print(
            "gate: the manuscript PDF is a release asset and must not be tracked;\n"
            "    remove output/pdf/active_cardference_combined.pdf from the index",
            file=sys.stderr,
        )
        return 1
    if not pdf.is_file():
        print(
            "gate: the current manuscript PDF is absent; follow the locked render in\n"
            "    docs/manuscript/guides/rendering_pipeline.md",
            file=sys.stderr,
        )
        return 2
    return _run(_uv("python", "scripts/manuscript/render.py", "--require-current"))


def _arm_package() -> int:
    return _run(_uv("python", "scripts/check_release_package.py"))


def _arm_all() -> int:
    for arm in ALL_ARMS:
        print(f"gate: {arm}", file=sys.stderr)
        status = ARMS_DISPATCH[arm]()
        if status != 0:
            return status
    return 0


ARMS_DISPATCH = {
    "lint": _arm_lint,
    "types": _arm_types,
    "test": _arm_test,
    "test-full": _arm_test_full,
    "docs": _arm_docs,
    "gnn": _arm_gnn,
    "manuscript": _arm_manuscript,
    "package": _arm_package,
}


def _environment() -> str:
    uv = subprocess.run(["uv", "--version"], capture_output=True, text=True, check=False)
    return " / ".join(
        (
            f"{platform.system()} {platform.machine()}",
            f"Python {platform.python_version()}",
            uv.stdout.strip() or "uv unknown",
        )
    )


def _commit() -> str:
    result = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return (result.stdout.strip() or "unknown") + ("+dirty" if dirty else "")


def _metrics_markdown(rows: list[dict[str, Any]], *, date: str) -> str:
    lines = [
        "# Gate metrics",
        "",
        "<!-- generated by `./run.sh measure`; do not hand-edit -->",
        "",
        "One run of every arm on the host below, recorded by",
        "[`scripts/gate.py`](../scripts/gate.py). The measured numbers in this",
        "repository's docs come from this file; regenerate it instead of typing a",
        "count or a duration into prose.",
        "",
        f"- Environment: {_environment()}",
        f"- Commit: `{_commit()}`",
        f"- Measured: {date}",
        "",
        "| Arm | Wall time (s) | Result | Tests | Skipped |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| `{arm}` | {seconds:.2f} | {result} | {tests} | {skipped} |".format(**row)
        )
    lines += [
        "",
        "`tests` and `skipped` are the junit totals of the pytest arms; the static",
        "arms are not counted. Wall times are one run each on the host above, with",
        "whatever other load that host carried; compare arms measured together, not",
        "numbers copied from another machine.",
        "",
    ]
    return "\n".join(lines)


def _verify_metrics() -> int:
    """Fail when the committed receipt is missing or does not cover every arm."""
    if not METRICS.is_file():
        print(f"gate: {METRICS} is missing; run ./run.sh measure", file=sys.stderr)
        return 1
    text = METRICS.read_text(encoding="utf-8")
    status = 0
    for arm in ARMS:
        if not re.search(rf"^\| `{re.escape(arm)}` \|", text, flags=re.MULTILINE):
            print(f"gate: {METRICS.name} has no measured row for {arm}", file=sys.stderr)
            status = 1
    return status


def _failed_rows(text: str) -> list[str]:
    """Return the arms whose measured row records anything but a pass."""
    rows = re.findall(r"^\| `([^`]+)` \| [^|]* \| ([^|]*) \|", text, flags=re.MULTILINE)
    return [arm for arm, result in rows if result.strip() != "pass"]


def _metrics_freshness(root: Path = ROOT, metrics: Path = METRICS) -> int:
    """Report whether the committed receipt still describes the measured tree.

    ``0`` means no path in :data:`METRICS_SCOPE` differs from the commit the
    receipt records. ``1`` means the receipt is missing, names no commit, was
    measured on a modified tree, or the tree moved since. ``2`` means the
    recorded commit cannot be read here (a shallow clone, for example); that is
    unknown, and it is never reported as current.
    """
    if not metrics.is_file():
        print(f"gate: {metrics} is missing; run ./run.sh measure", file=sys.stderr)
        return 1
    found = METRICS_COMMIT.search(metrics.read_text(encoding="utf-8"))
    if found is None:
        print(f"gate: {metrics.name} records no commit", file=sys.stderr)
        return 1
    failed = _failed_rows(metrics.read_text(encoding="utf-8"))
    if failed:
        print(
            f"gate: {metrics.name} records a failing arm ({', '.join(failed)}); "
            "fix it, then run ./run.sh measure",
            file=sys.stderr,
        )
        return 1
    recorded = found.group(1)
    if not re.fullmatch(r"[0-9a-f]{7,40}", recorded):
        print(
            f"gate: {metrics.name} was measured at `{recorded}`, which is not a "
            "clean commit; commit the change set, then run ./run.sh measure",
            file=sys.stderr,
        )
        return 1
    git = ["git", "-C", str(root)]
    known = subprocess.run(
        [*git, "cat-file", "-e", f"{recorded}^{{commit}}"],
        capture_output=True,
        check=False,
    )
    if known.returncode != 0:
        print(
            f"gate: {metrics.name} records `{recorded}`, which this checkout "
            "cannot read; its currency is unknown",
            file=sys.stderr,
        )
        return 2
    moved = subprocess.run(
        [*git, "diff", "--name-only", recorded, "--", *METRICS_SCOPE, METRICS_EXCLUDE],
        capture_output=True,
        text=True,
        check=False,
    )
    if moved.returncode != 0:
        print(f"gate: could not compare the tree with `{recorded}`", file=sys.stderr)
        return 2
    paths = moved.stdout.splitlines()
    if paths:
        shown = ", ".join(paths[:5]) + (", ..." if len(paths) > 5 else "")
        print(
            f"gate: {metrics.name} was measured at `{recorded}`; {len(paths)} "
            f"measured path(s) moved since ({shown}). Run ./run.sh measure",
            file=sys.stderr,
        )
        return 1
    return 0


def _arm_metrics() -> int:
    return _verify_metrics() or _metrics_freshness()


ARMS_DISPATCH["metrics"] = _arm_metrics


def _measure() -> int:
    # The docs arm checks links, and docs link to this receipt, so seed an empty
    # receipt first; the run below overwrites it with the measured rows.
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    if not METRICS.is_file():
        METRICS.write_text(
            _metrics_markdown([], date=time.strftime("%Y-%m-%d")), encoding="utf-8"
        )
    rows: list[dict[str, Any]] = []
    for arm in ARMS:
        print(f"gate: measuring {arm}", file=sys.stderr)
        started = time.perf_counter()
        status = _docs(require_metrics=False) if arm == "docs" else ARMS_DISPATCH[arm]()
        seconds = time.perf_counter() - started
        tests, skipped = "", ""
        junit = {"test": FAST_JUNIT, "test-full": FULL_JUNIT, "gnn": GNN_JUNIT}.get(arm)
        if junit is not None and junit.is_file():
            totals = _totals(junit)
            tests, skipped = str(totals["tests"]), str(totals["skipped"])
        rows.append(
            {
                "arm": arm,
                "seconds": seconds,
                "result": "pass" if status == 0 else f"FAIL ({status})",
                "tests": tests or "—",
                "skipped": skipped or "—",
            }
        )
        if status != 0:
            print(f"gate: {arm} failed; metrics record the failure", file=sys.stderr)
    METRICS.write_text(
        _metrics_markdown(rows, date=time.strftime("%Y-%m-%d")), encoding="utf-8"
    )
    print(f"gate: wrote {METRICS}")
    if any(row["result"] != "pass" for row in rows):
        return 1
    return _verify_metrics()


def main(argv: list[str] | None = None) -> int:
    """Dispatch one arm."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arm", nargs="?", choices=[*ARMS, *RELEASE_ARMS, "all", "measure"]
    )
    parser.add_argument(
        "--list", action="store_true", help="print the arms and exit"
    )
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join([*ARMS, *RELEASE_ARMS]))
        return 0
    if args.arm is None:
        parser.error("choose an arm, or pass --list")
    if args.arm == "measure":
        return _preflight() or _measure()
    if args.arm == "all":
        return _preflight() or _arm_all()
    status = _preflight()
    if status != 0:
        return status
    return ARMS_DISPATCH[args.arm]()


if __name__ == "__main__":
    raise SystemExit(main())
