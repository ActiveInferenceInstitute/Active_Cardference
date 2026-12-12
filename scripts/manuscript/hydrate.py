#!/usr/bin/env python3
"""Hydrate manuscript variables from digest-pinned source receipts.

The manuscript never carries a hand-typed measurement. Every numeric token in
``docs/manuscript/*.md`` is declared in ``docs/manuscript/hydration_bindings.json`` with
the receipt it comes from, the extract that names the value inside it, and the
SHA-256 that receipt must have. This producer then:

1. refuses when a source receipt is missing or its bytes do not match the
   pinned digest (a stale number in a manuscript is worse than a missing one,
   because nothing downstream would notice);
2. extracts and formats each value;
3. refuses when the prose carries a token with no binding;
4. writes ``output/data/manuscript_variables.json`` and the companion receipt
   ``output/reports/hydration_receipt.json`` naming every source digest and the
   digest of the variables it produced.

A token inside a backtick code span is prose about the syntax, not a hydration
target, and is stripped before scanning (the same rule the Template applies to
``config.yaml``).

Formats: ``raw`` (as recorded), ``int``, ``comma`` (grouped integer,
``1000000 -> 1,000,000``), ``fixed:N``, ``percent:N`` (a fraction rendered as
percent, ``-0.004548 -> -0.4548``), ``scientific:N``, and ``sha256:N`` (the
first *N* characters of the receipt digest). The numeric formats refuse a
value that is not a number, and ``int``/``comma`` refuse one that would be
truncated: a mis-pointed extract fails the render instead of dropping digits.

Usage:
    hydrate.py --check
    hydrate.py

Exit codes:
    0   bindings valid (and outputs written, unless ``--check``)
    2   refused: a receipt is missing or moved, or the prose is unbindable
    1   unexpected error
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BINDINGS_RELATIVE = "docs/manuscript/hydration_bindings.json"
VARIABLES_RELATIVE = "output/data/manuscript_variables.json"
RECEIPT_RELATIVE = "output/reports/hydration_receipt.json"
BINDINGS_SCHEMA = "manuscript-hydration-bindings-v1"
VARIABLES_SCHEMA = "manuscript-variables-v1"
RECEIPT_SCHEMA = "manuscript-hydration-receipt-v1"
EXCLUDED_DOC_FILENAMES = frozenset({"AGENTS.md", "MANUSCRIPT_STATUS.md", "README.md", "SYNTAX.md"})
TOKEN_RE = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")
CODE_SPAN_RE = re.compile(r"`[^`\n]*`")
FORMAT_RE = re.compile(r"^(?P<kind>[a-z][a-z0-9_]*)(?::(?P<digits>[0-9]+))?$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
EXIT_REFUSED = 2


class HydrationRefused(Exception):
    """A validation failure that must stop the render."""


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prose_tokens(text: str) -> list[str]:
    """Return the hydration tokens in *text*, ignoring backtick code spans."""
    return TOKEN_RE.findall(CODE_SPAN_RE.sub("", text))


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Resolve an RFC 6901 JSON pointer (the ``/a/b/0`` subset) in *document*."""
    if not pointer.startswith("/"):
        raise HydrationRefused(f"pointer must start with '/': {pointer!r}")
    current = document
    for raw in pointer.split("/")[1:]:
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            if not token.isdigit():
                raise HydrationRefused(f"pointer {pointer!r} needs a list index at {token!r}")
            index = int(token)
            if index >= len(current):
                raise HydrationRefused(f"pointer {pointer!r} index {index} is out of range")
            current = current[index]
        elif isinstance(current, dict):
            if token not in current:
                raise HydrationRefused(f"pointer {pointer!r} has no key {token!r}")
            current = current[token]
        else:
            raise HydrationRefused(f"pointer {pointer!r} descends into a scalar at {token!r}")
    return current


def extract_value(document: Any, digest: str, extract: dict[str, Any]) -> Any:
    """Extract one declared value from a source receipt."""
    kind = extract.get("kind")
    if kind == "pointer":
        return resolve_pointer(document, str(extract["pointer"]))
    if kind == "count_true":
        items = resolve_pointer(document, str(extract["pointer"]))
        if not isinstance(items, list):
            raise HydrationRefused(f"count_true needs a list at {extract['pointer']!r}")
        field = str(extract["field"])
        return sum(1 for item in items if isinstance(item, dict) and item.get(field) is True)
    if kind == "source_digest":
        return digest
    raise HydrationRefused(f"unknown extract kind: {kind!r}")


def _as_number(value: Any, fmt: str) -> float:
    """Return ``value`` as a float, refusing anything that is not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HydrationRefused(f"format {fmt!r} needs a number, got {value!r}")
    return float(value)


def _as_integer(value: Any, fmt: str) -> int:
    """Return ``value`` as an int, refusing a value that would be truncated.

    A mis-pointed extract that lands on a mean where a count was intended must
    fail the render, not silently drop the fraction.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HydrationRefused(f"format {fmt!r} needs an integral number, got {value!r}")
    if isinstance(value, float) and not value.is_integer():
        raise HydrationRefused(f"format {fmt!r} would truncate {value!r}")
    return int(value)


def format_value(value: Any, fmt: str) -> str:
    """Render a raw value with a declared format (``fixed:6``, ``percent:4``, ...)."""
    match = FORMAT_RE.match(fmt)
    if match is None:
        raise HydrationRefused(f"unknown format: {fmt!r}")
    kind = match.group("kind")
    digits = int(match.group("digits") or 0)
    if kind == "raw":
        return str(value)
    if kind == "int":
        return str(_as_integer(value, fmt))
    if kind == "comma":
        return f"{_as_integer(value, fmt):,}"
    if kind == "fixed":
        return f"{_as_number(value, fmt):.{digits}f}"
    if kind == "percent":
        return f"{_as_number(value, fmt) * 100:.{digits}f}"
    if kind == "scientific":
        return f"{_as_number(value, fmt):.{digits}e}"
    if kind == "sha256":
        return str(value)[:digits]
    raise HydrationRefused(f"unknown format kind: {kind!r}")


def load_bindings(path: Path) -> list[dict[str, Any]]:
    """Load and structurally validate the bindings file."""
    if not path.is_file():
        raise HydrationRefused(f"bindings file missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise HydrationRefused(f"bindings file is not valid JSON: {path}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != BINDINGS_SCHEMA:
        raise HydrationRefused(f"bindings file must declare schema_version {BINDINGS_SCHEMA}")
    claims = payload.get("claims")
    if not isinstance(claims, list) or not claims:
        raise HydrationRefused("bindings file must declare at least one claim")
    seen: set[str] = set()
    for claim in claims:
        if not isinstance(claim, dict):
            raise HydrationRefused("every claim must be a JSON object")
        missing = [
            key
            for key in ("token", "source_path", "source_sha256", "extract", "format")
            if not claim.get(key)
        ]
        if missing:
            raise HydrationRefused(f"claim is missing keys: {', '.join(missing)}")
        token = str(claim["token"])
        if TOKEN_RE.fullmatch("{{" + token + "}}") is None:
            raise HydrationRefused(f"token is not UPPER_SNAKE: {token!r}")
        if token in seen:
            raise HydrationRefused(f"duplicate token in bindings: {token}")
        if not SHA256_RE.match(str(claim["source_sha256"])):
            raise HydrationRefused(f"token {token}: source_sha256 is not a 64-hex digest")
        if not isinstance(claim["extract"], dict):
            raise HydrationRefused(f"token {token}: extract must be an object")
        seen.add(token)
    return claims


def scan_prose_tokens(manuscript_dir: Path) -> dict[str, list[str]]:
    """Return token -> sorted source files that use it in rendered prose."""
    found: dict[str, list[str]] = {}
    for path in sorted(manuscript_dir.glob("*.md")):
        if path.name in EXCLUDED_DOC_FILENAMES:
            continue
        for token in prose_tokens(path.read_text(encoding="utf-8")):
            found.setdefault(token, []).append(path.name)
    return found


def residual_tokens(directory: Path) -> list[str]:
    """Return tokens that survived into a hydrated manuscript tree."""
    leftovers: set[str] = set()
    if not directory.is_dir():
        return []
    for path in sorted(directory.glob("*.md")):
        leftovers.update(prose_tokens(path.read_text(encoding="utf-8")))
    return sorted(leftovers)


def _generated_at(epoch: str | None) -> str | None:
    if epoch is None or not epoch.isdigit():
        return None
    return datetime.fromtimestamp(int(epoch), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def build(repo_root: Path) -> dict[str, Any]:
    """Validate the bindings and return the variables and receipt payloads."""
    bindings_path = repo_root / BINDINGS_RELATIVE
    claims = load_bindings(bindings_path)
    prose = scan_prose_tokens(bindings_path.parent)
    declared = {str(claim["token"]) for claim in claims}
    undeclared = sorted(set(prose) - declared)
    if undeclared:
        raise HydrationRefused(
            "manuscript prose carries tokens with no binding: " + ", ".join(undeclared)
        )
    recorded: list[dict[str, Any]] = []
    variables: dict[str, str] = {}
    for claim in claims:
        token = str(claim["token"])
        relative = str(claim["source_path"])
        source_path = repo_root / relative
        if not source_path.is_file():
            raise HydrationRefused(f"token {token}: source receipt missing: {relative}")
        digest = sha256_file(source_path)
        pinned = str(claim["source_sha256"])
        if digest != pinned:
            raise HydrationRefused(
                f"token {token}: {relative} has sha256 {digest}, not the pinned {pinned}"
            )
        try:
            document = json.loads(source_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise HydrationRefused(f"token {token}: {relative} is not valid JSON") from exc
        raw = extract_value(document, digest, dict(claim["extract"]))
        formatted = format_value(raw, str(claim["format"]))
        variables[token] = formatted
        recorded.append(
            {
                "token": token,
                "source_path": relative,
                "source_sha256": digest,
                "extract": claim["extract"],
                "format": claim["format"],
                "raw_value": raw,
                "formatted_value": formatted,
            }
        )
    variables_payload = {"schema_version": VARIABLES_SCHEMA, "variables": variables}
    variables_text = json.dumps(variables_payload, indent=2, sort_keys=True) + "\n"
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    receipt = {
        "schema_version": RECEIPT_SCHEMA,
        "producer": "scripts/manuscript/hydrate.py",
        "bindings_path": BINDINGS_RELATIVE,
        "bindings_sha256": sha256_file(bindings_path),
        "source_date_epoch": epoch,
        "generated_at_utc": _generated_at(epoch),
        "claims": recorded,
        "tokens_in_prose": {token: prose[token] for token in sorted(prose)},
        "declared_but_unused": sorted(declared - set(prose)),
        "variables_sha256": hashlib.sha256(variables_text.encode("utf-8")).hexdigest(),
    }
    return {"variables": variables, "variables_text": variables_text, "receipt": receipt}


def import_template_injector(template_root: Path | None) -> Callable[[Path, dict[str, str]], Path]:
    """Import the Template's resolved-tree writer without its package facade.

    ``infrastructure.rendering`` re-exports every renderer, so importing it would
    require the whole publication dependency set (Pillow, matplotlib, pypdf, ...)
    inside the project's analysis environment, while hydration needs one leaf
    module whose own imports are stdlib plus three core helpers. The facade is
    therefore replaced by a path-only package stub and never executed.
    """
    if template_root is None:
        raise HydrationRefused(
            "no Template checkout above this project, so the manuscript injector cannot be imported"
        )
    if "infrastructure.rendering" not in sys.modules:
        facade = ModuleType("infrastructure.rendering")
        facade.__path__ = [str(template_root / "infrastructure" / "rendering")]
        sys.modules["infrastructure.rendering"] = facade
    try:
        from infrastructure.rendering.manuscript_injection import (
            write_resolved_manuscript_tree,
        )
    except ImportError as exc:
        raise HydrationRefused(f"cannot import the Template manuscript injector: {exc}") from exc
    return write_resolved_manuscript_tree


def write_outputs(repo_root: Path, payload: dict[str, Any]) -> None:
    """Write the variables file and the hydration receipt."""
    variables_path = repo_root / VARIABLES_RELATIVE
    receipt_path = repo_root / RECEIPT_RELATIVE
    variables_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    variables_path.write_text(str(payload["variables_text"]), encoding="utf-8")
    receipt_text = json.dumps(payload["receipt"], indent=2, sort_keys=True) + "\n"
    receipt_path.write_text(receipt_text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Hydrate manuscript variables from pinned receipts"
    )
    parser.add_argument("--check", action="store_true", help="validate without writing outputs")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        payload = build(args.repo_root)
    except HydrationRefused as exc:
        print(f"hydration refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    if args.check:
        print(f"hydration check ok: {len(payload['variables'])} variable(s) bound")
        return 0
    write_outputs(args.repo_root, payload)
    print(f"variables: {VARIABLES_RELATIVE}")
    print(f"receipt: {RECEIPT_RELATIVE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
