"""L6 receipts and reports (handoff §12, §14).

Every published number must carry the exact command, seed, sample size, and a
digest of the underlying episode data. :class:`Receipt` is the machine-readable
form; :func:`render_markdown` renders the human-readable table from the same
object so the two cannot drift.

The digest is the SHA-256 of a canonical JSON serialisation of the per-episode
records. Re-running the same command with the same seed must reproduce the same
digest; a mismatch means the run is not reproducible from its recorded inputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from gnn_cards import __version__
from gnn_cards.core.provenance import git_output, package_checkout

__all__ = [
    "EnvironmentManifest",
    "Receipt",
    "canonical_json",
    "cpu_model",
    "environment_manifest",
    "git_revision",
    "render_markdown",
    "sha256_digest",
]


def canonical_json(payload: Any) -> str:
    """Serialise ``payload`` deterministically (sorted keys, compact separators)."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def sha256_digest(payload: Any) -> str:
    """Return the SHA-256 hex digest of the canonical JSON of ``payload``."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_RUNTIME_SUFFIXES = frozenset({".py", ".json", ".yaml", ".html", ".css", ".js"})
_PACKAGED_EXAMPLES = {
    "specs/gnn-pin.json": "gnn/examples/gnn-pin.json",
    "specs/kuhn_aif_p1.gnn.md": "gnn/examples/kuhn_aif_p1.gnn.md",
}


def _runtime_file(path: Path) -> bool:
    return path.suffix in _RUNTIME_SUFFIXES or path.name.endswith(".gnn.md")


def _source_files(package: Path, root: Path | None) -> dict[str, bytes]:
    sources = {
        path.relative_to(package).as_posix(): path.read_bytes()
        for path in package.rglob("*")
        if _runtime_file(path) and path.is_file()
    }
    if root is not None:
        for checkout_path, installed_path in _PACKAGED_EXAMPLES.items():
            source = root / checkout_path
            if installed_path not in sources and source.is_file():
                sources[installed_path] = source.read_bytes()
    return sources


def _verified_revision(root: Path, sources: Mapping[str, bytes]) -> str | None:
    revision = git_output(root, "rev-parse", "--verify", "HEAD")
    if revision is None:
        return None
    head = revision.decode("ascii").strip()
    package_prefix = "src/gnn_cards/"
    listing = git_output(
        root, "ls-tree", "-r", "-z", head, "--", package_prefix, *_PACKAGED_EXAMPLES,
    )
    if listing is None:
        return None
    expected = {}
    for entry in listing.split(b"\0"):
        if entry:
            fields, raw_path = entry.split(b"\t", 1)
            path = os.fsdecode(raw_path)
            path = _PACKAGED_EXAMPLES.get(path, path.removeprefix(package_prefix))
            if _runtime_file(Path(path)):
                expected[path] = fields.split()[-1].decode("ascii")
    algorithm = "sha256" if len(head) == 64 else "sha1"
    if expected.keys() != sources.keys():
        return None
    for path, content in sources.items():
        header = f"blob {len(content)}\0".encode()
        blob = hashlib.new(algorithm, header, usedforsecurity=False)
        blob.update(content)
        if blob.hexdigest() != expected[path]:
            return None
    return head


def git_revision(start_dir: str | None = None) -> str | None:
    """Return a Git revision only when it matches the loaded package files.

    An explicit start directory must identify the same package checkout.
    """
    root = package_checkout(_PACKAGE_ROOT)
    if root is None:
        return None
    if start_dir is not None:
        toplevel = git_output(Path(start_dir), "rev-parse", "--show-toplevel")
        if toplevel is None or Path(os.fsdecode(toplevel.rstrip(b"\n"))).resolve() != root:
            return None
    return _verified_revision(root, _source_files(_PACKAGE_ROOT, root))


def _package_version(package: Path) -> str:
    try:
        distribution = metadata.distribution("gnn-cards")
    except metadata.PackageNotFoundError:
        return __version__
    installed = distribution.locate_file("gnn_cards/__init__.py")
    if isinstance(installed, Path) and installed.resolve() == package / "__init__.py":
        return distribution.version
    return __version__


def cpu_model() -> str:
    """Best-effort CPU model string for the manifest."""
    if sys.platform == "darwin":
        try:
            completed = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if completed.returncode == 0 and completed.stdout.strip():
                return completed.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine() or "unknown"


def physical_core_count() -> int | None:
    """Best-effort physical core count (hyperthreads excluded).

    ``hw.physicalcpu`` answers this on macOS; on Linux the CPU affinity mask
    reports the cores this process may run on, and falls back to the logical
    count when neither is available. ``sched_getaffinity`` is looked up
    dynamically because it does not exist on every platform this runs on.
    """
    if sys.platform == "darwin":
        try:
            completed = subprocess.run(
                ["sysctl", "-n", "hw.physicalcpu"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if completed.returncode == 0 and completed.stdout.strip():
                return int(completed.stdout.strip())
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        try:
            return len(affinity(0))
        except OSError:
            pass
    return os.cpu_count()


@dataclass(frozen=True, slots=True)
class EnvironmentManifest:
    """Machine and library identity recorded with every receipt."""

    python: str
    numpy: str
    platform: str
    machine: str
    cpu_model: str
    physical_cores: int | None
    logical_cores: int | None
    git_revision: str | None
    bit_generator: str
    package_version: str | None = None
    package_source_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def environment_manifest(*, bit_generator: str = "PCG64DXSM") -> EnvironmentManifest:
    """Collect the environment manifest for a receipt."""
    root = package_checkout(_PACKAGE_ROOT)
    sources = _source_files(_PACKAGE_ROOT, root)
    return EnvironmentManifest(
        python=sys.version.split()[0],
        numpy=np.__version__,
        platform=platform.platform(),
        machine=platform.machine(),
        cpu_model=cpu_model(),
        physical_cores=physical_core_count(),
        logical_cores=os.cpu_count(),
        git_revision=_verified_revision(root, sources) if root is not None else None,
        bit_generator=bit_generator,
        package_version=_package_version(_PACKAGE_ROOT),
        package_source_sha256=sha256_digest({
            path: hashlib.sha256(content).hexdigest() for path, content in sources.items()
        }),
    )


@dataclass(frozen=True, slots=True)
class Receipt:
    """A reproducible record of one executed run.

    ``digest`` is the SHA-256 of ``episodes`` (canonical JSON); ``results`` holds
    the aggregate numbers and their intervals. ``status`` is ``"ran"``,
    ``"not_run"``, or ``"contended"``; a not-run receipt carries a ``reason``.
    """

    name: str
    status: str
    command: str
    root_seed: int
    sample_size: int
    digest: str
    episodes: Sequence[Mapping[str, Any]]
    results: Mapping[str, Any]
    environment: EnvironmentManifest
    config: Mapping[str, Any] = field(default_factory=dict)
    reason: str | None = None
    generated_utc: str = ""

    def __post_init__(self) -> None:
        if self.status not in {"ran", "not_run", "contended"}:
            raise ValueError("status must be 'ran', 'not_run', or 'contended'")
        if self.status != "ran" and not self.reason:
            raise ValueError("a non-ran receipt must carry a reason")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready mapping."""
        payload = asdict(self)
        payload["environment"] = self.environment.to_dict()
        return payload

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialise the receipt to JSON."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent, default=str)

    def with_timestamp(self) -> Receipt:
        """Return a copy stamped with the current UTC time."""
        return Receipt(
            name=self.name,
            status=self.status,
            command=self.command,
            root_seed=self.root_seed,
            sample_size=self.sample_size,
            digest=self.digest,
            episodes=self.episodes,
            results=self.results,
            environment=self.environment,
            config=self.config,
            reason=self.reason,
            generated_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        )


def _format_number(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render_markdown(receipt: Receipt) -> str:
    """Render a receipt as a Markdown section.

    The command, seed, sample size, and digest always appear, so any table row
    can be traced back to the run that produced it.
    """
    lines: list[str] = []
    lines.append(f"### {receipt.name}")
    lines.append("")
    lines.append(f"- status: `{receipt.status}`")
    lines.append(f"- command: `{receipt.command}`")
    lines.append(f"- root seed: `{receipt.root_seed}`")
    lines.append(f"- sample size: `{receipt.sample_size}`")
    lines.append(f"- digest: `{receipt.digest}`")
    if receipt.reason:
        lines.append(f"- reason: {receipt.reason}")
    if receipt.generated_utc:
        lines.append(f"- generated (UTC): {receipt.generated_utc}")
    lines.append(
        "- environment: python {python}, numpy {numpy}, {cpu_model}, "
        "physical cores {physical_cores}, logical cores {logical_cores}, "
        "bit generator {bit_generator}".format(**receipt.environment.to_dict())
    )
    if receipt.environment.package_source_sha256:
        lines.append(
            f"- package: `gnn-cards {receipt.environment.package_version}`, "
            f"source digest `{receipt.environment.package_source_sha256}`"
        )
    if receipt.environment.git_revision:
        lines.append(f"- source revision: `{receipt.environment.git_revision}`")
    lines.append("")
    results = receipt.results
    summary = results.get("summary")
    if isinstance(summary, Sequence):
        lines.append("| metric | value |")
        lines.append("|---|---|")
        for row in summary:
            if isinstance(row, Mapping) and "metric" in row:
                lines.append(f"| {row['metric']} | {_format_number(row.get('value'))} |")
        lines.append("")
    comparisons = results.get("comparisons")
    if isinstance(comparisons, Sequence) and comparisons:
        lines.append("| comparison | estimate | low | high | effect size |")
        lines.append("|---|---|---|---|---|")
        for row in comparisons:
            if isinstance(row, Mapping):
                lines.append(
                    "| {label} | {estimate} | {low} | {high} | {effect} |".format(
                        label=row.get("label", ""),
                        estimate=_format_number(row.get("estimate")),
                        low=_format_number(row.get("low")),
                        high=_format_number(row.get("high")),
                        effect=_format_number(row.get("effect_size")),
                    )
                )
        lines.append("")
    notes = results.get("notes")
    if isinstance(notes, Sequence):
        for note in notes:
            lines.append(f"- {note}")
        lines.append("")
    return "\n".join(lines)
