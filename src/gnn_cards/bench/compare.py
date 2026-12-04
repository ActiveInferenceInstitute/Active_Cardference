"""CLI: paired comparison of a reference agent against baselines on one game.

Handoff §13 and §14. Everything the comparison needs already exists in the
harness; what was missing was one command that pulls a game declaration, the
engine driver, a roster and an active-inference model together, then reports the
reference agent's paired differences with multiplicity control.

::

    python -m gnn_cards.bench.compare --game blackjack \\
        --agents aif-full,blackjack-basic --reference aif-full \\
        --model-json model.json --deals 200 --root-seed 7 \\
        --out docs/_build/cards-bench/compare-blackjack.json \\
        --report docs/_build/cards-bench/compare-blackjack.md

Exit codes follow ``scripts/validate_gnn_spec.py``: ``0`` the comparison ran,
``2`` it could not run and the receipt says why, ``1`` an unexpected failure.
A ``not_run`` receipt is never exit ``0``, so a missing engine cannot look like a
measured result.

Model sources
-------------
``--model-json`` reads ``A``/``B``/``C``/``D`` (plus optional ``E``,
``action_names``, ``name``) and builds a fresh ``DiscreteModel`` per agent
instance, so two agents in one match cannot share learning counts. ``--model``
points at a GNN document and goes through :func:`gnn_cards.aif.load_gnn_agent`,
the declared L5 binding. A document that cannot bind or play becomes an explicit
``not_run`` reason rather than a substituted model.

``--aif-options`` accepts ``key=value`` pairs for the options that are the same
for every agent in a match (``beta``, ``gamma``, ``deterministic``,
``prior_strength``, ``max_plan_nodes``). The ablation ladder itself is selected
by registry name, not by options: ``epistemic``, ``horizon``, ``sophisticated``
and ``learn_a``/``learn_b`` belong to names such as ``aif-pragmatic``,
``aif-plan2``, ``aif-si2`` and ``aif-learn-a``, so a comparison cannot silently
redefine the rung it claims to measure.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from gnn_cards.agents.aif import DiscreteModel
from gnn_cards.agents.registry import available, build
from gnn_cards.api import Agent, GameSpec
from gnn_cards.bench.crn import matchup_tree
from gnn_cards.bench.engine_driver import (
    EngineDriver,
    EngineProbe,
    driver_identity,
    engine_probe,
    no_driver_identity,
)
from gnn_cards.bench.game_spec import (
    GameBinding,
    load_game_spec,
    read_game_binding,
)
from gnn_cards.bench.harness import EpisodeDriver, MatchConfig, MatchReport, run_match
from gnn_cards.bench.published import DEFAULT_PROBE_DEALS, probe_flattened_consumption
from gnn_cards.bench.stats import (
    effect_size_paired,
    holm_adjust,
    paired_bootstrap_ci,
    paired_bootstrap_pvalue,
)

if TYPE_CHECKING:  # pragma: no cover - import cost only
    from gnn_cards.bench.flatten import FlattenedEquivalent
    from gnn_cards.bench.published import FlatteningProbe

__all__ = [
    "CompareUsageError",
    "build_parser",
    "main",
    "parse_aif_options",
    "read_model_json",
    "reference_family",
    "run_comparison",
]

AIF_PREFIX = "aif-"
"""Registry names above this prefix need a model; the registry owns the names."""

AIF_OPTION_KEYS = frozenset({"beta", "gamma", "deterministic", "prior_strength", "max_plan_nodes"})
"""Options that may be shared by every agent in one match.

Options that decide *which* ladder rung an agent is (``epistemic``,
``horizon``, ``sophisticated``, ``learn_a``, ``learn_b``) are refused here on
purpose: they come from the registry name (``aif-pragmatic`` and ``aif-full``,
``aif-plan2``, ``aif-si2``, ``aif-learn-a``), so a comparison cannot accidentally
measure a different rung than the one it reports.
"""

MODEL_KEYS = frozenset({"A", "B", "C", "D", "E", "action_names", "name", "positional_actions"})


class CompareUsageError(ValueError):
    """The command cannot be configured as asked; nothing was run."""


def parse_aif_options(pairs: Sequence[str]) -> dict[str, Any]:
    """Parse ``key=value`` AIF options into typed values.

    Booleans accept ``true``/``false`` (case-insensitive), integers and floats are
    parsed as themselves, and anything else stays a string. Unknown keys,
    duplicates and a value that cannot be typed raise
    :class:`CompareUsageError`.
    """
    options: dict[str, Any] = {}
    for pair in pairs:
        key, separator, raw = pair.partition("=")
        key = key.strip()
        raw = raw.strip()
        if not separator or not key or not raw:
            raise CompareUsageError(f"--aif-options expects key=value, received {pair!r}")
        if key not in AIF_OPTION_KEYS:
            allowed = ", ".join(sorted(AIF_OPTION_KEYS))
            raise CompareUsageError(
                f"unknown AIF option {key!r}; shared options are {allowed}. Which rung an "
                "agent is comes from its registry name (for example aif-plan2, aif-si2, "
                "aif-learn-a), not from an option"
            )
        if key in options:
            raise CompareUsageError(f"AIF option {key!r} was given twice")
        lowered = raw.lower()
        if lowered in {"true", "false"}:
            options[key] = lowered == "true"
            continue
        try:
            options[key] = int(raw)
            continue
        except ValueError:
            pass
        try:
            options[key] = float(raw)
        except ValueError as exc:
            raise CompareUsageError(
                f"AIF option {key!r} must be true/false, an integer or a number, received {raw!r}"
            ) from exc
    if "deterministic" in options and not isinstance(options["deterministic"], bool):
        raise CompareUsageError("AIF option 'deterministic' must be true or false")
    if "max_plan_nodes" in options and not isinstance(options["max_plan_nodes"], int):
        raise CompareUsageError("AIF option 'max_plan_nodes' must be an integer")
    return options


def read_model_json(path: str) -> dict[str, Any]:
    """Read a discrete-model document and return ``DiscreteModel.build`` kwargs."""
    try:
        payload = json.loads(Path(path).read_text())
    except OSError as exc:
        raise CompareUsageError(f"{path}: cannot be read ({exc.strerror})") from exc
    except json.JSONDecodeError as exc:
        raise CompareUsageError(f"{path}: not valid JSON ({exc.msg} at line {exc.lineno})") from exc
    if not isinstance(payload, dict):
        raise CompareUsageError(f"{path}: the document must be a JSON object")
    unknown = sorted(set(payload) - MODEL_KEYS)
    if unknown:
        raise CompareUsageError(
            f"{path}: unknown keys {unknown}; a model carries {sorted(MODEL_KEYS)}"
        )
    missing = sorted({"A", "B", "C", "D", "action_names"} - set(payload))
    if missing:
        raise CompareUsageError(f"{path}: missing required keys {missing}")
    return payload


def _aif_names(roster: Sequence[str]) -> tuple[str, ...]:
    return tuple(name for name in roster if name.startswith(AIF_PREFIX))


def _build_factories(
    roster: Sequence[str],
    *,
    spec: GameSpec | None,
    model_document: Mapping[str, Any] | None,
    gnn_path: str | None,
    aif_options: Mapping[str, Any],
    binding: GameBinding | None = None,
    flattened: FlattenedEquivalent | None = None,
) -> dict[str, Callable[[], Agent]]:
    """Return a factory for every agent that the registry cannot build alone."""
    names = _aif_names(roster)
    if not names:
        return {}
    if flattened is not None:
        if model_document is not None or gnn_path is not None:
            raise CompareUsageError(
                "--flatten-model reads the model from the document itself, so it is not "
                "combined with --model-json or --model"
            )
        return {name: partial(_build_flat_agent, name, flattened, aif_options) for name in names}
    if model_document is None and gnn_path is None:
        raise CompareUsageError(
            "the roster includes "
            + ", ".join(names)
            + "; an active-inference agent needs a model, so pass --model-json "
            "(a discrete A/B/C/D document), --model (a GNN document) or "
            "--flatten-model (a declared GNN document reduced to a single factor)"
        )
    if model_document is not None and gnn_path is not None:
        raise CompareUsageError("pass either --model-json or --model, not both")
    if gnn_path is not None:
        if aif_options:
            raise CompareUsageError(
                "--aif-options applies to --model-json; a GNN document declares its own "
                "agent parameters, so options would be ambiguous"
            )
        if len(names) > 1:
            raise CompareUsageError(
                "--model names one GNN document, so it declares one agent; the roster "
                "asks for " + ", ".join(names) + ", which would all be rendered from the "
                "same document and compared with themselves. Pass one active-inference "
                "name, or use --model-json for a ladder comparison."
            )
        if spec is None:
            raise CompareUsageError("--model needs a loaded game declaration")
        if binding is None or not binding.complete:
            missing = (
                ["observation_encoder", "action_map"]
                if binding is None
                else [
                    name
                    for name, value in (
                        ("observation_encoder", binding.observation_encoder),
                        ("action_map", binding.action_map),
                    )
                    if value is None
                ]
            )
            game_name = getattr(spec, "name", "the game")
            raise CompareUsageError(
                f"{game_name} cannot be played by a GNN-rendered agent yet: its hooks "
                f"module does not export {', '.join(missing)}. A game's observation "
                "encoder and action map belong to the games lane; add them to that "
                "game's hooks.py, or use --model-json for a self-contained discrete model"
            )
        return {name: partial(_build_gnn_agent, gnn_path, spec, binding) for name in names}
    assert model_document is not None
    return {
        name: partial(_build_json_agent, name, model_document, aif_options) for name in names
    }


def _build_gnn_agent(
    gnn_path: str,
    spec: GameSpec,
    binding: GameBinding,
) -> Agent:
    """Render the GNN document with the game's encoder and action map."""
    from gnn_cards.aif.gnn_binding import load_gnn_agent

    return load_gnn_agent(
        gnn_path,
        spec,
        backend="numpy",
        observation_encoder=binding.observation_encoder,
        action_map=binding.action_map,
    )


def _build_json_agent(
    name: str,
    document: Mapping[str, Any],
    aif_options: Mapping[str, Any],
) -> Agent:
    model = DiscreteModel.build(**dict(document))
    return cast(Agent, build(name, model=model, **dict(aif_options)))


def _build_flat_agent(
    name: str,
    flattened: FlattenedEquivalent,
    aif_options: Mapping[str, Any],
) -> Agent:
    """Build one ladder agent on the flattened equivalent of a declared document."""
    model = DiscreteModel.build(
        **flattened.model_json, observation_encoder=flattened.model.observation_encoder
    )
    return cast(Agent, build(name, model=model, **dict(aif_options)))


def _flatten_requested(
    args: argparse.Namespace,
    binding: GameBinding | None,
) -> FlattenedEquivalent | None:
    """Flatten the ``--flatten-model`` document, or return ``None``.

    The flattened model reads the game's published multi-factor observation key
    (``model_observation_indices``, one index per modality) rather than the game's
    own encoder, which takes the legal-action set a single-factor model's encoder
    signature does not carry.

    An equivalence failure propagates as the loader's own error: the CLI refuses
    the comparison and the rung is reported not run rather than approximated.
    """
    del binding
    if not args.flatten_model:
        return None
    if args.flatten_tolerance is not None and args.flatten_tolerance <= 0.0:
        raise CompareUsageError("--flatten-tolerance must be positive")
    from gnn_cards.bench.flatten import flatten_document

    action_names = None
    if args.flatten_action_names:
        action_names = tuple(
            part.strip() for part in args.flatten_action_names.split(",") if part.strip()
        )
    options: dict[str, Any] = {}
    if args.flatten_tolerance is not None:
        options["tolerance"] = float(args.flatten_tolerance)
    return flatten_document(args.flatten_model, action_names=action_names, **options)


def _flatten_probe_requested(
    args: argparse.Namespace,
    metadata: Any,
    roster: Sequence[str],
    flattened: FlattenedEquivalent | None,
    aif_options: Mapping[str, Any],
) -> FlatteningProbe | None:
    """Probe a reduced rung against what the engine publishes, before the match.

    The rungs that reported ``not_run`` for Leduc did so from inside a match, one
    deal at a time, with no statement of what the engine had published. The probe
    asks the same question at configuration time: the reduced rung plays a bounded,
    seeded set of deals through the real engine, and a model the engine's own
    publications can kill is refused before a match is reported. Its width and seed
    travel in the receipt, so a narrowed probe cannot pass unnoticed.
    """
    if flattened is None:
        return None
    deals = int(args.flatten_probe_deals)
    if deals <= 0:
        raise CompareUsageError("--flatten-probe-deals must be positive")
    return probe_flattened_consumption(
        game=metadata.name,
        spec=cast(GameSpec, metadata),
        flattened=flattened,
        rungs=_aif_names(roster),
        aif_options=aif_options,
        deals=deals,
        root_seed=int(args.root_seed),
    )


def _group_differences(
    episodes: Sequence[Mapping[str, Any]],
    left: int,
    right: int,
) -> list[float]:
    """Return one paired difference per duplicate group, ``left`` minus ``right``.

    Duplicate seatings of one deal are averaged inside their group, which is the
    unit the harness's own comparison statistic uses: a pair interval has one
    value per deal, not one per episode.
    """
    by_group: dict[int, list[tuple[float, float]]] = {}
    for row in episodes:
        payoffs = row["payoffs"]
        by_group.setdefault(int(row["group_id"]), []).append(
            (float(payoffs[left]), float(payoffs[right]))
        )
    return [
        float(np.mean([left_value for left_value, _ in pairs]))
        - float(np.mean([right_value for _, right_value in pairs]))
        for _, pairs in sorted(by_group.items())
    ]


def reference_family(
    episodes: Sequence[Mapping[str, Any]],
    agents: Sequence[str],
    reference: str,
    *,
    root_seed: int,
    experiment: str,
    resamples: int = 2000,
    confidence: float = 0.95,
    alpha: float = 0.05,
    bit_generator: str = "PCG64DXSM",
) -> list[dict[str, Any]]:
    """Compare every other agent against the reference, with Holm adjustment.

    Each row is oriented as ``reference - other`` regardless of the order the
    harness listed the pair in, so a positive estimate always means the reference
    earned more. ``pvalue`` is a paired bootstrap p-value and ``holm_pvalue`` its
    family-adjusted counterpart across the reference's comparisons, which is the
    family a ladder reading actually asks about.
    """
    if reference not in agents:
        raise CompareUsageError(f"reference {reference!r} is not in the roster")
    others = [name for name in agents if name != reference]
    raw: list[dict[str, Any]] = []
    for other in others:
        left = list(agents).index(reference)
        right = list(agents).index(other)
        differences = _group_differences(episodes, left, right)
        label = f"{reference} - {other}"
        tree = matchup_tree(
            root_seed, experiment, "+".join(agents), bit_generator=bit_generator
        ).child("analysis")
        interval = paired_bootstrap_ci(
            differences,
            rng=tree.generator("bootstrap", label),
            resamples=resamples,
            confidence=confidence,
        )
        pvalue = paired_bootstrap_pvalue(
            differences,
            rng=tree.generator("pvalue", label),
            resamples=resamples,
        )
        raw.append(
            {
                "reference": reference,
                "other": other,
                "label": label,
                "estimate": interval.estimate,
                "low": interval.low,
                "high": interval.high,
                "se": interval.se,
                "effect_size": effect_size_paired(differences),
                "groups": interval.blocks,
                "differences": interval.n,
                "pvalue": pvalue,
            }
        )
    adjusted = holm_adjust([float(row["pvalue"]) for row in raw]) if raw else ()
    for row, holm in zip(raw, adjusted, strict=True):
        row["holm_pvalue"] = holm
        row["alpha"] = alpha
        row["significant_after_holm"] = bool(holm <= alpha)
    return raw


def run_comparison(
    cfg: MatchConfig,
    metadata: Any,
    *,
    driver: EpisodeDriver | None,
    factories: Mapping[str, Callable[[], Agent]] | None,
    workers: int | None,
    reference: str | None = None,
    probe: EngineProbe | None = None,
    flatten_probe: FlatteningProbe | None = None,
    model_source: Mapping[str, Any] | None = None,
    game_source: Mapping[str, Any] | None = None,
) -> tuple[MatchReport, EngineProbe]:
    """Probe the engine, then run the match or record why it could not run.

    ``reference`` defaults to the first agent in the match. The returned report
    carries the reference comparison family, the engine probe, the driver that
    played and where the game declaration came from, so one receipt holds the
    numbers and their provenance. ``flatten_probe`` refuses a reduced rung before
    the engine probe runs, because a reduction the engine's own publications can
    kill is refused at configuration time rather than after a match is reported.
    """
    chosen = reference or cfg.agents[0]
    if chosen not in cfg.agents:
        raise CompareUsageError(f"reference {chosen!r} is not in the roster")
    if flatten_probe is not None and flatten_probe.refused:
        engine_record = probe or EngineProbe(
            available=True,
            reason=None,
            source="not probed; the flattened reduction was refused before the match",
        )
        report = MatchReport.not_run(cfg, str(flatten_probe.reason), command=cfg.command)
        results = dict(report.results)
        results["engine"] = engine_record.to_dict()
        results["driver"] = no_driver_identity()
        results["flatten_probe"] = flatten_probe.to_dict()
        if model_source is not None:
            results["model_source"] = dict(model_source)
        if game_source is not None:
            results["game_source"] = dict(game_source)
        return report.with_results(results), engine_record
    if driver is None:
        probe = probe or engine_probe(metadata, root_seed=cfg.root_seed)
        if not probe.available:
            report = MatchReport.not_run(
                cfg,
                f"the L3 engine cannot play {metadata.name}: {probe.reason}",
                command=cfg.command,
            )
            results = dict(report.results)
            results["engine"] = probe.to_dict()
            results["driver"] = no_driver_identity()
            if flatten_probe is not None:
                results["flatten_probe"] = flatten_probe.to_dict()
            if model_source is not None:
                results["model_source"] = dict(model_source)
            if game_source is not None:
                results["game_source"] = dict(game_source)
            return report.with_results(results), probe
        driver = EngineDriver(cast(GameSpec, metadata))
    else:
        probe = probe or EngineProbe(available=True, reason=None)
    try:
        report = run_match(cfg, driver, factories=factories, workers=workers)
    except Exception as exc:  # a driver that fails mid-match is not a result
        report = MatchReport.not_run(
            cfg,
            f"the match failed after the engine probe passed: {type(exc).__name__}: {exc}",
            command=cfg.command,
        )
        results = dict(report.results)
        results["engine"] = probe.to_dict()
        results["driver"] = driver_identity(driver)
        if flatten_probe is not None:
            results["flatten_probe"] = flatten_probe.to_dict()
        if model_source is not None:
            results["model_source"] = dict(model_source)
        if game_source is not None:
            results["game_source"] = dict(game_source)
        return report.with_results(results), probe
    family = reference_family(
        report.receipt.episodes,
        cfg.agents,
        chosen,
        root_seed=cfg.root_seed,
        experiment=cfg.experiment,
        resamples=cfg.bootstrap_resamples,
        confidence=cfg.confidence,
        bit_generator=cfg.bit_generator,
    )
    results = dict(report.results)
    results["reference"] = chosen
    results["reference_comparisons"] = family
    results["engine"] = probe.to_dict()
    results["driver"] = driver_identity(driver)
    if flatten_probe is not None:
        results["flatten_probe"] = flatten_probe.to_dict()
    if model_source is not None:
        results["model_source"] = dict(model_source)
    if game_source is not None:
        results["game_source"] = dict(game_source)
    return report.with_results(results), probe


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the comparison CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m gnn_cards.bench.compare",
        description=(
            "Run one paired comparison of a reference agent against baselines on a "
            "named game and write a receipt. Exit 0 only when the comparison ran; "
            "exit 2 when it could not run, with the reason in the receipt."
        ),
        epilog=(
            "Roster names come from gnn_cards.agents.registry. The first name is the "
            "reference unless --reference says otherwise; the roster is reordered so "
            "the reference is first. The ordered roster determines the matchup stream "
            "and rotation schedule. Comparisons report reference minus baseline, with a "
            "paired bootstrap interval and a Holm-adjusted p-value."
        ),
    )
    parser.add_argument("--game", required=True, help="registered game name")
    parser.add_argument(
        "--agents",
        required=True,
        help="comma-separated registry names, one per seat; the first is the reference",
    )
    parser.add_argument("--reference", default=None, help="roster name to compare against")
    parser.add_argument("--deals", type=int, default=200, help="duplicate deal groups")
    parser.add_argument("--root-seed", type=int, default=0, help="root seed for the CRN tree")
    parser.add_argument("--experiment", default="compare", help="CRN experiment label")
    parser.add_argument("--workers", type=int, default=1, help="process workers for the match")
    parser.add_argument("--budget-ms", type=float, default=None, help="equalised decision budget")
    parser.add_argument(
        "--players", type=int, default=None, help="override the declared seat count"
    )
    parser.add_argument("--model-json", default=None, help="discrete model document (A/B/C/D)")
    parser.add_argument("--model", default=None, help="GNN document for the AIF agents")
    parser.add_argument(
        "--flatten-model",
        default=None,
        help="declared multi-factor GNN document, flattened to a single-factor equivalent",
    )
    parser.add_argument(
        "--flatten-action-names",
        default=None,
        metavar="A,B",
        help="labels for the flattened action axis (positions, not fixed actions)",
    )
    parser.add_argument(
        "--flatten-tolerance",
        type=float,
        default=None,
        help="prior-solve tolerance; a larger disagreement is refused, not smoothed",
    )
    parser.add_argument(
        "--flatten-out",
        default=None,
        help="write the flattened model as a --model-json document (re-runnable)",
    )
    parser.add_argument(
        "--flatten-probe-deals",
        type=int,
        default=DEFAULT_PROBE_DEALS,
        help=(
            "deals the pre-match consumption probe plays on a --flatten-model reduction; "
            "the probe's width and seed are recorded in the receipt, so it cannot be "
            "narrowed into silence"
        ),
    )
    parser.add_argument(
        "--aif-options",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="shared AIF option, repeatable (beta, gamma, deterministic, ...)",
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--strict-budgets", action="store_true")
    parser.add_argument("--out", default=None, help="write the JSON receipt here")
    parser.add_argument("--report", default=None, help="write the Markdown report here")
    parser.add_argument("--quiet", action="store_true", help="do not print the summary")
    return parser


def _resolve_roster(args: argparse.Namespace, players: int) -> tuple[str, ...]:
    roster = tuple(part.strip() for part in args.agents.split(",") if part.strip())
    if not roster:
        raise CompareUsageError("--agents must name at least one agent")
    if len(set(roster)) != len(roster):
        raise CompareUsageError(f"--agents repeats a name: {args.agents!r}")
    known = set(available())
    unknown = [name for name in roster if name not in known]
    if unknown:
        raise CompareUsageError(
            f"unknown agent {unknown[0]!r}; registered agents: {', '.join(sorted(known))}"
        )
    if len(roster) != players:
        raise CompareUsageError(
            f"the game declares {players} seats but --agents names {len(roster)}; "
            "one agent plays each seat, so pass exactly "
            f"{players} names" + ("" if players == 2 else "s")
        )
    reference = args.reference or roster[0]
    if reference not in roster:
        raise CompareUsageError(f"--reference {reference!r} is not in the roster")
    others = [name for name in roster if name != reference]
    ordered = (reference, *others)
    return ordered


def _command_line(argv: Sequence[str]) -> str:
    return "python -m gnn_cards.bench.compare " + " ".join(shlex.quote(part) for part in argv)


def _summary(report: MatchReport, probe: EngineProbe) -> str:
    lines = [
        f"status: {report.receipt.status}",
        f"digest: {report.receipt.digest}",
        f"sample size: {report.receipt.sample_size}",
    ]
    if probe.reason is not None:
        lines.append(f"engine: unavailable ({probe.reason})")
    if report.results.get("reason"):
        lines.append(f"reason: {report.results['reason']}")
    for row in report.results.get("summary", ()):
        if str(row["metric"]).startswith("mean_payoff["):
            lines.append(f"{row['metric']} = {row['value']}")
    for row in report.results.get("reference_comparisons", ()):
        lines.append(
            f"{row['label']}: {row['estimate']:+.4f} "
            f"[{row['low']:+.4f}, {row['high']:+.4f}] "
            f"p={row['pvalue']:.4f} holm={row['holm_pvalue']:.4f}"
        )
    return "\n".join(lines)


def _markdown(report: MatchReport, *, metadata: Any, probe: EngineProbe) -> str:
    body = [f"# Comparison: {report.config.game}", ""]
    body.append(f"- status: `{report.receipt.status}`")
    body.append(f"- digest: `{report.receipt.digest}`")
    body.append(f"- command: `{report.receipt.command}`")
    body.append(f"- root seed: {report.receipt.root_seed}")
    body.append(f"- sample size: {report.receipt.sample_size} episodes")
    if metadata is not None:
        body.append(
            f"- game declaration: `{metadata.source}` "
            f"(digest `{metadata.digest[:16]}...`, {metadata.n_players} seats, "
            f"deck `{metadata.deck}`)"
        )
    if probe.reason is not None:
        body.append(f"- engine probe: unavailable, reason `{probe.reason}`")
    if report.receipt.status != "ran":
        body.append("")
        body.append(f"**Not run.** {report.results.get('reason', 'no reason recorded')}")
        return "\n".join(body) + "\n"
    body.append("")
    body.append("## Payoffs")
    body.append("")
    body.append("| agent | mean | sd | se | episodes |")
    body.append("|---|---|---|---|---|")
    summary = {str(row["metric"]): row["value"] for row in report.results.get("summary", ())}
    for name in report.config.agents:
        body.append(
            f"| {name} | {summary[f'mean_payoff[{name}]']:.4f} "
            f"| {summary[f'sd_payoff[{name}]']:.4f} "
            f"| {summary[f'se_payoff[{name}]']:.4f} "
            f"| {summary[f'episodes[{name}]']} |"
        )
    family = report.results.get("reference_comparisons", ())
    if family:
        reference = report.results.get("reference")
        body.append("")
        body.append(
            f"## {reference} against each baseline (positive means {reference} earned more)"
        )
        body.append("")
        level = report.config.confidence * 100
        body.append(f"| comparison | estimate | {level:g}% CI | dz | p | Holm p | significant |")
        body.append("|---|---|---|---|---|---|---|")
        for row in family:
            effect = "—" if row["effect_size"] is None else f"{row['effect_size']:.3f}"
            body.append(
                f"| {row['label']} | {row['estimate']:+.4f} "
                f"| [{row['low']:+.4f}, {row['high']:+.4f}] "
                f"| {effect} | {row['pvalue']:.4f} "
                f"| {row['holm_pvalue']:.4f} "
                f"| {'yes' if row['significant_after_holm'] else 'no'} |"
            )
    notes = report.results.get("notes", ())
    if notes:
        body.append("")
        body.append("## Notes")
        body.append("")
        body.extend(f"- {note}" for note in notes)
    return "\n".join(body) + "\n"


def main(argv: Sequence[str] | None = None, *, driver: EpisodeDriver | None = None) -> int:
    """Run the comparison CLI; returns the process exit code.

    ``driver`` exists for tests: it replaces the engine driver *and* the probe, so
    a test can exercise the CLI's bookkeeping without claiming the engine plays a
    game it cannot play yet.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    command = _command_line(argv)
    try:
        if args.players is not None and args.players <= 0:
            raise CompareUsageError("--players must be positive")
        metadata, game_source = load_game_spec(args.game, players=args.players)
        roster = _resolve_roster(args, metadata.n_players)
        shipped_gnn: dict[str, Any] | None = None
        if "gnn" in roster:
            from gnn_cards.gnn import play_document_hashes

            digest = play_document_hashes().get(metadata.name)
            if digest is None:
                raise CompareUsageError(f"{metadata.name} has no GNN player decisions")
            shipped_gnn = {"document_sha256": digest, "seats": metadata.n_players}
        cfg = MatchConfig(
            game=metadata.name,
            agents=roster,
            n_deals=args.deals,
            budget_ms=args.budget_ms,
            root_seed=args.root_seed,
            experiment=args.experiment,
            bootstrap_resamples=args.bootstrap_resamples,
            confidence=args.confidence,
            strict_budgets=args.strict_budgets,
            command=command,
        )
        aif_options = parse_aif_options(args.aif_options)
        model_document = read_model_json(args.model_json) if args.model_json else None
        needs_binding = bool(args.model or args.flatten_model)
        binding = read_game_binding(metadata.name) if needs_binding else None
        flattened = _flatten_requested(args, binding)
        flatten_probe = _flatten_probe_requested(
            args, metadata, roster, flattened, aif_options
        )
        if flattened is not None and args.flatten_out:
            Path(args.flatten_out).write_text(json.dumps(flattened.model_json, indent=2) + "\n")
        factories = _build_factories(
            roster,
            # GameMetadata carries name/n_players/deck/params, but the protocol
            # declares them writable and a frozen declaration is not.
            spec=cast(GameSpec, metadata),
            model_document=model_document,
            gnn_path=args.model,
            aif_options=aif_options,
            binding=binding,
            flattened=flattened,
        )
    # UnknownGameError is a KeyError and GameMetadataError a ValueError, so this
    # also covers a games-lane loader raising its own declaration error.
    except (CompareUsageError, KeyError, ValueError, ImportError) as exc:
        print(f"cannot configure the comparison: {exc}", file=sys.stderr)
        return 2

    model_source: dict[str, Any] = {"kind": "registry-only"}
    if flattened is not None:
        model_source = dict(flattened.to_dict())
    elif model_document is not None:
        model_source = {"kind": "model-json", "path": str(args.model_json)}
    elif args.model is not None:
        model_source = {"kind": "gnn-model", "path": str(args.model)}
        if binding is not None:
            model_source["binding"] = binding.to_dict()
    if shipped_gnn is not None:
        if model_source["kind"] == "registry-only":
            model_source = {"kind": "shipped-gnn", **shipped_gnn}
        else:
            model_source["shipped_gnn"] = shipped_gnn

    probe = (
        None
        if driver is None
        else EngineProbe(available=True, reason=None, source="injected driver")
    )
    report, probe = run_comparison(
        cfg,
        metadata,
        driver=driver,
        factories=factories,
        workers=args.workers,
        reference=roster[0],
        probe=probe,
        flatten_probe=flatten_probe,
        model_source=model_source,
        game_source=game_source,
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report.to_json() + "\n")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(_markdown(report, metadata=metadata, probe=probe))
    if not args.quiet:
        print(_summary(report, probe))
    return 0 if report.receipt.status == "ran" else 2


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
