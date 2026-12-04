"""Read-only dashboard views of the packaged classical validation records."""

from __future__ import annotations

import hashlib
import json
import shlex
from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import isfinite
from typing import Any, Literal

from gnn_cards.eval.evaluators import HAND_CLASS_NAMES
from gnn_cards.validation.golden import record_path


class EvidenceError(RuntimeError):
    """A packaged evidence record could not be read or interpreted."""


@dataclass(frozen=True, slots=True)
class Sample:
    size: int
    unit: str

    def __post_init__(self) -> None:
        if type(self.size) is not int or self.size <= 0:
            raise ValueError("evidence sample size must be a positive integer")


@dataclass(frozen=True, slots=True)
class Uncertainty:
    method: str
    standard_error: float | None = None
    lower: float | None = None
    upper: float | None = None
    confidence: float | None = None

    def __post_init__(self) -> None:
        _require_numbers(self.standard_error, self.lower, self.upper, self.confidence)
        if self.standard_error is not None and self.standard_error < 0:
            raise ValueError("evidence standard error cannot be negative")
        _require_interval(self.lower, self.upper)
        if self.confidence is not None and not 0 < self.confidence < 1:
            raise ValueError("evidence confidence must be between zero and one")


@dataclass(frozen=True, slots=True)
class Reference:
    """A comparison point or acceptance band in the measurement's units."""

    label: str
    value: float | None = None
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self) -> None:
        _require_numbers(self.value, self.lower, self.upper)
        _require_interval(self.lower, self.upper)


@dataclass(frozen=True, slots=True)
class Measurement:
    id: str
    label: str
    kind: Literal["exact", "sampled", "diagnostic"]
    value: int | float
    unit: str
    estimand: str
    sample: Sample | None = None
    uncertainty: Uncertainty | None = None
    reference: Reference | None = None
    note: str = ""

    def __post_init__(self) -> None:
        _require_number(self.value)
        if self.kind == "exact" and (self.sample is not None or self.uncertainty is not None):
            raise ValueError("exact evidence cannot carry sampling metadata")
        if self.kind == "sampled" and self.sample is None:
            raise ValueError("sampled evidence must identify its sample unit and size")


@dataclass(frozen=True, slots=True)
class Point:
    x: str | int | float
    y: int | float
    low: float | None = None
    high: float | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.x, str):
            _require_number(self.x)
        _require_number(self.y)
        _require_numbers(self.low, self.high)
        _require_interval(self.low, self.high)


@dataclass(frozen=True, slots=True)
class Series:
    label: str
    points: list[Point]


@dataclass(frozen=True, slots=True)
class Plot:
    id: str
    title: str
    kind: Literal["bar", "line", "interval"]
    x_label: str
    y_label: str
    unit: str
    series: list[Series]
    note: str
    group: str | None = None
    model_scope: str | None = None
    reference_y: float | None = None
    dodge: bool = False

    def __post_init__(self) -> None:
        _require_numbers(self.reference_y)


@dataclass(frozen=True, slots=True)
class Source:
    path: str
    sha256: str
    command: str
    seed: int
    bit_generator: str

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value for value in (
            self.command, self.bit_generator
        )) or type(self.seed) is not int or self.seed < 0:
            raise ValueError("evidence provenance has invalid command or random stream metadata")


def _require_number(value: int | float) -> None:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("evidence values must be numeric and finite")


def _require_numbers(*values: int | float | None) -> None:
    for value in values:
        if value is not None:
            _require_number(value)


def _require_interval(lower: float | None, upper: float | None) -> None:
    if ((lower is None) != (upper is None)
            or (lower is not None and upper is not None and lower > upper)):
        raise ValueError("evidence interval bounds are invalid")


def _percent(fraction: int | float) -> float:
    _require_number(fraction)
    return 100.0 * fraction


def _blackjack(record: dict[str, Any]) -> tuple[list[Measurement], list[Plot]]:
    estimate = record["estimate"]
    counting = record["counting"]
    systems = record["dealer"]["systems"]
    interval = estimate["ci95"]
    band = estimate["acceptance_band"]
    decks = record["rules"]["decks"]
    measures = [
        Measurement(
            "player-return", "Basic-strategy player return", "sampled",
            _percent(estimate["mean_edge"]), "%",
            "Mean net player settlement per unit initially wagered.",
            sample=Sample(estimate["rounds"], "fresh-shoe rounds"),
            uncertainty=Uncertainty(
                "Normal approximation", _percent(estimate["standard_error"]),
                _percent(interval[0]), _percent(interval[1]), 0.95,
            ),
            reference=Reference(
                "Recorded reference point and acceptance band",
                _percent(estimate["published_point"]), _percent(band[0]), _percent(band[1]),
            ),
            note=(
                f"{decks} decks with the committed basic-strategy chart. A negative return "
                "means a loss for the player. Standard error is in percentage points."
            ),
        ),
        Measurement(
            "dealer-bust-ace", "Dealer bust with an ace up", "exact",
            _percent(systems["six_deck"]["by_upcard"]["ace"]["bust"]), "%",
            "Dealer bust probability conditional on an ace upcard in the finite shoe.",
            note=f"{decks}-deck composition and stand-on-soft-seventeen rule.",
        ),
        Measurement(
            "counting-slope", "Return slope by Hi-Lo true count", "sampled",
            _percent(counting["slope_per_true_count"]), "percentage points per true-count unit",
            "Least-squares slope of basic-strategy return on true count.",
            sample=Sample(counting["rounds"], "rounds within dealt-down shoes"),
            note=(
                "Rounds within a shoe share depletion history. The record supplies ordinary "
                "round-level errors; shoe-level uncertainty is unavailable."
            ),
        ),
    ]
    series = [
        Series(label, [Point(upcard, _percent(totals["bust"]))
                       for upcard, totals in systems[key]["by_upcard"].items()])
        for key, label in (
            ("single_deck", "Single deck"), ("six_deck", f"{decks} decks"),
            ("infinite", "Infinite deck"),
        )
    ]
    return measures, [Plot(
        "dealer-bust", "Dealer bust probability by upcard", "line", "Dealer upcard",
        "Conditional probability", "%", series,
        "Exhaustive dealer calculations under stand-on-soft-seventeen. No sampling interval.",
    )]


def _baccarat(record: dict[str, Any]) -> tuple[list[Measurement], list[Plot]]:
    edges = record["enumeration"]["edges"]
    targets = record["enumeration"]["targets"]
    decks = record["rules"]["decks"]
    measures = [
        Measurement(
            f"{bet}-edge", f"{bet.title()} house edge", "exact", _percent(edges[bet]), "%",
            f"Expected house gain per unit staked on {bet} under the committed payout rules.",
            reference=Reference("Recorded target", _percent(targets[bet])),
            note=f"Enumerated reachable outcomes without replacement from the {decks}-deck shoe.",
        )
        for bet in ("banker", "player", "tie")
    ]
    engine = record["engine_check"]
    measures.append(Measurement(
        "engine-agreement", "Engine and rule-core agreement", "diagnostic",
        engine["deals"] - len(engine["mismatches"]), "matching coups",
        "Seeded coups with matching cards, payoffs, and seat-0 settlement index.",
        sample=Sample(engine["deals"], "seeded coups"),
        note="A path agreement diagnostic. The exact wager edges use exhaustive enumeration.",
    ))
    return measures, [Plot(
        "wager-edges", "House edge by wager", "bar", "Wager", "Expected house gain", "%",
        [Series("Exact house edge", [Point(bet.title(), _percent(edges[bet]))
                                     for bet in ("banker", "player", "tie")])],
        "The points are exhaustive calculations under the recorded commission and payouts.",
    )]


def _poker_oracle(record: dict[str, Any]) -> tuple[list[Measurement], list[Plot]]:
    oracle = record["oracle"]
    summary = record["summary"]
    analytic = oracle.get("exact_value")
    reference = (
        Reference(f"Analytic equilibrium value ({analytic})", float(Fraction(analytic)))
        if analytic is not None
        else Reference("Exactly evaluated solver profile", oracle["game_value"])
    )
    unit = "ante units per hand"
    return [
        Measurement(
            "profile-value", "Solver profile value", "exact", oracle["game_value"], unit,
            "Expected first-seat payoff of the computed average strategy profile.",
            reference=reference if analytic is not None else None,
            note="Chance and outcomes are exhaustively evaluated for the finite-iteration profile.",
        ),
        Measurement(
            "exploitability", "Solver profile exploitability", "exact",
            oracle["exploitability"], unit,
            "Mean of the two exact unilateral best-response values in own-payoff units.",
            note="A property of the computed profile in the declared heads-up zero-sum game.",
        ),
        Measurement(
            "sampled-value", "Sampled profile value", "sampled",
            summary["mean_payoff_seat_zero"], unit,
            "Mean first-seat payoff from sampled play of the reference strategy in the rule core.",
            sample=Sample(summary["samples"], "deals"),
            uncertainty=Uncertainty(
                "Recorded Monte Carlo standard error", summary["standard_error"]
            ),
            reference=reference,
            note="The record uses a regression tolerance against the reference value.",
        ),
    ], []


def _poker_frequencies(record: dict[str, Any]) -> tuple[list[Measurement], list[Plot]]:
    card_spaces = [("five_card", "Five-card"), ("seven_card", "Seven-card")]
    measures = [
        Measurement(
            key.replace("_", "-"), f"{label} population", "exact", record[key]["sets"],
            "card sets", f"Number of distinct {label.lower()} French-deck sets.",
            note="Exact count by rank-pattern decomposition and suit multiplicity.",
        )
        for key, label in card_spaces
    ]
    sample = record["classifier_sample"]
    measures.append(Measurement(
        "classifier-mismatches", "Recorded seven-card disagreement examples", "diagnostic",
        len(sample["disagreements"]), "examples",
        "Retained examples where the decomposition and concrete evaluator disagree.",
        sample=Sample(sample["hands"], "seven-card hands"),
        note="The record retains up to five examples. It does not store a full mismatch count.",
    ))
    series = [
        Series(label, [
            Point(kind.replace("_", " "), _percent(record[key]["frequencies"][kind]))
            for kind in HAND_CLASS_NAMES
        ])
        for key, label in card_spaces
    ]
    return measures, [Plot(
        "hand-frequencies", "Best-five hand class frequencies", "bar", "Hand class",
        "Share of card sets", "%", series,
        "Exhaustive combinatorial frequencies, distinct from holding equity or policy returns.",
    )]


def _war(record: dict[str, Any]) -> tuple[list[Measurement], list[Plot]]:
    summary = record["summary"]
    return [
        Measurement(
            "cycle-rate", "Repeated-position rate", "sampled", _percent(summary["cycle_rate"]), "%",
            "Share of sampled initial deals that repeat a complete pre-battle position.",
            sample=Sample(summary["sample_size"], "initial deals"),
            note="This deterministic pickup rule admits cycles. The record gives no interval.",
        ),
        Measurement(
            "terminated-length", "Mean length of terminating games", "sampled",
            summary["battles"]["mean"], "battles",
            "Mean top-level battles conditional on termination.",
            sample=Sample(summary["battles"]["count"], "terminated games"),
            note="The average covers terminating games, with no sampling interval in the record.",
        ),
    ], []


def _shuffle(record: dict[str, Any]) -> tuple[list[Measurement], list[Plot]]:
    decks = record["decks"]
    name, worst = max(decks.items(), key=lambda item: item[1]["ratio"])
    note = (
        "The statistic checks position marginals and can miss dependence within a shuffle. "
        "This diagnostic supplies no proof of a uniform permutation law."
    )
    return [Measurement(
        "largest-ratio", "Largest position-statistic ratio", "diagnostic", worst["ratio"], "ratio",
        "Maximum, across recorded decks, of worst-position statistic divided by its cutoff.",
        sample=Sample(worst["samples"], f"shuffles of {name}"),
        reference=Reference("Normalized per-position cutoff", 1.0), note=note,
    )], [Plot(
        "position-diagnostics", "Shuffle position diagnostics by deck", "bar", "Deck",
        "Worst-position statistic divided by cutoff", "ratio",
        [Series("Recorded ratio", [Point(deck, row["ratio"]) for deck, row in decks.items()])],
        note,
    )]


_RecordView = Callable[[dict[str, Any]], tuple[list[Measurement], list[Plot]]]


def _inference_audit(record: dict[str, Any]) -> tuple[list[Measurement], list[Plot]]:
    games = record["games"]
    sample_unit = "projected decisions on fixed trajectories"
    measures = [
        Measurement(
            f"{game['game']}-marginal-gap",
            f"{game['game'].title()} maximum marginal gap",
            "diagnostic", game["max_factor_tv"], "total variation",
            "Largest factor-level distance between runtime and enumerated joint marginals.",
            sample=Sample(game["decisions"], sample_unit),
            note=(
                f"{game['first_decisions']} initial and {game['later_decisions']} later decisions "
                f"across {len(game['players'])} seat-count settings."
            ),
        )
        for game in games
    ]
    plots = [Plot(
        "audit-coverage", "Audited decisions by game", "bar", "Game", "Decisions", "count",
        [
            Series(label, [Point(game["game"].title(), game[key]) for game in games])
            for label, key in (
                ("Initial prior", "first_decisions"), ("Transition prior", "later_decisions"),
            )
        ],
        "Later decisions use the previous selected control to advance the belief.",
    ), Plot(
        "marginal-gaps", "Runtime and joint-reference marginal differences", "bar", "Model",
        "Largest factor-level distance per decision", "total variation",
        [
            Series(label, [Point(row["game"].title(), row[field]) for row in games])
            for label, field in (
                ("Mean across audited decisions", "mean_max_factor_tv"),
                ("Largest gap", "max_factor_tv"),
            )
        ],
        "Fixed case set without sampling intervals. Policy arithmetic is checked separately.",
    )]
    summary = record["summary"]
    for key, label in (
        ("max_prior_error", "Predictive prior error"),
        ("max_policy_score_error", "Policy score error"),
        ("max_policy_probability_error", "Policy probability error"),
    ):
        measures.append(Measurement(
            key, label, "diagnostic", summary[key], "maximum absolute error",
            "Largest difference from independent numerical recomputation.",
            sample=Sample(summary["decisions"], sample_unit),
            reference=Reference("Absolute tolerance", record["method"]["absolute_tolerance"]),
        ))
    return measures, plots


_STRATEGY_NAMES = {
    "gnn": "GNN", "rule-informed": "Rule-informed", "rule-stochastic": "Stochastic",
    "random": "Uniform random", "neural-rl": "Neural RL",
    "gnn-learn-a": "GNN · Learn A", "gnn-learn-b": "GNN · Learn B",
    "gnn-learn-ab": "GNN · Learn A + B",
}
_GAME_NAMES = {
    "draw5": "Five-card Draw", "holdem": "Texas Hold'em", "kuhn": "Kuhn poker",
    "leduc": "Leduc poker", "uno": "UNO",
}


def _tournament_interval(result: dict[str, Any], *, paired: bool) -> Uncertainty:
    method = "Paired block bootstrap" if paired else "Complete-block bootstrap"
    return Uncertainty(method, result["se"], result["low"], result["high"], result["confidence"])


def _strategy_tournament(record: dict[str, Any]) -> tuple[list[Measurement], list[Plot]]:
    summary = record["summary"]
    games = record["games"]
    measures = [
        Measurement(
            "tournament-coverage:decision-episodes", "Decision-game episodes",
            "diagnostic", summary["episodes"], "episodes",
            "Seat-rotated evaluations of all candidate strategies at declared table sizes.",
        ),
        Measurement(
            "tournament-coverage:war-episodes", "Automatic War deals",
            "diagnostic", summary["automatic_episodes"], "episodes",
            "Fixed deals through the War rules kernel.",
        ),
    ]
    plots = [Plot(
        "tournament-coverage", "Tournament coverage", "bar", "Configuration", "Episodes", "count",
        [Series("Executed episodes", [
            Point(f"{row['game'].title()} {row['players']}", row["episodes"]) for row in games
        ])],
        "Counts include repeated seatings and policies. Complete deal blocks are the sample units.",
    )]
    for row in games:
        game = row["game"]
        group = f"tournament-{game}-{row['players']}"
        unit = row["outcome_units"]
        sample = Sample(row["blocks"], "independent matched deal blocks")
        means = []
        for item in row["summaries"]:
            policy = item["policy"]
            label = _STRATEGY_NAMES[policy]
            estimate = item["raw_payoff"]
            means.append(Point(label, estimate["estimate"]))
            measures.append(Measurement(
                f"{group}:{policy}:mean", f"{label} mean payoff", "sampled",
                estimate["estimate"], unit, "Mean focal payoff averaged over rotated seats.",
                sample=sample, uncertainty=_tournament_interval(estimate, paired=False),
                note=f"Fixed peers and {row['blocks']} matched blocks in this configuration.",
            ))
            if contrast := item.get("contrast"):
                estimate = contrast["candidate_minus_reference"]
                measures.append(Measurement(
                    f"{group}:{policy}:difference", f"{label} paired difference", "sampled",
                    estimate["estimate"], unit, f"Focal payoff minus {row['reference']}.",
                    sample=sample, uncertainty=_tournament_interval(estimate, paired=True),
                    note=f"Within-configuration Holm-adjusted p = {contrast['holm_pvalue']:.3g}.",
                ))
        plots.append(Plot(
            group, f"{game.title()} payoff by strategy ({row['players']} seats)", "bar", "Strategy",
            "Mean focal payoff", unit, [Series("Mean focal payoff", means)],
            "Fixed-run means. See the table for paired differences and intervals.",
        ))
    return measures, plots


def _benchmark_study(record: dict[str, Any]) -> tuple[list[Measurement], list[Plot]]:
    measures, plots = [], []
    for row in record["focal"]:
        game, players, unit = row["game"], row["players"], row["outcome_units"]
        group = f"study-focal-{game}-{players}"
        sample = Sample(row["blocks"], "independent matched deal blocks")
        points = []
        for item in row["summaries"]:
            policy, value = item["policy"], item["raw_payoff"]
            name = _STRATEGY_NAMES[policy]
            points.append(Point(name, value["estimate"], value["low"], value["high"]))
            measures.append(Measurement(
                f"{group}:{policy}:mean", f"{name} mean focal payoff", "sampled",
                value["estimate"], unit, "Mean payoff averaged across rotated focal seats.",
                sample=sample, uncertainty=_tournament_interval(value, paired=False),
            ))
            if contrast := item.get("contrast"):
                value = contrast["candidate_minus_reference"]
                measures.append(Measurement(
                    f"{group}:{policy}:reference", f"{name} minus rule-informed", "sampled",
                    value["estimate"], unit, "Paired focal difference against the fixed reference.",
                    sample=sample, uncertainty=_tournament_interval(value, paired=True),
                    note=f"Holm-adjusted p = {contrast['holm_pvalue']:.3g} in this configuration.",
                ))
        for pair in row["pairwise_focal"]:
            a, b, value = pair["policy_a"], pair["policy_b"], pair["a_minus_b"]
            measures.append(Measurement(
                f"{group}:{a}:{b}:pair", f"{_STRATEGY_NAMES[a]} minus {_STRATEGY_NAMES[b]}",
                "sampled", value["estimate"], unit, "All-pairs exploratory focal contrast.",
                sample=sample, uncertainty=_tournament_interval(value, paired=True),
                note="Pointwise interval. Both candidates used the same peer roster and deals.",
            ))
        plots.append(Plot(
            group, f"{game.title()} · {players} seats · matched payoff", "interval", "Strategy",
            "Mean focal payoff", unit, [Series("Mean with complete-deal interval", points)],
            "Separate game units. The table includes every candidate pair and reference contrast.",
        ))
    for row in record["head_to_head"]:
        _append_rating_pool(row, measures, plots)
    return measures, plots


def _append_rating_pool(
    row: dict[str, Any], measures: list[Measurement], plots: list[Plot],
) -> None:
    group = f"study-rating-{row['game']}"
    sample = Sample(row["deals"], "independent duplicate deals covering all pairs and seat swaps")
    points = []
    for item in row["ratings"]:
        policy, value = item["policy"], item["elo"]
        name = _STRATEGY_NAMES[policy]
        points.append(Point(name, value, item["low"], item["high"]))
        measures.append(Measurement(
            f"{group}:{policy}:rating", f"{name} rating", "sampled", value, "Elo points",
            "Ridge Bradley-Terry rating relative to the other policies in this game.",
            sample=sample, uncertainty=Uncertainty(
                "Complete-deal percentile bootstrap", lower=item["low"], upper=item["high"],
                confidence=row["rating_model"]["confidence"],
            ), reference=Reference("Game pool center", value=row["rating_center"]),
        ))
    for pair in row["pairs"]:
        a, b = pair["policy_a"], pair["policy_b"]
        score = pair["score_a"]
        fitted = pair["fitted_score_a"]
        residual = 100 * (score["estimate"] - fitted)
        measures.append(Measurement(
            f"{group}:{a}:{b}:score", f"{_STRATEGY_NAMES[a]} vs {_STRATEGY_NAMES[b]}",
            "sampled", score["estimate"], "points per game", "A's score. A draw counts as half.",
            sample=sample, uncertainty=_tournament_interval(score, paired=False),
            note=(f"A won {pair['wins_a']}, drew {pair['draws']}, and lost {pair['losses_a']}. "
                  f"Fitted score {fitted:.1%}. Observed minus fitted {residual:+.1f} percentage "
                  "points on the same deals."),
        ))
    plots.append(Plot(
        group, f"{row['game'].title()} · head-to-head ratings", "interval", "Strategy",
        "Rating", "Elo points", [Series("Within-game rating", points)],
        "This pool uses real seat-swapped matches. Ratings are relative to this game and roster.",
    ))


def _policy_cost_study(record: dict[str, Any]) -> tuple[list[Measurement], list[Plot]]:
    measures, plots = [], []
    for row in record["configurations"]:
        group = f"study-cost-{row['game']}-{row['players']}"
        medians, tails = [], []
        sample = Sample(row["contexts"], "shared projected decision contexts")
        for item in row["policies"]:
            policy = item["policy"]
            name, wall = _STRATEGY_NAMES[policy], item["decision_wall_ms"]
            medians.append(Point(name, wall["p50"]))
            tails.append(Point(name, wall["p95"]))
            model = item["inventory"]
            model_note = model.get("scope", "No stored model arrays.")
            work = item["complexity"]
            complexity = " · ".join(
                f"{key.replace('_', ' ')} {value}" for key, value in work.items()
            )
            cpu = item["decision_cpu_ms"]
            measures.extend([
                Measurement(
                    f"{group}:{policy}:wall", f"{name} median decision wall time", "diagnostic",
                    wall["p50"], "ms", "Elapsed policy scoring time on a shared seat observation.",
                    sample=sample, note=f"p95 {wall['p95']:.4g} ms. {complexity}",
                ),
                Measurement(
                    f"{group}:{policy}:cpu", f"{name} median decision CPU time", "diagnostic",
                    cpu["p50"], "ms", "CPU time on the calling thread.", sample=sample,
                    note=f"p95 {cpu['p95']:.4g} ms.",
                ),
                Measurement(
                    f"{group}:{policy}:fixed", f"{name} fixed tensor cells", "exact",
                    model["fixed_model_entries"], "scalars", "Entries in the fixed model arrays.",
                    note=model_note,
                ),
                Measurement(
                    f"{group}:{policy}:weights", f"{name} learned parameters", "exact",
                    model["learned_parameters"], "scalars", "Entries learned before evaluation.",
                    note=model_note,
                ),
            ])
            for key, label in (
                ("setup_wall_ms", "Construction"), ("reset_wall_ms", "Reset"),
                ("replay_commit_wall_ms", "Observed-action GNN commit"),
                ("multi_action_decision_wall_ms", "Decision with multiple enabled actions"),
            ):
                timing = item[key]
                if timing["n"]:
                    measures.append(Measurement(
                        f"{group}:{policy}:{key}", f"{name} · {label}", "diagnostic",
                        timing["p50"], "ms", "Median wall time for this measured stage.",
                        sample=Sample(timing["n"], "stage calls"),
                        note=f"p95 {timing['p95']:.4g} ms. This is a separate timing boundary.",
                    ))
        plots.append(Plot(
            group, f"{row['game'].title()} · {row['players']} seats · decision latency", "bar",
            "Strategy", "Decision wall time", "ms",
            [Series("Median", medians), Series("95th percentile", tails)],
            "Shared contexts from the stochastic driver. Times describe this runtime and host.",
        ))
    war = record["automatic"]
    sample = Sample(war["episodes"], "seeded automatic deals")
    for name, label in (("wall_seconds", "Wall time"), ("cpu_seconds", "CPU time")):
        measures.append(Measurement(
            f"study-cost-war:{name}", label, "diagnostic", war[name], "s",
            "Total runtime of the automatic War rules kernel.", sample=sample,
            note="War has no player decision or policy parameter inventory.",
        ))
    plots.append(Plot(
        "study-cost-war", "War · automatic rules kernel", "bar", "Clock", "Total time", "s",
        [Series("Automatic War", [Point("Wall", war["wall_seconds"]),
                                  Point("CPU", war["cpu_seconds"])])],
        "Kernel timing for automatic play. Decision-policy timing uses a different boundary.",
    ))
    return measures, plots


def _robust_interval(
    result: dict[str, Any], method: str, confidence: float | None,
) -> Uncertainty:
    return Uncertainty(method, result.get("se"), lower=result["low"], upper=result["high"],
                       confidence=result.get("confidence", confidence))


def _robust_focal(
    label: str, scope: str, rows: list[dict[str, Any]], confidence: float | None,
    measures: list[Measurement], plots: list[Plot],
) -> None:
    focal_id = f"robust-focal-{scope}"
    seed_id = f"robust-seeds-{scope}"
    focal_series: dict[str, list[Point]] = {}
    seed_series: dict[str, list[Point]] = {}
    unit = rows[0]["outcome_units"]
    for row in rows:
        roster = row["roster"]
        roster_name = _STRATEGY_NAMES.get(roster, roster.replace("-", " ").title())
        peer_text = ", ".join(_STRATEGY_NAMES[peer] for peer in row["peers"])
        note = f"Clockwise peers: {peer_text}." if peer_text else "Solo layout."
        sample = Sample(row["deals"], "held-out matched deal blocks")
        for item in row["policies"]:
            policy, result, seeds = item["policy"], item["contrast"], item["seeds"]
            if policy == "rule-informed":
                continue
            name = _STRATEGY_NAMES[policy]
            estimate = result["estimate"]
            focal_series.setdefault(name, []).append(
                Point(roster_name, estimate, result["low"], result["high"]),
            )
            method = ("Crossed training-seed and deal bootstrap" if seeds
                      else "Paired deal bootstrap")
            measures.append(Measurement(
                f"{focal_id}:{roster}:{policy}", f"{name} · {roster_name}", "sampled", estimate,
                unit, "Seat-averaged focal payoff minus rule-informed on the same deals.",
                sample=sample, uncertainty=_robust_interval(result, method, confidence),
                note=f"{note} Average over {len(seeds)} independent training seeds." if seeds
                     else note,
            ))
            for seed in seeds:
                detail = seed["contrast"]
                key = str(seed["training_seed"])
                measures.append(Measurement(
                    f"{focal_id}:{roster}:{policy}:{key}", f"{name} seed {key} · {roster_name}",
                    "sampled", detail["estimate"], unit,
                    "Focal payoff minus rule-informed for this frozen checkpoint.", sample=sample,
                    uncertainty=_robust_interval(detail, "Deal bootstrap conditional on seed",
                                                 confidence),
                    note=f"{note} Checkpoint SHA-256 {seed['checkpoint_sha256']}.",
                ))
        compare = row["neural_vs_gnn"]
        for key, result, method, provenance in [
            ("Seed average", compare["contrast"], "Crossed training-seed and deal bootstrap",
             f"Average over {len(compare['seeds'])} independent training seeds."),
            *((f"Seed {seed['training_seed']}", seed["contrast"],
               "Deal bootstrap conditional on seed",
               f"Checkpoint SHA-256 {seed['checkpoint_sha256']}.")
              for seed in compare["seeds"]),
        ]:
            seed_series.setdefault(key, []).append(
                Point(roster_name, result["estimate"], result["low"], result["high"]),
            )
            measures.append(Measurement(
                f"{seed_id}:{roster}:{key}", f"{key} · {roster_name}", "sampled",
                result["estimate"], unit, "Neural RL focal payoff minus GNN on matched deals.",
                sample=sample, uncertainty=_robust_interval(result, method, confidence),
                note=f"{note} {provenance}",
            ))
    plots.extend([
        Plot(focal_id, label, "interval", "Fixed peer profile", "Payoff difference vs rules", unit,
             [Series(name, points) for name, points in focal_series.items()],
             "A positive contrast favors the candidate. Whiskers show paired deal uncertainty for "
             "fixed policies and crossed seed and deal uncertainty for the neural mean. "
             "These estimates use this game's native payoff unit.",
             group="Opponent and partner sensitivity", model_scope=scope,
             reference_y=0, dodge=True),
        Plot(seed_id, label, "interval", "Fixed peer profile", "Neural RL payoff minus GNN", unit,
             [Series(name, points) for name, points in seed_series.items()],
             "Individual checkpoint intervals condition on that seed. The seed-average interval "
             "resamples training seeds and shared held-out deals separately.",
             group="Training seed sensitivity", model_scope=scope, reference_y=0, dodge=True),
    ])


def _robust_ratings(
    row: dict[str, Any], scope: str, label: str, confidence: float | None,
    models: dict[str, dict[str, Any]], measures: list[Measurement],
) -> Plot:
    group = f"robust-rating-{scope}"
    sample = Sample(row["deals"], "held-out deals with both seat assignments")
    series: dict[str, list[Point]] = {}
    for pool in row["seeds"]:
        seed = str(pool["training_seed"])
        for item in pool["ratings"]:
            policy = item["policy"]
            name = _STRATEGY_NAMES[policy]
            parameters = models[policy]["trainable_parameters"]
            series.setdefault(name, []).append(
                Point(parameters, item["elo"], item["low"], item["high"], f"RL seed {seed}"),
            )
            measures.append(Measurement(
                f"{group}:{seed}:{policy}", f"{name} · RL seed {seed}", "sampled",
                item["elo"], "Elo points", "Ridge Bradley-Terry rating in this game's seed pool.",
                sample=sample, uncertainty=_robust_interval(item, "Deal bootstrap within pool",
                                                             confidence),
                note=f"{parameters} trainable scalars at fit. Neural checkpoint SHA-256 "
                     f"{pool['checkpoint_sha256']}.",
            ))
    return Plot(
        group, label, "interval", "Trainable scalars at fit", "Within-game rating", "Elo points",
        [Series(name, points) for name, points in series.items()],
        "Each pool contains the fixed policies and one frozen neural checkpoint. Overlaid marks "
        "share a parameter count. The study evaluates one neural architecture. Fixed policies "
        "can vary with the pool's neural opponent. Ratings are relative to this game and pool.",
        group="Ratings by model size", model_scope=scope,
    )


def _strategy_robustness(record: dict[str, Any]) -> tuple[list[Measurement], list[Plot]]:
    measures: list[Measurement] = []
    plots: list[Plot] = []
    configs: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in record["focal"]:
        configs.setdefault((row["game"], row["players"]), []).append(row)
    labels = {game: _GAME_NAMES.get(game, game.title()) for game, _ in configs}
    confidence = record.get("confidence")
    for (game, players), rows in configs.items():
        scope = f"{game}-{players}"
        label = f"{labels[game]} · {players} {'seat' if players == 1 else 'seats'}"
        _robust_focal(label, scope, rows, confidence, measures, plots)
    overview: dict[str, list[Point]] = {}
    for item in record["roster_sensitivity"]:
        game, players, policy = item["game"], item["players"], item["policy"]
        if policy == "rule-informed":
            continue
        name = _STRATEGY_NAMES[policy]
        count = item["positive_rosters"]
        overview.setdefault(name, []).append(Point(f"{game.upper()} {players}", count))
        measures.append(Measurement(
            f"robust-overview:{game}-{players}:{policy}",
            f"{labels[game]} · {players} {'seat' if players == 1 else 'seats'} · {name}",
            "diagnostic", count, "profiles",
            "Number of tested peer profiles with positive focal estimate.",
            note=f"Among {item['roster_count']} tested profiles, {item['negative_rosters']} lower "
                 f"and {item['zero_rosters']} zero. Contrast estimates ranged from "
                 f"{item['minimum']:.4g} to {item['maximum']:.4g} {item['outcome_units']}.",
        ))
    if overview:
        plots.insert(0, Plot(
            "robust-overview", "Payoff direction across tested peer profiles", "bar",
            "Game and seats", "Profiles above rule-informed", "count",
            [Series(name, points) for name, points in overview.items()],
            "Counts use observed point directions. Klondike has one solo profile. "
            "Use per-configuration plots for native payoff sizes and uncertainty.",
            group="Overview",
        ))
    for row in record["ratings"]:
        game, players = row["game"], row["players"]
        scope = f"{game}-{players}"
        models = {item["policy"]: item for item in record["models"]
                  if (item["game"], item["players"]) == (game, players)}
        plots.append(_robust_ratings(row, scope, labels[game], row["rating_model"]["confidence"],
                                    models, measures))
    return measures, plots


def _gnn_learning_study(record: dict[str, Any]) -> tuple[list[Measurement], list[Plot]]:
    measures: list[Measurement] = []
    plots: list[Plot] = []
    confidence = record["config"]["confidence"]
    metrics = (
        ("score", "Held-out payoff", "Mean payoff", "Mean focal payoff on held-out deals."),
        ("vs_fixed", "Difference from fixed GNN", "Payoff minus fixed GNN",
         "Paired difference from fixed GNN on the same held-out deals."),
        ("vs_neural", "Difference from neural RL", "Payoff minus neural RL",
         "Paired difference from neural RL at the same training budget and held-out deals."),
        ("vs_initial", "Change from initialization", "Payoff minus initial policy",
         "Paired difference from the same policy at its initial checkpoint."),
    )
    for curve in record["curves"]:
        game, players, unit = curve["game"], curve["players"], curve["outcome_units"]
        scope = f"{game}-{players}"
        seats = "seat" if players == 1 else "seats"
        label = f"{_GAME_NAMES.get(game, game.title())} · {players} {seats}"
        sample = Sample(curve["heldout_deals"], "held-out matched deal blocks")
        ordered = sorted(curve["points"], key=lambda point: point["training_episodes"])
        for metric, group, y_label, estimand in metrics:
            plot_id = f"learning-{metric}-{scope}"
            series: dict[str, list[Point]] = {}
            for point in ordered:
                result = point[metric]
                policy, episodes = point["policy"], point["training_episodes"]
                name = "Fixed GNN" if policy == "gnn" else _STRATEGY_NAMES[policy]
                replicates = point["replicates"]
                series.setdefault(name, []).append(
                    Point(episodes, result["estimate"], result["low"], result["high"]),
                )
                neural_comparison = metric == "vs_neural"
                method = ("Crossed training-seed and deal bootstrap"
                          if replicates or neural_comparison
                          else "Deal block bootstrap")
                note = (f"Frozen evaluation averaged over {len(replicates)} independent training "
                        "seeds." if replicates else "Fixed policy, with no training.")
                if neural_comparison and policy == "gnn":
                    note = "Fixed GNN uses no training. The interval resamples neural RL seeds."
                if neural_comparison and policy == "neural-rl":
                    method = "Identity contrast"
                    note = "Neural RL compared with itself is zero by construction."
                measures.append(Measurement(
                    f"{plot_id}:{policy}:{episodes}", f"{name} · {episodes:,} training episodes",
                    "sampled", result["estimate"], unit, estimand, sample=sample,
                    uncertainty=_robust_interval(result, method, confidence),
                    note=note,
                ))
                for replicate in replicates:
                    detail = replicate[metric]
                    seed = str(replicate["training_seed"])
                    updates = ", ".join(f"{key.upper()} {count:,}"
                                        for key, count in replicate["updates"].items())
                    change = ", ".join(
                        f"{label} {replicate[key]:.5g}"
                        for label, key in (("A", "a_l1_change"), ("B", "b_l1_change"),
                                           ("neural weights", "weight_l1_change"))
                        if replicate[key] is not None
                    )
                    measures.append(Measurement(
                        f"{plot_id}:{policy}:{episodes}:{seed}",
                        f"{name} · {episodes:,} episodes · Seed {seed}", "sampled",
                        detail["estimate"], unit, estimand, sample=sample,
                        uncertainty=_robust_interval(
                            detail, "Identity contrast" if method == "Identity contrast"
                            else "Deal bootstrap conditional on seed", confidence,
                        ),
                        note=f"Updates {updates}. Total absolute parameter change {change}. "
                             f"Checkpoint SHA-256 {replicate['checkpoint_sha256']}.",
                    ))
            if series:
                note = ("The matched neural checkpoints are frozen. The intervals include neural "
                        "training-seed variation even for fixed GNN. Neural RL's zero line is an "
                        "identity contrast." if metric == "vs_neural" else
                        "Learned policies also include variation across training seeds. Fixed GNN "
                        "uses the same model at each budget.")
                plots.append(Plot(
                    plot_id, label, "line", "Training episodes per seed", y_label, unit,
                    [Series(name, points) for name, points in series.items()],
                    f"Whiskers show pointwise {confidence:.0%} intervals on held-out deals. "
                    f"{note} Compare payoff magnitudes within this game.",
                    group=group, model_scope=scope, reference_y=0 if metric != "score" else None,
                ))
    return measures, plots


def _scoped_model_profiles(models: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    scopes: dict[str, list[dict[str, Any]]] = {}
    for item in models:
        provenance = dict(item["provenance"])
        if "checkpoints" in provenance:
            provenance["checkpoints"] = [
                checkpoint | {"training_seed": str(checkpoint["training_seed"])}
                for checkpoint in provenance["checkpoints"]
            ]
        scope = f"{item['game']}-{item['players']}"
        scopes.setdefault(scope, []).append(item | {
            "name": _STRATEGY_NAMES[item["policy"]], "provenance": provenance,
        })
    return scopes


def _robust_proof(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_profiles": _scoped_model_profiles(record["models"]),
        "study_command": shlex.join(record["command"]),
        "robustness": {
            "summary": record["summary"],
            "provenance": {
                f"{row['game']}-{row['players']}": {
                    "command": shlex.join(row["command"]),
                    "ordered_blocks_sha256": row["ordered_blocks_sha256"],
                    "raw_file_sha256": row["raw_file_sha256"],
                    "game_declaration_sha256": row["game_declaration_sha256"],
                    "environment": row["environment"],
                    "seed_domains": row["seed_domains"],
                }
                for row in record["provenance"]
            },
        },
    }


_REPORTS: tuple[tuple[str, str, str, _RecordView], ...] = (
    ("blackjack", "Blackjack", "Exact dealer totals and sampled player returns.", _blackjack),
    ("baccarat", "Baccarat", "Exhaustive shoe enumeration and a seeded engine check.", _baccarat),
    ("kuhn", "Kuhn poker", "Analytic equilibrium and sampled reference play.", _poker_oracle),
    ("leduc", "Leduc poker", "Solver profile value, exploitability, and sampled play.",
     _poker_oracle),
    ("poker_frequencies", "Poker frequencies", "Exact populations and sampled classifier checks.",
     _poker_frequencies),
    ("war", "War", "Length and cycle observations under deterministic pickup.", _war),
    ("rng_validation", "Shuffle diagnostics", "Position frequencies and seed-stream diagnostics.",
     _shuffle),
    ("model_inference_audit", "GNN inference audit",
     "Joint enumeration, transition priors, and policy checks for the shipped play models.",
     _inference_audit),
    ("strategy_tournament_smoke", "Strategy tournament",
     "Five strategy families on matched deals across all declared seat configurations.",
     _strategy_tournament),
    ("benchmark_study", "Strategy performance and ratings",
     "Matched focal payoffs, all-pair contrasts, and separate head-to-head rating pools.",
     _benchmark_study),
    ("policy_cost_study", "Strategy runtime and parameters",
     "Shared-context timing, fixed tensor sizes, learned weights, and symbolic work.",
     _policy_cost_study),
    ("strategy_robustness", "Strategy robustness and model size",
     "Independent training seeds, held-out matched deals, and varied peer profiles.",
     _strategy_robustness),
    ("gnn_learning_study", "GNN likelihood and transition learning",
     "Compare learning A, B, or both with fixed GNN and neural RL on shared held-out deals.",
     _gnn_learning_study),
)


def _reject_nonfinite(token: str) -> None:
    raise ValueError(f"invalid JSON number {token}")


def _report(name: str, title: str, description: str, view: _RecordView) -> dict[str, Any]:
    path = record_path(name)
    try:
        raw = path.read_bytes()
        record: dict[str, Any] = json.loads(raw, parse_constant=_reject_nonfinite)
        source = Source(
            f"src/gnn_cards/validation/golden/{path.name}", hashlib.sha256(raw).hexdigest(),
            record["generated_by"], record["root_seed"], record["bit_generator"],
        )
        measures, plots = view(record)
        robust_proof = _robust_proof(record) if name == "strategy_robustness" else {}
        learning_proof = {
            "model_profiles": _scoped_model_profiles(record["models"]),
            "learning_study": {
                **{key: record["config"][key] for key in (
                    "checkpoints", "deals", "peer", "peer_temperature", "seat_rotation",
                )},
                "training_seed_count": len(record["config"]["training_seeds"]),
                "configurations": record["summary"]["configurations"],
                "heldout_episodes": record["summary"]["heldout_episodes"],
            },
        } if name == "gnn_learning_study" else {}
        checks = [{"rule": check["rule"], "passed": check["passed"]}
                  for check in record["checks"]["acceptance"]]
        if any(not isinstance(check["rule"], str) or type(check["passed"]) is not bool
               for check in checks):
            raise ValueError("evidence check is malformed")
    except (OSError, LookupError, TypeError, ValueError, AttributeError, ArithmeticError) as error:
        raise EvidenceError(f"Packaged evidence is unavailable for {name}.") from error
    return {
        "id": name, "title": title, "description": description, "source": asdict(source),
        "measurements": [asdict(measure) for measure in measures],
        "plots": [asdict(plot) for plot in plots], "checks": checks,
        **robust_proof,
        **learning_proof,
        **({"tournament_command": shlex.join(record["tournament_command"])}
           if "tournament_command" in record else {}),
        **({"study_command": shlex.join(record["command"]),
            "study_provenance": {
                "raw_receipt_sha256": record["raw_receipt_sha256"],
                "source_base": record["source_base"],
                "cpu": record["environment"]["cpu_model"],
                "python": record["environment"]["python"],
                "numpy": record["environment"]["numpy"],
            }}
           if name in {"benchmark_study", "policy_cost_study"} else {}),
    }


def build_evidence() -> dict[str, Any]:
    """Summarize installed evidence without running a simulation or benchmark."""
    return {
        "schema_version": "cardference-evidence-v1",
        "reports": [_report(*report) for report in _REPORTS],
        "benchmark": {
            "summary": "Paired comparison by independent deal block, with seat rotation.",
            "estimand": "Expected difference in payoff averaged over the configured seatings.",
            "resampling_unit": "Complete deal block",
            "notes": [
                "A matchup fixes game, roster, model settings, and legal-action interface.",
                "Bootstrap intervals are marginal. Holm adjusts the declared family of tests.",
                "A standardized effect is unavailable when the paired differences have no spread.",
                "Timing depends on the machine and is excluded from the payoff digest.",
                "Committed classical records and model checks document separate evidence paths.",
            ],
            "methods": [
                {
                    "id": "chance", "title": "Deal pairing and seat balance",
                    "summary": (
                        "Each deal block replays an eager deck order under its configured "
                        "seatings. Agent randomness uses separate seat streams."
                    ),
                    "terms": [{"symbol": "g", "meaning": "One independent deal block"},
                              {"symbol": "π", "meaning": "One seat assignment within that block"}],
                },
                {
                    "id": "contrast", "title": "Payoff contrast and uncertainty",
                    "summary": (
                        "Subtract the baseline's average payoff from the reference's within each "
                        "block, then average those contrasts. Resample complete blocks for the "
                        "percentile interval."
                    ),
                    "terms": [
                        {"symbol": "D_g", "meaning": "Paired payoff contrast for block g"},
                        {"symbol": "Δ̂", "meaning": "Mean of the observed block contrasts"},
                    ],
                },
                {
                    "id": "receipt", "title": "Evidence and reproducibility",
                    "summary": (
                        "Exact quantities enumerate a declared model. Sampled estimates carry "
                        "their observed unit and size. Diagnostics check an implementation "
                        "property."
                    ),
                    "terms": [
                        {"symbol": "SHA-256", "meaning": "Digest of the displayed source file"}
                    ],
                },
            ],
        },
    }
