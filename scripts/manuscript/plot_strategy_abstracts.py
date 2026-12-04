"""Plot opening strategy summaries directly from the packaged benchmark study."""

from __future__ import annotations

from itertools import combinations, groupby, pairwise
from typing import Any

from figure_style import BURGUNDY, FELT, GRID, INK, LINE, MUTED, PAPER, STRIPE, portrait_plate
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from plot_benchmark_study import GAMES, pair_score_intervals

MINUS = "\N{MINUS SIGN}"
POLICY_NAMES = {
    "gnn": "GNN",
    "rule-informed": "Rules",
    "rule-stochastic": "Stochastic",
    "random": "Random",
    "neural-rl": "Neural RL",
}
CANDIDATE_HEADINGS = {
    "gnn": "GNN active\ninference",
    "rule-stochastic": "Stochastic\nrules",
    "random": "Uniform\nrandom",
    "neural-rl": "Neural RL",
}
MATCHUP_HEADINGS = {"draw5": "Five-card\nDraw", "holdem": "Texas\nHold'em"}
PAYOFF_UNITS = {
    "completion indicator": "Completion (pp)",
    "negative penalty points": "Negative penalty\npoints",
    "shared firework points": "Shared firework\npoints",
}


def _label(
    ax: Axes, x: float, y: float, label: str, *, size: float = 11.5, ha: str = "left",
    color: str = INK, weight: str = "bold",
) -> None:
    ax.text(x, y, label, color=color, size=size, weight=weight, va="center", ha=ha)


def focal_directions(record: dict[str, Any]) -> Figure:
    """Show native payoff differences and the study's adjusted-test decisions."""
    fig, ax = portrait_plate(
        "MATCHED PAYOFFS",
        "Payoff differences from rules",
        "Mean candidate payoff minus mean deterministic-rule payoff, averaged over seats.",
    )
    rows = record["focal"]
    reference, = {row["reference"] for row in rows}
    if reference != "rule-informed":
        raise ValueError("The focal abstract requires the deterministic rule reference")
    candidates = [policy for policy in record["policies"] if policy != reference]
    alpha = record["summary"]["holm_alpha"]
    contrasts = [
        {
            item["policy"]: item["contrast"] for item in row["summaries"]
            if item["policy"] != reference
        }
        for row in rows
    ]
    for x, title, description in (
        (.061, "MATCH DEALS", f"{record['config']['focal_deals']} deals per configuration"),
        (.370, "ROTATE THE FOCAL SEAT", "Each policy takes every seat"),
        (.680, "HOLD PEERS FIXED", "Stochastic rules; Klondike solo"),
    ):
        _label(ax, x, .755, title, size=10.3, color=BURGUNDY)
        _label(ax, x, .727, description, size=10.5, weight="normal")
    for x in (.329, .640):
        _label(ax, x, .742, "→", size=13, ha="center", color=MUTED)
    ax.hlines(.695, .05, .95, lw=.8, color=LINE)
    column_width = .482 / len(candidates)
    centers = [.468 + (i + .5) * column_width for i in range(len(candidates))]
    _label(ax, .061, .665, "Game")
    _label(ax, .234, .665, "Payoff unit")
    _label(ax, .425, .665, "Seats", ha="center")
    for x, policy in zip(centers, candidates, strict=True):
        _label(ax, x, .665, CANDIDATE_HEADINGS[policy], size=10.8, ha="center")

    top, bottom = .628, .143
    row_height = (top - bottom) / len(rows)
    index = 0
    for group_index, ((game, unit), group) in enumerate(
        groupby(rows, key=lambda row: (row["game"], row["outcome_units"]))
    ):
        occurrences = list(group)
        group_top = top - index * row_height
        group_bottom = group_top - len(occurrences) * row_height
        if group_index % 2 == 1:
            ax.axhspan(group_bottom, group_top, xmin=.05, xmax=.95, color=STRIPE, linewidth=0)
        ax.hlines(group_top, .05, .95, color=GRID, lw=.8)
        middle = .5 * (group_top + group_bottom)
        _label(ax, .061, middle, GAMES[game], size=10.8)
        _label(ax, .234, middle, PAYOFF_UNITS.get(unit, unit.capitalize()),
               size=10.2, weight="normal", color=MUTED)
        factor = 100 if unit == "completion indicator" else 1
        for row in occurrences:
            y = top - (index + .5) * row_height
            _label(ax, .425, y, str(row["players"]), size=10.8, ha="center", weight="normal")
            for x, policy in zip(centers, candidates, strict=True):
                contrast = contrasts[index][policy]
                estimate = factor * contrast["candidate_minus_reference"]["estimate"]
                color = FELT if estimate > 0 else BURGUNDY if estimate < 0 else INK
                value = f"{estimate:+.2f}".replace("-", MINUS) if estimate else "0.00"
                _label(ax, x + .025, y, value, size=11, ha="right", color=color)
                if contrast["holm_pvalue"] <= alpha:
                    ax.scatter(x + .040, y, color=INK, s=10, linewidths=0, zorder=4)
            index += 1
    ax.hlines(bottom, .05, .95, color=LINE, lw=.9)

    ax.axhspan(.105, bottom, xmin=.05, xmax=.95, color=STRIPE, linewidth=0)
    _label(ax, .061, .124, "Count by sign", size=10.3, color=MUTED)
    for x, policy in zip(centers, candidates, strict=True):
        values = [row[policy]["candidate_minus_reference"]["estimate"] for row in contrasts]
        positive = sum(value > 0 for value in values)
        negative = sum(value < 0 for value in values)
        zero = sum(value == 0 for value in values)
        _label(ax, x, .124, f"+{positive}  {MINUS}{negative}  ={zero}", size=9.5, ha="center")

    ax.scatter(.055, .080, color=INK, s=10, linewidths=0, zorder=4)
    _label(ax, .073, .080, f"Dot marks Holm-adjusted p ≤ {alpha:g} within the row.",
           size=10.5, weight="normal")
    _label(ax, .05, .044, "Positive favors the candidate. pp means percentage points.",
           size=10.5, color=MUTED, weight="normal")
    return fig


def _score_mark(
    ax: Axes, x: float, y: float, half_width: float, score: float, low: float, high: float,
) -> None:
    center, left, right = (x + 2 * half_width * (value - .5) for value in (score, low, high))
    color = FELT if score > .5 else (BURGUNDY if score < .5 else MUTED)
    ax.hlines(y, x - half_width, x + half_width, lw=.7, color=LINE)
    ax.vlines(x, y - .005, y + .005, lw=.8, color=MUTED)
    ax.hlines(y, left, right, lw=1.6, color=color)
    ax.scatter(center, y, color=color, s=14, edgecolors=PAPER, linewidths=.4, zorder=4)


def head_to_head_scores(record: dict[str, Any]) -> Figure:
    """Show observed scores and their deal-block intervals by game and pair."""
    fig, ax = portrait_plate(
        "HEAD-TO-HEAD SCORES",
        "Direct scores change by game",
        "Each deal is played twice with seats swapped. A win earns 1 point, a draw ½.",
    )
    rows = record["head_to_head"]
    policies = record["policies"]
    pairs = list(combinations(policies, 2))
    confidence, = {pair["score_a"]["confidence"] for row in rows for pair in row["pairs"]}
    deals, = {row["deals"] for row in rows}
    _label(ax, .05, .768, "Share of points earned by Strategy A against Strategy B", size=11.4)
    _label(ax, .95, .768, f"{deals} deals per pair", size=10.1, color=MUTED, ha="right",
           weight="normal")
    column_width = .596 / len(rows)
    centers = [.354 + (i + .5) * column_width for i in range(len(rows))]
    _label(ax, .061, .719, "Strategy A")
    _label(ax, .208, .719, "Strategy B")
    for x, row in zip(centers, rows, strict=True):
        game = row["game"]
        _label(ax, x, .719, MATCHUP_HEADINGS.get(game, GAMES[game]), ha="center")

    by_game = {row["game"]: pair_score_intervals(row) for row in rows}

    top, bottom = .683, .300
    row_height = (top - bottom) / len(pairs)
    for i, (a, b) in enumerate(pairs):
        y = top - (i + .5) * row_height
        if (a, b) == ("gnn", "neural-rl"):
            ax.axhspan(y - .5 * row_height, y + .5 * row_height, xmin=.05, xmax=.95,
                       color=STRIPE, linewidth=0)
        if i == 0 or a != pairs[i - 1][0]:
            ax.hlines(y + .5 * row_height, .05, .95, color=GRID, lw=.8)
        _label(ax, .061, y, POLICY_NAMES[a], size=10.9)
        _label(ax, .208, y, POLICY_NAMES[b], size=10.9, weight="normal")
        for x, scores in zip(centers, by_game.values(), strict=True):
            score, low, high = scores[a, b]
            _label(ax, x, y + .006, f"{score:.1%}", size=10.9, ha="center")
            _score_mark(ax, x, y - .011, .39 * column_width, score, low, high)
    ax.hlines(bottom, .05, .95, color=LINE, lw=.9)

    _label(ax, .05, .268, f"Dot is the score. Line is its {confidence:.0%} deal-block interval.",
           size=10.1, color=MUTED, weight="normal")
    ax.hlines(.275, .595, .930, color=LINE, lw=1.1)
    for x, label in ((.595, "0%"), (.7625, "50% even"), (.930, "100%")):
        ax.vlines(x, .270, .280, color=MUTED, lw=.9)
        _label(ax, x, .248, label, ha="center", size=10.1, color=MUTED, weight="normal")

    draw = by_game["draw5"]
    cycle = ("gnn", "neural-rl", "rule-informed", "gnn")
    matchups = list(pairwise(cycle))
    is_cycle = all(draw[pair][0] > .5 for pair in matchups)
    callout = "Observed score cycle" if is_cycle else "Selected matchups"
    ax.hlines(.221, .05, .95, color=LINE, lw=.9)
    _label(ax, .05, .192, f"Five-card Draw · {callout}", size=11.4, color=BURGUNDY)
    nodes = (.089, .359, .631, .907)
    for x, policy in zip(nodes, cycle, strict=True):
        _label(ax, x, .132, POLICY_NAMES[policy], size=11, ha="center")
    for (left, right), pair in zip(pairwise(nodes), matchups, strict=True):
        score, low, high = draw[pair]
        color = FELT if score > .5 else BURGUNDY
        ax.annotate("", (right - .074, .130), (left + .075, .130),
                    arrowprops={"arrowstyle": "-|>", "lw": 1.3, "color": color})
        _label(ax, .5 * (left + right), .159, f"{score:.1%}", size=10.7, color=color,
               ha="center")
        _label(ax, .5 * (left + right), .100, f"{low:.1%}\N{EN DASH}{high:.1%}",
               size=10, color=MUTED, ha="center", weight="normal")
    _label(ax, .05, .066, "Each arrow gives a direct score share and pointwise interval.",
           size=10.2, color=MUTED, weight="normal")
    _label(ax, .05, .031, "Intervals describe individual matchups. The cycle is descriptive.",
           size=10.2, color=MUTED, weight="normal")
    return fig
