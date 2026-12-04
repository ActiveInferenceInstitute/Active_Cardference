"""Draw the published study's native-unit, timing, and rating panels."""

from __future__ import annotations

from math import ceil
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from figure_style import (
    BRASS,
    BURGUNDY,
    DATA_LABEL_SIZE,
    FELT,
    FIRST_RESULT_GAMES,
    GRID,
    INK,
    MUTED,
    PAPER,
    SAGE,
    contrast_text,
    publication_heading,
)
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import MaxNLocator

POLICIES = {
    "gnn": "GNN",
    "rule-informed": "Rule",
    "rule-stochastic": "Stochastic",
    "random": "Random",
    "neural-rl": "Neural RL",
}
GAMES = {
    "baccarat": "Baccarat", "blackjack": "Blackjack", "draw5": "Five-card Draw",
    "hanabi": "Hanabi", "hearts": "Hearts", "holdem": "Texas Hold'em", "klondike": "Klondike",
    "kuhn": "Kuhn", "leduc": "Leduc", "uno": "UNO",
}
COLORS = dict(zip(POLICIES, (FELT, INK, BURGUNDY, MUTED, BRASS), strict=True))
POLICY_MARKERS = dict(zip(POLICIES, ("o", "s", "^", "P", "D"), strict=True))


def _interval(ax: Axes, y: int, center: float, low: float, high: float, policy: str) -> None:
    color = COLORS[policy]
    ax.hlines(y, low, high, color=color, linewidth=1.45)
    ax.vlines([low, high], y - .16, y + .16, color=color, linewidth=.95)
    ax.scatter([center], [y], color=color, marker=POLICY_MARKERS[policy], s=25, zorder=4)


def _layout(fig: Any, heading: str, subheading: str, bottom: str) -> None:
    publication_heading(fig, heading, subheading)
    fig.text(.053, .024, bottom, color=MUTED, fontsize=DATA_LABEL_SIZE, va="bottom")


def configuration_heading(ax: Axes, game: str, players: int, unit: str) -> None:
    """Keep each configuration's label and native unit beside its scale."""
    seats = "seat" if players == 1 else "seats"
    ax.set_title(f"{GAMES[game]} · {players} {seats}\n{unit.capitalize()}",
                 loc="left", fontsize=DATA_LABEL_SIZE, pad=4)


def paired_payoffs(record: dict[str, Any], *, continuation: bool = False):
    rows = [row for row in record["focal"] if (row["game"] in FIRST_RESULT_GAMES) != continuation]
    confidence = record["config"]["confidence"]
    grid_rows = ceil(len(rows) / 2)
    fig, axes = plt.subplots(
        grid_rows, 2, squeeze=False, figsize=(8.6, 1.58 + 1.65 * grid_rows), facecolor=PAPER,
    )
    part = "2 of 2" if continuation else "1 of 2"
    _layout(fig, f"Payoff differences on matched deals · {part}",
            "Candidate minus deterministic rules · panels use native scales",
            f"{confidence:.0%} pointwise intervals resample complete deal blocks.")
    for ax, row in zip(axes.flat, rows, strict=False):
        ax.set_facecolor(PAPER)
        ax.axvline(0, color=MUTED, linestyle="--", linewidth=.9)
        comparisons = [item for item in row["summaries"] if item["policy"] != row["reference"]]
        for y, item in enumerate(comparisons):
            value = item["contrast"]["candidate_minus_reference"]
            _interval(ax, y, value["estimate"], value["low"], value["high"], item["policy"])
        configuration_heading(ax, row["game"], row["players"], row["outcome_units"])
        ax.set_yticks(range(len(comparisons)), [POLICIES[item["policy"]] for item in comparisons])
        ax.set_ylim(len(comparisons) - .5, -.5)
        ax.tick_params(axis="both", labelsize=DATA_LABEL_SIZE, length=2, pad=2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        ax.margins(x=.12)
    for ax in list(axes.flat)[len(rows):]:
        ax.set_axis_off()
    fig.subplots_adjust(left=.17, right=.956, top=.826, bottom=.082, wspace=.50, hspace=.72)
    return fig


def compute_cost(record: dict[str, Any]):
    rows = record["configurations"]
    fig = plt.figure(figsize=(8.7, 10.3), facecolor=PAPER)
    policies = record["policies"]
    by_config = [{item["policy"]: item for item in row["policies"]} for row in rows]
    wall = [
        [by_policy[policy]["decision_wall_ms"] for policy in policies] for by_policy in by_config
    ]
    tail = np.asarray([[item["p95"] for item in stats] for stats in wall])
    low, high = float(tail.min()), float(tail.max())
    scale = "logarithmic" if low > 0 else "linear"
    _layout(fig, "Decision latency on a matched workload",
            "Warmed wall time on shared projected decisions on the recorded machine",
            "Below: stored fixed tensor cells and fitted neural weights and biases.")
    grid = fig.add_gridspec(2, 1, height_ratios=(3.8, 1), left=.20, right=.948,
                            top=.827, bottom=.143, hspace=.40)
    latency, size = (fig.add_subplot(grid[index, 0]) for index in range(2))
    norm = (LogNorm(vmin=low, vmax=high if high > low else low * 1.01) if low > 0
            else Normalize(vmin=0, vmax=high or 1))
    palette = mpl.colors.LinearSegmentedColormap.from_list(
        "study_latency", [PAPER, SAGE, FELT, INK],
    )
    image = latency.imshow(tail, cmap=palette, norm=norm, aspect="auto", interpolation="none")
    for y, stats in enumerate(wall):
        for x, item in enumerate(stats):
            shade = contrast_text(palette(norm(item["p95"]))[:3])
            latency.text(x, y - .26, f"{item['p50']:.3g}", color=shade, fontsize=DATA_LABEL_SIZE,
                         ha="center", va="center")
            latency.text(x, y + .26, f"{item['p95']:.3g}", color=shade, fontsize=DATA_LABEL_SIZE,
                         ha="center", va="center", weight="bold")
    latency.set_title("Median above p95 in each cell (ms)", loc="left", fontsize=13, pad=26)
    latency.set_xticks(range(len(policies)), [POLICIES[policy] for policy in policies])
    configurations = [f"{GAMES[row['game']]} · {row['players']}" for row in rows]
    latency.set_yticks(range(len(rows)), configurations)
    latency.tick_params(length=0, labelsize=11.2)
    latency.tick_params(axis="x", labeltop=True, labelbottom=False, pad=6)
    bar_axis = latency.inset_axes((.61, -.082, .39, .025))
    bar = fig.colorbar(image, cax=bar_axis, orientation="horizontal")
    bar.ax.tick_params(labelsize=10, length=2, pad=1)
    bar.set_label(f"p95 in ms ({scale} scale)", fontsize=9.3, labelpad=1)
    by_game = {}
    for row, by_policy in zip(rows, by_config, strict=True):
        game = row["game"]
        storage = (by_policy["gnn"]["inventory"]["fixed_model_entries"],
                   by_policy["neural-rl"]["inventory"]["learned_parameters"])
        if by_game.setdefault(game, storage) != storage:
            raise ValueError(f"Model storage varies by seat count for {game}")
    names = list(by_game)
    positions = np.arange(len(names))
    fixed, weights = zip(*by_game.values(), strict=True)
    size.set_title("Model storage", loc="left", fontsize=13, pad=30)
    size.set_facecolor(PAPER)
    size.grid(axis="y", color=GRID, linewidth=.7)
    size.scatter(positions, fixed, color=FELT, label="GNN fixed cells", marker="s", s=36, zorder=3)
    size.scatter(positions, weights, color=BRASS, label="Neural fitted weights",
                 marker="D", s=36, zorder=3)
    size.set(xticks=positions, ylabel="Scalars")
    size.set_xticklabels([GAMES[game] for game in names], rotation=32,
                         ha="right", rotation_mode="anchor")
    size.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    size.tick_params(labelsize=10.8, length=2.5)
    size.margins(x=.04, y=.16)
    size.legend(loc="lower left", bbox_to_anchor=(-.01, 1.01),
                ncol=2, frameon=False, fontsize=10.3, borderaxespad=0)
    return fig


def pair_score_intervals(row: dict[str, Any]) -> dict[tuple[str, str], tuple[float, float, float]]:
    scores = {}
    for pair in row["pairs"]:
        a, b = pair["policy_a"], pair["policy_b"]
        estimate = pair["score_a"]
        score, low, high = (estimate[field] for field in ("estimate", "low", "high"))
        scores[a, b] = score, low, high
        scores[b, a] = 1 - score, 1 - high, 1 - low
    return scores


def head_to_head(record: dict[str, Any]):
    rows = record["head_to_head"]
    confidence, = {row["rating_model"]["confidence"] for row in rows}
    fig, axes = plt.subplots(3, 2, figsize=(8.6, 8.2), facecolor=PAPER)
    _layout(fig, "Roster ratings and direct scores",
            "Elo-scale estimates within each game, with direct scores for one matchup cycle",
            f"{confidence:.0%} pointwise intervals resample duplicate deals.")
    centers = {row["rating_center"] for row in rows}
    center, = centers
    bounds = [item[key] for row in rows for item in row["ratings"] for key in ("low", "high")]
    pad = max(20., .08 * (max(bounds) - min(bounds)))
    for ax, row in zip(axes.flat, rows, strict=False):
        ax.set_facecolor(PAPER)
        ax.axvline(center, color=MUTED, linestyle="--", linewidth=.9)
        ratings = row["ratings"]
        for y, item in enumerate(ratings):
            _interval(ax, y, item["elo"], item["low"], item["high"], item["policy"])
        ax.set_title(GAMES[row["game"]], loc="left", fontsize=13)
        ax.set_yticks(range(len(ratings)), [POLICIES[item["policy"]] for item in ratings])
        ax.set(xlim=(min(bounds) - pad, max(bounds) + pad), ylim=(len(ratings) - .45, -.55))
        ax.tick_params(labelsize=DATA_LABEL_SIZE, length=2.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    unused = list(axes.flat)[len(rows):]
    for ax in unused:
        ax.set_axis_off()
    if unused:
        guide = unused[0]
        guide.set_axis_on()
        scores = pair_score_intervals(next(row for row in rows if row["game"] == "draw5"))
        pairs = (("gnn", "neural-rl"), ("neural-rl", "rule-informed"), ("rule-informed", "gnn"))
        for y, (a, b) in enumerate(pairs):
            score, low, high = (100 * value for value in scores[a, b])
            _interval(guide, y, score, low, high, a)
        guide.axvline(50, color=MUTED, ls="--", lw=.9)
        guide.set_title("Five-card Draw scores", loc="left", fontsize=13)
        guide.set(xlim=(0, 104), ylim=(2.5, -.6),
                  xticks=(0, 50, 100), yticks=range(3),
                  yticklabels=("GNN · Neural RL", "Neural RL · Rule", "Rule · GNN"),
                  xlabel="First policy's points (%)")
        guide.tick_params(labelsize=DATA_LABEL_SIZE, length=2)
    for ax in axes[-1]:
        if ax not in unused:
            ax.set_xlabel(f"Elo-scale rating · center {center:g}")
    fig.subplots_adjust(left=.19, right=.958, top=.812, bottom=.12, wspace=.58, hspace=.63)
    return fig
