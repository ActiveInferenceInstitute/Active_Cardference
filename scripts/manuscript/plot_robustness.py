"""Plot the held-out strategy study directly from its packaged receipt."""

from __future__ import annotations

from collections import defaultdict
from math import ceil
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from figure_style import (
    BLUSH,
    BRASS,
    BURGUNDY,
    DATA_LABEL_SIZE,
    FELT,
    FIRST_RESULT_GAMES,
    GRAPHITE,
    GRID,
    INK,
    MUTED,
    PAPER,
    SAGE,
    STRIPE,
    publication_heading,
)
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
from plot_benchmark_study import COLORS, GAMES, POLICIES, POLICY_MARKERS, configuration_heading

_RULE = "rule-informed"
_NEURAL = "neural-rl"
_FOCAL = ("gnn", "rule-stochastic", "random", _NEURAL)
_PLOT_POLICIES = ("gnn", _RULE, "rule-stochastic", "random", _NEURAL)
_ROSTER_LABELS = {
    "rule-informed": "Deterministic rules", "rule-stochastic": "Stochastic rules",
    "gnn": "GNN", "random": "Uniform random", "solo": "Solo",
}
_ROSTER_SHORT = {
    "rule-informed": "Rules", "rule-stochastic": "Stochastic", "gnn": "GNN",
    "random": "Random", "solo": "Solo",
}
_ROSTER_STYLES = (
    (INK, "o"), (BURGUNDY, "s"), (FELT, "^"),
    (GRAPHITE, "D"), (MUTED, "P"), (BRASS, "X"),
)
_SIGN_COLORS = (BLUSH, GRID, SAGE)
_SIGN_SYMBOLS = ("\N{MINUS SIGN}", "=", "+")


def _groups(record: dict[str, Any]) -> dict[tuple[str, int], list[dict[str, Any]]]:
    result: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in record["focal"]:
        result[row["game"], row["players"]].append(row)
    return dict(result)


def _rosters(groups: dict[tuple[str, int], list[dict[str, Any]]]) -> list[str]:
    return list(dict.fromkeys(row["roster"] for rows in groups.values() for row in rows))


def _roster_label(roster: str, *, short: bool = False) -> str:
    labels = _ROSTER_SHORT if short else _ROSTER_LABELS
    return labels.get(roster, roster.replace("-", " ").capitalize())


def _configuration(game: str, players: int) -> str:
    seats = "seat" if players == 1 else "seats"
    return f"{GAMES[game]} · {players} {seats}"


def focal_robustness(record: dict[str, Any], *, continuation: bool = False) -> Figure:
    """Show rule-referenced effects and pointwise intervals for all tested rosters."""
    groups = _groups(record)
    rosters = _rosters(groups)
    styles = {name: _ROSTER_STYLES[index % len(_ROSTER_STYLES)]
              for index, name in enumerate(rosters)}
    groups = {key: rows for key, rows in groups.items()
              if (key[0] in FIRST_RESULT_GAMES) != continuation}
    columns = 2
    height = ceil(len(groups) / columns)
    fig, axes = plt.subplots(height, columns, squeeze=False,
                             figsize=(8.6, 1.93 + 1.62 * height), facecolor=PAPER)
    part = "2 of 2" if continuation else "1 of 2"
    publication_heading(fig, f"Payoffs across peer rosters · {part}",
                        "Candidate minus deterministic rules on matched held-out deals")
    handles = [Line2D([0], [0], color=color, marker=marker, linewidth=1.25,
                      markersize=5.6, label=_roster_label(roster))
               for roster, (color, marker) in styles.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.051, .884),
               ncol=len(handles), frameon=False, fontsize=11, title="Peers or solo layouts",
               title_fontsize=10.5, alignment="left", handlelength=1.6, columnspacing=1.3,
               borderaxespad=0)
    for index, ((game, players), rows) in enumerate(groups.items()):
        ax = axes.flat[index]
        ax.set_facecolor(PAPER)
        ax.axvline(0, color=MUTED, linestyle="--", linewidth=1, zorder=1)
        for position in (0, 2):
            ax.axhspan(position - .5, position + .5, color=STRIPE, zorder=0)
        shifts = np.linspace(-.29, .29, len(rows)) if len(rows) > 1 else (0.,)
        for shift, row in zip(shifts, rows, strict=True):
            color, marker = styles[row["roster"]]
            values = {entry["policy"]: entry["contrast"] for entry in row["policies"]}
            for position, policy in enumerate(_FOCAL):
                value = values[policy]
                y = position + shift
                ax.hlines(y, value["low"], value["high"], color=color, linewidth=1.35, zorder=2)
                ax.scatter(value["estimate"], y, color=color, marker=marker, s=22,
                           edgecolor=PAPER, linewidth=.3, zorder=3)
        configuration_heading(ax, game, players, rows[0]["outcome_units"])
        ax.set(ylim=(len(_FOCAL) - .5, -.5), yticks=range(len(_FOCAL)))
        ax.set_yticklabels([POLICIES[policy] for policy in _FOCAL])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(axis="both", length=2, labelsize=DATA_LABEL_SIZE, pad=2)
        ax.margins(x=.11)
    for ax in list(axes.flat)[len(groups):]:
        ax.set_axis_off()
    fig.subplots_adjust(left=.17, right=.956, top=.773, bottom=.088, wspace=.50, hspace=.72)
    confidence = record["confidence"]
    fig.text(.053, .024, f"{confidence:.0%} pointwise intervals resample deals. "
             "Neural RL intervals also resample training runs.",
             color=MUTED, fontsize=DATA_LABEL_SIZE)
    return fig


def _sign_counts(seeds: list[dict[str, Any]]) -> tuple[int, int, int]:
    estimates = [seed["contrast"]["estimate"] for seed in seeds]
    return (sum(value < 0 for value in estimates), sum(value == 0 for value in estimates),
            sum(value > 0 for value in estimates))


def seed_robustness(record: dict[str, Any]) -> Figure:
    """Show how often individual frozen checkpoint means favor each comparator."""
    groups = _groups(record)
    rosters = _rosters(groups)
    fig, axes = plt.subplots(1, 2, figsize=(8.7, max(6.4, .37 * len(groups) + 2.75)),
                             facecolor=PAPER, sharey=True)
    publication_heading(fig, "Do neural checkpoints agree?",
                        "Signs of held-out means, by peer roster and comparator")
    captions = ("Comparator leads", "Equal mean", "Neural RL leads")
    handles = [Patch(facecolor=color, label=f"{sign}  {label}")
               for color, sign, label in zip(_SIGN_COLORS, _SIGN_SYMBOLS, captions, strict=True)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.051, .86),
               ncol=3, frameon=False, fontsize=11.1, handlelength=1.2, borderaxespad=0)
    for panel, ax in enumerate(axes):
        ax.set_facecolor(PAPER)
        for y, rows in enumerate(groups.values()):
            if y % 2 == 0:
                ax.axhspan(y - .49, y + .49, color=STRIPE, zorder=0)
            for row in rows:
                x = rosters.index(row["roster"])
                contrast = (next(item for item in row["policies"] if item["policy"] == _NEURAL)
                            if panel == 0 else row["neural_vs_gnn"])
                seeds = contrast["seeds"]
                left = x - .43
                for count, color, sign in zip(
                    _sign_counts(seeds), _SIGN_COLORS, _SIGN_SYMBOLS, strict=True,
                ):
                    if count:
                        width = .86 * count / len(seeds)
                        ax.add_patch(Rectangle((left, y - .33), width, .66, facecolor=color,
                                               edgecolor=PAPER, linewidth=.65, zorder=1))
                        ax.text(left + width / 2, y, f"{sign}{count}", color=INK, fontsize=10.4,
                                ha="center", va="center", zorder=2)
                        left += width
        comparator = "deterministic rules" if panel == 0 else "fixed GNN"
        ax.set_title(f"Against {comparator}", loc="left", fontsize=13, pad=23)
        ax.set(xlim=(-.5, len(rosters) - .5), ylim=(len(groups) - .5, -.5),
               xticks=range(len(rosters)), yticks=range(len(groups)))
        ax.set_xticklabels([_roster_label(roster, short=True) for roster in rosters], fontsize=10.8)
        if panel == 0:
            ax.set_yticklabels([_configuration(game, players) for game, players in groups],
                               fontsize=10.6)
        ax.tick_params(axis="both", length=0, pad=4)
        ax.tick_params(axis="x", labeltop=True, labelbottom=False)
    fig.subplots_adjust(left=.237, right=.956, bottom=.092, top=.731, wspace=.11)
    fig.text(.053, .024, "Each count describes independently trained checkpoints. Blank cells lie "
             "outside the study design.", color=MUTED, fontsize=10.5)
    return fig


def rating_capacity(record: dict[str, Any]) -> Figure:
    """Draw Elo-scale fits at exact trainable scalar counts, separately by game."""
    pools = record["ratings"]
    models = {(row["game"], row["players"], row["policy"]): row for row in record["models"]}
    fig, axes = plt.subplots(3, 2, figsize=(8.7, 8.1), facecolor=PAPER)
    publication_heading(fig, "Rating spread across checkpoint fits",
                        "Within-game ratings at each policy's trainable parameter count")
    handles = [Line2D([0], [0], color=COLORS[policy], marker=POLICY_MARKERS[policy],
                      linewidth=0, markerfacecolor="none", markersize=7, label=POLICIES[policy])
               for policy in _PLOT_POLICIES]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.051, .848),
               ncol=len(handles), frameon=False, fontsize=11.1, handlelength=1.4,
               columnspacing=1.2, borderaxespad=0)
    for ax, pool in zip(axes.flat, pools, strict=False):
        key = (pool["game"], pool["players"])
        ax.set_facecolor(PAPER)
        ax.grid(axis="y", color=GRID, linewidth=.8)
        ax.axhline(pool["rating_model"]["center"], color=MUTED, linestyle="--",
                   linewidth=.95)
        ratings: dict[str, list[float]] = defaultdict(list)
        for seed in pool["seeds"]:
            for item in seed["ratings"]:
                ratings[item["policy"]].append(item["elo"])
        counts = []
        for policy in _PLOT_POLICIES:
            count = models[(*key, policy)]["trainable_parameters"]
            counts.append(count)
            values = ratings[policy]
            ax.vlines(count, min(values), max(values), color=COLORS[policy], alpha=.5,
                      linewidth=1.5, zorder=2)
            ax.scatter([count] * len(values), values, color=COLORS[policy],
                       marker=POLICY_MARKERS[policy], facecolors="none", s=46, linewidth=1.0,
                       zorder=3)
        fixed = models[(*key, "gnn")]["fixed_tensor_cells"]
        ax.set_title(GAMES[key[0]], loc="left", fontsize=12.8, weight="bold", pad=5)
        ax.annotate(f"GNN fixed cells  {fixed:,}", (1, 1), xycoords="axes fraction",
                    xytext=(0, 5), textcoords="offset points", ha="right", va="baseline",
                    fontsize=9.7, color=MUTED)
        pad = max(1., max(counts) * .15)
        ax.set(xlim=(-pad, max(counts) + pad), xticks=sorted(set(counts)))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        ax.tick_params(axis="both", labelsize=10.9, length=2.5)
        ax.margins(y=.21)
    for ax in list(axes.flat)[len(pools):]:
        ax.set_axis_off()
    if len(pools) < axes.size:
        guide = axes.flat[len(pools)]
        guide.text(.04, .87, "Reading the fits", color=INK, fontsize=12, weight="bold")
        guide.text(.04, .69, "Vertical lines span the observed fits.\n"
                   "Dashed lines mark the pool center.\n"
                   "Fixed policies share the zero tick.", color=MUTED, fontsize=10.8,
                   va="top", linespacing=1.5)
    fig.supxlabel("Trainable scalar parameters", y=.027, fontsize=12, color=INK)
    fig.supylabel("Within-game Elo-scale rating", x=.022, y=.47, fontsize=12, color=INK)
    fig.subplots_adjust(left=.13, right=.957, bottom=.107, top=.766, wspace=.29, hspace=.53)
    return fig
