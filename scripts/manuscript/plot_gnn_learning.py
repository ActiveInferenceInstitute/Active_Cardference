"""Draw held-out learning curves and parameter counts from the study receipt."""

from __future__ import annotations

from math import ceil
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from figure_style import (
    BRASS,
    BURGUNDY,
    DATA_LABEL_SIZE,
    FELT,
    FIRST_RESULT_GAMES,
    GRAPHITE,
    GRID,
    INK,
    MUTED,
    NEUTRAL,
    PAPER,
    publication_heading,
)
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from plot_benchmark_study import GAMES, configuration_heading

_STYLES = {
    "gnn-learn-a": ("A only", BURGUNDY, "o", "-"),
    "gnn-learn-b": ("B only", BRASS, "s", "--"),
    "gnn-learn-ab": ("Joint A/B", FELT, "D", "-."),
    "neural-rl": ("Neural RL", GRAPHITE, "^", ":"),
}


def learning_curves(record: dict[str, Any], *, continuation: bool = False) -> Figure:
    """Plot checkpoint effects with paired, pointwise intervals in native units."""
    curves = [
        row for row in record["curves"] if (row["game"] in FIRST_RESULT_GAMES) != continuation
    ]
    rows = ceil(len(curves) / 2)
    fig, axes = plt.subplots(
        rows, 2, squeeze=False, figsize=(8.6, 1.84 + 1.72 * rows), facecolor=PAPER,
    )
    part = "2 of 2" if continuation else "1 of 2"
    publication_heading(fig, f"Learning on held-out deals · {part}",
                        "Candidate minus fixed GNN · stochastic-rule peers or solo layouts")
    handles = [Line2D([0], [0], color=color, marker=marker, markerfacecolor=PAPER,
                      lw=1.5, linestyle=linestyle, label=label)
               for label, color, marker, linestyle in _STYLES.values()]
    handles.append(Line2D([0], [0], color=MUTED, ls="--", lw=1, label="Fixed GNN"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.051, .886),
               ncol=len(handles), frameon=False, fontsize=11,
               handlelength=1.6, columnspacing=1.2, borderaxespad=0)
    checkpoints = record["config"]["checkpoints"]
    for index, (ax, curve) in enumerate(zip(axes.flat, curves, strict=False)):
        game = curve["game"]
        players = curve["players"]
        ax.set_facecolor(PAPER)
        configuration_heading(ax, game, players, curve["outcome_units"])
        ax.axhline(0, color=MUTED, ls="--", lw=.9, zorder=1)
        for policy, (_, color, marker, linestyle) in _STYLES.items():
            by_budget = {p["training_episodes"]: p["vs_fixed"] for p in curve["points"]
                         if p["policy"] == policy}
            points = [by_budget[budget] for budget in checkpoints]
            ax.fill_between(
                checkpoints, [p["low"] for p in points], [p["high"] for p in points],
                facecolor=to_rgba(color, .07), edgecolor=to_rgba(color, .52),
                linewidth=.55, linestyle=linestyle,
            )
            ax.plot(checkpoints, [p["estimate"] for p in points],
                    color=color, marker=marker, ms=5.2, lw=1.4, linestyle=linestyle,
                    markerfacecolor=PAPER)
        ax.set_xticks(checkpoints)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(labelsize=DATA_LABEL_SIZE, length=2.5)
        ax.tick_params(axis="x", labelbottom=index + 2 >= len(curves))
        ax.grid(axis="y", color=GRID, linewidth=.7)
        ax.margins(x=.08, y=.13)
    for ax in list(axes.flat)[len(curves):]:
        ax.set_axis_off()
    fig.subplots_adjust(left=.12, right=.954, top=.792, bottom=.112, hspace=.65, wspace=.32)
    fig.supxlabel("Training episodes per policy and run", y=.04, fontsize=11.5)
    confidence = record["config"]["confidence"]
    fig.text(.053, .023, f"{confidence:.0%} pointwise intervals resample training runs and deals.",
             color=MUTED, fontsize=10.5)
    return fig


def learning_variation(diagnostics: dict[str, Any]) -> Figure:
    """Read archived deal-level payoff differences and exact payoff-vector tie counts."""
    hanabi = diagnostics["hanabi_three_seat"]
    bundles = diagnostics["a_only"]
    seeds = hanabi["seeds"]
    rows = bundles["configurations"]
    deals = hanabi["deals_per_seed"]
    total = bundles["seed_deal_blocks_per_configuration"]
    fig = plt.figure(figsize=(8.6, 9.2), facecolor=PAPER)
    publication_heading(fig, "What the pooled learning estimates hide",
                        "Aligned Hanabi deals and exact A-only payoff ties in the archived blocks")
    fig.text(.055, .824, "Hanabi · three seats · joint A/B versus fixed GNN",
             fontsize=14, weight="bold", color=INK)
    upper = fig.add_gridspec(1, len(seeds), left=.12, right=.955, top=.759, bottom=.547, wspace=.20)
    axes = upper.subplots(sharey=True, squeeze=False)[0]
    marks = np.arange(1, deals + 1)
    for index, (ax, seed) in enumerate(zip(axes, seeds, strict=True), start=1):
        deltas = np.asarray(seed["deal_deltas_team_points"])
        assert len(deltas) == deals
        ax.axhline(0, color=MUTED, ls="--", lw=1, zorder=1)
        ax.scatter(marks, deltas, color=FELT, marker="o", s=17, zorder=3)
        avg = seed["mean_delta_team_points"]
        ax.axhline(avg, color=BRASS, lw=1.4, zorder=2)
        ax.set_title(f"Seed {index}: mean {avg:+.2f}", loc="left", fontsize=DATA_LABEL_SIZE)
        ax.set(xlim=(0, deals + 1), xticks=(1, deals // 2, deals))
        ax.tick_params(labelsize=DATA_LABEL_SIZE, length=2)
        ax.grid(axis="y", color=GRID, lw=.72)
    axes[0].set_ylabel("Difference in team points", fontsize=DATA_LABEL_SIZE)
    fig.text(.52, .509, "Same held-out deal index in each seed panel", ha="center",
             fontsize=DATA_LABEL_SIZE, color=MUTED)
    fig.text(.055, .472, "A only · exact ties against fixed GNN", fontsize=14, weight="bold")
    tie_ax = fig.add_axes((.28, .118, .67, .308))
    positions = np.arange(len(rows))
    counts = [row["exact_fixed_payoff_vectors"] for row in rows]
    if any(row["seed_deal_blocks"] != total for row in rows):
        raise ValueError("A-only panels require the same seed/deal denominator")
    tie_ax.barh(positions, [total] * len(rows), height=.62, color=GRID)
    bars = tie_ax.barh(positions, counts, height=.62, color=FELT)
    tie_ax.bar_label(bars, labels=[f"{count}/{total}" for count in counts],
                     padding=4, fontsize=DATA_LABEL_SIZE)
    labels = [f"{GAMES[row['game']]} · {row['players']}" for row in rows]
    tie_ax.set(xlim=(0, total * 1.18), ylim=(len(rows)-.45, -.55), yticks=positions,
               yticklabels=labels, xticks=(0, total//2, total),
               xlabel="Seed/deal blocks with exactly the same raw seat payoff vector")
    tie_ax.xaxis.label.set_size(DATA_LABEL_SIZE)
    tie_ax.tick_params(labelsize=DATA_LABEL_SIZE, length=2)
    fig.text(.055, .040,
             f"{bundles['exact_fixed_payoff_configurations']} configurations tie on every block. "
             "Above, dots are deal differences and solid lines are seed means.",
             color=MUTED, fontsize=10.8)
    return fig


def learning_parameters(record: dict[str, Any]) -> Figure:
    """Separate stored scalars from independent probability coordinates."""
    by_game: dict[str, dict[str, dict[str, Any]]] = {}
    fields = ("fixed_tensor_cells", "learnable_tensor_cells", "learnable_degrees_of_freedom")
    for row in record["models"]:
        game = row["game"]
        policy = row["policy"]
        inventory = by_game.setdefault(game, {})
        previous = inventory.setdefault(policy, row)
        if any(row[key] != previous[key] for key in fields):
            raise ValueError(f"Parameter inventory varies by seat count for {game}/{policy}")
    labels = [GAMES[game] for game in by_game] + ["Neural RL (all games)"]
    neural = next(iter(by_game.values()))["neural-rl"]
    if any(models["neural-rl"][key] != neural[key]
           for models in by_game.values() for key in fields):
        raise ValueError("Neural RL inventory varies by game")
    joint = [models["gnn-learn-ab"] for models in by_game.values()] + [neural]
    fixed = np.array([row["fixed_tensor_cells"] for row in joint])
    a_cells = np.array([row["learnable_tensor_cells"]
                        for row in [models["gnn-learn-a"] for models in by_game.values()]] + [0])
    b_cells = np.array([row["learnable_tensor_cells"]
                        for row in [models["gnn-learn-b"] for models in by_game.values()]] + [0])
    a_dof = np.array([models["gnn-learn-a"]["learnable_degrees_of_freedom"]
                      for models in by_game.values()] + [0])
    b_dof = np.array([models["gnn-learn-b"]["learnable_degrees_of_freedom"]
                      for models in by_game.values()] + [0])
    if (np.any(a_cells[:-1] + b_cells[:-1] !=
               [row["learnable_tensor_cells"] for row in joint[:-1]])
            or np.any(a_dof[:-1] + b_dof[:-1] !=
                      [row["learnable_degrees_of_freedom"] for row in joint[:-1]])):
        raise ValueError("The joint model inventory does not match its A and B families")
    weights = np.zeros_like(fixed)
    weights[-1] = neural["learnable_tensor_cells"]
    y = np.arange(len(labels))
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.7, 6.8), sharey=True, facecolor=PAPER)
    publication_heading(fig, "Stored cells and trainable coordinates",
                        "Structural zeros take storage. Normalization constrains fitting.")
    a = _STYLES["gnn-learn-a"][1]
    b = _STYLES["gnn-learn-b"][1]
    rl = _STYLES["neural-rl"][1]
    b_style = {"color": b, "edgecolor": PAPER, "hatch": "///", "linewidth": .25}
    left.barh(y, fixed, color=NEUTRAL, label="Fixed cells")
    left.barh(y, a_cells, left=fixed, color=a, label="Learnable A")
    left.barh(y, b_cells, left=fixed + a_cells, label="Learnable B", **b_style)
    left.barh(y, weights, color=rl, label="Neural weights and biases")
    right.barh(y, a_dof, color=a)
    right.barh(y, b_dof, left=a_dof, **b_style)
    right.barh(y, weights, color=rl)
    for ax, totals in ((left, fixed + a_cells + b_cells + weights),
                       (right, a_dof + b_dof + weights)):
        for position, count in zip(y, totals, strict=True):
            ax.annotate(f"{count:,}", (count, position), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=10.6, color=INK)
    left.set(yticks=y, yticklabels=labels, ylim=(len(y) - .55, -.55),
             title="Stored cells or weights")
    right.set(title="Independent coordinates")
    for ax in (left, right):
        ax.set_facecolor(PAPER)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=.7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.tick_params(labelsize=11, length=2.5)
        ax.margins(x=.11)
    handles, names = left.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(.049, .827),
               ncol=4, frameon=False, fontsize=11, columnspacing=1.1)
    fig.subplots_adjust(left=.196, right=.957, top=.715, bottom=.115, wspace=.19)
    fig.text(.053, .023, "Fixed GNN stores the same tensor cells as joint A/B and trains none.",
             color=MUTED, fontsize=10.5)
    return fig
