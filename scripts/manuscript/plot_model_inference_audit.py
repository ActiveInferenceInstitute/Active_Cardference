"""Render diagnostics and example beliefs from the committed trajectory audit."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from figure_style import BRASS, BURGUNDY, FELT, GRID, INK, LINE, MUTED, PAPER, SAGE, STRIPE
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

GAME_NAMES = {
    "baccarat": "Baccarat",
    "blackjack": "Blackjack",
    "draw5": "Five-card Draw",
    "hanabi": "Hanabi",
    "hearts": "Hearts",
    "holdem": "Texas Hold'em",
    "klondike": "Klondike",
    "kuhn": "Kuhn",
    "leduc": "Leduc",
    "uno": "UNO",
}


def plot_model_inference_audit(record: dict[str, Any]) -> Figure:
    """Show the fixed audit's arithmetic comparisons and the decisions they cover."""
    fig = plt.figure(figsize=(8.65, 8.4), facecolor=PAPER)
    fig.text(.05, .949, "PLAY MODEL AUDIT", color=BURGUNDY, fontsize=10, weight="bold")
    fig.text(.05, .895, "Agreement on fixed decisions",
             family="DejaVu Serif", fontsize=26)
    fig.text(.05, .846, "Both calculations use the same GNN model and recorded seat evidence.",
             color=MUTED, fontsize=11)
    route = fig.add_axes((.05, .716, .9, .105), xlim=(0, 1), ylim=(0, 1))
    route.set_axis_off()
    route.add_patch(Rectangle((0, 0), 1, 1, color=STRIPE))
    for x, title, detail in (
        (.022, "RECORDED INPUTS", "Seat evidence and executed control"),
        (.356, "RUNTIME", "Filter and score policies"),
        (.686, "REFERENCE", "Enumerate the joint posterior\nRescore runtime beliefs"),
    ):
        route.text(x, .62, title, color=BURGUNDY, fontsize=9.1, weight="bold", va="center")
        route.text(x, .26, detail, color=INK, fontsize=9.5, va="center")

    coverage = fig.add_axes((.155, .155, .415, .405))
    summary = record["summary"]
    rows = record["games"]
    y = np.arange(len(rows))
    first = np.asarray([row["first_decisions"] for row in rows])
    later = np.asarray([row["later_decisions"] for row in rows])
    coverage.barh(y, first, height=.61, color=FELT, label=f"First ({summary['first_decisions']})")
    coverage.barh(y, later, left=first, height=.61, color=SAGE, edgecolor=FELT,
                  hatch="///", linewidth=.35, label=f"Later ({summary['later_decisions']})")
    for row, total in zip(y, first + later, strict=True):
        coverage.text(total + 3, row, f"{total}", fontsize=9, va="center", color=INK)
    coverage.set(
        xlabel="Focal decisions per game",
        yticks=y,
        yticklabels=[GAME_NAMES[row["game"]] for row in rows],
        xlim=(0, 1.15 * max(first + later)),
        ylim=(len(rows) - .55, -.55),
    )
    coverage.tick_params(axis="y", length=0, labelsize=11.8)
    coverage.tick_params(axis="x", labelsize=11.8)
    coverage.set_axisbelow(True)
    coverage.grid(axis="x", color=GRID, linewidth=.8)
    coverage.legend(frameon=False, fontsize=10.8, loc="lower left", bbox_to_anchor=(-.015, 1.015),
                    ncols=2, columnspacing=1.0)
    fig.text(.05, .64, f"{summary['decisions']} audited decisions", fontsize=15, weight="bold")
    fig.text(.05, .608,
             f"{summary['games']} games · {summary['configurations']} seat configurations",
             color=MUTED, fontsize=9.5)
    fig.text(.618, .64, "Largest discrepancy", fontsize=15, weight="bold")
    fig.text(.618, .607, "Over all recorded decisions", color=MUTED, fontsize=9.5)
    comparisons = (
        ("Filter input prior", "Max. absolute error", "max_prior_error"),
        ("Factor posterior", "Max. total variation", "max_marginal_tv"),
        (r"Policy score ($-G$)", "Max. absolute error", "max_policy_score_error"),
        ("Policy probability", "Max. absolute error", "max_policy_probability_error"),
    )
    for index, (name, unit, key) in enumerate(comparisons):
        row_y = .544 - .095 * index
        fig.text(.618, row_y, name, fontsize=10.6, weight="bold")
        fig.text(.618, row_y - .029, unit, color=MUTED, fontsize=8.8)
        fig.text(.955, row_y - .013, f"{summary[key]:g}", color=FELT, fontsize=13,
                 weight="bold", ha="right")
        rule_y = row_y - .043
        fig.add_artist(Line2D([.618, .955], [rule_y, rule_y], color=LINE, lw=.7))
    fig.text(.618, .145, f"Recorded to {record['decimal_places']} decimal places.",
             color=MUTED, fontsize=9)
    fig.text(.05, .059, "The reference propagates previous runtime beliefs through B. Policy\n"
             "scores and probabilities are recomputed from current runtime beliefs.",
             color=MUTED, fontsize=9, linespacing=1.4)
    return fig


def plot_belief_trajectories(
    record: dict[str, Any], models: dict[str, dict[str, Any]],
) -> Figure:
    """Overlay reference marginals on the first qualifying runtime trajectories."""
    fig = plt.figure(figsize=(8.65, 8.9), facecolor=PAPER)
    fig.text(.05, .942, "PLAY MODEL AUDIT", color=BURGUNDY, fontsize=10, weight="bold")
    fig.text(.05, .886, "How the forecast changes in play", family="DejaVu Serif", fontsize=27)
    fig.text(.05, .84, "Lines show runtime posteriors. Hollow marks show the joint reference.",
             color=MUTED, fontsize=10.5)
    layout = fig.add_gridspec(2, 2, left=.108, right=.95, top=.721, bottom=.167,
                              wspace=.31, hspace=.88)
    axes = layout.subplots(sharey=True)
    rows = {row["game"]: row for row in record["games"]}
    chosen = ("hanabi", "hearts", "klondike", "uno")
    colors = (FELT, BURGUNDY, BRASS)
    markers = ("o", "s", "D")
    styles = ("-", "--", ":")
    short_moves = {"build-foundation": "build", "move-tableau": "tableau", "pass-card": "pass"}
    for axis, game in zip(axes.flat, chosen, strict=True):
        by_trajectory: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
        for case in rows[game]["cases"]:
            key = case["players"], case["deal"], case["seat"]
            by_trajectory[key].append(case)
        trajectory = next(cases for cases in by_trajectory.values() if len(cases) > 1)
        factor = models[game]["factors"][-1]
        control_index, control = next(
            (i, item) for i, item in enumerate(models[game]["controls"]) if item["id"] == "u_c1"
        )
        marginals = [next(item for item in case["factors"] if item["name"] == factor["id"])
                     for case in trajectory]
        values = np.asarray([item["runtime"] for item in marginals])
        references = np.asarray([item["joint_reference"] for item in marginals])
        decisions = np.asarray([case["decision"] + 1 for case in trajectory])
        legend = []
        for index, label in enumerate(factor["labels"]):
            axis.plot(
                decisions, values[:, index], color=colors[index], lw=1.85,
                linestyle=styles[index], zorder=3,
            )
            axis.scatter(
                decisions, references[:, index], marker=markers[index], facecolor=PAPER,
                edgecolor=colors[index], linewidth=1.3, s=28, zorder=4,
            )
            legend.append(Line2D([], [], color=colors[index], marker=markers[index],
                                 markerfacecolor=PAPER, markersize=4.4, lw=1.45,
                                 linestyle=styles[index],
                                 label=label.replace("_", " ").capitalize()))
        first = trajectory[0]
        axis.set_title(
            f"{GAME_NAMES[game]} · deal {first['deal']} · "
            f"seat {first['seat'] + 1}/{first['players']}",
            loc="left", fontsize=11, y=1.34,
        )
        prior_labels = ["initial"]
        for previous in trajectory[:-1]:
            control_label = control["labels"][previous["control"][control_index]]
            move, cue = control_label.split(" / ")
            prior_labels.append(f"{short_moves.get(move, move)}\n{cue[:3]}.")
        axis.set(
            xticks=decisions,
            xticklabels=[f"{step}\n{label}"
                         for step, label in zip(decisions, prior_labels, strict=True)],
            ylim=(-.055, 1.055), yticks=(0, .25, .5, .75, 1),
        )
        axis.tick_params(labelsize=10.7, pad=2)
        axis.grid(axis="y", color=GRID, linewidth=.8)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.legend(handles=legend, frameon=False, fontsize=9.8, loc="lower left",
                    bbox_to_anchor=(-.02, 1.006), borderaxespad=0, handlelength=1.64)
    for axis in axes[:, 0]:
        axis.set_ylabel("Forecast posterior", fontsize=10)
    fig.text(
        .05, .041,
        "Ticks show the decision number and prior input, starting with the model initializer.\n"
        "Later inputs give B's move class and cue (adv. adverse, neu. neutral, fav. favorable).",
        color=MUTED, fontsize=9,
    )
    return fig
