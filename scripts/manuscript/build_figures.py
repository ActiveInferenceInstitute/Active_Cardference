"""Build the manuscript figures and record their exact source and output hashes."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from figure_style import (
    BRASS,
    BURGUNDY,
    FELT,
    GRAPHITE,
    GRID,
    INK,
    LINE,
    MUTED,
    PAPER,
    SAGE,
    SAND,
    STRIPE,
    contrast_text,
    figure_rc,
    portrait_plate,
)
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory

if TYPE_CHECKING:
    from gnn_cards.catalog import Catalog

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "src/gnn_cards/validation/golden"
OUTPUT = ROOT / "output/figures"
RECORDS: dict[str, str] = {}
FIGURES: list[dict[str, str]] = []

mpl.use("Agg")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def input_bytes(path: Path) -> bytes:
    payload = path.read_bytes()
    RECORDS[path.relative_to(ROOT).as_posix()] = sha(payload)
    return payload


def record(name: str) -> dict:
    return json.loads(input_bytes(GOLDEN / f"{name}.json"))


def write(fig, name: str, label: str, alt: str) -> None:
    path = OUTPUT / f"{name}.png"
    fig.savefig(path, dpi=190, facecolor=fig.get_facecolor(), metadata={"Software": "GNN-Cards"})
    plt.close(fig)
    FIGURES.append({"label": f"fig:{label}", "filename": path.name, "alt_text": alt})


def _rule_plate(height: float, kicker: str, heading: str, description: str):
    fig = plt.figure(figsize=(8.2, height), facecolor=PAPER)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ax.hlines(1 - .14 / height, .055, .945, color=LINE, lw=.75)
    ax.hlines(1 - .14 / height, .055, .16, color=BRASS, lw=2.2)
    ax.text(.055, 1 - .28 / height, kicker, fontsize=10.5, weight="bold", color=BURGUNDY,
            va="top")
    ax.text(.055, 1 - .49 / height, heading, fontsize=24, family="DejaVu Serif", va="top")
    ax.text(.055, 1 - .92 / height, description, fontsize=11.2, color=MUTED, va="top")
    return fig, ax


def _rules_grid(ax, *, axis="x") -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=.8)
    ax.tick_params(labelsize=11, length=3)


def _rule_arrow(ax, start, end, *, color=GRAPHITE) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15,
                                linewidth=1.35, color=color))


PROBABILITY_MAP = mpl.colors.LinearSegmentedColormap.from_list(
    "cardference_probability", [PAPER, SAGE, FELT, INK]
)


def validation_atlas(blackjack: dict, baccarat: dict, rng: dict) -> None:
    fig, header = portrait_plate(
        "CLASSICAL VALIDATION", "Three ways to check the rules",
        "Compare returns to a reference, cross-check exact calculations, and test dealt positions.",
    )
    for y, title, method in (
        (.752, "Blackjack player return", "SEEDED SIMULATION"),
        (.470, "Baccarat house edge", "ENUMERATION + REPLAY"),
        (.246, "Shuffle position frequencies", "EMPIRICAL DIAGNOSTIC"),
    ):
        header.hlines(y + .022, .05, .95, color=LINE, lw=.75)
        header.text(.05, y, title, color=INK, size=14, weight="bold", va="top")
        header.text(.95, y, method, color=BURGUNDY, size=10.1, weight="bold",
                    va="top", ha="right")

    edge = blackjack["estimate"]
    blackjack_decks = blackjack["rules"]["decks"]
    header.text(.05, .717,
                f"{edge['rounds']:,} fresh-shoe rounds · {blackjack_decks}-deck basic strategy",
                size=11, color=MUTED, va="center")
    low, high = (100 * value for value in edge["ci95"])
    mean, reference = 100 * edge["mean_edge"], 100 * edge["published_point"]
    band_low, band_high = (100 * value for value in edge["acceptance_band"])
    for x, value, label, color in (
        (.05, f"{mean:.2f}%", "Mean player return", BURGUNDY),
        (.358, f"{low:.2f}% to {high:.2f}%", "95% normal interval", INK),
        (.740, f"{reference:.2f}%", "Published reference", BRASS),
    ):
        header.text(x, .680, value.replace("-", "\N{MINUS SIGN}"), color=color, size=17,
                    family="DejaVu Serif", va="center")
        header.text(x, .652, label, color=MUTED, size=10.7, va="center")
    ax = fig.add_axes((.215, .585, .693, .055), facecolor=PAPER)
    ax.hlines(0, band_low, band_high, lw=10, color=SAND, zorder=1)
    ax.vlines(reference, -.30, 1.34, color=BRASS, ls="--", lw=1.5)
    ax.errorbar(
        mean, 1, xerr=[[mean - low], [high - mean]],
        fmt="o", color=BURGUNDY, capsize=5, lw=2,
    )
    ax.set(yticks=(0, 1), yticklabels=("Mean acceptance", "95% interval"),
           ylim=(-.45, 1.45), xlabel="Player return (% of initial stake)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.label.set_size(10.7)
    ax.tick_params(labelsize=11.4, length=3)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    band_range = f"{band_low:.2f}% to {band_high:.2f}%".replace("-", "\N{MINUS SIGN}")
    location = "inside" if band_low <= mean <= band_high else "outside"
    header.text(.05, .518, f"Mean {location} the shaded acceptance band ({band_range}).",
                color=MUTED, size=10.6, va="center")

    baccarat_decks = baccarat["rules"]["decks"]
    header.text(.05, .430, f"{baccarat_decks}-deck shoe · exact edges under the declared wagers",
                size=11, color=MUTED, va="center")
    ax = fig.add_axes((.159, .344, .749, .062), facecolor=PAPER)
    bets = baccarat["enumeration"]["edges"]
    names = ("banker", "player", "tie")
    edges = [100 * bets[name] for name in names]
    bars = ax.barh([name.capitalize() for name in names], edges, color=FELT, height=.55)
    ax.bar_label(bars, labels=[f"{edge:.2f}%" for edge in edges], padding=5, fontsize=10.7)
    ax.invert_yaxis()
    ax.set_xlim(0, max(edges) * 1.16)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_xlabel("House edge (% of stake)", fontsize=10.7)
    ax.tick_params(labelsize=10.5, length=3)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.8)

    edge_difference = 100 * baccarat["analyzer"]["max_edge_difference"]
    engine_check = baccarat["engine_check"]
    deals = engine_check["deals"]
    matches = deals - len(engine_check["mismatches"])
    header.text(.05, .281, f"Max analyzer difference {edge_difference:g} percentage points"
                f"   ·   Engine and rules agree on {matches:,} of {deals:,} seeded deals.",
                size=10.6, color=MUTED, va="center")

    ax = fig.add_axes((.159, .054, .749, .144), facecolor=PAPER)
    decks = sorted(rng["decks"].items(), key=lambda item: item[1]["ratio"])
    ratios = [row["ratio"] for _, row in decks]
    below_cutoff = sum(ratio < 1 for ratio in ratios)
    header.text(.05, .214, f"{rng['samples']:,} shuffles per deck"
                f"   ·   {below_cutoff} of {len(decks)} deck recipes below their calibrated cutoff",
                size=10.8, color=MUTED, va="center")
    positions = range(len(decks))
    ax.hlines(positions, 0, ratios, color=LINE, lw=1.25)
    ax.scatter(ratios, positions, color=GRAPHITE, s=24, zorder=3)
    for index, ratio in enumerate(ratios):
        ax.annotate(f"{ratio:.3f}", (ratio, index), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=10.5)
    ax.axvline(1, color=BRASS, ls="--", lw=1.4)
    ax.text(1, 1.03, "Cutoff", transform=ax.get_xaxis_transform(),
            color=BRASS, fontsize=10.2, ha="center", va="bottom")
    ax.set(xlim=(0, max(1.12, max(ratios) * 1.20)),
           xlabel="Largest position statistic / deck-specific cutoff",
           ylim=(-.5, len(decks) - .5), xticks=(0, .25, .5, .75, 1),
           yticks=positions, yticklabels=[name for name, _ in decks])
    ax.xaxis.label.set_size(10.7)
    ax.tick_params(labelsize=10.5, length=3)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    write(fig, "validation_atlas", "validation-atlas",
          f"The Blackjack mean from seeded rounds lies {location} its shaded acceptance band. "
          "Its normal interval and the literature reference are also shown. Baccarat bars "
          "give enumerated house edges. Labels report the independent analyzer discrepancy "
          "and the number of seeded deals where engine and rules agree. Shuffle dots plot "
          "each deck's largest position statistic divided by its own calibrated cutoff.")


def dealer_oracle(blackjack: dict) -> None:
    fig, header = _rule_plate(
        6.15, "BLACKJACK", "What the dealer's upcard predicts",
        "Bust probabilities under stand on soft seventeen, given only the dealer's upcard.",
    )
    groups = blackjack["dealer"]["systems"]
    cards = list(groups["single_deck"]["by_upcard"])
    reference = np.array([100 * groups["infinite"]["by_upcard"][card]["bust"] for card in cards])
    positions = np.arange(len(cards))
    absolute = fig.add_axes((.13, .531, .803, .229))
    difference = fig.add_axes((.13, .157, .803, .194), sharex=absolute)
    absolute.plot(positions, reference, ls=":", lw=2.3, color=BRASS, label="Infinite deck")
    difference.axhline(0, color=BRASS, ls=":", lw=1.45)
    for key, label, color, style, marker in (
        ("single_deck", "Single deck", BURGUNDY, "-", "o"),
        ("six_deck", "Six decks", FELT, "--", "s"),
    ):
        rates = np.array([100 * groups[key]["by_upcard"][card]["bust"] for card in cards])
        absolute.plot(positions, rates, marker=marker, ms=4.7, ls=style, lw=1.7,
                      color=color, label=label)
        difference.plot(positions, rates - reference, marker=marker, ms=4.7, ls=style, lw=1.7,
                        color=color)
    upcard_labels = {"ten": "10", "ace": "A"}
    difference.set(xticks=positions, xticklabels=[upcard_labels.get(card, card) for card in cards],
                   xlabel="Dealer upcard value", xlim=(-.36, len(cards) - .64))
    absolute.tick_params(labelbottom=False)
    for ax in (absolute, difference):
        _rules_grid(ax, axis="y")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    absolute.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.13),
                    fontsize=10.4, handlelength=2.4)
    header.text(.13, .782, "Dealer bust probability (%)", size=12, weight="bold")
    header.text(.13, .375, "Finite minus infinite deck (percentage points)",
                size=12, weight="bold")
    header.text(.055, .038, "The calculation includes every possible hole card. "
                "Value 10 includes tens and face cards.",
                size=10.5, color=MUTED)
    write(fig, "dealer_oracle", "dealer-oracle",
          "The upper panel compares Blackjack dealer bust probabilities conditional only "
          "on the upcard. The rules stand on soft seventeen and include every hole card. "
          "The lower panel shows the single- and six-deck probabilities minus the "
          "infinite-deck probabilities in percentage points.")


def poker_space(poker: dict) -> None:
    fig, header = _rule_plate(
        6.0, "POKER HAND ENUMERATION", "How seven cards change the hand mix",
        "Classify every five-card set and every seven-card set by its best five-card hand.",
    )
    five = poker["five_card"]["counts"]
    seven = poker["seven_card"]["counts"]
    categories = list(reversed(five))
    total_five, total_seven = sum(five.values()), sum(seven.values())
    rates_five = [100 * five[cat] / total_five for cat in categories]
    rates_seven = [100 * seven[cat] / total_seven for cat in categories]
    ax = fig.add_axes((.225, .159, .438, .581))
    y = np.arange(len(categories))
    for row, first, second in zip(y, rates_five, rates_seven, strict=True):
        ax.plot([first, second], [row + .105, row - .105], color=LINE, lw=1.7)
    ax.scatter(rates_five, y + .105, s=39, color=BURGUNDY, zorder=3)
    ax.scatter(rates_seven, y - .105, s=40, marker="D", color=FELT, zorder=3)
    ax.set(yticks=y, yticklabels=[cat.replace("_", " ").capitalize() for cat in categories],
           xscale="log", xlabel="Share of sets (%, log scale)", ylim=(len(y) - .42, -.58),
           xlim=(.001, 100.0), xticks=(.001, .01, .1, 1, 10, 100))
    ax.set_xticklabels(("0.001", "0.01", "0.1", "1", "10", "100"))
    _rules_grid(ax)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines["left"].set_visible(False)
    number = fig.add_axes((.695, .159, .25, .581), sharey=ax, xlim=(0, 1))
    number.set_axis_off()
    for x, title, color, rates in (
        (.35, "● Five cards", BURGUNDY, rates_five),
        (.98, "◆ Seven cards", FELT, rates_seven),
    ):
        number.text(x, 1.06, title, transform=number.transAxes, ha="right", va="center",
                    color=color, size=10.7, weight="bold")
        for row, value in zip(y, rates, strict=True):
            number.text(x, row, f"{value:.4g}%", ha="right", va="center", size=10.5)
    header.text(.055, .061, f"Enumerated sets   {total_five:,} with five cards   ·   "
                f"{total_seven:,} with seven cards", color=MUTED, size=10.5)
    header.text(.055, .029, "The table rounds percentages calculated from exact counts.",
                color=MUTED, size=10.2)
    write(fig, "poker_space", "poker-space",
          "From straight flush to high card, a circle and a diamond give each class's "
          "exact frequencies for five-card and seven-card sets on a logarithmic scale. "
          "The table displays the rounded percentage for every class at both set sizes.")


def duplicate_design() -> None:
    fig, ax = _rule_plate(
        5.32, "MATCHED-DEAL DESIGN", "One deck order, two seatings",
        "In this heads-up example, both policies occupy each seat on the same initial deal.",
    )
    for index in range(3):
        ax.add_patch(FancyBboxPatch(
            (.098 + .012 * index, .629 + .019 * index), .043, .099,
            boxstyle="round,pad=.002,rounding_size=.008", facecolor=FELT,
            edgecolor=PAPER, lw=1.1, hatch="xx" if index == 2 else None,
        ))
    ax.text(.197, .737, r"Deal block $g$", size=15, weight="bold", va="top")
    ax.text(.197, .682, "Reuse the same initial card order for both replays.",
            size=11.5, color=MUTED, va="top")
    ax.vlines(.5, .59, .623, color=GRAPHITE, lw=1.35)
    ax.hlines(.593, .27, .73, color=GRAPHITE, lw=1.35)
    for x, first, second, label in (
        (.27, "A", "B", "Original seating"), (.73, "B", "A", "Swapped seating"),
    ):
        _rule_arrow(ax, (x, .595), (x, .54))
        ax.add_patch(FancyBboxPatch(
            (x - .21, .288), .42, .236, boxstyle="round,pad=.005,rounding_size=.017",
            facecolor=STRIPE, edgecolor=LINE, lw=.85,
        ))
        ax.text(x, .484, label, ha="center", va="center", size=13, weight="bold")
        for offset, seat, policy in ((-.102, "Seat 0", first), (.102, "Seat 1", second)):
            color = BURGUNDY if policy == "A" else FELT
            ax.text(x + offset, .422, seat, ha="center", va="center", size=10.4, color=MUTED)
            ax.text(x + offset, .355, f"Policy {policy}", ha="center", va="center",
                    size=12.5, weight="bold", color=color)
        _rule_arrow(ax, (x, .273), (x, .228))
    ax.hlines(.228, .27, .73, color=GRAPHITE, lw=1.35)
    _rule_arrow(ax, (.5, .228), (.5, .183))
    ax.text(.5, .138, r"One contrast per block  $D_g=M_{gA}-M_{gB}$",
            ha="center", va="center", size=14, weight="bold")
    ax.text(.5, .070, "Average each policy's payoffs across seats. Resample the whole blocks.",
            ha="center", va="center", size=10.9, color=MUTED)
    write(fig, "duplicate_design", "duplicate-design",
          "A heads-up example uses one fixed deck order twice and swaps the policies "
          "between seats. The difference between their average payoffs is one contrast "
          "per deal block. Bootstrap resampling keeps both seatings together.")


def poker_oracles(kuhn: dict, leduc: dict) -> None:
    fig, header = _rule_plate(
        5.45, "POKER VALIDATION", "Return estimates and regression bounds",
        "The sampling interval and the receipt's tolerance answer different questions.",
    )
    values = [
        ("Kuhn", kuhn, float(Fraction(kuhn["oracle"]["exact_value"])), "Analytic value"),
        ("Leduc", leduc, leduc["oracle"]["game_value"], "Evaluated average profile"),
    ]
    bounds = []
    for _, source, reference, _ in values:
        sample = source["summary"]
        mean, tolerance = sample["mean_payoff_seat_zero"], 3 * sample["standard_error"]
        bounds.extend((mean - tolerance, mean + tolerance, reference))
    lower, upper = min(bounds), max(bounds)
    pad = .12 * (upper - lower)
    for x, (name, source, reference, reference_label) in zip((.085, .548), values, strict=True):
        ax = fig.add_axes((x, .295, .374, .212))
        sample = source["summary"]
        mean, error = sample["mean_payoff_seat_zero"], sample["standard_error"]
        margin, tolerance = 1.96 * error, 3 * error
        ax.axvline(reference, ls="--", color=BRASS, lw=1.8)
        ax.errorbar(mean, .72, xerr=margin, fmt="o", capsize=5, color=BURGUNDY, lw=2.1)
        ax.hlines(.22, mean - tolerance, mean + tolerance, lw=8, color=SAND, zorder=1)
        ax.set(yticks=[], ylim=(0, 1), xlim=(lower - pad, upper + pad))
        _rules_grid(ax)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.spines["left"].set_visible(False)
        header.text(x, .68, name, size=16, weight="bold")
        header.text(x, .607, f"{sample['samples']:,} sampled hands", size=10.9, color=MUTED)
        header.text(x, .544, f"{reference_label}  {reference:+.4f}", size=10.65, color=BRASS)
        if abs(reference - mean) > margin:
            header.text(x, .185, "Reference lies outside interval", size=10, color=MUTED)
        header.text(x, .135, f"Mean  {mean:+.4f}", size=10.65, color=BURGUNDY)
    header.text(.5, .077, "Seat-zero return (ante units per hand)", ha="center", size=11.5)
    header.text(.055, .046, "Upper line: approximate 95% interval", size=10.6, color=BURGUNDY)
    header.text(.945, .046, "Lower band: 3 standard errors", ha="right", size=10.6, color=INK)
    write(fig, "poker_oracles", "poker-oracles",
          "Points and approximate 95 percent intervals show seeded mean payoffs for seat zero "
          "on a shared scale in ante units per hand. Dashed lines mark the analytic Kuhn game "
          "value and the evaluated Leduc average profile. The Leduc reference sits just "
          "outside the sampling interval, and the receipt's separate regression tolerance passes.")


def war_stops(war: dict) -> None:
    fig, header = _rule_plate(
        5.65, "WAR SIMULATION", "How play ends under play-order pickup",
        "Stop reasons cover every recorded game. Lengths condition on termination.",
    )
    summary = war["summary"]
    counts = summary["reasons"]
    reasons = {
        "cannot-war": ("Cannot complete war", FELT),
        "empty-pile": ("Empty pile", GRAPHITE),
        "cycle": ("Detected cycle", BURGUNDY),
        "battle-cap": ("Battle limit", BRASS),
    }
    present = [key for key in reasons if key in counts]
    stops = [counts[key] for key in present]
    stop_labels = [reasons[key][0] for key in present]
    stop_ax = fig.add_axes((.25, .559, .672, .148))
    bars = stop_ax.barh(stop_labels, stops, color=[reasons[key][1] for key in present], height=.64)
    total = summary["sample_size"]
    stop_ax.bar_label(bars, labels=[f"{n:,}   {n / total:.1%}" for n in stops],
                      padding=5, fontsize=10.5)
    _rules_grid(stop_ax)
    stop_ax.tick_params(axis="y", length=0)
    stop_ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    stop_ax.set(xlim=(0, 1.34 * max(stops)), xlabel="Games (count)")
    stop_ax.invert_yaxis()
    header.text(.055, .748, f"Why the simulation stopped  ·  {total:,} games",
                size=12.8, weight="bold")
    duration = summary["battles"]
    duration_ax = fig.add_axes((.25, .129, .672, .232))
    for row, key in enumerate(("median", "mean", "p90", "p99")):
        value = duration[key]
        duration_ax.hlines(row, 0, value, color=LINE, lw=1.6)
        duration_ax.scatter(value, row, color=BURGUNDY, s=41, zorder=3)
        text = f"{value:,.1f}" if key == "mean" else f"{value:,}"
        duration_ax.annotate(text, (value, row), xytext=(7, 0), textcoords="offset points",
                             va="center", size=10.5)
    duration_ax.hlines(4, duration["min"], duration["max"], color=BRASS, lw=2)
    duration_ax.scatter([duration["min"], duration["max"]], [4, 4], color=BRASS,
                        marker="|", s=135)
    duration_ax.text((duration["min"] + duration["max"]) / 2, 4,
                     f"{duration['min']:,} to {duration['max']:,}", size=10.4,
                     color=BRASS, va="center", ha="center",
                     bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 2})
    duration_ax.set(yticks=range(5), yticklabels=[
        "Median", "Mean", "90th percentile", "99th percentile", "Observed range",
    ], ylim=(4.55, -.55), xlim=(0, duration["max"] * 1.04), xlabel="Top-level battles (count)")
    duration_ax.tick_params(axis="y", length=0)
    _rules_grid(duration_ax)
    duration_ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    header.text(.055, .413, f"How long play lasted  ·  {duration['count']:,} terminating games",
                size=12.8, weight="bold")
    write(fig, "war_stops", "war-stops",
          "Bars give counts and shares of simulated War games by stop reason. The lower chart "
          "shows the recorded median, mean, upper percentiles, and labeled observed range "
          "of top-level battles among terminating games.")


def read_catalog() -> Catalog:
    package = ROOT / "src/gnn_cards"
    # Resolve this checkout rather than a previously installed editable package.
    sys.path.insert(0, str(package.parent))
    from gnn_cards.catalog import build_catalog

    sources = [
        package / "catalog.py",
        package / "core/deck.py",
        package / "decks/__init__.py",
        package / "games/__init__.py",
        package / "games/loader.py",
        *package.glob("decks/*.yaml"),
        *package.glob("games/*/game.yaml"),
        *package.glob("games/*/hooks.py"),
        *package.glob("games/*/rules.py"),
    ]
    for path in sorted(sources):
        input_bytes(path)
    return build_catalog()


PROBE_MODELS = {
    "kuhn": "kuhn_aif_p1",
    "blackjack": "blackjack_aif_p1",
    "leduc": "leduc_aif_p1",
    "baccarat": "baccarat_aif_p1",
}
MODEL_NAMES = {
    "kuhn": "Kuhn",
    "blackjack": "Blackjack",
    "leduc": "Leduc",
    "baccarat": "Baccarat",
}

TENSOR_PANELS = (
    ("kuhn", "A_m2", "s_f2", {"s_f0": "Q", "s_f1": "J"}),
    ("blackjack", "B_f0", "s_f0", {"s_f3": "playing", "u_c0": "hit"}),
    ("leduc", "A_m2", "s_f2", {}),
    ("baccarat", "A_m0", "s_f1", {"s_f0": "tie", "s_f2": "resolved"}),
)


@dataclass(frozen=True, slots=True)
class TensorSlice:
    tensor_id: str
    values: np.ndarray
    row_axis: dict[str, Any]
    column_axis: dict[str, Any]
    conditions: tuple[str, ...]


def _tensor_slice(
    tensor: dict[str, Any], column_id: str, fixed_labels: dict[str, str]
) -> TensorSlice:
    axes = tensor["axes"]
    axis_ids = tuple(axis["id"] for axis in axes)
    column = axis_ids.index(column_id, 1)
    expected_fixed = {axis_id for index, axis_id in enumerate(axis_ids) if index not in (0, column)}
    if expected_fixed != set(fixed_labels):
        raise ValueError(f"Tensor {tensor['id']} conditioning axes differ from the plate")
    indices: list[int | slice] = []
    conditions: list[str] = []
    for index, axis in enumerate(axes):
        if index in (0, column):
            indices.append(slice(None))
        else:
            value = fixed_labels[axis["id"]]
            indices.append(axis["labels"].index(value))
            conditions.append(f"{axis['name']} = {value}")
    matrix = np.asarray(tensor["values"], dtype=np.float64)[tuple(indices)]
    if matrix.shape != (axes[0]["size"], axes[column]["size"]):
        raise ValueError(f"Tensor {tensor['id']} does not yield the declared matrix shape")
    return TensorSlice(tensor["id"], matrix, axes[0], axes[column], tuple(conditions))


def read_model_views() -> tuple[
    dict[str, dict[str, Any]], dict[str, TensorSlice], dict[str, dict[str, Any]],
]:
    """Bind analytical probe slices and play models by document ID."""
    from gnn_cards.dashboard.model_inspection import inspect_model, inspect_tensor, list_models
    from gnn_cards.games import available_games
    from gnn_cards.gnn.play_documents import PLAY_MANIFEST

    package = ROOT / "src/gnn_cards"
    shipped = {model["id"]: model for model in list_models()}
    active_ids = {game: f"{game}-play" for game in available_games() if game != "war"}
    required = set(PROBE_MODELS.values()) | set(active_ids.values())
    if not required <= set(shipped):
        raise ValueError("Model Lab is missing a probe or playable model document")
    if any(shipped[model_id].get("profile") != "research" for model_id in PROBE_MODELS.values()):
        raise ValueError("An analytical probe was classified as a playable profile")
    if any(shipped[model_id].get("profile") != "play" for model_id in active_ids.values()):
        raise ValueError("A playable model was classified as an analytical probe")
    sources = [
        ROOT / "specs/gnn-pin.json",
        PLAY_MANIFEST,
        package / "spec.py",
        package / "dashboard/model_inspection.py",
        *package.glob("aif/*.py"),
        *package.glob("gnn/*.py"),
        *package.glob("gnn/examples/*.gnn.md"),
        *package.glob("gnn/examples/gnn-pin.json"),
    ]
    for path in sorted(sources):
        input_bytes(path)
    for summary in shipped.values():
        document = summary["document"]
        document_path = document["path"]
        payload = input_bytes(ROOT / document_path)
        if sha(payload) != document["sha256"]:
            raise ValueError(f"Inspected model document differs from its source: {document_path}")
    probes = {name: inspect_model(model_id) for name, model_id in PROBE_MODELS.items()}
    slices = {
        game: _tensor_slice(inspect_tensor(PROBE_MODELS[game], tensor_id), column, conditions)
        for game, tensor_id, column, conditions in TENSOR_PANELS
    }
    playable = {game: inspect_model(model_id) for game, model_id in active_ids.items()}
    return probes, slices, playable


def _axis_ticks(labels: list[str]) -> tuple[list[int], list[str]]:
    if len(labels) <= 7:
        ticks = list(range(len(labels)))
    else:
        ticks = list(range(0, len(labels) - 1, (len(labels) + 4) // 5))
        ticks.append(len(labels) - 1)
    return ticks, [labels[index].replace("_", " ") for index in ticks]


def gnn_execution_paths(parser_version: str):
    """Show the default reader, the reference check, and the renderer fixtures."""
    fig, ax = _rule_plate(
        7.35, "GNN EXECUTION AND VERIFICATION", "From GNN text to executable inference",
        "The default runtime reads the verified document with the upstream GNN parser.",
    )

    def panel(x, y, width, height, title, detail, *, color=FELT, fill=PAPER):
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0,rounding_size=.012",
            facecolor=fill, edgecolor=LINE, linewidth=.85,
        ))
        ax.text(x + .019, y + height - .022, title, va="top", fontsize=11.1,
                weight="bold", color=color)
        ax.text(x + .019, y + height - .058, detail, va="top", fontsize=10.6,
                linespacing=1.32, color=INK)

    panel(.055, .745, .89, .093, "One verified GNN document",
          "The shipped bytes supply the structure, parameters, and card-game binding.",
          fill=STRIPE)
    centers = (.262, .738)
    for x in centers:
        _rule_arrow(ax, (x, .741), (x, .708), color=FELT)
    panel(.055, .589, .414, .115, f"Default · upstream GNN {parser_version}",
          "Parse the structure and parameters\nwith the pinned upstream reader.")
    panel(.531, .589, .414, .115, "Gate · local reference reader",
          "Read the same bytes with the\nCardference reference reader.",
          color=BURGUNDY)
    ax.text(.50, .559, "Compare declarations in the gate",
            ha="center", va="center", fontsize=10.5, color=MUTED)
    for x in centers:
        _rule_arrow(ax, (x, .580), (x, .536), color=FELT)

    panel(.055, .406, .414, .125, "Bind for play and inspection",
          "Cardference binds the card-game model.\nNumPy powers play and Model Lab.")
    panel(.531, .406, .414, .125, "Bind the comparison model",
          "Use the same Cardference binding.\nCompare both models in NumPy.",
          color=BURGUNDY)
    for x in centers:
        _rule_arrow(ax, (x, .402), (x, .370), color=FELT)

    panel(.055, .222, .89, .143, "Conformance receipt · ./run.sh gnn",
          "Check upstream semantics, transition orientation, and consistency.\n"
          "Compare bound tensors, dependencies, and policy order. Record the document digest.\n"
          "Compare priors, beliefs, and policy outputs on synthetic observations.",
          fill=STRIPE)
    panel(.055, .076, .89, .112, "Separate backend equivalence fixtures",
          "Run fixed-play and analytical fixtures in NumPy and the optional pymdp Agent.\n"
          "Compare priors, posterior beliefs, and policy arithmetic.", color=BRASS)
    return fig


def model_tensor_atlas(slices: dict[str, TensorSlice]) -> None:
    fig = plt.figure(figsize=(9.2, 8.1), facecolor=PAPER)
    fig.text(.05, .95, "ANALYTICAL GNN PROBES", color=BURGUNDY, fontsize=10, weight="bold")
    fig.text(.05, .891, "From model states to probabilities", family="DejaVu Serif", fontsize=26)
    fig.text(.05, .845, "A gives observation likelihoods. B gives transitions under a control.",
             fontsize=11, color=MUTED)
    panels = (
        ("kuhn", "Kuhn · outcome likelihood", .18, .563),
        ("blackjack", "Blackjack · hand transition", .625, .563),
        ("baccarat", "Baccarat · settlement likelihood", .18, .205),
        ("leduc", "Leduc · board likelihood", .625, .205),
    )
    blackjack_example = ""
    image = mpl.cm.ScalarMappable(cmap=PROBABILITY_MAP, norm=mpl.colors.Normalize(0, 1))
    for game, title, x, y in panels:
        tensor = slices[game]
        axis = fig.add_axes((x, y, .322, .181))
        condition = " · ".join(tensor.conditions) or "Full modeled board likelihood"
        fig.text(x, y + .231, title, fontsize=12, weight="bold")
        fig.text(x, y + .199, f"{tensor.tensor_id}  |  {condition}", fontsize=9, color=BURGUNDY)
        axis.imshow(tensor.values, cmap=PROBABILITY_MAP, vmin=0, vmax=1,
                    interpolation="nearest", aspect="auto")
        x_ticks, x_labels = _axis_ticks(tensor.column_axis["labels"])
        y_ticks, y_labels = _axis_ticks(tensor.row_axis["labels"])
        if game == "kuhn":
            x_labels = [
                "start", "P1\ncheck", "P1\nbet", "P2 bet\nafter check", "fold", "show-\ndown",
            ]
        elif game == "blackjack":
            x_ticks = y_ticks = [0, 7, 12, 18, 23, 28]
            x_labels = [tensor.column_axis["labels"][i] for i in x_ticks]
            y_labels = [tensor.row_axis["labels"][i] for i in y_ticks]
            current_hand = tensor.column_axis["labels"].index("hard 16")
            bust = tensor.row_axis["labels"].index("bust")
            axis.axvspan(current_hand - .5, current_hand + .5, facecolor="none",
                         edgecolor=BURGUNDY, linewidth=1)
            bust_probability = tensor.values[bust, current_hand]
            blackjack_example = f"Blackjack · hit on hard 16: {bust_probability:.1%} to bust."
        axis.set_xticks(x_ticks, x_labels, rotation=47 if game == "blackjack" else 0,
                        ha="right" if game == "blackjack" else "center")
        axis.set_yticks(y_ticks, y_labels)
        axis.tick_params(labelsize=8.2 if game == "blackjack" else 9, length=0, pad=4)
        axis.set_xlabel(tensor.column_axis["name"], fontsize=10, weight="bold", labelpad=5)
        axis.set_ylabel(tensor.row_axis["name"], fontsize=10, weight="bold", labelpad=7)
        if tensor.values.size <= 36:
            axis.set_xticks(np.arange(tensor.values.shape[1]) - .5, minor=True)
            axis.set_yticks(np.arange(tensor.values.shape[0]) - .5, minor=True)
            axis.grid(which="minor", color=LINE, linewidth=.6)
            axis.tick_params(which="minor", bottom=False, left=False)
            for (row, col), probability in np.ndenumerate(tensor.values):
                axis.text(col, row, f"{probability:.2g}", ha="center", va="center",
                          color=contrast_text(PROBABILITY_MAP(probability)[:3]), fontsize=9.5)
    colorbar = fig.colorbar(image, cax=fig.add_axes((.55, .105, .397, .017)),
                            orientation="horizontal", ticks=[0, .25, .5, .75, 1])
    colorbar.ax.tick_params(labelsize=8, length=2)
    fig.text(.05, .107, blackjack_example, fontsize=9.5, color=BURGUNDY, weight="bold")
    fig.text(.05, .057, "Each column is one conditional distribution. Blackjack\n"
             "shows all matrix entries with selected labels on its axes.", fontsize=9, color=MUTED)
    fig.text(.55, .057, "Conditional probability", fontsize=10, weight="bold")
    write(fig, "model_tensor_atlas", "model-tensor-atlas",
          "Four conditional tables from analytical GNN probes use a shared probability "
          "scale. Kuhn and Baccarat show outcome likelihoods at fixed states. Blackjack "
          "outlines hard sixteen in a hit transition matrix and labels its bust probability. "
          "Leduc shows the identity likelihood from the modeled board rank to its observation.")


def play_transition_atlas(models: dict[str, dict[str, Any]]) -> None:
    """One control-conditioned transition slice for each playable GNN model."""
    from plot_model_inference_audit import GAME_NAMES

    from gnn_cards.dashboard.model_inspection import inspect_tensor

    rows = (len(models) + 1) // 2
    fig = plt.figure(figsize=(8.65, 1.6 + 1.43 * rows), facecolor=PAPER)
    fig.text(.05, .964, "GNN PLAY PROFILES", color=BURGUNDY, fontsize=10, weight="bold")
    fig.text(.05, .925, "From latent outlook to next forecast", family="DejaVu Serif", fontsize=27)
    fig.text(.05, .887, r"$B_{\mathrm{f1}}$ · First listed move class under a neutral cue.",
             fontsize=11, color=MUTED)
    fig.text(.05, .851, "Rows: next forecast · columns: adverse, balanced, favorable outlook",
             color=BURGUNDY, fontsize=11.4, weight="bold")
    height = .51 / rows
    for index, (game, model) in enumerate(models.items()):
        tensor = inspect_tensor(model["id"], "B_f1")
        action_axis = tensor["axes"][-1]
        control = next(label for label in action_axis["labels"] if label.endswith("/ neutral cue"))
        matrix = _tensor_slice(tensor, "s_f0", {action_axis["id"]: control})
        row, column = divmod(index, 2)
        x = (.222, .706)[column]
        y = .107 + (.710 / rows) * (rows - row - 1)
        axis = fig.add_axes((x, y, .252, height))
        axis.imshow(matrix.values, cmap=PROBABILITY_MAP, vmin=0, vmax=1,
                    interpolation="nearest", aspect="auto")
        if tuple(matrix.column_axis["labels"]) != ("adverse", "balanced", "favorable"):
            raise ValueError(f"The shared outlook labels do not match {model['id']}")
        axis.set_xticks([])
        axis.set_yticks(range(matrix.values.shape[0]), matrix.row_axis["labels"])
        move = control.split(" / ")[0]
        axis.set_title(f"{GAME_NAMES[game]}  ·  {move}", loc="left", fontsize=11.8, pad=3)
        axis.tick_params(labelsize=10.8, length=0, pad=3)
        axis.set_xticks(np.arange(matrix.values.shape[1]) - .5, minor=True)
        axis.set_yticks(np.arange(matrix.values.shape[0]) - .5, minor=True)
        axis.grid(which="minor", color=PAPER, linewidth=1)
        axis.tick_params(which="minor", bottom=False, left=False)
        for (row, col), probability in np.ndenumerate(matrix.values):
            axis.text(col, row, f"{probability:.2f}", ha="center", va="center",
                      color=contrast_text(PROBABILITY_MAP(probability)[:3]), fontsize=11.7)
    image = mpl.cm.ScalarMappable(cmap=PROBABILITY_MAP, norm=mpl.colors.Normalize(0, 1))
    colorbar = fig.colorbar(image, cax=fig.add_axes((.63, .064, .328, .012)),
                            orientation="horizontal", ticks=[0, .25, .5, .75, 1])
    colorbar.ax.tick_params(labelsize=8.5, length=2)
    fig.text(.05, .061, "Read down a column for one model forecast distribution.\n"
             "Numbers are rounded. Color uses full-precision values.", fontsize=10, color=MUTED)
    fig.text(.63, .026, "Conditional probability", fontsize=9.5, weight="bold")
    write(fig, "play_transition_atlas", "play-transition-atlas",
          "One three-by-three forecast transition slice per playable GNN model. Columns "
          "show adverse, balanced, and favorable latent outlook. Rows name the game's next "
          "forecast categories. Each panel fixes the first listed move class and neutral cue. "
          "The printed probabilities are rounded.")


def base_prior_predictive(models: dict[str, dict[str, Any]]) -> None:
    rows = [
        item
        for model in models.values()
        for item in model["prior_predictive"]["modalities"]
    ]
    max_categories = max(len(item["probabilities"]) for item in rows)
    probabilities = np.full((len(rows), max_categories), np.nan)
    for row, item in enumerate(rows):
        values = item["probabilities"]
        probabilities[row, :len(values)] = values
    cmap = PROBABILITY_MAP.with_extremes(bad=GRID)
    fig = plt.figure(figsize=(8.65, 2.9 + .39 * len(rows)), facecolor=PAPER)
    fig.text(.05, .947, "ANALYTICAL GNN PROBES", color=BURGUNDY, fontsize=10, weight="bold")
    fig.text(.05, .881, "What the model expects before observing",
             family="DejaVu Serif", fontsize=23)
    fig.text(.05, .828, "Base latent priors D", fontsize=11, weight="bold", color=BURGUNDY)
    fig.text(.265, .826, "→", fontsize=16, color=BRASS)
    fig.text(.308, .828, "Likelihood A", fontsize=11, weight="bold", color=BURGUNDY)
    fig.text(.455, .826, "→", fontsize=16, color=BRASS)
    fig.text(.501, .828, "Predicted observation distribution", fontsize=11, weight="bold",
             color=FELT)
    fig.text(.05, .78, "Sum likelihood columns weighted by the product of their factor priors.",
             fontsize=10, color=MUTED)
    probability_ax = fig.add_axes((.356, .213, .301, .455))
    entropy_ax = fig.add_axes((.697, .213, .16, .455), sharey=probability_ax)
    image = probability_ax.imshow(probabilities, cmap=cmap, vmin=0, vmax=1,
                                  interpolation="nearest", aspect="auto")
    probability_ax.set_title("Observation probabilities", loc="left", fontsize=11, pad=8)
    probability_ax.set_xlabel("Category index within each modality", fontsize=10)
    ticks = list(range(0, max_categories, max(1, max_categories // 6)))
    if ticks[-1] != max_categories - 1:
        ticks.append(max_categories - 1)
    probability_ax.set_xticks(ticks)
    probability_ax.set_yticks(range(len(rows)), [])
    probability_ax.tick_params(labelsize=11.5, length=0)
    probe_column, modality_column = .047, .158
    fig.text(probe_column, .693, "Probe", fontsize=11, weight="bold")
    fig.text(modality_column, .693, "Modality", fontsize=11, weight="bold")
    row_labels = blended_transform_factory(fig.transFigure, probability_ax.transData)
    for row, item in enumerate(rows):
        modality = item["name"].removeprefix("Observed ").removesuffix(" observation")
        probability_ax.text(modality_column, row, modality.capitalize(),
                            transform=row_labels, va="center", fontsize=10.8, color=MUTED)
    start = 0
    for game, model in models.items():
        end = start + len(model["prior_predictive"]["modalities"])
        probability_ax.text(probe_column, (start + end - 1) / 2, MODEL_NAMES[game],
                            transform=row_labels, va="center",
                            fontsize=11, color=BURGUNDY, weight="bold")
        if end < len(rows):
            probability_ax.axhline(end - .5, color=GRAPHITE, lw=.75)
            entropy_ax.axhline(end - .5, color=GRID, lw=.8)
        start = end

    entropies = [max(0.0, item["entropy_bits"]) for item in rows]
    max_entropy = max(1.0, max(entropies))
    entropy_ax.hlines(range(len(rows)), 0, entropies, color=SAGE, linewidth=3)
    entropy_ax.scatter(entropies, range(len(rows)), color=FELT, s=26, zorder=3)
    for row, item in enumerate(rows):
        entropy_ax.text(1.48, row, f"{item['support']}/{len(item['labels'])}",
                        transform=entropy_ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=10)
    entropy_ax.set_title("Entropy", loc="left", fontsize=11, pad=8)
    fig.text(.933, .693, "Support", fontsize=11, weight="bold", ha="right")
    entropy_ax.set_xlabel("Shannon bits", fontsize=10)
    entropy_ax.set_xlim(-.04 * max_entropy, 1.08 * max_entropy)
    entropy_ax.set_ylim(len(rows) - .5, -.5)
    entropy_ax.tick_params(axis="y", length=0, labelleft=False)
    entropy_ax.tick_params(axis="x", labelsize=10.8)
    entropy_ax.grid(axis="x", alpha=.18)
    colorbar = fig.colorbar(image, cax=fig.add_axes((.60, .102, .345, .016)),
                            orientation="horizontal", ticks=[0, .25, .5, .75, 1])
    colorbar.ax.tick_params(labelsize=8.5, length=2)
    board = next(item for item in models["leduc"]["prior_predictive"]["modalities"]
                 if item["name"] == "Observed board")
    no_board = board["probabilities"][board["labels"].index("none")]
    fig.text(.05, .107, f"Leduc · predicted probability of no board yet is {no_board:.0%}.",
             fontsize=10.5, color=BURGUNDY, weight="bold")
    fig.text(.05, .049, "Gray slots are outside a modality's category list.\n"
             "Support counts positive categories out of the total.", fontsize=10, color=MUTED)
    fig.text(.60, .049, "Predicted probability", fontsize=10, weight="bold")
    write(fig, "base_prior_predictive", "base-prior-predictive",
          "The diagram weights likelihood A by base latent priors D and sums over latent "
          "states. For each modality, a strip shows the resulting observation probabilities, "
          "a dot shows entropy in bits, and a separate column gives the positive category "
          "count over the total. The Leduc board prior is concentrated on no card yet.")


def deck_game_map(catalog: Catalog) -> None:
    fig, ax = _rule_plate(
        6.8, "DECK CATALOG", "Which games use each deck recipe",
        "Types count distinct attribute combinations. Cards include every physical copy.",
    )
    game_names = {
        deck.recipe: sorted(game.name for game in catalog.games if game.deck == deck.recipe)
        for deck in catalog.decks
    }
    columns = (.064, .321, .558, .654, .701)
    for i, (x, title) in enumerate(zip(columns, (
        "Recipe", "Composition", "Types", "Cards", "Game declarations",
    ), strict=True)):
        ax.text(x, .799, title, ha="right" if i in (2, 3) else "left",
                color=BURGUNDY, size=10.8, weight="bold")
    ax.hlines(.782, .055, .945, color=LINE, lw=.9)
    groups = (
        ("Recipes bound to a game", [deck for deck in catalog.decks if game_names[deck.recipe]]),
        ("Other packaged recipes", [deck for deck in catalog.decks if not game_names[deck.recipe]]),
    )
    y = .782
    row_height = .607 / (len(catalog.decks) + len(groups) + .68)
    for title, decks in groups:
        y -= row_height
        ax.axhspan(y, y + row_height, xmin=.055, xmax=.945, color=STRIPE)
        ax.text(.064, y + row_height / 2, title, va="center", size=10.7,
                color=BRASS, weight="bold")
        for deck in decks:
            games = game_names[deck.recipe]
            height = row_height * (1.68 if len(games) > 3 else 1.0)
            y -= height
            ax.hlines(y, .055, .945, color=GRID, lw=.7)
            center = y + height / 2
            names = "\n".join(" · ".join(games[i:i + 3]) for i in range(0, len(games), 3))
            operation = " · ".join((deck.operation, *deck.parents))
            for i, (x, value) in enumerate(zip(columns, (
                deck.recipe, operation, str(deck.n_types), str(deck.n_instances), names or "—",
            ), strict=True)):
                ax.text(x, center, value, va="center",
                        ha="right" if i in (2, 3) else "left",
                        size=10.4 if i == 0 else 10.2,
                        family="DejaVu Sans Mono" if i == 0 else "DejaVu Sans",
                        color=MUTED if i == 1 else INK)
    ax.text(.064, .109, "A repeated French deck adds card instances while keeping the same types.",
            va="center", fontsize=10.6, color=MUTED)
    write(fig, "deck_game_map", "deck-game-map",
          "The deck catalog includes packaged recipes and the inline repeat recipes used "
          "for Blackjack and Baccarat. Rows report each composition operation, named parent "
          "recipe, distinct card types, physical cards, and the identifiers of consuming games.")


def game_capabilities(
    catalog: Catalog, models: dict[str, Any], audit: dict, classical: tuple[dict, ...],
) -> None:
    games = sorted(catalog.games, key=lambda entry: entry.name)
    model_games = set(models)
    audited_decisions = {entry["game"]: entry["decisions"] for entry in audit["games"]}
    classical_games = {entry["game"] for entry in classical}
    known_games = {entry.name for entry in games}
    if not audited_decisions.keys() <= model_games or not (
        model_games | classical_games
    ) <= known_games:
        raise ValueError("A model, audit or game-specific record does not match the game catalog")
    fig, ax = _rule_plate(
        6.45, "GAME CATALOG", "What runs and what has been checked",
        "Read engine support alongside model and validation coverage.",
    )
    columns = (.065, .293, .421, .568, .719, .881)
    titles = ("Game", "Seats", "Engine", "Play GNN", "Audited\ndecisions", "Classical\nrecord")
    for i, (x, title) in enumerate(zip(columns, titles, strict=True)):
        ax.text(x, .792, title, ha="left" if i == 0 else "center",
                va="center", size=10.6, color=BURGUNDY, weight="bold")
    ax.hlines(.752, .055, .945, color=LINE, lw=.9)
    top, bottom = .752, .144
    height = (top - bottom) / len(games)
    display_names = {"draw5": "Five-card Draw", "holdem": "Texas Hold'em"}
    for index, game in enumerate(games):
        y = top - (index + .5) * height
        if index % 2 == 0:
            ax.axhspan(y - .5 * height, y + .5 * height, xmin=.052, xmax=.948, color=STRIPE)
        ax.text(columns[0], y, display_names.get(game.name, game.label),
                va="center", size=11.6, weight="bold")
        if not game.playable:
            seats = "—"
        elif game.players_min == game.players_max:
            seats = str(game.players_min)
        else:
            seats = f"{game.players_min} to {game.players_max}"
        ax.text(columns[1], y, seats, ha="center", va="center", size=11)
        ax.text(columns[2], y, "Playable" if game.playable else "Scaffold",
                ha="center", va="center", size=10.6, color=FELT if game.playable else MUTED)
        decisions = audited_decisions.get(game.name)
        ax.text(columns[4], y, "—" if decisions is None else f"{decisions:,}",
                ha="center", va="center", size=10.8,
                color=MUTED if decisions is None else BURGUNDY, weight="bold")
        for x, names, marker, color in (
            (columns[3], model_games, "o", FELT), (columns[5], classical_games, "D", BRASS),
        ):
            present = game.name in names
            if present:
                ax.scatter(x, y, marker=marker, color=color, s=54)
            else:
                ax.text(x, y, "—", ha="center", va="center", size=10.6, color=MUTED)
    ax.hlines(bottom, .055, .945, color=LINE, lw=.9)
    ax.text(.065, .102, "Marker = present   ·   dash = absent",
            va="center", fontsize=10.6, weight="bold")
    ax.text(.065, .058, "Audit counts focal decisions across the recorded seat configurations.",
            va="center", fontsize=10.4, color=MUTED)
    write(fig, "game_capabilities", "game-capabilities",
          "For each registered game the table gives supported seats and engine status. "
          "A circle marks a shipped GNN play model and a diamond a committed game-specific "
          "classical record. The audit column counts focal decisions from the fixed trajectories "
          "recorded for that game. Dashes mark absent records.")


def poker_rounds(catalog: Catalog) -> None:
    fig, ax = _rule_plate(
        5.75, "HEADS-UP FIXED-LIMIT POKER", "A private draw or a public board",
        "Both games use the same French deck. Follow each rule path from deal to settlement.",
    )
    labels_by_phase = {
        "draw5": {
            "deal": ("Ante and\ndeal", "Private hands\ndealt"),
            "first_bet": ("Opening\nbet", ""),
            "draw": ("Draw or\nstand pat", "Private cards,\npublic count"),
            "final_bet": ("Final\nbet", ""),
            "showdown": ("Showdown", "Hands revealed"),
            "settle": ("Settle", ""),
        },
        "holdem": {
            "deal": ("Blinds and\ndeal", "Hole cards\ndealt"),
            "preflop": ("Preflop", "Button\nopens"),
            "flop": ("Flop", "3 cards\non board"),
            "turn": ("Turn", "4 cards\non board"),
            "river": ("River", "5 cards\non board"),
            "showdown": ("Showdown", "Hands\nrevealed"),
            "settle": ("Settle", ""),
        },
    }
    information_phases = {"deal", "draw", "flop", "turn", "river", "showdown"}
    for y, game_name, heading, summary in (
        (.593, "draw5", "Five-card Draw", "Each seat sees its own replacements."),
        (.250, "holdem", "Texas Hold'em", "The other seat opens each round after preflop."),
    ):
        game = next(game for game in catalog.games if game.name == game_name)
        phases = labels_by_phase[game_name]
        if not game.playable or set(phases) != set(game.phases):
            raise ValueError(f"Poker timeline is out of date for {game_name}: {game.phases}")
        positions = np.linspace(.111, .895, len(game.phases))
        ax.text(.055, y + .147, heading, fontsize=16, weight="bold")
        ax.text(.945, y + .149, summary, ha="right", fontsize=10.6, color=MUTED)
        ax.hlines(y, positions[0], positions[-1], color=LINE, lw=2)
        for x, phase in zip(positions, game.phases, strict=True):
            phase_label, detail = phases[phase]
            action_color = FELT if phase in information_phases else GRAPHITE
            ax.scatter(x, y, s=83, color=action_color, edgecolor=PAPER, lw=1, zorder=3,
                       marker="D" if phase in information_phases else "o")
            ax.text(x, y + .024, phase_label, ha="center", va="bottom",
                    size=11, weight="bold")
            ax.text(x, y - .031, detail, ha="center", va="top", size=9.8, color=MUTED)
    ax.hlines(.126, .055, .945, color=LINE, lw=.8)
    ax.text(.055, .091, "Diamonds mark opportunities to deal or reveal cards. A fold can end play.",
            fontsize=10.7, color=MUTED, va="center")
    ax.text(.055, .048, "At showdown the best five-card key wins. Equal keys split the pot.",
            fontsize=10.7, color=MUTED, va="center")
    write(fig, "poker_rounds", "poker-rounds",
          "Two ordered phase paths highlight private replacement and the public draw count "
          "in Five-card Draw. Texas Hold'em progressively reveals three, four, then five cards "
          "on the shared board, with the nonbutton seat opening after preflop. Either game "
          "can end by folding. Diamonds mark phases when cards can be dealt or revealed.")


def baccarat_tableau(baccarat: dict) -> None:
    fig, header = _rule_plate(
        5.95, "PUNTO BANCO", "When the banker draws a third card",
        "The decision depends on the banker's two-card total and the player's draw.",
    )
    values = baccarat["enumeration"]["tableau"]
    rules = baccarat["rules"]
    natural = rules["natural_total"]
    labels = sorted((value for value in values if int(value) < natural), key=int)
    colour = mpl.colors.ListedColormap([STRIPE, FELT])
    drawn = np.asarray([values[label] for label in labels])
    stood = np.asarray([[int(label) <= rules["banker_draws_through"]] for label in labels])
    for left, width, cells, title in (
        (.147, .641, drawn, "Player draws · third-card value"),
        (.861, .0641, stood, "Player stands"),
    ):
        ax = fig.add_axes((left, .185, width, .482))
        ax.imshow(cells, cmap=colour, aspect="auto", interpolation="none", vmin=0, vmax=1)
        for y, row in enumerate(cells):
            for x, draws in enumerate(row):
                ax.text(x, y, "D" if draws else "S", ha="center", va="center",
                        color=PAPER if draws else INK, weight="bold", size=11.4)
        ax.set_xticks(np.arange(cells.shape[1] + 1) - .5, minor=True)
        ax.set_yticks(np.arange(cells.shape[0] + 1) - .5, minor=True)
        ax.grid(which="minor", color=PAPER, lw=1.1)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis="both", which="both", length=0, labelsize=11)
        if cells.shape[1] == 1:
            ax.set(xticks=[], yticks=[])
        else:
            ax.set(xticks=range(cells.shape[1]), yticks=range(len(labels)), yticklabels=labels,
                   ylabel="Banker's two-card total (modulo 10)")
            ax.xaxis.tick_top()
        header.text(left + width / 2, .748, title, ha="center", size=11.2, weight="bold")
    header.text(.147, .117, "D  Draw", color=FELT, weight="bold", size=11.5)
    header.text(.286, .117, "S  Stand", weight="bold", size=11.5)
    header.text(.147, .073, "A card value of 0 includes tens and face cards.",
                color=MUTED, size=10.7)
    header.text(.147, .037, "Natural totals end the coup before a third-card decision.",
                color=MUTED, size=10.7)
    write(fig, "baccarat_tableau", "baccarat-tableau",
          "For each banker two-card total modulo ten, the main Baccarat grid gives the action "
          "for every possible player third-card value. A separate column covers a player stand. "
          "Ten-valued cards map to zero. D represents draw and S represents stand. "
          "Natural rounds end before these rules apply.")


def main() -> None:
    with figure_rc():
        build()


def build() -> None:
    from plot_benchmark_study import compute_cost, head_to_head, paired_payoffs
    from plot_framework_abstracts import (
        cover_art,
        engine_atlas,
        inference_atlas,
        opening_decisions,
    )
    from plot_gnn_learning import learning_curves, learning_parameters, learning_variation
    from plot_model_inference_audit import plot_belief_trajectories, plot_model_inference_audit
    from plot_poker_cover import tensor_reference
    from plot_robustness import focal_robustness, rating_capacity, seed_robustness
    from plot_strategy_abstracts import focal_directions, head_to_head_scores

    RECORDS.clear()
    FIGURES.clear()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    blackjack = record("blackjack")
    baccarat = record("baccarat")
    rng = record("rng_validation")
    poker = record("poker_frequencies")
    kuhn = record("kuhn")
    leduc = record("leduc")
    war = record("war")
    inference_audit = record("model_inference_audit")
    benchmark_study = record("benchmark_study")
    policy_cost_study = record("policy_cost_study")
    robustness = record("strategy_robustness")
    learning = record("gnn_learning_study")
    archived = ROOT / "output/reports/archived_learning_diagnostics.json"
    archived_learning = json.loads(input_bytes(archived))
    for name in ("figure_style.py", "build_inference_audit.py", "plot_model_inference_audit.py",
                 "build_benchmark_evidence.py", "plot_benchmark_study.py",
                 "plot_framework_abstracts.py", "plot_poker_cover.py", "plot_strategy_abstracts.py",
                 "build_robustness_evidence.py",
                 "plot_robustness.py", "build_gnn_learning_evidence.py", "plot_gnn_learning.py"):
        input_bytes(Path(__file__).resolve().with_name(name))
    for relative in ("scripts/archived_learning_diagnostics.py", "scripts/gnn_parser_probe.py",
                     "scripts/validate_gnn_spec.py",
                     "scripts/gate.py", "tests/aif/test_renderers.py"):
        input_bytes(ROOT / relative)
    for relative in ("api.py", "bench/robustness.py", "bench/learning_study.py", "aif/learning.py"):
        input_bytes(ROOT / "src/gnn_cards" / relative)
    catalog = read_catalog()
    from gnn_cards.aif import build_game_gnn_agent
    from gnn_cards.dashboard.model_inspection import inspect_tensor

    probes, tensor_slices, playable_models = read_model_views()
    kuhn_play = playable_models["kuhn"]
    runtime_parser = kuhn_play["runtime_parser"]
    if runtime_parser is None or any(
        model["runtime_parser"] != runtime_parser
        for model in (*probes.values(), *playable_models.values())
    ):
        raise ValueError("Model figures require one verified runtime parser")
    parser_version = runtime_parser["version"]
    kuhn_tensors = [
        inspect_tensor(kuhn_play["id"], tensor["id"]) for tensor in kuhn_play["tensors"]
    ]
    kuhn_tensor_data = OUTPUT / "kuhn_play_tensors.json"
    kuhn_tensor_data.write_text(json.dumps({
        "model": kuhn_play["id"],
        "profile": kuhn_play["profile"],
        "document": kuhn_play["document"],
        "runtime_parser": runtime_parser,
        "policy_horizon": kuhn_play["policy_len"],
        "tensors": kuhn_tensors,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    kuhn_agent = build_game_gnn_agent("kuhn", seat=0, players=2)
    if kuhn_agent.receipt["document"]["runtime_parser"] != runtime_parser:
        raise ValueError("Kuhn play and inspection must use the same runtime parser")
    opening = opening_decisions(inference_audit, kuhn_agent.renderer)
    king_opening = next(decision for decision in opening if decision.rank == "King")
    write(cover_art(king_opening, benchmark_study),
          "graphical_abstract", "graphical-abstract",
          "A worked Kuhn poker opening traces the acting seat's private king and public history "
          "to its posterior outlook, model forecast, and the legal scores for pass and bet. "
          "The agent selects bet. A separate matched-deal comparison shows the difference in "
          "net chips between GNN and the rule-informed policy against the same stochastic-rule "
          "opponent, with a paired bootstrap interval.")
    write(focal_directions(benchmark_study), "strategy_focal_abstract", "strategy-focal-abstract",
          "A diagram shows matched deals, seat rotation, and fixed peers. The table gives "
          "candidate-minus-deterministic-rule mean payoff in each listed unit. Dots mark "
          "within-configuration Holm decisions. A footer counts all signs by candidate.")
    write(head_to_head_scores(benchmark_study),
          "strategy_matchup_abstract", "strategy-matchup-abstract",
          "Game columns show the first policy's score share against the second on "
          "seat-swapped deals. Dots mark estimates and lines give pointwise deal-block "
          "intervals. A highlighted GNN versus neural RL row varies across games. "
          "Five-card Draw arrows trace an observed cycle among GNN, neural RL, and rules.")
    write(engine_atlas(), "engine_atlas", "engine-atlas",
          "An illustrative Kuhn opening bet. The complete state shows a king, a queen, "
          "and the undealt jack. Separate observations show each seat's card and the public "
          "bet. The responding seat can fold or call. The engine checks the proposed move "
          "and logs the rule hook's events. Replay uses the initial snapshot and complete log.")
    write(inference_atlas(opening),
          "inference_atlas", "inference-atlas",
          "Two columns follow the audited queen and king openings from private rank to "
          "posterior outlook. For pass and bet, each column shows the cue, forecast chip "
          "probabilities, and a score in nats from expected log preference and information "
          "gain. The selected moves are pass with the queen and bet with the king.")
    validation_atlas(blackjack, baccarat, rng)
    model_tensor_atlas(tensor_slices)
    play_transition_atlas(playable_models)
    base_prior_predictive(probes)
    write(gnn_execution_paths(parser_version), "gnn_execution_paths", "gnn-execution-paths",
          "The default path parses shipped GNN bytes with the pinned upstream reader, "
          "then binds the card-game model for NumPy and Model Lab. The conformance gate "
          "compares with a local reference reader and tests both bindings on synthetic "
          "observations. Separate fixed-play and analytical fixtures compare the optional "
          "pymdp backend with NumPy.")
    write(plot_model_inference_audit(inference_audit),
          "model_inference_audit", "model-inference-audit",
          "Stacked bars count initial and later focal decisions by game. A table compares "
          "runtime and reference arithmetic through the maximum prior, posterior, score, "
          "and policy-probability discrepancies at the recorded precision. The reference "
          "uses previous runtime beliefs for propagation and current ones for rescoring.")
    write(plot_belief_trajectories(inference_audit, playable_models),
          "model_belief_trajectories", "model-belief-trajectories",
          "Runtime posterior lines and hollow joint-reference markers show forecast "
          "probabilities for Hanabi, Hearts, Klondike, and UNO. Ticks identify the model "
          "initializer or the preceding move class and cue used to propagate the prior.")
    deck_game_map(catalog)
    game_capabilities(
        catalog, playable_models, inference_audit, (blackjack, baccarat, kuhn, leduc, war),
    )
    poker_rounds(catalog)
    baccarat_tableau(baccarat)
    dealer_oracle(blackjack)
    poker_space(poker)
    duplicate_design()
    poker_oracles(kuhn, leduc)
    war_stops(war)
    for continuation in (False, True):
        suffix = "_continued" if continuation else ""
        label_suffix = "-continued" if continuation else ""
        group = "Hearts through UNO" if continuation else "Baccarat through Hanabi"
        write(paired_payoffs(benchmark_study, continuation=continuation),
              f"study_paired_payoffs{suffix}", f"study-paired-payoffs{label_suffix}",
              f"Panels for {group} show candidate payoff means minus deterministic rules "
              "in each game's units. Confidence intervals resample whole deals with all seat "
              "assignments. The dashed line marks zero.")
    write(compute_cost(policy_cost_study), "study_compute_cost", "study-compute-cost",
          "The upper heatmap prints median above 95th-percentile wall milliseconds for each "
          "policy and configuration. Shading encodes the 95th percentile. Below, squares "
          "count fixed GNN tensor cells and diamonds count fitted neural weights and biases "
          "by game.")
    write(head_to_head(benchmark_study), "study_head_to_head", "study-head-to-head",
          "Separate panels show Elo-scale policy ratings and pointwise intervals from "
          "resampling duplicate deals. A separately labeled percentage axis shows three "
          "direct Five-card Draw intervals against fifty percent even score.")
    for continuation in (False, True):
        suffix = "_continued" if continuation else ""
        label_suffix = "-continued" if continuation else ""
        group = "Hearts through UNO" if continuation else "Baccarat through Hanabi"
        write(focal_robustness(robustness, continuation=continuation),
              f"robustness_focal{suffix}", f"robustness-focal{label_suffix}",
              f"Panels for {group} show candidate payoff differences from deterministic rules "
              "in native units. Shapes and offsets identify peer rosters or solo layouts. "
              "Lines show pointwise intervals.")
    write(seed_robustness(robustness), "robustness_seeds", "robustness-seeds",
          "Two matrices count positive, zero, and negative neural checkpoint contrasts "
          "against deterministic rules and GNN by game, seat count, and peer profile. "
          "The segment widths show each sign's share of checkpoints.")
    write(rating_capacity(robustness), "robustness_ratings", "robustness-ratings",
          "Each panel plots fitted Elo ratings against the count of trainable scalars. "
          "Points are individual fits and vertical lines span their observed ranges. "
          "Points can coincide. Fixed GNN tensor counts appear separately.")
    for continuation in (False, True):
        suffix = "_continued" if continuation else ""
        label_suffix = "-continued" if continuation else ""
        group = "Hearts through UNO" if continuation else "Baccarat through Hanabi"
        write(learning_curves(learning, continuation=continuation),
              f"gnn_learning_curves{suffix}", f"gnn-learning-curves{label_suffix}",
              f"Panels for {group} show held-out payoff differences from fixed GNN at "
              "each training budget. Ribbons give pointwise intervals from resampling "
              "training runs and held-out deals. Each configuration uses its native units.")
    write(learning_variation(archived_learning), "gnn_learning_variation", "gnn-learning-variation",
          "Upper panels show three Hanabi training seeds at the same 32 held-out deals, in team "
          "points compared with the fixed GNN. Dots show individual deals, solid lines the seed "
          "means, and dashed lines zero. The lower bars count exact A-only ties in raw seat "
          "payoff vectors out of 96 seed and deal blocks per game and seat configuration.")
    write(learning_parameters(learning), "gnn_learning_parameters", "gnn-learning-parameters",
          "Aligned bars partition the joint GNN's dense stored cells into fixed, A and B, "
          "and compare independent learned coordinates with the neural weight count.")
    write(tensor_reference(kuhn_tensors, parser_version=parser_version),
          "kuhn_model_reference", "kuhn-model-reference",
          "Every declared Kuhn play array, including two likelihoods, the uncontrolled "
          "outlook transition, all twelve move-and-cue consequence transitions, signed log "
          "preferences, initial priors, and the policy prior before legality filtering. "
          "The accompanying JSON gives the full-precision values and named axes.")
    registry = OUTPUT / "figure_registry.json"
    registry.write_text(json.dumps({"figures": FIGURES}, indent=2) + "\n", encoding="utf-8")
    artifacts = [registry, kuhn_tensor_data, *(OUTPUT / row["filename"] for row in FIGURES)]
    receipt = {
        "schema": "cardference-manuscript-figures-v1",
        "command": "uv run --extra plot python scripts/manuscript/build_figures.py",
        "producer_sha256": sha(Path(__file__).read_bytes()),
        "lock_sha256": sha((ROOT / "uv.lock").read_bytes()),
        "python": sys.version.split()[0],
        "matplotlib": mpl.__version__,
        "numpy": np.__version__,
        "runtime_parser": runtime_parser,
        "inputs": RECORDS,
        "outputs": {path.name: sha(path.read_bytes()) for path in artifacts},
    }
    (OUTPUT / "figure_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
