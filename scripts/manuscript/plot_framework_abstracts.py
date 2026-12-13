"""Trace a poker information set and an audited GNN decision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from figure_style import (
    BRASS,
    BURGUNDY,
    FELT,
    GRID,
    HEADING_FONT,
    INK,
    LINE,
    MUTED,
    PAPER,
    SAGE,
    STRIPE,
    portrait_plate,
)
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    from gnn_cards.aif.render_numpy import NumPyRenderer

BAR_COLORS = (BURGUNDY, LINE, FELT)


@dataclass(frozen=True)
class OpeningMove:
    name: str
    cue: str
    consequence: NDArray
    preference: float
    information: float

    @property
    def score(self) -> float:
        return self.preference + self.information


@dataclass(frozen=True)
class OpeningDecision:
    rank: str
    card: str
    outlook: NDArray
    moves: tuple[OpeningMove, ...]
    selected: str


def _box(ax: Axes, x: float, y: float, w: float, h: float, *,
         face: str = PAPER, edge: str = LINE, hatch: str | None = None) -> None:
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=.012",
        facecolor=face, edgecolor=edge, linewidth=.9, hatch=hatch,
    ))


def _label(ax: Axes, x: float, y: float, text: str, *, color: str = BURGUNDY,
           size: float = 10.5) -> None:
    ax.text(x, y, text, color=color, fontsize=size, weight="bold", va="center")


def _note(ax: Axes, x: float, y: float, text: str, *, size: float = 11) -> None:
    ax.text(x, y, text, color=MUTED, fontsize=size, va="top", linespacing=1.37)


def _card(ax: Axes, x: float, y: float, w: float, h: float, rank: str = "") -> None:
    _box(ax, x, y, w, h, face=PAPER if rank else FELT, edge=LINE if rank else FELT)
    if rank:
        ax.text(x + .5 * w, y + .5 * h, rank, color=INK, fontsize=23,
                fontfamily="DejaVu Serif", ha="center", va="center")
    else:
        _box(ax, x + .15 * w, y + .12 * h, .70 * w, .76 * h,
             face=FELT, edge=SAGE, hatch="xx")


def _arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                linewidth=1.35, color=FELT))


def engine_atlas() -> Figure:
    fig, ax = portrait_plate(
        "RULE ENGINE  /  KUHN POKER",
        "Each seat sees a different view",
        "An illustrative Kuhn hand after the opening bet.",
    )
    _box(ax, .05, .620, .90, .160, face=STRIPE, edge=GRID)
    _label(ax, .073, .754, "Complete engine state", size=13.2)
    for x, rank, name in ((.090, "K", "Seat 1"), (.221, "Q", "Seat 2"), (.352, "J", "Stock")):
        _card(ax, x, .661, .065, .067, rank)
        ax.text(x + .033, .641, name, color=INK, fontsize=10.8, ha="center", va="center")
    ax.vlines(.493, .639, .750, color=LINE, lw=.9)
    _label(ax, .525, .713, "Public betting state", color=FELT, size=12)
    _note(ax, .525, .684, "Seat 1 bet. Seat 2 is next to act.", size=11.2)

    ax.text(.50, .589, "Project public history and each seat's own card",
            ha="center", va="center", size=11, color=FELT, weight="bold")
    for x, seat, rank, border in (
        (.05, "Seat 1 observation", "K", LINE),
        (.515, "Seat 2 observation", "Q", FELT),
    ):
        _arrow(ax, (x + .217, .570), (x + .217, .545))
        _box(ax, x, .326, .435, .215, edge=border)
        _label(ax, x + .023, .515, seat, color=FELT, size=12.8)
        cards = ((.029, rank, "Own"), (.142, "", "Other"), (.255, "", "Stock"))
        for offset, symbol, label in cards:
            _card(ax, x + offset, .425, .062, .068, symbol)
            ax.text(x + offset + .031, .406, label, fontsize=11.7, color=MUTED,
                    ha="center", va="center")
        _note(ax, x + .023, .387, "Public history · Seat 1 bet", size=10.9)
    _label(ax, .073, .345, "Waiting for Seat 2", size=11, color=MUTED)
    _label(ax, .538, .345, "Legal actions", size=10.8, color=INK)
    for x, label in ((.712, "Fold"), (.819, "Call")):
        _box(ax, x, .333, .086, .024, face=FELT, edge=FELT)
        ax.text(x + .043, .345, label, fontsize=10.5, color=PAPER, weight="bold",
                ha="center", va="center")

    _arrow(ax, (.733, .321), (.733, .297))
    _box(ax, .05, .209, .90, .084, face=STRIPE, edge=GRID)
    for x, title, detail in (
        (.073, "Choose", "Human or agent proposes a move"),
        (.405, "Check", "Engine checks legality"),
        (.682, "Apply and log", "Rule hook emits events"),
    ):
        _label(ax, x, .270, title, color=FELT, size=11.5)
        _note(ax, x, .249, detail, size=9.9)
    _arrow(ax, (.367, .267), (.395, .267))
    _arrow(ax, (.636, .267), (.666, .267))

    _arrow(ax, (.785, .205), (.785, .176))
    _box(ax, .05, .089, .90, .083, edge=BRASS)
    _label(ax, .073, .149, "Replay from the complete log", color=BRASS, size=11.5)
    _note(ax, .073, .127, "Initial snapshot + ordered state changes reconstruct the engine state.",
          size=10.5)
    _note(ax, .05, .056, "Card backs mark identities withheld from that seat.", size=10)
    return fig


def opening_decisions(audit: dict[str, Any], renderer: NumPyRenderer) -> list[OpeningDecision]:
    """Reconstruct the verified opening decisions from the audit for the worked plate."""
    from gnn_cards.aif.decision_models import game_play_profile, profile_codec
    from gnn_cards.api import Observation

    game = next(entry for entry in audit["games"] if entry["model_id"] == "kuhn-play")
    moves = ("pass", "bet")
    _, encode_action = profile_codec("kuhn")
    profile = game_play_profile("kuhn")
    policy_by_control = {
        tuple(policy[0]): index for index, policy in enumerate(renderer.policies)
    }
    prior = renderer.policy_prior()
    decisions = []
    for signal, rank, card in ((1, "Queen", "Q"), (2, "King", "K")):
        case = next(entry for entry in game["cases"] if (
            entry["decision"] == 0 and entry["seat"] == 0 and entry["enabled_actions"] == 2
            and entry["prior_source"] == "initial" and entry["observations"][0] == signal
        ))
        posterior = [np.asarray(factor["runtime"]) for factor in case["factors"]]
        observation = Observation(player=case["seat"], visible={}, private={"card_index": signal})
        controls = [encode_action(observation, move) for move in moves]
        indices = [policy_by_control[control] for control in controls]
        probabilities, _ = renderer.infer_policies(posterior)
        selected = max(indices, key=probabilities.__getitem__)
        selected_move = moves[indices.index(selected)]
        if (prior[indices[0]] != prior[indices[1]] or selected != case["policy_index"]
                or selected_move != case["action"]):
            raise ValueError("The decision comparison must reproduce the recorded legal choice")
        moves_data = []
        for move, index, control in zip(moves, indices, controls, strict=True):
            cue = profile.control_labels[control[-1]].split(" / ", 1)[1]
            forecast = renderer.expected_states(posterior, renderer.policies[index][0])
            consequence = renderer.expected_observations(forecast)[1]
            info_gain, utility = renderer.step_terms(posterior, index)
            moves_data.append(OpeningMove(move, cue, consequence, utility, info_gain))
        decision = OpeningDecision(rank, card, posterior[0], tuple(moves_data), selected_move)
        decisions.append(decision)
    return decisions


def cover_art(opening: OpeningDecision, benchmark: dict[str, Any]) -> Figure:
    """Connect an audited opening to a separate archived policy comparison."""
    matches = [row for row in benchmark["focal"] if row["game"] == "kuhn" and row["players"] == 2]
    if len(matches) != 1:
        raise ValueError("The cover needs one two-seat Kuhn focal comparison")
    comparison = matches[0]
    if (comparison["reference"] != "rule-informed"
            or comparison["opponents"] != ["rule-stochastic"]
            or comparison["outcome_units"] != "net chips"):
        raise ValueError("The cover describes the archived rule-informed Kuhn comparison")
    candidate = next(row for row in comparison["summaries"] if row["policy"] == "gnn")
    contrast = candidate["contrast"]["candidate_minus_reference"]
    if contrast["blocks"] != comparison["blocks"]:
        raise ValueError("Kuhn payoff interval and comparison must use the same deal blocks")
    chosen = next(move for move in opening.moves if move.name == opening.selected)

    fig = plt.figure(figsize=(7.9, 8.8), facecolor=PAPER)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ax.add_patch(Rectangle((0, .756), 1, .244, facecolor=INK, edgecolor="none"))
    ax.hlines(.756, 0, 1, color=BRASS, lw=2)
    _label(ax, .065, .955, "KUHN POKER  /  AUDITED OPENING", size=12, color="#ff8686")
    ax.text(.064, .912, "From private evidence\nto measured play", fontsize=32,
            family=HEADING_FONT, color=PAPER, va="top", linespacing=1.05)
    ax.text(.065, .789, "Belief update, policy ranking and a paired comparison of outcomes",
            va="center", size=12.2, color=PAPER)

    stages = (
        (.711, "What the acting seat sees"),
        (.552, "Belief and forecast from the declared model"),
        (.411, "Legal policy scores in nats"),
        (.246, "Payoff across matched deals"),
    )
    ax.vlines(.080, stages[-1][0], stages[0][0], color=LINE, lw=1)
    for number, (y, title) in enumerate(stages, 1):
        ax.add_patch(Circle((.080, y), .020, facecolor=FELT, edgecolor=PAPER, linewidth=1.1))
        ax.text(.080, y, str(number), ha="center", va="center", size=11.5,
                weight="bold", color=PAPER)
        _label(ax, .125, y, title, size=14.2, color=INK)

    _card(ax, .132, .599, .064, .065, opening.card)
    _card(ax, .207, .599, .064, .065)
    _card(ax, .282, .599, .064, .065)
    _label(ax, .375, .647, f"Private card: {opening.rank.lower()}", size=13, color=INK)
    _label(ax, .375, .621, "Public history: no moves yet", size=11.5, color=MUTED)
    _label(ax, .375, .595, "Opponent card and stock hidden", size=11.5, color=MUTED)

    for x, number, detail in (
        (.133, f"{opening.outlook[2]:.0%}", "Posterior on favorable outlook"),
        (.565, f"{chosen.consequence[2]:.1%}", f"Forecast chip gain after {chosen.name}"),
    ):
        _label(ax, x, .492, number, size=24, color=FELT)
        _label(ax, x, .452, detail, size=11.1, color=MUTED)

    for x, move in zip((.133, .541), opening.moves, strict=True):
        selected = move.name == opening.selected
        _box(ax, x, .312, .369, .059, face=STRIPE if selected else PAPER,
             edge=FELT if selected else LINE)
        color = FELT if selected else INK
        name = f"{move.name.title()} · chosen" if selected else move.name.title()
        _label(ax, x + .014, .341, name, size=12.4, color=color)
        ax.text(x + .352, .341, f"{move.score:+.3f}", ha="right", va="center",
                size=15, weight="bold", color=color)
    _label(ax, .133, .284, "Higher S wins here. All moves share the same preference offset.",
           size=11, color=MUTED)

    _label(ax, .133, .204,
           f"{comparison['blocks']} archived deal blocks · both seats per deal",
           size=11.6, color=MUTED)
    difference = (f"{contrast['estimate']:+.3f}  "
                  f"[{contrast['low']:+.3f}, {contrast['high']:+.3f}]")
    _label(ax, .133, .157, difference.replace("-", "\N{MINUS SIGN}"), size=22, color=INK)
    _label(ax, .133, .111, "GNN minus rule-informed payoff, in net chips per play",
           size=11.4, color=INK)
    uncertainty = f"{contrast['confidence']:.0%} paired bootstrap interval"
    _label(ax, .133, .084, f"{uncertainty} · fixed stochastic-rule opponent", size=10.6,
           color=MUTED)
    ax.hlines(.060, .125, .922, color=LINE, lw=.7)
    _label(ax, .133, .035, "The forecast concerns one decision. The payoff concerns this roster.",
           size=10.5, color=MUTED)
    return fig


def _probability_strip(ax: Axes, x: float, y: float, width: float, probabilities: NDArray) -> None:
    """Draw a proportional bar separately from its directly labeled values."""
    cursor = x
    for value, color in zip(probabilities, BAR_COLORS, strict=True):
        span = width * float(value)
        ax.add_patch(Rectangle((cursor, y), span, .014, facecolor=color, edgecolor=PAPER, lw=.6))
        cursor += span


def inference_atlas(decisions: list[OpeningDecision]) -> Figure:
    """Compare posterior, forecasts, and legal scores for the audited openings."""
    fig, ax = portrait_plate(
        "ACTIVE INFERENCE  /  AUDITED KUHN POKER",
        "Why a queen passes and a king bets",
        "The public history is empty. The acting seat can pass or bet.",
        size=(8.5, 9.1),
    )
    ax.vlines(.5, .091, .784, color=GRID, lw=.9)
    for y, step, label in (
        (.665, "1", "Update the latent outlook"),
        (.521, "2", "Forecast chip changes for each legal move"),
        (.311, "3", "Compare the policy scores"),
    ):
        _box(ax, .05, y - .018, .90, .037, face=STRIPE, edge=GRID)
        _label(ax, .068, y, step, size=13, color=FELT)
        _label(ax, .093, y, label, size=13, color=INK)

    for x, case in zip((.05, .52), decisions, strict=True):
        _card(ax, x, .705, .063, .069, case.card)
        _label(ax, x + .081, .753, case.rank, color=INK, size=18)
        _label(ax, x + .081, .722, "Private card of the acting seat", color=MUTED, size=11.5)

        outlook_columns = (.074, .213, .358)
        for offset, label, value, color in zip(
            outlook_columns, ("Adverse", "Balanced", "Favorable"),
            case.outlook, BAR_COLORS, strict=True,
        ):
            ax.text(x + offset, .620, label, ha="center", va="center", size=11.7, color=MUTED)
            ax.text(x + offset, .587, f"{value:.1%}", ha="center", va="center",
                    size=15, weight="bold", color=MUTED if color == LINE else color)
        _probability_strip(ax, x + .013, .552, .414, case.outlook)

        forecast_columns = (.171, .285, .400)
        for offset, label in zip(forecast_columns, ("Loss", "Little / none", "Gain"), strict=True):
            ax.text(x + offset, .477, label, color=MUTED, size=10.9, ha="center", va="center")
        for y, move in zip((.443, .375), case.moves, strict=True):
            _label(ax, x + .013, y, move.name.title(), color=INK, size=12)
            _note(ax, x + .013, y - .016, move.cue.capitalize(), size=9.6)
            for offset, value, color in zip(
                forecast_columns, move.consequence, BAR_COLORS, strict=True,
            ):
                ax.text(x + offset, y, f"{value:.1%}", color=MUTED if color == LINE else color,
                        ha="center", va="center", size=13.0, weight="bold")
            _probability_strip(ax, x + .145, y - .034, .282, move.consequence)

        headings = ((.013, "Move", "left"), (.174, "Log pref.", "center"),
                    (.285, "Info. gain", "center"), (.419, "Score S", "right"))
        for offset, label, alignment in headings:
            ax.text(x + offset, .269, label, ha=alignment, va="center",
                    size=11.3, weight="bold", color=MUTED)
        for y, move in zip((.229, .179), case.moves, strict=True):
            chosen = move.name == case.selected
            _box(ax, x, y - .019, .430, .038,
                 face="#ffeaea" if chosen else PAPER, edge=FELT if chosen else GRID)
            values = (move.name.title(), f"{move.preference:+.3f}",
                      f"{move.information:.3f}", f"{move.score:+.3f}")
            for (offset, _, alignment), value in zip(headings, values, strict=True):
                ax.text(x + offset, y, value, ha=alignment, va="center",
                        size=11.8, weight="bold", color=FELT if chosen else INK)
        _label(ax, x + .013, .126, f"Selected: {case.selected}", size=13.7, color=FELT)

    ax.hlines(.092, .05, .95, color=LINE, lw=.8)
    _note(ax, .05, .073,
          "S = expected log preference + state information gain (nats).",
          size=11.2)
    _note(ax, .05, .043,
          "With equal legal-policy priors, the higher score selects the move in these cases.",
          size=11.2)
    return fig
