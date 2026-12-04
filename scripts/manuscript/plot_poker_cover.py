"""Print every array of the shipped Kuhn play model for the supplement."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from figure_style import (
    BLUSH,
    BRASS,
    BURGUNDY,
    FELT,
    GRID,
    INK,
    LINE,
    MUTED,
    PAPER,
    SAGE,
    contrast_text,
)
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

PROBABILITY = LinearSegmentedColormap.from_list("kuhn_probability", [PAPER, SAGE, FELT])
PREFERENCE = LinearSegmentedColormap.from_list("kuhn_preference", [BLUSH, PAPER, SAGE])
MOVES = ("pass", "bet", "fold", "call")
CUES = ("adverse", "neutral", "favorable")
OUTLOOK = ("A", "B", "F")
CONSEQUENCE = ("L", "0", "W")
RANK = ("J", "Q", "K")


def _text(
    ax: Axes, x: float, y: float, value: str, *, size: float = 11,
    color: str = INK, align: str = "left", bold: bool = False,
) -> None:
    ax.text(x, y, value, va="center", ha=align, color=color, fontsize=size,
            fontweight="bold" if bold else "normal")


def _rule(ax: Axes, y: float) -> None:
    ax.hlines(y, .046, .954, color=LINE, lw=.8)
    ax.hlines(y, .046, .119, color=BRASS, lw=2.1)


def _heat(
    ax: Axes, x: float, top: float, w: float, h: float, values: NDArray,
    *, precision: int = 3, preference: bool = False,
) -> None:
    """Draw the supplied grid in outcome-by-condition order, including zero cells."""
    palette = PREFERENCE if preference else PROBABILITY
    cell_w, cell_h = w / values.shape[1], h / values.shape[0]
    for (row, col), value in np.ndenumerate(values):
        left, bottom = x + col * cell_w, top - (row + 1) * cell_h
        level = (value + 2) / 4 if preference else value
        rgba = palette(float(level))
        ax.add_patch(Rectangle((left, bottom), cell_w, cell_h, facecolor=rgba,
                               edgecolor=GRID, linewidth=.6))
        label = f"{value:+g}" if preference and value > 0 else (
            f"{value:g}" if preference else f"{value:.{precision}f}"
        )
        _text(ax, left + cell_w / 2, bottom + cell_h / 2, label,
              align="center", size=12.6, color=contrast_text(rgba[:3]))


def _columns(ax: Axes, x: float, y: float, w: float, labels: tuple[str, ...]) -> None:
    for i, label in enumerate(labels):
        _text(ax, x + (i + .5) * w / len(labels), y, label,
              align="center", size=10.5, color=MUTED, bold=True)


def tensor_reference(tensors: list[dict[str, Any]], *, parser_version: str) -> Figure:
    """Render all nine model arrays, with B_f1 expanded by the twelve controls."""
    values = {tensor["id"]: np.asarray(tensor["values"]) for tensor in tensors}
    axes = {
        tensor["id"]: tuple(tuple(axis["labels"]) for axis in tensor["axes"])
        for tensor in tensors
    }
    ranks = ("Jack", "Queen", "King")
    outlook = ("adverse", "balanced", "favorable")
    outcomes = ("Loses chips", "Small or no change", "Gains chips")
    controls = tuple(f"{move} / {cue} cue" for move in MOVES for cue in CUES)
    plate_axes = {
        "A_m0": (ranks, outlook), "A_m1": (outcomes, outcomes),
        "B_f0": (outlook, outlook, ("no control",)), "B_f1": (outcomes, outlook, controls),
        "C_m0": (ranks,), "C_m1": (outcomes,), "D_f0": (outlook,), "D_f1": (outcomes,),
        "E": (tuple(f"u_c1={label}" for label in controls),),
    }
    if axes != plate_axes:
        raise ValueError("The Kuhn plate must preserve every declared tensor axis")
    shapes = {key: tuple(map(len, labels)) for key, labels in plate_axes.items()}
    if {key: value.shape for key, value in values.items()} != shapes:
        raise ValueError("The Kuhn plate must display each complete tensor")

    fig = plt.figure(figsize=(8.35, 9.7), facecolor=PAPER)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    _rule(ax, .976)
    _text(ax, .046, .955, "EXECUTABLE GNN  /  KUHN-PLAY", size=10, color=BURGUNDY, bold=True)
    _text(ax, .954, .955, f"Upstream GNN {parser_version} · NumPy",
          size=10, color=FELT, align="right", bold=True)
    ax.text(.043, .922, "Complete Kuhn play model tensors", va="center",
            fontfamily="DejaVu Serif", fontsize=26, color=INK)
    for x, symbols, action in (
        (.046, "A, D", "Infer outlook from rank"),
        (.356, "A, B", "Forecast observations"),
        (.666, "C, E", "Rank legal moves"),
    ):
        ax.add_patch(Rectangle((x, .856), .288, .044, facecolor=GRID, edgecolor="none"))
        _text(ax, x + .010, .878, symbols, size=11.2, color=BURGUNDY, bold=True)
        _text(ax, x + .066, .878, action, size=9.8, bold=True)
    for x in (.345, .655):
        _text(ax, x, .878, "→", size=11, color=FELT, align="center")

    top = .783
    width, height = .260, .087
    for i, (name, heading, col_labels, row_labels, matrix) in enumerate((
        ("A₀", "Rank likelihood", OUTLOOK, RANK, values["A_m0"]),
        ("A₁", "Consequence likelihood", CONSEQUENCE, CONSEQUENCE, values["A_m1"]),
        ("B₀", "Outlook transition", OUTLOOK, OUTLOOK, values["B_f0"][:, :, 0]),
    )):
        x = .077 + i * .307
        _text(ax, x - .031, .840, name, size=14, color=BURGUNDY, bold=True)
        _text(ax, x + .019, .840, heading, size=11.1, bold=True)
        _columns(ax, x, .798, width, col_labels)
        _heat(ax, x, top, width, height, matrix)
        for row, label in enumerate(row_labels):
            _text(ax, x - .012, top - (row + .5) * height / 3, label,
                  align="right", size=10.5, color=MUTED, bold=True)
    _text(ax, .046, .675,
          "Read down a column for the possible observations (A) or next outlooks (B₀).",
          size=10.3, color=MUTED)
    _text(ax, .046, .657,
          "Columns give the conditioning state. The outlook transition B₀ has no move input.",
          size=9.6, color=MUTED)

    _rule(ax, .645)
    _text(ax, .046, .620, "B₁", size=14, color=BURGUNDY, bold=True)
    _text(ax, .099, .620, "Consequence transition by move and encoded cue", size=13, bold=True)
    _text(ax, .046, .596, "Rows  L loses · 0 small or no change · W gains", size=10.6)
    _text(ax, .535, .596, "Columns  A adverse · B balanced · F favorable", size=10.6)
    grid_w, grid_h = .253, .066
    for cue, label in enumerate(CUES):
        x = .163 + cue * .269
        _text(ax, x + grid_w / 2, .570, f"{label.title()} cue",
              align="center", size=11.1, bold=True)
        _columns(ax, x, .548, grid_w, OUTLOOK)
    for move, label in enumerate(MOVES):
        grid_top = .535 - move * .072
        _text(ax, .046, grid_top - grid_h / 2, label.title(), size=11, bold=True)
        for i, result in enumerate(CONSEQUENCE):
            _text(ax, .152, grid_top - (i + .5) * grid_h / 3, result,
                  size=9.5, color=MUTED, align="right", bold=True)
        for cue in range(len(CUES)):
            _heat(ax, .163 + cue * .269, grid_top, grid_w, grid_h,
                  values["B_f1"][:, :, move * len(CUES) + cue])

    _rule(ax, .232)
    for i, (name, heading, labels, key) in enumerate((
        ("C₀", "Rank log preferences", RANK, "C_m0"),
        ("D₀", "Initial outlook", OUTLOOK, "D_f0"),
        ("C₁", "Outcome log preferences", CONSEQUENCE, "C_m1"),
        ("D₁", "Initial consequence", CONSEQUENCE, "D_f1"),
    )):
        row, col = divmod(i, 2)
        x, y = .046 + col * .284, .203 - row * .080
        _text(ax, x, y, name, size=13, color=BURGUNDY, bold=True)
        _text(ax, x + .049, y, heading, size=9.2, bold=True)
        _columns(ax, x, y - .021, .258, labels)
        _heat(ax, x, y - .032, .258, .024, values[key][None, :], preference=key.startswith("C"))

    _text(ax, .632, .203, "E", size=13, color=BURGUNDY, bold=True)
    _text(ax, .672, .203, "Policy prior before filtering", size=9.3, bold=True)
    _columns(ax, .732, .182, .222, ("Adv.", "Neut.", "Fav."))
    _heat(ax, .732, .169, .222, .102, values["E"].reshape(4, 3), precision=3)
    for move, label in enumerate(MOVES):
        _text(ax, .632, .169 - (move + .5) * .102 / 4, label.title(), size=10.2, color=MUTED)

    _rule(ax, .047)
    _text(ax, .046, .029, "Probability tables are rounded. C shows signed log preferences.",
          size=9.9, color=MUTED)
    _text(ax, .954, .029, "Full-precision values in the figure data", size=9.9,
          color=MUTED, align="right")
    return fig
