"""Shared print palette and matplotlib settings for the manuscript figures."""

from contextlib import AbstractContextManager
from typing import Final

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

PAPER = "#ffffff"
INK = "#101010"
GRAPHITE = "#383838"
MUTED = "#505050"
NEUTRAL = "#929292"
LINE = "#bdbdbd"
GRID = "#e5e5e5"
STRIPE = "#f5f5f5"
# Preserve the plot builders' shared role names across editions. The current
# print scheme uses red for the focal series and neutral inks for contrasts.
FELT = "#aa1313"
BURGUNDY = "#151515"
BRASS = "#606060"
SAGE = "#fbadad"
BLUSH = "#b3b3b3"
SAND = "#dedede"
HEADING_FONT = "DejaVu Serif"
DATA_LABEL_SIZE = 11.6
FIRST_RESULT_GAMES: Final = frozenset({"baccarat", "blackjack", "draw5", "hanabi"})

# Every rcParam the figure bytes depend on beyond matplotlib's built-in defaults.
# figure_rc() applies these on top of those defaults, never on top of a host
# matplotlibrc. text.hinting is pinned because it changes the rasterized glyphs:
# with matplotlib 3.11.2, "default" (its built-in value) reproduces the committed
# figures and "no_hinting" or "force_autohint" does not.
FIGURE_RC: dict[str, object] = {
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "text.color": INK,
    "text.hinting": "default",
    "axes.labelcolor": INK,
    "axes.facecolor": PAPER,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": LINE,
    "axes.titleweight": "bold",
    "axes.formatter.use_mathtext": True,
    "grid.color": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
}


def figure_rc() -> AbstractContextManager[None]:
    """Draw with matplotlib's built-in defaults plus ``FIGURE_RC``.

    No matplotlibrc on the host (``MATPLOTLIBRC``, the user config directory)
    and no rcParams set by the caller reach the figures inside this context.
    """
    return mpl.style.context(["default", FIGURE_RC])


def contrast_text(rgb: tuple[float, float, float]) -> str:
    """Choose black or white for labels on a continuous color scale."""
    red, green, blue = (
        value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4
        for value in rgb
    )
    luminance = .2126 * red + .7152 * green + .0722 * blue
    return PAPER if luminance < .179 else "#000000"


def publication_heading(fig: Figure, title: str, subtitle: str) -> None:
    """Use the same title hierarchy on the results plates."""
    fig.text(.052, .963, title, color=INK, family=HEADING_FONT, fontsize=24, va="top")
    fig.text(.054, .963 - .49 / fig.get_figheight(), subtitle,
             color=MUTED, fontsize=12, va="top")


def portrait_plate(
    kicker: str, title: str, description: str, *, size: tuple[float, float] = (8.2, 9.3),
) -> tuple[Figure, Axes]:
    """Lay out a white, portrait-oriented front-matter figure."""
    fig = plt.figure(figsize=size, facecolor=PAPER)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    ax.hlines(.959, .05, .95, color=LINE, lw=.75)
    ax.hlines(.959, .05, .15, color=BRASS, lw=2.3)
    ax.text(.05, .927, kicker, color=BURGUNDY, size=10.5, weight="bold", va="center")
    ax.text(.05, .868, title, color=INK, size=27, family=HEADING_FONT, va="center")
    ax.text(.05, .817, description, color=MUTED, size=11.8, va="center")
    return fig, ax
