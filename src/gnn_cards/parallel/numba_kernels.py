"""Optional Numba kernels for the shuffle-heavy throughput tier.

Install with ``uv sync --extra perf``. Without Numba the pure-NumPy path runs and
:func:`kernel_status` reports the tier as unavailable, so callers can record
"not run"/"unmeasured" instead of guessing.

**Randomness stays in L0.** The kernels never generate random numbers: the RNG
service draws the Fisher-Yates index stream with
:func:`gnn_cards.core.rng.bounded_below` under the common-random-numbers
addressing, and the kernel only applies the permutation. That keeps the
unbiased-draw policy and the CRN tree in one place, and it makes the kernel a
pure function that must reproduce
:func:`gnn_cards.core.rng.fisher_yates` exactly for every row of a batch.

The NumPy path and the Numba path share one loop body, so they cannot drift:
:func:`apply_fisher_yates` compiles that body with ``numba.njit`` when the
``perf`` extra is present and runs it as plain Python otherwise.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from gnn_cards.core.rng import bounded_below

__all__ = [
    "NumbaUnavailable",
    "apply_fisher_yates",
    "draw_fisher_yates_indices",
    "kernel_status",
    "numba_available",
    "require_numba",
]

_INSTALL_HINT = "install the throughput tier with: uv sync --extra perf"

_numba_apply: Any | None = None


class NumbaUnavailable(RuntimeError):
    """Raised when the Numba tier is requested but Numba is not installed."""


def numba_available() -> bool:
    """Return whether Numba can be imported here."""
    try:
        importlib.import_module("numba")
    except ImportError:
        return False
    return True


def require_numba() -> Any:
    """Return the imported ``numba`` module or raise :class:`NumbaUnavailable`."""
    try:
        return importlib.import_module("numba")
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise NumbaUnavailable(f"numba is not installed; {_INSTALL_HINT}") from error


def kernel_status() -> dict[str, Any]:
    """Return the tier's availability, for receipts and reports.

    ``available`` is the only field a receipt may turn into a performance claim:
    when it is false the tier is unmeasured, never estimated.
    """
    if numba_available():
        version = require_numba().__version__
        return {"tier": "numba", "available": True, "detail": f"numba {version}"}
    return {"tier": "numba", "available": False, "detail": f"numba not installed; {_INSTALL_HINT}"}


def draw_fisher_yates_indices(
    n_cards: int,
    rows: int,
    rng: np.random.Generator,
) -> npt.NDArray[np.int64]:
    """Draw the Fisher-Yates index stream for ``rows`` shuffles of ``n_cards``.

    Column ``c`` holds the partner index for step ``index = c + 1``, drawn as
    ``bounded_below(rng, index + 1)`` in the same order
    :func:`gnn_cards.core.rng.fisher_yates` consumes it, so a row replays exactly
    one reference shuffle.
    """
    if n_cards < 1:
        raise ValueError("n_cards must be positive")
    if rows < 1:
        raise ValueError("rows must be positive")
    indices = np.empty((rows, max(0, n_cards - 1)), dtype=np.int64)
    for row in range(rows):
        for index in range(n_cards - 1, 0, -1):
            indices[row, index - 1] = bounded_below(rng, index + 1)
    return indices


def _fisher_yates_loop(
    deck: npt.NDArray[np.int64],
    indices: npt.NDArray[np.int64],
    out: npt.NDArray[np.int64],
) -> None:
    """Apply the swap sequence of ``fisher_yates`` to every row, in place.

    This body is the single implementation shared by both tiers, so it stays
    inside the Numba-compilable subset: typed arrays, integer loops, element
    swaps, no allocation.
    """
    n_cards = deck.shape[0]
    for row in range(indices.shape[0]):
        for card in range(n_cards):
            out[row, card] = deck[card]
        # The swaps must be applied in the reference order, from the last
        # position down to the first: the swaps do not commute.
        for index in range(n_cards - 1, 0, -1):
            other = indices[row, index - 1]
            value = out[row, index]
            out[row, index] = out[row, other]
            out[row, other] = value


def apply_fisher_yates(
    deck: Sequence[int],
    indices: npt.NDArray[np.int64],
    *,
    backend: str = "auto",
) -> tuple[npt.NDArray[np.int64], str]:
    """Apply pre-drawn index streams to ``deck`` and return the batch.

    Returns the shuffled rows (``int64``, shape ``(rows, n_cards)``) and the
    backend label actually used, which is what a receipt must record. With
    ``backend="numba"`` the tier is required; ``"auto"`` prefers Numba and falls
    back to the NumPy path.
    """
    if backend not in {"auto", "numba", "numpy"}:
        raise ValueError("backend must be 'auto', 'numba', or 'numpy'")
    cards = np.asarray(deck, dtype=np.int64)
    if cards.ndim != 1 or cards.size < 1:
        raise ValueError("deck must be a non-empty one-dimensional sequence")
    index_array = np.asarray(indices, dtype=np.int64)
    if index_array.ndim != 2:
        raise ValueError("indices must have shape (rows, n_cards - 1)")
    width = max(0, cards.size - 1)
    if index_array.shape[1] != width:
        raise ValueError(f"indices must have {width} columns for a deck of {cards.size} cards")
    if width and (index_array < 0).any():
        raise ValueError("indices must be non-negative")
    if width:
        # Column ``c`` replays step ``index = c + 1``, whose partner is bounded by
        # ``c + 1`` inclusive.
        limits = np.arange(1, width + 1, dtype=np.int64)
        if bool((index_array.max(axis=0) > limits).any()):
            raise ValueError("index stream out of range for its Fisher-Yates step")
    out = np.empty((index_array.shape[0], cards.size), dtype=np.int64)

    global _numba_apply
    if backend == "numpy":
        _fisher_yates_loop(cards, index_array, out)
        return out, "numpy"
    if backend == "numba" or numba_available():
        if _numba_apply is None:  # pragma: no cover - requires the perf extra
            _numba_apply = require_numba().njit(cache=True, nogil=True)(_fisher_yates_loop)
        _numba_apply(cards, index_array, out)  # pragma: no cover - requires the perf extra
        return out, "numba"
    _fisher_yates_loop(cards, index_array, out)
    return out, "numpy"
