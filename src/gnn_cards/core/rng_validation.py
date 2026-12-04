"""Statistical validation of the shuffle and the RNG across all committed decks.

Handoff §11.7 and §11.10 describe shuffle and RNG checks on ``french52``. This
module generalises them to every committed deck and turns the result into a
citable record, ``validation/golden/rng_validation.json``.

What is tested
--------------
For each deck, ``samples`` uniform Fisher-Yates shuffles are drawn from one
key-addressed stream and the counts ``O[type, position]`` are compared with the
uniform expectation ``E = samples * m_t / n`` (``m_t`` copies of type ``t``,
``n = sum(m_t)`` positions).

The tested statistic is the worst position,

    X2_p = sum over types of (O[p, t] - E[t])**2 / E[t],   M = max over p of X2_p,

and its reference is exact in the limit for every deck, including the multi-copy
ones: at one fixed position the card is a single draw from ``Multinomial(1,
m / n)``, so across independent shuffles the counts at that position are
``Multinomial(samples, m / n)`` and ``X2_p`` has the ``chi-square(n_types - 1)``
law. Copy counts enter through ``m / n``; they do not change the degrees of
freedom. The threshold is the Wilson-Hilferty chi-square quantile at
``df = n_types - 1`` and ``z = 5.0``, which Sidak-covers up to 108 positions at
the single-test convention ``z = 4.0`` (108 * 2.9e-7 = 3.1e-5); the same
approximation is used by ``tests/core/test_rng.py`` and
``tests/core/test_shuffle_golden.py``.

Why not the summed statistic
----------------------------
Summing the positions, ``A = sum over p of X2_p``, has the exact null mean

    E[A] = sum over types with m_t > 0 of (n - m_t)**2 / (n - 1),

which is ``n * (n_types - 1)`` when every type is a single copy and strictly
smaller for repeated copies (within one shuffle a type's ``m_t`` copies occupy a
uniform ``m_t``-subset of the position, so each cell carries the finite
population correction ``(n - m_t) / (n - 1)``). Its *tail* is nevertheless
heavier than chi-square at that df, because the positions of one shuffle are
dependent; the null calibration measures the effect (``aggregate_max_ratio``
runs close to 1, while the tested worst-position statistic stays far below its
threshold). ``A`` is therefore recorded as a diagnostic and ``M`` is tested.

The record carries a null calibration - independent trials at the recorded seed
root - so the threshold is checked rather than assumed, and a sensitivity check
that a deliberately broken shuffle blows past it.

What is not claimed
-------------------
Position marginals are necessary but not sufficient for permutation uniformity:
they cannot see structure that leaves every marginal intact (for example a
shuffle that only ever swaps pairs). The exact permutation-level checks for
small decks are in ``tests/core/test_rng.py`` (5 cards, 24,000 samples, all
120 permutations) and the single-card 52-position marginals in
``tests/core/test_shuffle_golden.py``.

CRN properties
--------------
The record also carries the three stream properties the rest of the suite
assumes: identical keys give byte-identical streams, distinct keys decorrelate,
and one deal's deck stream does not depend on how many seat streams were drawn
or in what order - the seat-independence property the engine and bench lanes
rely on when they rotate seats across duplicate deals.

Layering
--------
The record is written into ``validation/golden/`` so every committed golden
record has one home, but this module imports nothing from
``gnn_cards.validation``; the path is computed from ``__file__``. Rebuild with

    PYTHONPATH=src .venv/bin/python -m gnn_cards.core.rng_validation \\
        --seed 20261102 --samples 600 --null-trials 12
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.rng import CRNRegistry, SeedTree, fisher_yates
from gnn_cards.validation.golden import parse_record_args, write_record

__all__ = [
    "DECK_NAMES",
    "DEFAULT_NULL_TRIALS",
    "DEFAULT_SAMPLES",
    "DEFAULT_SEED",
    "GOLDEN_PATH",
    "MAX_RECORDED_RATIO",
    "RECORD_NAME",
    "SLOW_NULL_TRIALS",
    "SLOW_SAMPLES",
    "Z_ALPHA",
    "Z_MULTIPLE",
    "aggregate_chi_square",
    "aggregate_null_mean",
    "build_record",
    "chi_square_critical",
    "crn_properties",
    "deck_result",
    "derived_seed",
    "digest",
    "main",
    "null_calibration",
    "position_counts",
    "position_statistics",
    "read_record",
]

#: Shuffle signature shared by ``fisher_yates`` and the sensitivity checks.
Shuffle = Callable[[Sequence[int], np.random.Generator], Sequence[int]]

RECORD_NAME: Final[str] = "rng-validation"
SPEC: Final[str] = (
    "handoff §11.7 and §11.10 (shuffle uniformity and RNG sanity, "
    "generalised from french52 to all nine committed decks)"
)
GOLDEN_PATH: Final[Path] = (
    Path(__file__).resolve().parents[1] / "validation" / "golden" / "rng_validation.json"
)

#: Every committed deck, in the order used by ``tests/core/test_deck_pins.py``.
DECK_NAMES: Final[tuple[str, ...]] = (
    "french52",
    "joker54",
    "piquet32",
    "euchre24",
    "tarot78",
    "uno108",
    "hanabi50",
    "kuhn3",
    "leduc6",
)

DEFAULT_SEED: Final[int] = 20261102
#: Small enough for the default suite (nine decks plus calibration in seconds);
#: ``SLOW_SAMPLES`` is the profile to run when a tighter test is wanted.
DEFAULT_SAMPLES: Final[int] = 600
DEFAULT_NULL_TRIALS: Final[int] = 12
SLOW_SAMPLES: Final[int] = 6_000
SLOW_NULL_TRIALS: Final[int] = 6

#: Two-sided normal quantile for alpha=0.001 with a Bonferroni allowance for the
#: tests in the suite; the Wilson-Hilferty approximation below is conservative at
#: small degrees of freedom, which keeps the checks from flaking.
Z_ALPHA: Final[float] = 4.0
#: The tested statistic takes the worst of up to 108 positions, so the
#: single-test quantile is Sidak-corrected: 108 * P(Z > 5) = 3.1e-5, the same
#: level as the single-test z = 4.0 convention.
Z_MULTIPLE: Final[float] = 5.0

#: Headroom every recorded measurement must keep below its threshold. Uniform
#: shuffles land far under it (the calibration trials measure how far); the bound
#: is a drift tripwire, not a second test.
MAX_RECORDED_RATIO: Final[float] = 0.85

_CHI_SQUARE_TERM: Final[float] = 2.0 / 9.0
_DIGEST_PREFIX: Final[str] = "sha256:"
_CRN_KEY_PAIRS: Final[int] = 200
_CRN_STREAM_BYTES: Final[int] = 32
_CRN_SEATS: Final[tuple[int, ...]] = (0, 1, 2, 3, 4, 5)


def chi_square_critical(df: float, z: float = Z_ALPHA) -> float:
    """Return the Wilson-Hilferty approximation of a chi-square quantile.

    The same approximation is used by ``tests/core/test_rng.py`` and
    ``tests/core/test_shuffle_golden.py``; the record and the tests must agree on
    one threshold convention, so the definition lives here and those modules keep
    their private copies only to avoid churning landed tests.

    Raises:
        ValueError: if ``df`` is not positive or ``z`` is not positive.
    """
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    if z <= 0:
        raise ValueError("z must be positive")
    return df * (1.0 - _CHI_SQUARE_TERM / df + z * math.sqrt(_CHI_SQUARE_TERM / df)) ** 3


def aggregate_null_mean(deck: DeckSpec) -> float:
    """Return the exact null mean of the summed (diagnostic) statistic.

    ``sum over types of (n - m_t)**2 / (n - 1)`` for ``m_t > 0``: the
    finite-population correction a repeated card type carries because its copies
    share the positions of one shuffle. Equals ``n * (n_types - 1)`` when every
    type is a single copy. The tail of the summed statistic is heavier than
    chi-square at this df, which is why the worst-position statistic is the one
    compared against a threshold.
    """
    cards = int(deck.n_instances)
    if cards < 2:
        return 0.0
    copies = np.asarray(deck.multiplicity, dtype=np.int64)
    present = copies[copies > 0].astype(np.float64)
    return float((((cards - present) ** 2) / (cards - 1)).sum())


def derived_seed(root_seed: int, *key: int | str) -> int:
    """Return the key-addressed seed derived from ``root_seed`` and ``key``.

    Uses the same blake2s derivation as :class:`~gnn_cards.core.rng.SeedTree`, so
    every measurement in the record addresses its own stream and no two
    measurements share one.
    """
    return SeedTree(root_seed).child(*key).root_seed


def position_counts(
    deck: DeckSpec,
    *,
    samples: int,
    seed: int,
    shuffle: Shuffle = fisher_yates,
) -> npt.NDArray[np.int64]:
    """Count card types per position over ``samples`` shuffles of one deck.

    Returns an ``(n_types, n_instances)`` integer array: ``counts[t, p]`` is the
    number of shuffles in which position ``p`` held a card of type ``t``. Types
    are resolved through :meth:`DeckSpec.type_of` per instance id, so the
    copy-major ids and the ``repeat`` multipliers are the deck's, not a
    re-derivation. With mixed multiplicities the ids are not contiguous (uno108
    draws 108 cards with ids up to 215), so the mapping is built through
    ``type_of`` rather than assumed to be positional.

    Raises:
        ValueError: if ``samples`` is not positive or a shuffle returns a card
            that is not in the deck.
    """
    if samples <= 0:
        raise ValueError("samples must be positive")
    instances = [int(instance) for instance in deck.instances()]
    types_by_instance = np.full(deck.n_instance_ids, -1, dtype=np.int64)
    for instance in instances:
        types_by_instance[instance] = deck.type_of(instance)
    positions = np.arange(len(instances), dtype=np.int64)
    rng = np.random.default_rng(seed)
    counts = np.zeros((int(deck.n_types), int(deck.n_instances)), dtype=np.int64)
    for _ in range(samples):
        order = np.asarray(shuffle(instances, rng), dtype=np.int64)
        types_at_positions = types_by_instance[order]
        if np.any(types_at_positions < 0):
            raise ValueError("shuffle returned a card that is not in the deck")
        counts[types_at_positions, positions] += 1
    return counts


def _expected_cells(deck: DeckSpec, samples: int) -> npt.NDArray[np.float64]:
    """Return the ``(n_types, n_instances)`` table of expected counts."""
    copies = np.asarray(deck.multiplicity, dtype=np.float64)[:, None]
    expected = copies * (float(samples) / float(deck.n_instances))
    return np.broadcast_to(expected, (int(deck.n_types), int(deck.n_instances)))


def position_statistics(
    counts: npt.NDArray[np.int64],
    deck: DeckSpec,
    *,
    samples: int,
) -> npt.NDArray[np.float64]:
    """Return one Pearson statistic per position (the tested quantities).

    Every entry has the ``chi-square(n_types - 1)`` reference law, whatever the
    deck's copy counts are. A type with no copies contributes nothing; the
    caller's counts are otherwise taken as given, so a deliberately broken
    shuffle is measured rather than corrected.

    Raises:
        ValueError: if ``counts`` does not have the deck's shape or places no
            card of a type the deck declares.
    """
    expected_shape = (int(deck.n_types), int(deck.n_instances))
    if counts.shape != expected_shape:
        raise ValueError(f"counts must have shape {expected_shape}, got {counts.shape}")
    expected = _expected_cells(deck, samples)
    totals = counts.sum(axis=0)
    if not np.array_equal(totals, np.full(int(deck.n_instances), samples)):
        raise ValueError("every position must hold exactly one card per shuffle")
    cells = expected > 0.0
    observed = counts.astype(np.float64)[cells]
    reference = expected[cells]
    per_cell = (observed - reference) ** 2 / reference
    return per_cell.reshape(int(deck.n_types), int(deck.n_instances)).sum(axis=0)


def aggregate_chi_square(
    counts: npt.NDArray[np.int64],
    deck: DeckSpec,
    *,
    samples: int,
) -> float:
    """Return the summed Pearson statistic over all (type, position) cells.

    This is the diagnostic statistic: its exact null mean is
    :func:`aggregate_null_mean`, but its tail is heavier than chi-square at that
    df because the positions of one shuffle are dependent.
    """
    return float(position_statistics(counts, deck, samples=samples).sum())


def deck_result(
    deck: DeckSpec,
    *,
    samples: int,
    seed: int,
    shuffle: Shuffle = fisher_yates,
    z: float = Z_MULTIPLE,
) -> dict[str, Any]:
    """Return one deck's entry in the record: measurement, reference, verdict."""
    counts = position_counts(deck, samples=samples, seed=seed, shuffle=shuffle)
    statistics = position_statistics(counts, deck, samples=samples)
    worst = int(np.argmax(statistics))
    statistic = float(statistics[worst])
    threshold = chi_square_critical(deck.n_types - 1, z)
    aggregate = float(statistics.sum())
    return {
        "n_types": int(deck.n_types),
        "n_instances": int(deck.n_instances),
        "max_copies": deck.max_copies,
        "samples": int(samples),
        "seed": int(seed),
        "statistic": round(statistic, 6),
        "position": worst,
        "threshold": round(threshold, 6),
        "ratio": round(statistic / threshold, 6),
        "passed": bool(statistic < threshold),
        "aggregate": round(aggregate, 6),
        "aggregate_null_mean": round(aggregate_null_mean(deck), 6),
        "aggregate_critical": round(chi_square_critical(aggregate_null_mean(deck)), 6),
        "counts_are_a_multiset": bool(
            np.array_equal(
                counts.sum(axis=1), np.asarray(deck.multiplicity, dtype=np.int64) * samples
            )
        ),
    }


def null_calibration(
    decks: Iterable[DeckSpec],
    *,
    samples: int,
    trials: int,
    seed: int,
    shuffle: Shuffle = fisher_yates,
    z: float = Z_MULTIPLE,
) -> dict[str, Any]:
    """Measure the statistic on ``trials`` independent uniform samples per deck.

    The threshold in the record is analytic; this section is the evidence that it
    sits where it claims to. Each trial addresses its own derived seed, so the
    calibration cannot reuse the measurement it calibrates. The summed statistic
    is collected alongside as the diagnostic that justifies testing the
    worst-position one instead.

    Raises:
        ValueError: if ``trials`` is not positive.
    """
    if trials <= 0:
        raise ValueError("trials must be positive")
    per_deck: dict[str, Any] = {}
    exceedances = 0
    worst_ratio = 0.0
    worst_statistic = 0.0
    for deck in decks:
        threshold = chi_square_critical(deck.n_types - 1, z)
        aggregate_critical = chi_square_critical(aggregate_null_mean(deck))
        statistics: list[float] = []
        aggregates: list[float] = []
        for trial in range(trials):
            counts = position_counts(
                deck,
                samples=samples,
                seed=derived_seed(seed, "null", deck.name, trial),
                shuffle=shuffle,
            )
            per_position = position_statistics(counts, deck, samples=samples)
            statistics.append(float(per_position.max()))
            aggregates.append(float(per_position.sum()))
        above = sum(1 for statistic in statistics if statistic >= threshold)
        exceedances += above
        worst = max(statistics)
        worst_ratio = max(worst_ratio, worst / threshold)
        worst_statistic = max(worst_statistic, worst)
        per_deck[deck.name] = {
            "trials": int(trials),
            "max_statistic": round(worst, 6),
            "mean_statistic": round(float(np.mean(statistics)), 6),
            "threshold": round(threshold, 6),
            "max_ratio": round(worst / threshold, 6),
            "exceedances": int(above),
            "aggregate_mean": round(float(np.mean(aggregates)), 6),
            "aggregate_null_mean": round(aggregate_null_mean(deck), 6),
            "aggregate_critical": round(aggregate_critical, 6),
            "aggregate_max_ratio": round(max(aggregates) / aggregate_critical, 6),
        }
    return {
        "trials": int(trials),
        "samples_per_trial": int(samples),
        "seed": int(seed),
        "exceedances": int(exceedances),
        "max_ratio": round(worst_ratio, 6),
        "max_statistic": round(worst_statistic, 6),
        "per_deck": per_deck,
    }


def _bit_difference(left: bytes, right: bytes) -> int:
    """Return the number of differing bits between two equal-length streams."""
    differing = bytes(a ^ b for a, b in zip(left, right, strict=True))
    return int(np.unpackbits(np.frombuffer(differing, dtype=np.uint8)).sum())


def _deck_stream(registry: CRNRegistry, deal_id: int) -> bytes:
    """Return one deal's deck-order stream as bytes."""
    return bytes(registry.deck(deal_id).bytes(_CRN_STREAM_BYTES))


def _seat_stream(registry: CRNRegistry, deal_id: int, seat: int) -> bytes:
    """Return one seat's decision stream as bytes."""
    return bytes(registry.agent(deal_id, seat).bytes(_CRN_STREAM_BYTES))


def crn_properties(
    *,
    root_seed: int,
    deck_name: str = "french52",
    deal_id: int = 0,
    pairs: int = _CRN_KEY_PAIRS,
) -> dict[str, Any]:
    """Return the three stream properties the suite assumes, as measured facts.

    - identical keys: the same key yields byte-identical streams;
    - distinct keys: distinct keys yield distinct streams that decorrelate (the
      mean bit difference stays near half the stream, within ``Z_ALPHA``);
    - seat independence: one deal's deck stream - and therefore the shuffled
      order a comparison deals from - is the same no matter which seat streams
      were drawn before it, how many, or in what order.
    """
    tree = SeedTree(root_seed)
    registry = CRNRegistry(tree)
    repeated = _deck_stream(registry, deal_id)
    identical = {
        "stream_bytes": _CRN_STREAM_BYTES,
        "digest": digest_bytes(repeated),
        "reproducible": repeated
        == _deck_stream(CRNRegistry(SeedTree(root_seed)), deal_id),
    }

    streams = [_deck_stream(registry, index) for index in range(pairs)]
    reference = streams[0]
    differences = np.array(
        [_bit_difference(reference, stream) for stream in streams[1:]], dtype=np.float64
    )
    half = float(_CRN_STREAM_BYTES * 8 // 2)
    sigma = math.sqrt(half * 0.5) / math.sqrt(max(len(differences), 1))
    distinct = {
        "keys": int(pairs),
        "distinct_streams": len(set(streams)),
        "mean_bit_difference": round(float(differences.mean()), 6),
        "expected_bit_difference": half,
        "tolerance": round(Z_ALPHA * sigma, 6),
        "within_tolerance": bool(abs(float(differences.mean()) - half) <= Z_ALPHA * sigma),
    }

    deck = load_deck(deck_name)
    orders: dict[str, str] = {}
    for seats in ((), (0,), (1,), (0, 1), (1, 0), (5, 0, 3), _CRN_SEATS):
        seating = CRNRegistry(tree)
        for seat in seats:
            _seat_stream(seating, deal_id, seat)
        order = fisher_yates(
            [int(instance) for instance in deck.instances()], seating.deck(deal_id)
        )
        orders["|".join(str(seat) for seat in seats) or "none"] = digest_bytes(
            repr(order).encode("utf-8")
        )
    seat_streams = [digest_bytes(_seat_stream(registry, deal_id, seat)) for seat in _CRN_SEATS]
    seat_independence = {
        "deal_id": int(deal_id),
        "deck": deck_name,
        "orders": orders,
        "distinct_orders": len(set(orders.values())),
        "independent_of_call_order": len(set(orders.values())) == 1,
        "seat_streams_distinct": len(set(seat_streams)) == len(seat_streams),
    }
    return {
        "identical_keys": identical,
        "distinct_keys": distinct,
        "seat_independence": seat_independence,
    }


def digest_bytes(payload: bytes) -> str:
    """Return the prefixed SHA-256 digest of some bytes."""
    return _DIGEST_PREFIX + hashlib.sha256(payload).hexdigest()


def digest(record: dict[str, Any]) -> str:
    """Return the record digest over its canonical JSON, excluding the digest."""
    body = {key: value for key, value in record.items() if key != "digest"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return digest_bytes(canonical)


def _acceptance(record: dict[str, Any]) -> dict[str, Any]:
    """Return the acceptance rules of a built record with their outcome."""
    decks = record["decks"]
    calibration = record["null_calibration"]
    crn = record["crn"]
    worst = max(decks.values(), key=lambda entry: entry["ratio"])
    return {
        "acceptance": [
            {
                "rule": (
                    f"every deck's worst-position statistic < its threshold, "
                    f"ratio <= {MAX_RECORDED_RATIO}"
                ),
                "observed": (
                    f"worst {worst['ratio']} "
                    f"({worst['statistic']} of {worst['threshold']})"
                ),
                "passed": all(entry["passed"] for entry in decks.values())
                and worst["ratio"] <= MAX_RECORDED_RATIO,
            },
            {
                "rule": "every deck's counts are a multiset of its declared multiplicity",
                "observed": all(entry["counts_are_a_multiset"] for entry in decks.values()),
                "passed": all(entry["counts_are_a_multiset"] for entry in decks.values()),
            },
            {
                "rule": "null calibration has no exceedance of the threshold",
                "observed": (
                    f"{calibration['exceedances']} of "
                    f"{calibration['trials']} trials per deck"
                ),
                "passed": calibration["exceedances"] == 0,
            },
            {
                "rule": "identical keys are byte-identical",
                "observed": crn["identical_keys"]["reproducible"],
                "passed": bool(crn["identical_keys"]["reproducible"]),
            },
            {
                "rule": "distinct keys decorrelate within the recorded tolerance",
                "observed": crn["distinct_keys"]["mean_bit_difference"],
                "passed": bool(crn["distinct_keys"]["within_tolerance"]),
            },
            {
                "rule": "one deal's deck stream is independent of the seat streams drawn",
                "observed": crn["seat_independence"]["distinct_orders"],
                "passed": bool(crn["seat_independence"]["independent_of_call_order"]),
            },
        ]
    }


def build_record(
    *,
    seed: int = DEFAULT_SEED,
    samples: int = DEFAULT_SAMPLES,
    null_trials: int = DEFAULT_NULL_TRIALS,
    z: float = Z_MULTIPLE,
    deck_names: Sequence[str] = DECK_NAMES,
    shuffle: Shuffle = fisher_yates,
) -> dict[str, Any]:
    """Build the RNG validation record: nine decks, calibration, CRN properties."""
    decks = {
        name: deck_result(
            load_deck(name),
            samples=samples,
            seed=derived_seed(seed, "uniformity", name),
            shuffle=shuffle,
            z=z,
        )
        for name in deck_names
    }
    tree = SeedTree(seed)
    record: dict[str, Any] = {
        "record": RECORD_NAME,
        "spec": SPEC,
        "owner": "core-engine lane",
        "generated_by": (
            f"PYTHONPATH=src .venv/bin/python -m gnn_cards.core.rng_validation "
            f"--seed {seed} --samples {samples} --null-trials {null_trials}"
        ),
        "root_seed": int(seed),
        "bit_generator": tree.bit_generator,
        "shuffle": "fisher_yates",
        "samples": int(samples),
        "z_alpha": Z_ALPHA,
        "z_multiple": float(z),
        "statistic": {
            "rule": (
                "max over positions p of the Pearson statistic X2_p over "
                "(card type, position) counts against samples * m_t / n"
            ),
            "per_position_rule": (
                "X2_p ~ chi-square(n_types - 1) as samples grow: at one position "
                "the card is Multinomial(1, m / n), so the counts at that position "
                "over independent shuffles are Multinomial(samples, m / n)"
            ),
            "threshold_rule": (
                f"Wilson-Hilferty chi-square quantile at df = n_types - 1, "
                f"z = {z}, Sidak-covering up to 108 positions at the single-test "
                f"z = {Z_ALPHA} level (108 * 2.9e-7 = 3.1e-5)"
            ),
            "null_mean_rule": (
                "sum over types with m_t > 0 of (n - m_t)**2 / (n - 1), the exact "
                "null mean of the summed diagnostic statistic: n * (n_types - 1) "
                "for singleton decks and smaller when copies repeat, because a "
                "type's copies share the positions of one shuffle"
            ),
            "aggregate_rule": (
                "summing the positions is recorded as a diagnostic only: its exact "
                "null mean is aggregate_null_mean but its tail is heavier than "
                "chi-square at that df, because the positions of one shuffle are "
                "dependent (see null_calibration's aggregate_max_ratio)"
            ),
        },
        "decks": decks,
        "null_calibration": null_calibration(
            [load_deck(name) for name in deck_names],
            samples=samples,
            trials=null_trials,
            seed=derived_seed(seed, "null-root"),
            shuffle=shuffle,
            z=z,
        ),
        "crn": crn_properties(root_seed=seed),
        "references": [
            "Fisher & Yates (1938), Statistical Tables for Biological, "
            "Agricultural and Medical Research (shuffle by repeated uniform "
            "transposition)",
            "Knuth (1997), The Art of Computer Programming vol. 2, §3.4.2 algorithm P",
            "Lemire (2019), Fast random integer generation in an interval, ACM TOMACS 29(1)",
            "Pearson (1900), On the criterion that a given system of deviations ... "
            "Philosophical Magazine 50, 157-175",
        ],
        "notes": [
            "One shuffle per sample from the deck's own key-addressed stream; the "
            "seed of each deck entry is derived from the record's root seed, so no "
            "two measurements share a stream.",
            "Copy counts enter the per-position reference through m / n and do not "
            "change the degrees of freedom; the summed statistic is the one that "
            "carries the finite population correction (n - m_t) / (n - 1) in its "
            "null mean, which is why it is recorded rather than tested.",
            "The threshold is an analytic quantile with a Sidak correction, not a "
            "p-value; the null calibration measures the same statistic on "
            "independent trials so the threshold is checked rather than assumed.",
            "Position marginals cannot see structure that leaves every marginal "
            "uniform; the exact permutation-level checks for small decks stay in "
            "tests/core/test_rng.py.",
            "The sensitivity checks are the tripwire: a shuffle that stops moving "
            "cards, or moves only part of the deck, exceeds the threshold by orders "
            "of magnitude (tests/core/test_rng_validation.py asserts this).",
        ],
    }
    record["checks"] = _acceptance(record)
    record["digest"] = digest(record)
    return record


def read_record(path: Path = GOLDEN_PATH) -> dict[str, Any]:
    """Read the committed record from ``path``."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"rng validation record is not committed at {path}") from exc
    record: dict[str, Any] = json.loads(raw)
    return record


def main(argv: Sequence[str] | None = None) -> int:
    """Check the bundled record, or write a new record to an explicit path."""
    parser = argparse.ArgumentParser(
        description="Build the RNG validation record (§11.7/§11.10, all decks)."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--null-trials", type=int, default=DEFAULT_NULL_TRIALS)
    parser.add_argument("--z", type=float, default=Z_MULTIPLE)
    args = parse_record_args(parser, argv, GOLDEN_PATH)

    record = build_record(
        seed=args.seed, samples=args.samples, null_trials=args.null_trials, z=args.z
    )
    worst = max(record["decks"].values(), key=lambda entry: entry["ratio"])
    summary = (
        f"{len(record['decks'])} decks, {args.samples} shuffles each, "
        f"worst ratio {worst['ratio']} ({worst['statistic']} of {worst['threshold']}), "
        f"null exceedances {record['null_calibration']['exceedances']}, "
        f"digest {record['digest'][:len(_DIGEST_PREFIX) + 12]}"
    )
    if args.check:
        committed = read_record(args.out)
        same = committed == record
        differences = sorted(
            key for key in set(committed) | set(record) if committed.get(key) != record.get(key)
        )
        print(f"{args.out}: {'matches' if same else 'DIFFERS: ' + ', '.join(differences)}")
        return 0 if same else 1

    write_record(args.out, record)
    print(f"wrote {args.out}: {summary}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
