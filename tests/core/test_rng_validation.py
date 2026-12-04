"""The shuffle and RNG validation record: nine decks, CRN properties, tripwires.

``gnn_cards.core.rng_validation`` measures the position marginals of a uniform
Fisher-Yates shuffle for every committed deck, checks the analytic threshold
against independent null trials, and records the CRN stream properties the suite
assumes. This module is its tripwire: the record must rebuild exactly, every deck
must pass with headroom, and a deliberately broken shuffle must fail.

Commands (from the repository root):

    uv run pytest tests/core/test_rng_validation.py -q      # this module
    PYTHONPATH=src .venv/bin/python -m gnn_cards.core.rng_validation \\
        --seed 20261102 --samples 600 --null-trials 12      # rewrite the record
    PYTHONPATH=src .venv/bin/python -m gnn_cards.core.rng_validation --check
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.rng import CRNRegistry, SeedTree, fisher_yates
from gnn_cards.core.rng_validation import (
    DECK_NAMES,
    DEFAULT_NULL_TRIALS,
    DEFAULT_SAMPLES,
    DEFAULT_SEED,
    MAX_RECORDED_RATIO,
    SLOW_SAMPLES,
    Z_ALPHA,
    aggregate_null_mean,
    build_record,
    chi_square_critical,
    crn_properties,
    deck_result,
    derived_seed,
    digest,
    position_counts,
    read_record,
)
from gnn_cards.decks import available_decks

pytestmark = pytest.mark.golden

_BITS = 256


def _broken_identity(cards: object, rng: object) -> tuple[int, ...]:
    """A shuffle that never moves a card: the sensitivity case for the check."""
    del rng
    return tuple(int(card) for card in cards)  # type: ignore[union-attr]


def _broken_first_card(cards: object, rng: np.random.Generator) -> tuple[int, ...]:
    """A shuffle that leaves the first card where it was."""
    ordered = [int(card) for card in cards]  # type: ignore[union-attr]
    return (ordered[0], *fisher_yates(ordered[1:], rng))


def test_the_module_covers_every_committed_deck() -> None:
    assert set(DECK_NAMES) == set(available_decks())
    assert len(DECK_NAMES) == 9


def test_the_default_configuration_stays_small() -> None:
    assert DEFAULT_SAMPLES <= 1_000
    assert DEFAULT_NULL_TRIALS <= 25
    assert SLOW_SAMPLES >= 4 * DEFAULT_SAMPLES


def test_the_aggregate_null_mean_uses_the_finite_population_correction() -> None:
    for name in DECK_NAMES:
        deck = load_deck(name)
        naive = deck.n_instances * (deck.n_types - 1)
        if int(deck.multiplicity.max()) == 1:
            assert aggregate_null_mean(deck) == pytest.approx(naive), name
        else:
            assert aggregate_null_mean(deck) < naive, name


def test_chi_square_critical_is_conservative() -> None:
    rng = np.random.default_rng(DEFAULT_SEED)
    for df in (51.0, 300.0, 2652.0):
        critical = chi_square_critical(df, Z_ALPHA)
        rate = float((rng.chisquare(df, 200_000) >= critical).mean())
        assert rate < 1e-3, (df, critical, rate)
    assert chi_square_critical(51.0) < chi_square_critical(52.0)
    with pytest.raises(ValueError):
        chi_square_critical(0.0)
    with pytest.raises(ValueError):
        chi_square_critical(51.0, z=0.0)


@pytest.mark.parametrize("name", DECK_NAMES)
def test_position_counts_are_a_multiset_of_the_declared_multiplicity(name: str) -> None:
    deck = load_deck(name)
    samples = 40
    counts = position_counts(
        deck, samples=samples, seed=derived_seed(DEFAULT_SEED, "test", name)
    )
    assert counts.shape == (deck.n_types, deck.n_instances)
    assert np.array_equal(counts.sum(axis=1), deck.multiplicity * samples)
    assert int(counts.sum()) == samples * deck.n_instances
    assert counts.min() >= 0


@pytest.mark.parametrize("name", DECK_NAMES)
def test_position_marginals_are_uniform_for_every_deck(name: str) -> None:
    deck = load_deck(name)
    entry = deck_result(
        deck, samples=DEFAULT_SAMPLES, seed=derived_seed(DEFAULT_SEED, "uniformity", name)
    )
    assert entry["counts_are_a_multiset"]
    assert entry["statistic"] < entry["threshold"]
    assert entry["ratio"] <= MAX_RECORDED_RATIO, entry


def test_a_broken_shuffle_fails_the_statistic() -> None:
    """The check has power: two broken shuffles blow past the threshold.

    ``identity`` never moves a card and ``first card`` keeps position 0 fixed;
    both leave the multi-set intact, so only the position marginals can catch
    them. The factor is a tripwire, not a measured power curve.
    """
    for name in ("french52", "tarot78", "uno108"):
        deck = load_deck(name)
        for shuffle in (_broken_identity, _broken_first_card):
            entry = deck_result(
                deck,
                samples=DEFAULT_SAMPLES,
                seed=derived_seed(DEFAULT_SEED, "broken", name, shuffle.__name__),
                shuffle=shuffle,
            )
            assert entry["counts_are_a_multiset"]
            assert entry["statistic"] > 2 * entry["threshold"], (name, shuffle.__name__, entry)


def test_crn_streams_depend_only_on_their_keys() -> None:
    properties = crn_properties(root_seed=DEFAULT_SEED)
    assert properties == crn_properties(root_seed=DEFAULT_SEED)
    assert properties["identical_keys"]["reproducible"]
    assert properties["distinct_keys"]["distinct_streams"] == properties["distinct_keys"]["keys"]
    assert properties["distinct_keys"]["within_tolerance"]
    assert properties["seat_independence"]["independent_of_call_order"]
    assert properties["seat_independence"]["distinct_orders"] == 1
    assert properties["seat_independence"]["seat_streams_distinct"]


def test_identical_keys_are_byte_identical() -> None:
    registry = CRNRegistry(SeedTree(7))
    assert registry.deck(3).bytes(64) == CRNRegistry(SeedTree(7)).deck(3).bytes(64)
    assert registry.agent(3, 0).bytes(64) == CRNRegistry(SeedTree(7)).agent(3, 0).bytes(64)
    assert registry.deck(3).bytes(64) != registry.agent(3, 0).bytes(64)


def test_distinct_keys_decorrelate() -> None:
    registry = CRNRegistry(SeedTree(11))
    streams = [registry.deck(deal).bytes(_BITS // 8) for deal in range(200)]
    assert len(set(streams)) == len(streams)
    reference = np.unpackbits(np.frombuffer(streams[0], dtype=np.uint8))
    differences = np.array(
        [
            int(np.count_nonzero(np.unpackbits(np.frombuffer(stream, dtype=np.uint8)) != reference))
            for stream in streams[1:]
        ],
        dtype=np.float64,
    )
    sigma = math.sqrt(_BITS * 0.25) / math.sqrt(len(differences))
    assert abs(float(differences.mean()) - _BITS / 2) <= Z_ALPHA * sigma


def test_the_deal_stream_is_identical_across_seatings_of_one_deal() -> None:
    """Seat rotation must not disturb a deal's deck stream (bench CRN property).

    The bench lane compares agents on duplicate deals by rotating seats, so the
    cards a seat sees must not depend on how many seats are at the table. The
    deal stream is addressed by ``(deal_id, "deck")`` alone; seat streams are
    drawn first here only to show that drawing them changes nothing.
    """
    deck = load_deck("french52")
    cards = [int(instance) for instance in deck.instances()]

    def dealt_order(deal_id: int, seats: int) -> list[int]:
        registry = CRNRegistry(SeedTree(DEFAULT_SEED))
        for seat in range(seats):
            registry.agent(deal_id, seat).bytes(8)
        return [int(card) for card in fisher_yates(cards, registry.deck(deal_id))]

    two_seats = dealt_order(4, 2)
    assert two_seats == dealt_order(4, 6)
    for seats in (2, 3, 6, 10):
        assert dealt_order(4, seats)[:2] == two_seats[:2]
    for deal_id in range(5):
        assert dealt_order(deal_id, 2)[:2] == dealt_order(deal_id, 8)[:2]


def test_the_record_names_its_command_seed_sample_and_threshold() -> None:
    record = read_record()
    assert record["record"] == "rng-validation"
    assert record["owner"] == "core-engine lane"
    assert record["root_seed"] == DEFAULT_SEED
    assert record["bit_generator"] == "PCG64DXSM"
    assert record["shuffle"] == "fisher_yates"
    assert record["samples"] == DEFAULT_SAMPLES
    assert record["z_alpha"] == Z_ALPHA
    assert record["null_calibration"]["trials"] == DEFAULT_NULL_TRIALS
    assert (
        f"--seed {DEFAULT_SEED} --samples {DEFAULT_SAMPLES} "
        f"--null-trials {DEFAULT_NULL_TRIALS}" in record["generated_by"]
    )
    assert "Wilson-Hilferty" in record["statistic"]["threshold_rule"]
    assert record["statistic"]["null_mean_rule"].startswith("sum over types")
    assert record["digest"].startswith("sha256:")
    assert len(record["digest"]) == len("sha256:") + 64
    assert set(record["decks"]) == set(DECK_NAMES)
    for name, entry in record["decks"].items():
        assert entry["samples"] == record["samples"], name
        assert entry["counts_are_a_multiset"], name
        assert entry["statistic"] < entry["threshold"], name
        assert entry["passed"], name
        assert entry["max_copies"] == int(load_deck(name).multiplicity.max()), name


def test_the_record_digest_covers_the_payload() -> None:
    record = read_record()
    assert digest(record) == record["digest"]
    mutated = dict(record)
    mutated["samples"] = record["samples"] + 1
    assert digest(mutated) != record["digest"]


def test_the_record_rebuilds_exactly() -> None:
    record = read_record()
    rebuilt = build_record(
        seed=record["root_seed"],
        samples=record["samples"],
        null_trials=record["null_calibration"]["trials"],
    )
    assert rebuilt == record


def test_the_null_calibration_has_no_exceedance() -> None:
    calibration = read_record()["null_calibration"]
    assert calibration["exceedances"] == 0
    assert calibration["max_ratio"] < MAX_RECORDED_RATIO
    assert set(calibration["per_deck"]) == set(DECK_NAMES)
    for name, entry in calibration["per_deck"].items():
        assert entry["exceedances"] == 0, name
        assert entry["max_ratio"] <= calibration["max_ratio"], name
        assert entry["max_statistic"] >= entry["mean_statistic"], name


def test_the_acceptance_rules_pass() -> None:
    checks = read_record()["checks"]["acceptance"]
    assert checks
    assert all(check["passed"] for check in checks), checks


@pytest.mark.slow
@pytest.mark.parametrize("name", DECK_NAMES)
def test_slow_larger_samples_stay_uniform(name: str) -> None:
    deck: DeckSpec = load_deck(name)
    entry = deck_result(
        deck, samples=SLOW_SAMPLES, seed=derived_seed(DEFAULT_SEED, "slow", name)
    )
    assert entry["statistic"] < entry["threshold"], entry
