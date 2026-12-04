"""Tests for the deck-file loader and the committed deck YAML files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gnn_cards.core.deck import DeckLoadError, load_deck
from gnn_cards.decks import available_decks


def _write_deck(directory: Path, *lines: str) -> None:
    (directory / "mini.yaml").write_text("\n".join((*lines, "")), encoding="utf-8")


def test_available_decks_lists_the_catalog() -> None:
    assert available_decks() == (
        "euchre24",
        "french52",
        "hanabi50",
        "joker54",
        "kuhn3",
        "leduc6",
        "piquet32",
        "tarot78",
        "uno108",
    )


def test_french52_matches_the_id_convention() -> None:
    deck = load_deck("french52")
    assert deck.n_types == 52
    assert tuple(deck.attributes) == ("rank", "suit")
    assert deck.attributes["rank"] == (2, 3, 4, 5, 6, 7, 8, 9, "T", "J", "Q", "K", "A")
    assert deck.attributes["suit"] == ("c", "d", "h", "s")
    assert deck.card_labels()[0] == "2c"
    assert deck.card_labels()[51] == "As"
    assert int(deck.type_counts().sum()) == 52


def test_repeat_expression_builds_a_shoe() -> None:
    shoe = load_deck("repeat(french52,6)")
    assert shoe.n_types == 52
    assert np.array_equal(shoe.type_counts(), np.full(52, 6, dtype=np.int64))
    assert shoe.instances().shape == (312,)


def test_kuhn_and_leduc_decks() -> None:
    kuhn = load_deck("kuhn3")
    assert kuhn.card_labels() == ("J", "Q", "K")
    assert np.array_equal(kuhn.type_counts(), np.ones(3, dtype=np.int64))
    leduc = load_deck("leduc6")
    assert leduc.card_labels() == ("J", "Q", "K")
    assert np.array_equal(leduc.type_counts(), np.full(3, 2, dtype=np.int64))
    assert leduc.instances().shape == (6,)


def test_filtered_decks() -> None:
    piquet = load_deck("piquet32")
    assert piquet.n_types == 32
    assert piquet.card_labels()[0] == "7c"
    assert piquet.card_labels()[-1] == "As"
    euchre = load_deck("euchre24")
    assert euchre.n_types == 24
    assert euchre.card_labels()[0] == "9c"
    assert euchre.card_labels()[-1] == "As"


def test_hanabi_multiplicity_vector() -> None:
    hanabi = load_deck("hanabi50")
    assert hanabi.n_types == 25
    assert tuple(hanabi.attributes) == ("color", "rank")
    assert int(hanabi.type_counts().sum()) == 50
    # rank 1 has three copies in every color; rank 5 has one.
    counts = hanabi.type_counts()
    assert np.array_equal(counts[0::5], np.full(5, 3, dtype=np.int64))
    assert np.array_equal(counts[4::5], np.ones(5, dtype=np.int64))


def test_top_level_explicit_expression() -> None:
    deck = load_deck("explicit(J,Q,K)")
    assert deck.n_types == 3
    assert deck.card_labels() == ("J", "Q", "K")


def test_unknown_deck_name_raises() -> None:
    with pytest.raises(DeckLoadError):
        load_deck("not_a_deck")


@pytest.mark.parametrize("name", available_decks())
def test_every_committed_deck_loads(name: str) -> None:
    deck = load_deck(name)
    assert deck.n_types >= 1
    assert int(deck.type_counts().min()) >= 1
    assert deck.instances().shape == (deck.n_instances,)


def test_joker54_reuses_french52_ids() -> None:
    french = load_deck("french52")
    deck = load_deck("joker54")
    assert deck.n_types == 54
    assert tuple(deck.attributes) == ("rank", "suit")
    assert deck.card_labels()[:52] == french.card_labels()
    assert deck.card_labels()[52:] == ("jokerRjoker", "jokerBjoker")
    assert np.array_equal(deck.type_counts(), np.ones(54, dtype=np.int64))


def test_tarot78_suited_and_trump_structure() -> None:
    deck = load_deck("tarot78")
    assert deck.n_types == 78
    assert tuple(deck.attributes) == ("suit", "rank")
    labels = deck.card_labels()
    assert labels[0] == "cA"
    assert labels[13] == "cK"
    assert labels[14] == "dA"
    assert labels[56] == "trumpI"
    assert labels[76] == "trumpXXI"
    assert labels[77] == "trumpfool"
    # suit-major: 14 cards in each of four suits, then all 22 trumps.
    assert np.array_equal(deck.cards[:, 0], np.repeat(np.arange(5), [14, 14, 14, 14, 22]))
    assert np.array_equal(deck.type_counts(), np.ones(78, dtype=np.int64))


def test_uno108_color_and_wild_counts() -> None:
    deck = load_deck("uno108")
    assert deck.n_types == 54
    assert int(deck.type_counts().sum()) == 108
    counts = deck.type_counts()
    # 25 cards per color: one 0, two of each 1..9/skip/reverse/draw2.
    assert [int(counts[start : start + 13].sum()) for start in range(0, 52, 13)] == [25] * 4
    assert counts[0] == 1
    assert np.array_equal(counts[1:13], np.full(12, 2, dtype=np.int64))
    assert deck.card_labels()[0] == "red0"
    assert deck.card_labels()[52:] == ("wildwild", "wildwild4")
    assert np.array_equal(counts[52:], np.full(2, 4, dtype=np.int64))


def test_filter_predicate_grammar(tmp_path: Path) -> None:
    _write_deck(
        tmp_path,
        "deck: mini",
        "attributes:",
        "  a: {domain: [x, y, z]}",
        "  b: {domain: [1, 2, 3, 4]}",
        "composition: filter(product(a, b), a in x..y and b in {1, 3} or b = 4)",
        "multiplicity: 1",
    )
    deck = load_deck("mini", decks_dir=tmp_path)
    assert deck.card_labels() == ("x1", "x3", "x4", "y1", "y3", "y4", "z4")
    assert np.array_equal(deck.type_counts(), np.ones(7, dtype=np.int64))


def test_filter_predicate_parentheses_and_inequality(tmp_path: Path) -> None:
    _write_deck(
        tmp_path,
        "deck: mini",
        "attributes:",
        "  a: {domain: [x, y, z]}",
        "composition: filter(product(a), (a = x or a = z) and a != z)",
        "multiplicity: 1",
    )
    deck = load_deck("mini", decks_dir=tmp_path)
    assert deck.card_labels() == ("x",)


def test_filter_predicate_membership_set(tmp_path: Path) -> None:
    _write_deck(
        tmp_path,
        "deck: mini",
        "attributes:",
        "  rank: {domain: [2, 3, 9, T]}",
        "composition: filter(product(rank), rank in {3, 2})",
        "multiplicity: 1",
    )
    deck = load_deck("mini", decks_dir=tmp_path)
    # membership keeps the product's own order, not the set's order.
    assert deck.card_labels() == ("2", "3")


@pytest.mark.parametrize(
    ("predicate", "message"),
    [
        ("rank 9..A", "expected 'in', '=' or '!='"),
        ("suit in {c d}", "expected '}'"),
        ("colour in c..s", "unknown attribute"),
        ("rank in 9..A and", "expected an attribute name"),
        ("rank in 9..A or", "expected an attribute name"),
        ("rank @ 9", "unexpected character"),
        ("suit in z..z", "is not in the domain"),
    ],
)
def test_filter_predicate_errors(tmp_path: Path, predicate: str, message: str) -> None:
    _write_deck(
        tmp_path,
        "deck: mini",
        "attributes:",
        "  rank: {domain: [2, 3, 9, T, J, Q, K, A]}",
        "  suit: {domain: [c, d, h, s]}",
        f"composition: filter(product(rank, suit), {predicate})",
        "multiplicity: 1",
    )
    with pytest.raises(DeckLoadError, match=message):
        load_deck("mini", decks_dir=tmp_path)


def test_declared_attribute_order_must_match_the_composition(tmp_path: Path) -> None:
    _write_deck(
        tmp_path,
        "deck: mini",
        "attributes:",
        "  suit: {domain: [c, d]}",
        "  rank: {domain: [9, T]}",
        "composition: product(rank, suit)",
        "multiplicity: 1",
    )
    with pytest.raises(DeckLoadError, match="declared order defines the ids"):
        load_deck("mini", decks_dir=tmp_path)


def test_product_outside_a_deck_file_is_rejected() -> None:
    with pytest.raises(DeckLoadError, match="only supported inside a deck file"):
        load_deck("product(rank, suit)")


def test_multiplicity_runs_expand(tmp_path: Path) -> None:
    _write_deck(
        tmp_path,
        "deck: mini",
        "attributes:",
        "  rank: {domain: [2, 3, 4, 5]}",
        "composition: product(rank)",
        "multiplicity: [1, 2x3]",
    )
    deck = load_deck("mini", decks_dir=tmp_path)
    assert np.array_equal(deck.type_counts(), np.array([1, 2, 2, 2], dtype=np.int64))


@pytest.mark.parametrize(
    ("multiplicity", "message"),
    [
        ("[1, 2x0]", "must repeat at least once"),
        ("[1, 2y3]", "neither an int nor"),
        ("[1, 2]", "has 2 entries for 4 distinct card types"),
    ],
)
def test_multiplicity_errors(tmp_path: Path, multiplicity: str, message: str) -> None:
    _write_deck(
        tmp_path,
        "deck: mini",
        "attributes:",
        "  rank: {domain: [2, 3, 4, 5]}",
        "composition: product(rank)",
        f"multiplicity: {multiplicity}",
    )
    with pytest.raises(DeckLoadError, match=message):
        load_deck("mini", decks_dir=tmp_path)
