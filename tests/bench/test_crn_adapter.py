"""Tests for the CRN adapter over the core RNG service."""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.bench.crn import DealStreams, block_registry, block_tree, matchup_tree
from gnn_cards.core.rng import SeedTree


def _deck_draws(tree: SeedTree, block: int, deal: int, size: int = 8) -> np.ndarray:
    return block_registry(tree, block).deck(deal).integers(0, 52, size)


def test_same_key_yields_the_same_stream() -> None:
    tree = matchup_tree(11, "smoke", "a+b")
    assert np.array_equal(_deck_draws(tree, 3, 0), _deck_draws(tree, 3, 0))


def test_addresses_separate_blocks_deals_matchups_and_experiments() -> None:
    root = matchup_tree(11, "smoke", "a+b")
    deck = block_registry(root, 3).deck(0).random(4)
    others = {
        "another deal": block_registry(root, 3).deck(1).random(4),
        "another block": block_registry(root, 4).deck(0).random(4),
        "another seed": block_registry(matchup_tree(12, "smoke", "a+b"), 3).deck(0).random(4),
        "another experiment": block_registry(matchup_tree(11, "other", "a+b"), 3).deck(0).random(4),
        "another matchup": block_registry(matchup_tree(11, "smoke", "a+c"), 3).deck(0).random(4),
    }
    for label, draws in others.items():
        assert not np.array_equal(deck, draws), label


def test_deck_and_agent_streams_are_separate() -> None:
    registry = block_registry(matchup_tree(11, "smoke", "a+b"), 0)
    deck = registry.deck(0).random(4)
    assert not np.array_equal(deck, registry.agent(0, 0).random(4))
    assert not np.array_equal(registry.agent(0, 0).random(4), registry.agent(0, 1).random(4))
    assert not np.array_equal(registry.agent(0, 0).random(4), registry.agent(1, 0).random(4))


def test_deal_streams_replay_and_report_their_addressing() -> None:
    tree = matchup_tree(5, "smoke", "m")
    streams = DealStreams(
        block_id=2, deal_id=0, registry=block_registry(tree, 2), tree=block_tree(tree, 2)
    )
    assert np.array_equal(streams.deck().integers(0, 52, 16), streams.deck().integers(0, 52, 16))
    assert np.array_equal(streams.agent(1).random(6), streams.agent(1).random(6))
    manifest = streams.manifest()
    assert manifest["block_id"] == 2
    assert manifest["deal_id"] == 0


def test_invalid_addresses_raise() -> None:
    with pytest.raises(ValueError):
        matchup_tree(1, "", "m")
    with pytest.raises(ValueError):
        matchup_tree(1, "e", "")
    with pytest.raises(ValueError):
        block_registry(matchup_tree(1, "e", "m"), -1)
    tree = matchup_tree(1, "e", "m")
    streams = DealStreams(
        block_id=0, deal_id=0, registry=block_registry(tree, 0), tree=block_tree(tree, 0)
    )
    with pytest.raises(ValueError):
        streams.agent(-1)
