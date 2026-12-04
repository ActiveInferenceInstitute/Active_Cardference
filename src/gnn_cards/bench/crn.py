"""L6 common-random-numbers layer (handoff §12.1 F1, §14).

Seed derivation belongs to the core RNG service (``gnn_cards.core.rng``); this
module is a thin adapter that maps the benchmark addressing scheme
``root / experiment / matchup / deal_block / deal_id`` onto ``SeedTree.child``
and ``CRNRegistry``. It deliberately contains no parallel implementation of key
addressing.

Harness mapping
---------------
* one duplicate group is one *deal block*; ``block_id`` is the group index;
* within a block the deal index is ``deal_id`` (the harness builds single-deal
  blocks today, so ``deal_id`` is 0);
* the deck stream for a deal is ``registry.deck(deal_id)``;
* an agent's decision stream is ``registry.agent(deal_id, seat)``.

Streams are key-addressed, so calling ``deck(deal_id)`` twice returns two
generators in the same initial state. That is what makes duplicate dealing with
common random numbers exact: every seating of a deal replays the same deck
order, and agent randomness cannot perturb the deck stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from gnn_cards.core.rng import CRNRegistry, SeedTree

__all__ = ["DealStreams", "block_registry", "block_tree", "matchup_tree"]


def matchup_tree(
    root_seed: int,
    experiment: str,
    matchup: str,
    *,
    bit_generator: str = "PCG64DXSM",
) -> SeedTree:
    """Return the ``root / experiment / matchup`` subtree."""
    if not experiment:
        raise ValueError("experiment must not be empty")
    if not matchup:
        raise ValueError("matchup must not be empty")
    return SeedTree(root_seed=root_seed, bit_generator=bit_generator).child(
        "experiment", experiment, "matchup", matchup
    )


def block_tree(tree: SeedTree, block_id: int) -> SeedTree:
    """Return the ``block`` subtree one duplicate group's streams hang from."""
    if block_id < 0:
        raise ValueError("block_id must be non-negative")
    return tree.child("block", block_id)


def block_registry(tree: SeedTree, block_id: int) -> CRNRegistry:
    """Return the CRN registry for one deal block."""
    return CRNRegistry(block_tree(tree, block_id))


@dataclass(frozen=True, slots=True)
class DealStreams:
    """Deck and agent streams for one deal inside one block.

    The deck generator is re-derived on every call; two calls for the same
    ``deal_id`` are in the same initial state, which is the duplicate-dealing
    guarantee.

    ``tree`` is the block subtree the registry addresses its streams from. A
    driver that owns its own derivation (the engine orchestrator) needs the tree
    itself rather than the deck generator, because the engine deals from the
    seed tree instead of receiving a shuffled deck. Passing the same subtree
    keeps an engine-derived deck a pure function of (root seed, block, deal), so
    every seating of a deal still replays one deck order.
    """

    block_id: int
    deal_id: int
    registry: CRNRegistry
    tree: SeedTree

    def deck(self) -> np.random.Generator:
        """Return the deck-order generator for this deal."""
        return self.registry.deck(self.deal_id)

    def agent(self, seat: int) -> np.random.Generator:
        """Return the decision-stream generator for one seat of this deal."""
        if seat < 0:
            raise ValueError("seat must be non-negative")
        return self.registry.agent(self.deal_id, seat)

    def manifest(self) -> dict[str, Any]:
        """Return the stream addressing and the registry manifest."""
        manifest = self.registry.manifest()
        manifest["block_id"] = self.block_id
        manifest["deal_id"] = self.deal_id
        return manifest
