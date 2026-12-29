"""L0 RNG service: SeedSequence tree, common-random-number streams, and shuffles.

Handoff §14 and §6.3. Guarantees:

- ``SeedSequence``-derived entropy. Production runs use a root seed of 128+
  bits (``SeedTree.fresh`` draws 256 bits from ``secrets``); small explicit
  seeds stay accepted so tests and examples are reproducible, and ``manifest``
  reports the root seed's bit length.
- PCG64DXSM (default), PCG64, Philox, or SFC64 as the bit generator; the
  manifest records the name and the NumPy version. 32-bit-output generators
  (MT19937) are excluded so each rejection attempt uses a full 64-bit word.
- Streams are key-addressed: the same key always yields the same stream
  regardless of call order, and deck streams and agent streams are distinct
  keys. Agent randomness never perturbs the deck stream.
- Uniform bounded integers use Lemire's multiply-shift method with rejection,
  never modulo bias.
- Shuffle algorithms are pure over their inputs: ``fisher_yates`` (uniform),
  ``riffle_gsr`` (Gilbert-Shannon-Reeds), ``overhand`` (reverse-stacked packets),
  and ``csm`` (modelled continuous shuffler). The L2 ``shuffle`` operation
  dispatches to all four models; ``csm`` makes no physical-riffle mixing claim.
"""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

BitGeneratorName = str
_BIT_GENERATORS: dict[str, type[np.random.BitGenerator]] = {
    "PCG64DXSM": np.random.PCG64DXSM,
    "PCG64": np.random.PCG64,
    "Philox": np.random.Philox,
    "SFC64": np.random.SFC64,
}
_SUPPORTED_BIT_GENERATORS = frozenset(_BIT_GENERATORS)
_UINT64_MODULUS = 1 << 64
_UINT64_MASK = _UINT64_MODULUS - 1
_KEY_ENCODING_BYTES = 32


def _encode_key_part(part: int | str) -> int:
    """Encode one stream-key part as a non-negative integer."""
    if isinstance(part, bool):
        raise TypeError("stream key parts must be int or str, not bool")
    if isinstance(part, int):
        if part < 0:
            raise ValueError("stream key integers must be non-negative")
        return part
    if isinstance(part, str):
        return int.from_bytes(
            hashlib.blake2s(part.encode("utf-8"), digest_size=_KEY_ENCODING_BYTES).digest(),
            "big",
        )
    raise TypeError(f"stream key parts must be int or str, got {type(part).__name__}")


@dataclass(frozen=True, slots=True)
class SeedTree:
    """A deterministic SeedSequence tree rooted at a 128-bit+ seed.

    ``child`` derives a subtree from an integer or string path; ``generator``
    returns a NumPy ``Generator`` for a path. Streams are addressed by key, so
    the same key always produces the same stream regardless of call order.
    """

    root_seed: int
    bit_generator: BitGeneratorName = "PCG64DXSM"

    def __post_init__(self) -> None:
        if self.root_seed < 0:
            raise ValueError("root_seed must be non-negative")
        if self.bit_generator not in _SUPPORTED_BIT_GENERATORS:
            raise ValueError(f"unsupported bit generator: {self.bit_generator!r}")

    @classmethod
    def fresh(cls, bit_generator: BitGeneratorName = "PCG64DXSM") -> SeedTree:
        """Return a tree rooted at a fresh 256-bit seed from ``secrets``."""
        return cls(root_seed=secrets.randbits(256), bit_generator=bit_generator)

    def child(self, *key: int | str) -> SeedTree:
        """Return a child tree addressed by ``key``."""
        if not key:
            return self
        return SeedTree(root_seed=self._derive(*key), bit_generator=self.bit_generator)

    def _entropy(self, *key: int | str) -> list[int]:
        return [self.root_seed, *(_encode_key_part(part) for part in key)]

    def _derive(self, *key: int | str) -> int:
        digest = hashlib.blake2s()
        for value in self._entropy(*key):
            digest.update(value.to_bytes(_KEY_ENCODING_BYTES, "big"))
        return int.from_bytes(digest.digest(), "big")

    def generator(self, *key: int | str) -> np.random.Generator:
        """Return a deterministic generator for ``key``."""
        bit_generator = _BIT_GENERATORS[self.bit_generator]
        return np.random.Generator(bit_generator(np.random.SeedSequence(self._entropy(*key))))

    def manifest(self) -> dict[str, Any]:
        """Return the root seed, its bit length, the bit generator, and NumPy."""
        return {
            "root_seed": self.root_seed,
            "root_seed_bits": self.root_seed.bit_length(),
            "bit_generator": self.bit_generator,
            "numpy": np.__version__,
        }


class CRNRegistry:
    """Order-independent common-random-number stream registry.

    A registry maps ``(deal_id, purpose, seat)`` to a deterministic generator.
    The deck stream and every agent stream are distinct keys. The registry is
    reproducible from the root seed alone.
    """

    def __init__(self, tree: SeedTree) -> None:
        self._tree = tree

    def stream(self, deal_id: int, purpose: str, seat: int | None = None) -> np.random.Generator:
        """Return the CRN stream for one deal, purpose, and optional seat."""
        if deal_id < 0:
            raise ValueError("deal_id must be non-negative")
        if not purpose:
            raise ValueError("purpose must not be empty")
        seat_key = "seat:none" if seat is None else f"seat:{seat}"
        return self._tree.generator(f"deal:{deal_id}", f"purpose:{purpose}", seat_key)

    def deck(self, deal_id: int) -> np.random.Generator:
        """Return the deck-order stream for one deal."""
        return self.stream(deal_id, "deck")

    def agent(self, deal_id: int, seat: int) -> np.random.Generator:
        """Return the decision-stream for one seat of one deal."""
        return self.stream(deal_id, "agent", seat)

    def manifest(self) -> dict[str, Any]:
        """Return the registry's root manifest and stream-addressing scheme."""
        return {
            "root": self._tree.manifest(),
            "streams": "key-addressed",
            "keys": "(deal_id, purpose, seat)",
        }


def bounded_below(rng: np.random.Generator, n: int) -> int:
    """Return an unbiased integer in ``[0, n)``.

    For ``1 <= n <= 2**64``, multiply a uniform 64-bit word by ``n``. Lemire's
    method rejects products whose low word is below ``2**64 % n`` and returns
    the high word. Each output then has exactly ``2**64 // n`` accepted inputs.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if n > _UINT64_MODULUS:
        raise ValueError("n must fit in 64 bits")
    if n == 1:
        return 0
    threshold = _UINT64_MODULUS % n
    while True:
        product = int(rng.bit_generator.random_raw()) * n
        if (product & _UINT64_MASK) >= threshold:
            return product >> 64


def fisher_yates(cards: Sequence[int], rng: np.random.Generator) -> tuple[int, ...]:
    """Return a uniformly shuffled copy of ``cards`` using Fisher-Yates."""
    shuffled = list(cards)
    for index in range(len(shuffled) - 1, 0, -1):
        other = bounded_below(rng, index + 1)
        shuffled[index], shuffled[other] = shuffled[other], shuffled[index]
    return tuple(shuffled)


def riffle_gsr(cards: Sequence[int], rng: np.random.Generator, passes: int = 1) -> tuple[int, ...]:
    """Return a Gilbert-Shannon-Reeds riffle shuffle of ``cards``.

    One pass: draw a binomial ``len(cards)``, 1/2 cut, take the top ``cut``
    cards and the remaining cards as the two contiguous packets, then choose
    uniformly among the ``C(n, cut)`` interleavings that preserve each packet's
    internal order. ``passes`` repeats the pass and must be at least 1.
    """
    if passes < 1:
        raise ValueError("passes must be at least 1")
    shuffled = list(cards)
    for _ in range(passes):
        size = len(shuffled)
        if size < 2:
            continue
        cut = sum(bounded_below(rng, 2) for _ in range(size))
        left = shuffled[:cut]
        right = shuffled[cut:]
        # Uniform interleaving: choose the left packet's output positions.
        positions = list(range(size))
        for index in range(cut):
            other = index + bounded_below(rng, size - index)
            positions[index], positions[other] = positions[other], positions[index]
        chosen = sorted(positions[:cut])
        interleaved: list[int | None] = [None] * size
        for position, card in zip(chosen, left, strict=True):
            interleaved[position] = card
        remaining = iter(right)
        shuffled = [card if card is not None else next(remaining) for card in interleaved]
    return tuple(shuffled)


def overhand(cards: Sequence[int], rng: np.random.Generator, packets: int = 4) -> tuple[int, ...]:
    """Return an overhand shuffle of ``cards`` into ``packets`` packets.

    The deck is split into ``packets`` consecutive chunks with uniformly random
    sizes; the chunks are then stacked in reverse order, each keeping its
    internal order. ``packets`` must be at least 2.
    """
    if packets < 2:
        raise ValueError("packets must be at least 2")
    size = len(cards)
    if size < 2:
        return tuple(cards)
    packets = min(packets, size)
    cuts = sorted(
        fisher_yates(range(1, size), rng)[: packets - 1],
    )
    chunks: list[list[int]] = []
    start = 0
    for cut in [*cuts, size]:
        chunks.append(list(cards[start:cut]))
        start = cut
    shuffled: list[int] = []
    for chunk in reversed(chunks):
        shuffled.extend(chunk)
    return tuple(shuffled)


def csm(cards: Sequence[int], rng: np.random.Generator, rounds: int = 1) -> tuple[int, ...]:
    """Return a continuous-shuffler model shuffle of ``cards``.

    Models a shuffler that keeps lifting cards and reinserting them (handoff
    §6.2, method ``csm``). One round lifts every card in current order and
    reinserts it at a uniformly random position, so a round performs
    ``len(cards)`` uniform insertions. This is a modelled shuffler, not a
    physical riffle: no golden mixing curve is claimed for it, and it is not
    used for the Bayer-Diaconis validation. ``rounds`` must be at least 1.
    """
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("rounds must be a positive int")
    order = list(cards)
    if len(order) < 2:
        return tuple(order)
    for _ in range(rounds):
        for index in range(len(order)):
            card = order[index]
            rest = order[:index] + order[index + 1 :]
            position = bounded_below(rng, len(order))
            order = [*rest[:position], card, *rest[position:]]
    return tuple(order)
