"""Drive the harness from the L3 engine orchestrator.

Handoff §13: the benchmark layer is engine-agnostic and the engine lane owns the
rules. This module is the one place where the two meet: it implements the
harness's :class:`~gnn_cards.bench.harness.EpisodeDriver` protocol over
:class:`gnn_cards.engine.orchestrator.Orchestrator`, and it probes whether that
orchestrator can play a deal at all, so a match that cannot run reports a reason
instead of an invented number.

Deck ownership
--------------
The orchestrator takes a seed tree and deals from it, so an engine-backed match
derives the deck inside the engine rather than from
:meth:`~gnn_cards.bench.crn.DealStreams.deck`. Duplicate dealing then depends on
one property: the tree handed to the orchestrator must be a pure function of the
root seed, the duplicate block and the deal, with no seat index in it. This
driver passes ``streams.tree.child("deal", deal_id)``, which the harness builds
from the block subtree, so every seating of a deal replays one deal stream.
``test_engine_driver.py`` asserts that equality across seatings rather than
assuming it.

The orchestrator may be injected for tests (``orchestrator_factory``). Nothing
else here substitutes for the engine: when the real factory raises
``NotImplementedError``, :func:`engine_probe` reports that the comparison cannot
run.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.api import Agent, GameInfo, GameSpec
from gnn_cards.bench.crn import DealStreams, block_tree, matchup_tree
from gnn_cards.bench.duplicate import Seating
from gnn_cards.bench.harness import EpisodeDriver
from gnn_cards.core.rng import CRNRegistry, SeedTree

__all__ = [
    "EngineDriver",
    "EngineOrchestrator",
    "EngineProbe",
    "driver_identity",
    "engine_probe",
    "no_driver_identity",
]


class EngineOrchestrator(Protocol):
    """The part of the orchestrator this driver uses."""

    def play_episode(self, deal_id: int) -> Any:
        """Play one episode and return a result carrying per-seat payoffs."""
        ...


OrchestratorFactory = Callable[[GameSpec, Sequence[Agent], SeedTree], EngineOrchestrator]

_ORCHESTRATOR_PATH = "gnn_cards.engine.orchestrator.Orchestrator"


def _default_factory(
    game: GameSpec, agents: Sequence[Agent], seeds: SeedTree
) -> EngineOrchestrator:
    from gnn_cards.engine.orchestrator import Orchestrator

    return Orchestrator(game, agents, seeds)


@dataclass(frozen=True, slots=True)
class EngineProbe:
    """Whether the engine can play one deal, and why not when it cannot.

    ``source`` names what answered the question, so a receipt can tell a real
    probe of the L3 orchestrator from a driver injected by a test.
    """

    available: bool
    reason: str | None
    source: str = "engine probe"

    def __post_init__(self) -> None:
        if self.available and self.reason is not None:
            raise ValueError("an available probe carries no reason")
        if not self.available and not self.reason:
            raise ValueError("an unavailable probe must carry a reason")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready mapping."""
        return {"available": self.available, "reason": self.reason, "source": self.source}


class EngineDriver:
    """An ``EpisodeDriver`` that plays one game through the L3 orchestrator.

    ``zero_sum`` defaults to false because the engine lane owns settlement:
    claiming it here would be a claim about rules this module does not read. Set
    it only for a game whose settlement is known to sum to zero.

    The built-in orchestrator owns the agent lifecycle. An injected
    orchestrator that also resets and finalizes agents can declare
    ``manages_agent_lifecycle=True``.
    """

    def __init__(
        self,
        spec: GameSpec,
        *,
        orchestrator_factory: OrchestratorFactory = _default_factory,
        game_info: GameInfo | None = None,
        zero_sum: bool = False,
        manages_agent_lifecycle: bool | None = None,
    ) -> None:
        self.spec = spec
        self.n_players = int(spec.n_players)
        self.zero_sum = bool(zero_sum)
        self.manages_agent_lifecycle = (
            orchestrator_factory is _default_factory
            if manages_agent_lifecycle is None
            else manages_agent_lifecycle
        )
        # A games-lane spec may carry a DeckSpec rather than the recipe's name;
        # GameInfo wants the name, and the orchestrator resolves the deck itself.
        self.game_info = game_info or GameInfo(
            name=spec.name,
            n_players=spec.n_players,
            deck=str(getattr(spec.deck, "name", spec.deck)),
            params=dict(spec.params),
        )
        self._factory = orchestrator_factory

    def play(
        self,
        *,
        deal_id: int,
        agents: Sequence[Agent],
        streams: DealStreams,
        seating: Seating,
    ) -> Mapping[int, float]:
        """Play one deal and return the payoff for each seat."""
        if len(agents) != self.n_players:
            raise ValueError(
                f"{self.spec.name} has {self.n_players} seats but {len(agents)} agents were passed"
            )
        orchestrator = self._factory(self.spec, list(agents), streams.tree.child("deal", deal_id))
        result = orchestrator.play_episode(deal_id)
        raw = result.payoffs
        expected = set(range(self.n_players))
        missing = expected - set(raw)
        if missing:
            raise ValueError(f"orchestrator returned no payoff for seats {sorted(missing)}")
        if extra := set(raw) - expected:
            raise ValueError(f"orchestrator returned payoffs for unknown seats {sorted(extra)}")
        return {seat: float(raw[seat]) for seat in sorted(expected)}


def driver_identity(driver: EpisodeDriver | None) -> dict[str, Any]:
    """Name what played an episode, as a field rather than in prose.

    ``kind`` is ``"engine-backed"`` when the L3 orchestrator plays,
    ``"injected"`` when a caller supplied a driver (a test stand-in or the
    synthetic driver, which ``synthetic`` flags), and ``"none"`` when nothing
    played because the engine could not. ``class`` is the driver's qualified
    class name, so a reader can tell a synthetic receipt from a game receipt
    without trusting a sentence.
    """
    if driver is None:
        return {"kind": "engine-backed", "class": _ORCHESTRATOR_PATH, "synthetic": False}
    if isinstance(driver, EngineDriver):
        return {
            "kind": "engine-backed",
            "class": f"{type(driver).__module__}.{type(driver).__qualname__}",
            "orchestrator": _qualified(getattr(driver, "_factory", None)),
            "synthetic": False,
        }
    from gnn_cards.bench.synthetic import SyntheticDriver

    kind_class = type(driver)
    return {
        "kind": "injected",
        "class": f"{kind_class.__module__}.{kind_class.__qualname__}",
        "synthetic": isinstance(driver, SyntheticDriver),
    }


def no_driver_identity() -> dict[str, Any]:
    """Return the identity recorded when no driver played."""
    return {"kind": "none", "class": None, "synthetic": False}


def _qualified(value: Any) -> str | None:
    if value is None:
        return None
    return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', repr(value))}"


def engine_probe(
    spec: GameSpec,
    *,
    orchestrator_factory: OrchestratorFactory = _default_factory,
    root_seed: int = 0,
) -> EngineProbe:
    """Play one deal with trivial agents and report whether the engine is available.

    Any failure means the comparison cannot run, so the reason is returned rather
    than raised: the caller records the concrete engine, hook, or adapter error
    in a receipt instead of presenting the probe as a result.
    """
    tree = block_tree(matchup_tree(root_seed, "probe", "engine"), 0)
    streams = DealStreams(block_id=0, deal_id=0, registry=CRNRegistry(tree), tree=tree)
    try:
        driver = EngineDriver(spec, orchestrator_factory=orchestrator_factory, zero_sum=False)
        driver.play(
            deal_id=0,
            agents=[cast(Agent, FirstLegalAgent()) for _ in range(driver.n_players)],
            streams=streams,
            seating=Seating(agents=tuple(range(driver.n_players))),
        )
    except Exception as exc:  # a probe reports unavailability instead of crashing
        return EngineProbe(available=False, reason=f"{type(exc).__name__}: {exc}")
    return EngineProbe(available=True, reason=None)
