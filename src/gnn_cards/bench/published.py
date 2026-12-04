"""What a game publishes, and whether a flattened reduction can consume it.

A reduction can be *exact* and still not *playable*. The flattened model is a
strict filter over joint states, so an observation the engine publishes along the
deal it actually plays can have zero likelihood under the belief the reduced
model holds at that point, and the reduced agent stops with the engine's own
"observation has zero likelihood under the current belief". No static criterion
catches that case: the failing row of ``A`` has support, and the states in that
support are reachable from the declared prior under its own transitions -- the
belief has simply lost the mass along the action path the reduced agent chose.
The sound static criterion would refuse on the joint-support censuses of
:func:`gnn_cards.bench.flatten.support_census`, and Kuhn has 31 of 45 rows
without likelihood and 35 unreachable while its flat rungs ran, so that criterion
refuses both games and costs the §3.6 rungs their basis.

What separates the games is what the *engine* publishes, so this module asks the
engine. The probe is bounded, seeded and engine-backed: each named rung plays
``deals`` seeded deals at ``root_seed`` through the real orchestrator, at seat 0,
against trivial opponents, with the same model build the CLI's own factory uses
except that the observation encoder *records* what the contract published to it
(and the opponents record theirs). The first failure is the refusal; every tuple
the probe saw is in the record, together with the probe's width, its root seed
and its CRN experiment label, so a narrowed probe cannot hide.

An unavailable engine is not a refusal here: it is recorded in ``error`` and left
to the engine probe, which owns that question.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import numpy.typing as npt

from gnn_cards.agents.aif import DiscreteModel
from gnn_cards.agents.registry import build
from gnn_cards.agents.trivial import FirstLegalAgent, LastLegalAgent
from gnn_cards.api import (
    Action,
    Agent,
    ComputeBudget,
    GameInfo,
    GameSpec,
    LegalActions,
    ObsBatch,
    Observation,
    PublicOrPrivateEvent,
)
from gnn_cards.bench.crn import DealStreams, block_tree, matchup_tree
from gnn_cards.bench.duplicate import Seating
from gnn_cards.bench.engine_driver import EngineDriver
from gnn_cards.bench.flatten import (
    MULTI_FACTOR_OBSERVATION_KEY,
    FlattenedEquivalent,
    SupportCensus,
    joint_observation_index,
    reachable_states,
    support_census,
)
from gnn_cards.bench.harness import EpisodeDriver
from gnn_cards.core.rng import CRNRegistry

__all__ = ["DEFAULT_PROBE_DEALS", "FlatteningProbe", "PublishedObservations"]

#: The probe's width. Small on purpose -- the probe runs before the match -- but
#: recorded in every receipt, so a narrower probe is visible rather than silent.
DEFAULT_PROBE_DEALS: Final[int] = 4

#: The CRN experiment label the probe's streams hang from; the matchup is the game.
PROBE_EXPERIMENT: Final[str] = "flatten-probe"

_ENGINE_SOURCE: Final[str] = (
    "engine-backed: gnn_cards.engine.orchestrator through gnn_cards.bench.engine_driver"
)
_INJECTED_SOURCE: Final[str] = "injected driver (not the engine)"


class _PublishingEncoder:
    """Compose per-modality indices into a flat row, recording what it is shown.

    This is :func:`gnn_cards.bench.flatten._default_observation_encoder` plus a
    log: the index it returns is the same one, so a rung built with it behaves
    exactly as the rung built by the CLI.
    """

    def __init__(self, modality_dims: Sequence[int]) -> None:
        self.modality_dims = tuple(int(dim) for dim in modality_dims)
        self.published: list[tuple[int, ...]] = []

    @property
    def last(self) -> tuple[int, ...] | None:
        """The most recent published tuple, or ``None`` if nothing was published."""
        return self.published[-1] if self.published else None

    def __call__(self, observation: Observation) -> int:
        indices = observation.private.get(MULTI_FACTOR_OBSERVATION_KEY)
        if indices is None:
            indices = observation.visible.get(MULTI_FACTOR_OBSERVATION_KEY)
        if indices is None:
            raise KeyError(
                f"the observation carries no {MULTI_FACTOR_OBSERVATION_KEY!r}; the "
                "flattened model reads the multi-factor key a multi-factor game publishes"
            )
        row = tuple(int(value) for value in indices)
        self.published.append(row)
        return joint_observation_index(row, self.modality_dims)


class _RecordingAgent:
    """An ``Agent`` that records the published per-modality indices it is shown."""

    def __init__(self, wrapped: Agent) -> None:
        self._wrapped = wrapped
        self.published: list[tuple[int, ...]] = []
        self.compute_budget: ComputeBudget = wrapped.compute_budget

    def reset(self, seat: int, game_info: GameInfo, rng: np.random.Generator) -> None:
        self._wrapped.reset(seat, game_info, rng)

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        for mapping in (obs.private, obs.visible):
            indices = mapping.get(MULTI_FACTOR_OBSERVATION_KEY)
            if indices is not None:
                self.published.append(tuple(int(value) for value in indices))
                break
        return self._wrapped.act(obs, legal)

    def observe(self, event: PublicOrPrivateEvent) -> None:
        self._wrapped.observe(event)

    def end_episode(self, payoff: float) -> None:
        self._wrapped.end_episode(payoff)

    def batch_act(
        self, obs: ObsBatch, legal_mask: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.int64]:
        return self._wrapped.batch_act(obs, legal_mask)


@dataclass(frozen=True, slots=True)
class PublishedObservations:
    """The bounded probe sweep: what the contract published, and how widely."""

    game: str
    deals: int
    root_seed: int
    experiment: str
    decisions: int
    tuples: tuple[tuple[int, ...], ...]
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "published-observations",
            "game": self.game,
            "deals": self.deals,
            "root_seed": self.root_seed,
            "experiment": self.experiment,
            "matchup": self.game,
            "decisions": self.decisions,
            "distinct": len(self.tuples),
            "tuples": [list(row) for row in self.tuples],
            "encoder_key": MULTI_FACTOR_OBSERVATION_KEY,
            "source": self.source,
        }


@dataclass(frozen=True, slots=True)
class FlatteningProbe:
    """Whether the engine's own publications can be consumed by the reduction.

    ``refused`` is the refusal channel and carries a reason; ``error`` records a
    probe that could not run at all (an engine that will not play, say), which is
    the engine probe's subject rather than this one -- it is recorded so a probe
    that never ran is visible rather than silently absent.
    """

    refused: bool
    reason: str | None
    observations: PublishedObservations
    census: Mapping[str, Any]
    rungs: tuple[str, ...]
    aif_options: Mapping[str, Any]
    failure: Mapping[str, Any] | None
    error: str | None = None
    source: str = _ENGINE_SOURCE

    def __post_init__(self) -> None:
        if self.refused and not self.reason:
            raise ValueError("a refused probe must carry a reason")
        if not self.refused and self.reason is not None:
            raise ValueError("a probe that did not refuse carries no reason")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "flatten-consumption-probe",
            "refused": self.refused,
            "reason": self.reason,
            "error": self.error,
            "source": self.source,
            "observations": self.observations.to_dict(),
            "census": dict(self.census),
            "rungs": list(self.rungs),
            "aif_options": dict(self.aif_options),
            "failure": None if self.failure is None else dict(self.failure),
        }


def _streams(game: str, root_seed: int, deal: int) -> DealStreams:
    tree = block_tree(matchup_tree(root_seed, PROBE_EXPERIMENT, game), 0)
    return DealStreams(block_id=0, deal_id=deal, registry=CRNRegistry(tree), tree=tree)


def _probe_deal(
    *,
    game: str,
    spec: GameSpec,
    flattened: FlattenedEquivalent,
    rung: str,
    aif_options: Mapping[str, Any],
    deal: int,
    deals: int,
    root_seed: int,
    support: npt.NDArray[np.bool_],
    live: npt.NDArray[np.bool_],
    driver: EpisodeDriver | None,
) -> tuple[dict[str, Any] | None, list[tuple[int, ...]]]:
    """Play one probe deal; return the failure (if any) and everything published."""
    engine: EpisodeDriver = driver if driver is not None else EngineDriver(spec)
    seats = tuple(range(int(engine.n_players)))
    modality_dims = tuple(int(dim) for dim in flattened.provenance["modality_dims"])
    encoder = _PublishingEncoder(modality_dims)
    model = DiscreteModel.build(**dict(flattened.model_json), observation_encoder=encoder)
    rung_agent = cast(Agent, build(rung, model=model, **dict(aif_options)))
    recorders: list[_RecordingAgent] = [
        _RecordingAgent(
            cast(Agent, FirstLegalAgent() if (deal + seat) % 2 == 0 else LastLegalAgent())
        )
        for seat in seats[1:]
    ]
    agents: list[Agent] = [rung_agent]
    agents.extend(recorders)
    failure: dict[str, Any] | None = None
    try:
        engine.play(
            deal_id=deal,
            agents=agents,
            streams=_streams(game, root_seed, deal),
            seating=Seating(agents=seats),
        )
    except Exception as exc:  # a refusal reports the failure instead of crashing
        last = encoder.last
        row = None if last is None else joint_observation_index(list(last), modality_dims)
        failure = {
            "rung": rung,
            "deal": deal,
            "deals": int(deals),
            "root_seed": int(root_seed),
            "decisions": len(encoder.published),
            "exception": type(exc).__name__,
            "message": str(exc),
            "observation": None if last is None else list(last),
            "row": row,
            "row_support": None if row is None else int(support[row].sum()),
            "reachable_support": None if row is None else int((support[row] & live).sum()),
        }
    published = list(encoder.published)
    for recorder in recorders:
        published.extend(recorder.published)
    return failure, published


def _refusal_reason(
    *,
    game: str,
    document: str,
    census: SupportCensus,
    failure: Mapping[str, Any],
    observations: PublishedObservations,
) -> str:
    """Say what the engine published, what the reduction did with it, and the censuses."""
    support_note = (
        "whose support is empty, so no state of the declaration can produce it"
        if failure["row_support"] == 0
        else (
            f"whose {failure['row_support']} nonzero states include "
            f"{failure['reachable_support']} the reduction's own belief can reach"
        )
    )
    return (
        f"the {game} engine publishes observations the flattened reduction of "
        f"{Path(document).name} cannot consume: the {failure['rung']} rung failed on deal "
        f"{failure['deal']} of a {failure['deals']}-deal probe at root seed "
        f"{failure['root_seed']} with {failure['exception']}: {failure['message']}, at "
        f"published observation {failure['observation']} (one index per declared modality, in "
        f"the declaration's order) = joint row {failure['row']} of {census.joint_rows}, "
        f"{support_note}. Of the {census.joint_rows} joint rows, "
        f"{census.no_likelihood_rows} carry no likelihood at all under the declaration's own "
        f"joint and {census.unreachable_rows} are unreachable from its prior under its own "
        f"transitions (prior support {census.prior_states} states, {census.reachable_states} "
        f"reachable); the probe published {len(observations.tuples)} distinct observations over "
        f"its {observations.deals} deals. The refusal is at configuration time rather than "
        "match time: this declared model has no single-factor equivalent this rung can play, "
        "and a rung measured on it would not be a measurement of the declaration"
    )


def probe_flattened_consumption(
    *,
    game: str,
    spec: GameSpec,
    flattened: FlattenedEquivalent,
    rungs: Sequence[str],
    aif_options: Mapping[str, Any] | None = None,
    deals: int = DEFAULT_PROBE_DEALS,
    root_seed: int,
    driver: EpisodeDriver | None = None,
) -> FlatteningProbe:
    """Probe whether ``rungs`` can play the engine on the flattened equivalent.

    Each rung plays the seeded deals at seat 0 against trivial opponents and the
    first failure is the refusal; every observation the contract published on the
    way is in the record, so the cited tuple is one a reader can find there. A
    probe that does not refuse means every rung survived the probe's width, which
    the record states -- it is not a claim that the reduction is exact, which
    :mod:`gnn_cards.bench.flatten` already checks row by row.
    """
    if deals < 1:
        raise ValueError("a flattened-consumption probe needs at least one deal")
    options = dict(aif_options or {})
    a_joint = np.asarray(flattened.document["A"], dtype=np.float64)
    b_joint = np.asarray(flattened.document["B"], dtype=np.float64)
    prior = np.asarray(flattened.document["D"], dtype=np.float64)
    census = support_census(a_joint, b_joint, prior)
    support = a_joint > 0.0
    live = reachable_states(b_joint, prior)
    source = _INJECTED_SOURCE if driver is not None else _ENGINE_SOURCE
    document = str(flattened.provenance.get("document", flattened.provenance["name"]))
    if not rungs:
        return FlatteningProbe(
            refused=False,
            reason=None,
            observations=PublishedObservations(
                game=game,
                deals=int(deals),
                root_seed=int(root_seed),
                experiment=PROBE_EXPERIMENT,
                decisions=0,
                tuples=(),
                source=source,
            ),
            census=census.to_dict(),
            rungs=(),
            aif_options=options,
            failure=None,
            error=(
                "no active-inference rung in the roster plays the flattened model, so there "
                "was nothing to probe"
            ),
            source=source,
        )
    published: list[tuple[int, ...]] = []
    error: str | None = None
    try:
        for rung in rungs:
            for deal in range(deals):
                failure, seen = _probe_deal(
                    game=game,
                    spec=spec,
                    flattened=flattened,
                    rung=rung,
                    aif_options=options,
                    deal=deal,
                    deals=int(deals),
                    root_seed=root_seed,
                    support=support,
                    live=live,
                    driver=driver,
                )
                published.extend(seen)
                if failure is not None:
                    observations = PublishedObservations(
                        game=game,
                        deals=int(deals),
                        root_seed=int(root_seed),
                        experiment=PROBE_EXPERIMENT,
                        decisions=len(published),
                        tuples=tuple(sorted(set(published))),
                        source=source,
                    )
                    return FlatteningProbe(
                        refused=True,
                        reason=_refusal_reason(
                            game=game,
                            document=document,
                            census=census,
                            failure=failure,
                            observations=observations,
                        ),
                        observations=observations,
                        census=census.to_dict(),
                        rungs=tuple(rungs),
                        aif_options=options,
                        failure=failure,
                        source=source,
                    )
    except Exception as exc:  # an engine that will not play is the engine probe's subject
        error = f"the probe could not run: {type(exc).__name__}: {exc}"
    return FlatteningProbe(
        refused=False,
        reason=None,
        observations=PublishedObservations(
            game=game,
            deals=int(deals),
            root_seed=int(root_seed),
            experiment=PROBE_EXPERIMENT,
            decisions=len(published),
            tuples=tuple(sorted(set(published))),
            source=source,
        ),
        census=census.to_dict(),
        rungs=tuple(rungs),
        aif_options=options,
        failure=None,
        error=error,
        source=source,
    )
