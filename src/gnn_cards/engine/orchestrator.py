"""L3 thin orchestrator.

Handoff §7.2. The orchestrator targets < 1,500 LOC and does only: load deck and
game spec; run the phase machine; compute legal actions via hooks; apply ops;
emit observations; call agents; accumulate payoffs; write the log. All game
knowledge lives in specs and hooks.

Determinism: every episode is addressed by ``deal_id``. Deck randomness comes
from ``CRNRegistry.deck(deal_id)``, in-game chance from
``CRNRegistry.stream(deal_id, "chance")``, and each seat's private agent stream
from ``CRNRegistry.agent(deal_id, seat)``. Streams are key-addressed, so the
same deal id always yields the same episode regardless of call order, and two
agents in the same deal never share a stream.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from gnn_cards.api import (
    Action,
    Agent,
    BatchResult,
    EpisodeResult,
    GameInfo,
    LegalActions,
    Observation,
    PublicOrPrivateEvent,
)
from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.log import Event, EventLog
from gnn_cards.core.rng import CRNRegistry, SeedTree
from gnn_cards.core.zones import State, Zone
from gnn_cards.engine.hooks import (
    HOOK_METHODS,
    ComputeBudgetError,
    EngineError,
    EpisodeStepLimitError,
    GameHooks,
    HookContractError,
)
from gnn_cards.engine.legal import legal_actions, require_legal
from gnn_cards.engine.phases import Phase, PhaseMachine
from gnn_cards.engine.replay import LOG_KEY, log_digest, replay_result, state_digest
from gnn_cards.engine.scoring import settle

DEFAULT_MAX_STEPS = 100_000


def _resolve_deck(game: Any) -> tuple[DeckSpec, str]:
    deck = getattr(game, "deck", None)
    if isinstance(deck, DeckSpec):
        return deck, deck.name
    if isinstance(deck, str) and deck:
        return load_deck(deck), deck
    raise EngineError(f"game {getattr(game, 'name', '?')!r} declares no usable deck: {deck!r}")


def _resolve_zones(game: Any) -> tuple[Zone, ...]:
    raw = getattr(game, "zones", None)
    if raw is None:
        return ()
    zones: list[Zone] = []
    for item in raw:
        if isinstance(item, Zone):
            zones.append(item)
        elif hasattr(item, "to_zone"):
            zones.append(item.to_zone())
        else:
            raise EngineError(f"cannot read zone declaration {item!r}")
    return tuple(zones)


def _resolve_phases(game: Any) -> PhaseMachine | None:
    raw = getattr(game, "phases", None)
    if raw is None:
        return None
    phases = tuple(raw)
    if not phases:
        return None
    if all(isinstance(phase, Phase) for phase in phases):
        return PhaseMachine(phases)
    return PhaseMachine.from_records([dict(phase) for phase in phases])


def _require_deal_id(deal_id: Any) -> int:
    if isinstance(deal_id, bool) or not isinstance(deal_id, (int, np.integer)):
        raise EngineError(f"deal_id must be an int, got {deal_id!r}")
    value = int(deal_id)
    if value < 0:
        raise EngineError(f"deal_id must be non-negative, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class EpisodeDecision:
    """A paused decision exposing only the selected seat's information."""

    observation: Observation
    legal: LegalActions
    phase: str | None
    events: tuple[Mapping[str, Any], ...]
    automatic: bool = False


type InteractiveEpisode = Generator[EpisodeDecision, Action, tuple[EpisodeResult, State, EventLog]]


class Orchestrator:
    """Run episodes of one game with one agent per seat.

    By default, a decision without game-supplied history receives the seat's
    projected log so far. Set ``perfect_recall=False`` to use the hook's
    observation as returned. Streaming is controlled separately.
    """

    def __init__(
        self,
        game: Any,
        agents: Sequence[Agent],
        seeds: SeedTree,
        *,
        hooks: GameHooks | None = None,
        record_log: bool = True,
        record_seed: bool = True,
        stream_events: bool = True,
        perfect_recall: bool = True,
        enforce_budget: bool = False,
        max_steps: int | None = None,
    ) -> None:
        self.game = game
        self.agents = tuple(agents)
        self.seeds = seeds
        self.record_log = bool(record_log)
        self.record_seed = bool(record_seed)
        self.stream_events = bool(stream_events)
        self.perfect_recall = bool(perfect_recall)
        self.enforce_budget = bool(enforce_budget)
        n_players = int(game.n_players)
        if n_players < 1:
            raise EngineError(f"game {getattr(game, 'name', '?')!r} declares n_players={n_players}")
        if len(self.agents) != n_players:
            raise ValueError(
                f"one agent is required per seat: got {len(self.agents)} agents "
                f"for {n_players} seats"
            )
        resolved = hooks if hooks is not None else getattr(game, "hooks", None)
        if resolved is None:
            raise EngineError(
                "the game spec exposes no hooks; load games with gnn_cards.games.load_game "
                "or pass hooks=<GameHooks>"
            )
        missing = [name for name in HOOK_METHODS if not callable(getattr(resolved, name, None))]
        if missing:
            raise HookContractError(
                f"game {game.name!r} exposes {resolved!r} as hooks, which has no "
                f"{missing}; a game spec must carry a hook object, not a module path. "
                "Load games with gnn_cards.games.load_game so the hook module is resolved."
            )
        self.hooks: GameHooks = resolved
        hook_players = int(getattr(self.hooks, "n_players", n_players))
        if hook_players != n_players:
            raise HookContractError(
                f"hooks declare {hook_players} seats but the game declares {n_players}"
            )
        hook_name = str(getattr(self.hooks, "name", ""))
        if hook_name and hook_name != str(getattr(game, "name", hook_name)):
            raise HookContractError(
                f"hooks are for {hook_name!r} but the game is {getattr(game, 'name', '?')!r}"
            )
        self.deck, self.deck_name = _resolve_deck(game)
        self.zones = _resolve_zones(game)
        self.phases = _resolve_phases(game)
        self.registry = CRNRegistry(seeds)
        params = dict(getattr(game, "params", {}) or {})
        rules = dict(getattr(game, "rules", {}) or {})
        self.game_info = GameInfo(
            name=str(game.name),
            n_players=n_players,
            deck=self.deck_name,
            params=params,
            rules=rules,
        )
        declared = params.get("max_steps")
        self.max_steps = int(max_steps if max_steps is not None else declared or DEFAULT_MAX_STEPS)
        if self.max_steps < 1:
            raise ValueError("max_steps must be positive")

    # -- public API ---------------------------------------------------------

    def initial_state(self) -> State:
        """Return the declared opening state before ``setup`` runs.

        Every declared zone is present with its declared cards. A game that
        wants the full deck in a shoe declares that zone pre-filled; the
        event log's initial snapshot then captures the undealt deck, which is
        what replay folds ``setup``'s events onto.
        """
        zones = {zone.id: zone for zone in self.zones}
        return State(deck=self.deck, zones=zones, n_players=self.game_info.n_players)

    def play_episode(self, deal_id: int) -> EpisodeResult:
        """Play one episode identified by ``deal_id``."""
        result, _, _ = self.run_episode(deal_id)
        return result

    def run_episode(self, deal_id: int) -> tuple[EpisodeResult, State, EventLog]:
        """Play one episode and also return its final state and event log."""
        deal = _require_deal_id(deal_id)
        episode = self._run_episode(deal)
        try:
            next(episode)
        except StopIteration as stop:
            result: tuple[EpisodeResult, State, EventLog] = stop.value
            return result
        raise RuntimeError("an autonomous episode paused for a decision")

    def interactive_episode(
        self, deal_id: int, *, seat: int, pause_automatic: bool = False
    ) -> InteractiveEpisode:
        """Run one episode, accepting actions via send() for the selected seat.

        Use one orchestrator per active episode. The selected seat's agent still
        receives lifecycle callbacks. The generator's return value contains the
        full server-side result, state, and replay log. With
        ``pause_automatic``, sending ``"advance"`` at an automatic pause resumes
        one chance transition. These pacing pauses carry no action history
        and leave engine decision counts and replay unchanged.
        """
        if type(seat) is not int or not 0 <= seat < len(self.agents):
            raise ValueError("interactive seat must be a valid seat index")
        return self._run_episode(
            _require_deal_id(deal_id), interactive_seat=seat, pause_automatic=pause_automatic
        )

    def _run_episode(
        self, deal: int, *, interactive_seat: int | None = None, pause_automatic: bool = False
    ) -> InteractiveEpisode:
        hooks = self.hooks
        for seat_index, agent in enumerate(self.agents):
            agent.reset(seat_index, self.game_info, self.registry.agent(deal, seat_index))

        state = self.initial_state()
        log = EventLog.begin(state)
        state, events = self._checked(hooks.setup(state, self.registry.deck(deal), deal))
        log = log.append(events)
        self._notify(log.events[-len(events) :] if events else ())

        chance_rng = self.registry.stream(deal, "chance")
        if self.phases is not None:
            self.phases.reset()
        steps = 0
        decisions = 0
        while not hooks.is_terminal(state):
            steps += 1
            if steps > self.max_steps:
                raise EpisodeStepLimitError(
                    f"{self.game_info.name} deal {deal} exceeded {self.max_steps} steps"
                )
            phase = self._track_phase(state)
            seat = hooks.actor(state)
            if seat is None:
                if pause_automatic and interactive_seat is not None:
                    pacing = LegalActions(("advance",))
                    observation = hooks.observation(state, interactive_seat)
                    action = yield EpisodeDecision(observation, pacing, phase, (), automatic=True)
                    require_legal(action, pacing, seat=interactive_seat, phase=phase)
                state, events = self._checked(hooks.auto_step(state, chance_rng))
            else:
                if (
                    isinstance(seat, bool)
                    or not isinstance(seat, int)
                    or not 0 <= seat < len(self.agents)
                ):
                    raise HookContractError(f"{hooks.name}: actor() returned invalid seat {seat!r}")
                decisions += 1
                legal = legal_actions(state, seat, hooks)
                observation = hooks.observation(state, seat)
                history = (
                    log.for_player(seat)
                    if seat == interactive_seat or (self.perfect_recall and not observation.history)
                    else ()
                )
                if self.perfect_recall and not observation.history:
                    observation = replace(observation, history=history)
                if seat == interactive_seat:
                    client_legal = legal if legal.mask is None else replace(
                        legal, mask=legal.mask.copy()
                    )
                    action = yield EpisodeDecision(observation, client_legal, phase, history)
                else:
                    started = time.perf_counter() if self.enforce_budget else 0.0
                    action = self.agents[seat].act(observation, legal)
                    if self.enforce_budget:
                        self._check_budget(seat, (time.perf_counter() - started) * 1000.0)
                require_legal(action, legal, seat=seat, phase=phase)
                state, events = self._checked(hooks.apply(state, seat, action, chance_rng))
            log = log.append(events)
            self._notify(log.events[-len(events) :] if events else ())

        payoffs = settle(state, hooks)
        for seat, agent in enumerate(self.agents):
            agent.end_episode(payoffs[seat])
        metadata = self._metadata(state, log, steps=steps, decisions=decisions)
        result = EpisodeResult(
            deal_id=deal,
            payoffs=payoffs,
            events=tuple(log.events),
            metadata=metadata,
        )
        return result, state, log

    def play_batch(self, deal_ids: npt.NDArray[np.int64] | Sequence[int]) -> BatchResult:
        """Play a batch of episodes, one ``deal_id`` per episode.

        The batch path is sequential over deal ids on purpose: corpora are
        compared by identical deck orders, so episodes must not interleave
        streams. Parallel execution belongs to ``gnn_cards.parallel``.
        """
        ids = [_require_deal_id(deal_id) for deal_id in deal_ids]
        episodes: list[EpisodeResult] = []
        totals: dict[int, float] = {}
        digest = hashlib.sha256()
        for deal in ids:
            result, _, _ = self.run_episode(deal)
            episodes.append(result)
            for seat, payoff in result.payoffs.items():
                totals[seat] = totals.get(seat, 0.0) + float(payoff)
            digest.update(str(result.metadata.get("log_digest", "")).encode("utf-8"))
        metadata: dict[str, Any] = {
            "game": self.game_info.name,
            "deck": self.deck_name,
            "n_episodes": len(episodes),
            "payoff_totals": totals,
            "batch_digest": digest.hexdigest(),
        }
        if self.record_seed:
            metadata["seeds"] = self.seeds.manifest()
        return BatchResult(episodes=tuple(episodes), metadata=metadata)

    def replay(self, result: EpisodeResult) -> State:
        """Reconstruct the final state of a recorded episode."""
        return replay_result(result, self.deck)

    # -- internals ----------------------------------------------------------

    def _metadata(
        self, state: State, log: EventLog, *, steps: int, decisions: int
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "game": self.game_info.name,
            "deck": self.deck_name,
            "n_players": self.game_info.n_players,
            "n_events": len(log),
            "steps": steps,
            "decisions": decisions,
            "state_digest": state_digest(state),
            "phases": self.phases.names if self.phases is not None else (),
        }
        if self.record_log:
            text = log.to_json()
            metadata[LOG_KEY] = text
            metadata["log_digest"] = log_digest(text)
        if self.record_seed:
            metadata["seeds"] = self.seeds.manifest()
        return metadata

    def _track_phase(self, state: State) -> str | None:
        """Position the phase machine on the hook's current phase."""
        reader = getattr(self.hooks, "phase", None)
        raw: Any = reader(state) if callable(reader) else None
        if raw is None:
            return None
        if not isinstance(raw, str):
            raise HookContractError(
                f"{self.hooks.name}: phase() must return str | None, got {type(raw).__name__}"
            )
        name = raw
        if self.phases is None:
            raise HookContractError(f"{self.hooks.name}: hook reports phases but declared none")
        if not self.phases.has(name):
            raise HookContractError(
                f"{self.hooks.name}: hook reports undeclared phase {name!r}; "
                f"declared: {self.phases.names}"
            )
        self.phases.goto(name)
        return name

    @staticmethod
    def _checked(value: Any) -> tuple[State, list[Event]]:
        if not isinstance(value, tuple) or len(value) != 2:
            raise HookContractError(
                f"hooks must return (state, events), got {type(value).__name__}"
            )
        state, events = value
        if not isinstance(state, State):
            raise HookContractError(f"hooks returned {type(state).__name__} instead of State")
        return state, list(events)

    @staticmethod
    def _observe(agent: Agent, event: PublicOrPrivateEvent) -> None:
        observer = getattr(agent, "observe", None)
        if callable(observer):
            observer(event)

    def _notify(self, events: Iterable[Event]) -> None:
        """Stream projected events to the agents that are entitled to see them."""
        if not self.stream_events:
            return
        for event in events:
            for agent in self.agents:
                self._observe(agent, PublicOrPrivateEvent(event=event.projection(event.public)))
            for player, body in sorted(event.private.items()):
                if 0 <= player < len(self.agents):
                    self._observe(
                        self.agents[player],
                        PublicOrPrivateEvent(event=event.projection(body), player=player),
                    )

    def _check_budget(self, seat: int, elapsed_ms: float) -> None:
        budget = getattr(self.agents[seat], "compute_budget", None)
        limit = getattr(budget, "wall_ms", None)
        if limit is not None and elapsed_ms > float(limit):
            raise ComputeBudgetError(
                f"seat {seat} took {elapsed_ms:.1f} ms for one decision, "
                f"budget {float(limit):.1f} ms"
            )
