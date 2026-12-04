"""Bounded in-memory sessions for the local card table."""

from __future__ import annotations

import secrets
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

import numpy as np

from gnn_cards.agents import registry
from gnn_cards.aif import build_game_gnn_agent
from gnn_cards.aif.gnn_binding import Decision, GNNPOMDPAgent
from gnn_cards.api import Action, Agent, EpisodeResult, Observation
from gnn_cards.catalog import Catalog, GameEntry, build_catalog
from gnn_cards.core.log import EventLog
from gnn_cards.core.rng import SeedTree
from gnn_cards.core.zones import State
from gnn_cards.dashboard.live_inference import decision_view
from gnn_cards.dashboard.presentation import faces, table_view
from gnn_cards.dashboard.strategy import PokerHeuristic
from gnn_cards.engine import EpisodeDecision, Orchestrator
from gnn_cards.games import load_game

_MAX_SESSIONS: Final = 32
_SESSION_SECONDS: Final = 30 * 60
_MAX_STEPS: Final = 1024
_MAX_BATCH: Final = 32
_GAME_LABELS: Final = {
    "war": ("War", "Automatic battle", "Advance battles and watch the two piles change."),
    "hearts": ("Hearts", "Four-seat trick-taking", "Pass cards and avoid penalty tricks."),
    "klondike": ("Klondike", "Solo draw-one", "Build four foundations from the tableau."),
    "hanabi": ("Hanabi", "Cooperative fireworks", "Clue partners and build the five fireworks."),
    "uno": ("UNO", "Classic single round", "Match the discard and empty your hand."),
    "blackjack": ("Blackjack", "Six-deck S17", "Play hands against a common dealer."),
    "baccarat": ("Baccarat", "Punto Banco", "Choose a wager before the shared coup."),
    "draw5": ("Five-card Draw", "Heads-up fixed-limit", "Bet, exchange cards, then bet again."),
    "holdem": (
        "Texas Hold'em", "Heads-up fixed-limit", "Bet across four community-card streets.",
    ),
    "kuhn": ("Kuhn Poker", "Heads-up toy poker", "One private rank and a single betting round."),
    "leduc": (
        "Leduc Poker", "Heads-up fixed-limit",
        "Bet before and after the board card.",
    ),
}
_MODES: Final = {
    "war": "automatic", "klondike": "solo", "hanabi": "cooperative",
    "blackjack": "shared-dealer", "baccarat": "shared-coup",
}
_GNN_MODES: Final[dict[str, Literal["fixed", "a", "b", "ab"]]] = {
    "gnn": "fixed", "gnn-learn-a": "a", "gnn-learn-b": "b", "gnn-learn-ab": "ab",
}
_STRATEGIES: Final = {
    "blackjack-basic": ("Basic strategy", "Uses the six-deck basic-strategy table."),
    "blackjack-hilo": ("Hi-Lo", "Uses visible cards and count-based strategy deviations."),
    "baccarat-banker": ("Always Banker", "Places a Banker wager on each coup."),
    "baccarat-player": ("Always Player", "Places a Player wager on each coup."),
    "baccarat-tie": ("Always Tie", "Places a Tie wager on each coup."),
    "heuristic": ("Card-aware heuristic", "Keeps made hands and bets on visible strength."),
    "random": ("Uniform random", "Samples among enabled moves."),
    "first-legal": ("First legal", "Chooses the first move in the game's action order."),
    "last-legal": ("Last legal", "Chooses the last move in the game's action order."),
    "gnn": ("GNN active inference", "Runs the game's shipped play model in this seat."),
    "gnn-learn-a": ("GNN · Learn A", "Learns observation likelihoods from completed deals."),
    "gnn-learn-b": ("GNN · Learn B", "Learns state transitions from completed deals."),
    "gnn-learn-ab": ("GNN · Learn A + B", "Learns likelihoods and transitions after each deal."),
    "rule-informed": ("Rule-informed heuristic", "Ranks legal moves using the seat's information."),
    "rule-stochastic": ("Stochastic heuristic", "Samples from rule-informed action scores."),
    "neural-rl": ("Neural RL", "Scores legal moves with the shipped trained neural policy."),
}
_ACTION_LABELS: Final = {
    "bet": "Bet",
    "call": "Call",
    "check": "Check",
    "fold": "Fold",
    "pass": "Pass",
    "raise": "Raise",
}


class TableError(ValueError):
    """A safe, user-readable request failure."""

    def __init__(
        self, message: str, *, status: int = 400, table: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.table = table


def _strategies_for(game: str) -> tuple[str, ...]:
    if _MODES.get(game) in ("automatic", "solo"):
        return ()
    special = {
        "heuristic": {"holdem", "draw5"},
        "blackjack-basic": {"blackjack"},
        "blackjack-hilo": {"blackjack"},
        "baccarat-banker": {"baccarat"},
        "baccarat-player": {"baccarat"},
        "baccarat-tie": {"baccarat"},
    }
    return tuple(name for name in _STRATEGIES if name not in special or game in special[name])


def _build_gnn(
    strategy: str, game: str, seat: int, players: int, checkpoint: dict[str, Any] | None,
) -> GNNPOMDPAgent:
    return build_game_gnn_agent(
        game, seat=seat, players=players, learning=_GNN_MODES[strategy],
        checkpoint=checkpoint, adapt_checkpoint=checkpoint is not None,
    )


def _build_agent(
    strategy: str, game: str, seat: int, players: int, checkpoint: dict[str, Any] | None,
) -> Agent:
    if strategy == "heuristic":
        return PokerHeuristic()
    if strategy in _GNN_MODES:
        return _build_gnn(strategy, game, seat, players, checkpoint)
    return cast(Agent, registry.build(strategy))


def _timeline(events: Sequence[Mapping[str, Any]], obs: Observation) -> list[str]:
    rows: list[str] = []
    for event in events:
        seat = event.get("seat")
        if type(seat) is not int:
            action = event.get("action")
            label = event.get("label")
            if isinstance(action, str) and isinstance(label, str):
                rows.append(f"You · {label}")
            continue
        who = "You" if seat == obs.player else f"Seat {seat + 1}"
        if isinstance(action := event.get("action"), str):
            rows.append(f"{who} · {action.capitalize()}")
        elif (
            event.get("op") == "hearts_play"
            and isinstance(card := event.get("card"), Mapping)
        ):
            rendered = faces(card)
            if rendered:
                face = rendered[0]
                rows.append(f"{who} · Played {face['rank']}{face.get('suit', '')}")
        elif type(count := event.get("draw_count")) is int:
            rows.append(f"{who} · Drew {count}" if count else f"{who} · Stood pat")
    if not rows:
        public_history = obs.visible.get("history", ())
        if isinstance(public_history, (tuple, list)):
            rows = [
                _ACTION_LABELS[action] for action in public_history
                if isinstance(action, str) and action in _ACTION_LABELS
            ]
    return rows[-12:]


@dataclass(frozen=True, slots=True)
class _Finished:
    observation: Observation
    phase: str | None
    events: tuple[Mapping[str, Any], ...]
    payoff: float


class TableSession:
    """One suspended engine episode. Only snapshot() crosses the HTTP boundary."""

    def __init__(
        self, game: str, strategy: str, seed: SeedTree, deal: int,
        *, roster: tuple[str | None, ...], seat: int, advisor: str = "gnn",
        checkpoints: Mapping[int, dict[str, Any]] | None = None,
    ) -> None:
        self.game = game
        self.strategy = strategy
        self.seat = seat
        self.roster = roster
        self.mode = _MODES.get(game, "competitive")
        self.advisor = None if self.mode == "automatic" else advisor
        self.revision = 0
        self.id = secrets.token_urlsafe(24)
        self.expires = time.monotonic() + _SESSION_SECONDS
        loaded = load_game(game, players=len(roster))
        automatic = self.mode == "automatic"
        checkpoints = {} if checkpoints is None else checkpoints
        self._advisor = None if automatic else _build_gnn(
            advisor, game, seat, loaded.n_players, checkpoints.get(seat),
        )
        # The declared arrays the advisor started from, so the table can show
        # how far completed deals have moved the fitted families.
        self._declared = None if self._advisor is None or self._advisor.learning is None else (
            build_game_gnn_agent(game, seat=seat, players=loaded.n_players).model
        )
        self._advice: Decision | None = None
        self._analysis: dict[str, Any] | None = None
        self._choices: list[dict[str, Any]] = []
        agents = tuple(
            self._advisor if index == seat and self._advisor is not None
            else _build_agent(peer or "first-legal", game, index, loaded.n_players,
                              checkpoints.get(index))
            for index, peer in enumerate(roster)
        )
        max_steps = loaded.params["max_battles"] if automatic else _MAX_STEPS
        self._engine = Orchestrator(loaded, agents, seed, max_steps=max_steps)
        self._episode = self._engine.interactive_episode(deal, seat=seat, pause_automatic=automatic)
        self._turn: EpisodeDecision | _Finished
        try:
            self._turn = next(self._episode)
        except StopIteration as stop:
            self._settled(stop.value)
        self._prepare_advice()

    def _parameter_change(self) -> dict[str, float | None] | None:
        """Total absolute change of the advisor's A and B from the declared arrays.

        ``None`` for a family the advisor does not fit; the whole value is
        ``None`` for the fixed profile and for automatic games.
        """
        if self._advisor is None or self._advisor.learning is None or self._declared is None:
            return None
        fitted, declared = self._advisor.model, self._declared
        mode = self._advisor.learning.mode
        return {
            family.lower(): float(sum(
                np.abs(np.asarray(now) - np.asarray(then)).sum()
                for now, then in zip(
                    getattr(fitted, family), getattr(declared, family), strict=True,
                )
            )) if family.lower() in mode else None
            for family in ("A", "B")
        }

    def completed_checkpoints(self) -> dict[int, dict[str, Any]]:
        """Copy learned parameters only from a completed local deal."""
        if not isinstance(self._turn, _Finished):
            return {}
        checkpoints: dict[int, dict[str, Any]] = {}
        for index, agent in enumerate(self._engine.agents):
            if isinstance(agent, GNNPOMDPAgent):
                checkpoint = agent.learning_checkpoint()
                if checkpoint is not None:
                    checkpoints[index] = checkpoint
        return checkpoints

    def _prepare_advice(self) -> None:
        if self._advisor is None or not isinstance(self._turn, EpisodeDecision):
            return
        current = self._turn
        self._advice = self._advisor.advise(current.observation, current.legal)
        self._analysis = decision_view(self.game, self._advisor, self._advice, current.observation)
        self._analysis.update(
            decision=len(self._advisor.history) + 1,
            phase=current.phase,
            prior_source="previous action transition" if self._advisor.history else "initial prior",
        )

    def _settled(self, outcome: tuple[EpisodeResult, State, EventLog]) -> None:
        result, state, log = outcome
        hooks = self._engine.hooks
        self._turn = _Finished(
            hooks.observation(state, self.seat),
            hooks.phase(state),
            () if self.mode == "automatic" else log.for_player(self.seat),
            result.payoffs[self.seat],
        )

    def advance(self, revision: int, action: Action, *, steps: int = 1) -> dict[str, Any]:
        if type(revision) is not int or revision != self.revision:
            raise TableError(
                "The hand has advanced. Check the current moves.",
                status=409,
                table=self.snapshot(),
            )
        if isinstance(self._turn, _Finished):
            raise TableError("This hand is finished.", status=409, table=self.snapshot())
        if type(action) not in (int, str) or action not in self._turn.legal.enabled_actions():
            raise TableError("That move is unavailable at this decision.")
        if type(steps) is not int or not 1 <= steps <= _MAX_BATCH:
            raise TableError(f"Advance between 1 and {_MAX_BATCH} automatic battles.")
        if steps != 1 and not self._turn.automatic:
            raise TableError("Only automatic battles can advance in batches.")
        if self._advisor is not None and self._advice is not None:
            applied = self._advisor.commit_advice(self._advice, action)
            assert self._analysis is not None
            chosen = next(
                row for row in self._analysis["candidates"]
                if row["action"] == action and row["policy"] == applied.policy_index
            )
            choice = {
                "decision": self._analysis["decision"], "phase": self._turn.phase,
                "label": chosen["label"], "policy": applied.policy_index,
            }
            self._choices = [*self._choices, choice][-8:]
            self._analysis = self._analysis | {
                "applied_action": chosen["label"], "applied_policy": applied.policy_index,
            }
            self._advice = None
        try:
            for _ in range(steps):
                turn = self._episode.send(action)
                self._turn = turn
                if not turn.automatic:
                    break
        except StopIteration as stop:
            self._settled(stop.value)
        self._prepare_advice()
        self.revision += 1
        self.expires = time.monotonic() + _SESSION_SECONDS
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        current = self._turn
        obs = current.observation
        visible = obs.visible
        shown = visible.get("shown_hands")
        finished = isinstance(current, _Finished)
        payoff = current.payoff if isinstance(current, _Finished) else None
        contributions = visible.get("contributions", ())
        legal = [] if isinstance(current, _Finished) else list(current.legal.enabled_actions())
        learning = self._advisor.learning if self._advisor is not None else None
        return {
            "id": self.id,
            "game": self.game,
            "strategy": self.strategy,
            "advisor": self.advisor,
            "advisor_training_deals": learning.episodes if learning is not None else None,
            "advisor_parameter_change": self._parameter_change(),
            "seat": self.seat,
            "revision": self.revision,
            "phase": current.phase,
            "mode": self.mode,
            "players": len(self.roster),
            "roster": self.roster,
            "automatic": isinstance(current, EpisodeDecision) and current.automatic,
            **table_view(self.game, obs, payoff),
            "board": faces(visible.get("board")),
            "opponent": faces(shown.get(1 - self.seat)) if isinstance(shown, Mapping) else [],
            "contributions": list(contributions),
            "to_call": visible.get("to_call"),
            "button": visible.get("button"),
            "timeline": _timeline(current.events, obs),
            "analysis": self._analysis,
            "analysis_choices": self._choices,
            "legal": legal,
            "payoff": payoff,
            "finished": finished,
        }

    def close(self) -> None:
        self._episode.close()


class TableStore:
    """Build public metadata once and expire sessions lazily on table requests."""

    def __init__(self, *, seed: int | None = None, catalog: Catalog | None = None) -> None:
        self.catalog = catalog if catalog is not None else build_catalog()
        self._enabled_games = {game.name: game for game in self.catalog.games if game.playable}
        self._seed = SeedTree(root_seed=seed if seed is not None else secrets.randbits(128))
        self._next_deal = 0
        self._sessions: dict[str, TableSession] = {}

    def metadata(self) -> dict[str, Any]:
        games = []
        for game in self.catalog.games:
            interactive = game.name in self._enabled_games
            label, variant, summary = _GAME_LABELS.get(game.name, (game.label, "", ""))
            games.append({
                "name": game.name,
                "deck": game.deck,
                "playable": game.playable,
                "status": game.status,
                "label": label,
                "variant": variant,
                "summary": summary,
                "interactive": interactive,
                "mode": _MODES.get(game.name, "competitive"),
                "model_id": f"{game.name}-play" if interactive and game.name != "war" else None,
                "players_default": game.declared_players,
                "players_min": game.players_min,
                "players_max": game.players_max,
                "strategies": list(_strategies_for(game.name)) if interactive else [],
                "advisors": list(_GNN_MODES) if interactive and game.name != "war" else [],
            })
        return {
            "games": games,
            "decks": [
                {"recipe": deck.recipe, "n_instances": deck.n_instances}
                for deck in self.catalog.decks
            ],
            "strategies": [
                {"id": name, "label": label, "description": description}
                for name, (label, description) in _STRATEGIES.items()
            ],
        }

    def _prune(self) -> None:
        now = time.monotonic()
        for key in [key for key, table in self._sessions.items() if table.expires <= now]:
            self._sessions.pop(key).close()

    def start(
        self, game: str, strategy: str, replaces: str | None = None,
        *, players: int | None = None, seat: int | None = None,
        roster: Sequence[str | None] | None = None, advisor: str = "gnn",
    ) -> dict[str, Any]:
        self._prune()
        entry = self._enabled_games.get(game)
        if entry is None:
            raise TableError("Choose an available card game.")
        if advisor not in _GNN_MODES or (game == "war" and advisor != "gnn"):
            raise TableError("That advisor is unavailable for this game.")
        human, chosen = self._lineup(entry, strategy, players, seat, roster)
        if len(self._sessions) >= _MAX_SESSIONS and replaces not in self._sessions:
            raise TableError("All local tables are in use. Try again later.", status=503)
        session: TableSession | None = None
        try:
            previous = self._sessions.get(replaces) if replaces is not None else None
            checkpoints = None
            if previous is not None and (
                previous.game, previous.seat, previous.roster, previous.advisor
            ) == (game, human, chosen, advisor):
                checkpoints = previous.completed_checkpoints()
            session = TableSession(
                game, strategy, self._seed, self._next_deal, roster=chosen, seat=human,
                advisor=advisor, checkpoints=checkpoints,
            )
            view = session.snapshot()
        except Exception as exc:
            if session is not None:
                session.close()
            raise TableError("The engine could not start this table.", status=500) from exc
        self._next_deal += 1
        if replaces is not None and replaces in self._sessions:
            self._sessions.pop(replaces).close()
        self._sessions[session.id] = session
        return view

    @staticmethod
    def _lineup(
        game: GameEntry, strategy: str, players: int | None, seat: int | None,
        roster: Sequence[str | None] | None,
    ) -> tuple[int, tuple[str | None, ...]]:
        count = game.declared_players if players is None else players
        low, high = game.players_min, game.players_max
        if type(count) is not int or low is None or high is None or not low <= count <= high:
            raise TableError("Choose a supported seat count for this game.")
        human = int(strategy in _GNN_MODES) if seat is None else seat
        if type(human) is not int or not 0 <= human < count:
            raise TableError("Choose a human seat at this table.")
        available = _strategies_for(game.name)
        if strategy not in (available or ("none",)):
            raise TableError("That strategy is unavailable for this game.")
        if not available and roster is None:
            return human, (None,) * count
        chosen = tuple(
            None if index == human else strategy for index in range(count)
        ) if roster is None else tuple(roster)
        if len(chosen) != count or chosen[human] is not None:
            raise TableError("The roster must match the table and leave your seat free.")
        for index, peer in enumerate(chosen):
            if index == human:
                continue
            if peer not in (available or (None,)):
                raise TableError("Choose a supported strategy for each peer seat.")
        return human, chosen

    def act(self, table: str, revision: int, action: Action, *, steps: int = 1) -> dict[str, Any]:
        self._prune()
        session = self._sessions.get(table)
        if session is None:
            raise TableError("This hand has expired. Start a new one.", status=404)
        try:
            return session.advance(revision, action, steps=steps)
        except TableError:
            raise
        except Exception as exc:
            self._sessions.pop(table).close()
            raise TableError(
                "The engine could not finish this hand. Start a new one.", status=500
            ) from exc
