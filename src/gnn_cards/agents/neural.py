"""A small masked neural policy trained on actual engine episodes."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from functools import lru_cache
from importlib.resources import files
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from gnn_cards.agents.rules.decision import DECISION_GAMES, action_features, softmax
from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.api import Action, ComputeBudget, GameInfo, LegalActions, Observation

FEATURE_VERSION = 1
HIDDEN = 8
_ACTION_KINDS = (
    "attack", "banker", "bet", "build", "call", "check", "discard", "double",
    "draw", "exchange", "fold", "hint", "hit", "move", "pass", "play", "player",
    "raise", "redeal", "return", "split", "stand", "surrender", "tie", "wild", "wild4",
)
_KIND_INDEX = {kind: index for index, kind in enumerate(_ACTION_KINDS)}
_FEATURES = len(_ACTION_KINDS) + 5
WEIGHT_COUNT = HIDDEN * (_FEATURES + 2)
_PAYOFF_SCALE = {"hanabi": 25, "hearts": 26, "holdem": 12, "leduc": 6, "baccarat": 8}
type Array = npt.NDArray[np.float64]


def _features(game: str, obs: Observation, actions: Sequence[Action]) -> Array:
    matrix = np.zeros((len(actions), _FEATURES), dtype=np.float64)
    for index, candidate in enumerate(action_features(game, obs, actions)):
        matrix[index, _KIND_INDEX[candidate.kind]] = 1
        matrix[index, -5:] = (candidate.score, *candidate.context)
    return matrix


def initial_weights(rng: np.random.Generator) -> Array:
    """Initialize an eight-unit MLP from the supplied training stream."""
    return rng.normal(loc=0.0, scale=0.25, size=WEIGHT_COUNT)


def _weights(values: Any) -> Array:
    weights = np.asarray(values, dtype=np.float64)
    if weights.shape != (WEIGHT_COUNT,) or not np.all(np.isfinite(weights)):
        raise ValueError("neural policy weights have an invalid shape or values")
    return weights


@lru_cache(maxsize=1)
def _checkpoint() -> tuple[Mapping[str, Any], str]:
    path = files("gnn_cards.agents").joinpath("checkpoints/decision_policies.json")
    try:
        content = path.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError("the packaged neural policy checkpoint is unavailable") from exc
    record = json.loads(content)
    if record["schema"] != 1 or record["feature_version"] != FEATURE_VERSION:
        raise ValueError("neural policy checkpoint uses an incompatible schema")
    if set(record["games"]) != set(DECISION_GAMES):
        raise ValueError("neural policy checkpoint has incomplete game coverage")
    return record, hashlib.sha256(content).hexdigest()


def checkpoint_identity(game: str) -> dict[str, Any]:
    """Return the trained game configuration and immutable checkpoint identity."""
    record, digest = _checkpoint()
    game_record = record["games"][game]
    return {
        "sha256": digest,
        "feature_version": record["feature_version"],
        "training_seed": record["root_seed"],
        "episodes": game_record["episodes"],
        "seat_counts": game_record["seat_counts"],
        "opponents": record["opponents"],
    }


def _progress(game: str, obs: Observation) -> float:
    """Observed progress bonus for sparse cooperative and solitaire returns."""
    if game == "hanabi":
        return float(obs.visible["score"]) / 25
    if game == "klondike":
        covered = cast(int, sum(column["face_down_count"] for column in obs.visible["tableau"]))
        return 0.65 * float(obs.visible["foundation_count"]) / 52 + 0.35 * (1 - covered / 21)
    return 0.0


class NeuralPolicyAgent(FirstLegalAgent):
    """Softmax over legal-action MLP logits, with frozen packaged weights by default.

    The separate training mode uses REINFORCE and one running baseline per
    game. The training target is clipped normalized payoff plus an explicit
    observation-derived progress bonus in Hanabi and Klondike.
    """

    compute_budget = ComputeBudget(wall_ms=25, notes="eight-unit action-scoring neural policy")

    def __init__(
        self, *, training_weights: Array | None = None,
        evaluation_weights: Sequence[float] | Array | None = None,
    ) -> None:
        super().__init__("neural-rl")
        if training_weights is not None and evaluation_weights is not None:
            raise ValueError("choose training weights or a frozen evaluation checkpoint")
        self._training = training_weights is not None
        self.uses_packaged_checkpoint = training_weights is None and evaluation_weights is None
        if evaluation_weights is not None:
            self.weights = _weights(evaluation_weights).copy()
            self.weights.flags.writeable = False
        else:
            self.weights = _weights(training_weights).copy() if self._training else np.empty(0)
        self._gradient: list[Array] = []
        self._baseline = 0.0
        self.updates = 0

    def reset(self, seat: int, game_info: GameInfo, rng: object) -> None:
        self.game = game_info.name
        self.rng = cast(np.random.Generator, rng)
        self._gradient.clear()
        self._progress = 0.0
        if self.uses_packaged_checkpoint:
            record, _ = _checkpoint()
            try:
                trained = record["games"][self.game]
            except KeyError as exc:
                raise ValueError(f"{self.game} has no trained neural decision policy") from exc
            if game_info.n_players not in trained["seat_counts"] or trained["updates"] < 1:
                raise ValueError("checkpoint lacks a trained policy for this configuration")
            self.weights = _weights(trained["weights"])

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        actions = legal.enabled_actions()
        if self._training:
            self._progress = max(self._progress, _progress(self.game, obs))
        if len(actions) == 1:
            return actions[0]
        design = _features(self.game, obs, actions)
        w1 = self.weights[:HIDDEN * _FEATURES].reshape(_FEATURES, HIDDEN)
        bias = self.weights[HIDDEN * _FEATURES:-HIDDEN]
        w2 = self.weights[-HIDDEN:]
        hidden = np.tanh(design @ w1 + bias)
        probabilities = softmax(hidden @ w2)
        selected = int(self.rng.choice(len(actions), p=probabilities))
        if self._training:
            delta = -probabilities
            delta[selected] += 1
            back = delta[:, None] * w2 * (1 - hidden**2)
            self._gradient.append(np.concatenate(((design.T @ back).ravel(),
                                                   back.sum(axis=0), hidden.T @ delta)))
        return actions[selected]

    def end_episode(self, payoff: float) -> None:
        if self._training and self._gradient:
            target = float(np.clip(payoff / _PAYOFF_SCALE.get(self.game, 2), -1, 1))
            target += 0.45 * self._progress
            advantage = target - self._baseline
            self._baseline += 0.08 * advantage
            adjustment = 0.12 * advantage * np.mean(self._gradient, axis=0)
            self.weights += adjustment
            self.updates += int(np.any(adjustment))
        self._gradient.clear()
