"""Seat-relative categorical GNN play profiles and their observation codecs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from gnn_cards.aif.learning import (
    DEFAULT_PRIOR_STRENGTH,
    LEARNING_MODES,
    ABParameterLearning,
    LearningMode,
)
from gnn_cards.aif.model import DerivedModel, FloatArray
from gnn_cards.aif.render_numpy import unobserved
from gnn_cards.api import Action, LegalActions, Observation
from gnn_cards.spec import GNNSpec, parse_gnn

if TYPE_CHECKING:
    from gnn_cards.aif.gnn_binding import GNNPOMDPAgent

PROFILE_VERSION = "seat-relative-forecast-v1"
_CONTEXT_LABELS = ("adverse", "balanced", "favorable")
_EVIDENCE_LABELS = ("adverse cue", "neutral cue", "favorable cue")

type DecisionObservation = tuple[int, FloatArray]
type PlayObservationEncoder = Callable[[Observation, LegalActions], DecisionObservation]
type PlayActionEncoder = Callable[[Observation, Action], tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class ControlProfile:
    """Parameters for a semantic control's forecast distribution."""

    name: str
    bias: float
    sensitivity: float = 0.7


@dataclass(frozen=True, slots=True)
class DecisionProfile:
    """Game-specific sensors and control bindings for a published play model."""

    game: str
    deck: str
    signal_name: str
    signal_labels: tuple[str, str, str]
    forecast_labels: tuple[str, str, str]
    controls: tuple[ControlProfile, ...]
    encode_context: Callable[[Observation], int]
    encode_action: Callable[[Observation, Action], tuple[str, int]]
    annotation: str

    @property
    def control_names(self) -> tuple[str, ...]:
        return tuple(control.name for control in self.controls)

    @property
    def control_labels(self) -> tuple[str, ...]:
        return tuple(
            f"{control} / {evidence}"
            for control in self.control_names for evidence in _EVIDENCE_LABELS
        )


@lru_cache(maxsize=10)
def game_play_profile(game: str) -> DecisionProfile:
    """Return the game-specific observation and action vocabulary."""

    from gnn_cards.aif.projected_decision_profiles import PROJECTED_PLAY_PROFILES
    from gnn_cards.aif.seat_decision_profiles import SEAT_PLAY_PROFILES

    if game in SEAT_PLAY_PROFILES:
        return SEAT_PLAY_PROFILES[game]
    if game in PROJECTED_PLAY_PROFILES:
        return PROJECTED_PLAY_PROFILES[game]
    raise ValueError(f"{game!r} has no player-decision play profile")


def profile_codec(game: str) -> tuple[PlayObservationEncoder, PlayActionEncoder]:
    """Encode seat-visible evidence and bind each concrete legal action to a policy."""

    profile = game_play_profile(game)
    indices = {name: index for index, name in enumerate(profile.control_names)}

    def observation(obs: Observation, legal: LegalActions) -> DecisionObservation:
        del legal
        index = profile.encode_context(obs)
        if type(index) is not int or not 0 <= index < 3:
            raise ValueError(f"{game}: context sensor emitted an invalid category {index!r}")
        return index, unobserved(3)

    def action(obs: Observation, move: Action) -> tuple[int, ...]:
        name, cue = profile.encode_action(obs, move)
        if name not in indices or type(cue) is not int or not 0 <= cue < 3:
            raise ValueError(f"{game}: no declared control for {move!r} ({name!r}, {cue!r})")
        return 0, indices[name] * 3 + cue

    return observation, action


def _declared_array(spec: GNNSpec, name: str, shape: tuple[int, ...]) -> FloatArray:
    try:
        values = np.asarray(spec.parameter(name), dtype=np.float64)
        if values.shape != shape:
            raise ValueError(f"has shape {values.shape}; expected {shape}")
        return values
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"{spec.path}: invalid play parameter {name}: {exc}") from exc


def decision_model_from_spec(spec: GNNSpec, *, policy_len: int = 1) -> DerivedModel:
    """Read a complete categorical model from the declared GNN parameters."""

    if policy_len != 1:
        raise ValueError("play profiles declare a one-step planning horizon")
    profile = game_play_profile(spec.binding("cards:game"))
    if spec.binding("cards:deck") != profile.deck:
        raise ValueError("the GNN deck and the play codec disagree")
    if spec.binding("cards:controls").split(",") != list(profile.control_names):
        raise ValueError("the GNN control order and the play codec disagree")
    n_controls = len(profile.control_labels)
    arr = _declared_array
    metadata = {
        "game": profile.game,
        "profile": PROFILE_VERSION,
        "model_id": f"{profile.game}-play",
        "scope": (
            "Seat-relative, one-step categorical forecast. The context signal uses only "
            "seat-visible evidence. Forecast transition parameters are declared assumptions."
        ),
        "axis_labels": {
            "factors": {
                "s_f0": ("Latent outlook", _CONTEXT_LABELS),
                "s_f1": ("Predicted consequence", profile.forecast_labels),
            },
            "modalities": {
                "o_m0": (profile.signal_name, profile.signal_labels),
                "o_m1": ("Predicted consequence", profile.forecast_labels),
            },
            "controls": {"u_c1": ("Move class and evidence", profile.control_labels)},
        },
    }
    return DerivedModel(
        name=spec.model_name or profile.game,
        factor_names=("s_f0", "s_f1"),
        factor_dims=(3, 3),
        modality_names=("o_m0", "o_m1"),
        modality_dims=(3, 3),
        control_names=("u_c0", "u_c1"),
        control_dims=(1, n_controls),
        a_dependencies=((0,), (1,)),
        b_dependencies=((0,), (0,)),
        A=(arr(spec, "A_m0", (3, 3)), arr(spec, "A_m1", (3, 3))),
        B=(arr(spec, "B_f0", (3, 3, 1)), arr(spec, "B_f1", (3, 3, n_controls))),
        C=(arr(spec, "C_m0", (3,)), arr(spec, "C_m1", (3,))),
        D=(arr(spec, "D_f0", (3,)), arr(spec, "D_f1", (3,))),
        E=arr(spec, "E", (n_controls,)),
        metadata=metadata,
    ).readonly()


@lru_cache(maxsize=10)
def _play_document_model(path: Path, content: bytes) -> tuple[GNNSpec, DerivedModel]:
    from gnn_cards.gnn.binding import model_from_spec

    spec = parse_gnn(content, path=path)
    return spec, model_from_spec(spec)


@lru_cache(maxsize=10)
def _declared_game(game: str) -> tuple[str, int, tuple[int, int]]:
    from gnn_cards.games import read_game_declaration

    declaration = read_game_declaration(game)
    return declaration.deck, declaration.n_players, declaration.player_bounds


def build_game_gnn_agent(
    game: str, *, seat: int, players: int | None = None, backend: str = "numpy",
    learning: LearningMode | None = None, checkpoint: Mapping[str, Any] | None = None,
    adapt_checkpoint: bool = False, prior_strength: float = DEFAULT_PRIOR_STRENGTH,
    **renderer_options: Any,
) -> GNNPOMDPAgent:
    """Bind a shipped play profile, optionally fitting A, B, or both after each episode.

    A checkpoint imports a fitted model with updates disabled by default.
    Enable ``adapt_checkpoint`` to resume its completed-episode sufficient statistics.
    """

    from gnn_cards.aif.gnn_binding import GNNPOMDPAgent
    from gnn_cards.gnn.binding import binding_receipt
    from gnn_cards.gnn.play_documents import PLAY_TEMPLATES, read_play_document

    profile = game_play_profile(game)
    deck, default, (low, high) = _declared_game(game)
    count = default if players is None else players
    if type(count) is not int or not low <= count <= high:
        raise ValueError(f"{game} does not support {count!r} seats")
    if type(seat) is not int or not 0 <= seat < count:
        raise ValueError(f"seat {seat!r} is outside the {game} table")
    if deck != profile.deck:
        raise ValueError(f"registered {game} deck {deck!r} differs from the GNN profile")
    path = PLAY_TEMPLATES[game]
    spec, model = _play_document_model(path, read_play_document(game))
    observation, action = profile_codec(game)
    mode = learning if learning is not None else (
        "fixed" if checkpoint is None else checkpoint.get("mode")
    )
    if mode not in LEARNING_MODES:
        raise ValueError(f"unknown GNN learning mode {mode!r}")
    if mode == "fixed" and checkpoint is not None:
        raise ValueError("a checkpoint requires an A/B learning variant")
    if adapt_checkpoint and checkpoint is None:
        raise ValueError("adapting a checkpoint requires a completed-episode checkpoint")
    fit = None
    if mode != "fixed":
        if backend != "numpy":
            raise ValueError("A/B learning variants use the NumPy renderer")
        if spec.sha256 is None:
            raise ValueError("A/B learning requires a source document digest")
        fit = ABParameterLearning(
            model, game=game, document_sha256=spec.sha256, mode=cast(LearningMode, mode),
            prior_strength=prior_strength, checkpoint=checkpoint, adapt_checkpoint=adapt_checkpoint,
        )
    agent = GNNPOMDPAgent(
        model if fit is None else fit.model, backend=backend, seat=seat,
        observation_encoder=observation, action_encoder=action,
        renderer_options=dict(renderer_options), learning=fit,
    )
    agent.receipt["document"] = binding_receipt(spec, model)
    agent.receipt["play_profile"] = {"model_id": f"{game}-play", "seat": seat, "players": count}
    return agent
