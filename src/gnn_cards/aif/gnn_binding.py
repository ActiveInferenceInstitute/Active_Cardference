"""GNN binding: documents in, active inference agents and derived tensors out.

Handoff §9 and §10.5, Appendix B. Active inference agents are declared in GNN
documents; this module loads a document, derives the model it declares (see
:mod:`gnn_cards.gnn.binding` and :mod:`gnn_cards.aif.derive_ab`), renders it
with the NumPy or pymdp renderer, and exposes the result as an
:class:`gnn_cards.api.Agent`.

The document is the source of truth for structure; the game module is the
source of truth for numbers. ``load_gnn_model`` refuses a document whose
declared tensors disagree with the derivation, so a spec that drifts from the
code fails loudly instead of silently rendering a different model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from gnn_cards.aif.derive_ab import DerivationMethod
from gnn_cards.aif.derive_ab import derive_ab as _derive_ab
from gnn_cards.aif.learning import ABParameterLearning, parameter_inventory
from gnn_cards.aif.model import DerivedModel, FloatArray
from gnn_cards.aif.render_numpy import NumPyRenderer
from gnn_cards.api import (
    Abstraction,
    Action,
    Agent,
    ComputeBudget,
    GameInfo,
    LegalActions,
    ObsBatch,
    Observation,
    Policy,
    PublicOrPrivateEvent,
)
from gnn_cards.gnn.binding import binding_receipt, load_document, model_from_spec

Backend = Literal["numpy", "pymdp"]

BACKENDS: tuple[str, ...] = ("numpy", "pymdp")

#: Maps a game observation and its legal actions onto the model's observation
#: vector (one entry per modality: an index or a distribution).
ObservationEncoder = Callable[[Observation, LegalActions], Any]

#: Maps one policy's action indices onto a game action.
ActionMap = Callable[[tuple[int, ...]], Action]

#: Maps a concrete legal action to its first-step controls for this observation.
ActionEncoder = Callable[[Observation, Action], tuple[int, ...]]


class GNNBindingError(RuntimeError):
    """Raised when a document cannot be turned into a runnable agent."""


@dataclass(frozen=True, slots=True)
class Decision:
    """One active inference decision, recorded for inspection and receipts."""

    observations: tuple[Any, ...]
    posterior: tuple[FloatArray, ...]
    q_pi: FloatArray
    neg_efe: FloatArray
    action_indices: tuple[int, ...]
    policy_index: int
    prior: tuple[FloatArray, ...] = ()
    action: Action | None = None
    legal: tuple[tuple[int, Action], ...] = ()
    learning_stamp: tuple[object, int] | None = field(default=None, repr=False, compare=False)

    def to_json(self) -> dict[str, Any]:
        return {
            "observations": [
                int(value) if np.ndim(value) == 0 else np.asarray(value).tolist()
                for value in self.observations
            ],
            "prior": [np.round(np.asarray(item), 12).tolist() for item in self.prior],
            "posterior": [np.round(np.asarray(item), 12).tolist() for item in self.posterior],
            "q_pi": np.round(self.q_pi, 12).tolist(),
            "neg_efe": np.round(self.neg_efe, 12).tolist(),
            "action_indices": list(self.action_indices),
            "policy_index": self.policy_index,
            "action": self.action,
            "legal": [{"policy": policy, "action": action} for policy, action in self.legal],
        }


def load_gnn_model(
    path: str | Path,
    *,
    abstraction: Abstraction | None = None,
    opponent_policy: Policy | None = None,
    pin: str | None = None,
) -> DerivedModel:
    """Load a GNN agent document and derive the model it declares.

    ``pin`` reads the document from a pinned commit instead of the working
    tree, which is how the validator treats the committed specification.
    """

    try:
        spec = load_document(path, pin=pin)
        return model_from_spec(
            spec, abstraction=dict(abstraction or {}), opponent_policy=opponent_policy
        )
    except (OSError, ValueError) as exc:
        raise GNNBindingError(str(exc)) from exc


def load_gnn_agent(
    path: str | Path,
    game: Any,
    backend: str = "numpy",
    *,
    abstraction: Abstraction | None = None,
    opponent_policy: Policy | None = None,
    observation_encoder: ObservationEncoder | None = None,
    action_map: ActionMap | None = None,
    action_encoder: ActionEncoder | None = None,
    pin: str | None = None,
    **renderer_options: Any,
) -> Agent:
    """Appendix B entry point: render a GNN document as a playable agent.

    ``game`` is the game specification the document must declare
    (``cards:game``); a mismatch is a binding error. ``pin`` reads the document
    from a pinned commit instead of the working tree. Playing a card game needs
    the game's own observation encoding, so ``observation_encoder`` (mapping an
    :class:`~gnn_cards.api.Observation` and its legal actions to the model's
    observation vector) and an action codec are required for play. Shipped
    play profiles bind their observation and action encoders from the document.
    """

    try:
        spec = load_document(path, pin=pin)
        declared = spec.bindings.get("cards:game", "").strip()
        requested = getattr(game, "name", None) or str(game)
        if declared and requested and declared != requested:
            raise GNNBindingError(
                f"{spec.path} declares cards:game={declared!r} but {requested!r} was requested"
            )
        model = model_from_spec(
            spec, abstraction=dict(abstraction or {}), opponent_policy=opponent_policy
        )
        if spec.bindings.get("cards:profile") and action_encoder is None:
            from gnn_cards.aif.decision_models import profile_codec

            observation_encoder, action_encoder = profile_codec(declared)
    except (OSError, ValueError) as exc:
        raise GNNBindingError(str(exc)) from exc
    agent = GNNPOMDPAgent(
        model,
        backend=backend,
        observation_encoder=observation_encoder,
        action_map=action_map,
        action_encoder=action_encoder,
        renderer_options=dict(renderer_options),
    )
    agent.receipt["document"] = binding_receipt(spec, model)
    return agent


@dataclass
class GNNPOMDPAgent:
    """An active inference agent rendered from a GNN document.

    The agent keeps the posterior over hidden states between steps, so a
    sequence of ``act`` calls propagates beliefs through ``B`` exactly like a
    running agent. Everything the agent decides is recorded in :attr:`history`.
    """

    model: DerivedModel
    backend: str = "numpy"
    gamma: float = 1.0
    num_iter: int = 16
    use_utility: bool = True
    use_states_info_gain: bool = True
    observation_encoder: ObservationEncoder | None = None
    action_map: ActionMap | None = None
    action_encoder: ActionEncoder | None = None
    renderer_options: dict[str, Any] = field(default_factory=dict)
    seat: int = 0
    posterior: list[FloatArray] | None = None
    history: list[Decision] = field(default_factory=list)
    receipt: dict[str, Any] = field(default_factory=dict)
    compute_budget: ComputeBudget = field(init=False)
    learning: ABParameterLearning | None = field(
        default=None, kw_only=True, repr=False, compare=False,
    )
    _learning_episode: object = field(default_factory=object, init=False, repr=False, compare=False)
    _renderer: Any = field(default=None, repr=False, compare=False)
    _policy_table: Any = field(default=None, repr=False, compare=False)
    _policies_by_controls: dict[tuple[int, ...], list[int]] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise GNNBindingError(f"unknown backend {self.backend!r}; expected one of {BACKENDS}")
        self._policy_table = self.model.policy_table()
        self._policies_by_controls = {}
        for index in range(len(self._policy_table)):
            controls = self._policy_action_indices(index)
            self._policies_by_controls.setdefault(controls, []).append(index)
        self.compute_budget = ComputeBudget(
            wall_ms=None,
            node_expansions=self.model.n_policies() * self.model.policy_len,
            notes=f"{self.backend} renderer, {self.model.n_policies()} policies",
        )
        self._build_renderer()

    def _build_renderer(self) -> None:
        options = {
            "gamma": self.gamma,
            "num_iter": self.num_iter,
            "use_utility": self.use_utility,
            "use_states_info_gain": self.use_states_info_gain,
            **self.renderer_options,
        }
        if self.backend == "numpy":
            self._renderer = NumPyRenderer(self.model, **options)
        else:
            from gnn_cards.aif.render_pymdp import PymdpRenderer

            self._renderer = PymdpRenderer(self.model, **options)

    # ------------------------------------------------------------ model level

    @property
    def renderer(self) -> Any:
        return self._renderer

    def parameter_inventory(self) -> dict[str, Any]:
        """Count dense, fixed and learnable entries in the deployed GNN model."""

        return (self.learning.inventory() if self.learning is not None
                else parameter_inventory(self.model))

    def learning_checkpoint(self) -> dict[str, Any] | None:
        """Return completed A/B fit state, if this is a learning variant."""

        return self.learning.checkpoint() if self.learning is not None else None

    def infer(self, observations: npt.ArrayLike) -> list[FloatArray]:
        """Posterior over hidden states, propagating the previous posterior."""

        _, self.posterior = self._infer_posterior(observations)
        return self.posterior

    def _infer_posterior(
        self, observations: npt.ArrayLike
    ) -> tuple[list[FloatArray], list[FloatArray]]:
        if self.posterior is None:
            prior = self.model.prior_for(observations)
        else:
            prior = self._renderer.empirical_prior(self.last_action_indices(), self.posterior)
        posterior: list[FloatArray] = self._renderer.infer_states(observations, prior)
        return list(prior), posterior

    def last_action_indices(self) -> tuple[int, ...]:
        if not self.history:
            return tuple(0 for _ in range(self.model.n_factors))
        return self.history[-1].action_indices

    def decide(self, observations: npt.ArrayLike) -> Decision:
        """Infer states, score policies, and select the most preferred policy."""

        return self._remember(self._score(observations))

    def _score(self, observations: npt.ArrayLike) -> Decision:
        prior, posterior = self._infer_posterior(observations)
        q_pi, neg_efe = self._renderer.infer_policies(posterior)
        index = int(np.argmax(q_pi))
        entries = np.atleast_1d(np.asarray(observations, dtype=object))
        return Decision(
            observations=tuple(np.asarray(entry).tolist() for entry in entries),
            prior=tuple(np.asarray(item, dtype=np.float64) for item in prior),
            posterior=tuple(np.asarray(item, dtype=np.float64) for item in posterior),
            q_pi=np.asarray(q_pi, dtype=np.float64),
            neg_efe=np.asarray(neg_efe, dtype=np.float64),
            action_indices=self._policy_action_indices(index),
            policy_index=index,
            learning_stamp=self._learning_stamp(),
        )

    def _learning_stamp(self) -> tuple[object, int] | None:
        if self.learning is not None and self.learning.adaptive:
            return self._learning_episode, len(self.history)
        return None

    def _remember(self, decision: Decision) -> Decision:
        if decision.action is not None and self.learning is not None:
            self.learning.record(decision)
        self.posterior = list(decision.posterior)
        self.history.append(decision)
        return decision

    def _select(self, decision: Decision, policy_index: int, action: Action) -> Decision:
        return replace(
            decision,
            action_indices=self._policy_action_indices(policy_index),
            policy_index=policy_index,
            action=action,
        )

    def _policy_action_indices(self, policy_index: int) -> tuple[int, ...]:
        return tuple(int(value) for value in self._policy_table[policy_index][0])

    def ranked_policies(self, q_pi: FloatArray) -> list[int]:
        """Policy indices ordered by posterior probability, most preferred first."""

        return [int(index) for index in np.argsort(-np.asarray(q_pi), kind="stable")]

    def choose_action(self, q_pi: FloatArray, legal: LegalActions) -> Action:
        """Most preferred legal action.

        The agent walks its policies in posterior order and takes the first one
        that maps to a legal action, so an illegal favourite falls back to the
        next preference rather than to a fixed default.
        """

        _, action = self._choose_legal_policy(q_pi, legal)
        return action

    def _choose_legal_policy(self, q_pi: FloatArray, legal: LegalActions) -> tuple[int, Action]:
        if self.action_map is None:
            raise GNNBindingError(
                "playing a game needs action_map: the model's action indices are not game "
                "actions; supply the game module's decoder"
            )
        for policy_index in self.ranked_policies(q_pi):
            action = self.action_map(self._policy_action_indices(policy_index))
            if self.is_legal(action, legal):
                return policy_index, action
        raise GNNBindingError(f"no policy maps to a legal action of {legal.actions!r}")

    @staticmethod
    def is_legal(action: Action, legal: LegalActions) -> bool:
        if legal.mask is None:
            return action in legal.actions
        return any(
            candidate == action and bool(legal.mask[index])
            for index, candidate in enumerate(legal.actions)
        )

    # ---------------------------------------------------------- api.Agent

    def reset(self, seat: int, game_info: GameInfo, rng: np.random.Generator) -> None:
        """Start an episode: clear the posterior and the decision history."""

        del game_info, rng  # the GNN model is deterministic; randomness is not needed
        self.seat = int(seat)
        self.posterior = None
        self.history = []
        if self.learning is not None:
            self.learning.reset()
            self._learning_episode = object()

    def advise(self, obs: Observation, legal: LegalActions) -> Decision:
        """Score a live seat projection without advancing the belief history."""

        if self.observation_encoder is None:
            raise GNNBindingError(
                "acting needs observation_encoder: the game's observation projection must be "
                "mapped onto the model's observation vector"
            )
        score = self._score(self.observation_encoder(obs, legal))
        candidates: tuple[tuple[int, Action], ...]
        if self.action_encoder is None:
            index, action = self._choose_legal_policy(score.q_pi, legal)
            candidates = ((index, action),)
        else:
            candidates = self._encoded_candidates(obs, legal)
            index, action = max(candidates, key=lambda item: score.q_pi[item[0]])
        return self._select(replace(score, legal=candidates), index, action)

    def _encoded_candidates(
        self, obs: Observation, legal: LegalActions
    ) -> tuple[tuple[int, Action], ...]:
        encode = self.action_encoder
        assert encode is not None
        candidates: list[tuple[int, Action]] = []
        for action in legal.enabled_actions():
            controls = encode(obs, action)
            indices = self._policies_by_controls.get(controls)
            if not indices:
                raise GNNBindingError(
                    f"legal action {action!r} has no modeled control {controls!r}"
                )
            candidates.extend((index, action) for index in indices)
        return tuple(candidates)

    def commit_advice(self, decision: Decision, action: Action) -> Decision:
        """Advance belief using the modeled controls for the action actually taken."""

        stamp = self._learning_stamp()
        if stamp is not None and decision.learning_stamp != stamp:
            raise GNNBindingError("advice is stale or has already been committed")
        options = [(policy, move) for policy, move in decision.legal if move == action]
        if not options:
            raise GNNBindingError(
                "the selected action is absent from this decision's legal policies"
            )
        index, _ = max(options, key=lambda item: decision.q_pi[item[0]])
        return self._remember(self._select(decision, index, action))

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        """Encode the observation, decide, and return a legal game action."""

        decision = self.advise(obs, legal)
        action = decision.action
        assert action is not None
        self._remember(decision)
        return action

    def observe(self, event: PublicOrPrivateEvent) -> None:
        """Record an event. Beliefs are conditioned on the next observation."""

        self.receipt.setdefault("events", []).append(
            {"player": event.player, "event": repr(event.event)}
        )

    def end_episode(self, payoff: float) -> None:
        if self.learning is not None:
            model = self.learning.finish(payoff)
            if model is not self.model:
                self.model = model
                self._build_renderer()
        self.receipt.setdefault("episodes", []).append(float(payoff))

    def batch_act(self, obs: ObsBatch, legal_mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.int64]:
        """Decide for a batch of observations, one after another.

        The GNN model keeps a single posterior, so batch decisions are
        sequential and share the belief state. The returned array holds, for
        each batch entry, the index of the chosen action inside that entry's
        :class:`~gnn_cards.api.LegalActions`, which is what the engine's batched
        path consumes.
        """

        if self.observation_encoder is None:
            raise GNNBindingError(
                "batch_act needs observation_encoder: the game's observation projection must be "
                "mapped onto the model's observation vector"
            )
        mask = np.asarray(legal_mask, dtype=bool)
        n_rows = len(obs.observations)
        if mask.ndim != 2 or mask.shape[0] != n_rows or len(obs.legal) != n_rows:
            raise GNNBindingError("legal_mask must be a (batch, actions) boolean array")
        masked_actions: list[LegalActions] = []
        for legal, row in zip(obs.legal, mask, strict=True):
            width = len(legal.actions)
            if len(row) < width or row[width:].any():
                raise GNNBindingError("legal_mask must align with each row's action list")
            allowed = row[:width] if legal.mask is None else row[:width] & legal.mask
            if not allowed.any():
                raise GNNBindingError("every batch row must have at least one legal action")
            masked_actions.append(LegalActions(legal.actions, allowed))

        chosen = np.empty(n_rows, dtype=np.int64)
        for index, (observation, legal) in enumerate(
            zip(obs.observations, masked_actions, strict=True)
        ):
            action = self.act(observation, legal)
            chosen[index] = next(
                slot
                for slot, candidate in enumerate(legal.actions)
                if candidate == action and legal.mask is not None and legal.mask[slot]
            )
        return chosen


def derive_ab(
    game: Any,
    seat: int,
    abstraction: Abstraction,
    opponent_policy: Policy | None = None,
    method: DerivationMethod = "exact",
    n_samples: int = 10**6,
) -> tuple[list[npt.NDArray[Any]], list[npt.NDArray[Any]]]:
    """Appendix B ``derive_ab``: ``(A, B)`` for one seat of one game.

    ``method`` is ``"exact"`` (enumerated) or ``"mc"`` (Monte Carlo, not yet
    implemented and rejected rather than silently approximated).
    """

    return _derive_ab(game, seat, abstraction, opponent_policy, method, n_samples)


__all__ = [
    "BACKENDS",
    "ActionMap",
    "Backend",
    "Decision",
    "GNNBindingError",
    "GNNPOMDPAgent",
    "ObservationEncoder",
    "derive_ab",
    "load_gnn_agent",
    "load_gnn_model",
]
