"""L4 active-inference agent driven by the GNN specification layer.

Handoff §8.2, §8.3, and §10. The agent is deliberately *model-driven*: it owns
no card-game rules. It receives a discrete generative model

* ``A`` -- likelihood ``P(o | s)``, shape ``(n_observations, n_states)``;
* ``B`` -- transitions ``P(s' | s, u)``, shape ``(n_states, n_states, n_actions)``;
* ``C`` -- raw log preferences over observations, shape ``(n_observations,)``;
* ``D`` -- initial state prior, shape ``(n_states,)``;
* ``E`` -- optional policy prior over actions, shape ``(n_actions,)``;

and selects actions by minimising expected free energy (EFE):

.. math::

    G(a) = D_{KL}[Q(o'|a) \\| \\tilde P(o')] + E_{Q(s'|a)}[H[P(o'|s')]]

The first term is risk, the second ambiguity. ``epistemic=False`` keeps only
risk (the "pragmatic" ablation); ``epistemic=True`` is the full EFE. The policy
distribution is ``softmax(-gamma * G)`` over the legal action subset, or a
deterministic argmin when ``deterministic=True``.

Where the model comes from is outside this module: ``A``/``B`` are produced by
the GNN/AIF derivation layer (``gnn_cards.aif``) or supplied by a benchmark
fixture. :meth:`ActiveInferenceAgent.from_gnn` reads the document through
``gnn_cards.spec`` so that ``C``, ``D``, and binding parameters (for example
``cards:C_source=payoff_to_logpref(beta=1.0)``) come from the specification
rather than from hand-written Python. The agent does not derive ``A``/``B``;
when they are absent it raises an explicit error rather than inventing a model.

Scope note: rungs 1 and 2 of the §8.3 ablation ladder are exact here (``epistemic``
selects pragmatic-only or full one-step EFE). Rungs 3 and 4 are Dirichlet learning
of ``A`` and ``B`` from belief-weighted counts (``learn_a``, ``learn_b``). Rung 5 is
``sophisticated=True``: the planner branches on the observations the model predicts
and recurses into the agent's own posterior updates, so it values information a
future observation would reveal; it is exhaustive over a declared node cap, with no
rollouts and no anytime budget. Rung 7 is the bounded exhaustive lookahead
(``horizon``), which propagates the belief without sampling observations. Rung 6 is
reported as not implemented by :func:`ladder_status` rather than approximated.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from gnn_cards.api import (
    Action,
    ComputeBudget,
    GameInfo,
    LegalActions,
    ObsBatch,
    Observation,
    PublicOrPrivateEvent,
)
from gnn_cards.spec import read_gnn

ArrayF = npt.NDArray[np.float64]
ArrayI = npt.NDArray[np.int64]
ArrayB = npt.NDArray[np.bool_]

_STOCHASTIC_TOL = 1e-8
_BETA_RE = re.compile(r"beta\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


def _as_array(value: Sequence[float] | ArrayF, *, name: str, ndim: int) -> ArrayF:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _normalize_columns(matrix: ArrayF, *, name: str) -> ArrayF:
    """Return ``matrix`` with each column scaled to sum to one."""
    if np.any(matrix < 0.0):
        raise ValueError(f"{name} contains negative probabilities")
    totals = matrix.sum(axis=0)
    if np.any(totals <= 0.0):
        raise ValueError(f"{name} has an all-zero column")
    return matrix / totals


def _softmax(values: ArrayF) -> ArrayF:
    shifted = values - np.max(values)
    exponentials = np.exp(shifted)
    total = float(exponentials.sum())
    if total <= 0.0 or not np.isfinite(total):
        raise ValueError("softmax overflow or underflow")
    return exponentials / total


def _kl_divergence(p: ArrayF, q: ArrayF) -> float:
    """KL(p || q) with the 0 log 0 = 0 convention."""
    mask = p > 0.0
    if not np.any(mask):
        return 0.0
    safe_q = np.clip(q[mask], 1e-300, None)
    return float(np.sum(p[mask] * (np.log(p[mask]) - np.log(safe_q))))


def _state_entropies(likelihood: ArrayF) -> ArrayF:
    """Per-state entropy ``H[P(o|s)]`` for each column of ``A``."""
    safe = np.clip(likelihood, 1e-300, None)
    return -np.sum(likelihood * np.log(safe), axis=0)


def default_observation_encoder(obs: Observation) -> int:
    """Read ``model_observation_index`` from the observation projections.

    Games and fixtures that bind an AIF model must expose the discrete
    observation index under this key in ``obs.private`` or ``obs.visible``.
    """
    for container in (obs.private, obs.visible):
        value = container.get("model_observation_index")
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    raise KeyError(
        "observation has no integer 'model_observation_index' in private or visible projection"
    )


@dataclass(frozen=True, slots=True, eq=False)
class DiscreteModel:
    """A finite POMDP in the standard A/B/C/D/E parameterisation.

    ``C`` holds raw log preferences; the agent multiplies by ``beta`` before
    forming the preferred-observation distribution. ``A`` columns and ``B``
    columns for each action are normalised by :meth:`build`; direct construction
    validates that they already sum to one.

    ``observation_encoder`` maps an :class:`Observation` to a row index of ``A``.
    ``action_encoder`` maps an :class:`Action` to a column index of ``B``; when
    omitted the agent matches the action against ``action_names``.
    """

    A: ArrayF
    B: ArrayF
    C: ArrayF
    D: ArrayF
    action_names: tuple[str, ...]
    name: str = "discrete-model"
    observation_encoder: Callable[[Observation], int] = default_observation_encoder
    action_encoder: Callable[[Action], int] | None = None
    E: ArrayF | None = None
    #: Positional action axis: action ``i`` is the *i-th legal action* at this
    #: decision, not a fixed action named ``action_names[i]``. This is the
    #: convention a declared GNN model uses -- its control axis indexes the
    #: decision's canonical action table -- so a flattened single-factor model
    #: keeps the same semantics. ``action_names`` stays as the label of each
    #: position and is not used for matching. Mutually exclusive with
    #: ``action_encoder``. See ``gnn_cards.bench.flatten``.
    positional_actions: bool = False

    def __post_init__(self) -> None:
        likelihood = _as_array(self.A, name="A", ndim=2)
        transitions = _as_array(self.B, name="B", ndim=3)
        preferences = _as_array(self.C, name="C", ndim=1)
        prior = _as_array(self.D, name="D", ndim=1)
        if self.positional_actions and self.action_encoder is not None:
            raise ValueError("positional_actions and action_encoder are mutually exclusive")
        n_observations, n_states = likelihood.shape
        if not n_observations or not n_states or not self.action_names:
            raise ValueError("the model needs at least one observation, state, and action")
        if transitions.shape[0] != n_states or transitions.shape[1] != n_states:
            raise ValueError("B must have shape (n_states, n_states, n_actions)")
        if transitions.shape[2] != len(self.action_names):
            raise ValueError("B action axis must match action_names")
        if preferences.shape != (n_observations,):
            raise ValueError("C must have one entry per observation")
        if prior.shape != (n_states,):
            raise ValueError("D must have one entry per state")
        if np.any(prior < 0.0) or not np.isclose(prior.sum(), 1.0, atol=_STOCHASTIC_TOL):
            raise ValueError("D must be nonnegative and sum to one")
        if np.any(likelihood < 0.0) or not np.allclose(
            likelihood.sum(axis=0), 1.0, atol=_STOCHASTIC_TOL
        ):
            raise ValueError("A columns must be nonnegative and sum to one")
        if np.any(transitions < 0.0) or not np.allclose(
            transitions.sum(axis=0), 1.0, atol=_STOCHASTIC_TOL
        ):
            raise ValueError("B columns must be nonnegative and sum to one for each action")
        if self.E is not None:
            policy_prior = _as_array(self.E, name="E", ndim=1)
            if policy_prior.shape != (len(self.action_names),):
                raise ValueError("E must have one entry per action")
            if np.any(policy_prior < 0.0) or not np.isclose(
                policy_prior.sum(), 1.0, atol=_STOCHASTIC_TOL
            ):
                raise ValueError("E must be nonnegative and sum to one")

    @classmethod
    def build(
        cls,
        *,
        A: Sequence[float] | ArrayF,
        B: Sequence[float] | ArrayF,
        C: Sequence[float] | ArrayF,
        D: Sequence[float] | ArrayF,
        action_names: Sequence[str],
        name: str = "discrete-model",
        observation_encoder: Callable[[Observation], int] = default_observation_encoder,
        action_encoder: Callable[[Action], int] | None = None,
        E: Sequence[float] | ArrayF | None = None,
        positional_actions: bool = False,
    ) -> DiscreteModel:
        """Normalise a model's stochastic axes and validate its shapes."""
        likelihood = _normalize_columns(_as_array(A, name="A", ndim=2), name="A")
        transitions = _normalize_columns(_as_array(B, name="B", ndim=3), name="B")
        prior = _normalize_columns(_as_array(D, name="D", ndim=1), name="D")
        policy_prior: ArrayF | None = None
        if E is not None:
            policy_prior = _normalize_columns(_as_array(E, name="E", ndim=1), name="E")
        return cls(
            A=likelihood,
            B=transitions,
            C=_as_array(C, name="C", ndim=1),
            D=prior,
            action_names=tuple(action_names),
            name=name,
            observation_encoder=observation_encoder,
            action_encoder=action_encoder,
            E=policy_prior,
            positional_actions=bool(positional_actions),
        )

    @property
    def n_observations(self) -> int:
        return int(self.A.shape[0])

    @property
    def n_states(self) -> int:
        return int(self.A.shape[1])

    @property
    def n_actions(self) -> int:
        return len(self.action_names)


class PlanTooLargeError(ValueError):
    """Raised when a lookahead would exceed the declared node cap."""


class DirichletLearner:
    """Dirichlet learning of the likelihood and transition matrices (§8.3 rungs 3-4).

    Counts start from a prior centred on the supplied model with total mass
    ``prior_strength`` per column, so the posterior mean equals the supplied
    matrix until data arrives. Every update weights a state by the agent's
    *filtered belief* rather than by an observed state, because hidden states are
    not observable in a POMDP; a count attributed to a state is therefore the
    belief that the state was occupied.

    The likelihood update adds the filtered posterior to column ``o`` of the
    counts. The transition update adds the one-step filtered transition
    posterior

    .. math::

        \\xi(s, s') \\propto q_{t-1}(s) \\, B(s'|s,a_{t-1}) \\, A(o_t|s'),

    normalised to sum to one, which is the online (filtering) approximation to
    the Baum-Welch update: no backward pass over future observations, so the
    attributions are one step staler than in full EM. Learning persists across
    :meth:`ActiveInferenceAgent.reset` so counts accumulate over duplicate deals;
    :meth:`forget` returns to the prior.
    """

    __slots__ = ("_prior_A", "_prior_B", "counts_A", "counts_B", "learn_a", "learn_b")

    def __init__(
        self,
        model: DiscreteModel,
        *,
        learn_a: bool,
        learn_b: bool,
        prior_strength: float = 1.0,
    ) -> None:
        if not learn_a and not learn_b:
            raise ValueError("a learner must learn the likelihood, the transitions, or both")
        if prior_strength <= 0.0 or not np.isfinite(prior_strength):
            raise ValueError("prior_strength must be positive and finite")
        self.learn_a = bool(learn_a)
        self.learn_b = bool(learn_b)
        self._prior_A: ArrayF = model.A * prior_strength
        self._prior_B: ArrayF = model.B * prior_strength
        self.counts_A: ArrayF = self._prior_A.copy()
        self.counts_B: ArrayF = self._prior_B.copy()

    def forget(self) -> None:
        """Return the counts to the prior."""
        self.counts_A = self._prior_A.copy()
        self.counts_B = self._prior_B.copy()

    def observe_observation(self, belief: ArrayF, observation_index: int) -> None:
        """Weight the likelihood counts for one observation by ``belief``.

        ``A[o, s]`` puts the distribution over observations in the *rows* of a
        column, so the evidence for observation ``o`` is a row update: state ``s``
        gains the belief that it was occupied.
        """
        if self.learn_a:
            self.counts_A[observation_index, :] += belief

    def observe_transition(
        self,
        belief_before: ArrayF,
        action: int,
        likelihood_row: ArrayF,
        model: DiscreteModel,
    ) -> None:
        """Add the filtered transition posterior for the step just completed.

        The joint is built as ``[s, s']`` and transposed on the way in, because
        ``B[s', s, u]`` puts the distribution over successors in the rows of a
        column.
        """
        if not self.learn_b:
            return
        joint = belief_before[:, None] * model.B[:, :, action].T * likelihood_row[None, :]
        total = float(joint.sum())
        if total > 0.0:
            self.counts_B[:, :, action] += joint.T / total

    def likelihood(self) -> ArrayF:
        """Posterior-mean likelihood matrix (columns sum to one)."""
        return self.counts_A / self.counts_A.sum(axis=0)

    def transitions(self) -> ArrayF:
        """Posterior-mean transition tensor (columns sum to one per action)."""
        return self.counts_B / self.counts_B.sum(axis=0)

    def update_model(self, model: DiscreteModel) -> DiscreteModel:
        """Return ``model`` with the learned axes substituted for the priors."""
        return replace(model, A=self.likelihood(), B=self.transitions())


@dataclass(frozen=True, slots=True)
class LadderRung:
    """One rung of the §8.3 active-inference ablation ladder."""

    rung: int
    key: str
    title: str
    status: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rung": self.rung,
            "key": self.key,
            "title": self.title,
            "status": self.status,
            "detail": self.detail,
        }


def ladder_status() -> tuple[LadderRung, ...]:
    """Report which §8.3 ablation-ladder rungs exist, and how far they go.

    ``implemented`` means the rung is exercised by a test with a measured
    expectation; ``partial`` means a genuine but narrower mechanism; a rung that
    is not implemented is named as such instead of being approximated.
    """
    return (
        LadderRung(
            1,
            "aif-pragmatic",
            "risk only (expected utility)",
            "implemented",
            "ActiveInferenceAgent(epistemic=False): G = risk; the softmax over "
            "actions with gamma = 1 is the risk-sensitive Bayesian decision rule.",
        ),
        LadderRung(
            2,
            "aif-full",
            "risk + ambiguity",
            "implemented",
            "ActiveInferenceAgent(epistemic=True): G = risk + ambiguity, with the "
            "ambiguity term the expected entropy of the predicted observation.",
        ),
        LadderRung(
            3,
            "aif-learn-a",
            "Dirichlet learning of the likelihood",
            "implemented",
            "learn_a=True: belief-weighted counts over A, posterior mean used from "
            "the next decision on; convergence is tested against a known matrix.",
        ),
        LadderRung(
            4,
            "aif-learn-b",
            "Dirichlet learning of the transitions",
            "implemented",
            "learn_b=True: the filtered transition posterior updates the counts "
            "over B (online EM without a backward pass).",
        ),
        LadderRung(
            5,
            "aif-si",
            "sophisticated inference",
            "implemented",
            "sophisticated=True plans through the agent's own future beliefs: it "
            "branches on the observations the model predicts and recurses into its "
            "own posterior updates, so a plan can pay for information a future "
            "observation would reveal. Measured on a fixture where the one-step and "
            "belief-propagating planners commit blind and only the "
            "observation-conditioned planner probes first. It is exhaustive and "
            "depth-limited rather than sampled: no rollouts, no anytime budget, and "
            "the node cap is a hard error.",
        ),
        LadderRung(
            6,
            "aif-hier",
            "hierarchical models",
            "not-implemented",
            "not implemented: no session-level type over hand-level states.",
        ),
        LadderRung(
            7,
            "aif-tree-search",
            "search over policies",
            "partial",
            "horizon=k enumerates legal action sequences with belief propagation "
            "and a declared node cap, so it is exact for small models; it does not "
            "sample, has no anytime budget, and is not MCTS.",
        ),
    )


class ActiveInferenceAgent:
    """Select legal actions by expected free energy over a discrete model."""

    compute_budget = ComputeBudget(
        wall_ms=5.0, notes="one-step EFE; A/B/C/D supplied by the model layer"
    )

    def __init__(
        self,
        model: DiscreteModel,
        *,
        beta: float = 1.0,
        gamma: float = 1.0,
        epistemic: bool = True,
        deterministic: bool = False,
        horizon: int = 1,
        sophisticated: bool = False,
        learn_a: bool = False,
        learn_b: bool = False,
        prior_strength: float = 1.0,
        max_plan_nodes: int = 4096,
        name: str | None = None,
    ) -> None:
        if beta <= 0.0:
            raise ValueError("beta must be positive")
        if gamma < 0.0:
            raise ValueError("gamma must be non-negative")
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        if max_plan_nodes < 1:
            raise ValueError("max_plan_nodes must be positive")
        self.model = model
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.epistemic = bool(epistemic)
        self.deterministic = bool(deterministic)
        self.horizon = int(horizon)
        self.sophisticated = bool(sophisticated)
        self.max_plan_nodes = int(max_plan_nodes)
        self.learn_a = bool(learn_a)
        self.learn_b = bool(learn_b)
        self._learner: DirichletLearner | None = None
        if learn_a or learn_b:
            self._learner = DirichletLearner(
                model, learn_a=learn_a, learn_b=learn_b, prior_strength=prior_strength
            )
        self.name = name or self._default_name()
        self.compute_budget = ComputeBudget(wall_ms=5.0 * self.horizon, notes=self._budget_notes())
        self._rng: np.random.Generator | None = None
        self._belief: ArrayF = model.D.copy()
        self._last_action: int | None = None
        self._pending_transition: tuple[ArrayF, int] | None = None
        self._decision_count = 0
        self._episode_count = 0

    def _budget_notes(self) -> str:
        """Describe the declared compute budget for the receipt."""
        if self.horizon > 1:
            scope = f"horizon-{self.horizon} EFE lookahead"
            if self.sophisticated:
                scope += " through the agent's own future beliefs"
        else:
            scope = "one-step EFE"
        learning = "; Dirichlet learning enabled" if self._learner is not None else ""
        return f"{scope}; A/B/C/D supplied by the model layer{learning}"

    def _default_name(self) -> str:
        learned = None
        if self._learner is not None:
            learned = "ab" if self.learn_a and self.learn_b else ("a" if self.learn_a else "b")
        if self.horizon > 1:
            planned = f"si{self.horizon}" if self.sophisticated else f"plan{self.horizon}"
            if learned is not None:
                return f"aif-learn-{learned}-{planned}"
            return f"aif-{planned}"
        if learned is not None:
            return f"aif-learn-{learned}"
        return "aif-full" if self.epistemic else "aif-pragmatic"

    def reset(self, seat: int, game_info: GameInfo, rng: np.random.Generator) -> None:
        """Reset the belief to ``D`` and store the seat's RNG stream.

        Learned counts are deliberately *not* reset: the harness resets every seat
        at the start of each episode, and an agent that learns must carry what it
        learned across episodes. Use :meth:`forget` to return to the prior.
        """
        _ = (seat, game_info)
        self._rng = rng
        self._belief = self.model.D.copy()
        self._last_action = None
        self._pending_transition = None
        self._decision_count = 0
        self._episode_count += 1

    def forget(self) -> None:
        """Return learned counts to the prior, keeping beliefs and RNG."""
        if self._learner is not None:
            self._learner.forget()

    @property
    def learner(self) -> DirichletLearner | None:
        """The Dirichlet learner, or ``None`` when this agent does not learn."""
        return self._learner

    def _encode_action(self, action: Action) -> int:
        encoder = self.model.action_encoder
        if encoder is not None:
            index = int(encoder(action))
        else:
            try:
                index = self.model.action_names.index(str(action))
            except ValueError as exc:
                raise KeyError(
                    f"action {action!r} is not in model action_names {self.model.action_names!r}"
                ) from exc
        if not 0 <= index < self.model.n_actions:
            raise IndexError(f"encoded action index {index} outside model action axis")
        return index

    def _posterior(self, observation_index: int, prior: ArrayF) -> ArrayF:
        likelihood: ArrayF = np.asarray(self.model.A[observation_index], dtype=np.float64)
        posterior: ArrayF = prior * likelihood
        total = float(posterior.sum())
        if total <= 0.0:
            raise ValueError("observation has zero likelihood under the current belief")
        normalised: ArrayF = posterior / total
        return normalised

    def _predict(self, belief: ArrayF, action: int) -> ArrayF:
        """One-step prediction ``B[:, :, action] @ belief``, normalised."""
        predicted: ArrayF = self.model.B[:, :, action] @ belief
        total = float(predicted.sum())
        if total <= 0.0:
            raise ValueError("action has zero-probability transitions under the current belief")
        normalised: ArrayF = predicted / total
        return normalised

    def _expected_free_energy(self, belief: ArrayF, action_indices: Sequence[int]) -> ArrayF:
        """Return one-step EFE for each requested action index."""
        preferences = _softmax(self.beta * self.model.C)
        entropies = _state_entropies(self.model.A)
        scores = np.empty(len(action_indices), dtype=np.float64)
        for position, action in enumerate(action_indices):
            predicted_states = self._predict(belief, action)
            predicted_observations = self.model.A @ predicted_states
            risk = _kl_divergence(predicted_observations, preferences)
            ambiguity = float(predicted_states @ entropies)
            scores[position] = risk + (ambiguity if self.epistemic else 0.0)
        return scores

    def _plan_value(
        self,
        belief: ArrayF,
        legal_indices: Sequence[int],
        depth: int,
        nodes: list[int],
    ) -> float:
        """Best continuation value of ``depth`` further steps from ``belief``."""
        if depth <= 0:
            return 0.0
        best = float("inf")
        for action in legal_indices:
            nodes[0] += 1
            self._check_plan_cap(nodes, len(legal_indices))
            step = float(self._expected_free_energy(belief, [action])[0])
            continuation = self._plan_value(
                self._predict(belief, action), legal_indices, depth - 1, nodes
            )
            best = min(best, step + continuation)
        return best

    def _plan_scores(self, belief: ArrayF, legal_indices: Sequence[int]) -> ArrayF:
        """Score legal actions by this agent's horizon and planner.

        ``horizon == 1`` returns the one-step EFE unchanged. Above one, an action
        is scored by the sum of the per-step EFE along the best continuation:

        * the default planner propagates the belief the plan predicts, so later
          terms are evaluated under the belief this plan implies and no
          observations are sampled;
        * ``sophisticated=True`` instead branches on the observations the model
          predicts, recursing into the agent's own posterior updates. Later terms
          are then evaluated under the beliefs the agent would actually hold, so
          the plan is conditioned on its own future inference and can pay for
          information that only a future observation would reveal.
        """
        if self.horizon <= 1:
            return self._expected_free_energy(belief, legal_indices)
        planner = self._sophisticated_scores if self.sophisticated else self._belief_scores
        return planner(belief, legal_indices)

    def _belief_scores(self, belief: ArrayF, legal_indices: Sequence[int]) -> ArrayF:
        """Plan scores with the belief propagated along the plan."""
        nodes = [0]
        scores = np.empty(len(legal_indices), dtype=np.float64)
        for position, action in enumerate(legal_indices):
            nodes[0] += 1
            self._check_plan_cap(nodes, len(legal_indices))
            step = float(self._expected_free_energy(belief, [action])[0])
            continuation = self._plan_value(
                self._predict(belief, action), legal_indices, self.horizon - 1, nodes
            )
            scores[position] = step + continuation
        return scores

    def _sophisticated_scores(self, belief: ArrayF, legal_indices: Sequence[int]) -> ArrayF:
        """Plan scores through the agent's own future beliefs, one branch per observation."""
        nodes = [0]
        scores = np.empty(len(legal_indices), dtype=np.float64)
        for position, action in enumerate(legal_indices):
            nodes[0] += 1
            self._check_plan_cap(nodes, len(legal_indices))
            step = float(self._expected_free_energy(belief, [action])[0])
            scores[position] = step + self._observation_value(
                self._predict(belief, action), legal_indices, self.horizon - 1, nodes
            )
        return scores

    def _observation_value(
        self,
        predicted: ArrayF,
        legal_indices: Sequence[int],
        depth: int,
        nodes: list[int],
    ) -> float:
        """Expectation over observations of the best plan of ``depth`` further steps.

        ``depth`` counts actions still to be chosen, so the branch it hands to
        :meth:`_branch_value` may still choose all of them; the observation
        between them is what the sophisticated planner accounts for.
        """
        if depth <= 0:
            return 0.0
        expected_observations = self.model.A @ predicted
        total = 0.0
        for index in range(self.model.n_observations):
            probability = float(expected_observations[index])
            if probability <= 0.0:
                continue
            nodes[0] += 1
            self._check_plan_cap(nodes, len(legal_indices))
            branch = self._posterior(index, predicted)
            total += probability * self._branch_value(branch, legal_indices, depth, nodes)
        return total

    def _branch_value(
        self,
        branch: ArrayF,
        legal_indices: Sequence[int],
        depth: int,
        nodes: list[int],
    ) -> float:
        """Best plan value from a belief the agent would hold after one observation.

        Chooses ``depth`` actions counted from here: the step this node takes plus
        what :meth:`_observation_value` finds after the observation that follows it.
        """
        if depth <= 0:
            return 0.0
        best = float("inf")
        for action in legal_indices:
            nodes[0] += 1
            self._check_plan_cap(nodes, len(legal_indices))
            step = float(self._expected_free_energy(branch, [action])[0])
            continuation = self._observation_value(
                self._predict(branch, action), legal_indices, depth - 1, nodes
            )
            best = min(best, step + continuation)
        return best

    def _check_plan_cap(self, nodes: list[int], breadth: int) -> None:
        if nodes[0] > self.max_plan_nodes:
            raise PlanTooLargeError(
                f"horizon {self.horizon} over {breadth} legal actions exceeds "
                f"max_plan_nodes={self.max_plan_nodes}; raise the cap or lower the horizon"
            )

    def _select(self, scores: ArrayF, legal_indices: Sequence[int]) -> int:
        if self.deterministic or self.gamma == 0.0 or not np.isfinite(self.gamma):
            return legal_indices[int(np.argmin(scores))]
        probabilities = _softmax(-self.gamma * scores)
        if self._rng is None:
            raise RuntimeError("reset() must be called before act()")
        draw = float(self._rng.random())
        cumulative = np.cumsum(probabilities)
        position = int(np.searchsorted(cumulative, draw, side="right"))
        position = min(position, len(legal_indices) - 1)
        return legal_indices[position]

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        """Update beliefs, learn if enabled, score legal actions, return one action.

        Learning runs before scoring: the observation arrives, the counts for the
        step just completed are updated (transition posterior first, because it
        needs the *pre*-update likelihood), and the posterior-mean model is what
        scores this decision. The order is documented because it is observable in
        the first decision after a reset: counts carry over, beliefs do not.
        """
        if self._rng is None:
            raise RuntimeError("reset() must be called before act()")
        observation_index = int(self.model.observation_encoder(obs))
        if not 0 <= observation_index < self.model.n_observations:
            raise IndexError(f"encoded observation index {observation_index} outside A rows")
        legal_by_index: dict[int, Action] = {}
        for position, action in enumerate(legal.actions):
            if legal.mask is not None and not legal.mask[position]:
                continue
            index = position if self.model.positional_actions else self._encode_action(action)
            if index >= self.model.n_actions:
                raise ValueError("legal action position is outside the model action axis")
            legal_by_index.setdefault(index, action)
        if not legal_by_index:
            raise ValueError("at least one action must be legal")
        prior = self._belief
        if self._learner is not None:
            likelihood_row = np.asarray(self.model.A[observation_index], dtype=np.float64)
            if self._pending_transition is not None:
                belief_before, action_before = self._pending_transition
                self._learner.observe_transition(
                    belief_before, action_before, likelihood_row, self.model
                )
            self.model = self._learner.update_model(self.model)
            self._pending_transition = None
        legal_indices = list(legal_by_index)
        posterior = self._posterior(observation_index, prior)
        if self._learner is not None:
            self._learner.observe_observation(posterior, observation_index)
            self.model = self._learner.update_model(self.model)
        scores = self._plan_scores(posterior, legal_indices)
        chosen = self._select(scores, legal_indices)
        self._belief = self._predict(posterior, chosen)
        if self._learner is not None:
            self._pending_transition = (posterior, chosen)
        self._last_action = chosen
        self._decision_count += 1
        return legal_by_index[chosen]

    def batch_act(self, obs: ObsBatch, legal_mask: ArrayB) -> ArrayI:
        """Vectorised one-step EFE over independent rows.

        Each row's belief starts from ``D``; use :meth:`act` when a row needs the
        filtered belief from earlier decisions. ``legal_mask`` has shape
        ``(n_rows, n_actions)`` and must select at least one action per row. The
        return value indexes the model action axis, not the per-row legal list.

        The batched path is one-step and stateless: it does not plan over a
        horizon and does not update learned counts, and raises instead of
        pretending otherwise.
        """
        if self.horizon > 1:
            raise NotImplementedError("batch_act is one-step; use act() for horizon > 1")
        if self._learner is not None:
            raise NotImplementedError("batch_act does not learn; use act() when learning is on")
        if self.model.positional_actions:
            raise NotImplementedError(
                "batch_act indexes the model action axis directly, which a positional model "
                "defines per decision instead; use act()"
            )
        if self._rng is None:
            raise RuntimeError("reset() must be called before batch_act()")
        mask = np.asarray(legal_mask, dtype=bool)
        n_rows = len(obs.observations)
        if mask.shape != (n_rows, self.model.n_actions):
            raise ValueError("legal_mask must have shape (n_rows, n_actions)")
        if n_rows == 0:
            return np.empty(0, dtype=np.int64)
        if not np.all(mask.any(axis=1)):
            raise ValueError("every row must have at least one legal action")
        indices = np.array(
            [int(self.model.observation_encoder(item)) for item in obs.observations],
            dtype=np.int64,
        )
        if np.any(indices < 0) or np.any(indices >= self.model.n_observations):
            raise IndexError("encoded observation index outside A rows")
        beliefs = np.tile(self.model.D, (n_rows, 1))
        beliefs = beliefs * self.model.A[indices]
        totals = beliefs.sum(axis=1, keepdims=True)
        if np.any(totals <= 0.0):
            raise ValueError("observation has zero likelihood under the current belief")
        beliefs = beliefs / totals
        preferences = np.clip(_softmax(self.beta * self.model.C), 1e-300, None)
        entropies = _state_entropies(self.model.A)
        scores = np.empty((n_rows, self.model.n_actions), dtype=np.float64)
        for action in range(self.model.n_actions):
            predicted_states = np.einsum("ij,bj->bi", self.model.B[:, :, action], beliefs)
            predicted_states = predicted_states / predicted_states.sum(axis=1, keepdims=True)
            predicted_observations = np.einsum("ij,bj->bi", self.model.A, predicted_states)
            safe = np.clip(predicted_observations, 1e-300, None)
            kl = np.sum(predicted_observations * (np.log(safe) - np.log(preferences)), axis=1)
            ambiguity = np.einsum("bi,i->b", predicted_states, entropies)
            scores[:, action] = kl + (ambiguity if self.epistemic else 0.0)
        scores = np.where(mask, scores, np.inf)
        if self.deterministic or self.gamma == 0.0 or not np.isfinite(self.gamma):
            self._decision_count += n_rows
            return np.argmin(scores, axis=1).astype(np.int64)
        shifted = -self.gamma * scores
        shifted = np.where(mask, shifted, -np.inf)
        shifted = shifted - shifted.max(axis=1, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
        draws = self._rng.random(n_rows)
        cumulative = np.cumsum(probabilities, axis=1)
        last_legal = self.model.n_actions - 1 - np.argmax(mask[:, ::-1], axis=1)
        choices = np.minimum((cumulative <= draws[:, None]).sum(axis=1), last_legal)
        self._decision_count += n_rows
        return choices.astype(np.int64)

    def observe(self, event: PublicOrPrivateEvent) -> None:
        """The model-driven agent reads observations through ``act``."""
        _ = event

    def end_episode(self, payoff: float) -> None:
        """Count the episode; Dirichlet learning does not use the payoff.

        The reward signal here is visitation, not payoff: counts already carry the
        evidence from every decision. A payoff-conditioned variant would be a
        different rung (model-based reinforcement learning) and is not claimed.
        """
        _ = payoff

    @property
    def episode_count(self) -> int:
        """Episodes since construction, including the current one."""
        return self._episode_count

    @classmethod
    def from_gnn(
        cls,
        path: str,
        *,
        A: Sequence[float] | ArrayF,
        B: Sequence[float] | ArrayF,
        action_names: Sequence[str],
        beta: float | None = None,
        gamma: float = 1.0,
        epistemic: bool = True,
        deterministic: bool = False,
        horizon: int = 1,
        sophisticated: bool = False,
        learn_a: bool = False,
        learn_b: bool = False,
        prior_strength: float = 1.0,
        max_plan_nodes: int = 4096,
        name: str | None = None,
    ) -> ActiveInferenceAgent:
        """Build an agent from a GNN document plus externally derived A/B.

        The document supplies ``C`` (first ``C_*`` parameter) and ``D`` (first
        ``D_*`` parameter) when present, and ``beta`` from a ``beta=...`` token in
        the ``CardGameBinding`` section when ``beta`` is not passed. ``A`` and
        ``B`` must be supplied: deriving them from game rules belongs to the
        GNN/AIF layer, and this agent refuses to guess.
        """
        document = read_gnn(path)
        preferences: ArrayF | None = None
        prior: ArrayF | None = None
        for key, value in document.parameters.items():
            if key.startswith("C_") and preferences is None:
                preferences = np.asarray(value, dtype=np.float64)
            if key.startswith("D_") and prior is None:
                prior = np.asarray(value, dtype=np.float64)
        binding_beta: float | None = None
        for binding_key, binding_value in document.bindings.items():
            if binding_key.endswith("beta") or "beta=" in binding_value:
                match = _BETA_RE.search(binding_value)
                if match is not None:
                    binding_beta = float(match.group(1))
                    break
        if binding_beta is not None:
            resolved_beta = binding_beta
        elif beta is not None:
            resolved_beta = beta
        else:
            resolved_beta = 1.0
        if preferences is None:
            raise ValueError(f"{path} has no C_* log-preference parameter; supply C explicitly")
        if prior is None:
            raise ValueError(f"{path} has no D_* prior parameter; supply D explicitly")
        model = DiscreteModel.build(
            A=A,
            B=B,
            C=preferences,
            D=prior,
            action_names=action_names,
            name=document.model_name or "gnn-model",
        )
        return cls(
            model,
            beta=resolved_beta,
            gamma=gamma,
            epistemic=epistemic,
            deterministic=deterministic,
            horizon=horizon,
            sophisticated=sophisticated,
            learn_a=learn_a,
            learn_b=learn_b,
            prior_strength=prior_strength,
            max_plan_nodes=max_plan_nodes,
            name=name or (document.model_name or "aif-gnn"),
        )

    @property
    def decision_count(self) -> int:
        """Number of decisions this agent has made since reset."""
        return self._decision_count
