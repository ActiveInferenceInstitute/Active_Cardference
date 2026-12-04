"""NumPy renderer for a derived active inference model.

The renderer reimplements the pymdp 1.0.x message passing in plain NumPy so the
same model can be evaluated without JAX and compared numerically against the
pymdp renderer (handoff §9, cross-backend equivalence within ``1e-6`` in
float64). Every quantity mirrors the pinned implementation:

- fixed-point iteration exactly as ``pymdp.algos.run_factorized_fpi`` (single
  factor models take the exact one-pass update; multi-factor models iterate
  ``num_iter`` mean-field sweeps),
- expected free energy as ``compute_neg_efe_policy``: per timestep
  ``neg_efe += info_gain + utility`` with
  ``info_gain = H[qo] - E_qs[H[A]]`` and ``utility = qo . C``,
- policy posterior ``softmax(gamma * neg_efe + log E)``,
- the same ``eps`` clipping floor and softmax normalization as JAX, so both
  renderers agree to floating point noise rather than to a modeling choice.

``C`` is a log-preference vector, so the renderer never normalizes it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from gnn_cards.aif.model import DerivedModel, FloatArray, IntArray

# JAX's float64 epsilon, which is pymdp's MINVAL once x64 is enabled.
EPS = float(np.finfo(np.float64).eps)

_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def log_stable(x: npt.ArrayLike) -> FloatArray:
    """``log(clip(x, eps))``, matching ``pymdp.maths.log_stable``."""

    return np.log(np.clip(np.asarray(x, dtype=np.float64), EPS, None))


def xlogy(x: npt.ArrayLike, y: npt.ArrayLike) -> FloatArray:
    """``x * log(y)`` with the ``0 * log(0) == 0`` convention."""

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    return np.where(xa == 0.0, 0.0, xa * np.log(ya))


def stable_entropy(x: npt.ArrayLike) -> float:
    """``-sum(x log x)`` with clipping, matching ``pymdp.maths.stable_entropy``."""

    xa = np.asarray(x, dtype=np.float64)
    return -float(np.sum(xlogy(xa, np.clip(xa, EPS, None))))


def softmax(x: npt.ArrayLike) -> FloatArray:
    """Numerically stable softmax over the last axis, matching ``jax.nn.softmax``."""

    xa = np.asarray(x, dtype=np.float64)
    shifted = xa - float(xa.max())
    exponentials = np.asarray(np.exp(shifted), dtype=np.float64)
    return exponentials / exponentials.sum()


def factor_dot(
    tensor: FloatArray,
    factors: tuple[FloatArray, ...] | list[FloatArray],
    keep_dims: tuple[int, ...] = (),
) -> FloatArray:
    """Contract ``tensor`` against ``factors`` over every axis but ``keep_dims``.

    Axis pairing follows ``pymdp.maths.factor_dot``: the contracted axes of
    ``tensor`` in increasing order pair with the factors in list order.
    """

    contracted = [axis for axis in range(tensor.ndim) if axis not in keep_dims]
    if len(contracted) != len(factors):
        raise ValueError(
            f"cannot contract {len(factors)} factor(s) against tensor with "
            f"{tensor.ndim} axes keeping {keep_dims}"
        )
    if not factors:
        return np.asarray(tensor, dtype=np.float64)
    subscripts = _LETTERS[: tensor.ndim]
    factor_subscripts = ",".join(_LETTERS[axis] for axis in contracted)
    output = "".join(_LETTERS[axis] for axis in keep_dims)
    return np.asarray(
        np.einsum(f"{subscripts},{factor_subscripts}->{output}", tensor, *factors),
        dtype=np.float64,
    )


def marginal_log_likelihood(
    qs: list[FloatArray], log_likelihood: FloatArray, index: int
) -> FloatArray:
    """``factor_dot`` of a per-modality log likelihood, keeping factor ``index``."""

    others = [q for position, q in enumerate(qs) if position != index]
    if others:
        return factor_dot(log_likelihood, others, keep_dims=(index,))
    return np.asarray(log_likelihood, dtype=np.float64)


def one_hot_observations(
    observations: npt.ArrayLike | list[Any] | tuple[Any, ...], sizes: tuple[int, ...]
) -> list[FloatArray]:
    """Discrete indices to one-hot vectors, matching ``pymdp``'s ``process_obs``.

    Each entry is a discrete index (scalar) or an explicit distribution over that
    modality's observations (a vector of length ``sizes[m]``). Vector entries
    weight the log likelihoods. Uniform weights are neutral only when the
    mean log likelihood is constant across the modality's parent assignments.
    """

    if isinstance(observations, np.ndarray):
        entries: list[Any] = (
            [observations] if observations.ndim == 0 else [item for item in observations]
        )
    elif isinstance(observations, (list, tuple)):
        entries = list(observations)
    else:
        entries = [observations]
    if len(entries) != len(sizes):
        raise ValueError(f"expected {len(sizes)} observations, got {len(entries)}")
    vectors: list[FloatArray] = []
    for entry, size in zip(entries, sizes, strict=True):
        array = np.asarray(entry, dtype=np.float64)
        if array.ndim == 0:
            boolean = isinstance(entry, (bool, np.bool_)) or (
                isinstance(entry, np.ndarray) and entry.dtype == np.bool_
            )
            if boolean or not np.isfinite(array) or array != np.floor(array):
                raise ValueError(f"observation index must be a finite integer, got {entry!r}")
            index = int(array)
            if not 0 <= index < size:
                raise ValueError(f"observation index {index} is outside [0, {size})")
            vectors.append(one_hot(index, size))
        elif array.shape == (size,):
            vectors.append(array)
        else:
            raise ValueError(f"observation entry has shape {array.shape}, expected ({size},)")
    return vectors


def unobserved(size: int) -> FloatArray:
    """Uniform pseudo-observation used by adapters for an unobserved modality."""

    return np.full(size, 1.0 / size, dtype=np.float64)


def one_hot(index: int, size: int) -> FloatArray:
    vector = np.zeros(size, dtype=np.float64)
    vector[index] = 1.0
    return vector


@dataclass(slots=True)
class NumPyRenderer:
    """Renderer-independent belief updating and expected free energy in NumPy."""

    model: DerivedModel
    gamma: float = 1.0
    use_utility: bool = True
    use_states_info_gain: bool = True
    num_iter: int = 16
    _policies: IntArray = field(init=False, repr=False)
    _h_A: tuple[FloatArray, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._policies = self.model.policy_table()
        self._h_A = tuple(
            np.asarray(-xlogy(tensor, np.clip(tensor, EPS, None)).sum(axis=0), dtype=np.float64)
            for tensor in self.model.A
        )

    # ---------------------------------------------------------------- helpers

    @property
    def horizon(self) -> int:
        return self.model.policy_len

    @property
    def policies(self) -> IntArray:
        return self._policies

    def policy_prior(self) -> FloatArray:
        return self.model.policy_prior()

    # ------------------------------------------------------------ inference

    def log_likelihoods(self, observations: list[FloatArray]) -> list[FloatArray]:
        """Per-modality log likelihood tensors over factors."""

        result: list[FloatArray] = []
        for modality, tensor in enumerate(self.model.A):
            obs = np.asarray(observations[modality], dtype=np.float64)
            expanded = obs.reshape((obs.shape[0],) + (1,) * (tensor.ndim - 1))
            result.append(np.asarray(xlogy(expanded, np.clip(tensor, EPS, None)).sum(axis=0)))
        return result

    def all_marginal_log_likelihood(
        self, qs: list[FloatArray], log_likelihoods: list[FloatArray]
    ) -> list[FloatArray]:
        """Sum per-modality marginals into the factor they constrain.

        Local axis bookkeeping matches ``pymdp.algos.all_marginal_log_likelihood``:
        a modality's log-likelihood tensor has one axis per factor in its own
        dependency list, so the kept axis is the local position, not the factor
        index.
        """

        n_factors = self.model.n_factors
        totals: list[FloatArray] = [np.zeros(1, dtype=np.float64) for _ in range(n_factors)]
        for modality, factors in enumerate(self.model.a_dependencies):
            ll_m = log_likelihoods[modality]
            local = [qs[factor] for factor in factors]
            for position, factor in enumerate(factors):
                others = [q for offset, q in enumerate(local) if offset != position]
                marginal = factor_dot(ll_m, others, keep_dims=(position,)) if others else ll_m
                totals[factor] = totals[factor] + marginal
        return totals

    def infer_states(
        self,
        observations: npt.ArrayLike,
        prior: list[FloatArray] | tuple[FloatArray, ...] | None = None,
        *,
        num_iter: int | None = None,
    ) -> list[FloatArray]:
        """Posterior marginals over hidden states for one observation vector."""

        o_vec = one_hot_observations(observations, self.model.modality_dims)
        priors = (
            list(self.model.prior_for(observations))
            if prior is None
            else [np.asarray(p, dtype=np.float64).reshape(-1) for p in prior]
        )
        if len(priors) != self.model.n_factors:
            raise ValueError("one prior per hidden-state factor is required")
        iterations = self.num_iter if num_iter is None else num_iter

        if self.model.n_factors == 1:
            log_likelihood = np.zeros_like(priors[0])
            for ll_m in self.log_likelihoods(o_vec):
                log_likelihood = log_likelihood + ll_m
            return [softmax(log_likelihood + log_stable(priors[0]))]

        log_likelihoods = self.log_likelihoods(o_vec)
        log_prior = [log_stable(p) for p in priors]
        log_q = [np.zeros_like(p) for p in priors]
        for _ in range(iterations):
            q = [softmax(values) for values in log_q]
            marginals = self.all_marginal_log_likelihood(q, log_likelihoods)
            log_q = [marginal + prior for marginal, prior in zip(marginals, log_prior, strict=True)]
        return [softmax(values) for values in log_q]

    def empirical_prior(self, actions: npt.ArrayLike, qs: list[FloatArray]) -> list[FloatArray]:
        """``pymdp``'s ``update_empirical_prior``: propagate ``qs`` one action step."""

        return self.expected_states(qs, actions)

    # ------------------------------------------------------------- control

    def expected_states(self, qs: list[FloatArray], actions: npt.ArrayLike) -> list[FloatArray]:
        action_vector = list(np.asarray(actions, dtype=np.int64).ravel())
        if len(action_vector) != self.model.n_factors:
            raise ValueError("one action per hidden-state factor is required")
        result: list[FloatArray] = []
        for factor, action in enumerate(action_vector):
            tensor = self.model.B[factor][..., int(action)]
            parents = tuple(qs[parent] for parent in self.model.b_dependencies[factor])
            result.append(factor_dot(tensor, parents, keep_dims=(0,)))
        return result

    def expected_observations(self, qs: list[FloatArray]) -> list[FloatArray]:
        result: list[FloatArray] = []
        for modality, factors in enumerate(self.model.a_dependencies):
            parents = tuple(qs[factor] for factor in factors)
            result.append(factor_dot(self.model.A[modality], parents, keep_dims=(0,)))
        return result

    def information_gain(self, qs: list[FloatArray], qo: list[FloatArray]) -> float:
        """State information gain ``H[qo] - E_qs[H[A]]`` summed over modalities."""

        total = 0.0
        for modality, factors in enumerate(self.model.a_dependencies):
            entropy_observation = stable_entropy(qo[modality])
            expected_ambiguity = factor_dot(
                self._h_A[modality], tuple(qs[factor] for factor in factors)
            )
            total += entropy_observation - float(np.asarray(expected_ambiguity).sum())
        return total

    def ambiguity(self, qs: list[FloatArray], modality: int) -> float:
        """``E_qs[H[A_m]]``: the ambiguity term of modality ``modality``."""

        factors = self.model.a_dependencies[modality]
        value = factor_dot(self._h_A[modality], tuple(qs[factor] for factor in factors))
        return float(np.asarray(value).sum())

    def expected_utility(self, qo: list[FloatArray]) -> float:
        total = 0.0
        for modality, preference in enumerate(self.model.C):
            total += float(np.sum(qo[modality] * preference))
        return total

    def step_terms(self, qs: list[FloatArray], policy_index: int) -> tuple[float, float]:
        """``(info_gain, utility)`` accumulated over the policy rollout."""

        policy = self._policies[policy_index]
        current = qs
        info_gain = 0.0
        utility = 0.0
        for timestep in range(policy.shape[0]):
            current = self.expected_states(current, policy[timestep])
            qo = self.expected_observations(current)
            if self.use_states_info_gain:
                info_gain += self.information_gain(current, qo)
            if self.use_utility:
                utility += self.expected_utility(qo)
        return info_gain, utility

    def neg_efe(self, qs: list[FloatArray]) -> FloatArray:
        """Negative expected free energy per policy, matching pymdp's convention."""

        scores = np.empty(self._policies.shape[0], dtype=np.float64)
        for index in range(self._policies.shape[0]):
            info_gain, utility = self.step_terms(qs, index)
            scores[index] = info_gain + utility
        return scores

    def infer_policies(self, qs: list[FloatArray]) -> tuple[FloatArray, FloatArray]:
        """Posterior over policies and the per-policy negative expected free energy."""

        neg_efe = self.neg_efe(qs)
        logits = self.gamma * neg_efe + log_stable(self.policy_prior())
        return softmax(logits), neg_efe

    # -------------------------------------------------------------- action

    def action_marginals(self, q_pi: FloatArray) -> list[FloatArray]:
        """Marginal posterior over each control factor's first-step action."""

        marginals: list[FloatArray] = []
        for factor, size in enumerate(self.model.control_dims):
            marginal = np.zeros(size, dtype=np.float64)
            for index, policy in enumerate(self._policies):
                marginal[int(policy[0, factor])] += float(q_pi[index])
            marginals.append(marginal)
        return marginals

    def select_action(self, q_pi: FloatArray) -> tuple[int, ...]:
        """Deterministic action selection: argmax of each control marginal."""

        return tuple(
            int(np.argmax(marginal)) for marginal in self.action_marginals(q_pi)
        )

    def sample_action(self, q_pi: FloatArray, rng: np.random.Generator) -> tuple[int, ...]:
        """Stochastic action selection from the control marginals."""

        actions: list[int] = []
        for marginal in self.action_marginals(q_pi):
            weights = np.asarray(marginal, dtype=np.float64)
            weights = weights / weights.sum()
            actions.append(int(rng.choice(len(weights), p=weights)))
        return tuple(actions)

    # -------------------------------------------------------------- receipts

    def receipt(self, qs: list[FloatArray] | None = None) -> dict[str, Any]:
        """Machine-readable summary used by tests and the lane report."""

        payload: dict[str, Any] = {
            "model": self.model.name,
            "gamma": self.gamma,
            "policy_len": self.horizon,
            "n_policies": int(self._policies.shape[0]),
            "use_utility": self.use_utility,
            "use_states_info_gain": self.use_states_info_gain,
            "num_iter": self.num_iter,
        }
        if qs is not None:
            q_pi, neg_efe = self.infer_policies(qs)
            payload["max_neg_efe"] = float(np.max(neg_efe))
            payload["q_pi_argmax"] = int(np.argmax(q_pi))
        return payload
