"""pymdp renderer for a derived active inference model.

Wraps ``pymdp`` 1.0.x (JAX) with the same tensors the NumPy renderer consumes,
so the two backends can be compared numerically (handoff §9: posteriors and
expected free energy within ``1e-6`` in float64). The renderer enables JAX
``x64`` before building any array; without it JAX silently truncates to float32
and the comparison tolerance is meaningless.

Observations are passed as *distributions* (``categorical_obs=True``): one-hot
vectors for observed modalities and a uniform vector for an unobserved modality,
which is how the blackjack model expresses "the outcome has not happened yet".

pymdp is an optional dependency (the ``aif`` extra). Importing this module
without it raises a clear error; the NumPy renderer has no such requirement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from typing import Any

import numpy as np
import numpy.typing as npt

from gnn_cards.aif.model import DerivedModel, FloatArray
from gnn_cards.aif.render_numpy import one_hot_observations

_X64_ENABLED = False


def enable_x64() -> None:
    """Enable JAX float64 before any array is created (pymdp's MINVAL depends on it)."""

    global _X64_ENABLED
    jax = import_module("jax")
    jax.config.update("jax_enable_x64", True)
    _X64_ENABLED = True


def pymdp_available() -> bool:
    """Whether the optional ``aif`` extra is importable."""

    try:
        import_module("pymdp.agent")
    except Exception:  # pragma: no cover - exercised only without the extra
        return False
    return True


def _require_pymdp() -> Any:
    if not pymdp_available():
        raise ModuleNotFoundError(
            "the pymdp renderer needs the optional 'aif' extra: uv sync --extra aif"
        )
    enable_x64()
    return import_module("pymdp.agent")


@dataclass(slots=True)
class PymdpRenderer:
    """Belief updating and expected free energy through a ``pymdp.Agent``."""

    model: DerivedModel
    gamma: float = 1.0
    use_utility: bool = True
    use_states_info_gain: bool = True
    num_iter: int = 16
    _agent: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        agent_module = _require_pymdp()
        jnp = import_module("jax.numpy")
        transitions = []
        transition_dependencies = []
        for factor, (tensor, parents) in enumerate(
            zip(self.model.B, self.model.b_dependencies, strict=True)
        ):
            if factor not in parents:
                # PyMDP infers factor dimensions from their current-state axes.
                # Repeating the conditional table makes the new axis neutral.
                tensor = np.broadcast_to(
                    tensor[..., None, :],
                    (*tensor.shape[:-1], self.model.factor_dims[factor], tensor.shape[-1]),
                )
                parents = (*parents, factor)
            transitions.append(jnp.asarray(tensor))
            transition_dependencies.append(list(parents))
        self._agent = agent_module.Agent(
            A=[jnp.asarray(tensor) for tensor in self.model.A],
            B=transitions,
            C=[jnp.asarray(tensor) for tensor in self.model.C],
            D=[jnp.asarray(tensor) for tensor in self.model.D],
            E=jnp.asarray(self.model.E),
            A_dependencies=[list(deps) for deps in self.model.a_dependencies],
            B_dependencies=transition_dependencies,
            num_controls=list(self.model.control_dims),
            policy_len=self.model.policy_len,
            gamma=self.gamma,
            num_iter=self.num_iter,
            use_utility=self.use_utility,
            use_states_info_gain=self.use_states_info_gain,
            categorical_obs=True,
        )

    # ------------------------------------------------------------- inference

    def infer_states(
        self,
        observations: npt.ArrayLike | list[Any] | tuple[Any, ...],
        prior: list[FloatArray] | tuple[FloatArray, ...] | None = None,
    ) -> list[FloatArray]:
        o_vec = one_hot_observations(observations, self.model.modality_dims)
        priors = (
            list(self.model.prior_for(observations))
            if prior is None
            else [np.asarray(entry, dtype=np.float64).reshape(-1) for entry in prior]
        )
        posterior = self._agent.infer_states(
            [vector[None, :] for vector in o_vec],
            [np.asarray(entry, dtype=np.float64).reshape(1, -1) for entry in priors],
        )
        return [np.asarray(entry, dtype=np.float64).reshape(-1) for entry in posterior]

    def empirical_prior(self, actions: npt.ArrayLike, qs: list[FloatArray]) -> list[FloatArray]:
        """``pymdp``'s ``update_empirical_prior`` for one multi-factor action."""

        action_vector = np.asarray(actions, dtype=np.int64).reshape(1, -1)
        batched = [np.asarray(entry, dtype=np.float64).reshape(1, 1, -1) for entry in qs]
        propagated = self._agent.update_empirical_prior(action_vector, batched)
        return [np.asarray(entry, dtype=np.float64).reshape(-1) for entry in propagated]

    def infer_policies(self, qs: list[FloatArray]) -> tuple[FloatArray, FloatArray]:
        batched = [np.asarray(entry, dtype=np.float64).reshape(1, 1, -1) for entry in qs]
        q_pi, neg_efe = self._agent.infer_policies(batched)
        return (
            np.asarray(q_pi, dtype=np.float64).reshape(-1),
            np.asarray(neg_efe, dtype=np.float64).reshape(-1),
        )

    def select_action(self, q_pi: FloatArray) -> tuple[int, ...]:
        """Deterministic action selection through pymdp's action marginals."""

        jnp = import_module("jax.numpy")
        policies = jnp.asarray(self.model.policy_table())
        selected = import_module("pymdp.control").sample_action(
            policies, list(self.model.control_dims), jnp.asarray(q_pi)
        )
        return tuple(int(value) for value in np.asarray(selected).ravel())

    def receipt(self) -> dict[str, Any]:
        pymdp = import_module("pymdp")

        return {
            "backend": "pymdp",
            "model": self.model.name,
            "pymdp_path": pymdp.__file__,
            "gamma": self.gamma,
            "policy_len": self.model.policy_len,
            "n_policies": int(self.model.n_policies()),
            "x64": _X64_ENABLED,
        }
