"""Structural container for derived active-inference models.

Handoff §9 and §10.5. A :class:`DerivedModel` is the renderer-independent form
of an active inference agent: named hidden-state factors, observation
modalities and control factors with the derived ``A``/``B`` tensors, the
preference vector ``C``, priors ``D`` and the policy prior ``E``.

The layout conventions are the pymdp 1.0.x conventions, because the NumPy and
pymdp renderers must agree numerically (handoff §9.4, cross-backend equivalence
within ``1e-6`` in float64):

- ``A[m][o, *factor_dims[f] for f in a_dependencies[m]]`` is a column over
  observations for each conditioning state: summing over axis 0 gives ones.
- ``B[f][next, *factor_dims[g] for g in b_dependencies[f], action]``; every
  ``B[f][..., u]`` block is column-stochastic (rows are next states).
- ``C[m][o]`` are log-preferences; pymdp broadcasts a one-dimensional ``C[m]``
  against ``qo``.
- ``D[f][s]`` and ``E[pi]`` are probability vectors.
- Factors without a control factor carry ``control_dims[f] == 1`` and their
  ``B`` blocks are action-independent.

The control-factor order is the repository card-id convention: the policy table
is the row-major product over ``control_dims`` repeated ``policy_len`` times,
rightmost factor fastest, exactly as ``pymdp.control.construct_policies``.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

InitialPriorHook = Callable[[Any], tuple[FloatArray, ...]]

PROBABILITY_ATOL = 1e-9


class ModelValidationError(ValueError):
    """Raised when a derived model is structurally inconsistent."""


def _check_probability_vector(name: str, value: FloatArray, size: int) -> None:
    if value.shape != (size,):
        raise ModelValidationError(f"{name} has shape {value.shape}, expected {(size,)}")
    if not np.all(np.isfinite(value)):
        raise ModelValidationError(f"{name} contains non-finite entries")
    if value.min(initial=0.0) < -PROBABILITY_ATOL:
        raise ModelValidationError(f"{name} contains negative entries")
    total = float(value.sum())
    if abs(total - 1.0) > 1e-6:
        raise ModelValidationError(f"{name} sums to {total!r}, expected 1")


def _check_log_preference(name: str, value: FloatArray, size: int) -> None:
    """``C`` carries log-preferences: any finite vector of the right shape."""

    if value.shape != (size,):
        raise ModelValidationError(f"{name} has shape {value.shape}, expected {(size,)}")
    if not np.all(np.isfinite(value)):
        raise ModelValidationError(f"{name} contains non-finite entries")


@dataclass(frozen=True, slots=True)
class DerivedModel:
    """Renderer-independent active inference model derived from a game.

    Instances are frozen; the arrays are read-only by contract (call
    :meth:`readonly` to enforce it on the underlying storage).
    """

    name: str
    factor_names: tuple[str, ...]
    factor_dims: tuple[int, ...]
    modality_names: tuple[str, ...]
    modality_dims: tuple[int, ...]
    control_names: tuple[str, ...]
    control_dims: tuple[int, ...]
    a_dependencies: tuple[tuple[int, ...], ...]
    b_dependencies: tuple[tuple[int, ...], ...]
    A: tuple[FloatArray, ...]
    B: tuple[FloatArray, ...]
    C: tuple[FloatArray, ...]
    D: tuple[FloatArray, ...]
    E: FloatArray
    policy_len: int = 1
    metadata: Mapping[str, Any] = field(default_factory=dict)
    initial_prior: InitialPriorHook | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        self.validate()

    # ------------------------------------------------------------------ shape

    @property
    def n_factors(self) -> int:
        return len(self.factor_dims)

    @property
    def n_modalities(self) -> int:
        return len(self.modality_dims)

    def n_policies(self, policy_len: int | None = None) -> int:
        horizon = self.policy_len if policy_len is None else policy_len
        return int(np.prod(self.control_dims, dtype=np.int64) ** horizon)

    def policy_table(self, policy_len: int | None = None) -> IntArray:
        """Policy table with shape ``(n_policies, policy_len, n_factors)``.

        The enumeration matches ``pymdp.control.construct_policies`` exactly:
        the row-major product over ``control_dims`` repeated ``policy_len``
        times, rightmost factor and earliest timestep fastest.
        """

        horizon = self.policy_len if policy_len is None else policy_len
        columns = [range(dim) for dim in self.control_dims * horizon]
        combinations = np.array(list(itertools.product(*columns)), dtype=np.int64)
        return combinations.reshape(-1, horizon, self.n_factors)

    # -------------------------------------------------------------- validation

    def validate(self) -> None:
        """Check every declared dimension against the tensor shapes."""

        n_factors = self.n_factors
        n_modalities = self.n_modalities
        if len(self.factor_names) != n_factors:
            raise ModelValidationError("factor_names and factor_dims disagree")
        if len(self.modality_names) != n_modalities:
            raise ModelValidationError("modality_names and modality_dims disagree")
        if len(self.control_names) != n_factors or len(self.control_dims) != n_factors:
            raise ModelValidationError("control factors must be declared per hidden-state factor")
        if len(self.A) != n_modalities or len(self.C) != n_modalities:
            raise ModelValidationError("A and C must have one entry per modality")
        if len(self.B) != n_factors or len(self.D) != n_factors:
            raise ModelValidationError("B and D must have one entry per factor")
        if len(self.a_dependencies) != n_modalities:
            raise ModelValidationError("a_dependencies must have one entry per modality")
        if len(self.b_dependencies) != n_factors:
            raise ModelValidationError("b_dependencies must have one entry per factor")

        for f, dim in enumerate(self.factor_dims):
            if dim < 1:
                raise ModelValidationError(f"factor {f} has non-positive dimension {dim}")
        for m, dim in enumerate(self.modality_dims):
            if dim < 1:
                raise ModelValidationError(f"modality {m} has non-positive dimension {dim}")

        for m, name in enumerate(self.modality_names):
            deps = self.a_dependencies[m]
            expected = (self.modality_dims[m], *tuple(self.factor_dims[f] for f in deps))
            tensor = self.A[m]
            if tensor.shape != expected:
                raise ModelValidationError(
                    f"A[{name}] has shape {tensor.shape}, expected {expected}"
                )
            if tensor.min() < -PROBABILITY_ATOL:
                raise ModelValidationError(f"A[{name}] contains negative entries")
            if not np.allclose(tensor.sum(axis=0), 1.0, atol=1e-6):
                raise ModelValidationError(f"A[{name}] is not column-stochastic")
            if not np.all(np.isfinite(tensor)):
                raise ModelValidationError(f"A[{name}] contains non-finite entries")
            _check_log_preference(f"C[{name}]", self.C[m], self.modality_dims[m])

        for f, name in enumerate(self.factor_names):
            deps = self.b_dependencies[f]
            expected = (
                self.factor_dims[f],
                *tuple(self.factor_dims[g] for g in deps),
                self.control_dims[f],
            )
            tensor = self.B[f]
            if tensor.shape != expected:
                raise ModelValidationError(
                    f"B[{name}] has shape {tensor.shape}, expected {expected}"
                )
            if tensor.min() < -PROBABILITY_ATOL:
                raise ModelValidationError(f"B[{name}] contains negative entries")
            if not np.allclose(tensor.sum(axis=0), 1.0, atol=1e-6):
                raise ModelValidationError(f"B[{name}] is not column-stochastic")
            if not np.all(np.isfinite(tensor)):
                raise ModelValidationError(f"B[{name}] contains non-finite entries")
            _check_probability_vector(f"D[{name}]", self.D[f], self.factor_dims[f])

        expected_e = (self.n_policies(),)
        if self.E.shape != expected_e:
            raise ModelValidationError(f"E has shape {self.E.shape}, expected {expected_e}")
        if self.E.min() < -PROBABILITY_ATOL:
            raise ModelValidationError("E contains negative entries")
        total = float(self.E.sum())
        if abs(total - 1.0) > 1e-6:
            raise ModelValidationError(f"E sums to {total!r}, expected 1")

    # ----------------------------------------------------------------- helpers

    def readonly(self) -> DerivedModel:
        """Return an equivalent model whose arrays reject writes in place."""

        for tensor in (*self.A, *self.B, *self.C, *self.D, self.E):
            tensor.setflags(write=False)
        return self

    def state_axes(self, m: int) -> tuple[int, ...]:
        """Axis indices of ``A[m]`` that index hidden-state factors."""

        return tuple(range(1, self.A[m].ndim))

    def conditional_axis_order(self, m: int) -> tuple[str, ...]:
        """Names of the conditioning factors of modality ``m``, in axis order."""

        return tuple(self.factor_names[f] for f in self.a_dependencies[m])

    def policy_prior(self, policy_len: int | None = None) -> FloatArray:
        """``E`` widened to the number of policies of the requested horizon."""

        horizon = self.policy_len if policy_len is None else policy_len
        if horizon == self.policy_len:
            return self.E
        table = self.policy_table(horizon)
        n = table.shape[0]
        return np.full(n, 1.0 / n, dtype=np.float64)

    def prior_for(self, observations: npt.ArrayLike | Sequence[Any]) -> tuple[FloatArray, ...]:
        """Belief over hidden states before the observation update.

        A model that declares a conditioned prior (``initial_prior``) uses it,
        which is what the committed GNN documents mean by "the renderer
        conditions on the observed factor (no replacement)". Otherwise the
        static marginal ``D`` is the prior. The hook receives the observation
        vector exactly as the caller supplied it to the renderer; the models in
        :mod:`gnn_cards.aif.derive_ab` accept either state indices or one-hot
        vectors.
        """

        if self.initial_prior is None:
            return tuple(self.D)
        return tuple(self.initial_prior(observations))

    @property
    def has_conditioned_prior(self) -> bool:
        return self.initial_prior is not None

    def summarize(self) -> dict[str, Any]:
        """JSON-friendly structure receipt."""

        return {
            "name": self.name,
            "factors": dict(zip(self.factor_names, self.factor_dims, strict=True)),
            "modalities": dict(zip(self.modality_names, self.modality_dims, strict=True)),
            "controls": dict(zip(self.control_names, self.control_dims, strict=True)),
            "a_dependencies": [list(deps) for deps in self.a_dependencies],
            "b_dependencies": [list(deps) for deps in self.b_dependencies],
            "n_policies": self.n_policies(),
            "a_shapes": [list(t.shape) for t in self.A],
            "b_shapes": [list(t.shape) for t in self.B],
            "metadata": dict(self.metadata),
        }

    def with_metadata(self, **items: Any) -> DerivedModel:
        """Return a copy whose metadata is the merge of the current mapping."""

        return replace(self, metadata={**self.metadata, **items})


def as_float_array(values: npt.ArrayLike, *, name: str) -> FloatArray:
    """Convert to a contiguous float64 array, rejecting non-finite input."""

    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ModelValidationError(f"{name} contains non-finite entries")
    return array


def normalize_columns(tensor: FloatArray, *, name: str) -> FloatArray:
    """Normalize ``tensor`` over axis 0, erroring when a column is all zero."""

    totals = tensor.sum(axis=0, keepdims=True)
    if np.any(totals <= 0.0):
        raise ModelValidationError(f"{name} has an all-zero column")
    return np.asarray(tensor / totals, dtype=np.float64)
