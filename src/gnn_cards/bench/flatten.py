"""Flatten a declared multi-factor GNN model into a single-factor equivalent.

The ablation ladder is measured on Kuhn, whose committed document declares a
*factorised* model (factors ``(3, 3, 6)``, modalities ``(3, 3, 5)``, controls
``(1, 1, 2)``), while the ladder agents take a single-factor ``DiscreteModel``.
This module performs the reduction in the bench, from the declared document, and
states where it is exact and where it is not:

* **states**: joint index is row-major over ``factor_dims`` with the rightmost
  factor fastest;
* **observations**: joint index is row-major over ``modality_dims`` with the
  rightmost modality fastest. A game publishes one index per modality
  (``model_observation_indices``); :func:`joint_observation_index` turns that
  list into the flat row index, and the game's own encoder is composed with it so
  the flattened agent reads the same information set the declared one does;
* **actions**: joint index is row-major over ``control_dims`` with the rightmost
  control fastest. A declared model's control axis indexes the *decision's
  canonical action table* rather than a fixed action, so the flattened model is
  built with ``positional_actions=True`` and keeps that meaning;
* ``A``: exact product of the factorised likelihood, ``A_joint[o, s] =
  prod_m A[m][o_m, *(s[f] for f in a_dependencies[m])]``;
* ``B``: exact product of the factorised transitions, ``B_joint[ns, s, u] =
  prod_f B[f][ns_f, *(s[g] for g in b_dependencies[f]), u_f]``;
* ``C``: exact sum of the per-modality log preferences, ``C_joint[o] =
  sum_m C[m][o_m]``;
* ``E``: exact single-step policy prior, so a document whose ``policy_len`` is
  above one is refused rather than projected;
* ``D``: solved and checked. A declared model may carry a *conditioned* prior
  (Kuhn's "condition on the observed card, no replacement"), which is a function
  of the observation, while a single-factor model has one static prior vector.
  The prior is therefore assembled from the declared priors over every reachable
  observation and then verified: if the declared priors are not exactly the same
  vector up to normalisation wherever two observations overlap, this module
  raises :class:`FlatteningNotEquivalent` and the rung is reported **not run with
  that reason** rather than approximated.

**Exactness is checked on every row, not on marginals alone.** Each declared
factor tensor is compared with the flattened tensor's marginal for that factor
(which catches a misread state axis), and the flattened ``A``, ``B`` and ``C``
are also compared with the declared tensors *reassembled over every row* through
numpy's own C-order arithmetic. The second comparison catches a defect that
leaves every one-factor marginal exact, such as a coupling term that cancels in
each marginal; a single mismatching row is an assembly bug and raises
:class:`FlatteningNotEquivalent` rather than being reported as a pass.

**What the declaration's own joint does not cover is a census, not a defect.**
The recorded figures below come from the committed documents, and they are
*structural*: the joint observation space is the axis product of the modality
dimensions, while the declaration's own joint likelihood leaves most of those
rows impossible.

* ``src/gnn_cards/gnn/templates/leduc_aif_p1.gnn.md``: 816 joint rows, **576
  with no likelihood at all**, **726 whose support is disjoint from the states
  reachable from the declaration's own prior under its own transitions** (prior
  support 9 states, reachable 342).
* ``specs/kuhn_aif_p1.gnn.md``: 45 joint rows, **31 with no likelihood**,
  **35 unreachable** (prior support 6 states, reachable 30).

Neither census is a refusal trigger. Kuhn's flat rungs ran and the §3.6 numbers
stand on them, so a criterion that refuses on either count would refuse both
games; what a reduced model has to be able to do is consume what the *game*
publishes, which the ``compare`` CLI probes at configuration time. For the same
reason, do not read a "product of prior-weighted marginals" comparison as a
defect check: it flags 3 of Kuhn's 45 rows because Kuhn's two card modalities are
dependent under its prior, which is a dependence detector rather than a defect
detector, and it flags no Leduc row while Leduc is the game whose flat agent
dies.

**Learning is not equivalent.** Dirichlet counts over a flattened ``A``/``B`` are
counts over joint states and joint observations, not per-factor counts, so a
rung measured on the flattened equivalent must say so in its receipt:
distributions are equivalent for planning, learning dynamics are not.
:data:`LEARNING_NOTE` is that sentence, and
:meth:`FlattenedEquivalent.to_dict` carries it into ``results.model_source``.
"""

from __future__ import annotations

import hashlib
import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gnn_cards.agents.aif import DiscreteModel
from gnn_cards.aif import DerivedModel, load_gnn_model
from gnn_cards.api import Observation

ArrayF = npt.NDArray[np.float64]

#: The joint orderings, stated once here and recorded in every receipt.
STATE_ORDERING = "row-major over factor_dims, rightmost factor fastest"
OBSERVATION_ORDERING = "row-major over modality_dims, rightmost modality fastest"
ACTION_ORDERING = "row-major over control_dims, rightmost control fastest"

#: The caveat every flattened-reduction receipt must carry.
LEARNING_NOTE = (
    "distributions are equivalent for planning; learning dynamics are not, because "
    "Dirichlet counts over a flattened A/B are counts over joint states and joint "
    "observations rather than per-factor counts"
)

DEFAULT_TOLERANCE = 1e-9

#: The observation key a game uses to publish one index per modality.
MULTI_FACTOR_OBSERVATION_KEY = "model_observation_indices"


class FlatteningNotEquivalent(ValueError):
    """The declared model has no exact single-factor equivalent."""


def joint_index(parts: Sequence[int], dims: Sequence[int], *, what: str) -> int:
    """Return the row-major joint index of ``parts`` over ``dims``.

    The rightmost coordinate varies fastest, matching ``itertools.product`` and
    ``DerivedModel.policy_table`` rather than being re-derived anywhere else.
    """
    if len(parts) != len(dims):
        raise ValueError(f"{what}: {len(parts)} indices against {len(dims)} dimensions")
    index = 0
    for position, dim in enumerate(dims):
        value = int(parts[position])
        if not 0 <= value < dim:
            raise ValueError(f"{what}: index {value} outside dimension {dim}")
        index = index * dim + value
    return index


def joint_observation_index(indices: Sequence[int], modality_dims: Sequence[int]) -> int:
    """Return the flat ``A`` row of a game's per-modality observation indices."""
    return joint_index(indices, modality_dims, what="observation")


def _combinations(dims: Sequence[int]) -> list[tuple[int, ...]]:
    """Every joint coordinate, rightmost dimension fastest."""
    rows = itertools.product(*[range(dim) for dim in dims])
    return [tuple(int(value) for value in row) for row in rows]


def _factor_joint(vectors: Sequence[ArrayF], dims: Sequence[int]) -> ArrayF:
    """Return the joint vector of independent per-factor vectors, rightmost fastest."""
    joint = np.empty(int(np.prod(dims, dtype=np.int64)), dtype=np.float64)
    for coordinates in _combinations(dims):
        value = 1.0
        for factor, coordinate in enumerate(coordinates):
            value *= float(vectors[factor][coordinate])
        joint[joint_index(coordinates, dims, what="factor")] = value
    return joint


@dataclass(frozen=True, slots=True)
class PriorCheck:
    """What the prior solve measured, in the receipt's own terms."""

    probes: int
    max_deviation: float
    tolerance: float
    covered_states: int
    total_states: int
    uncovered_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "probes": self.probes,
            "max_deviation": self.max_deviation,
            "tolerance": self.tolerance,
            "covered_states": self.covered_states,
            "total_states": self.total_states,
            "note": self.uncovered_note,
        }


@dataclass(frozen=True, slots=True)
class SupportCensus:
    """What the declaration's own joint covers, and what it cannot reach.

    These counts are *structural*: the joint observation space is the axis
    product of the modality dimensions, and the declaration's own likelihood
    leaves most of those rows impossible. They are recorded, not refused on --
    Kuhn has 31 of 45 rows without likelihood and ran its flat rungs anyway --
    which is why the refusal lives in :mod:`gnn_cards.bench.published`, where the
    question is what the *game* actually publishes.
    """

    joint_rows: int
    total_states: int
    prior_states: int
    reachable_states: int
    no_likelihood_rows: int
    unreachable_rows: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "joint_rows": self.joint_rows,
            "total_states": self.total_states,
            "prior_states": self.prior_states,
            "reachable_states": self.reachable_states,
            "no_likelihood_rows": self.no_likelihood_rows,
            "unreachable_rows": self.unreachable_rows,
            "note": (
                "structural censuses of the declaration's own joint: the axis product of the "
                "modality dims is not its support, and a row whose support is disjoint from "
                "the states reachable from the declared prior carries no belief the flat "
                "model can hold"
            ),
        }


def reachable_states(
    b_joint: ArrayF, prior: ArrayF, *, steps: int | None = None
) -> npt.NDArray[np.bool_]:
    """Return the states a flat model can hold belief on, from its prior under its own ``B``.

    The closure is the union of ``B[:, live, :]`` iterated until it stops growing,
    so it is the set of states reachable by *some* action sequence rather than the
    set reachable under one policy: it is an upper bound on the belief's support.
    """
    live = np.asarray(prior, dtype=np.float64) > 0.0
    limit = int(live.size) + 1 if steps is None else int(steps)
    for _ in range(limit):
        grown = live | b_joint[:, live, :].any(axis=(1, 2))
        if bool(grown.sum() == live.sum()):
            break
        live = grown
    return live


def support_census(a_joint: ArrayF, b_joint: ArrayF, prior: ArrayF) -> SupportCensus:
    """Measure what the flattened joint covers and what its own dynamics can reach."""
    support = np.asarray(a_joint, dtype=np.float64) > 0.0
    live = reachable_states(b_joint, prior)
    return SupportCensus(
        joint_rows=int(support.shape[0]),
        total_states=int(support.shape[1]),
        prior_states=int((np.asarray(prior, dtype=np.float64) > 0.0).sum()),
        reachable_states=int(live.sum()),
        no_likelihood_rows=int((~support.any(axis=1)).sum()),
        unreachable_rows=int((~(support & live).any(axis=1)).sum()),
    )


@dataclass(frozen=True, slots=True)
class FlattenedEquivalent:
    """A single-factor model that reproduces the declared generative model."""

    model: DiscreteModel
    document: Mapping[str, Any]
    provenance: Mapping[str, Any]

    @property
    def model_json(self) -> dict[str, Any]:
        """The flattened model as a ``--model-json`` document (re-runnable)."""
        return dict(self.document)

    @property
    def flat_model_digest(self) -> str:
        digest = hashlib.sha256()
        for name in ("A", "B", "C", "D", "E"):
            value = self.document[name]
            array = np.asarray(value, dtype=np.float64)
            digest.update(name.encode("ascii"))
            digest.update(array.tobytes())
        return digest.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """The ``results.model_source`` block for a flattened rung's receipt."""
        return dict(self.provenance) | {"flat_model_digest": self.flat_model_digest}


def _default_observation_encoder(
    modality_dims: tuple[int, ...], *, key: str = MULTI_FACTOR_OBSERVATION_KEY
) -> Callable[[Observation], int]:
    """Compose a game's per-modality indices into the flat row index."""
    return partial(_encode_observation, modality_dims=modality_dims, key=key)


def _encode_observation(
    observation: Observation, *, modality_dims: tuple[int, ...], key: str
) -> int:
    indices = observation.private.get(key)
    if indices is None:
        indices = observation.visible.get(key)
    if indices is None:
        raise KeyError(
            f"the observation carries no {key!r}; a flattened model needs one index "
            "per modality, or an explicit encoder via gnn_cards.bench.flatten"
        )
    return joint_observation_index([int(value) for value in indices], modality_dims)


def _solve_prior(
    model: DerivedModel, a_joint: ArrayF, *, tolerance: float
) -> tuple[ArrayF, PriorCheck]:
    """Assemble the flat prior from the declared priors and verify it."""
    modality_dims = tuple(model.modality_dims)
    total = int(np.prod(model.factor_dims, dtype=np.int64))
    assembled = np.zeros(total, dtype=np.float64)
    assigned = np.zeros(total, dtype=bool)
    probes = 0
    worst = 0.0
    for observation in _combinations(modality_dims):
        one_hot = [
            np.eye(dim, dtype=np.float64)[index]
            for dim, index in zip(modality_dims, observation, strict=True)
        ]
        declared = model.prior_for(one_hot)
        vectors = [np.asarray(vec, dtype=np.float64) for vec in declared]
        joint = _factor_joint(vectors, model.factor_dims)
        mass = float(joint.sum())
        if mass <= 0.0:
            continue
        joint = joint / mass
        support = a_joint[joint_observation_index(observation, modality_dims)] > 0.0
        if not support.any():
            continue
        overlap = support & assigned
        if overlap.any():
            worst = max(worst, float(np.max(np.abs(joint[overlap] - assembled[overlap]))))
        fresh = support & ~assigned
        assembled[fresh] = joint[fresh]
        assigned |= support
        probes += 1
    if probes == 0:
        raise FlatteningNotEquivalent(
            "no reachable observation constrains the prior, so no single prior vector "
            "can be solved for the flattened model"
        )
    if worst > tolerance:
        raise FlatteningNotEquivalent(
            "the declared priors are not one vector up to normalisation: two observations "
            f"that see the same state disagree by {worst:.3e}, above the tolerance "
            f"{tolerance:.1e}. The declared model is conditioned on the observation and "
            "has no static single-factor equivalent"
        )
    covered = int(assigned.sum())
    note = (
        "every state is covered by at least one declared prior"
        if covered == total
        else (
            f"{total - covered} of {total} states are reachable by no declared prior and carry "
            "zero mass in the flattened model; a flattened agent therefore never holds belief "
            "there, which is what the declared model's own priors say"
        )
    )
    check = PriorCheck(
        probes=probes,
        max_deviation=worst,
        tolerance=tolerance,
        covered_states=covered,
        total_states=total,
        uncovered_note=note,
    )
    return assembled, check


def _at(tensor: ArrayF, index: Sequence[int]) -> float:
    """Return ``tensor[index]`` for an index assembled at runtime."""
    flat = int(np.ravel_multi_index(tuple(int(value) for value in index), tensor.shape))
    return float(tensor.reshape(-1)[flat])


def _decode_joint(index: int, dims: Sequence[int]) -> tuple[int, ...]:
    """Return the coordinates of a row-major joint index, by division.

    This inverts :func:`joint_index` without reusing its arithmetic, so a
    disagreement between the two is a real ordering bug.
    """
    parts: list[int] = []
    rest = int(index)
    for dim in reversed(dims):
        rest, value = divmod(rest, int(dim))
        parts.append(value)
    return tuple(reversed(parts))


def _row_strides(dims: Sequence[int]) -> list[int]:
    """Return the row-major strides of ``dims``, rightmost dimension fastest."""
    strides: list[int] = []
    running = 1
    for dim in reversed(dims):
        strides.append(running)
        running *= int(dim)
    return list(reversed(strides))


def _assemble_joint_tensors(model: DerivedModel) -> tuple[ArrayF, ArrayF, ArrayF]:
    """Assemble the flattened ``A``, ``B`` and ``C`` from the declared tensors.

    ``A_joint[o, s] = prod_m A[m][o_m, *(s[f] for f in a_dependencies[m])]`` and
    ``B_joint[ns, s, u] = prod_f B[f][ns_f, *(s[g] for g in b_dependencies[f]), u_f]``,
    both row-major with the rightmost index fastest; ``C`` is the exact sum of the
    declared per-modality log preferences.
    """
    factor_dims = tuple(model.factor_dims)
    modality_dims = tuple(model.modality_dims)
    n_states = int(np.prod(factor_dims, dtype=np.int64))
    n_observations = int(np.prod(modality_dims, dtype=np.int64))
    n_actions = int(np.prod(model.control_dims, dtype=np.int64))
    states = _combinations(factor_dims)
    a_joint = np.empty((n_observations, n_states), dtype=np.float64)
    for observation in _combinations(modality_dims):
        row = joint_observation_index(observation, modality_dims)
        for state in states:
            value = 1.0
            for modality in range(len(modality_dims)):
                dependencies = model.a_dependencies[modality]
                coupled = tuple(state[f] for f in dependencies)
                index = (observation[modality], *coupled)
                value *= float(model.A[modality][index])
            a_joint[row, joint_index(state, factor_dims, what="state")] = value

    b_joint = np.empty((n_states, n_states, n_actions), dtype=np.float64)
    actions = _combinations(model.control_dims)
    for action, control in enumerate(actions):
        for state in states:
            column = joint_index(state, factor_dims, what="state")
            for following in states:
                value = 1.0
                for factor in range(len(factor_dims)):
                    dependencies = model.b_dependencies[factor]
                    coupled = tuple(state[g] for g in dependencies)
                    index = (following[factor], *coupled, control[factor])
                    value *= float(model.B[factor][index])
                row = joint_index(following, factor_dims, what="state")
                b_joint[row, column, action] = value

    preferences = np.empty(n_observations, dtype=np.float64)
    for observation in _combinations(modality_dims):
        row = joint_observation_index(observation, modality_dims)
        preferences[row] = sum(
            float(model.C[modality][observation[modality]])
            for modality in range(len(modality_dims))
        )
    return a_joint, b_joint, preferences


def _verify_reduction(
    model: DerivedModel,
    a_joint: ArrayF,
    b_joint: ArrayF,
    preferences: ArrayF,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Check the reduction against numpy's own C-order view of the arrays.

    ``joint_index`` is this module's own arithmetic; the ``reshape`` calls and the
    C-order grids here are numpy's, so a disagreement is a real ordering bug
    rather than two copies of the same arithmetic. Each declared factor tensor is
    compared with the flattened tensor's marginal for that factor, the other axes
    summed out, and the flattened joints are compared with the declared tensors
    reassembled over every row (every observation row for ``A`` and ``C``, every
    ``(state, action)`` column for ``B``).
    """
    factor_dims = tuple(model.factor_dims)
    modality_dims = tuple(model.modality_dims)
    control_dims = tuple(model.control_dims)
    n_states = int(np.prod(factor_dims, dtype=np.int64))
    n_observations = int(np.prod(modality_dims, dtype=np.int64))
    n_actions = int(np.prod(control_dims, dtype=np.int64))
    state_axes = tuple(range(len(factor_dims)))
    state_view = a_joint.reshape(*modality_dims, n_states)

    a_worst = 0.0
    for modality in range(len(modality_dims)):
        keep = tuple(axis for axis in range(len(modality_dims)) if axis != modality)
        marginal = state_view.sum(axis=keep) if keep else state_view
        declared_a = np.asarray(model.A[modality], dtype=np.float64)
        dependencies_a = model.a_dependencies[modality]
        expected_a = np.empty((modality_dims[modality], n_states), dtype=np.float64)
        for coordinates in _combinations(factor_dims):
            state = joint_index(coordinates, factor_dims, what="state")
            coupled = tuple(coordinates[f] for f in dependencies_a)
            for outcome in range(modality_dims[modality]):
                expected_a[outcome, state] = _at(declared_a, (outcome, *coupled))
        a_worst = max(a_worst, float(np.max(np.abs(marginal - expected_a))))

    transition_view = b_joint.reshape(*factor_dims, n_states, n_actions)
    b_worst = 0.0
    for factor in range(len(factor_dims)):
        keep = tuple(axis for axis in state_axes if axis != factor)
        marginal = transition_view.sum(axis=keep) if keep else transition_view
        declared_b = np.asarray(model.B[factor], dtype=np.float64)
        dependencies_b = model.b_dependencies[factor]
        expected_b = np.empty_like(marginal)
        for control in _combinations(model.control_dims):
            action = joint_index(control, model.control_dims, what="control")
            for coordinates in _combinations(factor_dims):
                state = joint_index(coordinates, factor_dims, what="state")
                coupled = tuple(coordinates[g] for g in dependencies_b)
                for following in range(factor_dims[factor]):
                    expected_b[following, state, action] = _at(
                        declared_b, (following, *coupled, control[factor])
                    )
        b_worst = max(b_worst, float(np.max(np.abs(marginal - expected_b))))

    preference_view = preferences.reshape(*modality_dims)
    c_worst = 0.0
    for observation in _combinations(modality_dims):
        built = float(preference_view[observation])
        reference = 0.0
        for modality in range(len(modality_dims)):
            reference += float(model.C[modality][observation[modality]])
        c_worst = max(c_worst, abs(built - reference))

    # Every row, not just the marginals: the state and action grids come from
    # numpy's own C-order arithmetic and the observation rows are decoded by
    # division, while the declared tensors enter only through fancy indexing.
    state_grid = np.stack(np.unravel_index(np.arange(n_states), factor_dims), axis=-1)
    action_grid = np.stack(np.unravel_index(np.arange(n_actions), control_dims), axis=-1)
    row_values = np.stack(
        [
            (np.arange(n_observations, dtype=np.int64) // stride) % dim
            for dim, stride in zip(modality_dims, _row_strides(modality_dims), strict=True)
        ]
    )
    row_expected = np.ones((n_observations, n_states), dtype=np.float64)
    for modality, dim in enumerate(modality_dims):
        declared_likelihood = np.asarray(model.A[modality], dtype=np.float64)
        dependency_axes = tuple(
            state_grid[:, factor] for factor in model.a_dependencies[modality]
        )
        table = np.empty((dim, n_states), dtype=np.float64)
        for outcome in range(dim):
            table[outcome] = declared_likelihood[outcome][dependency_axes]
        for outcome in range(dim):
            row_expected[row_values[modality] == outcome] *= table[outcome]
    a_row_deviation = np.max(np.abs(a_joint - row_expected), axis=1)

    column_expected = np.ones((n_states, n_states, n_actions), dtype=np.float64)
    for factor in range(len(factor_dims)):
        declared_transition = np.asarray(model.B[factor], dtype=np.float64)
        follow_axis = state_grid[:, factor][:, None, None]
        coupled_axes = tuple(
            state_grid[:, g][None, :, None] for g in model.b_dependencies[factor]
        )
        control_axis = action_grid[:, factor][None, None, :]
        column_expected *= declared_transition[(follow_axis, *coupled_axes, control_axis)]
    b_column_deviation = np.max(np.abs(b_joint - column_expected), axis=0)

    row_reference = np.zeros(n_observations, dtype=np.float64)
    for modality in range(len(modality_dims)):
        declared_preferences = np.asarray(model.C[modality], dtype=np.float64)
        row_reference += declared_preferences[row_values[modality]]
    c_row_deviation = np.abs(preferences - row_reference)

    a_mismatched = np.flatnonzero(a_row_deviation > tolerance)
    b_mismatched = np.flatnonzero(b_column_deviation.reshape(-1) > tolerance)
    c_mismatched = np.flatnonzero(c_row_deviation > tolerance)
    b_sample = None
    if b_mismatched.size:
        state_row, action_row = (
            int(value) for value in np.unravel_index(int(b_mismatched[0]), (n_states, n_actions))
        )
        b_sample = (
            _decode_joint(state_row, factor_dims),
            _decode_joint(action_row, control_dims),
        )

    return {
        "method": (
            "each declared factor tensor is compared with the flattened tensor's marginal "
            "for that factor, read back through numpy's own C-order reshape (rightmost axis "
            "fastest) rather than through joint_index; the flattened A, B and C are then "
            "compared with the declared tensors reassembled over every observation row, "
            "every (state, action) column and every preference row"
        ),
        "A_marginals_max_deviation": a_worst,
        "B_marginals_max_deviation": b_worst,
        "C_max_deviation": c_worst,
        "A_rows_compared": n_observations,
        "A_mismatched_rows": int(a_mismatched.size),
        "A_max_row_deviation": float(a_row_deviation.max()),
        "A_sample_mismatched_row": (
            None
            if a_mismatched.size == 0
            else _decode_joint(int(a_mismatched[0]), modality_dims)
        ),
        "B_columns_compared": n_states * n_actions,
        "B_mismatched_columns": int(b_mismatched.size),
        "B_max_column_deviation": float(b_column_deviation.max()),
        "B_sample_mismatched_column": b_sample,
        "C_rows_compared": n_observations,
        "C_mismatched_rows": int(c_mismatched.size),
        "C_max_row_deviation": float(c_row_deviation.max()),
        "C_sample_mismatched_row": (
            None
            if c_mismatched.size == 0
            else _decode_joint(int(c_mismatched[0]), modality_dims)
        ),
        "tolerance": float(tolerance),
    }


def _refuse_inexact_reduction(checks: Mapping[str, Any]) -> None:
    """Refuse a reduction that is not the declared joint on every row.

    A mismatch here is an assembly or ordering bug rather than a modelling gap:
    the same declared tensors produced both sides, so they must agree row by row
    even where a one-factor marginal washes the difference out. Fail closed and
    name the count, the total and one concrete row.
    """
    subjects = (
        (
            "A",
            "observation row",
            "A_mismatched_rows",
            "A_rows_compared",
            "A_sample_mismatched_row",
            "A_max_row_deviation",
        ),
        (
            "B",
            "(state, action) column",
            "B_mismatched_columns",
            "B_columns_compared",
            "B_sample_mismatched_column",
            "B_max_column_deviation",
        ),
        (
            "C",
            "preference row",
            "C_mismatched_rows",
            "C_rows_compared",
            "C_sample_mismatched_row",
            "C_max_row_deviation",
        ),
    )
    for name, unit, count_key, total_key, sample_key, deviation_key in subjects:
        count = int(checks[count_key])
        if count == 0:
            continue
        raise FlatteningNotEquivalent(
            f"the flattened {name} disagrees with the declared tensors on {count} of "
            f"{int(checks[total_key])} {unit}s (worst deviation "
            f"{float(checks[deviation_key]):.3e}); the first is {checks[sample_key]}. Both "
            "sides are assembled from the same declared tensors, so this is an assembly or "
            "ordering bug rather than a modelling gap"
        )


def flatten_model(
    model: DerivedModel,
    *,
    name: str | None = None,
    action_names: Sequence[str] | None = None,
    observation_encoder: Callable[[Observation], int] | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> FlattenedEquivalent:
    """Return the single-factor equivalent of a derived multi-factor model."""
    factor_dims = tuple(model.factor_dims)
    modality_dims = tuple(model.modality_dims)
    control_dims = tuple(model.control_dims)
    n_states = int(np.prod(factor_dims, dtype=np.int64))
    n_observations = int(np.prod(modality_dims, dtype=np.int64))
    n_actions = int(np.prod(control_dims, dtype=np.int64))
    declared_prior = np.asarray(model.E, dtype=np.float64)
    policy_len = model.policy_len
    if policy_len == 1:
        if declared_prior.size != n_actions:
            raise FlatteningNotEquivalent(
                f"the policy prior has {declared_prior.size} entries for {n_actions} "
                "control combinations"
            )
        policy_note = "the declared policy prior is already single-step"
    elif declared_prior.size == n_actions**policy_len and bool(
        np.all(declared_prior == declared_prior[0])
    ):
        policy_note = (
            f"the document declares policy_len={policy_len} with a uniform policy prior over "
            f"{declared_prior.size} policies; its first-step marginal is exactly uniform over "
            "the control combinations, so the flattened single-step prior is the same "
            "distribution. Planning depth is a rung choice, not part of the generative model"
        )
    else:
        raise FlatteningNotEquivalent(
            f"the document declares policy_len={policy_len} with a policy prior whose "
            "first-step marginal is not the declared vector; the flattener refuses to project "
            "it rather than approximating"
        )
    del declared_prior, policy_len

    a_joint, b_joint, preferences = _assemble_joint_tensors(model)

    checks = _verify_reduction(
        model, a_joint, b_joint, preferences, tolerance=tolerance
    )
    _refuse_inexact_reduction(checks)
    prior, prior_check = _solve_prior(model, a_joint, tolerance=tolerance)
    if model.policy_len == 1:
        policy_prior = np.asarray(model.E, dtype=np.float64).copy()
    else:
        policy_prior = np.full(n_actions, 1.0 / n_actions, dtype=np.float64)
    if observation_encoder is not None:
        encoder = observation_encoder
        encoder_source: dict[str, Any] = {"kind": "caller-supplied"}
    else:
        encoder = _default_observation_encoder(modality_dims)
        encoder_source = {
            "kind": "published multi-factor observation key",
            "key": MULTI_FACTOR_OBSERVATION_KEY,
            "ordering": OBSERVATION_ORDERING,
        }
    names = (
        tuple(action_names)
        if action_names is not None
        else tuple(f"u{i}" for i in range(n_actions))
    )
    flat_name = name or f"{model.name}-flattened"
    flat = DiscreteModel.build(
        A=a_joint,
        B=b_joint,
        C=preferences,
        D=prior,
        E=policy_prior,
        action_names=names,
        name=flat_name,
        observation_encoder=encoder,
        positional_actions=True,
    )
    document: dict[str, Any] = {
        "A": a_joint.tolist(),
        "B": b_joint.tolist(),
        "C": preferences.tolist(),
        "D": prior.tolist(),
        "E": policy_prior.tolist(),
        "action_names": list(names),
        "positional_actions": True,
        "name": flat_name,
    }
    provenance: dict[str, Any] = {
        "kind": "flattened-equivalent",
        "name": model.name,
        "factor_names": list(model.factor_names),
        "modality_names": list(model.modality_names),
        "control_names": list(model.control_names),
        "factor_dims": list(factor_dims),
        "modality_dims": list(modality_dims),
        "control_dims": list(control_dims),
        "joint_state_dim": n_states,
        "joint_observation_dim": n_observations,
        "actions": n_actions,
        "positional_actions": True,
        "ordering": {
            "state": STATE_ORDERING,
            "observation": OBSERVATION_ORDERING,
            "action": ACTION_ORDERING,
        },
        "observation_encoder": encoder_source,
        "policy_len": {"declared": model.policy_len, "flattened": 1, "note": policy_note},
        "checks": checks,
        "prior": prior_check.to_dict(),
        "equivalence": {
            "A": "exact product of the declared factorised likelihood",
            "B": "exact product of the declared factorised transitions",
            "C": "exact sum of the declared per-modality log preferences",
            "D": "solved from the declared priors and verified on their overlaps",
            "E": "exact declared single-step policy prior, or the exact uniform first-step "
             "marginal of a uniform multi-step prior",
        },
        "learning": LEARNING_NOTE,
    }
    return FlattenedEquivalent(model=flat, document=document, provenance=provenance)


def flatten_document(
    path: str | Path,
    *,
    abstraction: Mapping[str, Any] | None = None,
    name: str | None = None,
    action_names: Sequence[str] | None = None,
    observation_encoder: Callable[[Observation], int] | None = None,
    pin: str | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> FlattenedEquivalent:
    """Read a declared GNN document and return its flattened equivalent.

    Without an explicit encoder the flattened model reads the published
    multi-factor key (``model_observation_indices``, one index per modality) off the
    observation and composes the indices with the flat row index itself.
    """
    model = load_gnn_model(path, abstraction=dict(abstraction or {}), pin=pin)
    flattened = flatten_model(
        model,
        name=name,
        action_names=action_names,
        observation_encoder=observation_encoder,
        tolerance=tolerance,
    )
    provenance = dict(flattened.provenance) | {"document": str(path)}
    return FlattenedEquivalent(
        model=flattened.model, document=flattened.document, provenance=provenance
    )


__all__ = [
    "ACTION_ORDERING",
    "DEFAULT_TOLERANCE",
    "LEARNING_NOTE",
    "OBSERVATION_ORDERING",
    "STATE_ORDERING",
    "FlattenedEquivalent",
    "FlatteningNotEquivalent",
    "PriorCheck",
    "SupportCensus",
    "flatten_document",
    "flatten_model",
    "joint_index",
    "joint_observation_index",
    "reachable_states",
    "support_census",
]
