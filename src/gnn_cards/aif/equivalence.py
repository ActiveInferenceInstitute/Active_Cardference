"""Cross-renderer equivalence checks (handoff §9).

The same :class:`~gnn_cards.aif.model.DerivedModel` rendered by the NumPy
renderer and by pymdp must produce the same posteriors, the same policy
posterior and the same expected free energy. Handoff §9 states the tolerance:
``1e-6`` in float64, which is a float64-noise-level agreement given that both
renderers implement the same equations.

The report is a value object so tests and the lane report can record the exact
difference that was observed rather than a bare pass/fail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from gnn_cards.aif.model import DerivedModel, FloatArray
from gnn_cards.aif.render_numpy import NumPyRenderer

DEFAULT_TOLERANCE = 1e-6


@dataclass(frozen=True, slots=True)
class Difference:
    """Largest absolute difference observed for one compared quantity."""

    name: str
    max_abs_diff: float
    n_compared: int

    def within(self, tolerance: float) -> bool:
        return self.max_abs_diff <= tolerance


@dataclass(frozen=True, slots=True)
class EquivalenceReport:
    """Result of comparing two renderers on one model."""

    model: str
    backend: str
    tolerance: float
    differences: tuple[Difference, ...]
    steps: int = 1

    @property
    def ok(self) -> bool:
        return all(item.within(self.tolerance) for item in self.differences)

    @property
    def worst(self) -> Difference:
        return max(self.differences, key=lambda item: item.max_abs_diff)

    def to_json(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "backend": self.backend,
            "tolerance": self.tolerance,
            "steps": self.steps,
            "ok": self.ok,
            "worst": {"name": self.worst.name, "max_abs_diff": self.worst.max_abs_diff},
            "differences": {
                item.name: {
                    "max_abs_diff": item.max_abs_diff,
                    "n_compared": item.n_compared,
                    "within": item.within(self.tolerance),
                }
                for item in self.differences
            },
        }

    def summarize(self) -> str:
        worst = self.worst
        status = "ok" if self.ok else "FAILED"
        return (
            f"{self.model} {self.backend} equivalence {status}: worst "
            f"{worst.name}={worst.max_abs_diff:.3e} <= {self.tolerance:.1e} "
            f"over {self.steps} step(s)"
        )


def assert_equivalent(report: EquivalenceReport) -> None:
    """Raise ``AssertionError`` with the offending quantity when out of tolerance."""

    if not report.ok:
        failing = [item for item in report.differences if not item.within(report.tolerance)]
        detail = ", ".join(f"{item.name}={item.max_abs_diff:.3e}" for item in failing)
        raise AssertionError(f"{report.summarize()} (failing: {detail})")


def _difference(name: str, left: FloatArray, right: FloatArray) -> Difference:
    deltas = np.abs(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64))
    return Difference(
        name=name,
        max_abs_diff=float(deltas.max()) if deltas.size else 0.0,
        n_compared=int(deltas.size),
    )


def compare_backends(
    model: DerivedModel,
    observations: npt.ArrayLike | list[Any] | tuple[Any, ...],
    *,
    prior: list[FloatArray] | tuple[FloatArray, ...] | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
    num_iter: int = 16,
    gamma: float = 1.0,
    use_utility: bool = True,
    use_states_info_gain: bool = True,
    pymdp_renderer: Any = None,
) -> EquivalenceReport:
    """Compare the NumPy and pymdp renderers on one observation."""

    from gnn_cards.aif.render_pymdp import PymdpRenderer

    numpy_renderer = NumPyRenderer(
        model,
        gamma=gamma,
        num_iter=num_iter,
        use_utility=use_utility,
        use_states_info_gain=use_states_info_gain,
    )
    other = pymdp_renderer or PymdpRenderer(
        model,
        gamma=gamma,
        num_iter=num_iter,
        use_utility=use_utility,
        use_states_info_gain=use_states_info_gain,
    )
    initial = prior
    qs_numpy = numpy_renderer.infer_states(observations, initial)
    qs_pymdp = other.infer_states(observations, initial)

    differences = [
        _difference(f"posterior[{name}]", left, right)
        for name, left, right in zip(model.factor_names, qs_numpy, qs_pymdp, strict=True)
    ]
    q_pi_numpy, neg_efe_numpy = numpy_renderer.infer_policies(qs_numpy)
    q_pi_pymdp, neg_efe_pymdp = other.infer_policies(qs_pymdp)
    differences.append(_difference("q_pi", q_pi_numpy, q_pi_pymdp))
    differences.append(_difference("neg_efe", neg_efe_numpy, neg_efe_pymdp))
    return EquivalenceReport(
        model=model.name,
        backend="pymdp",
        tolerance=tolerance,
        differences=tuple(differences),
    )


def compare_sequence(
    model: DerivedModel,
    steps: list[tuple[list[Any], list[int]]],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    num_iter: int = 16,
    gamma: float = 1.0,
    use_utility: bool = True,
    use_states_info_gain: bool = True,
) -> EquivalenceReport:
    """Compare both renderers step by step, including the empirical prior path.

    ``steps`` holds ``(observations, previous_action)`` pairs. The first step's
    action is unused; later steps propagate the previous posterior through
    ``B[..., action]`` exactly as a running agent does, so this exercises
    ``update_empirical_prior`` as well as the one-step update.
    """

    from gnn_cards.aif.render_pymdp import PymdpRenderer

    numpy_renderer = NumPyRenderer(
        model,
        gamma=gamma,
        num_iter=num_iter,
        use_utility=use_utility,
        use_states_info_gain=use_states_info_gain,
    )
    pymdp_renderer = PymdpRenderer(
        model,
        gamma=gamma,
        num_iter=num_iter,
        use_utility=use_utility,
        use_states_info_gain=use_states_info_gain,
    )

    differences: list[Difference] = []
    posterior_numpy: list[FloatArray] | None = None
    posterior_pymdp: list[FloatArray] | None = None
    prior_numpy: list[FloatArray] | None = None
    prior_pymdp: list[FloatArray] | None = None

    for index, (observations, action) in enumerate(steps):
        if index > 0:
            if posterior_numpy is None or posterior_pymdp is None or not action:
                raise ValueError("later steps need the previous action")
            prior_numpy = numpy_renderer.empirical_prior(action, posterior_numpy)
            prior_pymdp = pymdp_renderer.empirical_prior(action, posterior_pymdp)
        posterior_numpy = numpy_renderer.infer_states(observations, prior_numpy)
        posterior_pymdp = pymdp_renderer.infer_states(observations, prior_pymdp)
        differences.extend(
            _difference(f"step{index}.posterior[{name}]", left, right)
            for name, left, right in zip(
                model.factor_names, posterior_numpy, posterior_pymdp, strict=True
            )
        )
        q_pi_numpy, neg_efe_numpy = numpy_renderer.infer_policies(posterior_numpy)
        q_pi_pymdp, neg_efe_pymdp = pymdp_renderer.infer_policies(posterior_pymdp)
        differences.append(_difference(f"step{index}.q_pi", q_pi_numpy, q_pi_pymdp))
        differences.append(_difference(f"step{index}.neg_efe", neg_efe_numpy, neg_efe_pymdp))

    return EquivalenceReport(
        model=model.name,
        backend="pymdp",
        tolerance=tolerance,
        differences=tuple(differences),
        steps=len(steps),
    )
