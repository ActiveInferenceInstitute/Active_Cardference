"""Dirichlet expected counts for the seat-relative GNN play profiles."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from gnn_cards.aif.model import DerivedModel, FloatArray

if TYPE_CHECKING:
    from gnn_cards.aif.gnn_binding import Decision

LearningMode = Literal["fixed", "a", "b", "ab"]
LEARNING_MODES = ("fixed", "a", "b", "ab")
LEARNING_CHECKPOINT_VERSION = "gnn-play-dirichlet-v1"
DEFAULT_PRIOR_STRENGTH = 8.0
_UPDATE_KEYS = ("a", "b", "b_context", "terminal")

_TERMINAL_BINS: dict[str, tuple[str, str, str]] = {
    "hearts": ("payoff ≤ -7", "-7 < payoff < 0", "payoff = 0"),
    "hanabi": ("score 0-7", "score 8-16", "score 17-25"),
    "klondike": ("incomplete", "unused", "solved"),
}


def terminal_payoff_bins(game: str) -> tuple[str, str, str]:
    """Bins for the seat's terminal consequence proxy, in forecast axis order."""

    return _TERMINAL_BINS.get(game, ("negative payoff", "zero payoff", "positive payoff"))


def terminal_payoff_index(game: str, payoff: float) -> int:
    """Map the engine's settled seat payoff to a declared consequence category."""

    if not math.isfinite(payoff):
        raise ValueError("a terminal payoff must be finite")
    if game == "hearts":
        return 0 if payoff <= -7 else 1 if payoff < 0 else 2
    if game == "hanabi":
        return 0 if payoff < 8 else 1 if payoff < 17 else 2
    if game == "klondike":
        return 2 if payoff == 1 else 0
    return 0 if payoff < 0 else 2 if payoff > 0 else 1


def parameter_inventory(
    model: DerivedModel, mode: LearningMode = "fixed", *, adaptive: bool = False,
) -> dict[str, Any]:
    """Partition the deployed A-E entries and count independent simplex dimensions.

    For a learned family, only supported cells in columns with at least two
    outcomes can vary. Fixed cells include structural zeros and deterministic
    columns. A fitted, frozen model retains its fit capacity in the inventory.
    """

    families = {}
    arrays = {"A": model.A, "B": model.B, "C": model.C, "D": model.D, "E": (model.E,)}
    for family, tensors in arrays.items():
        stored = sum(tensor.size for tensor in tensors)
        cells = dof = 0
        if family.lower() in mode and family in ("A", "B"):
            for tensor in tensors:
                support = np.count_nonzero(tensor > 0, axis=0)
                cells += int(support[support > 1].sum())
                dof += int(np.maximum(support - 1, 0).sum())
        families[family] = {
            "stored_tensor_cells": stored,
            "fixed_tensor_cells": stored - cells,
            "learnable_tensor_cells": cells,
            "learnable_dof": dof,
            "runtime_learnable_cells": cells if adaptive else 0,
        }
    return {
        "mode": mode,
        "adaptive": adaptive,
        **{key: sum(item[key] for item in families.values()) for key in families["A"]},
        "families": families,
    }


def _parent_mass(beliefs: tuple[FloatArray, ...], dependencies: tuple[int, ...]) -> FloatArray:
    mass = np.asarray(1.0)
    for factor in dependencies:
        mass = np.multiply.outer(mass, beliefs[factor])
    return mass


def _mean(alpha: FloatArray) -> FloatArray:
    return alpha / alpha.sum(axis=0, keepdims=True)


class ABParameterLearning:
    """Own a profile's fit state and accumulate counts from committed decisions.

    A whole episode uses a single model. Only completed episodes contribute
    sufficient statistics, and restarting discards any pending observations.
    """

    def __init__(
        self, model: DerivedModel, *, game: str, document_sha256: str, mode: LearningMode,
        prior_strength: float, checkpoint: Mapping[str, Any] | None = None,
        adapt_checkpoint: bool = False,
    ) -> None:
        self.game = game
        self.document_sha256 = document_sha256
        self.mode = mode
        self.adaptive = checkpoint is None or adapt_checkpoint
        self.model = replace(model, metadata={
            **model.metadata,
            "scope": (
                "Seat-relative, one-step categorical forecast. The enabled A/B families can be "
                "fitted from seat-visible observations and settled seat payoffs."
            ),
            "learning": {
                "mode": mode,
                "adaptive": self.adaptive,
                "version": LEARNING_CHECKPOINT_VERSION,
                "terminal_payoff_bins": list(terminal_payoff_bins(game)),
            },
        })
        self.episodes = 0
        self.updates = dict.fromkeys(_UPDATE_KEYS, 0)
        self.prior_strength = self._positive_strength(
            prior_strength if checkpoint is None else checkpoint.get("prior_strength")
        )
        self._alpha = {
            key: tuple(self.prior_strength * tensor for tensor in tensors)
            for key, tensors in (("a", model.A), ("b", model.B)) if key in mode
        }
        if checkpoint is not None:
            self._load_checkpoint(checkpoint)
        self._pending = {
            key: tuple(np.zeros_like(tensor) for tensor in tensors)
            for key, tensors in self._alpha.items()
        } if self.adaptive else {}
        self._pending_updates = dict.fromkeys(_UPDATE_KEYS, 0)
        self._previous: Decision | None = None
        self._closed = False

    @staticmethod
    def _positive_strength(value: Any) -> float:
        float_limits = np.finfo(np.float64)
        if (type(value) not in (int, float)
                or not float(float_limits.tiny) <= value <= float(float_limits.max) / 2):
            raise ValueError("Dirichlet prior strength must have a finite normal float64 value")
        return float(value)

    def _load_checkpoint(self, checkpoint: Mapping[str, Any]) -> None:
        signature = (checkpoint.get("version"), checkpoint.get("game"),
                     checkpoint.get("document_sha256"), checkpoint.get("mode"))
        if signature != (
            LEARNING_CHECKPOINT_VERSION, self.game, self.document_sha256, self.mode,
        ):
            raise ValueError("GNN checkpoint version, game, document, or learning mode mismatch")
        episodes = checkpoint.get("episodes")
        updates = checkpoint.get("updates")
        if (type(episodes) is not int or episodes < 0 or not isinstance(updates, Mapping)
                or set(updates) != set(_UPDATE_KEYS)
                or any(type(value) is not int or value < 0 for value in updates.values())
                or updates["b"] != updates["b_context"] + updates["terminal"]):
            raise ValueError("invalid GNN checkpoint update counts")
        concentrations = checkpoint.get("concentrations")
        if not isinstance(concentrations, Mapping) or concentrations.keys() != self._alpha.keys():
            raise ValueError("invalid GNN checkpoint concentration families")
        estimates: dict[str, tuple[FloatArray, ...]] = {}
        for family, declared in (("a", self.model.A), ("b", self.model.B)):
            arrays = self._checkpoint_arrays(checkpoint.get(family.upper()), declared)
            if family in self._alpha:
                prior = self._alpha[family]
                alpha = self._checkpoint_arrays(concentrations[family], prior)
                for values, baseline, fitted in zip(alpha, prior, arrays, strict=True):
                    eligible = (baseline > 0) & (np.count_nonzero(baseline > 0, axis=0) > 1)
                    if (np.any(values < baseline) or not np.isfinite(values.sum(axis=0)).all()
                            or not np.array_equal(values[~eligible], baseline[~eligible])
                            or not np.allclose(fitted, _mean(values), rtol=0, atol=1e-12)):
                        raise ValueError("GNN checkpoint concentrations disagree with their model")
                self._alpha[family] = alpha
            elif any(not np.array_equal(x, y) for x, y in zip(arrays, declared, strict=True)):
                raise ValueError("GNN checkpoint changed a fixed tensor family")
            estimates[family] = arrays
        self.model = replace(self.model, A=estimates["a"], B=estimates["b"]).readonly()
        self.episodes = episodes
        self.updates = dict(updates)

    @staticmethod
    def _checkpoint_arrays(
        supplied: Any, declared: tuple[FloatArray, ...],
    ) -> tuple[FloatArray, ...]:
        if not isinstance(supplied, (list, tuple)) or len(supplied) != len(declared):
            raise ValueError("invalid GNN checkpoint tensor list")
        try:
            arrays = tuple(np.array(value, dtype=np.float64) for value in supplied)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("invalid GNN checkpoint tensor entries") from exc
        for array, base in zip(arrays, declared, strict=True):
            if (array.shape != base.shape or not np.isfinite(array).all()
                    or not np.array_equal(array > 0, base > 0) or np.any(array < 0)):
                raise ValueError("GNN checkpoint tensor dimensions or support disagree")
        return arrays

    def checkpoint(self) -> dict[str, Any]:
        """Serialize completed-episode estimates and their resumable concentrations."""

        return {
            "version": LEARNING_CHECKPOINT_VERSION,
            "game": self.game,
            "document_sha256": self.document_sha256,
            "mode": self.mode,
            "prior_strength": self.prior_strength,
            "episodes": self.episodes,
            "updates": dict(self.updates),
            "terminal_payoff_bins": list(terminal_payoff_bins(self.game)),
            "A": [tensor.tolist() for tensor in self.model.A],
            "B": [tensor.tolist() for tensor in self.model.B],
            "concentrations": {
                key: [tensor.tolist() for tensor in tensors]
                for key, tensors in self._alpha.items()
            },
        }

    def inventory(self) -> dict[str, Any]:
        return parameter_inventory(self.model, self.mode, adaptive=self.adaptive)

    def reset(self) -> None:
        self._previous = None
        self._closed = False
        for tensors in self._pending.values():
            for tensor in tensors:
                tensor.fill(0)
        self._pending_updates = dict.fromkeys(_UPDATE_KEYS, 0)

    def record(self, decision: Decision) -> None:
        """Count the observed context and, if available, a focal context transition."""

        if not self.adaptive:
            return
        if self._closed:
            raise ValueError("reset the GNN learner before starting another episode")
        if "a" in self._pending:
            # Play profiles expose only modality 0 at decision time. Modality 1
            # is a deterministic forecast readout, not another observation.
            a = self.model.A[0]
            observed = int(decision.observations[0])
            parent_mass = _parent_mass(decision.posterior, self.model.a_dependencies[0])
            supported = (a[observed] > 0) & (np.count_nonzero(a > 0, axis=0) > 1)
            self._pending["a"][0][observed] += parent_mass * supported
            self._pending_updates["a"] += 1
        if self._previous is not None and "b" in self._pending:
            self._record_transition(self._previous, 0, decision.posterior[0], "b_context")
        self._previous = decision

    def _record_transition(
        self, previous: Decision, factor: int, next_belief: FloatArray, update: str,
    ) -> None:
        """Approximate the adjacent pair posterior using local backward correction."""

        control = previous.action_indices[factor]
        kernel = self.model.B[factor][..., control]
        parent_mass = _parent_mass(previous.posterior, self.model.b_dependencies[factor])
        joint = (kernel * parent_mass).reshape(kernel.shape[0], -1)
        prediction = joint.sum(axis=1)
        correction = np.divide(
            next_belief, prediction, out=np.zeros_like(prediction), where=prediction > 0,
        )
        corrected = (joint * correction[:, None]).reshape(kernel.shape)
        total = corrected.sum()
        if total > 0:
            eligible = np.count_nonzero(kernel > 0, axis=0) > 1
            self._pending["b"][factor][..., control] += (corrected / total) * eligible
            self._pending_updates["b"] += 1
            self._pending_updates[update] += 1

    def finish(self, payoff: float) -> DerivedModel:
        """Apply counts after settlement and return the next episode's model."""

        if not self.adaptive or self._closed:
            return self.model
        if self._previous is not None and "b" in self._pending:
            category = terminal_payoff_index(self.game, payoff)
            next_belief = np.zeros(self.model.factor_dims[1], dtype=np.float64)
            next_belief[category] = 1.0
            self._record_transition(self._previous, 1, next_belief, "terminal")
        changes: dict[str, Any] = {}
        for family, tensors in self._pending.items():
            if self._pending_updates[family]:
                updated = []
                old_estimates = self.model.A if family == "a" else self.model.B
                for alpha, counts, previous in zip(
                    self._alpha[family], tensors, old_estimates, strict=True,
                ):
                    alpha += counts
                    updated.append(np.where(counts.any(axis=0), _mean(alpha), previous))
                changes[family.upper()] = tuple(updated)
        if changes:
            self.model = replace(self.model, **changes).readonly()
        self.episodes += 1
        for key, count in self._pending_updates.items():
            self.updates[key] += count
        self._closed = True
        return self.model
