"""Reproduce independent checks on the GNN strategies used in play."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import closing
from itertools import product
from math import prod
from pathlib import Path
from typing import Any

import numpy as np

from gnn_cards.agents.trivial import FirstLegalAgent, LastLegalAgent
from gnn_cards.aif.gnn_binding import Decision, GNNPOMDPAgent
from gnn_cards.aif.model import DerivedModel, FloatArray, IntArray
from gnn_cards.aif.render_numpy import EPS, NumPyRenderer
from gnn_cards.api import Action, Agent
from gnn_cards.core.rng import SeedTree
from gnn_cards.engine import EpisodeDecision, Orchestrator
from gnn_cards.games import available_games, load_game, read_game_declaration

SEED = 20261108
BIT_GENERATOR = "PCG64DXSM"
DEALS_PER_CONFIGURATION = 8
MAX_DECISIONS_PER_DEAL = 5
ATOL = 1e-12
DECIMAL_PLACES = 12
RECORD = "src/gnn_cards/validation/golden/model_inference_audit.json"


def exact_marginals(
    model: DerivedModel, evidence: list[FloatArray], priors: tuple[FloatArray, ...]
) -> list[FloatArray]:
    """Sum the complete finite joint update under the renderer's floored factors."""
    states = np.indices(model.factor_dims).reshape(model.n_factors, -1)
    logits = np.zeros(states.shape[1], dtype=np.float64)
    for states_f, prior in zip(states, priors, strict=True):
        logits += np.log(np.maximum(prior[states_f], EPS))
    for tensor, deps, weights in zip(model.A, model.a_dependencies, evidence, strict=True):
        local_states = tuple(states[parent] for parent in deps)
        likelihood = tensor[(slice(None), *local_states)]
        if deps:
            logits += (weights[:, None] * np.log(np.maximum(likelihood, EPS))).sum(axis=0)
        else:
            logits += float(weights @ np.log(np.maximum(likelihood, EPS)))
    joint = np.exp(logits - logits.max())
    joint /= joint.sum()
    return [
        np.bincount(states_f, weights=joint, minlength=size)
        for states_f, size in zip(states, model.factor_dims, strict=True)
    ]


def _evidence(observations: tuple[Any, ...], dimensions: tuple[int, ...]) -> list[FloatArray]:
    """Rebuild categorical or soft evidence without the renderer's observation adapter."""
    vectors = []
    for observation, size in zip(observations, dimensions, strict=True):
        if type(observation) is int and 0 <= observation < size:
            vector = np.zeros(size, dtype=np.float64)
            vector[observation] = 1
        else:
            vector = np.asarray(observation, dtype=np.float64)
            if (
                vector.shape != (size,) or not np.isfinite(vector).all()
                or np.min(vector) < 0 or abs(float(vector.sum()) - 1.0) > ATOL
            ):
                raise ValueError("Invalid observation weights in runtime decision")
        vectors.append(vector)
    return vectors


def _average(
    tensor: FloatArray, dependencies: tuple[int, ...], beliefs: tuple[FloatArray, ...],
) -> FloatArray:
    """Integrate parent axes by successive weighted sums rather than einsum."""
    result = tensor
    for factor in reversed(dependencies):
        result = (result * beliefs[factor]).sum(axis=-1)
    return np.asarray(result, dtype=np.float64)


def independent_transition(
    model: DerivedModel, beliefs: tuple[FloatArray, ...], actions: tuple[int, ...],
) -> tuple[FloatArray, ...]:
    """Predict each successor marginal with the executed control on that factor."""
    return tuple(
        _average(matrix[..., action], parents, beliefs)
        for matrix, parents, action in zip(model.B, model.b_dependencies, actions, strict=True)
    )


def _entropy(distribution: FloatArray) -> FloatArray:
    return np.asarray(
        -(distribution * np.log(np.maximum(distribution, EPS))).sum(axis=0),
        dtype=np.float64,
    )


def independent_policy_scores(
    model: DerivedModel, beliefs: tuple[FloatArray, ...], policies: IntArray,
    *, use_utility: bool = True, use_states_info_gain: bool = True,
) -> FloatArray:
    """Accumulate preference and state information over factored rollouts."""
    scores = np.zeros(len(policies), dtype=np.float64)
    conditional_entropies = [_entropy(matrix) for matrix in model.A]
    for index, policy in enumerate(policies):
        current = beliefs
        for step in policy:
            current = independent_transition(model, current, tuple(int(action) for action in step))
            for matrix, deps, preference, conditional_entropy in zip(
                model.A, model.a_dependencies, model.C, conditional_entropies, strict=True
            ):
                outcomes = _average(matrix, deps, current)
                if use_utility:
                    scores[index] += float(outcomes @ preference)
                if use_states_info_gain:
                    scores[index] += float(
                        _entropy(outcomes) - _average(conditional_entropy, deps, current)
                    )
    return scores


def _recorded(value: float) -> float:
    return round(float(value), DECIMAL_PLACES)


def _probabilities(values: FloatArray) -> list[float]:
    return [_recorded(value) for value in values]


def _policy_table(model: DerivedModel) -> IntArray:
    axes = [range(width) for width in model.control_dims] * model.policy_len
    return np.asarray(list(product(*axes)), dtype=np.int64).reshape(
        -1, model.policy_len, model.n_factors
    )


def _errors(
    renderer: NumPyRenderer, actual: Decision, expected_prior: tuple[FloatArray, ...],
) -> tuple[list[FloatArray], list[float], dict[str, float]]:
    model = renderer.model
    prior_error = max(
        float(np.max(np.abs(p - q))) for p, q in zip(actual.prior, expected_prior, strict=True)
    )
    evidence = _evidence(actual.observations, model.modality_dims)
    reference = exact_marginals(model, evidence, expected_prior)
    distances = [
        float(np.abs(p - q).sum() / 2)
        for p, q in zip(actual.posterior, reference, strict=True)
    ]
    policies = _policy_table(model)
    if not np.array_equal(policies, renderer.policies):
        raise ValueError("Runtime policy index order differs from the declared control product")
    if not 0 <= actual.policy_index < len(policies):
        raise ValueError("Selected policy index lies outside the declared control product")
    if tuple(int(value) for value in policies[actual.policy_index, 0]) != actual.action_indices:
        raise ValueError("Selected policy index differs from the executed control")
    scores = independent_policy_scores(
        model, actual.posterior, policies, use_utility=renderer.use_utility,
        use_states_info_gain=renderer.use_states_info_gain,
    )
    logits = renderer.gamma * scores + np.log(np.maximum(model.E, EPS))
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    distributions = [*actual.prior, *actual.posterior, *reference, actual.q_pi, probabilities]
    normalization = max(abs(float(item.sum()) - 1.0) for item in distributions)
    errors = {
        "max_prior_error": prior_error,
        "max_policy_score_error": float(np.max(np.abs(scores - actual.neg_efe))),
        "max_policy_probability_error": float(np.max(np.abs(probabilities - actual.q_pi))),
        "max_normalization_error": normalization,
    }
    if (
        not all(np.isfinite(item).all() and np.min(item) >= 0 for item in distributions)
        or not np.isfinite(scores).all()
        or not np.isfinite(actual.neg_efe).all()
        or max(errors.values()) > ATOL
    ):
        raise ValueError(f"Inference arithmetic failed for {model.name}: {errors!r}")
    return reference, distances, {name: _recorded(error) for name, error in errors.items()}


def _case(
    renderer: NumPyRenderer, step: EpisodeDecision, actual: Decision,
    previous: Decision | None, action: Action, *, players: int, deal: int, index: int,
) -> dict[str, Any]:
    model = renderer.model
    enabled = step.legal.enabled_actions()
    if actual.action != action or action not in enabled:
        raise ValueError(f"Runtime selected an illegal {model.name} action")
    if {candidate for _, candidate in actual.legal} != set(enabled):
        raise ValueError(f"{model.name} does not model every enabled action")
    if any(not 0 <= policy < len(actual.q_pi) for policy, _ in actual.legal):
        raise ValueError(f"{model.name} associated an action with an unknown policy")
    selected = max(actual.legal, key=lambda candidate: actual.q_pi[candidate[0]])
    if selected != (actual.policy_index, action):
        raise ValueError(f"{model.name} did not select the highest ranked legal candidate")
    if previous is None:
        expected_prior = model.prior_for(actual.observations)
    else:
        expected_prior = independent_transition(model, previous.posterior, previous.action_indices)
    reference, distances, errors = _errors(renderer, actual, expected_prior)
    return {
        "deal": deal,
        "decision": index,
        "players": players,
        "seat": step.observation.player,
        "phase": step.phase or "unlabelled",
        "observations": list(actual.observations),
        "prior_source": "initial" if previous is None else "transition",
        "enabled_actions": len(enabled),
        "mapped_actions": len({candidate for _, candidate in actual.legal}),
        "action": action,
        "policy_index": actual.policy_index,
        "control": list(actual.action_indices),
        "max_factor_tv": _recorded(max(distances)),
        "factors": [
            {
                "name": name,
                "runtime": _probabilities(p),
                "joint_reference": _probabilities(q),
                "total_variation": _recorded(distance),
            }
            for name, p, q, distance in zip(
                model.factor_names, actual.posterior, reference, distances, strict=True
            )
        ],
        **errors,
    }


def _game_audit(name: str) -> dict[str, Any]:
    from gnn_cards.aif import build_game_gnn_agent
    from gnn_cards.dashboard.model_inspection import list_models

    declaration = read_game_declaration(name)
    minimum, maximum = declaration.player_bounds
    document, = [item for item in list_models() if item["id"] == f"{name}-play"]
    cases: list[dict[str, Any]] = []
    skipped: list[int] = []
    settings: list[dict[str, Any]] = []
    renderers: dict[tuple[int, int], GNNPOMDPAgent] = {}
    # A bet after a pass opens Kuhn's return decision for seat zero.
    peer = LastLegalAgent if name == "kuhn" else FirstLegalAgent
    for players in range(minimum, maximum + 1):
        game = load_game(name, players=players)
        start = len(cases)
        for offset in range(DEALS_PER_CONFIGURATION):
            deal = (players - minimum) * DEALS_PER_CONFIGURATION + offset
            seat = offset % players
            key = (players, seat)
            if key not in renderers:
                focal = build_game_gnn_agent(name, seat=seat, players=players)
                digest = focal.receipt["document"]["document_sha256"]
                if digest != document["document"]["sha256"]:
                    raise ValueError(f"Model Lab and Play use different GNN bytes for {name}")
                renderers[key] = focal
            focal = renderers[key]
            roster: list[Agent] = [peer() for _ in range(players)]
            roster[seat] = focal
            engine = Orchestrator(
                game, roster, SeedTree(root_seed=SEED, bit_generator=BIT_GENERATOR),
            )
            with closing(engine.interactive_episode(deal, seat=seat)) as episode:
                step = next(episode, None)
                if step is None:
                    skipped.append(deal)
                    continue
                previous = None
                for index in range(MAX_DECISIONS_PER_DEAL):
                    action = focal.act(step.observation, step.legal)
                    actual = focal.history[-1]
                    cases.append(_case(
                        focal.renderer, step, actual, previous, action,
                        players=players, deal=deal, index=index,
                    ))
                    if index + 1 == MAX_DECISIONS_PER_DEAL:
                        break
                    try:
                        step = episode.send(action)
                    except StopIteration:
                        break
                    previous = actual
        subset = cases[start:]
        if not subset:
            raise ValueError(f"No {name} decision reached at {players} seats")
        settings.append({
            "players": players,
            "decision_seats": sorted({case["seat"] for case in subset}),
            "first_decisions": sum(case["decision"] == 0 for case in subset),
            "later_decisions": sum(case["decision"] > 0 for case in subset),
        })
    renderer = focal.renderer
    model = renderer.model
    distances = [case["max_factor_tv"] for case in cases]
    first = sum(case["decision"] == 0 for case in cases)
    return {
        "game": name,
        "model_id": document["id"],
        "document": document["document"],
        "rules_sha256": declaration.digest,
        "renderer": renderer.receipt(),
        "peer_policy": "last-legal" if name == "kuhn" else "first-legal",
        "joint_assignments": prod(model.factor_dims),
        "conditioned_initialization": model.has_conditioned_prior,
        "players": settings,
        "decisions": len(cases),
        "first_decisions": first,
        "later_decisions": len(cases) - first,
        "terminal_before_decision": skipped,
        "phase_counts": dict(sorted(Counter(case["phase"] for case in cases).items())),
        "mean_max_factor_tv": _recorded(sum(distances) / len(distances)),
        "max_factor_tv": max(distances),
        "max_prior_error": max(case["max_prior_error"] for case in cases),
        "max_policy_score_error": max(case["max_policy_score_error"] for case in cases),
        "max_policy_probability_error": max(case["max_policy_probability_error"] for case in cases),
        "cases": cases,
    }


def build_audit() -> dict[str, Any]:
    """Audit bounded trajectories on every decision game's supported table sizes."""
    games = [_game_audit(name) for name in available_games() if name != "war"]
    return {
        "schema_version": "cardference-model-inference-audit-v2",
        "generated_by": f"uv run python scripts/manuscript/build_inference_audit.py --out {RECORD}",
        "root_seed": SEED,
        "bit_generator": BIT_GENERATOR,
        "deals_per_configuration": DEALS_PER_CONFIGURATION,
        "max_decisions_per_deal": MAX_DECISIONS_PER_DEAL,
        "decimal_places": DECIMAL_PLACES,
        "method": {
            "sampling": (
                "Fixed deal keys for every declared seat count. The focal seat rotates, "
                "uses its shipped GNN policy. Peers use first-legal except in Kuhn, "
                "where last-legal can open a response after a pass. Follow each "
                "trajectory until the decision cap or terminal settlement."
            ),
            "posterior": "Enumerate all factor assignments with weighted log evidence and EPS.",
            "prior": "Independently contract B with the previous runtime marginals and control.",
            "policy": "Independent conditional sums and stable softmax on runtime beliefs.",
            "epsilon": EPS,
            "absolute_tolerance": ATOL,
        },
        "games": games,
        "summary": {
            "games": len(games),
            "configurations": sum(len(game["players"]) for game in games),
            "decisions": sum(game["decisions"] for game in games),
            "first_decisions": sum(game["first_decisions"] for game in games),
            "later_decisions": sum(game["later_decisions"] for game in games),
            "max_marginal_tv": max(game["max_factor_tv"] for game in games),
            "max_prior_error": max(game["max_prior_error"] for game in games),
            "max_policy_score_error": max(game["max_policy_score_error"] for game in games),
            "max_policy_probability_error": max(
                game["max_policy_probability_error"] for game in games
            ),
        },
        "checks": {"acceptance": [
            {"rule": "Finite normalized probability vectors", "passed": True},
            {"rule": "Every legal action has a modeled control", "passed": True},
            {"rule": "Selected policy control and action pass legality checks", "passed": True},
            {"rule": "Play and Model Lab use the same GNN document digest", "passed": True},
            {"rule": "Predictive priors and policy arithmetic within tolerance", "passed": True},
        ]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    audit = build_audit()
    args.out.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = audit["summary"]
    print(
        f"Audited {summary['decisions']} projected decisions across {summary['games']} games "
        f"and {summary['configurations']} seat configurations"
    )


if __name__ == "__main__":
    main()
