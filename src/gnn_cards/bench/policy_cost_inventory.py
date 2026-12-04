"""Account for the storage and algorithmic work of the five shipped policies."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import numpy.typing as npt

from gnn_cards.agents.neural import HIDDEN, NeuralPolicyAgent, checkpoint_identity
from gnn_cards.agents.rules.decision import RuleInformedAgent
from gnn_cards.aif.gnn_binding import GNNPOMDPAgent
from gnn_cards.aif.render_numpy import NumPyRenderer
from gnn_cards.api import Agent

# These terms describe the existing implementations. The same feature function
# supplies the hand-coded policies and the input features of the neural policy.
_FEATURES = {
    "baccarat": "O(K), one wager score lookup per action",
    "blackjack": "O(K), total/pair table and legal-action membership/fallback",
    "draw5": "O(n + choose(n,5) + K), one hand evaluation and K exchange-mask scores",
    "hanabi": "O(F + V + sum_j X_j), one visible-card census and one support/hint scan per action",
    "hearts": "O(T + K), one public trick scan and one card score per action",
    "holdem": "O(n + choose(n,5) + K), one best-of-five enumeration and K betting scores",
    "klondike": "O(K), indexed visible columns and a fixed number of foundations per move",
    "kuhn": "O(K), private rank and last public action then K lookups",
    "leduc": "O(K), private rank and public pair then K lookups",
    "uno": "O(n + K), one own-hand color histogram and indexed action features",
}
_GNN_CODECS = {
    "baccarat": "O(K), constant signal and one wager class per candidate",
    "blackjack": "O(K(n + K)) with a warm value cache, plus cache-miss value computation",
    "draw5": "O((K+1)(n + choose(n,5))), repeated hand scans per candidate",
    "hanabi": "O(K + sum_hint X_j + K_own(F + V + F_b)), recensus per own-slot action",
    "hearts": "O(n + S + K(1+T)), own-hand/point signal and per-candidate trick scan",
    "holdem": "O((K+1)(n + choose(n,5)) + KS), repeated hand evaluation and call pot scan",
    "klondike": "O(K), bounded-length move parsing and indexed column inspection",
    "kuhn": "O(K), seat-private rank signal and candidate encoding",
    "leduc": "O(K), seat-private rank, public pair, and candidate encoding",
    "uno": "O(S + K(1+n)), opponent hand-count signal and per-candidate color census",
}

COMPLEXITY_SYMBOLS = {
    "K": "number of concrete enabled actions in the supplied decision",
    "L": "number of declared action entries, including any masked entries",
    "n": "number of cards scanned in the acting hand or combined hand and board",
    "S": "number of seats",
    "T": "number of publicly played cards in the current trick",
    "F": "number of possible Hanabi color/rank types",
    "V": "number of visible partner and discarded Hanabi cards",
    "F_b": "number of cards in public Hanabi fireworks",
    "X_j": "local Hanabi slot clue-support size or target hand size for hint j",
    "K_own": "number of candidate Hanabi own-slot actions",
    "M": "sum of stored likelihood tensor entries across observation modalities",
    "B_s": "sum of transition tensor entries in one selected control slice per factor",
    "J": "sum of A_m dependency-axis counts times their state-axis products",
    "Q": "sum of marginal hidden-state cardinalities across factors",
    "I": "number of fixed-point state-inference iterations in the multi-factor renderer",
    "P": "number of declared policies scored before concrete action selection",
    "H": "GNN policy horizon",
    "D": "neural features per legal action",
    "U": "number of neural hidden units",
}


def _array(name: str, value: npt.NDArray[Any]) -> dict[str, Any]:
    return {
        "name": name, "shape": list(value.shape), "dtype": str(value.dtype),
        "elements": int(value.size), "nonzero": int(np.count_nonzero(value)),
        "bytes": int(value.nbytes),
    }


def _gnn_inventory(agent: GNNPOMDPAgent) -> dict[str, Any]:
    model = agent.model
    tensors = [
        _array(f"{name}[{index}]", value)
        for name, group in (("A", model.A), ("B", model.B), ("C", model.C), ("D", model.D))
        for index, value in enumerate(group)
    ]
    tensors.append(_array("E", model.E))
    renderer = agent.renderer
    if not isinstance(renderer, NumPyRenderer):
        raise TypeError("the shipped policy cost inventory requires the NumPy renderer")
    runtime_cache = [
        _array("agent_policy_table", agent._policy_table),
        _array("renderer_policy_table", renderer.policies),
        *[_array(f"likelihood_entropy[{m}]", array) for m, array in enumerate(renderer._h_A)],
    ]
    return {
        "kind": "fixed_generative_tensors",
        "arrays": tensors,
        "fixed_model_entries": sum(array["elements"] for array in tensors),
        "fixed_model_bytes": sum(array["bytes"] for array in tensors),
        "learned_parameters": 0,
        "runtime_trainable_parameters": 0,
        "runtime_cache_arrays": runtime_cache,
        "runtime_cache_bytes": sum(array["bytes"] for array in runtime_cache),
        "factor_dims": model.factor_dims,
        "modality_dims": model.modality_dims,
        "control_dims": model.control_dims,
        "policy_horizon": model.policy_len,
        "model_policies": model.n_policies(),
        "state_inference_iterations": renderer.num_iter,
        "likelihood_entries": sum(array.size for array in model.A),
        "transition_entries_per_rollout_step": sum(array[..., 0].size for array in model.B),
        "state_marginal_entries": sum(model.factor_dims),
        "likelihood_contraction_size": sum(
            len(dependencies) * array[0].size
            for dependencies, array in zip(model.a_dependencies, model.A, strict=True)
        ),
        "document_sha256": agent.receipt["document"]["document_sha256"],
        "backend": agent.backend,
        "gamma": renderer.gamma,
        "utility": renderer.use_utility,
        "state_information_gain": renderer.use_states_info_gain,
        "scope": "One set of model tensors; shared across seats within a process. Cache arrays "
                 "are per-agent. Excludes Python objects, belief/trace history and temporaries.",
    }


def policy_inventory(
    agent: Agent | GNNPOMDPAgent, game: str, *, checkpoint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read actual installed policy arrays after the agent has been reset."""
    budget = asdict(agent.compute_budget)
    if isinstance(agent, GNNPOMDPAgent):
        return _gnn_inventory(agent) | {"compute_budget": budget}
    if isinstance(agent, NeuralPolicyAgent):
        weights = agent.weights
        inputs = weights.size // HIDDEN - 2
        first_layer = inputs * HIDDEN
        return {
            "kind": "learned_neural_checkpoint",
            "arrays": [
                _array("input_weights", weights[:first_layer].reshape(inputs, HIDDEN)),
                _array("hidden_bias", weights[first_layer:-HIDDEN]),
                _array("output_weights", weights[-HIDDEN:]),
            ],
            "fixed_model_entries": 0,
            "fixed_model_bytes": 0,
            "learned_parameters": int(weights.size),
            "learned_weight_bytes": int(weights.nbytes),
            "runtime_trainable_parameters": 0,
            "features_per_action": inputs,
            "hidden_units": HIDDEN,
            "checkpoint": (
                checkpoint_identity(game) if agent.uses_packaged_checkpoint else checkpoint
            ),
            "compute_budget": budget,
            "scope": "One trained weight vector. Shared feature code uses hand-written rules. "
                     "Evaluation performs no training updates.",
        }
    inventory = {
        "arrays": [], "fixed_model_entries": 0, "fixed_model_bytes": 0,
        "learned_parameters": 0, "runtime_trainable_parameters": 0, "compute_budget": budget,
    }
    if isinstance(agent, RuleInformedAgent):
        return inventory | {
            "kind": "hand_written_heuristic", "temperature": agent.temperature,
            "scope": "Fixed rule tables, score constants and feature logic in source. "
                     "The array and learned-parameter counts exclude these code constants.",
        }
    return inventory | {"kind": "uniform_legal_sampler"}


def policy_complexity(game: str, policy: str) -> dict[str, str]:
    """Report symbolic work for the current unbatched strategy implementations."""
    mask = "O(L) only if the supplied legal list includes a mask"
    if policy == "gnn":
        result = {
            "projection_encoding": _GNN_CODECS[game],
            "inference_and_selection": "O(M + I(Q+J) + PH(B_s+M) + P + K) for shipped H=1",
            "replay_commit": "O(K) for shipped H=1",
        }
        if game == "blackjack":
            result["cache_miss"] = (
                "Computes stand, hit, and split values. For R draw ranks and Z dealer endings, "
                "the uncached value work is O(R(n+Z) + R²(1+Z)); a separate dealer cache "
                "can also require an S17 dealer distribution on first use of an upcard."
            )
        return result | {"legal_mask": mask}
    if policy == "random":
        return {"projection_encoding": "none", "inference_and_selection": "O(1) draw",
                "legal_mask": mask}
    if policy == "neural-rl":
        score = "O(KDU + KU + K); single-action decisions bypass features and neural scoring"
    elif policy == "rule-stochastic":
        score = "O(K) for temperature, softmax and categorical sampling"
    else:
        score = "O(K) for deterministic argmax"
    return {"projection_encoding": _FEATURES[game], "inference_and_selection": score,
            "legal_mask": mask}
