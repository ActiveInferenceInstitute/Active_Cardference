"""Serialize decisions from the human seat's running GNN agent."""

from typing import Any

from gnn_cards.aif.gnn_binding import Decision, GNNPOMDPAgent
from gnn_cards.api import Action, Observation


def _action_label(game: str, obs: Observation, action: Action) -> str:
    labels = obs.visible.get("action_labels", {})
    if str(action) in labels:
        return str(labels[str(action)])
    if game == "draw5" and isinstance(action, int):
        slots = [str(index + 1) for index in range(5) if action & (1 << index)]
        return "Draw slots " + ", ".join(slots) if slots else "Stand pat"
    return str(action).replace("_", " ").capitalize()


def decision_view(
    game: str, agent: GNNPOMDPAgent, decision: Decision, obs: Observation
) -> dict[str, Any]:
    """Expose only the selected seat's encoded evidence and model outputs."""

    axes = agent.model.metadata["axis_labels"]
    factors = [
        {
            "id": key, "name": axes["factors"][key][0], "labels": axes["factors"][key][1],
            "prior": before.tolist(), "posterior": after.tolist(),
        }
        for key, before, after in zip(
            agent.model.factor_names, decision.prior, decision.posterior, strict=True
        )
    ]
    observations = []
    for key, value in zip(agent.model.modality_names, decision.observations, strict=True):
        name, labels = axes["modalities"][key]
        evidence = labels[value] if isinstance(value, int) else "Unobserved forecast"
        observations.append({"name": name, "evidence": evidence})
    policies = {index for index, _ in decision.legal}
    legal_mass = sum(float(decision.q_pi[index]) for index in policies)
    options = [
        {
            "policy": index, "action": action, "label": _action_label(game, obs, action),
            "negative_efe": float(decision.neg_efe[index]),
            "probability": float(decision.q_pi[index]),
            "legal_probability": float(decision.q_pi[index]) / legal_mass,
        }
        for index, action in decision.legal
    ]
    document = agent.receipt["document"]
    return {
        "factors": factors, "observations": observations, "candidates": options,
        "selected_policy": decision.policy_index, "selected_action": decision.action,
        "model_id": f"{game}-play", "legal_policy_mass": legal_mass,
        "document_sha256": document["document_sha256"],
        "runtime_parser": document.get("runtime_parser"),
    }
