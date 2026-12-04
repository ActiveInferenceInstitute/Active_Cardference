"""Name-addressed factories for the strategy zoo (handoff §8.2).

The benchmark configuration names agents as strings. This module is the single
place that resolves those names to fresh agent instances. Factories accept
keyword arguments so callers can pass a model, a rule set, or a seed policy
without the harness knowing agent constructors.

Built-ins registered here are the trivial family plus the rule-based experts
that do not require a game engine to construct. Active-inference factories are
registered lazily and require a ``model`` argument; they are not instantiated by
the registry until a caller supplies one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from gnn_cards.agents.random import RandomAgent
from gnn_cards.agents.trivial import FirstLegalAgent, FixedActionAgent, LastLegalAgent

AgentFactory = Callable[..., Any]

_REGISTRY: dict[str, AgentFactory] = {}


def register(name: str, factory: AgentFactory) -> None:
    """Register ``factory`` under ``name``; re-registration replaces it."""
    if not name:
        raise ValueError("agent name must not be empty")
    _REGISTRY[name] = factory


def build(name: str, **kwargs: Any) -> Any:
    """Instantiate the agent registered as ``name``."""
    try:
        factory = _REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"unknown agent {name!r}; available: {available}") from exc
    return factory(**kwargs)


def available() -> tuple[str, ...]:
    """Return the registered agent names in sorted order."""
    return tuple(sorted(_REGISTRY))


def _aif_pragmatic(**kwargs: Any) -> Any:
    from gnn_cards.agents.aif import ActiveInferenceAgent

    return ActiveInferenceAgent(kwargs.pop("model"), epistemic=False, **kwargs)


def _aif_full(**kwargs: Any) -> Any:
    from gnn_cards.agents.aif import ActiveInferenceAgent

    return ActiveInferenceAgent(kwargs.pop("model"), epistemic=True, **kwargs)


def _aif_learn_a(**kwargs: Any) -> Any:
    from gnn_cards.agents.aif import ActiveInferenceAgent

    return ActiveInferenceAgent(kwargs.pop("model"), epistemic=True, learn_a=True, **kwargs)


def _aif_learn_b(**kwargs: Any) -> Any:
    from gnn_cards.agents.aif import ActiveInferenceAgent

    return ActiveInferenceAgent(kwargs.pop("model"), epistemic=True, learn_b=True, **kwargs)


def _aif_learn_ab(**kwargs: Any) -> Any:
    from gnn_cards.agents.aif import ActiveInferenceAgent

    return ActiveInferenceAgent(
        kwargs.pop("model"), epistemic=True, learn_a=True, learn_b=True, **kwargs
    )


def _aif_plan2(**kwargs: Any) -> Any:
    from gnn_cards.agents.aif import ActiveInferenceAgent

    return ActiveInferenceAgent(kwargs.pop("model"), epistemic=True, horizon=2, **kwargs)


def _aif_plan3(**kwargs: Any) -> Any:
    from gnn_cards.agents.aif import ActiveInferenceAgent

    return ActiveInferenceAgent(kwargs.pop("model"), epistemic=True, horizon=3, **kwargs)


def _aif_si2(**kwargs: Any) -> Any:
    from gnn_cards.agents.aif import ActiveInferenceAgent

    return ActiveInferenceAgent(
        kwargs.pop("model"), epistemic=True, horizon=2, sophisticated=True, **kwargs
    )


def _aif_si3(**kwargs: Any) -> Any:
    from gnn_cards.agents.aif import ActiveInferenceAgent

    return ActiveInferenceAgent(
        kwargs.pop("model"), epistemic=True, horizon=3, sophisticated=True, **kwargs
    )


def _blackjack_basic(**kwargs: Any) -> Any:
    from gnn_cards.agents.rules.blackjack_basic import BlackjackBasicStrategyAgent

    return BlackjackBasicStrategyAgent(**kwargs)


def _blackjack_hilo(**kwargs: Any) -> Any:
    from gnn_cards.agents.rules.blackjack_counting import HiLoCountingAgent

    return HiLoCountingAgent(**kwargs)


def _baccarat_banker(**kwargs: Any) -> Any:
    from gnn_cards.agents.rules.baccarat import BaccaratAgent

    return BaccaratAgent("banker", **kwargs)


def _baccarat_player(**kwargs: Any) -> Any:
    from gnn_cards.agents.rules.baccarat import BaccaratAgent

    return BaccaratAgent("player", **kwargs)


def _baccarat_tie(**kwargs: Any) -> Any:
    from gnn_cards.agents.rules.baccarat import BaccaratAgent

    return BaccaratAgent("tie", **kwargs)


def _rule_informed(**kwargs: Any) -> Any:
    from gnn_cards.agents.rules.decision import RuleInformedAgent

    return RuleInformedAgent(**kwargs)


def _rule_stochastic(**kwargs: Any) -> Any:
    from gnn_cards.agents.rules.decision import RuleInformedAgent

    return RuleInformedAgent(**({"temperature": 0.22} | kwargs))


def _neural_rl(**kwargs: Any) -> Any:
    from gnn_cards.agents.neural import NeuralPolicyAgent

    return NeuralPolicyAgent(**kwargs)


def _gnn(**kwargs: Any) -> Any:
    from gnn_cards.agents.registered_gnn import RegisteredGNNAgent

    return RegisteredGNNAgent(**kwargs)


def _register_builtins() -> None:
    register("random", lambda **kwargs: RandomAgent())
    register("rule-informed", _rule_informed)
    register("rule-stochastic", _rule_stochastic)
    register("neural-rl", _neural_rl)
    register("gnn", _gnn)
    register("first-legal", lambda **kwargs: FirstLegalAgent(**kwargs))
    register("last-legal", lambda **kwargs: LastLegalAgent(**kwargs))
    register("always-call", lambda **kwargs: FixedActionAgent("call", **kwargs))
    register("always-fold", lambda **kwargs: FixedActionAgent("fold", **kwargs))
    register("aif-pragmatic", _aif_pragmatic)
    register("aif-full", _aif_full)
    register("aif-learn-a", _aif_learn_a)
    register("aif-learn-b", _aif_learn_b)
    register("aif-learn-ab", _aif_learn_ab)
    register("aif-plan2", _aif_plan2)
    register("aif-plan3", _aif_plan3)
    register("aif-si2", _aif_si2)
    register("aif-si3", _aif_si3)
    register("blackjack-basic", _blackjack_basic)
    register("blackjack-hilo", _blackjack_hilo)
    register("baccarat-banker", _baccarat_banker)
    register("baccarat-player", _baccarat_player)
    register("baccarat-tie", _baccarat_tie)


_register_builtins()
