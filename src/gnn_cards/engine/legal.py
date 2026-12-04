"""L3 legal action computation via game hooks.

Handoff §7.2. The orchestrator asks the game hook for the legal actions at the
current decision point. This module is the shared entry point: it validates the
hook's answer, keeps legality out of the engine core, and gives the harness one
place to reject an action an agent was not entitled to play.
"""

from __future__ import annotations

from typing import Any

from gnn_cards.api import Action, LegalActions
from gnn_cards.core.zones import State
from gnn_cards.engine.hooks import GameHooks, HookContractError, IllegalActionError


def legal_actions(state: State, seat: int, hooks: GameHooks) -> LegalActions:
    """Return the validated legal actions for ``seat`` in ``state``.

    Games implement ``hooks.legal_actions``; the engine core must not contain
    game-specific legality rules. The hook's answer is checked here so a buggy
    game cannot hand an agent an empty or malformed action set.
    """
    if isinstance(seat, bool) or not isinstance(seat, int) or seat < 0:
        raise HookContractError(f"seat must be a non-negative int, got {seat!r}")
    if state.n_players and seat >= state.n_players:
        raise HookContractError(f"seat {seat} is not a seat (n_players={state.n_players})")
    result = hooks.legal_actions(state, seat)
    if not isinstance(result, LegalActions):
        raise HookContractError(
            f"{hooks.name}: legal_actions must return LegalActions, got {type(result).__name__}"
        )
    return result


def action_names(legal: LegalActions) -> tuple[str, ...]:
    """Return the legal actions as strings, for specs, logs, and tests."""
    return tuple(str(action) for action in legal.actions)


def is_legal(action: Action, legal: LegalActions) -> bool:
    """Return whether ``action`` is in the legal set (mask respected)."""
    for index, candidate in enumerate(legal.actions):
        if candidate == action:
            return legal.mask is None or bool(legal.mask[index])
    return False


def require_legal(
    action: Action, legal: LegalActions, *, seat: int, phase: str | None = None
) -> Action:
    """Return ``action`` when it is legal, otherwise raise ``IllegalActionError``."""
    if not is_legal(action, legal):
        where = f" in phase {phase!r}" if phase else ""
        raise IllegalActionError(
            f"seat {seat} played {action!r}{where}; legal actions are {action_names(legal)}"
        )
    return action


def mask_array(legal: LegalActions, actions: tuple[Any, ...]) -> list[bool]:
    """Project ``legal`` onto a fixed action vocabulary (harness helper).

    A name that is present but masked off is ``False``, so a fixed vocabulary's
    index space and the mask agree: the mask says which indices are playable and
    never renumbers them.
    """
    return [is_legal(action, legal) for action in actions]
