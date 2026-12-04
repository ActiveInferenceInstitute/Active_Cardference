"""L3 deterministic replay helpers.

Handoff §5.6: every episode is a replayable event log, and replay must
reconstruct the same state without hidden randomness. The orchestrator records
the log in ``EpisodeResult.metadata["log"]``; these helpers fold it back and
produce the digests used by the validation suite to prove determinism.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from gnn_cards.api import EpisodeResult
from gnn_cards.core.deck import DeckSpec
from gnn_cards.core.log import EventLog, state_snapshot
from gnn_cards.core.zones import State
from gnn_cards.engine.hooks import EngineError

LOG_KEY = "log"


def _digest(document: Any) -> str:
    text = json.dumps(document, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def state_digest(state: State) -> str:
    """Return the canonical digest of a state snapshot."""
    return _digest(state_snapshot(state))


def log_text(result: EpisodeResult) -> str:
    """Return the recorded event log of ``result``."""
    text = result.metadata.get(LOG_KEY)
    if not isinstance(text, str):
        raise EngineError(
            "episode result carries no event log; run the orchestrator with record_log=True"
        )
    return text


def log_digest(text: str) -> str:
    """Return the digest of a serialized event log."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def replay_log(text: str, deck: DeckSpec) -> State:
    """Fold a serialized event log back into its final state.

    ``EventLog.replay`` applies the logged after-images only; it never re-draws
    a shuffle, so the reconstructed state is independent of any RNG.
    """
    return EventLog.from_json(text).replay(deck)


def replay_result(result: EpisodeResult, deck: DeckSpec) -> State:
    """Reconstruct the final state of a recorded episode."""
    return replay_log(log_text(result), deck)


def replay_observation_history(text: str, player: int) -> tuple[dict[str, Any], ...]:
    """Return one seat's observation history from a serialized event log."""
    log = EventLog.from_json(text)
    return tuple(dict(entry) for entry in log.for_player(player))
