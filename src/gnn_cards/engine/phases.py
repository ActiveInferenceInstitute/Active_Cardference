"""L3 phase machine.

Handoff §7.1. A game is a sequence of phases with an actor, legal action names,
operations, a loop condition, and optional hooks. The orchestrator runs the
machine; games supply the phases and hooks.

The machine is declarative and index-based. ``advance`` walks forward one phase;
``goto`` jumps to a declared phase name so a game can loop (for example repeated
``battle`` rounds in War or ``hit`` decisions in Blackjack) while the engine
still records which declared phase produced each state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from gnn_cards.engine.hooks import HookContractError

_NONE_TOKENS = frozenset({"", "none", "null", "~"})


@dataclass(frozen=True, slots=True)
class Phase:
    """One declarative phase from GDL-Cards."""

    name: str
    actor: str | None = None
    actions: tuple[str, ...] = ()
    ops: tuple[str, ...] = ()
    loop_until: str | None = None
    hook: str | None = None
    policy: str | None = None
    cond: str | None = None


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in _NONE_TOKENS else text


def _text_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        text = _optional_text(value)
        return () if text is None else (text,)
    if isinstance(value, Sequence):
        return tuple(str(item) for item in value)
    raise HookContractError(f"cannot read a phase field from {value!r}")


class PhaseMachine:
    """A finite phase machine over ``Phase`` records."""

    def __init__(self, phases: Sequence[Phase]) -> None:
        if not phases:
            raise ValueError("a game must declare at least one phase")
        names = [phase.name for phase in phases]
        if len(set(names)) != len(names):
            raise ValueError(f"phase names must be unique, got {names}")
        self.phases = tuple(phases)
        self._index = 0

    # -- construction -------------------------------------------------------

    @classmethod
    def from_records(cls, records: Sequence[Mapping[str, Any]]) -> PhaseMachine:
        """Build a machine from parsed ``game.yaml`` phase records."""
        phases: list[Phase] = []
        for record in records:
            if not isinstance(record, Mapping) or "name" not in record:
                raise HookContractError(f"phase record needs a name: {record!r}")
            phases.append(
                Phase(
                    name=str(record["name"]),
                    actor=_optional_text(record.get("actor")),
                    actions=_text_tuple(record.get("actions")),
                    ops=_text_tuple(record.get("ops")),
                    loop_until=_optional_text(record.get("loop_until")),
                    hook=_optional_text(record.get("hook")),
                    policy=_optional_text(record.get("policy")),
                    cond=_optional_text(record.get("cond")),
                )
            )
        return cls(phases)

    # -- queries ------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.phases)

    @property
    def index(self) -> int:
        """Index of the current phase."""
        return self._index

    @property
    def names(self) -> tuple[str, ...]:
        """Declared phase names in order."""
        return tuple(phase.name for phase in self.phases)

    def current(self) -> Phase:
        """Return the current phase."""
        return self.phases[self._index]

    def has(self, name: str) -> bool:
        """Return whether a phase called ``name`` is declared."""
        return any(phase.name == name for phase in self.phases)

    def phase(self, name: str) -> Phase:
        """Return the declared phase called ``name`` or raise ``KeyError``."""
        for phase in self.phases:
            if phase.name == name:
                return phase
        raise KeyError(f"unknown phase {name!r}; declared: {self.names}")

    def is_last(self) -> bool:
        """Return whether the current phase is the last one."""
        return self._index == len(self.phases) - 1

    # -- transitions --------------------------------------------------------

    def reset(self) -> Phase:
        """Return to the first phase and return it."""
        self._index = 0
        return self.current()

    def advance(self) -> Phase:
        """Advance to the next phase and return it.

        Raises ``StopIteration`` when the machine is already on its last phase;
        callers that want a hard error should check ``is_last`` first.
        """
        if self.is_last():
            raise StopIteration(
                f"phase machine is already on its last phase {self.current().name!r}"
            )
        self._index += 1
        return self.current()

    def goto(self, name: str) -> Phase:
        """Jump to a declared phase called ``name`` and return it."""
        phase = self.phase(name)
        self._index = self.phases.index(phase)
        return phase

    def begin(self, name: str | None) -> Phase:
        """Reset and, when ``name`` is declared, position the machine on it."""
        self.reset()
        if name is not None and self.has(name):
            return self.goto(name)
        return self.current()
