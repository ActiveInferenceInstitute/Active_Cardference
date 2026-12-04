"""Blackjack's engine hooks and its AIF/GNN binding surface.

The engine path shuffles the six-deck shoe, deals one card per seat, the dealer's
upcard, again, the hole card, and then asks seats for decisions one hand at a
time. Seats play in seat order and each hand in the order it was created, so the
slot a decision belongs to is ``seat * 4 + hand``: the cursor counter ``slot``
holds the first hand still live, and the hand zones are the four slots a seat can
end up with after splits. The rule core in
:mod:`gnn_cards.games.blackjack.rules` is the fast path; this module is the
correctness path, and the two must agree.

Split hands, naturals, doubled hands and split aces are resolved by a per-slot
status counter (live, stood, doubled, surrendered, finished) rather than by
re-reading the cards, so "does this hand still decide?" has one answer. A hand's
own cards, the dealer's upcard and the revealed hole card come from the zones and
``state.face_up``; the dealer's peek is recorded as a reveal, like Leduc's board.

Observation contract for the AIF layer, matching the declared blackjack document
(``gnn/templates/blackjack_aif_p1.gnn.md``): three modalities with dimensions
(30, 10, 5).

- the hand factor: hard totals 4..21 (0..17), soft totals 12..21 (18..27), bust
  (28) and the absorbing settled state (29);
- the dealer upcard: 2..A (0..9);
- the outcome: ongoing, win, lose, push, neutral (0..4).

``model_observation_indices`` is one entry per modality, ``[hand, upcard,
outcome]``, which is what ``observation_encoder`` returns, and
``model_observation_index`` is its row-major joint index over 30 x 10 x 5 = 1500
states. A decision observation is ``[hand, upcard, 0]``; once the round is
settled the outcome reports win, lose or push. The view keys are present exactly
while the hand's total is 21 or less, which is exactly when the hand has a
decision to make; the agents lane reads ``player_total``, ``soft``,
``dealer_upcard`` and ``pair_rank`` from ``private`` first and ``visible``
second, and ``pair_rank`` is not a model modality: the declared model has no
pair factor and only hit/stand controls. ``action_map`` decodes a policy's
action axis against the current decision point's own table, exactly as Kuhn's
and Leduc's do.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import Any, Final

import numpy as np

from gnn_cards.api import Action, LegalActions, Observation
from gnn_cards.core import ops
from gnn_cards.core.deck import DeckSpec
from gnn_cards.core.log import Event
from gnn_cards.core.visibility import known_instances, visible_count
from gnn_cards.core.zones import State, Zone
from gnn_cards.engine.hooks import HookContractError
from gnn_cards.engine.phases import Phase
from gnn_cards.games import decode
from gnn_cards.games.blackjack import rules as blackjack_rules

__all__ = [
    "ACTION_AXIS",
    "BLACKJACK_HARD_TOTALS",
    "BLACKJACK_SOFT_TOTALS",
    "DEALER_VALUES",
    "DECISIONS",
    "DOUBLED",
    "FINISHED",
    "HAND_BUST",
    "HAND_SETTLED",
    "HAND_VALUES",
    "LIVE",
    "MODALITY_DIMS",
    "MODEL_OBSERVATION_SPACE",
    "OUTCOME_LOSE",
    "OUTCOME_NEUTRAL",
    "OUTCOME_ONGOING",
    "OUTCOME_PUSH",
    "OUTCOME_VALUES",
    "OUTCOME_WIN",
    "SLOT",
    "STOOD",
    "SURRENDERED",
    "BlackjackHooks",
    "action_map",
    "build_hooks",
    "hand_state_index",
    "model_observation_index",
    "model_observation_indices",
    "observation_encoder",
    "phases",
    "zones",
]

#: Seats the engine path deals for; ``game.yaml`` declares the same count.
DEFAULT_PLAYERS: Final[int] = 2

#: Counters. ``SLOT`` is the first hand still to decide, ``DECISIONS`` the number
#: of applied actions (so "deal" can be told from "play"), and the rest are one
#: pair per hand: ``hands[seat]`` and ``status[slot]``.
SLOT: Final[str] = "slot"
DECISIONS: Final[str] = "decisions"

#: Per-slot status: what the hand is waiting for, if anything.
LIVE: Final[int] = 0
STOOD: Final[int] = 1
DOUBLED: Final[int] = 2
SURRENDERED: Final[int] = 3
FINISHED: Final[int] = 4

ACTION_AXIS: Final[int] = -1

#: A hand cannot exceed 21 cards before it busts, and one more card busts it.
MAX_HAND_CARDS: Final[int] = 22

#: The declared document's three modalities: the hand factor (hard 4..21, soft
#: 12..21, bust, settled), the upcard 2..A, and the outcome. The joint index is
#: row-major with the rightmost axis fastest.
BLACKJACK_HARD_TOTALS: Final[tuple[int, ...]] = tuple(range(4, 22))
BLACKJACK_SOFT_TOTALS: Final[tuple[int, ...]] = tuple(range(12, 22))
HAND_BUST: Final[int] = len(BLACKJACK_HARD_TOTALS) + len(BLACKJACK_SOFT_TOTALS)
HAND_SETTLED: Final[int] = HAND_BUST + 1
HAND_VALUES: Final[int] = HAND_SETTLED + 1
DEALER_VALUES: Final[int] = 10
OUTCOME_ONGOING: Final[int] = 0
OUTCOME_WIN: Final[int] = 1
OUTCOME_LOSE: Final[int] = 2
OUTCOME_PUSH: Final[int] = 3
OUTCOME_NEUTRAL: Final[int] = 4
OUTCOME_VALUES: Final[int] = OUTCOME_NEUTRAL + 1
MODALITY_DIMS: Final[tuple[int, ...]] = (HAND_VALUES, DEALER_VALUES, OUTCOME_VALUES)
MODEL_OBSERVATION_SPACE: Final[int] = HAND_VALUES * DEALER_VALUES * OUTCOME_VALUES

_DECISION: ContextVar[tuple[str, ...] | None] = ContextVar(
    "blackjack_decision_actions", default=None
)


def hand_state_index(player_total: int, soft: bool) -> int:
    """Return the hand factor index for a total: hard 4..21, soft 12..21, bust.

    ``HAND_SETTLED`` (29) is the document's absorbing "already paid" state; the
    engine asks for an observation only while a hand is live, so the game never
    publishes it.
    """
    if player_total > blackjack_rules.BLACKJACK_VALUE:
        return HAND_BUST
    if player_total < 4:
        raise ValueError(f"player_total is at least 4, got {player_total!r}")
    if soft:
        return len(BLACKJACK_HARD_TOTALS) + BLACKJACK_SOFT_TOTALS.index(player_total)
    return player_total - 4


def model_observation_index(hand_index: int, dealer_upcard: int, outcome: int) -> int:
    """Return the joint observation index over the declared (30, 10, 5) space."""
    if not 0 <= hand_index < HAND_VALUES:
        raise ValueError(f"hand_index is 0..{HAND_VALUES - 1}, got {hand_index!r}")
    if not 2 <= dealer_upcard <= 11:
        raise ValueError(f"dealer_upcard is 2..11, got {dealer_upcard!r}")
    if not 0 <= outcome < OUTCOME_VALUES:
        raise ValueError(f"outcome is 0..{OUTCOME_VALUES - 1}, got {outcome!r}")
    return (hand_index * DEALER_VALUES + (dealer_upcard - 2)) * OUTCOME_VALUES + outcome


def model_observation_indices(hand_index: int, dealer_upcard: int, outcome: int) -> list[int]:
    """Return one index per declared modality: hand, upcard, outcome."""
    model_observation_index(hand_index, dealer_upcard, outcome)
    return [hand_index, dealer_upcard - 2, outcome]


def zones(deck: DeckSpec, params: Mapping[str, Any]) -> tuple[Zone, ...]:
    """Declare blackjack's zones: the shoe, the dealer, and four hands per seat.

    Hands are addressed by slot (``hand[seat][index]``) because a seat can hold up
    to four after splits; a slot that has not been used is an empty zone.
    """
    del params
    instances = tuple(int(instance) for instance in deck.instances())
    zones: list[Zone] = [
        Zone(
            id="shoe",
            ordering="stack",
            visibility="count",
            cards=instances,
            capacity=len(instances),
        ),
        Zone(id="dealer", ordering="stack", visibility="none", capacity=MAX_HAND_CARDS),
    ]
    for seat in range(DEFAULT_PLAYERS):
        for index in range(blackjack_rules.MAX_HANDS):
            zones.append(
                Zone(
                    id=f"hand[{seat}][{index}]",
                    owner=seat,
                    ordering="stack",
                    visibility="owner",
                    capacity=MAX_HAND_CARDS,
                )
            )
    return tuple(zones)


def phases(params: Mapping[str, Any]) -> tuple[Phase, ...]:
    """Declare blackjack's phases: deal, the seats' decisions, then settlement."""
    del params
    return (
        Phase(name="deal", ops=("shuffle", "deal")),
        Phase(name="play", actor="each_seat", loop_until="terminal"),
        Phase(name="settle", hook="payoffs"),
    )


def build_hooks(params: Mapping[str, Any]) -> BlackjackHooks:
    """Build blackjack's hooks (the declared rules live in the rule core)."""
    del params
    return BlackjackHooks()


def observation_encoder(obs: Observation, legal: LegalActions) -> list[int]:
    """Return one observation index per declared modality: hand, upcard, outcome.

    A list of the wrong length or a value outside its modality is refused here
    rather than silently reinterpreted by a renderer.
    """
    del legal
    value = obs.private.get("model_observation_indices")
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise HookContractError(
            "blackjack observations carry no integer list 'model_observation_indices'"
        )
    if len(value) != len(MODALITY_DIMS):
        raise HookContractError(
            f"blackjack model_observation_indices has {len(value)} entries, and the "
            f"declared modalities are {MODALITY_DIMS}"
        )
    for position, (item, size) in enumerate(zip(value, MODALITY_DIMS, strict=True)):
        if not 0 <= item < size:
            raise HookContractError(
                f"blackjack model_observation_indices[{position}] is {item}, "
                f"outside [0, {size})"
            )
    return list(value)


def action_map(action_indices: tuple[int, ...]) -> Action:
    """Decode the model's action axis at the decision the engine last asked about.

    The engine asks for the legal actions (and the observation) before the agent
    acts, so the decision context is exactly the current decision point. Without
    that context there is nothing to decode against, and that is an error rather
    than a guess.
    """
    names = _DECISION.get()
    if not names:
        raise HookContractError(
            "action_map has no decision context: ask for legal_actions (or an "
            "observation) at the current hand first"
        )
    if not action_indices:
        raise HookContractError("action_map needs the policy's action indices")
    index = int(action_indices[ACTION_AXIS])
    if not 0 <= index < len(names):
        raise HookContractError(
            f"action index {index} is outside the decision's canonical table {names}"
        )
    return names[index]


class BlackjackHooks:
    """Blackjack's rule module for the L3 engine."""

    name = "blackjack"
    n_players = DEFAULT_PLAYERS
    rules: Mapping[str, Any] = blackjack_rules.BLACKJACK_RULES

    # -- setup --------------------------------------------------------------

    def setup(
        self, state: State, rng: np.random.Generator, deal_id: int
    ) -> tuple[State, list[Event]]:
        """Shuffle the shoe, deal the opening cards, and peek for a natural."""
        del deal_id
        events: list[Event] = []
        state, shuffled = ops.shuffle(state, "shoe", "uniform", rng)
        events.extend(shuffled)
        # Round robin: one card to every seat, then the dealer's upcard, again for
        # the hole card. The shoe is consumed from its bottom, so the engine draws
        # the same order the rule core reads from a shuffled list.
        for round_ in range(2):
            for seat in range(self.n_players):
                state, dealt = ops.move(
                    state,
                    "shoe",
                    self._zone(self._first_slot(seat)),
                    1,
                    where="bottom",
                    face="down",
                )
                events.extend(dealt)
            state, dealer_card = ops.move(
                state,
                "shoe",
                "dealer",
                1,
                where="bottom",
                face="up" if round_ == 0 else "down",
            )
            events.extend(dealer_card)
        for seat in range(self.n_players):
            slot = self._first_slot(seat)
            state, counted = ops.counter_add(state, self._hands_name(seat), 1)
            events.extend(counted)
            natural = blackjack_rules.is_natural(state.deck, self._cards(state, slot))
            state, marked = self._set_status(state, slot, FINISHED if natural else LIVE)
            events.extend(marked)
        if self._dealer_natural(state):
            # The peek is a state change like any other and is recorded as one.
            state, revealed = ops.reveal(
                state,
                self._dealer_cards(state)[1],
                frozenset(range(self.n_players)),
            )
            events.extend(revealed)
        state, advanced = self._advance(state, self._first_slot(0))
        events.extend(advanced)
        return state, events

    # -- the decision loop --------------------------------------------------

    def is_terminal(self, state: State) -> bool:
        """The round is over once no hand decides and the dealer is done."""
        if self._dealer_natural(state):
            return True
        if self._live_slot(state) is not None:
            return False
        return not self._dealer_should_draw(state)

    def actor(self, state: State) -> int | None:
        """Return the seat whose current hand decides, or ``None``."""
        if self._dealer_natural(state):
            return None
        slot = self._live_slot(state)
        return None if slot is None else self._seat(slot)

    def legal_actions(self, state: State, seat: int) -> LegalActions:
        """Return the acting hand's canonical action table."""
        slot = self._decision_slot(state)
        if seat != self._seat(slot):
            raise HookContractError(
                f"blackjack slot {slot} (seat {self._seat(slot)}, hand {self._index(slot)}) "
                f"is not seat {seat}'s decision"
            )
        names = self._options(state, slot)
        _DECISION.set(names)
        return LegalActions(actions=names)

    def apply(
        self, state: State, seat: int, action: Action, rng: np.random.Generator
    ) -> tuple[State, list[Event]]:
        """Apply one hand's action, drawing as it directs and moving the cursor."""
        del rng
        slot = self._decision_slot(state)
        if seat != self._seat(slot):
            raise HookContractError(f"seat {seat} cannot act at blackjack slot {slot}")
        options = self._options(state, slot)
        name = str(action)
        if name not in options:
            raise HookContractError(
                f"seat {seat} hand {self._index(slot)} played {name!r}, not one of {options}"
            )
        events: list[Event] = []
        if name == blackjack_rules.HIT:
            state, drawn = self._draw(state, slot)
            events.extend(drawn)
            if blackjack_rules.is_bust(state.deck, self._cards(state, slot)):
                state, marked = self._set_status(state, slot, FINISHED)
                events.extend(marked)
        elif name == blackjack_rules.DOUBLE:
            state, drawn = self._draw(state, slot)
            events.extend(drawn)
            state, marked = self._set_status(state, slot, DOUBLED)
            events.extend(marked)
        elif name == blackjack_rules.SPLIT:
            state, events = self._split(state, slot, events)
        elif name == blackjack_rules.SURRENDER:
            state, marked = self._set_status(state, slot, SURRENDERED)
            events.extend(marked)
        else:  # STAND
            state, marked = self._set_status(state, slot, STOOD)
            events.extend(marked)
        state, counted = ops.counter_add(state, DECISIONS, 1)
        events.extend(counted)
        state, advanced = self._advance(state, slot)
        events.extend(advanced)
        return state, events

    def auto_step(self, state: State, rng: np.random.Generator) -> tuple[State, list[Event]]:
        """Reveal the hole card and draw for the dealer, one card per step."""
        del rng
        if not self._dealer_should_draw(state):
            return state, []
        hole = self._dealer_cards(state)[1]
        if hole not in state.face_up:
            return ops.reveal(state, hole, frozenset(range(self.n_players)))
        return ops.move(state, "shoe", "dealer", 1, where="bottom", face="up")

    # -- settlement and observations ---------------------------------------

    def payoffs(self, state: State) -> Mapping[int, float]:
        """Return every seat's payoff at the settled round."""
        if not self.is_terminal(state):
            raise HookContractError("blackjack is not settled yet")
        dealer_total = self._dealer_total(state)
        dealer_natural = self._dealer_natural(state)
        return {
            seat: sum(
                blackjack_rules.settle_hand(
                    state.deck,
                    self._hand(state, self._first_slot(seat) + index),
                    dealer_total=dealer_total,
                    dealer_natural=dealer_natural,
                ).payoff
                for index in range(self._hand_count(state, seat))
            )
            for seat in range(self.n_players)
        }

    def _outcome_index(self, state: State, hand: blackjack_rules.Hand) -> int:
        """Return the declared outcome index for one observed hand.

        While the hand can still decide the outcome is ``ongoing``; once the
        round is settled the observation reports the hand's own result, matching
        the document's ``A_m2`` win/lose/push rows.
        """
        if not self.is_terminal(state):
            return OUTCOME_ONGOING
        settled = blackjack_rules.settle_hand(
            state.deck,
            hand,
            dealer_total=self._dealer_total(state),
            dealer_natural=self._dealer_natural(state),
        )
        if settled.payoff > 0.0:
            return OUTCOME_WIN
        if settled.payoff < 0.0:
            return OUTCOME_LOSE
        return OUTCOME_PUSH

    def observation(self, state: State, player: int) -> Observation:
        """Return one seat's information set: its hands, the upcard, the public state."""
        if not 0 <= player < self.n_players:
            raise HookContractError(f"blackjack has seats 0..{self.n_players - 1}, got {player}")
        deck = state.deck
        slot = self._observation_slot(state, player)
        hand = self._hand(state, slot)
        options = self._options(state, slot)
        _DECISION.set(options)
        total = blackjack_rules.hand_total(deck, hand.cards)
        soft = blackjack_rules.hand_is_soft(deck, hand.cards)
        upcard = self._dealer_upcard(state)
        revealed = self._hole_revealed(state)
        pair_rank = (
            blackjack_rules.dealer_value(deck, hand.cards[0])
            if len(hand.cards) == 2 and blackjack_rules.SPLIT in options
            else None
        )
        private: dict[str, Any] = {
            "card": self._faces(deck, hand.cards),
            "settled": self.is_terminal(state),
            "known_card_values": tuple(
                sorted(
                    blackjack_rules.dealer_value(deck, card)
                    for card in known_instances(state, player)
                )
            ),
        }
        if total <= blackjack_rules.BLACKJACK_VALUE:
            private["player_total"] = total
            private["soft"] = soft
            private["dealer_upcard"] = upcard
            if pair_rank is not None:
                private["pair_rank"] = pair_rank
            hand_index = hand_state_index(total, soft)
            outcome = self._outcome_index(state, hand)
            private["model_observation_index"] = model_observation_index(
                hand_index, upcard, outcome
            )
            private["model_observation_indices"] = model_observation_indices(
                hand_index, upcard, outcome
            )
        seat_hands = self._seat_hands(state, player)
        shoe_count = visible_count(state, "shoe", player)
        return Observation(
            player=player,
            visible={
                "seat": player,
                "hand_index": self._index(slot),
                "hand": self._faces(deck, hand.cards),
                "hand_flags": {
                    "doubled": hand.doubled,
                    "from_split": hand.from_split,
                    "split_aces": hand.split_aces,
                    "surrendered": hand.surrendered,
                },
                "hands": [self._faces(deck, cards) for cards in seat_hands],
                "hand_totals": [
                    blackjack_rules.hand_total(deck, cards) for cards in seat_hands
                ],
                "dealer": self._faces(
                    deck, tuple(card for card in self._dealer_cards(state) if card in state.face_up)
                ),
                "dealer_upcard": upcard,
                "dealer_total": self._dealer_total(state) if revealed else None,
                "dealer_has_natural": bool(revealed and self._dealer_natural(state)),
                "decks_remaining": None if shoe_count is None else shoe_count / deck.n_types,
                "options": list(options),
                "actor": self.actor(state),
                "settled": self.is_terminal(state),
                "phase": self.phase(state),
            },
            private=private,
        )

    def phase(self, state: State) -> str:
        """Return the declared phase the state is in."""
        if self.is_terminal(state):
            return "settle"
        if int(state.counters.get(DECISIONS, 0)) == 0 and len(self._dealer_cards(state)) == 2:
            return "deal"
        return "play"

    def action_map_for(self, state: State) -> Callable[[tuple[int, ...]], Action]:
        """Return a pure decoder for the decision point ``state`` is at."""
        slot = self._live_slot(state)
        names = () if slot is None else self._options(state, slot)

        def decode(action_indices: tuple[int, ...]) -> Action:
            if not names:
                raise HookContractError("blackjack has no actions at a settled round")
            if not action_indices:
                raise HookContractError("action_map needs the policy's action indices")
            index = int(action_indices[ACTION_AXIS])
            if not 0 <= index < len(names):
                raise HookContractError(
                    f"action index {index} is outside the decision's canonical table {names}"
                )
            return names[index]

        return decode

    # -- internals ----------------------------------------------------------

    @property
    def _n_slots(self) -> int:
        return self.n_players * blackjack_rules.MAX_HANDS

    def _first_slot(self, seat: int) -> int:
        return seat * blackjack_rules.MAX_HANDS

    def _seat(self, slot: int) -> int:
        return slot // blackjack_rules.MAX_HANDS

    def _index(self, slot: int) -> int:
        return slot % blackjack_rules.MAX_HANDS

    def _zone(self, slot: int) -> str:
        return f"hand[{self._seat(slot)}][{self._index(slot)}]"

    def _hands_name(self, seat: int) -> str:
        return f"hands[{seat}]"

    def _status_name(self, slot: int) -> str:
        return f"status[{slot}]"

    def _cards(self, state: State, slot: int) -> tuple[int, ...]:
        return tuple(int(card) for card in state.zone(self._zone(slot)).cards)

    def _status(self, state: State, slot: int) -> int:
        return int(state.counters.get(self._status_name(slot), LIVE))

    def _hand_count(self, state: State, seat: int) -> int:
        count = int(state.counters.get(self._hands_name(seat), 0))
        if not 1 <= count <= blackjack_rules.MAX_HANDS:
            raise HookContractError(
                f"seat {seat} has {count} hands, expected 1..{blackjack_rules.MAX_HANDS}"
            )
        return count

    def _is_live(self, state: State, slot: int) -> bool:
        """A slot decides only while it is live and actually holds a hand."""
        return self._status(state, slot) == LIVE and len(self._cards(state, slot)) >= 2

    def _live_slot(self, state: State) -> int | None:
        """Return the first slot at or after the cursor that still decides."""
        slot = int(state.counters.get(SLOT, 0))
        if not 0 <= slot <= self._n_slots:
            raise HookContractError(f"blackjack slot counter {slot} is outside the table")
        while slot < self._n_slots and not self._is_live(state, slot):
            slot += 1
        return None if slot >= self._n_slots else slot

    def _decision_slot(self, state: State) -> int:
        if self._dealer_natural(state):
            raise HookContractError("the dealer's peeked natural ended the round, so no seat acts")
        slot = self._live_slot(state)
        if slot is None:
            raise HookContractError("blackjack has no live hand, so no seat acts")
        return slot

    def _hand(self, state: State, slot: int) -> blackjack_rules.Hand:
        """Rebuild one slot's hand from the zones and its status."""
        cards = self._cards(state, slot)
        seat = self._seat(slot)
        from_split = self._hand_count(state, seat) > 1
        status = self._status(state, slot)
        return blackjack_rules.Hand(
            cards=cards,
            doubled=status == DOUBLED,
            from_split=from_split,
            split_aces=bool(from_split and cards and blackjack_rules.is_ace(state.deck, cards[0])),
            surrendered=status == SURRENDERED,
        )

    def _options(self, state: State, slot: int) -> tuple[str, ...]:
        return blackjack_rules.player_options(
            state.deck,
            self._hand(state, slot),
            n_hands=self._hand_count(state, self._seat(slot)),
            can_surrender=self._hand_count(state, self._seat(slot)) == 1,
            dealer_natural=self._dealer_natural(state),
        )

    def _seat_hands(self, state: State, seat: int) -> list[tuple[int, ...]]:
        return [
            self._cards(state, self._first_slot(seat) + index)
            for index in range(self._hand_count(state, seat))
        ]

    def _observation_slot(self, state: State, player: int) -> int:
        """Return the hand whose view the seat is shown.

        The acting seat sees the hand that decides next; a seat that is not acting
        sees its first live hand, or its first hand once it has none.
        """
        live = self._live_slot(state)
        if live is not None and self._seat(live) == player:
            return live
        for index in range(self._hand_count(state, player)):
            slot = self._first_slot(player) + index
            if self._is_live(state, slot):
                return slot
        return self._first_slot(player)

    def _dealer_cards(self, state: State) -> tuple[int, ...]:
        return tuple(int(card) for card in state.zone("dealer").cards)

    def _dealer_upcard(self, state: State) -> int:
        return blackjack_rules.dealer_upcard(state.deck, self._dealer_cards(state))

    def _dealer_total(self, state: State) -> int:
        return blackjack_rules.hand_total(state.deck, self._dealer_cards(state))

    def _dealer_natural(self, state: State) -> bool:
        """The dealer's peeked natural: an ace or ten up, and 21 with the hole."""
        cards = self._dealer_cards(state)
        if len(cards) < 2:
            return False
        upcard = blackjack_rules.dealer_upcard(state.deck, cards)
        return bool(
            blackjack_rules.dealer_must_peek(upcard)
            and blackjack_rules.hand_total(state.deck, cards) == blackjack_rules.BLACKJACK_VALUE
        )

    def _hole_revealed(self, state: State) -> bool:
        cards = self._dealer_cards(state)
        return len(cards) >= 2 and cards[1] in state.face_up

    def _needs_dealer(self, state: State) -> bool:
        """True while some hand is neither busted nor surrendered."""
        for slot in range(self._n_slots):
            cards = self._cards(state, slot)
            if not cards or self._status(state, slot) == SURRENDERED:
                continue
            if not blackjack_rules.is_bust(state.deck, cards):
                return True
        return False

    def _dealer_should_draw(self, state: State) -> bool:
        if self._dealer_natural(state):
            return False
        if self._live_slot(state) is not None:
            return False
        if not self._needs_dealer(state):
            return False
        return blackjack_rules.dealer_hits(self._dealer_total(state))

    def _draw(self, state: State, slot: int) -> tuple[State, list[Event]]:
        """Draw one card into a hand slot, face down like the rest of the hand."""
        return ops.move(state, "shoe", self._zone(slot), 1, where="bottom", face="down")

    def _split(self, state: State, slot: int, events: list[Event]) -> tuple[State, list[Event]]:
        """Split one slot's pair into it and the seat's next free slot, one card each.

        The new hand goes after the seat's existing hands, never into the slot next
        to this one: a hand that splits twice would otherwise move its own card on
        top of the first split's second hand. The rule core appends to the seat's
        table, and the engine path has to consume the shoe in the same order.
        """
        seat = self._seat(slot)
        count = self._hand_count(state, seat)
        if count >= blackjack_rules.MAX_HANDS:
            raise HookContractError(f"seat {seat} cannot split a fifth hand")
        new_slot = self._first_slot(seat) + count
        state, moved = ops.move(
            state, self._zone(slot), self._zone(new_slot), 1, where="top", face="down"
        )
        events.extend(moved)
        for target in (slot, new_slot):
            state, drawn = self._draw(state, target)
            events.extend(drawn)
        state, counted = ops.counter_add(state, self._hands_name(seat), 1)
        events.extend(counted)
        if blackjack_rules.is_ace(state.deck, self._cards(state, slot)[0]):
            for target in (slot, new_slot):
                state, marked = self._set_status(state, target, FINISHED)
                events.extend(marked)
        return state, events

    def _set_status(self, state: State, slot: int, status: int) -> tuple[State, list[Event]]:
        delta = status - self._status(state, slot)
        if delta == 0:
            return state, []
        return ops.counter_add(state, self._status_name(slot), delta)

    def _advance(self, state: State, from_slot: int) -> tuple[State, list[Event]]:
        """Move the cursor to the first live slot at or after ``from_slot``."""
        slot = from_slot
        while slot < self._n_slots and not self._is_live(state, slot):
            slot += 1
        delta = slot - int(state.counters.get(SLOT, 0))
        if delta == 0:
            return state, []
        return ops.counter_add(state, SLOT, delta)

    def _faces(self, deck: DeckSpec, cards: tuple[int, ...]) -> list[dict[str, str]]:
        return decode.card_faces(deck, cards)
