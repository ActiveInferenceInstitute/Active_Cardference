"""Blackjack's rule core: values, the dealer, options, settlement, and play.

The rule core is pure: values come from the shared deck views, the dealer's policy
is deterministic, and a round is driven by policy objects the engine path can play
too. These tests pin the ruleset (six decks, S17, DAS, LS, 3:2, peek on ace or
ten) card by card, then play whole rounds from hand-built shoes.

Shoes are written in the order the round deals them: one card to every seat, then
the dealer's upcard, again, then the dealer's hole card, with later draws in the
order the decisions take them.
"""

from __future__ import annotations

import pytest

from gnn_cards.agents.rules.blackjack_basic import read_blackjack_view
from gnn_cards.agents.rules.blackjack_counting import HiLoCountingAgent
from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.api import ComputeBudget, LegalActions, Observation
from gnn_cards.core.deck import load_deck
from gnn_cards.core.rng import CRNRegistry, SeedTree, fisher_yates
from gnn_cards.core.visibility import visible_instances
from gnn_cards.core.zones import Counters, State
from gnn_cards.engine.hooks import HookContractError
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.engine.replay import replay_result, state_digest
from gnn_cards.games import load_game
from gnn_cards.games.blackjack import hooks as blackjack_hooks
from gnn_cards.games.blackjack import rules
from gnn_cards.games.blackjack.hooks import (
    MODEL_OBSERVATION_SPACE,
    action_map,
    model_observation_index,
    model_observation_indices,
    observation_encoder,
)

SHOE = "repeat(french52, 6)"
# The values that make the shoes below readable: 2c = 0, so a card is rank-major.
ALLOWED_PAYOFFS = {-2.0, -1.0, -0.5, 0.0, 1.0, 1.5, 2.0}


def card(rank: str, suit: str = "c", copy: int = 0) -> int:
    """Return one instance id of the six-deck shoe.

    ``french52`` is rank-major (``id = rank_index * 4 + suit_index``) and
    ``repeat`` is copy-major (``copy_index * n_types + type_id``); both
    conventions are asserted against known ids rather than trusted.
    """
    deck = load_deck(SHOE)
    type_id = deck.attribute_index("rank", rank) * 4 + deck.attribute_index("suit", suit)
    return type_id + copy * deck.n_types


class FixedPolicy:
    """A seat policy that prefers an action and stands otherwise."""

    def __init__(self, *preferred: str) -> None:
        self.preferred = preferred
        self.calls: list[tuple[int, int, tuple[str, ...]]] = []

    def __call__(
        self, seat: int, index: int, hand: rules.Hand, upcard: int, options: tuple[str, ...]
    ) -> str:
        self.calls.append((seat, index, options))
        for name in self.preferred:
            if name in options:
                return name
        return rules.STAND


class IllegalPolicy:
    """A seat policy that always returns the same, possibly illegal, action."""

    def __init__(self, action: str) -> None:
        self.action = action

    def __call__(
        self, seat: int, index: int, hand: rules.Hand, upcard: int, options: tuple[str, ...]
    ) -> str:
        del seat, index, hand, upcard, options
        return self.action


def test_the_shoe_is_six_decks_and_the_conventions_hold() -> None:
    deck = load_deck(SHOE)
    assert deck.n_types == 52
    assert deck.n_instances == 312
    assert card("2", "c", 0) == 0
    assert card("A", "s", 0) == 51
    assert card("A", "s", 1) == 51 + 52
    assert card("A", "s", 5) == 311
    assert deck.card_attributes(card("K", "h", 3)) == {"rank": "K", "suit": "h"}


def test_hand_values_follow_the_shared_views() -> None:
    deck = load_deck(SHOE)
    assert rules.hand_total(deck, (card("A"), card("K"))) == 21
    assert rules.hand_is_soft(deck, (card("A"), card("K"))) is True
    assert rules.is_natural(deck, (card("A"), card("K"))) is True
    assert rules.is_natural(deck, (card("A"), card("K")), from_split=True) is False
    assert rules.hand_total(deck, (card("A"), card("A"))) == 12
    assert rules.hand_is_soft(deck, (card("A"), card("A"))) is True
    assert rules.hand_total(deck, (card("A"), card("6"), card("K"))) == 17
    assert rules.hand_is_soft(deck, (card("A"), card("6"), card("K"))) is False
    assert rules.hand_total(deck, (card("K"), card("Q"))) == 20
    assert rules.hand_total(deck, (card("9"), card("9"), card("9"))) == 27
    assert rules.is_bust(deck, (card("9"), card("9"), card("9"))) is True
    assert rules.is_ace(deck, card("A")) is True
    assert rules.is_ace(deck, card("K")) is False
    assert rules.dealer_value(deck, card("A")) == 11
    assert rules.dealer_value(deck, card("K")) == 10


def test_the_dealer_peeks_and_stands_on_all_seventeen() -> None:
    assert rules.dealer_must_peek(11) is True
    assert rules.dealer_must_peek(10) is True
    assert rules.dealer_must_peek(9) is False
    assert [total for total in (16, 17, 21) if rules.dealer_hits(total)] == [16]
    with pytest.raises(ValueError, match=r"2\.\.11"):
        rules.dealer_must_peek(1)
    deck = load_deck(SHOE)
    assert rules.dealer_upcard(deck, (card("A"), card("9"))) == 11
    with pytest.raises(ValueError, match="upcard"):
        rules.dealer_upcard(deck, ())


def test_player_options_are_the_canonical_order() -> None:
    deck = load_deck(SHOE)
    pair = rules.Hand(cards=(card("8"), card("8", "d")))
    assert rules.player_options(deck, pair, n_hands=1, can_surrender=True) == (
        rules.HIT,
        rules.STAND,
        rules.DOUBLE,
        rules.SPLIT,
        rules.SURRENDER,
    )
    plain = rules.Hand(cards=(card("5"), card("6")))
    assert rules.player_options(deck, plain, n_hands=1, can_surrender=True) == (
        rules.HIT,
        rules.STAND,
        rules.DOUBLE,
        rules.SURRENDER,
    )
    # A value pair splits: a ten and a jack are one row of the chart.
    mixed = rules.Hand(cards=(card("K"), card("J", "h")))
    assert rules.SPLIT in rules.player_options(deck, mixed, n_hands=1, can_surrender=True)
    # A three-card hand cannot double, split or surrender.
    three = rules.Hand(cards=(card("5"), card("6"), card("2")))
    assert rules.player_options(deck, three, n_hands=1, can_surrender=True) == (
        rules.HIT,
        rules.STAND,
    )
    natural = rules.Hand(cards=(card("A"), card("K")))
    assert rules.player_options(deck, natural, n_hands=1, can_surrender=True) == (rules.STAND,)
    busted = rules.Hand(cards=(card("9"), card("9"), card("9")))
    assert rules.player_options(deck, busted, n_hands=1, can_surrender=True) == (rules.STAND,)
    aces = rules.Hand(cards=(card("A"), card("5")), from_split=True, split_aces=True)
    assert rules.player_options(deck, aces, n_hands=2, can_surrender=True) == (rules.STAND,)
    doubled = rules.Hand(cards=(card("5"), card("6"), card("2")), doubled=True)
    assert rules.player_options(deck, doubled, n_hands=1, can_surrender=True) == ()
    assert rules.player_options(
        deck, plain, n_hands=1, can_surrender=True, dealer_natural=True
    ) == ()
    # The rules switches remove options rather than renumbering them.
    assert rules.player_options(
        deck, pair, n_hands=1, can_surrender=True, allow_double=False
    ) == (rules.HIT, rules.STAND, rules.SPLIT, rules.SURRENDER)
    assert rules.player_options(
        deck, pair, n_hands=rules.MAX_HANDS, can_surrender=True
    ) == (rules.HIT, rules.STAND, rules.DOUBLE, rules.SURRENDER)
    assert rules.player_options(deck, pair, n_hands=1, can_surrender=False) == (
        rules.HIT,
        rules.STAND,
        rules.DOUBLE,
        rules.SPLIT,
    )


def test_settlement_payoffs() -> None:
    deck = load_deck(SHOE)
    natural = rules.Hand(cards=(card("A"), card("K")))
    twenty = rules.Hand(cards=(card("K"), card("Q")))
    nineteen = rules.Hand(cards=(card("K"), card("9")))
    busted = rules.Hand(cards=(card("K"), card("Q"), card("5")))
    doubled = rules.Hand(cards=(card("K"), card("9"), card("2")), doubled=True)
    split_21 = rules.Hand(cards=(card("K"), card("A")), from_split=True)
    surrendered = rules.Hand(cards=(card("K"), card("6")), surrendered=True)

    def settle(hand: rules.Hand, dealer: int, natural_dealer: bool = False) -> rules.SettledHand:
        return rules.settle_hand(deck, hand, dealer_total=dealer, dealer_natural=natural_dealer)

    assert settle(natural, 19).payoff == 1.5
    assert settle(natural, 19).outcome == "blackjack"
    assert settle(natural, 21, natural_dealer=True).payoff == 0.0
    assert settle(nineteen, 21, natural_dealer=True).payoff == -1.0
    assert settle(twenty, 19).payoff == 1.0
    assert settle(twenty, 20).payoff == 0.0
    assert settle(nineteen, 20).payoff == -1.0
    assert settle(busted, 19).payoff == -1.0
    assert settle(busted, 22).payoff == -1.0
    assert settle(twenty, 22).payoff == 1.0
    assert settle(doubled, 19).payoff == 2.0
    assert settle(doubled, 19).stake == 2
    broke = rules.Hand(cards=(card("K"), card("2"), card("K", "d")), doubled=True)
    assert settle(broke, 19).payoff == -2.0
    assert settle(split_21, 20).payoff == 1.0
    assert settle(split_21, 20).outcome == "win"
    assert settle(surrendered, 19).payoff == -0.5
    assert settle(surrendered, 19).outcome == "surrender"


def test_a_round_where_the_policy_stands_and_the_dealer_wins() -> None:
    deck = load_deck(SHOE)
    # Seat 0: K, 9 (19, no pair). Dealer: 9, 7, then a 5 for 21. One card per
    # seat, dealer upcard, again, dealer hole, then the draws.
    shoe = (card("K"), card("9"), card("9", "h"), card("7"), card("5"))
    policy = FixedPolicy()
    round_ = rules.play_out(deck, shoe, n_seats=1, policies=[policy])
    assert round_.seats[0].hands[0].cards == (card("K"), card("9", "h"))
    assert round_.dealer == (card("9"), card("7"), card("5"))
    assert round_.dealer_total == 21
    assert round_.seats[0].payoff == -1.0
    assert round_.draws_used == 5
    assert round_.decisions[0] == ((0, rules.STAND),)
    assert policy.calls[0][2] == (rules.HIT, rules.STAND, rules.DOUBLE, rules.SURRENDER)


def test_a_dealer_bust_after_the_seat_stands() -> None:
    deck = load_deck(SHOE)
    shoe = (card("K"), card("9"), card("Q"), card("7"), card("K", "d"))
    round_ = rules.play_out(deck, shoe, n_seats=1, policies=[FixedPolicy()])
    assert round_.dealer_total == 26
    assert round_.seats[0].payoff == 1.0


def test_a_peeked_dealer_natural_ends_the_round_before_any_decision() -> None:
    deck = load_deck(SHOE)
    shoe = (card("K"), card("A"), card("Q"), card("K", "d"), card("2"))
    policy = FixedPolicy()
    round_ = rules.play_out(deck, shoe, n_seats=1, policies=[policy])
    assert round_.dealer_natural is True
    assert round_.seats[0].payoff == -1.0
    assert round_.decisions == ((),)
    assert policy.calls == []
    assert round_.draws_used == 4
    # The same dealer natural pushes against a player natural.
    shoe = (card("A"), card("A", "s"), card("K", "h"), card("K", "d"))
    round_ = rules.play_out(deck, shoe, n_seats=1, policies=[FixedPolicy()])
    assert round_.dealer_natural is True
    assert round_.seats[0].payoff == 0.0


def test_a_double_loses_two_units_when_the_dealer_makes_twenty_one() -> None:
    deck = load_deck(SHOE)
    # Seat 0: 5, 6 doubles and draws a 2 for 13; the dealer's 9, 7 then draws a 5.
    shoe = (card("5"), card("9"), card("6"), card("7"), card("2"), card("5", "d"))
    policy = FixedPolicy(rules.DOUBLE)
    round_ = rules.play_out(deck, shoe, n_seats=1, policies=[policy])
    assert round_.decisions[0] == ((0, rules.DOUBLE),)
    assert round_.seats[0].hands[0].cards == (card("5"), card("6"), card("2"))
    assert round_.seats[0].hands[0].total == 13
    assert round_.seats[0].hands[0].stake == 2
    assert round_.seats[0].payoff == -2.0


def test_a_split_plays_two_hands_and_still_stands_on_each() -> None:
    deck = load_deck(SHOE)
    # Seat 0: 8, 8 splits. The two new cards are K and 9; the dealer's 10, 6 then
    # draws a 10 and busts, so both hands win.
    shoe = (
        card("8"),
        card("T"),
        card("8", "d"),
        card("6"),
        card("K"),
        card("9"),
        card("T", "h"),
    )
    policy = FixedPolicy(rules.SPLIT)
    round_ = rules.play_out(deck, shoe, n_seats=1, policies=[policy])
    assert [hand.cards for hand in round_.seats[0].hands] == [
        (card("8"), card("K")),
        (card("8", "d"), card("9")),
    ]
    assert round_.decisions[0] == ((0, rules.SPLIT), (0, rules.STAND), (1, rules.STAND))
    assert round_.dealer_total == 26
    assert round_.seats[0].payoff == 2.0


def test_split_aces_take_one_card_each_and_stop() -> None:
    deck = load_deck(SHOE)
    shoe = (
        card("A"),
        card("T"),
        card("A", "d"),
        card("6"),
        card("9"),
        card("9", "h"),
        card("K", "d"),
    )
    policy = FixedPolicy(rules.SPLIT, rules.HIT)
    round_ = rules.play_out(deck, shoe, n_seats=1, policies=[policy])
    assert [hand.cards for hand in round_.seats[0].hands] == [
        (card("A"), card("9")),
        (card("A", "d"), card("9", "h")),
    ]
    assert round_.decisions[0] == ((0, rules.SPLIT),)
    assert round_.dealer_total == 26
    assert round_.seats[0].payoff == 2.0


def test_late_surrender_loses_half_a_unit_and_stops_the_dealer() -> None:
    deck = load_deck(SHOE)
    shoe = (card("K"), card("9"), card("6"), card("7"))
    policy = FixedPolicy(rules.SURRENDER)
    round_ = rules.play_out(deck, shoe, n_seats=1, policies=[policy])
    assert round_.seats[0].payoff == -0.5
    assert round_.dealer == (card("9"), card("7"))
    assert round_.draws_used == 4


def test_a_second_hand_cannot_surrender_after_a_split() -> None:
    deck = load_deck(SHOE)
    # A split hand is never offered surrender, so the policy's preference is
    # ignored and it stands instead; the option table shows it.
    shoe = (card("9"), card("T"), card("9", "d"), card("6"), card("2"), card("3"), card("K"))
    policy = FixedPolicy(rules.SPLIT, rules.SURRENDER)
    round_ = rules.play_out(deck, shoe, n_seats=1, policies=[policy])
    assert rules.SURRENDER not in policy.calls[-1][2]
    assert round_.decisions[0] == ((0, rules.SPLIT), (0, rules.STAND), (1, rules.STAND))
    assert round_.dealer_total == 26
    assert round_.seats[0].payoff == 2.0


def test_play_out_rejects_an_illegal_action_and_a_short_shoe() -> None:
    deck = load_deck(SHOE)
    # Seat 0: K, 9 is not a pair, so split is not one of its options.
    shoe = (card("K"), card("9"), card("9", "h"), card("7"), card("2"))
    with pytest.raises(ValueError, match="not one of"):
        rules.play_out(deck, shoe, n_seats=1, policies=[IllegalPolicy(rules.SPLIT)])
    with pytest.raises(ValueError, match="ran out of cards"):
        rules.play_out(deck, shoe[:3], n_seats=1, policies=[FixedPolicy()])
    with pytest.raises(ValueError, match="one policy per seat"):
        rules.play_out(deck, shoe, n_seats=2, policies=[FixedPolicy()])
    with pytest.raises(ValueError, match="at least one seat"):
        rules.play_out(deck, shoe, n_seats=0, policies=[])


def test_two_seats_play_the_same_round_in_seat_order() -> None:
    deck = load_deck(SHOE)
    # Round robin for two seats: seat 0 K, seat 1 Q, dealer up 9, seat 0 6,
    # seat 1 7, dealer hole 7, then the dealer's draw.
    shoe = (card("K"), card("Q"), card("9"), card("6"), card("7", "h"), card("7"), card("5"))
    round_ = rules.play_out(deck, shoe, n_seats=2, policies=[FixedPolicy(), FixedPolicy()])
    assert [hand.cards for hand in round_.seats[0].hands] == [(card("K"), card("6"))]
    assert [hand.cards for hand in round_.seats[1].hands] == [(card("Q"), card("7", "h"))]
    assert round_.dealer == (card("9"), card("7"), card("5"))
    assert round_.dealer_total == 21
    assert [seat.payoff for seat in round_.seats] == [-1.0, -1.0]
    assert round_.draws_used == 7
    assert [len(seat.hands) for seat in round_.seats] == [1, 1]


def test_a_shuffled_sample_stays_inside_the_rules() -> None:
    deck = load_deck(SHOE)
    registry = CRNRegistry(SeedTree(20261102))
    devious = FixedPolicy(rules.HIT, rules.DOUBLE, rules.SPLIT, rules.SURRENDER)
    for deal_id in range(200):
        shoe = list(fisher_yates([int(one) for one in deck.instances()], registry.deck(deal_id)))
        round_ = rules.play_out(deck, shoe, n_seats=2, policies=[devious, FixedPolicy(rules.STAND)])
        for seat in round_.seats:
            assert seat.hands
            assert seat.payoff == sum(hand.payoff for hand in seat.hands)
            for hand in seat.hands:
                assert hand.payoff in ALLOWED_PAYOFFS
                assert hand.stake in (1, 2)
                assert len(hand.cards) >= 2
        assert len(round_.dealer) >= 2
        assert round_.draws_used <= deck.n_instances
        assert rules.dealer_hits(round_.dealer_total) is False


# ---------------------------------------------------------------------------
# The engine path: the hooks object, checked against the rule core on the same
# deals. The rule core is the oracle, the hooks are what the benchmark drives,
# and a disagreement between them is the failure this file exists to catch.
# ---------------------------------------------------------------------------

SEED = 20261102
DEALS = range(24)


def shuffled_shoe(deal_id: int) -> list[int]:
    """Return the shoe in the order the engine's setup deals it from the bottom."""
    deck = load_deck(SHOE)
    registry = CRNRegistry(SeedTree(SEED))
    return [
        int(one)
        for one in fisher_yates([int(card_) for card_ in deck.instances()], registry.deck(deal_id))
    ]


def dealt_state(deal_id: int = 0) -> tuple[object, State]:
    """Return the loaded game and a state dealt at ``deal_id``, without an engine run."""
    game = load_game("blackjack")
    state = State(
        deck=game.spec,
        zones={zone.id: zone for zone in game.zones},
        n_players=game.n_players,
    )
    rng = CRNRegistry(SeedTree(SEED)).deck(deal_id)
    state, _ = game.hooks.setup(state, rng, deal_id)
    return game, state


def hand_from(obs: Observation) -> rules.Hand:
    """Rebuild a rule-core hand from an observation: symbolic faces plus the flags."""
    flags = obs.visible["hand_flags"]
    return rules.Hand(
        cards=tuple(card(face["rank"], face["suit"]) for face in obs.visible["hand"]),
        doubled=bool(flags["doubled"]),
        from_split=bool(flags["from_split"]),
        split_aces=bool(flags["split_aces"]),
        surrendered=bool(flags["surrendered"]),
    )


def hands_of(state: State, seat: int) -> list[list[int]]:
    """Return the seat's hands from the engine's zones, in slot order."""
    return [
        list(state.zones[f"hand[{seat}][{index}]"].cards)
        for index in range(rules.MAX_HANDS)
        if state.zones[f"hand[{seat}][{index}]"].cards
    ]


class ProfileAgent:
    """Play one rule-core policy through the engine's observation contract.

    The round trip is the point: the agent rebuilds the core's hand from the
    observation's symbolic faces and the engine's own flags, asks the same
    policy object the core path asks, and returns an action the engine's table
    allows. A key or flag the observation drops shows up as a disagreement.
    """

    compute_budget = ComputeBudget(wall_ms=None)

    def __init__(self, policy: rules.Policy) -> None:
        self.policy = policy
        self.seat: int | None = None
        self.payoff: float | None = None

    def reset(self, seat: int, game_info: object, rng: object) -> None:
        del game_info, rng
        self.seat = seat

    def act(self, obs: Observation, legal: LegalActions) -> str:
        assert self.seat is not None
        action = self.policy(
            self.seat,
            int(obs.visible["hand_index"]),
            hand_from(obs),
            int(obs.visible["dealer_upcard"]),
            tuple(legal.actions),
        )
        assert action in legal.actions, (obs.visible["hand_index"], action, legal.actions)
        return action

    def end_episode(self, payoff: float) -> None:
        self.payoff = payoff


PROFILE_PAIRS: tuple[tuple[rules.Policy, rules.Policy], ...] = (
    (FixedPolicy(), FixedPolicy()),
    (FixedPolicy(rules.HIT), FixedPolicy(rules.HIT)),
    (FixedPolicy(rules.DOUBLE, rules.HIT), FixedPolicy(rules.HIT)),
    (FixedPolicy(rules.SPLIT, rules.DOUBLE, rules.HIT), FixedPolicy(rules.SPLIT, rules.STAND)),
    (
        FixedPolicy(rules.SURRENDER, rules.STAND),
        FixedPolicy(rules.SPLIT, rules.SURRENDER, rules.STAND),
    ),
)


def test_the_engine_deals_the_shuffled_shoe_in_round_robin_order() -> None:
    game = load_game("blackjack")
    # A policy that stands leaves each hand at its opening two cards, so the zone
    # shows exactly what the deal took from the shoe.
    for deal_id in (0, 1, 2, 3):
        shoe = shuffled_shoe(deal_id)
        orchestrator = Orchestrator(
            game,
            [ProfileAgent(FixedPolicy()), ProfileAgent(FixedPolicy())],
            SeedTree(SEED),
            stream_events=False,
        )
        _, state, _ = orchestrator.run_episode(deal_id)
        assert list(state.zones["hand[0][0]"].cards) == [shoe[0], shoe[3]], deal_id
        assert list(state.zones["hand[1][0]"].cards) == [shoe[1], shoe[4]], deal_id
        assert list(state.zones["dealer"].cards)[:2] == [shoe[2], shoe[5]], deal_id


@pytest.mark.parametrize("policies", PROFILE_PAIRS)
def test_the_engine_and_the_rule_core_agree_on_every_deal(
    policies: tuple[rules.Policy, rules.Policy],
) -> None:
    game = load_game("blackjack")
    for deal_id in DEALS:
        shoe = shuffled_shoe(deal_id)
        round_ = rules.play_out(game.spec, shoe, n_seats=2, policies=list(policies))
        agents = [ProfileAgent(policies[0]), ProfileAgent(policies[1])]
        orchestrator = Orchestrator(game, agents, SeedTree(SEED), stream_events=False)
        result, state, _ = orchestrator.run_episode(deal_id)
        where = f"deal {deal_id}, shoe {shoe[:6]}"
        assert dict(result.payoffs) == {
            0: round_.seats[0].payoff,
            1: round_.seats[1].payoff,
        }, where
        for seat, seat_result in enumerate(round_.seats):
            assert hands_of(state, seat) == [
                list(core_hand.cards) for core_hand in seat_result.hands
            ], where
            assert state.counters.get(f"hands[{seat}]") == len(seat_result.hands), where
        assert list(state.zones["dealer"].cards) == list(round_.dealer), where
        assert result.metadata["decisions"] == sum(len(row) for row in round_.decisions), where
        assert result.metadata["steps"] >= result.metadata["decisions"]
        assert agents[0].payoff == result.payoffs[0]


def test_the_profiles_cover_splits_doubles_surrenders_naturals_and_busts() -> None:
    game = load_game("blackjack")
    deck = game.spec
    markers: set[str] = set()
    for policies in PROFILE_PAIRS:
        for deal_id in DEALS:
            round_ = rules.play_out(
                deck, shuffled_shoe(deal_id), n_seats=2, policies=list(policies)
            )
            for seat_result in round_.seats:
                if len(seat_result.hands) > 1:
                    markers.add("split")
                for settled in seat_result.hands:
                    if settled.stake == 2:
                        markers.add("double")
                    markers.add(settled.outcome)
            if rules.is_bust(deck, round_.dealer):
                markers.add("dealer-bust")
            if round_.dealer_natural:
                markers.add("dealer-natural")
    assert {
        "blackjack",
        "bust",
        "double",
        "loss",
        "push",
        "split",
        "surrender",
        "win",
    } <= markers, markers


def test_the_observation_matches_the_agents_lane_view() -> None:
    game, state = dealt_state()
    for seat in (0, 1):
        obs = game.hooks.observation(state, seat)
        core_hand = hand_from(obs)
        view = read_blackjack_view(obs)
        assert view.player_total == rules.hand_total(game.spec, core_hand.cards)
        assert view.soft == rules.hand_is_soft(game.spec, core_hand.cards)
        assert view.dealer_upcard == int(obs.visible["dealer_upcard"])
        assert view.pair_rank == obs.private.get("pair_rank")
        assert obs.visible["seat"] == seat
        assert obs.visible["hand"] == obs.private["card"]
        assert obs.visible["hands"] == [obs.visible["hand"]]
        assert obs.visible["hand_totals"] == [view.player_total]


def test_hi_lo_uses_only_the_deciding_seats_known_cards_and_shoe_depth() -> None:
    game = load_game("blackjack")
    hooks = game.hooks
    table = Orchestrator(game, [FirstLegalAgent(), FirstLegalAgent()], SeedTree(SEED))
    initial = table.initial_state()
    player = (card("K"), card("6"))
    opponent = (card("8"), card("2"))
    dealer = (card("T", "d"), card("5"))

    def arrange(opponent: tuple[int, ...], dealer: tuple[int, ...]) -> State:
        dealt = {*player, *opponent, *dealer}
        shoe = initial.zone("shoe")
        zones = {
            "shoe": shoe.with_cards([one for one in shoe.cards if one not in dealt]),
            "hand[0][0]": initial.zone("hand[0][0]").with_cards(player),
            "hand[1][0]": initial.zone("hand[1][0]").with_cards(opponent),
            "dealer": initial.zone("dealer").with_cards(dealer),
        }
        state = initial.update_zones(zones).with_face_up(frozenset({dealer[0]}))
        return state.with_counters(Counters({"hands[0]": 1, "hands[1]": 1}))

    state = arrange(opponent, dealer)
    before = hooks.observation(state, 0)
    swapped = arrange((card("8"), card("Q")), (dealer[0], card("K", "h")))
    assert before == hooks.observation(swapped, 0)
    assert before.private["known_card_values"] == (6, 10, 10)
    assert before.visible["decks_remaining"] == pytest.approx((312 - 6) / 52)
    assert not visible_instances(state, "shoe", 0)
    assert hooks.observation(state, 1).private["known_card_values"] == (2, 8, 10)

    agent = HiLoCountingAgent()
    legal = hooks.legal_actions(state, 0)
    assert agent.act(before, legal) == rules.SURRENDER
    revealed = state.with_face_up(state.face_up | {dealer[1]})
    after = hooks.observation(revealed, 0)
    assert after.private["known_card_values"] == (5, 6, 10, 10)
    assert agent.act(after, legal) == rules.STAND


def test_the_hole_card_is_hidden_until_the_dealer_draws() -> None:
    game = load_game("blackjack")
    hooks = game.hooks
    rng = CRNRegistry(SeedTree(SEED)).stream(0, "chance")
    state: State | None = None
    for deal_id in DEALS:
        _, dealt = dealt_state(deal_id)
        if not hooks.is_terminal(dealt):
            state = dealt
            break
    assert state is not None, "every deal in the sample ends in the peek"
    before = hooks.observation(state, 0)
    assert before.visible["dealer_total"] is None
    assert before.visible["dealer_has_natural"] is False
    assert len(before.visible["dealer"]) == 1
    hole = state.zones["dealer"].cards[1]
    assert hole not in state.face_up
    while not hooks.is_terminal(state):
        actor = hooks.actor(state)
        if actor is None:
            state, _ = hooks.auto_step(state, rng)
        else:
            state, _ = hooks.apply(state, actor, rules.STAND, rng)
    after = hooks.observation(state, 0)
    assert hole in state.face_up
    assert len(after.visible["dealer"]) == len(state.zones["dealer"].cards)
    assert after.visible["dealer_total"] == rules.hand_total(game.spec, state.zones["dealer"].cards)
    assert after.visible["dealer_total"] >= 17 or rules.is_bust(
        game.spec, state.zones["dealer"].cards
    )
    assert after.private["settled"] is True


def test_legal_actions_are_the_canonical_table_for_the_acting_hand() -> None:
    game, state = dealt_state(0)
    hooks = game.hooks
    if hooks.is_terminal(state):
        pytest.skip("deal 0 ends in the peek")
    actions = hooks.legal_actions(state, 0).actions
    assert actions
    assert tuple(actions) == tuple(name for name in rules.ACTION_ORDER if name in actions)
    assert set(actions) <= set(rules.ACTION_ORDER)
    with pytest.raises(HookContractError, match="is not seat 1's decision"):
        hooks.legal_actions(state, 1)


def test_action_map_decodes_positionally_and_refuses_an_out_of_range_index() -> None:
    game, state = dealt_state(0)
    hooks = game.hooks
    actions = hooks.legal_actions(state, 0).actions
    assert blackjack_hooks.ACTION_AXIS == -1
    assert action_map((0, 0, 0)) == actions[0]
    assert action_map((3, 1, len(actions) - 1)) == actions[-1]
    with pytest.raises(HookContractError, match="outside the decision"):
        action_map((0, 0, len(actions)))
    blackjack_hooks._DECISION.set(None)
    with pytest.raises(HookContractError, match="no decision context"):
        action_map((0, 0, 0))
    hooks.legal_actions(state, 0)
    with pytest.raises(HookContractError, match="needs the policy's action indices"):
        action_map(())


def test_the_observation_and_encoder_carry_the_model_index() -> None:
    game, state = dealt_state(0)
    hooks = game.hooks
    obs = hooks.observation(state, 0)
    total = int(obs.private["player_total"])
    soft = bool(obs.private["soft"])
    upcard = int(obs.private["dealer_upcard"])
    hand = blackjack_hooks.hand_state_index(total, soft)
    outcome = blackjack_hooks.OUTCOME_ONGOING
    assert obs.private["model_observation_index"] == model_observation_index(
        hand, upcard, outcome
    )
    assert obs.private["model_observation_indices"] == model_observation_indices(
        hand, upcard, outcome
    )
    assert obs.private["model_observation_indices"] == [hand, upcard - 2, outcome]
    assert model_observation_index(0, 2, 0) == 0
    assert MODEL_OBSERVATION_SPACE == 30 * 10 * 5 == 1500
    legal = hooks.legal_actions(state, 0)
    assert observation_encoder(obs, legal) == list(obs.private["model_observation_indices"])
    with pytest.raises(HookContractError, match="model_observation_indices"):
        observation_encoder(Observation(player=0, visible={}), legal)
    wrong_length = Observation(
        player=0,
        visible={},
        private={"model_observation_indices": [hand, upcard - 2, outcome, 0]},
    )
    with pytest.raises(HookContractError, match="declared modalities"):
        observation_encoder(wrong_length, legal)
    outside = Observation(
        player=0,
        visible={},
        private={"model_observation_indices": [hand, upcard - 2, blackjack_hooks.OUTCOME_VALUES]},
    )
    with pytest.raises(HookContractError, match="outside"):
        observation_encoder(outside, legal)


def test_the_model_modalities_match_the_aif_document() -> None:
    """The three published axes are the document's declared (30, 10, 5)."""
    from gnn_cards.aif.derive_ab import BLACKJACK_DIMS

    assert BLACKJACK_DIMS.modality_dims == blackjack_hooks.MODALITY_DIMS
    assert blackjack_hooks.hand_state_index(4, False) == 0
    assert blackjack_hooks.hand_state_index(21, False) == 17
    assert blackjack_hooks.hand_state_index(12, True) == 18
    assert blackjack_hooks.hand_state_index(21, True) == 27
    assert blackjack_hooks.hand_state_index(22, False) == blackjack_hooks.HAND_BUST == 28
    with pytest.raises(ValueError, match="at least 4"):
        blackjack_hooks.hand_state_index(3, False)


def test_the_encoder_feeds_the_declared_model_renderer() -> None:
    """One decision's encoded observation is accepted by the document's model."""
    from gnn_cards.aif.render_numpy import NumPyRenderer
    from gnn_cards.gnn import BLACKJACK_TEMPLATE
    from gnn_cards.gnn.binding import model_from_spec, read_gnn

    game, state = dealt_state(0)
    obs = game.hooks.observation(state, 0)
    legal = game.hooks.legal_actions(state, 0)
    encoded = observation_encoder(obs, legal)
    model = model_from_spec(read_gnn(BLACKJACK_TEMPLATE))
    posterior = NumPyRenderer(model).infer_states(encoded)
    assert [vector.shape for vector in posterior] == [(30,), (10,), (8,), (3,)]
    assert all(float(vector.sum()) == pytest.approx(1.0) for vector in posterior)


def test_a_settled_observation_hides_the_total_and_reports_settlement() -> None:
    game = load_game("blackjack")
    hooks = game.hooks
    agents = [ProfileAgent(FixedPolicy(rules.HIT)), ProfileAgent(FixedPolicy(rules.HIT))]
    result, state, _ = Orchestrator(
        game, agents, SeedTree(SEED), stream_events=False
    ).run_episode(0)
    assert result.metadata["decisions"] >= 2
    busted = [
        seat
        for seat in (0, 1)
        if rules.is_bust(game.spec, hand_from(hooks.observation(state, seat)).cards)
    ]
    assert busted, "hitting every hand busts it"
    for seat in (0, 1):
        obs = hooks.observation(state, seat)
        assert obs.private["settled"] is True
        if seat in busted:
            assert "player_total" not in obs.private


def test_a_settled_observation_reports_the_outcome_modality() -> None:
    game = load_game("blackjack")
    hooks = game.hooks
    agents = [
        ProfileAgent(FixedPolicy(rules.STAND)),
        ProfileAgent(FixedPolicy(rules.STAND)),
    ]
    result, state, _ = Orchestrator(
        game, agents, SeedTree(SEED), stream_events=False
    ).run_episode(0)
    assert sorted(result.payoffs) == [0, 1]
    for seat in (0, 1):
        obs = hooks.observation(state, seat)
        if "model_observation_indices" not in obs.private:
            continue  # a busted hand publishes no model view
        indices = obs.private["model_observation_indices"]
        assert len(indices) == 3
        assert indices[2] in (
            blackjack_hooks.OUTCOME_WIN,
            blackjack_hooks.OUTCOME_LOSE,
            blackjack_hooks.OUTCOME_PUSH,
        )


def test_the_phase_moves_from_deal_to_play_to_settle() -> None:
    game, state = dealt_state(0)
    hooks = game.hooks
    if hooks.is_terminal(state):
        pytest.skip("deal 0 ends in the peek")
    rng = CRNRegistry(SeedTree(SEED)).stream(0, "chance")
    assert hooks.phase(state) == "deal"
    state, _ = hooks.apply(state, 0, rules.STAND, rng)
    assert hooks.phase(state) == "play"
    while not hooks.is_terminal(state):
        actor = hooks.actor(state)
        if actor is None:
            state, _ = hooks.auto_step(state, rng)
        else:
            state, _ = hooks.apply(state, actor, rules.STAND, rng)
    assert hooks.phase(state) == "settle"
    assert set(hooks.payoffs(state)) == {0, 1}


def test_an_episode_plays_with_trivial_agents_and_replays() -> None:
    game = load_game("blackjack")
    orchestrator = Orchestrator(
        game, [FirstLegalAgent(), FirstLegalAgent()], SeedTree(SEED), stream_events=False
    )
    result, state, _ = orchestrator.run_episode(0)
    hooks = game.hooks
    assert sorted(result.payoffs) == [0, 1]
    # Blackjack settles each seat against the house, so the seats' payoffs need not
    # sum to zero. The dealer plays out only while a hand is neither busted nor
    # surrendered; when it stops short, every hand therefore went over.
    dealer = tuple(state.zones["dealer"].cards)
    if rules.dealer_hits(rules.hand_total(game.spec, dealer)):
        for seat in (0, 1):
            obs = hooks.observation(state, seat)
            assert rules.is_bust(game.spec, hand_from(obs).cards)
    assert state_digest(replay_result(result, game.spec)) == state_digest(state)
    again, state_again, _ = Orchestrator(
        game, [FirstLegalAgent(), FirstLegalAgent()], SeedTree(SEED), stream_events=False
    ).run_episode(0)
    assert again.payoffs == result.payoffs
    assert state_digest(state_again) == state_digest(state)


def test_the_loader_resolves_blackjack() -> None:
    game = load_game("blackjack")
    assert game.name == "blackjack"
    assert game.n_players == blackjack_hooks.DEFAULT_PLAYERS == 2
    assert game.deck == game.spec.name == "repeat(french52,6)"
    assert [zone.id for zone in game.zones] == [
        "shoe",
        "dealer",
        *[f"hand[{seat}][{index}]" for seat in range(2) for index in range(rules.MAX_HANDS)],
    ]
    assert [phase.name for phase in game.phases] == ["deal", "play", "settle"]
    assert game.spec.n_instances == 312
    assert game.spec.n_types == 52
    assert dict(game.rules) == dict(rules.BLACKJACK_RULES)
    # The composed shoe keeps french52's declared values: rank as its code (2 = "2")
    # and suit resolved. Symbolic faces come from games.decode, checked above.
    assert game.spec.card_attributes(0) == game.spec.type_attributes(0) == {
        "rank": 2,
        "suit": "c",
    }
