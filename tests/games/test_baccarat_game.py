"""Baccarat's rule core, its engine path, and the exact eight-deck enumeration.

The shoe is ``repeat(french52, 8)`` and card values come from the shared deck
views, so the tests build hands from card instances and let the views total
them. The tableau is pinned cell by cell against the published Punto Banco rules
and against the exact analyzer in :mod:`gnn_cards.eval.baccarat_exact`, which
enumerates the same rules over value classes: a change to one that the other
does not make fails here.

Deal order, which the tests write out in full: player, banker, player, banker,
then a third card for the player if the player draws and a third card for the
banker if the tableau says so. The same order is what the engine path deals, and
the engine tests at the end of this file resolve engine episodes through the
rule core and compare the two paths deal for deal.

The exact enumeration at the end of this file costs about one second (the whole
file runs in about that), which is why none of it carries a ``slow`` marker: the
gate runs it every time rather than only under a selection.

This file is ``test_baccarat_game.py`` rather than ``test_baccarat.py`` because
pytest imports test modules by basename, and the AIF lane's
``tests/aif/test_baccarat.py`` already holds the plain basename: two files with
the same name in different test directories cannot be collected in one run.
"""

from __future__ import annotations

import pytest

from gnn_cards.api import ComputeBudget, LegalActions, Observation
from gnn_cards.core.deck import load_deck
from gnn_cards.core.rng import CRNRegistry, SeedTree, fisher_yates
from gnn_cards.core.zones import State
from gnn_cards.engine.hooks import GameHooks, HookContractError
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.eval.baccarat_exact import _banker_draws as exact_banker_draws
from gnn_cards.games import load_game
from gnn_cards.games.baccarat import hooks as baccarat_hooks
from gnn_cards.games.baccarat import rules

SHOE = "repeat(french52, 8)"
SEED = 4242


def card(rank: str, suit: str = "c", copy: int = 0) -> int:
    """Return one instance id of the eight-deck shoe.

    ``french52`` is rank-major (``id = rank_index * 4 + suit_index``) and
    ``repeat`` is copy-major (``copy_index * n_types + type_id``); both are
    asserted against known ids rather than trusted.
    """
    deck = load_deck(SHOE)
    type_id = deck.attribute_index("rank", rank) * 4 + deck.attribute_index("suit", suit)
    return type_id + copy * deck.n_types


def test_the_shoe_is_eight_decks_and_the_value_classes_hold() -> None:
    deck = load_deck(SHOE)
    assert deck.n_types == 52
    assert deck.n_instances == 416
    assert card("A", "s", 7) == 51 + 7 * 52
    assert rules.hand_total(deck, (card("A"), card("9"))) == 0
    assert rules.hand_total(deck, (card("T"), card("J"))) == 0
    assert rules.hand_total(deck, (card("K"), card("Q"))) == 0
    assert rules.hand_total(deck, (card("9"), card("9"), card("9"))) == 7
    assert rules.hand_total(deck, (card("2"), card("3"))) == 5


def test_the_banker_tableau_is_the_published_one() -> None:
    for banker_total in range(10):
        for third in range(10):
            if banker_total <= 2:
                expected = True
            elif banker_total == 3:
                expected = third != 8
            elif banker_total == 4:
                expected = 2 <= third <= 7
            elif banker_total == 5:
                expected = 4 <= third <= 7
            elif banker_total == 6:
                expected = third in (6, 7)
            else:
                expected = False
            assert rules.banker_draws(banker_total, third) is expected, (
                f"banker {banker_total} against third card {third}"
            )


def test_the_banker_tableau_matches_the_exact_analyzer() -> None:
    """The rules and ``eval.baccarat_exact`` enumerate the same tableau."""

    for banker_total in range(10):
        for third in range(10):
            assert rules.banker_draws(banker_total, third) == exact_banker_draws(
                banker_total, third
            )


def test_the_player_draws_on_zero_through_five_unless_the_coup_is_a_natural() -> None:
    for total in range(10):
        assert rules.player_draws(total, natural=False) is (total <= 5)
        assert rules.player_draws(total, natural=True) is False
    with pytest.raises(ValueError, match=r"0\.\.9"):
        rules.player_draws(10, natural=False)


def test_a_natural_ends_the_coup_without_a_third_card() -> None:
    deck = load_deck(SHOE)
    coup = rules.resolve_coup(deck, (card("A"), card("K"), card("8"), card("9")))
    assert coup.player_total == 9
    assert coup.banker_total == 9
    assert coup.outcome == rules.TIE
    assert coup.natural is True
    assert coup.cards_used == 4
    assert rules.is_natural(deck, coup.player) is True


def test_the_banker_draws_against_a_low_third_card() -> None:
    deck = load_deck(SHOE)
    # Player 2,3 = 5 draws a 2 -> 7; banker A,2 = 3 draws on any third but 8,
    # gets a 6 -> 9 and wins.
    coup = rules.resolve_coup(
        deck, (card("2"), card("A"), card("3"), card("2"), card("2"), card("6"))
    )
    assert coup.player_total == 7
    assert coup.banker_total == 9
    assert coup.outcome == rules.BANKER
    assert coup.cards_used == 6


def test_the_banker_stands_when_the_third_card_is_an_eight() -> None:
    deck = load_deck(SHOE)
    # Player 2,3 = 5 draws an 8 -> 3; banker A,2 = 3 stands against it -> tie.
    coup = rules.resolve_coup(deck, (card("2"), card("A"), card("3"), card("2"), card("8")))
    assert coup.player_total == 3
    assert coup.banker_total == 3
    assert coup.outcome == rules.TIE
    assert coup.cards_used == 5


def test_the_player_stands_on_six_and_the_banker_draws_on_five_or_less() -> None:
    deck = load_deck(SHOE)
    # Player 2,4 = 6 stands; banker A,2 = 3 draws a 5 -> 8 and wins.
    coup = rules.resolve_coup(deck, (card("2"), card("A"), card("4"), card("2"), card("5")))
    assert coup.player_total == 6
    assert coup.banker_total == 8
    assert coup.outcome == rules.BANKER
    assert coup.cards_used == 5


def test_the_settlement_pays_the_commission_and_the_tie_bet() -> None:
    assert rules.payoff(rules.BANKER, rules.BANKER) == pytest.approx(0.95)
    assert rules.payoff(rules.BANKER, rules.PLAYER) == -1.0
    assert rules.payoff(rules.BANKER, rules.TIE) == 0.0
    assert rules.payoff(rules.PLAYER, rules.PLAYER) == 1.0
    assert rules.payoff(rules.PLAYER, rules.TIE) == 0.0
    assert rules.payoff(rules.PLAYER, rules.BANKER) == -1.0
    assert rules.payoff(rules.TIE, rules.TIE) == 8.0
    assert rules.payoff(rules.TIE, rules.PLAYER) == -1.0
    assert rules.payoff(rules.TIE, rules.BANKER) == -1.0
    assert rules.payoff(rules.BANKER, rules.BANKER, stake=10.0) == pytest.approx(9.5)
    with pytest.raises(ValueError, match="bet must be one of"):
        rules.payoff("house", rules.TIE)
    with pytest.raises(ValueError, match="result must be one of"):
        rules.payoff(rules.TIE, "void")


def test_a_short_shoe_is_refused_rather_than_guessed() -> None:
    deck = load_deck(SHOE)
    with pytest.raises(ValueError, match="at least four cards"):
        rules.resolve_coup(deck, (card("2"), card("3"), card("4")))
    with pytest.raises(ValueError, match="shoe ran out"):
        # Player 2,3 = 5 draws, and there is no fifth card to draw.
        rules.resolve_coup(deck, (card("2"), card("A"), card("3"), card("2")))


# -- exact enumeration over the eight-deck value classes ---------------------
#
# The rules' own exact edges, enumerated rather than sampled: the walk visits
# every ordered sequence of card *values* the coup can deal, weighting each by
# the product of the remaining-count ratios, and resolves the draws through the
# rules' own tableau (`player_draws`, `banker_draws`, `outcome`). No Monte Carlo
# is involved, and the result is compared both to §11.5's published targets and
# to the independent analyzer in `gnn_cards.eval.baccarat_exact`.


def _value_counts(decks: int = 8) -> tuple[int, ...]:
    """Counts for values 0..9: ten/jack/queen/king are 0, each other value is 4/deck."""
    return (4 * 4 * decks,) + (4 * decks,) * 9


def _exact_probabilities(decks: int = 8) -> dict[str, float]:
    """Return the exact player/banker/tie probabilities by enumeration."""
    counts = list(_value_counts(decks))
    total = sum(counts)
    wins = {rules.PLAYER: 0.0, rules.BANKER: 0.0, rules.TIE: 0.0}

    def settle(player_total: int, banker_total: int, weight: float) -> None:
        wins[rules.outcome(player_total, banker_total)] += weight

    for p1 in range(10):
        counts[p1] -= 1
        w1 = (counts[p1] + 1) / total
        t1 = total - 1
        for b1 in range(10):
            counts[b1] -= 1
            w2 = (counts[b1] + 1) / t1
            t2 = t1 - 1
            for p2 in range(10):
                counts[p2] -= 1
                w3 = (counts[p2] + 1) / t2
                t3 = t2 - 1
                for b2 in range(10):
                    counts[b2] -= 1
                    w4 = (counts[b2] + 1) / t3
                    weight = w1 * w2 * w3 * w4
                    t4 = t3 - 1
                    player_total = (p1 + p2) % 10
                    banker_total = (b1 + b2) % 10
                    natural = player_total >= rules.NATURAL_TOTAL or (
                        banker_total >= rules.NATURAL_TOTAL
                    )
                    if natural:
                        settle(player_total, banker_total, weight)
                    elif rules.player_draws(player_total, natural=False):
                        for p3 in range(10):
                            counts[p3] -= 1
                            w5 = (counts[p3] + 1) / t4
                            t5 = t4 - 1
                            player_final = (player_total + p3) % 10
                            if rules.banker_draws(banker_total, p3):
                                for b3 in range(10):
                                    counts[b3] -= 1
                                    w6 = (counts[b3] + 1) / t5
                                    settle(
                                        player_final,
                                        (banker_total + b3) % 10,
                                        weight * w5 * w6,
                                    )
                                    counts[b3] += 1
                            else:
                                settle(player_final, banker_total, weight * w5)
                            counts[p3] += 1
                    elif banker_total <= 5:
                        for b3 in range(10):
                            counts[b3] -= 1
                            w5 = (counts[b3] + 1) / t4
                            settle(player_total, (banker_total + b3) % 10, weight * w5)
                            counts[b3] += 1
                    else:
                        settle(player_total, banker_total, weight)
                    counts[b2] += 1
                counts[p2] += 1
            counts[b1] += 1
        counts[p1] += 1
    return wins


def test_the_exact_enumeration_matches_the_published_edges() -> None:
    """Handoff §11.5: banker ~1.06 %, player ~1.24 %, tie ~14.4 %, to four decimals."""
    from gnn_cards.eval.baccarat_exact import edges as exact_edges
    from gnn_cards.eval.baccarat_exact import outcome_probabilities as exact_probabilities

    probabilities = _exact_probabilities()
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-12)
    assert probabilities == pytest.approx(exact_probabilities(), abs=1e-12)

    player, banker, tie = (
        probabilities[rules.PLAYER],
        probabilities[rules.BANKER],
        probabilities[rules.TIE],
    )
    player_edge = player - banker
    banker_edge = (1.0 - rules.BANKER_COMMISSION) * banker - player
    tie_edge = (rules.TIE_PAYOUT + 1.0) * tie - 1.0
    # §11.5 publishes banker 1.06 % and player 1.24 % to four decimals and the tie
    # edge as 14.4 %; that last figure carries one decimal there, so its
    # tolerance is 5e-4 rather than 1e-4.
    assert -banker_edge == pytest.approx(0.0106, abs=1e-4)
    assert -player_edge == pytest.approx(0.0124, abs=1e-4)
    assert -tie_edge == pytest.approx(0.144, abs=5e-4)
    assert exact_edges() == pytest.approx(
        {"banker": -banker_edge, "player": -player_edge, "tie": -tie_edge}, abs=1e-12
    )


# -- the engine path ---------------------------------------------------------
#
# The rule core is the fast path the numbers come from; ``hooks.py`` is the
# correctness path the orchestrator drives. These tests play engine episodes and
# settle hand-built coups, then resolve the same shoes through the rule core, so
# the two paths cannot disagree without a failure naming the deal.


class ScriptedAgent:
    """An agent that always places the bet it was built with."""

    compute_budget = ComputeBudget()

    def __init__(self, bet: str) -> None:
        self.bet = bet
        self.payoff: float | None = None

    def reset(self, seat: int, game_info: object, rng: object) -> None:
        self.seat = seat

    def act(self, obs: Observation, legal: LegalActions) -> str:
        assert self.bet in legal.actions, (self.bet, legal.actions)
        return self.bet

    def end_episode(self, payoff: float) -> None:
        self.payoff = payoff


def _chance_rng() -> object:
    return SeedTree(SEED).generator("baccarat-test")


def _engine_state(cards: tuple[int, ...]) -> State:
    """Build a state whose shoe deals ``cards`` in order from its bottom."""
    game = load_game("baccarat")
    zones = {zone.id: zone for zone in game.zones}
    return State(
        deck=game.spec,
        zones={
            "shoe": zones["shoe"].with_cards(cards),
            "player": zones["player"],
            "banker": zones["banker"],
        },
        n_players=2,
    )


def _play_engine(
    cards: tuple[int, ...], bets: tuple[str, str] = ("banker", "tie")
) -> tuple[GameHooks, State]:
    """Bet, deal, and settle a hand-built coup through the engine path."""
    hooks: GameHooks = load_game("baccarat").hooks
    state = _engine_state(cards)
    rng = _chance_rng()
    for seat, bet in enumerate(bets):
        assert hooks.actor(state) == seat, "seats bet in seat order"
        state, _ = hooks.apply(state, seat, bet, rng)
    steps = 0
    while not hooks.is_terminal(state):
        state, _ = hooks.auto_step(state, rng)
        steps += 1
        assert steps <= 8, "a coup resolves within six cards and one settle step"
    return hooks, state


def test_the_game_loads_with_the_declared_phases() -> None:
    game = load_game("baccarat")
    assert game.n_players == 2
    assert tuple(phase.name for phase in game.phases) == ("bet", "deal", "settle")
    assert game.hooks.phase(_engine_state(())) == "bet"


def test_the_engine_path_resolves_the_same_coup_as_the_rule_core() -> None:
    """Play engine episodes and resolve each shoe through the rule core."""
    game = load_game("baccarat")
    registry = CRNRegistry(SeedTree(SEED))
    bets = ("banker", "tie")
    orchestrator = Orchestrator(
        game,
        [ScriptedAgent(bets[0]), ScriptedAgent(bets[1])],
        SeedTree(SEED),
        stream_events=False,
    )
    card_counts: set[int] = set()
    outcomes: set[str] = set()
    for deal_id in range(12):
        result, state, _ = orchestrator.run_episode(deal_id)
        shuffled = [
            int(card) for card in fisher_yates(
                [int(card) for card in game.spec.instances()], registry.deck(deal_id)
            )
        ]
        coup = rules.resolve_coup(game.spec, tuple(shuffled))
        assert state.zones["player"].cards == coup.player, deal_id
        assert state.zones["banker"].cards == coup.banker, deal_id
        assert dict(result.payoffs) == pytest.approx(
            {seat: rules.payoff(bets[seat], coup.outcome) for seat in range(2)}
        ), deal_id
        assert result.metadata["decisions"] == 2
        assert result.metadata["phases"] == ("bet", "deal", "settle")
        card_counts.add(coup.cards_used)
        outcomes.add(coup.outcome)
    assert card_counts <= {4, 5, 6}
    assert len(card_counts) >= 2, f"deals should exercise more than one coup length: {card_counts}"
    assert len(outcomes) >= 2, f"deals should exercise more than one outcome: {outcomes}"


def test_the_settlement_modality_is_the_declared_one() -> None:
    assert baccarat_hooks.MODALITY_DIMS == (6,)
    assert baccarat_hooks.MODEL_OBSERVATION_SPACE == 6
    assert baccarat_hooks.MODEL_ACTION_LABELS == ("banker", "player", "tie")
    ongoing = baccarat_hooks.SETTLEMENT_ONGOING
    assert baccarat_hooks.settlement_index("banker", None) == ongoing
    assert baccarat_hooks.settlement_index("tie", "tie") == baccarat_hooks.SETTLEMENT_TIE_PAYS
    assert baccarat_hooks.settlement_index("banker", "tie") == baccarat_hooks.SETTLEMENT_PUSH
    assert (
        baccarat_hooks.settlement_index("banker", "banker")
        == baccarat_hooks.SETTLEMENT_BANKER_PAYS
    )
    assert (
        baccarat_hooks.settlement_index("player", "player")
        == baccarat_hooks.SETTLEMENT_PLAYER_PAYS
    )
    assert baccarat_hooks.settlement_index("banker", "player") == baccarat_hooks.SETTLEMENT_LOSE
    assert baccarat_hooks.model_observation_indices(3) == [3]
    with pytest.raises(ValueError, match="bet must be one of"):
        baccarat_hooks.settlement_index("banco", "banker")
    with pytest.raises(ValueError, match="result must be one of"):
        baccarat_hooks.settlement_index("banker", "banco")
    with pytest.raises(ValueError, match=r"outside \[0, 6\)"):
        baccarat_hooks.model_observation_index(6)


def test_a_seat_observes_ongoing_then_the_settlement_of_its_own_bet() -> None:
    """Player 2,4 = 6 and banker 3,3 = 6: a four-card tie."""
    cards = (card("2", "c"), card("3", "d"), card("4", "h"), card("3", "s"))
    hooks, state = _play_engine(cards, ("tie", "banker"))
    assert hooks.observation(state, 0).private["model_observation_indices"] == [5]
    assert hooks.observation(state, 1).private["model_observation_indices"] == [2]
    assert hooks.observation(state, 0).private["payout"] == pytest.approx(8.0)
    assert hooks.observation(state, 1).private["payout"] == 0.0

    # The bet decision sees the coup unresolved, whatever bet is later placed.
    betting = load_game("baccarat").hooks.observation(_engine_state(cards), 0)
    assert betting.private["model_observation_indices"] == [0]
    assert betting.private["bet"] is None
    assert betting.visible["outcome"] is None
    assert betting.visible["player_total"] is None
    assert betting.visible["actor"] == 0
    assert betting.visible["actions"] == ["banker", "player", "tie"]
    assert betting.visible["phase"] == "bet"
    # A seat that is not the actor has no table to decode against.
    waiting = load_game("baccarat").hooks.observation(_engine_state(cards), 1)
    assert waiting.visible["actor"] == 0
    assert waiting.visible["actions"] == []

    settled = hooks.observation(state, 0)
    assert settled.visible["cards"]["player"] == [
        {"rank": "2", "suit": "c"},
        {"rank": "4", "suit": "h"},
    ]
    assert settled.visible["cards"]["banker"] == [
        {"rank": "3", "suit": "d"},
        {"rank": "3", "suit": "s"},
    ]
    assert settled.visible["player_total"] == 6
    assert settled.visible["banker_total"] == 6
    assert settled.visible["natural"] is False
    assert settled.visible["outcome"] == rules.TIE
    assert settled.visible["settlement_index"] == 5
    assert settled.visible["resolved"] is True
    assert settled.visible["phase"] == "settle"
    assert settled.visible["actor"] is None
    assert settled.visible["actions"] == []


def test_the_action_map_translates_the_models_bet_axis_by_meaning() -> None:
    hooks: GameHooks = load_game("baccarat").hooks
    state = _engine_state(())
    legal = hooks.legal_actions(state, 0)
    assert legal.actions == ("banker", "player", "tie")
    assert [baccarat_hooks.action_map((index,)) for index in range(3)] == list(legal.actions)
    with pytest.raises(HookContractError, match="outside the model's declared control axis"):
        baccarat_hooks.action_map((3,))
    with pytest.raises(HookContractError, match="needs the policy's action indices"):
        baccarat_hooks.action_map(())

    # At settlement no seat has a decision, so there is no table to decode against.
    tie_cards = (card("2", "c"), card("3", "d"), card("4", "h"), card("3", "s"))
    settled_hooks, settled = _play_engine(tie_cards)
    settled_hooks.observation(settled, 0)
    with pytest.raises(HookContractError, match="no decision context"):
        baccarat_hooks.action_map((0,))


def test_bets_outside_the_table_and_seats_out_of_turn_are_refused() -> None:
    hooks: GameHooks = load_game("baccarat").hooks
    state = _engine_state(())
    rng = _chance_rng()
    with pytest.raises(HookContractError, match="not seat 1's"):
        hooks.legal_actions(state, 1)
    with pytest.raises(HookContractError, match="cannot bet"):
        hooks.apply(state, 1, "banker", rng)
    with pytest.raises(HookContractError, match="not one of"):
        hooks.apply(state, 0, "banco", rng)
    state, _ = hooks.apply(state, 0, "banker", rng)
    with pytest.raises(HookContractError, match="not seat 0's"):
        hooks.legal_actions(state, 0)
    with pytest.raises(HookContractError, match="not resolved yet"):
        hooks.payoffs(state)
    with pytest.raises(HookContractError, match="has seats"):
        hooks.observation(state, 2)
    state, _ = hooks.apply(state, 1, "tie", rng)
    assert hooks.actor(state) is None
    with pytest.raises(HookContractError, match="resolves by rule"):
        hooks.legal_actions(state, 2)


def test_hand_built_coups_settle_exactly_through_the_engine() -> None:
    """A natural, a five-card banker win, and a four-card tie, card by card."""
    game = load_game("baccarat")
    cases = (
        # deal order, bets, cards used, outcome, payoffs
        (
            (card("4", "c"), card("2", "d"), card("4", "h"), card("3", "s")),
            ("player", "tie"),
            4,
            rules.PLAYER,
            {0: 1.0, 1: -1.0},
        ),
        (
            (card("2", "c"), card("3", "d"), card("3", "h"), card("4", "s"), card("6", "c")),
            ("banker", "player"),
            5,
            rules.BANKER,
            {0: 0.95, 1: -1.0},
        ),
        (
            (card("2", "c"), card("3", "d"), card("4", "h"), card("3", "s")),
            ("tie", "banker"),
            4,
            rules.TIE,
            {0: 8.0, 1: 0.0},
        ),
    )
    for cards, bets, used, outcome, payoffs in cases:
        hooks, state = _play_engine(cards, bets)
        coup = rules.resolve_coup(game.spec, cards)
        assert coup.cards_used == used, (cards, coup)
        assert coup.outcome == outcome, (cards, coup)
        assert state.zones["player"].cards == coup.player, cards
        assert state.zones["banker"].cards == coup.banker, cards
        assert int(state.counters.get(baccarat_hooks.DEALT)) == used, cards
        assert dict(hooks.payoffs(state)) == pytest.approx(payoffs), cards
        assert hooks.phase(state) == "settle"

