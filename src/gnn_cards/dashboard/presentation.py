"""Format a seat's projection without serializing the engine state or log."""

from collections.abc import Mapping
from typing import Any

from gnn_cards.api import Observation


def faces(value: Any) -> list[dict[str, str]]:
    if isinstance(value, Mapping):
        value = (value,)
    if not isinstance(value, (list, tuple)):
        return []
    cards = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        rank = item.get("rank", item.get("value"))
        if type(rank) not in (str, int):
            continue
        card = {"rank": str(rank)}
        card.update({key: item[key] for key in ("suit", "color") if isinstance(item.get(key), str)})
        cards.append(card)
    return cards


def table_view(game: str, obs: Observation, payoff: float | None) -> dict[str, Any]:
    visible = obs.visible
    panels: list[dict[str, Any]] = []
    facts: list[dict[str, Any]] = []
    result = ""
    own = faces(obs.private.get("hand", obs.private.get("card")))

    def panel(title: str, cards: Any, *, hidden: int = 0, detail: str = "") -> None:
        panels.append({"title": title, "cards": faces(cards), "hidden": hidden, "detail": detail})

    def fact(label: str, value: Any, *, maximum: int | None = None) -> None:
        if value is not None:
            item: dict[str, Any] = {"label": label, "value": str(value)}
            if maximum is not None:
                item.update(reading=value, maximum=maximum)
            facts.append(item)

    def seats(*fields: tuple[str, str]) -> None:
        counts = visible["hand_counts"]
        entries = counts.items() if isinstance(counts, Mapping) else enumerate(counts)
        for seat, count in entries:
            detail = [f"{count} cards"]
            detail.extend(f"{visible[key][seat]} {label}" for key, label in fields)
            label = f"Seat {seat + 1}" + (" · You" if seat == obs.player else "")
            fact(label, " · ".join(detail))

    if game == "blackjack":
        own = []
        dealer = visible["dealer"]
        total = visible["dealer_total"]
        panel("Dealer", dealer, hidden=int(total is None and len(dealer) == 1),
              detail="" if total is None else f"Total {total}")
        hands = zip(visible["hands"], visible["hand_totals"], strict=True)
        for index, (cards, total) in enumerate(hands):
            active = " · Active" if payoff is None and index == visible["hand_index"] else ""
            panel(f"Your hand {index + 1}{active}", cards, detail=f"Total {total}")
        fact("Decks remaining", f"{visible['decks_remaining']:.1f}"
             if visible["decks_remaining"] is not None else None)
    elif game == "baccarat":
        for side in ("player", "banker"):
            total = visible[f"{side}_total"]
            panel(side.title(), visible["cards"][side],
                  detail="Awaiting deal" if total is None else f"Total {total}")
        fact("Your wager", visible["bet"])
        outcome = visible["outcome"]
        fact("Coup outcome", outcome.title() if isinstance(outcome, str) else outcome)
    elif game == "war":
        for seat, count in visible["pile_counts"].items():
            suffix = " · Your pile" if int(seat[1:]) == obs.player else " · Other pile"
            fact(f"Seat {int(seat[1:]) + 1}{suffix}", count, maximum=52)
        fact("Battles", visible["battles"])
        fact("Wars", visible["wars"])
        if payoff is not None:
            result = "Your pile won." if payoff > 0 else (
                "The other pile won." if payoff < 0 else "The deal ended in a tie."
            )
    elif game == "hearts":
        seats(("points", "points"), ("tricks_taken", "tricks"))
        fact("Trick", visible["trick_number"])
        fact("Pass direction", visible["pass_direction"])
        fact("Hearts", "Broken" if visible["hearts_broken"] else "Unbroken")
        if obs.private["passed"]:
            panel("Your selected pass", obs.private["passed"])
        panel("Current trick", visible["trick"],
              detail=" · ".join(f"Seat {seat + 1}" for seat in visible["trick_seats"]))
        winner = visible["last_trick_winner"]
        panel("Last trick", visible["last_trick"],
              detail="" if winner < 0 else f"Won by seat {winner + 1}")
        if payoff is not None:
            points = visible["points"]
            result = f"You scored {points[obs.player]} penalty points. Lowest score: {min(points)}."
    elif game == "hanabi":
        own = []
        for seat, cards in visible["partner_hands"].items():
            panel(f"Partner seat {int(seat) + 1}", cards)
        for index, clue in enumerate(obs.private["clues"]):
            colors = ", ".join(map(str, clue["colors"]))
            ranks = ", ".join(map(str, clue["ranks"]))
            detail = f"Colors {colors} · Ranks {ranks}"
            panel(f"Your card {index + 1}", [], hidden=1, detail=detail)
        panel("Discard pile", visible["discard"])
        for color, rank in visible["fireworks"].items():
            fact(f"{color.title()} firework", rank, maximum=5)
        fact("Fireworks score", visible["score"])
        for field in ("hints", "lives", "deck_count", "final_turns"):
            fact(field.replace("_", " ").title(), visible[field])
        if payoff is not None:
            result = f"The team scored {payoff:g} of 25."
    elif game == "uno":
        seats()
        panel("Discard pile", visible["discard_top"])
        fact("Active color", visible["active_color"])
        fact("Draw pile", visible["deck_count"])
        fact("Direction", "Forward" if visible["direction"] == 1 else "Reverse")
        if payoff is not None:
            winner = visible["winner"]
            result = ("You went out." if winner == obs.player else
                      "The round ended without a winner." if winner is None else
                      f"Seat {winner + 1} went out.")
    elif game == "klondike":
        panel("Waste", visible["waste"], detail=f"{visible['waste_count']} cards")
        for suit, pile in visible["foundations"].items():
            panel(f"Foundation {suit.upper()}", pile["top"], detail=f"{pile['count']} cards")
        for index, pile in enumerate(visible["tableau"], 1):
            down = pile["face_down_count"]
            panel(f"Tableau {index}", pile["face_up"], hidden=down,
                  detail=f"{down} face down" if down else "")
        fact("Stock", visible["stock_count"])
        fact("Redeals left", visible["redeals_remaining"])
        fact("Foundation cards", visible["foundation_count"], maximum=52)
        fact("Moves", visible["moves"], maximum=visible["move_limit"])
        if payoff is not None:
            result = {
                "won": "All 52 cards reached the foundations.",
                "stalled": "No legal move remains.",
                "move_limit": "The move limit ended the deal.",
            }[visible["status"]]

    labels = {str(key): label for key, label in visible.get("action_labels", {}).items()}
    return {
        "hand": own,
        "panels": panels,
        "facts": facts,
        "result_text": result,
        "action_labels": labels,
    }
