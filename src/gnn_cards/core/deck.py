"""L1 deck algebra: typed attribute schemas, multiset composition, deck files.

A deck is data, not code. A ``DeckSpec`` describes distinct card types over
typed attributes and the number of physical copies of each type. Composition
operators build new decks without changing the source decks.

Handoff §5.1-§5.3.

Card-type ids are rank-major
----------------------------

``product(a, b, ...)`` enumerates the Cartesian product in row-major order over
the declared attribute sequence: the rightmost attribute varies fastest. For
``french52`` (``product(rank, suit)``)::

    id = rank_index * 4 + suit_index

where ``rank_index`` indexes ``[2, 3, 4, 5, 6, 7, 8, 9, T, J, Q, K, A]`` and
``suit_index`` indexes ``[c, d, h, s]`` (so ``2c = 0``, ``2d = 1``, ``As = 51``).
The declared domain order defines the ids; an ``order:`` key such as
``ace_high`` is a game-comparison hint and never reorders ids. For
``explicit(...)`` ids follow first-occurrence declaration order (Kuhn:
``J = 0, Q = 1, K = 2``), and repeated entries merge into one type with more
copies. ``union(D1, D2)`` keeps ``D1``'s ids and appends ``D2``'s in order;
``repeat(D, n)`` keeps the same distinct types and multiplies every type's
multiplicity by ``n``; ``filter`` keeps surviving types in their original
order, renumbered densely. Physical instance ids expand copy-major:
``instance_id = copy_index * n_types + type_id``. ``DeckSpec.type_of``,
``DeckSpec.type_attributes``, and ``DeckSpec.card_attributes`` move between
physical instance ids, card-type ids, and symbolic attribute values, and
``DeckSpec.attribute_index`` is their inverse, so no caller re-derives the
convention. The full rationale and examples are in ``docs/architecture.md``.

Deck files
----------

``load_deck`` resolves a built-in name or an expression such as
``repeat(french52,6)``. A deck YAML declares ``attributes`` (the domain order
defines the integer codes), a ``composition`` call, and an optional
``multiplicity``. Supported composition forms are ``product(attr, ...)``,
``explicit(label, ...)``, ``filter(deck, predicate)``, ``union(deck, deck)``
when both sides share one attribute schema, and ``repeat(deck, n)``. A call
nested in a deck file resolves against that file's declared attributes, so
``filter(product(rank, suit), ...)`` reads directly as a deck composition and
the outermost attributes stay in the declared order. ``multiplicity`` is an
int, a vector with one entry per surviving card type, or a list using ``VxC``
runs: ``2x12`` is the value 2 repeated twelve times.

Filter predicates accept ``attr in lo..hi``, ``attr in {a, b, c}``,
``attr = value``, and ``attr != value``, combined with ``and``, ``or``, and
parentheses; ``and`` binds tighter than ``or``. ``joker54``, ``tarot78``, and
``uno108`` are built this way: each declares the full product of its attribute
domains and filters it down to the physical deck, so their ids stay dense and
file-defined, and ``joker54``'s first 52 ids are the ``french52`` ids.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

_SECTION_KEYS = frozenset({"deck", "attributes", "composition", "multiplicity", "base"})
_RUN_LENGTH_RE = re.compile(r"(\d+)x(\d+)")
_PREDICATE_WORD_RE = re.compile(r"[A-Za-z_0-9][A-Za-z_0-9_]*|-\d+")


class DeckLoadError(ValueError):
    """Raised when a deck file, name, or composition expression cannot be resolved."""


@dataclass(frozen=True, slots=True)
class DeckSpec:
    """A typed multiset of card types.

    Attributes:
        name: Human-readable deck name, e.g. ``french52``.
        attributes: Attribute name to ordered domain. Domain order defines the
            integer attribute codes in ``cards``.
        cards: ``(N, n_attr)`` integer attribute codes for the N distinct card
            types. Stored read-only.
        multiplicity: ``(N,)`` copies per distinct card type. Stored read-only.
    """

    name: str
    attributes: Mapping[str, tuple[Any, ...]]
    cards: npt.NDArray[np.int8]
    multiplicity: npt.NDArray[np.int64]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("deck name must not be empty")
        attributes = dict(self.attributes)
        if not attributes:
            raise ValueError("deck must declare at least one attribute")
        for attribute, domain in attributes.items():
            if not attribute:
                raise ValueError("attribute name must not be empty")
            if not domain:
                raise ValueError(f"attribute {attribute!r} has an empty domain")
            if len(set(domain)) != len(domain):
                raise ValueError(f"attribute {attribute!r} domain has duplicate values")
        cards = np.array(self.cards, dtype=np.int8, copy=True)
        multiplicity = np.array(self.multiplicity, dtype=np.int64, copy=True)
        if cards.ndim != 2:
            raise ValueError("cards must be a 2-D array")
        if cards.shape[1] != len(attributes):
            raise ValueError("cards columns must match the number of attributes")
        if multiplicity.shape != (cards.shape[0],):
            raise ValueError("multiplicity must have one entry per card type")
        if np.any(multiplicity < 0):
            raise ValueError("multiplicity must be non-negative")
        for column, (attribute, domain) in enumerate(attributes.items()):
            codes = cards[:, column]
            if codes.size and (codes.min() < 0 or codes.max() >= len(domain)):
                raise ValueError(f"attribute {attribute!r} has codes outside its domain")
        if cards.shape[0] > 1 and np.unique(cards, axis=0).shape[0] != cards.shape[0]:
            raise ValueError("card types must be distinct")
        cards.setflags(write=False)
        multiplicity.setflags(write=False)
        object.__setattr__(self, "attributes", attributes)
        object.__setattr__(self, "cards", cards)
        object.__setattr__(self, "multiplicity", multiplicity)

    @property
    def n_types(self) -> int:
        """Number of distinct card types ``N``."""
        return int(self.cards.shape[0])

    @property
    def n_instances(self) -> int:
        """Total number of physical cards ``M`` (sum of the multiplicity vector)."""
        return int(self.multiplicity.sum())

    @property
    def max_copies(self) -> int:
        """Largest copy count of any card type (0 for a deck with no types)."""
        return int(self.multiplicity.max()) if self.multiplicity.size else 0

    @property
    def n_instance_ids(self) -> int:
        """Width of the copy-major instance space: ``n_types * max_copies``.

        Instance ids are sparse when multiplicities differ (``uno108`` uses ids up
        to 215 for 108 cards), so this is not ``n_instances``; :meth:`is_instance`
        decides whether an id names a real card.
        """
        return int(self.n_types) * self.max_copies

    def is_instance(self, instance_id: int) -> bool:
        """Return whether ``instance_id`` names a physical card of this deck.

        The copy-major id ``copy_index * n_types + type_id`` exists exactly when
        ``copy_index < multiplicity[type_id]``, so ids are sparse for decks whose
        multiplicities differ. Non-int ids (including ``bool``) are never cards.
        """
        if isinstance(instance_id, bool) or not isinstance(instance_id, int):
            return False
        if not 0 <= instance_id < self.n_instance_ids:
            return False
        return instance_id // self.n_types < int(self.multiplicity[instance_id % self.n_types])

    def type_of(self, instance_id: int) -> int:
        """Return the card-type id of a physical instance (copy-major expansion).

        Inverse of the expansion in ``instances()``: with ``N`` distinct types,
        ``type_of(i) = i % N`` for any id that names a card. Ids are sparse when
        multiplicities differ, so validity comes from :meth:`is_instance` rather
        than from ``n_instances``.

        Raises:
            ValueError: if ``instance_id`` does not name a card of this deck.
        """
        if isinstance(instance_id, bool) or not isinstance(instance_id, int):
            raise ValueError("instance id must be an int")
        if not self.is_instance(instance_id):
            raise ValueError(f"instance id {instance_id} is not a card of deck {self.name!r}")
        return instance_id % self.n_types

    def type_attributes(self, type_id: int) -> dict[str, Any]:
        """Return the declared attribute values of a card *type*.

        The inverse of the integer codes in ``cards``: for ``french52``,
        ``type_attributes(51) == {"rank": "A", "suit": "s"}``. Attributes are
        returned in the declared order.

        Raises:
            ValueError: if ``type_id`` is not an int in ``[0, n_types)``.
        """
        if isinstance(type_id, bool) or not isinstance(type_id, int):
            raise ValueError("card-type id must be an int")
        if not 0 <= type_id < self.n_types:
            raise ValueError(f"card-type id {type_id} is outside [0, {self.n_types})")
        return {
            attribute: self.attributes[attribute][int(code)]
            for attribute, code in zip(self.attributes, self.cards[type_id], strict=True)
        }

    def card_attributes(self, instance_id: int) -> dict[str, Any]:
        """Return the declared attribute values of a physical *instance*.

        Instance ids are copy-major, so a deck with repeated copies decodes
        through ``type_of``: for ``repeat(french52, 6)``, instance ``60`` is the
        same card as type ``8``, ``3c``. Use :meth:`type_attributes` when the
        argument is already a card-type id.

        Raises:
            ValueError: if ``instance_id`` does not name a card of this deck.
        """
        return self.type_attributes(self.type_of(instance_id))

    def attribute_index(self, attribute: str, value: Any) -> int:
        """Return the integer code of ``value`` in a declared attribute domain.

        The inverse of indexing ``attributes[attribute]`` with a code. Domain
        values are matched exactly first, then by string spelling, so the
        integer and string forms used by deck files (``2`` and ``"2"``) resolve
        to the same code.

        Raises:
            KeyError: if the deck has no such attribute or ``value`` is not in
                its domain.
        """
        try:
            domain = self.attributes[attribute]
        except KeyError as exc:
            raise KeyError(f"deck {self.name!r} has no attribute {attribute!r}") from exc
        for code, candidate in enumerate(domain):
            if candidate == value:
                return code
        spelling = str(value)
        for code, candidate in enumerate(domain):
            if str(candidate) == spelling:
                return code
        raise KeyError(f"{value!r} is not in the domain of attribute {attribute!r}")

    def instances(self) -> npt.NDArray[np.int64]:
        """Expand physical copies: ``(M,)`` instance ids, copy-major.

        ``instance_id = copy_index * n_types + type_id``; copies are ordered by
        copy index and then by type id. Ids are sparse when multiplicities are
        unequal, so the largest id can exceed ``n_instances`` (``uno108``: ids up
        to 215 for 108 cards); :meth:`is_instance` decides what names a card.
        """
        copies = int(self.multiplicity.max()) if self.multiplicity.size else 0
        instances: list[int] = []
        for copy_index in range(copies):
            for type_id, count in enumerate(self.multiplicity):
                if int(count) > copy_index:
                    instances.append(copy_index * self.n_types + type_id)
        return np.array(instances, dtype=np.int64)

    def card_labels(self) -> tuple[str, ...]:
        """Return one human-readable label per distinct card type."""
        names = tuple(self.attributes)
        labels = []
        for row in self.cards:
            labels.append(
                "".join(
                    str(self.attributes[name][int(code)])
                    for name, code in zip(names, row, strict=True)
                )
            )
        return tuple(labels)

    def type_counts(self) -> npt.NDArray[np.int64]:
        """Return the multiplicity vector as a fresh array."""
        return self.multiplicity.copy()

    def view(self, attribute: str, mapping: Mapping[Any, Any]) -> npt.NDArray[Any]:
        """Map one attribute's codes to game values without changing the deck."""
        try:
            domain = self.attributes[attribute]
        except KeyError as exc:
            raise KeyError(f"deck {self.name!r} has no attribute {attribute!r}") from exc
        column = tuple(self.attributes).index(attribute)
        values = []
        for code in self.cards[:, column]:
            value = domain[int(code)]
            try:
                values.append(mapping[value])
            except KeyError as exc:
                raise KeyError(f"view mapping is missing {value!r}") from exc
        return np.array(values)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def product(*decks: DeckSpec) -> DeckSpec:
    """Cartesian product of decks, row-major over the argument order.

    The rightmost deck varies fastest. Attributes are merged in first-appearance
    order; a repeated attribute must carry the same domain. Each combination's
    multiplicity is the product of the source multiplicities.
    """
    _require(bool(decks), "product needs at least one deck")
    attributes: dict[str, tuple[Any, ...]] = {}
    for deck in decks:
        for attribute, domain in deck.attributes.items():
            if attribute in attributes:
                _require(
                    attributes[attribute] == tuple(domain),
                    f"product: attribute {attribute!r} has conflicting domains",
                )
            else:
                attributes[attribute] = tuple(domain)
    combinations = list(itertools.product(*(range(deck.n_types) for deck in decks)))
    rows = [
        [
            int(code)
            for deck, type_id in zip(decks, combination, strict=True)
            for code in deck.cards[type_id]
        ]
        for combination in combinations
    ]
    cards = np.array(rows, dtype=np.int8).reshape(len(rows), len(attributes))
    multiplicity = np.array(
        [
            int(
                np.prod(
                    [
                        deck.multiplicity[type_id]
                        for deck, type_id in zip(decks, combination, strict=True)
                    ]
                )
            )
            for combination in combinations
        ],
        dtype=np.int64,
    )
    return DeckSpec(
        name="*".join(deck.name for deck in decks),
        attributes=attributes,
        cards=cards,
        multiplicity=multiplicity,
    )


def union(left: DeckSpec, right: DeckSpec) -> DeckSpec:
    """Add the cards of two decks with identical attribute schemas.

    Duplicate card types merge and their multiplicities add; the first-seen
    order is kept.
    """
    _require(
        left.attributes == right.attributes,
        "union requires identical attribute schemas (names, order, and domains)",
    )
    merged: dict[tuple[int, ...], int] = {}
    order: list[tuple[int, ...]] = []
    for deck in (left, right):
        for row, count in zip(deck.cards, deck.multiplicity, strict=True):
            card_key = tuple(int(code) for code in row)
            if card_key not in merged:
                merged[card_key] = 0
                order.append(card_key)
            merged[card_key] += int(count)
    cards = np.array([list(card_key) for card_key in order], dtype=np.int8).reshape(
        len(order), len(left.attributes)
    )
    multiplicity = np.array([merged[card_key] for card_key in order], dtype=np.int64)
    return DeckSpec(
        name=f"{left.name}+{right.name}",
        attributes=left.attributes,
        cards=cards,
        multiplicity=multiplicity,
    )


def filter_deck(deck: DeckSpec, predicate: Callable[[Mapping[str, Any]], bool]) -> DeckSpec:
    """Keep only card types whose attribute values satisfy ``predicate``."""
    names = tuple(deck.attributes)
    keep: list[int] = []
    for index, row in enumerate(deck.cards):
        values = {
            name: deck.attributes[name][int(code)]
            for name, code in zip(names, row, strict=True)
        }
        if predicate(values):
            keep.append(index)
    cards = np.array([deck.cards[index] for index in keep], dtype=np.int8).reshape(
        len(keep), len(names)
    )
    multiplicity = np.array([deck.multiplicity[index] for index in keep], dtype=np.int64)
    return DeckSpec(
        name=f"{deck.name}[filtered]",
        attributes=deck.attributes,
        cards=cards,
        multiplicity=multiplicity,
    )


def repeat(deck: DeckSpec, n: int) -> DeckSpec:
    """Repeat a deck ``n`` times: same distinct types, ``n`` times the copies."""
    _require(
        isinstance(n, int) and not isinstance(n, bool) and n >= 1,
        "n must be a positive int",
    )
    return DeckSpec(
        name=f"repeat({deck.name},{n})",
        attributes=deck.attributes,
        cards=deck.cards,
        multiplicity=deck.multiplicity * n,
    )


def explicit(
    cards: Sequence[Mapping[str, Any]],
    name: str,
    multiplicity: Sequence[int] | int = 1,
) -> DeckSpec:
    """Build a deck from an explicit list of card attribute mappings.

    Attribute order is first-appearance order across the mappings; each
    attribute's domain is the first-appearance order of its values. Repeated
    mappings merge into one card type with the summed copy count. ``multiplicity``
    is a per-type base count (int, or one entry per merged type) multiplied by
    each type's repeat count.
    """
    _require(bool(cards), "explicit needs at least one card")
    attribute_order: list[str] = []
    for card in cards:
        for attribute in card:
            if attribute not in attribute_order:
                attribute_order.append(attribute)
    domains: dict[str, list[Any]] = {attribute: [] for attribute in attribute_order}
    for card in cards:
        for attribute in attribute_order:
            if attribute not in card:
                raise ValueError(f"card {card!r} is missing attribute {attribute!r}")
            value = card[attribute]
            if value not in domains[attribute]:
                domains[attribute].append(value)
    merged: dict[tuple[int, ...], int] = {}
    order: list[tuple[int, ...]] = []
    for card in cards:
        card_key = tuple(
            domains[attribute].index(card[attribute]) for attribute in attribute_order
        )
        if card_key not in merged:
            merged[card_key] = 0
            order.append(card_key)
        merged[card_key] += 1
    if isinstance(multiplicity, bool) or not isinstance(multiplicity, (int, Sequence)):
        raise ValueError("multiplicity must be an int or a sequence of ints")
    if isinstance(multiplicity, int):
        base = [multiplicity] * len(order)
    else:
        base = [int(value) for value in multiplicity]
        _require(
            len(base) == len(order),
            f"multiplicity has {len(base)} entries for {len(order)} distinct card types",
        )
    if any(value < 0 for value in base):
        raise ValueError("multiplicity must be non-negative")
    matrix = np.array([list(card_key) for card_key in order], dtype=np.int8).reshape(
        len(order), len(attribute_order)
    )
    counts = np.array(
        [merged[card_key] * base[index] for index, card_key in enumerate(order)],
        dtype=np.int64,
    )
    return DeckSpec(
        name=name,
        attributes={attribute: tuple(domains[attribute]) for attribute in attribute_order},
        cards=matrix,
        multiplicity=counts,
    )


def _deck_directory(decks_dir: str | Path | None) -> Path:
    if decks_dir is None:
        from gnn_cards.decks import DECK_DIR

        return DECK_DIR
    return Path(decks_dir)


def load_deck(name_or_expression: str, decks_dir: str | Path | None = None) -> DeckSpec:
    """Load a built-in deck name or composition expression such as ``repeat(french52,6)``."""
    text = name_or_expression.strip()
    if not text:
        raise DeckLoadError("deck name or expression must not be empty")
    return _resolve_expression(text, _deck_directory(decks_dir))


@dataclass(frozen=True, slots=True)
class DeckRecipe:
    """Composition and named parent recipes without expanding card instances."""

    composition: str
    operation: str
    parents: tuple[str, ...]
    source: Path | None


def describe_deck_recipe(
    name_or_expression: str, decks_dir: str | Path | None = None
) -> DeckRecipe:
    """Describe the composition of a named deck or an inline recipe.

    Parents include declared ``base`` lineage and names referenced inside the
    expression. Local attribute names, predicates, and card labels are excluded.
    """
    composition = name_or_expression.strip()
    if not composition:
        raise DeckLoadError("deck name or expression must not be empty")
    source = None
    base = None
    if _split_call(composition) is None:
        source = _deck_directory(decks_dir) / f"{composition}.yaml"
        if not source.is_file():
            raise DeckLoadError(f"unknown deck {composition!r}: no file {source}")
        document, composition = _read_deck_document(source)
        base = document.get("base")
        if base is not None and (not isinstance(base, str) or not base.strip()):
            raise DeckLoadError(f"{source.name}: 'base' must name a deck")
    call = _split_call(composition)
    parents = _named_recipe_inputs(composition)
    if base is not None:
        parents = (base.strip(), *parents)
    return DeckRecipe(
        composition=composition,
        operation=call[0] if call is not None else "alias",
        parents=tuple(dict.fromkeys(parents)),
        source=source,
    )


def _named_recipe_inputs(expression: str) -> tuple[str, ...]:
    call = _split_call(expression)
    if call is None:
        return (expression,)
    operation, arguments = call
    if operation in {"repeat", "filter"}:
        arguments = arguments[:1]
    elif operation != "union":
        return ()
    return tuple(parent for argument in arguments for parent in _named_recipe_inputs(argument))


def _resolve_expression(
    text: str, directory: Path, attributes: Mapping[str, tuple[Any, ...]] | None = None
) -> DeckSpec:
    """Resolve a deck name or a composition call.

    ``attributes`` is the enclosing deck file's declared attribute block. When it
    is given, nested calls such as ``product(rank, suit)`` resolve against those
    domains, so a deck file can compose inline.
    """
    call = _split_call(text)
    if call is None:
        path = directory / f"{text}.yaml"
        if not path.is_file():
            raise DeckLoadError(f"unknown deck {text!r}: no file {path}")
        return _read_deck_file(path, directory)
    head, args = call
    if head == "repeat":
        _require(len(args) == 2, "repeat needs two arguments")
        return repeat(
            _resolve_expression(args[0], directory, attributes),
            _as_int(args[1], "repeat count"),
        )
    if head == "filter":
        _require(len(args) == 2, "filter needs two arguments")
        base = _resolve_expression(args[0], directory, attributes)
        return filter_deck(base, _attribute_predicate(args[1], base.attributes))
    if head == "union":
        _require(len(args) == 2, "union needs two arguments")
        return union(
            _resolve_expression(args[0], directory, attributes),
            _resolve_expression(args[1], directory, attributes),
        )
    if head == "product":
        if attributes is None:
            raise DeckLoadError(
                "product(...) is only supported inside a deck file that declares its attributes"
            )
        return _product_of_attributes(args, attributes)
    if head == "explicit":
        label = f"explicit({','.join(args)})"
        if attributes is not None:
            return _explicit_from_file(label, attributes, args)
        return explicit([{"card": label} for label in args], name=label)
    raise DeckLoadError(f"unsupported deck expression {text!r}")


def _product_of_attributes(
    attribute_names: Sequence[str], attributes: Mapping[str, tuple[Any, ...]]
) -> DeckSpec:
    """Build ``product(attr, ...)`` from a deck file's declared domains."""
    singles = []
    for attribute in attribute_names:
        if attribute not in attributes:
            raise DeckLoadError(f"composition references unknown attribute {attribute!r}")
        if attribute_names.count(attribute) > 1:
            raise DeckLoadError(f"product lists attribute {attribute!r} more than once")
        domain = attributes[attribute]
        singles.append(
            DeckSpec(
                name=attribute,
                attributes={attribute: domain},
                cards=np.array([[index] for index in range(len(domain))], dtype=np.int8),
                multiplicity=np.ones(len(domain), dtype=np.int64),
            )
        )
    return product(*singles)


def _read_deck_document(path: Path) -> tuple[dict[str, Any], str]:
    document = _parse_simple_yaml(path.read_text(encoding="utf-8"))
    unknown = sorted(set(document) - _SECTION_KEYS)
    if unknown:
        raise DeckLoadError(f"{path.name}: unknown keys {unknown}")
    composition = document.get("composition")
    if not isinstance(composition, str) or not composition.strip():
        raise DeckLoadError(f"{path.name}: a 'composition' line is required")
    return document, composition


def _read_deck_file(path: Path, directory: Path) -> DeckSpec:
    document, composition = _read_deck_document(path)
    name = str(document.get("deck", path.stem))
    attributes = _declared_attributes(path, document.get("attributes") or {})
    head = composition.split("(", 1)[0].strip()
    if head in {"product", "explicit"} and not attributes:
        raise DeckLoadError(
            f"{path.name}: composition {composition!r} needs an 'attributes' block"
        )
    try:
        deck = _resolve_expression(composition, directory, attributes or None)
        deck = _apply_multiplicity(deck, document.get("multiplicity", 1))
    except DeckLoadError:
        raise
    except ValueError as exc:
        raise DeckLoadError(
            f"{path.name}: composition {composition!r} is invalid: {exc}"
        ) from exc
    if attributes and tuple(deck.attributes) != tuple(attributes):
        raise DeckLoadError(
            f"{path.name}: declared attributes {list(attributes)} do not match the "
            f"composition's {list(deck.attributes)}; the declared order defines the ids"
        )
    return DeckSpec(
        name=name,
        attributes=deck.attributes,
        cards=deck.cards,
        multiplicity=deck.multiplicity,
    )


def _declared_attributes(path: Path, attributes_raw: Any) -> dict[str, tuple[Any, ...]]:
    """Read a deck file's ``attributes`` block: name to ordered domain."""
    if not isinstance(attributes_raw, Mapping):
        raise DeckLoadError(f"{path.name}: 'attributes' must be a mapping")
    attributes: dict[str, tuple[Any, ...]] = {}
    for attribute, spec in attributes_raw.items():
        if not isinstance(spec, Mapping) or "domain" not in spec:
            raise DeckLoadError(f"{path.name}: attribute {attribute!r} needs a domain")
        domain = spec["domain"]
        if not isinstance(domain, list) or not domain:
            raise DeckLoadError(f"{path.name}: attribute {attribute!r} domain must be a list")
        attributes[str(attribute)] = tuple(domain)
    return attributes


def _explicit_from_file(
    name: str, attributes: Mapping[str, tuple[Any, ...]], labels: Sequence[str]
) -> DeckSpec:
    if len(attributes) != 1:
        raise DeckLoadError(
            f"{name}: explicit(...) needs exactly one declared attribute, "
            f"got {list(attributes)}"
        )
    attribute, domain = next(iter(attributes.items()))
    merged: dict[int, int] = {}
    order: list[int] = []
    for label in labels:
        value = _match_label(label, domain)
        code = domain.index(value)
        if code not in merged:
            merged[code] = 0
            order.append(code)
        merged[code] += 1
    cards = np.array([[code] for code in order], dtype=np.int8)
    multiplicity = np.array([merged[code] for code in order], dtype=np.int64)
    return DeckSpec(
        name=name,
        attributes={attribute: domain},
        cards=cards,
        multiplicity=multiplicity,
    )


def _apply_multiplicity(deck: DeckSpec, value: Any) -> DeckSpec:
    if value is None:
        return deck
    if isinstance(value, bool):
        raise DeckLoadError("multiplicity must be an int or a list of ints")
    if isinstance(value, int):
        if value < 0:
            raise DeckLoadError("multiplicity must be non-negative")
        multiplicity = deck.multiplicity * value
    elif isinstance(value, list):
        vector = np.array(_multiplicity_entries(value), dtype=np.int64)
        if vector.shape != deck.multiplicity.shape:
            raise DeckLoadError(
                f"multiplicity vector has {vector.shape[0]} entries "
                f"for {deck.n_types} distinct card types"
            )
        multiplicity = deck.multiplicity * vector
    else:
        raise DeckLoadError("multiplicity must be an int or a list of ints")
    return DeckSpec(
        name=deck.name,
        attributes=deck.attributes,
        cards=deck.cards,
        multiplicity=multiplicity,
    )


def _multiplicity_entries(value: Sequence[Any]) -> list[int]:
    """Expand a multiplicity list: ints, plus ``VxC`` runs read as V repeated C times."""
    entries: list[int] = []
    for entry in value:
        if isinstance(entry, str):
            match = _RUN_LENGTH_RE.fullmatch(entry.strip())
            if match is None:
                raise DeckLoadError(
                    f"multiplicity entry {entry!r} is neither an int nor a "
                    f"'value x count' run such as 2x12"
                )
            repeated, count = int(match.group(1)), int(match.group(2))
            if count < 1:
                raise DeckLoadError(f"multiplicity run {entry!r} must repeat at least once")
            entries.extend([repeated] * count)
        else:
            entries.append(_as_int(entry, "multiplicity"))
    return entries


def _match_label(label: Any, domain: tuple[Any, ...]) -> Any:
    for candidate in domain:
        if candidate == label or str(candidate) == str(label):
            return candidate
    raise DeckLoadError(f"label {label!r} is not in the domain {list(domain)}")


def _attribute_predicate(
    text: str, attributes: Mapping[str, tuple[Any, ...]]
) -> Callable[[Mapping[str, Any]], bool]:
    """Parse a boolean filter predicate over a deck's attribute values.

    Grammar (``and`` binds tighter than ``or``)::

        predicate := term ( 'or' term )*
        term      := atom ( 'and' atom )*
        atom      := '(' predicate ')' | condition
        condition := attr 'in' lo '..' hi
                   | attr 'in' '{' value (',' value)* '}'
                   | attr '=' value
                   | attr '!=' value
    """
    return _PredicateParser(text, attributes).parse()


class _PredicateParser:
    """Recursive-descent reader for filter predicates; yields a value predicate."""

    _RESERVED = frozenset({"(", ")", "{", "}", ",", "..", "=", "!=", "and", "or"})

    def __init__(self, text: str, attributes: Mapping[str, tuple[Any, ...]]) -> None:
        self.text = text
        self.attributes = attributes
        self.tokens = _predicate_tokens(text)
        self.index = 0

    def parse(self) -> Callable[[Mapping[str, Any]], bool]:
        if not self.tokens:
            raise DeckLoadError("filter predicate must not be empty")
        predicate = self._or_expression()
        if self.index != len(self.tokens):
            raise DeckLoadError(
                f"unsupported filter predicate {self.text!r}: unexpected token "
                f"{self.tokens[self.index]!r}"
            )
        return predicate

    def _or_expression(self) -> Callable[[Mapping[str, Any]], bool]:
        terms = [self._and_expression()]
        while self._accept("or"):
            terms.append(self._and_expression())
        if len(terms) == 1:
            return terms[0]
        return lambda values: any(term(values) for term in terms)

    def _and_expression(self) -> Callable[[Mapping[str, Any]], bool]:
        terms = [self._atom()]
        while self._accept("and"):
            terms.append(self._atom())
        if len(terms) == 1:
            return terms[0]
        return lambda values: all(term(values) for term in terms)

    def _atom(self) -> Callable[[Mapping[str, Any]], bool]:
        if self._accept("("):
            predicate = self._or_expression()
            self._expect(")")
            return predicate
        return self._condition()

    def _condition(self) -> Callable[[Mapping[str, Any]], bool]:
        attribute = self._word("an attribute name")
        if attribute not in self.attributes:
            raise DeckLoadError(
                f"filter predicate {self.text!r} references unknown attribute {attribute!r}"
            )
        domain = self.attributes[attribute]
        if self._accept("in"):
            return self._membership(attribute, domain)
        for operator in ("=", "!="):
            if self._accept(operator):
                code = self._code(domain, self._word("a value"))
                if operator == "=":
                    return lambda values: domain.index(values[attribute]) == code
                return lambda values: domain.index(values[attribute]) != code
        raise DeckLoadError(
            f"filter predicate {self.text!r}: expected 'in', '=' or '!=' after "
            f"attribute {attribute!r}"
        )

    def _membership(
        self, attribute: str, domain: tuple[Any, ...]
    ) -> Callable[[Mapping[str, Any]], bool]:
        if self._accept("{"):
            codes = set()
            while True:
                codes.add(self._code(domain, self._word("a value")))
                if not self._accept(","):
                    break
            self._expect("}")
            allowed = frozenset(codes)
            return lambda values: domain.index(values[attribute]) in allowed
        low = self._code(domain, self._word("a value"))
        self._expect("..")
        high = self._code(domain, self._word("a value"))
        if low > high:
            low, high = high, low
        return lambda values: low <= domain.index(values[attribute]) <= high

    def _code(self, domain: tuple[Any, ...], label: str) -> int:
        return domain.index(_match_label(label, domain))

    def _accept(self, token: str) -> bool:
        if self.index < len(self.tokens) and self.tokens[self.index] == token:
            self.index += 1
            return True
        return False

    def _expect(self, token: str) -> None:
        if not self._accept(token):
            raise DeckLoadError(f"filter predicate {self.text!r}: expected {token!r}")

    def _word(self, what: str) -> str:
        if self.index >= len(self.tokens):
            raise DeckLoadError(f"filter predicate {self.text!r}: expected {what}")
        token = self.tokens[self.index]
        if token in self._RESERVED:
            raise DeckLoadError(
                f"filter predicate {self.text!r}: expected {what}, found {token!r}"
            )
        self.index += 1
        return token


def _predicate_tokens(text: str) -> list[str]:
    """Split a filter predicate into punctuation and word tokens."""
    tokens: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
        elif char in "(){},=":
            tokens.append(char)
            index += 1
        elif text.startswith("!=", index):
            tokens.append("!=")
            index += 2
        elif text.startswith("..", index):
            tokens.append("..")
            index += 2
        else:
            match = _PREDICATE_WORD_RE.match(text, index)
            if match is None:
                raise DeckLoadError(f"filter predicate {text!r}: unexpected character {char!r}")
            tokens.append(match.group())
            index = match.end()
    return tokens


def _as_int(text: Any, what: str) -> int:
    if isinstance(text, bool):
        raise DeckLoadError(f"{what} must be an int")
    if isinstance(text, int):
        return text
    try:
        return int(str(text).strip())
    except ValueError as exc:
        raise DeckLoadError(f"{what} must be an int, got {text!r}") from exc


def _split_call(text: str) -> tuple[str, list[str]] | None:
    if "(" not in text:
        return None
    head, _, tail = text.partition("(")
    if not tail.endswith(")"):
        raise DeckLoadError(f"malformed expression {text!r}: missing closing ')'")
    return head.strip(), _split_top_level(tail[:-1])


def _split_top_level(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for char in text:
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if current:
        parts.append("".join(current).strip())
    return [part for part in parts if part]


# --- Minimal YAML subset reader for the committed deck files -----------------


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Read the block/flow subset used by ``decks/*.yaml``."""
    document: dict[str, Any] = {}
    current: dict[str, Any] | None = None
    for indent, line in _logical_lines(text):
        key, separator, value = line.partition(":")
        if not separator:
            raise DeckLoadError(f"cannot parse line {line!r}")
        key = key.strip()
        value = value.strip()
        if indent > 0:
            if current is None:
                raise DeckLoadError(f"unexpected indented line {line!r}")
            current[key] = _parse_flow(value) if value else None
        elif value:
            current = None
            document[key] = _parse_flow(value)
        else:
            current = {}
            document[key] = current
    return document


def _logical_lines(text: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    buffer = ""
    indent = 0
    depth = 0
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not buffer:
            indent = len(raw) - len(raw.lstrip())
        buffer = f"{buffer} {stripped}" if buffer else stripped
        depth += _flow_delta(stripped)
        if depth <= 0:
            lines.append((indent, buffer))
            buffer = ""
            depth = 0
    if buffer:
        lines.append((indent, buffer))
    return lines


def _flow_delta(text: str) -> int:
    depth = 0
    quote = ""
    for char in text:
        if quote:
            if char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif char in "[{(":
            depth += 1
        elif char in "]})":
            depth -= 1
    return depth


def _parse_flow(text: str) -> Any:
    stripped = text.strip()
    if stripped[:1] in ("[", "{"):
        parser = _FlowParser(stripped)
        value = parser.value()
        parser.skip_spaces()
        if parser.index != len(parser.text):
            raise DeckLoadError(f"trailing characters in flow value {text!r}")
        return value
    return _scalar(stripped)


class _FlowParser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.index = 0

    def skip_spaces(self) -> None:
        while self.index < len(self.text) and self.text[self.index] in " \t":
            self.index += 1

    def value(self) -> Any:
        self.skip_spaces()
        if self.index >= len(self.text):
            return None
        char = self.text[self.index]
        if char == "[":
            return self.sequence()
        if char == "{":
            return self.mapping()
        return _scalar(self.scalar_token())

    def sequence(self) -> list[Any]:
        self.index += 1
        items: list[Any] = []
        while True:
            self.skip_spaces()
            if self._peek() == "]":
                self.index += 1
                return items
            items.append(self.value())
            self.skip_spaces()
            if self._peek() == ",":
                self.index += 1
                continue
            if self._peek() == "]":
                self.index += 1
                return items
            raise DeckLoadError(f"expected ',' or ']' in {self.text!r}")

    def mapping(self) -> dict[str, Any]:
        self.index += 1
        result: dict[str, Any] = {}
        while True:
            self.skip_spaces()
            if self._peek() == "}":
                self.index += 1
                return result
            start = self.index
            while self.index < len(self.text) and self.text[self.index] not in ":":
                self.index += 1
            key = self.text[start:self.index].strip()
            if self._peek() != ":":
                raise DeckLoadError(f"expected ':' in {self.text!r}")
            self.index += 1
            result[key] = self.value()
            self.skip_spaces()
            if self._peek() == ",":
                self.index += 1
                continue
            if self._peek() == "}":
                self.index += 1
                return result
            raise DeckLoadError(f"expected ',' or '}}' in {self.text!r}")

    def scalar_token(self) -> str:
        start = self.index
        quote = ""
        while self.index < len(self.text):
            char = self.text[self.index]
            if quote:
                if char == quote:
                    quote = ""
                self.index += 1
                continue
            if char in "'\"":
                quote = char
                self.index += 1
                continue
            if char in ",]}":
                break
            self.index += 1
        return self.text[start:self.index].strip()

    def _peek(self) -> str:
        return self.text[self.index] if self.index < len(self.text) else ""


def _scalar(token: str) -> Any:
    token = token.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "'\"":
        return token[1:-1]
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        return token
