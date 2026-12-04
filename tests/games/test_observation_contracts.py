"""Every shipped game's published observation contract, asserted against its document.

This file exists because two games shipped a disagreement between what their
hooks module published and what their agent file declared, and neither was
visible until something tried to consume it: Leduc's published observation
indices did not match its declared four modalities, and blackjack published a
four-axis encoding over 3960 states against a document that declares three
modalities of ``(30, 10, 5)``. Both were found by the golden-record acceptance
checks and the renderer, not by a test. This is that test.

The sweep is deliberately loud about its own coverage. It asserts how many games
it examined and which bucket every registered game falls into, because a loop
over "every shipped game" that silently examines zero games is green, and a
green sweep of zero games is indistinguishable from a green sweep of all of
them. A game that has a declared document but no discoverable contract is a
failure, not a skip; so is a document or a contract that appears without being
listed here.

The contract itself is one published name: an AIF-bindable game's hooks module
exposes ``MODALITY_DIMS``, the declared modality sizes in order, and its
``observation_encoder`` returns exactly one index per modality. The document is
the authority for the sizes; this file is the tripwire that keeps the two from
drifting apart again.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

import pytest

from gnn_cards.api import Observation
from gnn_cards.engine.hooks import HookContractError
from gnn_cards.games import GAME_REGISTRY, load_game
from gnn_cards.gnn import GAME_TEMPLATES, load_document, structure_from_spec

ROOT = Path(__file__).resolve().parents[2]
KUHN_TEMPLATE = ROOT / "specs" / "kuhn_aif_p1.gnn.md"

# game -> its declared agent file. The hooks module must publish MODALITY_DIMS
# equal to the document's declared modality dims, in order.
CONTRACTS: dict[str, Path] = {
    "baccarat": GAME_TEMPLATES["baccarat"],
    "blackjack": GAME_TEMPLATES["blackjack"],
    "kuhn": KUHN_TEMPLATE,
    "leduc": GAME_TEMPLATES["leduc"],
}

# Declared agent files whose game has no hooks contract yet. Baccarat's entry
# moved into CONTRACTS when its hooks landed, which is the tripwire working: the
# gap assertion failed the moment those hooks became loadable. A file that
# reappears here is a gap that needs its own asserted reason, not a skip.
PENDING: dict[str, Path] = {}

# Playable games without shipped GNN agents. War has no decisions and has a
# separate observation check below. The other games expose engine moves only.
NON_MODELS: tuple[str, ...] = (
    "draw5",
    "hanabi",
    "hearts",
    "holdem",
    "klondike",
    "uno",
    "war",
)


def hooks_module(game: str) -> ModuleType:
    """Return the game's hooks module, which is where the AIF surface lives."""
    return importlib.import_module(f"{GAME_REGISTRY[game]}.hooks")


def test_every_registered_game_is_accounted_for() -> None:
    """The buckets partition the registry, so a new game cannot slip in unseen."""
    buckets = (set(CONTRACTS), set(PENDING), set(NON_MODELS))
    assert sum(len(bucket) for bucket in buckets) == len(GAME_REGISTRY), (
        "a registered game appears in more than one bucket, or a bucket repeats a name"
    )
    missing = sorted(set(GAME_REGISTRY) - set().union(*buckets))
    assert not missing, f"registered games with no bucket in this file: {missing}"


def test_the_sweep_covers_every_declared_document() -> None:
    """The count is asserted: a sweep that examines zero games is also green."""
    declared = set(GAME_TEMPLATES) | {"kuhn"}
    assert declared == set(CONTRACTS) | set(PENDING)
    assert len(CONTRACTS) == 4, "every game with a published contract is examined"
    assert len(PENDING) == 0, "every declared document now has a published contract"


@pytest.mark.parametrize("game", sorted(CONTRACTS))
def test_the_published_contract_matches_the_declared_document(game: str) -> None:
    """Modality count and every modality size agree between hooks and document."""
    document = CONTRACTS[game]
    declared = structure_from_spec(load_document(document))
    published = getattr(hooks_module(game), "MODALITY_DIMS", None)
    assert published is not None, (
        f"{game}: {document.name} declares {len(declared.modality_dims)} modalities "
        f"{tuple(declared.modality_dims)} and {game}/hooks.py publishes no MODALITY_DIMS"
    )
    assert len(published) == len(declared.modality_dims), (
        f"{game}: {document.name} declares {len(declared.modality_dims)} modalities "
        f"{tuple(declared.modality_dims)} and {game}/hooks.py publishes {len(published)} "
        f"{tuple(published)}"
    )
    for index, (name, expected, got) in enumerate(
        zip(declared.modality_names, declared.modality_dims, published, strict=True)
    ):
        assert got == expected, (
            f"{game}: {document.name} declares modality {index} ({name}) of size {expected} "
            f"and {game}/hooks.py publishes {got}"
        )


@pytest.mark.parametrize("game", sorted(CONTRACTS))
def test_the_encoder_publishes_one_index_per_modality(game: str) -> None:
    """The encoder reads the one published key and refuses a wrong count."""
    hooks = hooks_module(game)
    indices = [0] * len(hooks.MODALITY_DIMS)
    observation = Observation(player=0, visible={}, private={"model_observation_indices": indices})
    assert hooks.observation_encoder(observation, None) == indices
    too_many = Observation(
        player=0, visible={}, private={"model_observation_indices": [*indices, 0]}
    )
    with pytest.raises(HookContractError):
        hooks.observation_encoder(too_many, None)


def test_no_declared_document_is_left_without_a_contract() -> None:
    """The gap list is empty: every declared document has a published contract.

    It held baccarat's entry until its hooks landed, and the gap assertion failed
    the moment they became loadable, which is what moved it. A file that reappears
    in PENDING is a gap that needs its own asserted reason.
    """
    assert not PENDING, f"declared documents without a contract: {sorted(PENDING)}"


def test_war_is_a_documented_non_model() -> None:
    """War declares no agent file, and publishes no modality contract."""
    assert "war" not in GAME_TEMPLATES
    assert not (GAME_TEMPLATES["blackjack"].parent / "war_aif_p1.gnn.md").exists()
    assert getattr(hooks_module("war"), "MODALITY_DIMS", None) is None


@pytest.mark.parametrize("game", [game for game in NON_MODELS if game != "war"])
def test_games_load_without_a_gnn_model(game: str) -> None:
    assert load_game(game).name == game
    assert game not in GAME_TEMPLATES
    hooks = hooks_module(game)
    assert getattr(hooks, "MODALITY_DIMS", None) is None
    assert getattr(hooks, "observation_encoder", None) is None
    assert getattr(hooks, "action_map", None) is None


def test_pair_rank_is_not_a_published_observation_modality() -> None:
    """The declared blackjack model has no pair modality: pair_rank stays a view key.

    Phrased as the contract rather than the string: the published indices are
    exactly the declared modalities, and the encoder refuses a fourth entry,
    which is what a rank axis would add. A future game that legitimately needs a
    rank modality fails the sweep above and gets a deliberate decision instead of
    a quiet edit.
    """
    declared = structure_from_spec(load_document(GAME_TEMPLATES["blackjack"]))
    hooks = hooks_module("blackjack")
    assert len(declared.modality_dims) == 3
    assert tuple(hooks.MODALITY_DIMS) == tuple(declared.modality_dims)
    observation = Observation(
        player=0, visible={}, private={"model_observation_indices": [0, 0, 0]}
    )
    assert hooks.observation_encoder(observation, None) == [0, 0, 0]
    fourth = Observation(
        player=0, visible={}, private={"model_observation_indices": [0, 0, 0, 0]}
    )
    with pytest.raises(HookContractError, match="declared modalities"):
        hooks.observation_encoder(fourth, None)
