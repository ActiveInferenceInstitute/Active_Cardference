"""The published blackjack comparison's command, end to end, in the suite.

Until PR #34 this command was refused at configuration, twice over: first the
games loader had no blackjack hooks module to build, and then, once it did, the
game published four observation axes where the declared document declares three
modalities `(30, 10, 5)`, so the multi-factor renderer could not consume the
encoding and the CLI refused the configuration rather than writing a number.
#34 resolved the last reason by replacing the encoding -- a contract mismatch
resolved, not a capability that landed. This test holds the resolved path down:
the declaration, the game's hooks, its `observation_encoder`, its `action_map`,
the numpy renderer and the orchestrator all come from the repository here, with
no monkeypatching and no injected driver.

The digest pins the whole path. `fbae06de…` is the value section 3.4 of the
benchmark report quotes for `--deals 20 --root-seed 7`; it was measured on the
branch that made the comparison possible and re-measured on the merge commit,
and the two agreed. The digest covers per-episode payoffs only, so the bootstrap
resample count is reduced here to keep the fast suite quick -- the number this
pins is the number the report quotes. The document is resolved from this file's
own location, not from the working directory, so the run does not depend on where
pytest was started.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gnn_cards.bench.compare import main

#: Repository root, resolved from this file rather than from the working
#: directory pytest was started in.
ROOT = Path(__file__).resolve().parents[2]


def test_the_cli_plays_blackjack_through_the_real_loader_and_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `ran` receipt is the evidence that every crossed seam held at once."""
    document = ROOT / "src" / "gnn_cards" / "gnn" / "templates" / "blackjack_aif_p1.gnn.md"
    if not document.exists():  # pragma: no cover - the document is in the repository
        pytest.skip("the declared blackjack document is not in this checkout")
    monkeypatch.setattr("gnn_cards.parallel.pool.physical_core_count", lambda: 8)

    out = tmp_path / "receipt.json"
    code = main(
        [
            "--game",
            "blackjack",
            "--agents",
            "aif-full,blackjack-basic",
            "--reference",
            "aif-full",
            "--model",
            str(document),
            "--deals",
            "20",
            "--workers",
            "2",
            "--root-seed",
            "7",
            "--bootstrap-resamples",
            "100",
            "--out",
            str(out),
            "--quiet",
        ]
    )
    assert code == 0
    payload = json.loads(out.read_text())
    assert payload["receipt"]["status"] == "ran"
    assert payload["receipt"]["results"] == payload["results"]
    assert payload["receipt"]["sample_size"] == 40
    assert payload["receipt"]["digest"] == (
        "fbae06deb85ec47636496d0f82db1a9ef3a577a527a2bbd07fa631f7aef3cb61"
    )
    assert payload["results"]["driver"]["kind"] == "engine-backed"
    assert payload["results"]["driver"]["synthetic"] is False
    assert payload["results"]["fairness"]["workers"] == 2
    assert payload["results"]["engine"]["available"] is True
    assert payload["results"]["game_source"]["kind"] == "games-loader"
    assert payload["results"]["game_source"]["declaration"].endswith("blackjack/game.yaml")
    assert len(payload["results"]["game_source"]["digest"]) == 64
    assert payload["results"]["model_source"]["kind"] == "gnn-model"
    assert payload["results"]["model_source"]["binding"]["complete"] is True
