"""The four opening questions have separate registered and receipt-bound figures."""

import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "manuscript"
FIGURES = ROOT / "output" / "figures"


def test_opening_pages_are_unique_and_bound_to_their_producers() -> None:
    paper = yaml.safe_load((PAPER / "config.yaml").read_text())["paper"]
    rows = {
        "front_engine.md": ("engine_atlas.png", "fig:engine-atlas"),
        "front_inference.md": ("inference_atlas.png", "fig:inference-atlas"),
        "front_focal.md": ("strategy_focal_abstract.png", "fig:strategy-focal-abstract"),
        "front_matchup.md": ("strategy_matchup_abstract.png", "fig:strategy-matchup-abstract"),
    }
    assert paper["frontmatter"] == list(rows)
    assert paper["cover"]["image"] == "figures/graphical_abstract.png"
    assert paper["cover"]["alt"].strip()
    records = json.loads((FIGURES / "figure_registry.json").read_text())["figures"]
    receipts = json.loads((FIGURES / "figure_receipt.json").read_text())["outputs"]
    blobs = []
    for image in ["graphical_abstract.png", *(value[0] for value in rows.values())]:
        digest = hashlib.sha256((FIGURES / image).read_bytes()).hexdigest()
        assert receipts[image] == digest
        blobs.append(digest)
    assert len(set(blobs)) == len(blobs)
    prose = "\n".join(path.read_text() for path in PAPER.glob("*.md"))
    for source, (image, figure) in rows.items():
        page = (PAPER / source).read_text()
        assert page.count("![") == 1
        assert f"](../../output/figures/{image}){{#{figure}" in page
        assert prose.count(f"{{#{figure}}}") == 1
        (entry,) = (record for record in records if record["label"] == figure)
        assert entry["filename"] == image
        assert entry["alt_text"].strip()
