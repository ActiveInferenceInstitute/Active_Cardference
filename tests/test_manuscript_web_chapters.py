"""Check the manuscript web projection against canonical citations and anchors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.manuscript.web_chapters import finish_web_chapters

COMBINED = """<html><head><title>Combined reader</title></head><body><main id="main-content">
<div id="paper-frontmatter"><div id="paper-frontmatter-1">
<h1 id="abstract">Abstract</h1><p>Canonical abstract.</p>
</div></div>
<div id="paper-body">
<h1 id="intro">1. Introduction</h1>
<p><span class="citation" data-cites="doe2026"><a href="#ref-doe2026">Doe 2026</a></span>
See fig. <a href="#fig:next" aria-label="Figure 1">1</a>.
Jump to <a href="#local">background</a>.</p>
<h2 id="local">Background</h2>
<p>Open the <a href="model_explorer.html">model explorer</a> or
<a href="#main-content">go to top</a>.</p>
<h1 id="methods">2. Methods</h1>
<figure id="fig:next"><figcaption>A figure</figcaption></figure>
<h1 id="references">References</h1>
<div id="refs"><div id="ref-doe2026">Doe. 2026.</div></div>
</div></main></body></html>"""


def _edition(tmp_path: Path) -> tuple[Path, Path, dict[str, Path]]:
    index = tmp_path / "index.html"
    index.write_text(COMBINED, encoding="utf-8")
    composition = tmp_path / "manuscript_composition.json"
    stems = {
        "abstract": "00_abstract",
        "intro": "01_intro",
        "methods": "02_methods",
        "references": "99_references",
    }
    composition.write_text(
        json.dumps(
            {
                "schema_version": "template-manuscript-composition-v1",
                "ordered_inputs": [
                    {"path": f"output/manuscript/{stem}.md"} for stem in stems.values()
                ],
            }
        ),
        encoding="utf-8",
    )
    chapters = {}
    for heading, stem in stems.items():
        page = tmp_path / f"manuscript__{stem}.html"
        page.write_text(
            f"<html><head><title>Standalone {heading}</title></head><body>"
            f'<main id="main-content"><h1 id="{heading}">{heading}</h1>'
            "<p>[@doe2026] @fig:next</p></main><footer>Standalone footer</footer></body></html>",
            encoding="utf-8",
        )
        chapters[heading] = page
    return index, composition, chapters


def test_standalone_chapters_use_canonical_citations_and_numbering(tmp_path: Path) -> None:
    index, composition, chapters = _edition(tmp_path)
    explorer = tmp_path / "model_explorer.html"
    explorer.write_text("untouched explorer [@doe2026]", encoding="utf-8")
    app = tmp_path / "dashboard.html"
    app.write_text("untouched dashboard @fig:next", encoding="utf-8")

    assert finish_web_chapters(index, composition) == list(chapters.values())

    intro = chapters["intro"].read_text(encoding="utf-8")
    assert "<title>Standalone intro</title>" in intro
    assert "<footer>Standalone footer</footer>" in intro
    assert '<h1 id="intro">1. Introduction</h1>' in intro
    assert '<a href="index.html#ref-doe2026">Doe 2026</a>' in intro
    assert '<a href="index.html#fig:next" aria-label="Figure 1">1</a>' in intro
    assert '<a href="#local">background</a>' in intro
    assert '<a href="model_explorer.html">model explorer</a>' in intro
    assert '<a href="#main-content">go to top</a>' in intro
    assert "[@doe2026]" not in intro
    assert '<h1 id="methods">' not in intro
    assert '<div id="paper-frontmatter">' not in chapters["abstract"].read_text(encoding="utf-8")
    assert '<div id="ref-doe2026">Doe. 2026.</div>' in chapters["references"].read_text(
        encoding="utf-8"
    )
    assert index.read_text(encoding="utf-8") == COMBINED
    assert explorer.read_text(encoding="utf-8") == "untouched explorer [@doe2026]"
    assert app.read_text(encoding="utf-8") == "untouched dashboard @fig:next"

    updated = {path: path.read_bytes() for path in chapters.values()}
    finish_web_chapters(index, composition)
    assert all(path.read_bytes() == content for path, content in updated.items())


def test_shell_only_target_stays_local(tmp_path: Path) -> None:
    index, composition, chapters = _edition(tmp_path)
    # The outer main element belongs to the standalone shell, not chapter content.
    canonical = COMBINED.replace('id="main-content"', 'id="combined-main"')
    index.write_text(canonical, encoding="utf-8")

    finish_web_chapters(index, composition)

    intro = chapters["intro"].read_text(encoding="utf-8")
    assert '<a href="#main-content">go to top</a>' in intro
    assert index.read_text(encoding="utf-8") == canonical


@pytest.mark.parametrize(
    ("old", "replacement", "diagnostic"),
    [
        ('id="ref-doe2026"', 'id="ref-unrelated"', "unresolved canonical citations"),
        ('href="#fig:next"', 'href="#fig:missing"', "unresolved canonical link"),
        ('id="methods"', 'id="unexpected"', "no unique combined chapter"),
        (
            '<figure id="fig:next">',
            '<span id="local"></span><figure id="fig:next">',
            "ambiguous canonical link #local",
        ),
    ],
)
def test_invalid_combined_reader_leaves_chapters_intact(
    tmp_path: Path, old: str, replacement: str, diagnostic: str
) -> None:
    index, composition, chapters = _edition(tmp_path)
    index.write_text(COMBINED.replace(old, replacement), encoding="utf-8")
    original = {path: path.read_bytes() for path in chapters.values()}

    with pytest.raises(ValueError, match=diagnostic):
        finish_web_chapters(index, composition)

    assert all(path.read_bytes() == content for path, content in original.items())
