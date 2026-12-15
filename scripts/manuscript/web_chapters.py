"""Project standalone manuscript chapters from Template's canonical HTML edition."""

from __future__ import annotations

import html
import json
import re
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

_VOID = frozenset(
    [
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    ]
)
_SOURCE_DIRS = {Path("docs/manuscript"), Path("output/manuscript")}
Attributes = list[tuple[str, str | None]]


@dataclass
class _Element:
    tag: str
    after_open: int
    before_close: int = -1


@dataclass(frozen=True)
class _Heading:
    identifier: str
    offset: int
    parent: _Element


@dataclass(frozen=True)
class _Link:
    offset: int
    source: str
    attrs: Attributes
    fragment: str

    def combined_tag(self) -> str:
        attrs = []
        for key, value in self.attrs:
            if value is None:
                attrs.append(f" {key}")
            else:
                if key == "href":
                    value = f"index.html{value}"
                attrs.append(f' {key}="{html.escape(value, quote=True)}"')
        return f"<a{''.join(attrs)}>"


class _Document(HTMLParser):
    """Track ranges so finishing never reserializes the page shell."""

    def __init__(self, content: str) -> None:
        super().__init__(convert_charrefs=True)
        self._lines = [0, *(match.end() for match in re.finditer("\n", content))]
        self._open: list[_Element] = []
        self.main: _Element | None = None
        self.headings: list[_Heading] = []
        self.ids: Counter[str] = Counter()
        self.links: list[_Link] = []
        self.citations: set[str] = set()
        self.feed(content)
        self.close()

    def _offset(self) -> int:
        line, column = self.getpos()
        return self._lines[line - 1] + column

    def handle_starttag(self, tag: str, attrs: Attributes) -> None:
        source = self.get_starttag_text() or ""
        offset = self._offset()
        fields = dict(attrs)
        identifier = fields.get("id")
        if identifier:
            self.ids[identifier] += 1
        if cites := fields.get("data-cites"):
            self.citations.update(cites.split())
        if tag == "a" and (href := fields.get("href")) and href.startswith("#") and len(href) > 1:
            self.links.append(_Link(offset, source, attrs, unquote(href[1:])))
        element = _Element(tag, offset + len(source))
        if tag == "main":
            if self.main is not None:
                raise ValueError("expected only one HTML main element")
            self.main = element
        if tag == "h1" and self.main is not None and self.main in self._open:
            if not identifier:
                raise ValueError("manuscript heading has no anchor")
            self.headings.append(_Heading(identifier, offset, self._open[-1]))
        if tag not in _VOID:
            self._open.append(element)

    def handle_startendtag(self, tag: str, attrs: Attributes) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        for position in range(len(self._open) - 1, -1, -1):
            if self._open[position].tag == tag:
                self._open[position].before_close = self._offset()
                del self._open[position:]
                break

    def main_bounds(self) -> tuple[int, int]:
        if self.main is None or self.main.before_close <= self.main.after_open:
            raise ValueError("expected one complete HTML main element")
        return self.main.after_open, self.main.before_close


def _canonical_fragments(content: str, document: _Document) -> dict[str, str]:
    document.main_bounds()
    fragments: dict[str, str] = {}
    for i, heading in enumerate(document.headings):
        if document.ids[heading.identifier] != 1 or heading.identifier in fragments:
            raise ValueError(f"ambiguous canonical heading {heading.identifier!r}")
        end = heading.parent.before_close
        if i + 1 < len(document.headings):
            following = document.headings[i + 1]
            if following.offset < end:
                if following.parent is not heading.parent:
                    raise ValueError(f"nested chapter after {heading.identifier!r}")
                end = following.offset
        if end <= heading.offset:
            raise ValueError(f"unclosed canonical chapter {heading.identifier!r}")
        fragments[heading.identifier] = content[heading.offset : end].rstrip()
    return fragments


def _chapter_names(composition: Path) -> list[str]:
    record = json.loads(composition.read_text(encoding="utf-8"))
    if record.get("schema_version") != "template-manuscript-composition-v1":
        raise ValueError("expected Template's manuscript composition receipt")
    names = []
    for row in record["ordered_inputs"]:
        path = Path(row["path"])
        if (
            path.parent not in _SOURCE_DIRS
            or path.suffix != ".md"
            or not re.fullmatch(r"[A-Za-z0-9_-]+", path.stem)
        ):
            raise ValueError(f"unexpected manuscript chapter input {path}")
        names.append(f"manuscript__{path.stem}.html")
    if not names or len(set(names)) != len(names):
        raise ValueError("expected nonempty and distinct manuscript chapter inputs")
    return names


def _link_for_chapter(content: str, canonical: _Document, shell_ids: Counter[str]) -> str:
    chapter = _Document(content)
    for link in reversed(chapter.links):
        if canonical.ids[link.fragment] > 1:
            raise ValueError(f"ambiguous canonical link #{link.fragment}")
        matches = chapter.ids[link.fragment] + shell_ids[link.fragment]
        if matches == 1:
            continue
        if matches > 1:
            raise ValueError(f"ambiguous chapter link #{link.fragment}")
        if canonical.ids[link.fragment] != 1:
            raise ValueError(f"unresolved canonical link #{link.fragment}")
        content = (
            content[: link.offset] + link.combined_tag() + content[link.offset + len(link.source) :]
        )
    return content


def finish_web_chapters(index: Path, composition: Path) -> list[Path]:
    """Resolve chapter content from the combined edition without changing that edition."""
    combined = index.read_text(encoding="utf-8")
    canonical = _Document(combined)
    unresolved = sorted(key for key in canonical.citations if canonical.ids[f"ref-{key}"] != 1)
    if unresolved:
        raise ValueError(f"unresolved canonical citations: {', '.join(unresolved)}")
    fragments = _canonical_fragments(combined, canonical)
    names = _chapter_names(composition)
    if len(fragments) != len(names):
        raise ValueError("canonical headings do not match the number of authored chapters")
    updates = []
    for name in names:
        path = index.with_name(name)
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing generated chapter {name}")
        original = path.read_text(encoding="utf-8")
        chapter = _Document(original)
        if len(chapter.headings) != 1:
            raise ValueError(f"expected one chapter heading in {name}")
        heading = chapter.headings[0].identifier
        if heading not in fragments:
            raise ValueError(f"no unique combined chapter for {name} at #{heading}")
        start, end = chapter.main_bounds()
        shell = _Document(original[:start] + original[end:])
        rendered = _link_for_chapter(fragments.pop(heading), canonical, shell.ids)
        content = f"{original[:start]}\n{rendered}\n{original[end:]}"
        updates.append((path, original, content))
    for path, original, content in updates:
        if content != original:
            path.write_text(content, encoding="utf-8")
    return [path for path, _, _ in updates]
