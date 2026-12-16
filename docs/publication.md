# Preparing a Cardference release

Use the [manuscript guide](manuscript/README.md) to review the current edition.
This page gives the preflight for a public release. The [rendering
pipeline](manuscript/guides/rendering_pipeline.md) owns the local build and receipt
commands.

## Agree on the release scope

- **Article editor.** Review the author, affiliations, ORCID, title, abstract,
  and article license against [the manuscript configuration](manuscript/config.yaml).
  Assign the first public preprint as article revision 1. Record the software
  calendar version from [the package metadata](../pyproject.toml) separately.
- **Repository owner.** Approve the tree, history, archive contents, and
  redistribution scope before changing visibility. Review the [licensing
  guide](licensing.md) for the terms carried by the offline reader.
- **Reproducer.** Review the archived evidence and register the release source
  commit. Check the documented [local gates](RUN_GUIDE.md), including the
  manuscript binding after rendering. Run `./run.sh package` against the
  selected version if the release includes a software distribution.

Ensure the [software citation](../CITATION.cff), [CodeMeta](../codemeta.json),
and [software deposit metadata](../.zenodo.json) refer to the same software
version and repository. Software distribution and an optional software DOI
are separate release decisions from the preprint deposit.

## Manuscript article and software metadata

For an approved Zenodo v1 preprint deposit, reserve the manuscript version DOI.
Use `publication.zenodo_description` from
[the manuscript configuration](manuscript/config.yaml) for the description.
Keep it aligned with the [paper abstract](manuscript/00_abstract.md). The
`publication.repository_url` field supplies the repository identifier for
metadata exports. Give `publication.github_repository` the same repository.
Set `upload_type: publication` and `publication_type: preprint` for a
preprint. Use `publication_type: article` for an approved journal article
deposit. Request `prereserve_doi: true`. Put the returned `metadata.prereserve_doi.doi` in
`publication.doi`, and commit the configuration before rendering. The PDF and
suggested citation then use the DOI. Until one is assigned, the front matter
shows the plain-text value from `publication.doi_status`.

For a software metadata refresh, use the locked Template exporter with the
software calendar version from `pyproject.toml` in an in-memory copy of the
config. Remove the article DOI from that copy before exporting the software
citation and deposit metadata. Use the `TEMPLATE_REPO` and `CARD_MOUNT` paths from the
[rendering guide](manuscript/guides/rendering_pipeline.md#mount-the-cardference-source).

```bash
cd "$TEMPLATE_REPO"
uv run --locked --no-sync python - "$CARD_MOUNT" <<'PYTHON'
import json
import sys
import tomllib
from pathlib import Path

import yaml
from infrastructure.publishing.metadata.metadata_export import (
    build_citation_cff,
    build_codemeta,
    build_zenodo_json,
)

project = Path(sys.argv[1])
config = yaml.safe_load((project / "docs/manuscript/config.yaml").read_text(encoding="utf-8"))
with (project / "pyproject.toml").open("rb") as package_file:
    config["paper"]["version"] = tomllib.load(package_file)["project"]["version"]
config["publication"].pop("doi", None)
citation_path = project / "CITATION.cff"
codemeta_path = project / "codemeta.json"
existing = yaml.safe_load(citation_path.read_text(encoding="utf-8"))
released = existing.get("date-released")
released_date = str(released) if released else None
citation = yaml.safe_load(build_citation_cff(config, released_date=released_date))
codemeta = build_codemeta(config, released_date=released_date)

if released_date is None:
    citation.pop("date-released", None)
    codemeta.pop("dateModified", None)
for author in citation["authors"]:
    orcid = author.get("orcid", "")
    if orcid and "://" not in orcid:
        author["orcid"] = f"https://orcid.org/{orcid}"

citation_path.write_text(yaml.safe_dump(citation, allow_unicode=True), encoding="utf-8")
codemeta_path.write_text(json.dumps(codemeta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
(project / ".zenodo.json").write_text(build_zenodo_json(config), encoding="utf-8")
PYTHON
```

Review the three sidecars after export. CodeMeta supplies the affiliation and
ORCID link to the HTML title block. CFF uses the full `https://orcid.org/` URL.
Record a software DOI and release date when they apply to that software
edition.

## Verify the publication candidate

1. Run the [source-current two-pass render](manuscript/guides/rendering_pipeline.md#source-current-two-pass-sequence)
   on the committed release source. Refresh the [artifact
   manifest](manuscript/guides/rendering_pipeline.md#artifact-manifest) and run
   `./run.sh manuscript` to verify the final binding.
2. Review the PDF against the draft deposit and open the HTML from an offline
   copy of the complete output tree. Include the [third-party notices and
   licenses](licensing.md#offline-reader-assets) with any separately shared
   reader bundle.
3. Record the release source commit, final artifact checksums, and disposition
   of the disclosure and redistribution reviews. Once the owner authorizes
   public publication, cross-link the article record and repository and check
   the public download and DOI links.
