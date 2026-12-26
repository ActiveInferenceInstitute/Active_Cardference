# InstituteOS integration — Active_Cardference

## Identity

| Field | Value |
| --- | --- |
| Repository | `ActiveInferenceInstitute/Active_Cardference` |
| Affiliation | `institute` |
| Category | `research-software` |
| Status | `active` |
| Maturity | `released` |
| Steward | Active Inference Institute |
| Default branch | `main` |
| Current release | paper-v1 |
| License | `MIT` |
| Citation | Friedman, D. A. et al. Active Inference at the Card Table (Active_Cardference), preprint v1. |

## Federation

| Setting | Value |
| --- | --- |
| Dashboard mode | `repos` |
| Analytics | `true` |
| Dashboard | `true` |
| Sync policy | `pull` |
| Registries | — |
| Tags | card-games, gnn, active-inference, monte-carlo, benchmark, python |

## Ecosystem relations

| Repository | Relation | Note |
| --- | --- | --- |
| `ActiveInferenceInstitute/InstituteOS` | `referenced-by` | Federated via the InstituteOS .aii manifest. |
| `ActiveInferenceInstitute/Generalized_Notation_Notation` | `depends-on` | Pinned GNN v6.0.0 consumer; the pin is specs/gnn-pin.json. |

## Key artifacts

| Path | Kind | Description |
| --- | --- | --- |
| `README.md` | `doc` | Repository overview and run guide. |
| `CITATION.cff` | `citation` | Citation metadata. |
| `LICENSE` | `doc` | License. |
| `AGENTS.md` | `doc` | Agent guidance and gate contract. |
| `pyproject.toml` | `code` | Python package configuration (distribution gnn-cards). |
| `src/gnn_cards` | `code` | Core package (card engine, GNN binding, agents, benchmarks). |
| `tests` | `test` | Test suite. |
| `docs` | `doc` | Documentation tree. |
| `docs/manuscript` | `publication` | Manuscript sources for Active Inference at the Card Table. |
| `specs` | `data` | GNN binding and specification inputs, including the parser pin. |

## Portable tasks

| Task | Command | Working directory | Description |
| --- | --- | --- | --- |
| `test` | `uv run --no-sync python scripts/gate.py test` | `.` | Run the fast test suite declared by the repository gate. |
| `docs` | `uv run --no-sync python scripts/gate.py docs` | `.` | Check relative links, the documentation index and the metrics receipt. |

## Validation

```bash
python -m aii_platform.aii_sidecar.validate <repo> --completeness
python -m aii_platform.aii_sidecar docs <repo> --overwrite
python -m aii_platform.aii_sidecar.run <repo> --list
```

The sidecar is valid when `validate` prints `OK` and reports no missing artifact,
manifest, link, or declared-doc path. Completeness is a curation target, not a
runtime requirement.

## Data boundary

This sidecar carries metadata only. It does not grant execution permission, does not
replace the repository's own documentation, and must not be used to move private
content into a public repository. Task execution is limited to trusted checkouts.
