# Cardference licensing

## Project and dependencies

| Component | Terms and use |
|---|---|
| Cardference code, documentation, and authored GNN models | [MIT](../LICENSE) |
| GNN tooling, version 5.4.0 | Apache-2.0, as recorded in the [pinned upstream license inventory][gnn-reuse]. The runtime uses the wheel URL and SHA-256 in [the package metadata](../pyproject.toml). |
| Upstream GNN specification and prose documentation | CC-BY-4.0 by default. [The upstream inventory][gnn-reuse] lists file-specific exceptions and the [upstream notice][gnn-notice] records third-party attributions. Cardference authors its own models in the GNN notation. |
| NumPy | BSD-3-Clause runtime dependency |

[gnn-reuse]: https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/e2bba8ae2bb5c656558a59cfa5927229f3f4e436/REUSE.toml
[gnn-notice]: https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/e2bba8ae2bb5c656558a59cfa5927229f3f4e436/NOTICE

## Offline reader assets

| Bundled component | License and notice |
|---|---|
| MathJax 4.0.0 and its NewCM JavaScript package | Apache-2.0. The reader includes the [MathJax license](../output/web/assets/mathjax-4.0.0/mathjax/LICENSE). |
| New Computer Modern WOFF2 math fonts in the NewCM asset bundle | Font name tables identify the [GUST Font License](licenses/GUST-FONT-LICENSE.txt), which refers to [LPPL 1.3c](licenses/LPPL-1.3c.txt) or later. |
| Liberation Mono, Sans, and Serif fonts and the LZMA decoder | OFL-1.1 for the fonts and MIT for the decoder. The [font loader](../output/web/assets/source-web-fonts.js) contains their notices. |

The NewCM reader assets come from
[`@mathjax/mathjax-newcm-font` 4.0.0][newcm-package] and the
[asset manifest](../output/web/assets/mathjax-4.0.0/asset-manifest.json) records
the selected files. The two local license texts are verbatim copies from
[TeX Users Group][gust] and [the LaTeX Project][lppl]. Preserve these notices
with any distributed copy of the offline reader.

[newcm-package]: https://registry.npmjs.org/@mathjax/mathjax-newcm-font/-/mathjax-newcm-font-4.0.0.tgz
[gust]: https://tug.org/fonts/licenses/GUST-FONT-LICENSE.txt
[lppl]: https://www.latex-project.org/lppl/lppl-1-3c.txt
