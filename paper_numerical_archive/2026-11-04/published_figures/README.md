# Figure files and their numerical lineage

The exact figure bytes from the locally preserved November 16 source archive
are provided here:

| Published figure | Later source filename | Original Crown panel |
| --- | --- | --- |
| Figure 4, left | `rrms_max_grade.pdf` | A |
| Figure 4, right | `rrms_family.pdf` | C |
| Figure 7 | `rrms_vs_epsilon.pdf` | B |

`PUBLISHED_FIGURE_IDENTITIES.json` records their source members and hashes.
`november4_vector_exports/` preserves the earlier integrated-manuscript panel
PDFs and their export provenance. Those are separately named because the later
paper restyled the displayed artwork.

The original scientific plotting driver and its JSON inputs are preserved in
`../charged_response/section5_crown_20261104/figures/make_crown_figure.py` and
the original Crown release. Its `PLOT_PROVENANCE.json` names the input hashes;
the original full-strip PNG and SVG are present too. This is the numerical
plotting lineage. The historical vector-export script in the November 4 folder
expects the former manuscript-release directory layout and is retained as
provenance, rather than presented as a standalone invocation here.

Replay and figure generation can rewrite the old reports or plot files. Run
them in a separate working copy so the original manifests stay verifiable.
