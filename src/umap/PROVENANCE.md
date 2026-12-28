# Provenance of UMAP's targets of texts

What `text_cells.mojo`, `text_target.mojo`, `text_target_device.mojo` and `host/text_target_host.mojo`
(`target_metric='string'`) follow in meaning, as compared on 2026-12-28. The arithmetic, the form of the texts, the
launches and their bounds are Mojolearn's own. No source code was copied, and no Modular source was read
(`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | Source |
| --- | --- |
| That the graph's own edges are weighed and no neighbor graph over `y` is built, the scale of `target_weight`, the division by a third of the longest text's length and the cut there, a text's length in characters, `target_metric_kwds` unread for this metric (Mojolearn refuses it) | The behaviour of umap-learn 0.6.1 (`umap/umap_.py` `fit`, `umap/distances.py` `get_discrete_params` and `levenshtein`), BSD-3-Clause, read for behaviour only |
| The edit distance | V. I. Levenshtein, "Binary codes capable of correcting deletions, insertions, and reversals", *Soviet Physics Doklady* 10 (1966) |
| Its table | R. A. Wagner and M. J. Fischer, "The string-to-string correction problem", *Journal of the ACM* 21 (1974) |
