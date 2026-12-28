# Provenance of the metrics of multilabel targets

What `mcls_multilabel_run.mojo`, `metrics_fn_multilabel.mojo` and the scorers' ranking rows were written from. The
arithmetic, the stages and the fold orders are Mojolearn's own. No source code was copied, and no Modular source was
read (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | Source |
| --- | --- |
| Which targets are taken or refused, the refusals' and warnings' words, the averages, zero divisions, clipping and ties | The behaviour of scikit-learn 1.9.1 (`sklearn/metrics/_classification.py`, `_ranking.py`), BSD-3-Clause, read for behaviour only |
| Coverage error, label ranking average precision, ranking loss | G. Tsoumakas, I. Katakis and I. Vlahavas, "Mining multi-label data", in *Data Mining and Knowledge Discovery Handbook*, 2010 |
| `contingency_matrix(sparse=True)` and `mutual_info_score(contingency=)`: which arguments they take together, the CSR form, what is read and what is not | The behaviour of scikit-learn 1.9.1 (`sklearn/metrics/cluster/_supervised.py`), BSD-3-Clause, read for behaviour only |
