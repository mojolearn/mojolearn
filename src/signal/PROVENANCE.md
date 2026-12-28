# Provenance of the epochs' covariance estimators

What `csp.mojo` (`_estimate` and what it calls) follows in meaning for `signal.covariances` and `Xdawn`, as compared on
2026-12-28. The arithmetic, the launches and the fold orders are Mojolearn's own. No source code was copied, no source under
the GPL was read, and no Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | Source |
| --- | --- |
| The estimators' names, their defaults (50 steps, a move of a hundredth, q 0.9, 5 degrees of freedom, Tyler's trace of the number of channels), the last factors and the words "Convergence not reached" | The documented behaviour of pyRiemann 0.12 (`pyriemann.geometry.covariance`), BSD-3-Clause, read for behaviour only |
| 'sch' | J. Schaefer and K. Strimmer, "A shrinkage approach to large-scale covariance estimation and implications for functional genomics", *Statistical Applications in Genetics and Molecular Biology* 4 (2005) |
| 'hub', 'stu' and their weights | E. Ollila, D. E. Tyler, V. Koivunen and H. V. Poor, "Complex elliptically symmetric distributions: survey, new results and applications", *IEEE Transactions on Signal Processing* 60 (2012), section V-C and equation (42) |
| 'tyl' | D. E. Tyler, "A distribution-free M-estimator of multivariate scatter", *Annals of Statistics* 15 (1987) |
| 'mcd' | `src/x_decomp/PROVENANCE.md` |
