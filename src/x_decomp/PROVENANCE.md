# Provenance of the minimum covariance determinant's behaviour

What `mcd_run.mojo`, `mcd.mojo` and `kit_device.mojo` (its `DMcd`) follow in meaning, as compared on 2026-12-28. The
arithmetic, the seeded draws, the launches and the fold orders are Mojolearn's own. No source code was copied, and no
Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | Source |
| --- | --- |
| The support size of `support_fraction=None`, the raw and the reweighted attributes, which step a C-step search keeps when its determinant rises, the refusal of a support of covariance 0 | The behaviour of scikit-learn 1.9.1 (`sklearn/covariance/_robust_covariance.py`), BSD-3-Clause, read for behaviour only |
| The C-step search | P. J. Rousseeuw and K. Van Driessen, "A fast algorithm for the minimum covariance determinant estimator", *Technometrics* 41 (1999) |
| The consistency factor | C. Croux and G. Haesbroeck, *Journal of Multivariate Analysis* 71 (1999); G. Pison, S. Van Aelst and G. Willems, *Metrika* 55 (2002) |
