# Provenance of the minimum covariance determinant's behaviour

What `mcd_run.mojo`, `mcd.mojo` and `kit_device.mojo` (its `DMcd`) follow in meaning, as compared on 2026-12-28. The
arithmetic, the seeded draws, the launches and the fold orders are Mojolearn's own. No source code was copied, and no
Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | Source |
| --- | --- |
| The support size of `support_fraction=None`, the raw and the reweighted attributes, which step a C-step search keeps when its determinant rises and the warning of it, the warning of rows whose X'X is not of full rank (what it asks; how `mcd_thin` answers it in float32 is Mojolearn's own), the class's refusal of a support of covariance 0, which the function `fast_mcd` answers | The behaviour of scikit-learn 1.9.1 (`sklearn/covariance/_robust_covariance.py`), BSD-3-Clause, read for behaviour only |
| The C-step search | P. J. Rousseeuw and K. Van Driessen, "A fast algorithm for the minimum covariance determinant estimator", *Technometrics* 41 (1999) |
| The consistency factor | C. Croux and G. Haesbroeck, *Journal of Multivariate Analysis* 71 (1999); G. Pison, S. Van Aelst and G. Willems, *Metrika* 55 (2002) |

# Provenance of the metrics of the manifold estimators and OPTICS (lane w1050, 2026-12-28)

What the metric words of `Isomap`, `MDS`, `ClassicalMDS`, `TSNE`, `trustworthiness` and `OPTICS` follow in meaning. The
distances are Mojolearn's own cells. No source code was copied, and no Modular source was read.

| What | Source |
| --- | --- |
| Which metric names, `metric_params` and precomputed matrices each takes or refuses, that t-SNE squares every metric's distances, which estimators need `V` or `VI` given, which `init` `BisectingKMeans` takes | The behaviour of scikit-learn 1.9.1 (`sklearn/manifold/_t_sne.py`, `_mds.py`, `_classical_mds.py`, `_isomap.py`, `sklearn/cluster/_optics.py`, `_bisect_k_means.py`, `sklearn/metrics/pairwise.py`), BSD-3-Clause, read for behaviour only |
| Which of them take a NaN of X as a missing value, the checks of a precomputed matrix and their tolerances | The behaviour of scikit-learn 1.9.1 (`sklearn/neighbors/_base.py`, `sklearn/utils/validation.py` `check_symmetric`), BSD-3-Clause, read for behaviour only |
| Which metrics each tree searches and with which keywords, what `'auto'` takes, the refusals of a pair and of p below 1, the place of a pair without a distance in `trustworthiness` | The behaviour of scikit-learn 1.9.1 (`sklearn/neighbors/_base.py`, `_ball_tree.pyx.tp`, `_kd_tree.pyx.tp`, `sklearn/metrics/_dist_metrics.pyx.tp`, `sklearn/manifold/_t_sne.py`), BSD-3-Clause, and NumPy's documented place of a NaN in a sort, read for behaviour only |
| Which metrics take weights | The behaviour of SciPy 1.18.1 (`scipy/spatial/distance.py`), BSD-3-Clause, read for behaviour only |
