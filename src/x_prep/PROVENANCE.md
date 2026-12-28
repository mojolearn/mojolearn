# Provenance of the scorecard statistics' options

What the options of `woe_binning` and `logistic_inference` named below follow in meaning (`scorecard.mojo`). The arithmetic, the
search, the launches and the fold orders are Mojolearn's own. No source code was copied, and no Modular source was read
(`docs/MODULAR_LICENSE_REVIEW.md`; `AGENTS.md`, "Modular MAX licensing").

| What | Source |
| --- | --- |
| `prebinning_method='mdlp'`: the split points, the percentiles past 32 of them, the gain, the criterion, and on which side of a split the table counts a value equal to it | The behaviour of optbinning 1.1.0 (`binning/mdlp.py`, `binning/binning.py` `_compute_prebins`), Apache-2.0, read for behaviour only; U. M. Fayyad and K. B. Irani, "Multi-interval discretization of continuous-valued attributes for classification learning", *IJCAI* 13 (1993) |
| `monotonic_trend='auto'`, `'auto_heuristic'` and `'auto_asc_desc'`: the eight numbers and the two decision trees, with their fourteen and nine thresholds; a categorical feature's trend | optbinning 1.1.0 `binning/auto_monotonic.py` (`auto_monotonic_data`, `auto_monotonic_decision`, `auto_monotonic_asc_desc_decision`), Apache-2.0: the thresholds are its numbers; `binning/binning.py` `_fit_optimizer`, which searches the one trend they pick |
| `'peak_heuristic'`, `'valley_heuristic'`, `'convex'`, `'concave'` and `gamma`: which groups are held to what, and the term taken from the total | The behaviour of optbinning 1.1.0 (`binning/cp.py`, `binning/auto_monotonic.py`), Apache-2.0, read for behaviour only |
| `cov_type='HC2'` and `'HC3'` | J. G. MacKinnon and H. White, "Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties", *Journal of Econometrics* 29 (1985), with the leverage of the weighted regression the fit ends on; which names statsmodels 0.15.0 serves (`base/covtype.py`), BSD-3-Clause, read for behaviour only |
| `stats.power`'s `trim` and `keepdims` | K. K. Yuen, "The two-sample trimmed t for unequal population variances", *Biometrika* 61 (1974); which keywords reach the test and the shape of the answer: SciPy 1.18.1 (`stats/_resampling.py`, `stats/_stats_py.py`), BSD-3-Clause, read for behaviour only |
| `cov_type='HC2'` and `'HC3'` of a class-weighted fit; none for more than two classes | statsmodels 0.15.0 (`base/covtype.py`, `genmod/generalized_linear_model.py`), BSD-3-Clause, read for behaviour only |
| `mutual_info_*` above 32 neighbours, `MissingIndicator(sparse=True)`, `TargetEncoder`'s given folds | scikit-learn 1.9.1, BSD-3-Clause, read for behaviour only |
