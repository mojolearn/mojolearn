# Credit scorecards

A scorecard turns each feature into a few bins, gives each bin a number of points, and scores a row as
the sum of its bins' points. The functions on this page follow `optbinning`: weight-of-evidence (WoE)
binning, information-value (IV) selection, the points table and the scores, plus the stability and
separation statistics used to monitor a scorecard.

| Step | Functions |
|---|---|
| Bin each feature against a binary target | `woe_binning` |
| Replace values by their bin's WoE (or event rate, or bin index) | `woe_transform` |
| Keep the features with the most information | `select_features_by_iv` |
| Points per bin from a fitted logistic regression | `scorecard_points` |
| Score rows | `scorecard_score` |
| Has the population moved? | `population_stability_index`, `characteristic_stability_index` |
| How well does the score separate events? | `scorecard_ks` |

## Build a scorecard

```python
import numpy as np
import mojolearn

rng = np.random.default_rng(0)
X = rng.normal(size=(1000, 2)).astype(np.float32)
y = (X[:, 0] > 0.3).astype(np.int64)

binning = mojolearn.woe_binning(X, y)
print(binning["n_bins"], binning["total_iv"])

woe = mojolearn.woe_transform(X, binning)
clf = mojolearn.LogisticRegression().fit(woe, y)

card = mojolearn.scorecard_points(binning, clf.coef_, clf.intercept_, scaling_method="pdo_odds")
scores = mojolearn.scorecard_score(X, binning, card)
```

`woe_binning` returns a dict of per-feature tables: the split points (or each category's bin), the
counts, event rates, WoE and IV of every bin. Pass that dict to the other functions. Constraints such
as `monotonic_trend=`, `max_n_bins=`, `min_bin_size=` and `special_codes=` have `optbinning`'s meanings;
`dtype="categorical"` (or one entry per feature) bins categories instead of numbers.

`select_features_by_iv(binning, min_iv=0.02)` returns the indices of the features to keep, highest IV
first. `scorecard_points` scales the points with `scaling_method="pdo_odds"` (points to double the odds)
or `"min_max"`, as `optbinning`'s `Scorecard`.

## Monitor a scorecard

```python
expected = rng.normal(size=5000).astype(np.float32)
actual = rng.normal(0.2, 1.0, size=5000).astype(np.float32)

psi = mojolearn.population_stability_index(expected, actual)
print(psi["psi"])

ks = mojolearn.scorecard_ks(y, scores)
print(ks["statistic"], ks["threshold"])
```

`characteristic_stability_index` gives the same index for every column of a matrix at once.

## Reproducibility

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs: the bins, the points
and every score. See [Numeric modes](numeric_modes.md). Statistical tests and inference for the
logistic regression are on [Statistical tests](statistics.md).
