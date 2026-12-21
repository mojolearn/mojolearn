# Statistical tests

The statistics functions live in `mojolearn.stats` and take the names, parameters and results of
`scipy.stats`; the multiple-testing corrections take those of `scipy.stats` and `statsmodels`. Each runs on
the GPU or the CPU (`device=`).

| Use | Functions |
|---|---|
| Two independent samples | `stats.mannwhitneyu`, `stats.ranksums`, `stats.ttest_ind`, `stats.ks_2samp` |
| Paired samples or one sample | `stats.wilcoxon`, `stats.ttest_rel`, `stats.ttest_1samp` |
| Several groups | `stats.f_oneway` |
| Contingency tables | `stats.chi2_contingency` |
| Correlation | `stats.pearsonr`, `stats.spearmanr`, `stats.kendalltau` |
| Describing data | `stats.describe`, `stats.sem`, `stats.iqr`, `stats.zscore` |
| Many p-values at once | `stats.false_discovery_control`, `stats.multipletests` |
| Resampled p-values | `PermutationMethod`, `MonteCarloMethod` (as `method=`) |
| Ranks | `stats.rankdata` |
| Inference for a fitted logistic regression | `logistic_inference` |

## Comparing two samples

```python
import mojolearn
from mojolearn import stats

a = [19, 22, 16, 29, 24]
b = [20, 11, 17, 12]

res = stats.mannwhitneyu(a, b)
print(res.statistic, res.pvalue)

t = stats.ttest_ind(b, a, alternative="less")
print(t.statistic, t.df, t.pvalue)
print(t.confidence_interval(0.95))
```

`ttest_ind(equal_var=False)` is Welch's test and `trim=` the trimmed (Yuen) test. `ks_2samp` is the
two-sample Kolmogorov-Smirnov test.

Every test takes `axis=`, `nan_policy=` and `keepdims=` as in SciPy: pass 2-D arrays to run one test per
column (or row) in a single call. The result's fields are then arrays.

## Paired samples

```python
d = [6, 8, 14, 16, 23, 24, 28, 29, 41, -48, 49, 56, 60, -67, 75]
print(stats.wilcoxon(d).statistic)
```

`wilcoxon(x, y)` tests the differences `x - y`. `zero_method=` and `correction=` follow SciPy.

## Several groups and contingency tables

```python
res = stats.f_oneway([1, 2, 3], [4, 5, 6])
print(res.statistic, res.pvalue)        # 13.5 0.0213...

res = stats.chi2_contingency([[10, 10, 20], [20, 20, 20]])
print(res.statistic, res.pvalue, res.dof)
print(res.expected_freq)
```

`f_oneway(equal_var=False)` is Welch's ANOVA. `chi2_contingency` takes tables of any number of
dimensions, applies Yates' correction for one degree of freedom (`correction=True`), and takes the power
divergence family by `lambda_=` (`"log-likelihood"` is the G-test).

## Correlation

```python
x, y = [1, 2, 3, 4, 5, 6, 7], [10, 9, 2.5, 6, 4, 3, 2]
res = stats.pearsonr(x, y)
print(res.statistic, res.pvalue)
print(res.confidence_interval(confidence_level=0.9))

print(stats.spearmanr([1, 2, 3, 4, 5], [5, 6, 7, 8, 7]).statistic)
print(stats.kendalltau([12, 2, 1, 12, 2], [1, 4, 7, 1, 0]).statistic)
```

`spearmanr` of a 2-D array gives the correlation matrix of its columns (rows with `axis=1`).
`kendalltau` gives tau-b or tau-c (`variant=`) and the exact p-value for small untied samples.
Spearman's and Kendall's coefficients come from exact integer counts.

## Describing data

```python
import numpy as np

print(stats.describe(np.arange(10)))
print(stats.sem(np.arange(20).reshape(5, 4)))
print(stats.iqr([[10, 7, 4], [3, 2, 1]], axis=0))
print(stats.zscore([1.0, 2.0, 3.0]))
```

`describe` gives the number of observations, the minimum and maximum (one array: row 0 the minimum, row
1 the maximum, so `mn, mx = res.minmax` works), the mean, the variance, the skewness and the kurtosis.
`iqr` takes `rng=`, `scale=` (a number or `"normal"`) and `interpolation=`.

## Permutation and Monte Carlo p-values

Pass `method=mojolearn.PermutationMethod()` to `stats.mannwhitneyu`, `stats.wilcoxon` or
`stats.ttest_ind`, or `method=mojolearn.MonteCarloMethod()` to `stats.ttest_ind`, for a p-value from
resampling instead of the asymptotic distribution. When every arrangement of the data fits in
`n_resamples`, all of them are enumerated and the p-value is exact. Random arrangements come from a seeded
counter-based stream, so the p-value is the same on every device.

```python
res = stats.mannwhitneyu(a, b, method=mojolearn.PermutationMethod())
print(round(res.pvalue, 4))
```

## Many tests at once

```python
pvalues = [0.01, 0.04, 0.03, 0.5]
adjusted = stats.false_discovery_control(pvalues)            # Benjamini-Hochberg
reject, corrected, _, _ = stats.multipletests(pvalues, method="holm")
```

`false_discovery_control` takes `method="bh"` or `"by"`. `multipletests` takes the `statsmodels` method
names, such as `"bonferroni"`, `"holm"`, `"hs"` and `"fdr_bh"`.

## Inference for a logistic regression

`logistic_inference` gives the standard errors, z statistics, p-values, confidence intervals and
likelihood-ratio test of a fitted `LogisticRegression`, with the attribute names of a `statsmodels`
`Logit` result.

```python
rng = np.random.default_rng(0)
X = rng.normal(size=(1000, 3)).astype(np.float32)
y = (X[:, 0] - X[:, 1] + rng.logistic(size=1000) > 0).astype(np.int64)

clf = mojolearn.LogisticRegression(penalty=None).fit(X, y)
res = mojolearn.logistic_inference(clf, X, y)
print(res.params, res.pvalues)
print(res.conf_int())
```

`cov_type="HC0"` or `"HC1"` gives heteroscedasticity-robust standard errors.

## Precision

The data are summed in float32 in one fixed order (SciPy uses float64); the p-values, and the finishing
of the variance, skewness, kurtosis and correlation coefficients, are computed in float64.

## Reproducibility

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. That covers every
statistic, p-value and resampled p-value on this page. See [Numeric modes](numeric_modes.md).
