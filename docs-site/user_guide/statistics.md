# Statistical tests

The hypothesis tests take the names, parameters and results of `scipy.stats`, and the multiple-testing
corrections those of `scipy.stats` and `statsmodels`. Each test runs on the GPU or the CPU (`device=`).

| Use | Functions |
|---|---|
| Two independent samples | `mannwhitneyu`, `ranksums`, `ttest_ind`, `ks_2samp` |
| Paired samples or one sample | `wilcoxon`, `ttest_rel`, `ttest_1samp` |
| Many p-values at once | `false_discovery_control`, `multipletests` |
| Resampled p-values | `PermutationMethod`, `MonteCarloMethod` (as `method=`) |
| Ranks | `rankdata` |
| Inference for a fitted logistic regression | `logistic_inference` |

## Comparing two samples

```python
import mojolearn

a = [19, 22, 16, 29, 24]
b = [20, 11, 17, 12]

res = mojolearn.mannwhitneyu(a, b)
print(res.statistic, res.pvalue)

t = mojolearn.ttest_ind(b, a, alternative="less")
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
print(mojolearn.wilcoxon(d).statistic)
```

`wilcoxon(x, y)` tests the differences `x - y`. `zero_method=` and `correction=` follow SciPy.

## Permutation and Monte Carlo p-values

Pass `method=mojolearn.PermutationMethod()` to `mannwhitneyu`, `wilcoxon` or `ttest_ind`, or
`method=mojolearn.MonteCarloMethod()` to `ttest_ind`, for a p-value from resampling instead of the
asymptotic distribution. When every arrangement of the data fits in `n_resamples`, all of them are
enumerated and the p-value is exact. Random arrangements come from a seeded counter-based stream, so the
p-value is the same on every device.

```python
res = mojolearn.mannwhitneyu(a, b, method=mojolearn.PermutationMethod())
print(round(res.pvalue, 4))
```

## Many tests at once

```python
pvalues = [0.01, 0.04, 0.03, 0.5]
adjusted = mojolearn.false_discovery_control(pvalues)            # Benjamini-Hochberg
reject, corrected, _, _ = mojolearn.multipletests(pvalues, method="holm")
```

`false_discovery_control` takes `method="bh"` or `"by"`. `multipletests` takes the `statsmodels` method
names, such as `"bonferroni"`, `"holm"`, `"hs"` and `"fdr_bh"`.

## Inference for a logistic regression

`logistic_inference` gives the standard errors, z statistics, p-values, confidence intervals and
likelihood-ratio test of a fitted `LogisticRegression`, with the attribute names of a `statsmodels`
`Logit` result.

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(1000, 3)).astype(np.float32)
y = (X[:, 0] - X[:, 1] + rng.logistic(size=1000) > 0).astype(np.int64)

clf = mojolearn.LogisticRegression(penalty=None).fit(X, y)
res = mojolearn.logistic_inference(clf, X, y)
print(res.params, res.pvalues)
print(res.conf_int())
```

`cov_type="HC0"` or `"HC1"` gives heteroscedasticity-robust standard errors.

## Reproducibility

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. That covers every
statistic, p-value and resampled p-value on this page. See [Numeric modes](numeric_modes.md).
