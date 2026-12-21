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
| Quantiles, medians and running sums of an array | `quantile`, `percentile`, `median`, `nanquantile`, `nanpercentile`, `nanmedian`, `cumsum`, `cumprod` |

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

## Quantiles, medians and running sums

`quantile`, `percentile`, `median`, `nanquantile`, `nanpercentile` and `nanmedian` take numpy's names and
parameters, all thirteen `method` names included. `cumsum` and `cumprod` take numpy's `axis` and `dtype`.

```python
import numpy as np
import mojolearn

a = np.array([[10, 7, 4], [3, 2, 1]], dtype=np.float32)
print(mojolearn.quantile(a, 0.5, axis=0))         # [6.5 4.5 2.5]
print(mojolearn.percentile(a, [25, 75], axis=1))  # [[5.5 1.5] [8.5 2.5]]
print(mojolearn.cumsum(a, axis=1))                # [[10. 17. 21.] [ 3.  5.  6.]]
```

Where these differ from numpy:

- Everything is computed in float32, with subnormal values flushed to zero. The quantile functions accept any
  numeric array and convert it to float32 first. For a scalar `q` the interpolation is numpy's own arithmetic for a
  float32 array; for an array `q` numpy interpolates in float64 and returns float64, so the last bits can differ.
- `cumsum` and `cumprod` take float32 (or float16) arrays. An integer or float64 array is refused: numpy sums
  those exactly in an integer type or in float64, which is not built here.
- `cumsum` adds the values along the axis in blocks of 64: each block left to right, then the total of the
  earlier blocks. Up to 64 values along the axis that is numpy's order and the results are numpy's. Past 64
  values the order differs, so the results can differ from numpy's in the last bits. For example, for
  `[16777216, 0 (63 times), 1, 1]` the last running sum is 16777218 here and 16777216 in numpy.
- `cumprod` multiplies in doubling steps (each position by the running product 1, 2, 4, ... places before it),
  so from three values along the axis the results can differ from numpy's in the last bits.

The order is fixed and is the same on every device, so these functions give the same bits on the CPU and on
every GPU.

## Reproducibility

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. That covers every
statistic, p-value and resampled p-value on this page. See [Numeric modes](numeric_modes.md).
