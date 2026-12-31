# Statistical tests

The statistics functions live in `mojolearn.stats` and take the names, parameters and results of
`scipy.stats`; the multiple-testing corrections take those of `scipy.stats` and `statsmodels`. Each runs on
the GPU or the CPU (`device=`).

| Use | Functions |
|---|---|
| Two independent samples | `stats.mannwhitneyu`, `stats.ranksums`, `stats.brunnermunzel`, `stats.ttest_ind`, `stats.ttest_ind_from_stats`, `stats.ks_2samp`, `stats.bws_test` |
| Two samples' scales | `stats.mood`, `stats.ansari` |
| A quantile or a median | `stats.quantile_test`, `stats.median_test` |
| Paired samples or one sample | `stats.wilcoxon`, `stats.ttest_rel`, `stats.ttest_1samp` |
| Several groups | `stats.f_oneway`, `stats.alexandergovern`, `stats.kruskal`, `stats.friedmanchisquare` |
| Equal variances | `stats.levene`, `stats.bartlett`, `stats.fligner` |
| Goodness of fit | `stats.ks_1samp`, `stats.kstest`, `stats.anderson` |
| Normality | `stats.shapiro`, `stats.normaltest`, `stats.skewtest`, `stats.kurtosistest`, `stats.jarque_bera`, `stats.anderson` |
| Contingency tables | `stats.chi2_contingency`, `stats.fisher_exact`, `stats.barnard_exact`, `stats.boschloo_exact` |
| Risk and odds in a 2 x 2 table | `stats.contingency.relative_risk`, `stats.contingency.odds_ratio` (each result's `confidence_interval`) |
| Two Poisson counts | `stats.poisson_means_test` |
| Two samples of survival times | `stats.logrank` (right-censored times as a `stats.CensoredData`) |
| Power transforms | `stats.boxcox`, `stats.yeojohnson` and their `_llf`, `_normmax` and `_normplot` |
| Probability plots | `stats.probplot`, `stats.ppcc_max`, `stats.ppcc_plot` (the points; nothing is drawn) |
| Other estimates of a sample | `stats.lmoment`, `stats.expectile`, `stats.sigmaclip`, `stats.obrientransform`, `stats.bayes_mvs`, `stats.mvsdist` |
| A sample's quantiles by any definition, with weights, and the inverse | `stats.quantile`, `stats.estimated_cdf` |
| A distribution's parameters inside bounds | `stats.fit` (its result's `nllf`) |
| A density from data | `stats.gaussian_kde` |
| Which variables a function depends on | `stats.sobol_indices` (its result's `bootstrap`) |
| The power of a test | `stats.power` |
| A proportion | `stats.binomtest` (its result's `proportion_ci`) |
| Observed frequencies | `stats.chisquare`, `stats.power_divergence`, `stats.contingency.expected_freq`, `stats.contingency.association` |
| Correlation | `stats.pearsonr`, `stats.spearmanr`, `stats.spearmanrho`, `stats.kendalltau`, `stats.pointbiserialr` |
| Dependence of any shape between two sets of points | `stats.multiscale_graphcorr` |
| A line through points | `stats.linregress`, `stats.theilslopes`, `stats.siegelslopes` |
| Describing data | `stats.describe`, `stats.sem`, `stats.iqr`, `stats.moment`, `stats.skew`, `stats.kurtosis`, `stats.variation`, `stats.kstat`, `stats.kstatvar`, `stats.mode`, `stats.median_abs_deviation` |
| Means | `stats.gmean`, `stats.hmean`, `stats.pmean`, `stats.gstd` |
| Trimmed statistics | `stats.trim_mean`, `stats.trimboth`, `stats.trim1`, `stats.tmean`, `stats.tvar`, `stats.tstd`, `stats.tsem`, `stats.tmin`, `stats.tmax` |
| Scores | `stats.zscore`, `stats.gzscore`, `stats.zmap`, `stats.percentileofscore` |
| Angles and directions | `stats.circmean`, `stats.circvar`, `stats.circstd`, `stats.directional_stats` |
| Entropy and distances of distributions | `stats.entropy`, `stats.differential_entropy`, `stats.wasserstein_distance`, `stats.wasserstein_distance_nd`, `stats.energy_distance` |
| Rank association | `stats.weightedtau`, `stats.somersd`, `stats.chatterjeexi`, `stats.page_trend_test` |
| A sample against a distribution, or samples against each other | `stats.cramervonmises`, `stats.cramervonmises_2samp`, `stats.anderson_ksamp`, `stats.epps_singleton_2samp`, `stats.goodness_of_fit` |
| Every pair of groups, or groups against a control | `stats.tukey_hsd`, `stats.dunnett` |
| Counting and binning | `stats.contingency.crosstab`, `stats.contingency.margins`, `stats.binned_statistic`, `stats.binned_statistic_2d`, `stats.binned_statistic_dd`, `stats.cumfreq`, `stats.relfreq`, `stats.ecdf`, `stats.scoreatpercentile` |
| Distributions of vectors | `stats.multivariate_normal`, `stats.multivariate_t`, `stats.dirichlet`, `stats.multinomial`, `stats.dirichlet_multinomial`, `stats.multivariate_hypergeom`, `stats.vonmises_fisher`, `stats.normal_inverse_gamma` |
| Distributions of matrices | `stats.matrix_normal`, `stats.matrix_t`, `stats.random_table`, `stats.wishart`, `stats.invwishart`, `stats.ortho_group`, `stats.special_ortho_group`, `stats.unitary_group`, `stats.random_correlation` |
| How evenly points fill a cube | `stats.qmc.discrepancy`, `stats.qmc.update_discrepancy`, `stats.qmc.geometric_discrepancy`, `stats.qmc.scale` |
| Many p-values at once | `stats.false_discovery_control`, `stats.multipletests`, `stats.combine_pvalues` |
| Resampled p-values | `stats.PermutationMethod`, `stats.MonteCarloMethod` (as `method=`), `stats.permutation_test`, `stats.monte_carlo_test` |
| Resampled intervals and the power of a test | `stats.bootstrap`, `stats.BootstrapMethod` (as `method=`), `stats.power` |
| Ranks | `stats.rankdata`, `stats.tiecorrect` |
| Inference for a fitted logistic regression | `logistic_inference` |
| Quantiles, medians and running sums of an array | `quantile`, `percentile`, `median`, `nanquantile`, `nanpercentile`, `nanmedian`, `cumsum`, `cumprod` |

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

```python
stats.kruskal([1, 3, 5, 7, 9], [2, 4, 6, 8, 10])   # statistic 0.2727, pvalue 0.6015
stats.levene([1, 2, 3], [2, 4, 6])                 # statistic 0.8, pvalue 0.4216
stats.fisher_exact([[8, 2], [1, 5]])               # statistic 20.0, pvalue 0.03497
stats.barnard_exact([[2, 0], [0, 2]])              # statistic 2.0, pvalue 0.125
stats.binomtest(1, 5).proportion_ci(0.95)          # the Clopper-Pearson interval
```

`levene` and `fligner` measure from each sample's median (`center="mean"` or `"trimmed"` for the others).
`fisher_exact` of a table that is not 2 x 2 compares it with 9999 random tables of the same margins; they are drawn
from a fixed seed, so a call always gives the same answer. Pass a `MonteCarloMethod` with your own `n_resamples` and
`rng` for other draws, or `PermutationMethod(n_resamples=float("inf"))` to count every table with those margins. `k`,
`n` and `p` of `binomtest` may be arrays: one test per element of their broadcast.

## Goodness of fit and normality

```python
stats.ks_1samp([0.25, 0.5, 0.75], "beta", args=(1, 1))   # statistic 0.25, pvalue 0.9722
stats.shapiro([0, 1, 5])                                 # statistic 0.8929, pvalue 0.3631
stats.anderson([-1, 0, 1]).critical_values               # 0.374, 0.421, 0.501, 0.582, 0.69
```

`ks_1samp` and `kstest` take the reference distribution by name (`"norm"`, `"expon"`, `"weibull_min"` or any other
[continuous distribution](distributions.md)) with its parameters in `args`; a function is not taken. `kstest` with a second sample is `ks_2samp`.
`anderson` fits a normal, exponential, logistic, Gumbel or three-parameter Weibull distribution (`dist=`) and gives an
interpolated p-value beside the critical values.

## Correlation

```python
x, y = [1, 2, 3, 4, 5, 6, 7], [10, 9, 2.5, 6, 4, 3, 2]
res = stats.pearsonr(x, y)
print(res.statistic, res.pvalue)
print(res.confidence_interval(confidence_level=0.9))
print(res.confidence_interval(0.9, method=mojolearn.BootstrapMethod(rng=0)))   # from resampled pairs

print(stats.spearmanr([1, 2, 3, 4, 5], [5, 6, 7, 8, 7]).statistic)
print(stats.kendalltau([12, 2, 1, 12, 2], [1, 4, 7, 1, 0]).statistic)
```

`spearmanr` of a 2-D array gives the correlation matrix of its columns (rows with `axis=1`).
`kendalltau` gives tau-b or tau-c (`variant=`) and the exact p-value for small untied samples.
Spearman's and Kendall's coefficients come from exact integer counts (Kendall's pairs by sorting, in time
proportional to n log n). `pearsonr` and `kendalltau` broadcast `x` and `y` against each other.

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
`iqr` takes `rng=`, `scale=` (a number or `"normal"`) and `interpolation=`. `sem`, `iqr`, `f_oneway` and
`kendalltau` take a tuple of axes, as in SciPy.

## Distributions of vectors and matrices

```python
normal = stats.multivariate_normal([0, 0], [[2, 1], [1, 2]])
normal.logpdf([[0, 0], [1, 1]])        # one value a point
normal.cdf([0, 0])                     # the probability below the point
normal.rvs(size=100, random_state=7)   # 100 points

stats.wishart.mean(3, [[2, 1], [1, 2]])
stats.dirichlet.rvs([1, 2, 3], size=2, random_state=7)
```

Every method is a function of the parameters, and `stats.multivariate_normal(mean, cov)` holds them, as in SciPy.
`random_state` is an integer; the same one gives the same draws on every device. With none the draws are the same on every
run; SciPy's change each time. The draws are not NumPy's.

`multivariate_normal.cdf` adds points until its error is within `abseps` or `releps`, or `maxpts` are used, as SciPy's. The
discrete distributions take arrays too: several numbers of trials, and several vectors along the last axis, broadcast together
as in SciPy. With `allow_singular=True` a singular
covariance is served up to 128 dimensions, in `cdf` up to 256.

## Densities and fits

```python
kde = stats.gaussian_kde([0.0, 2.0], bw_method=0.5)   # a point a column for data of several dimensions
kde([0.0, 1.0])                          # the density at two points
kde.integrate_box_1d(0.0, 2.0)
kde.resample(100, seed=7)

res = stats.fit('poisson', [1, 2, 3, 2], [(0, 10)])
res.params                               # 2 and the location 0
res.nllf()                               # the negative log likelihood there
```

`stats.gaussian_kde` shapes its kernels by the data's covariance; `KernelDensity` has one bandwidth for every direction.
`stats.fit` takes the distribution by name and a pair of bounds for each parameter in order, and searches them by
differential evolution; `stats.<distribution>.fit` starts from an estimate and needs no bounds.

## Which variables matter

```python
import math

dists = [stats.uniform(-math.pi, 2 * math.pi)] * 3
res = stats.sobol_indices(func='ishigami', n=1024, dists=dists, rng=0)
res.first_order, res.total_order         # each variable alone, and with all its interactions
res.bootstrap().first_order.confidence_interval.low
```

A second `res.bootstrap()` adds its draws to those of the first, as in SciPy.

`func` is a `mojolearn.optimize.UserObjective` over a saved `mojolearn.ops` program, or one of two test functions by name,
`'ishigami'` and `'sobol_g'`. For a Python function, evaluate it yourself and pass its values as `f_A`, `f_B` and `f_AB`.

## Permutation and Monte Carlo p-values

Pass `method=mojolearn.PermutationMethod()` to `stats.mannwhitneyu`, `stats.wilcoxon` or
`stats.ttest_ind`, or `method=mojolearn.MonteCarloMethod()` to `stats.ttest_ind`, for a p-value from
resampling instead of the asymptotic distribution. `stats.pearsonr` and `stats.chi2_contingency` take either;
`stats.spearmanrho`, `stats.bws_test`, `stats.ansari`, `stats.chatterjeexi` and `stats.anderson_ksamp` a
`PermutationMethod`, and `stats.anderson` a `MonteCarloMethod`. When every arrangement of the data fits in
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
`Logit` result. With more than two classes the results are those of `MNLogit`, each class but the
first against the first, and a `class_weight` weighs the records.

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
of the variance, skewness, kurtosis and correlation coefficients, are computed in float64. `ks_1samp`,
`shapiro` and `anderson` take the sample as float32 and sum in float64; the exact tests are float64 throughout.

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

- The quantile functions compute in float32, with subnormal values flushed to zero; they accept any numeric array
  and convert it to float32 first. For a scalar `q` the interpolation is numpy's own arithmetic for a float32
  array; for an array `q` numpy interpolates in float64 and returns float64, so the last bits can differ.
- `cumsum` and `cumprod` return numpy's dtype: float32 for a float32 array, float64 for a float64 one, int64 for a
  bool or signed integer one and uint64 for an unsigned one, or the `dtype=` asked for (float32, float64 or an
  integer type, by name or as numpy's type). Integer results are exact and wrap around on overflow as numpy's do;
  a floating array with an integer `dtype` is truncated toward zero, as numpy's cast does. A float16 array gives
  float32 (numpy gives float16).
- `cumsum` adds the values along the axis in blocks of 64: each block left to right, then the total of the
  earlier blocks. Up to 64 values along the axis that is numpy's order and the results are numpy's. Past 64
  values the order differs, so a float result can differ from numpy's in the last bits (float32 sums flush
  subnormal values to zero). For example, for
  `[16777216, 0 (63 times), 1, 1]` the last running sum is 16777218 here and 16777216 in numpy.
- `cumprod` multiplies in doubling steps (each position by the running product 1, 2, 4, ... places before it),
  so from three values along the axis a float result can differ from numpy's in the last bits.

The order is fixed and is the same on every device, so these functions give the same bits on the CPU and on
every GPU.

## Reproducibility

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. That covers every
statistic, p-value and resampled p-value on this page. See [Numeric modes](numeric_modes.md).
