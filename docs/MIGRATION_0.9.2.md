# Moving from 0.9.1 to 0.9.2

Names that moved, behaviours that changed and what to change in your code. One row per change.

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
|---|---|---|
| `mojolearn.resample.bootstrap(data, statistic='mean', n_resamples, confidence_level, method, alternative, random_state=0, q_or_prop, r_first, numeric_mode, paired=True)` | `mojolearn.stats.bootstrap(data, statistic, *, n_resamples=9999, batch=None, vectorized=None, paired=False, axis=0, confidence_level=0.95, alternative='two-sided', method='BCa', bootstrap_result=None, rng=None, q_or_prop=0.5, r_first=0, numeric_mode=None, device=None, devices=None)`, as `scipy.stats.bootstrap` | Import from `stats`; pass `data` as a sequence of samples (`(x,)`), the statistic second, every other argument by keyword, the seed as `rng=` |
| `bootstrap` defaults `method='percentile'`, `paired=True` | `method='BCa'`, `paired=False` (SciPy's) | Pass `method='percentile'` for the old interval |
| `bootstrap` one `(n, 2)` array for `'pearson'` and paired `'diff_means'` | two 1-D samples, `data=(x, y), paired=True` | Give the two columns as two samples |
| `bootstrap` `random_state=0` (a fixed default seed) | `rng=None`: a new seed at every call; `random_state=` is still accepted (SciPy 1.18's legacy name, the same seed), not with `rng=` | Pass `rng=0` (any int) for a reproducible interval |
| `BootstrapResult.distribution` | `BootstrapResult.bootstrap_distribution` | Rename the attribute |
| `bootstrap(method='BCa')` refused for `'quantile'`, `'trimmed_mean'`, `'pearson'` | served | Nothing |
| `bootstrap` had no `bootstrap_result` | `bootstrap_result=` takes a previous result (as SciPy's) or its `bootstrap_distribution`; `n_resamples=0` re-reads it | Nothing |
| `bootstrap(method='BCa')` / `'pearson'` over degenerate data refused in `identical` | NaN in every mode, as SciPy's (no warning) | Test the interval for NaN where you caught the refusal |
| `batch=` / `vectorized=` refused unless None | `batch` bounds the resamples held at once; `vectorized` accepted; neither changes the answer | Nothing |
| `mojolearn.resample.permutation_test(x, y=None, statistic='diff_means', n_resamples, alternative, random_state=0, r_first, numeric_mode, permutation_type)` | `mojolearn.stats.permutation_test(data, statistic, *, permutation_type='independent', vectorized=None, n_resamples=9999, batch=None, alternative='two-sided', axis=0, rng=None, r_first=0, numeric_mode=None, device=None, devices=None)`, as `scipy.stats.permutation_test` | Import from `stats`; pass `data=(x, y)` (or `(x,)` for the sign flip), the statistic second, the seed as `rng=` |
| `permutation_test` p-values always from random permutations, `(count + 1) / (n_resamples + 1)` | exact when the distinct rearrangements number at most `n_resamples`: `count / n_max`, the null every rearrangement once | Nothing; a small sample's p-value is now SciPy's exact one |
| `mojolearn.resample.STATISTICS`, `METHODS`, `ALTERNATIVES` | `mojolearn.stats.STATISTICS`, `METHODS`, `ALTERNATIVES` | Import from `stats` |
| `resample.monte_carlo_integrate(..., i_first, numeric_mode)` and `resample.resample_indices(..., numeric_mode)` positional | keyword-only | Pass `i_first=` and `numeric_mode=` by keyword |
