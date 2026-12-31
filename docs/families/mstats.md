# stats.mstats: statistics of masked arrays (`src/x_prep/stats_masked*.mojo`)

SciPy's `scipy.stats.mstats`: 68 functions with its names, argument order and results.

## A masked array

The values, and a mask of the same shape beside them: 1 (or True) where a value does not count. Every language gives and gets both;
`<array>_mask` is the mask of `<array>`, and a function of `*args` takes `masks`, one a sample. Python also takes a
`numpy.ma.MaskedArray` and answers one where SciPy does; in R the `NA` of an array, in Julia its `missing`, are its mask when none is given (a `NaN` is a
value). Arrays and masks lent on a device are read there.

What a masked place of an answer holds is no number of it: read the mask.

## Which body a function runs

No statistic is written a second time. The mask is turned into one of three things.

| The mask becomes | Functions | The body |
|---|---|---|
| NaNs left out (`nan_policy='omit'`) | `gmean` `hmean` `moment` `skew` `kurtosis` `variation` `mode` `zmap` `zscore` `tmean` `tvar` `tsem` `tmin` `tmax` | the summary statistics of `stats` |
| | `describe` `sem` `spearmanr` `kendalltau` `f_oneway` | the measures of `stats` |
| | `ttest_1samp` `ttest_rel` `ttest_ind` `mannwhitneyu` | the tests of `stats` |
| | `pearsonr` `pointbiserialr` `linregress` `theilslopes` `siegelslopes` `brunnermunzel` | the paired tests of `stats` |
| | `ks_1samp` `ks_2samp` `skewtest` `kurtosistest` `normaltest` `kruskal` `friedmanchisquare` | the goodness-of-fit and rank tests of `stats` |
| | `chisquare`, `obrientransform` | `stats.chisquare`, `stats.obrientransform` |
| a sort key past every number | `mquantiles` `scoreatpercentile` `mquantiles_cimj` | `stats.quantile`, by two plotting positions |
| | `hdquantiles` `hdmedian` `mjci` | `stats.quantile`'s Harrell and Davis weights |
| | `trim` (shares) `trimr` `trimboth` `trimtail` `winsorize` `rankdata` `plotting_positions` `meppf` `find_repeats` `count_tied_groups` `idealfourths` `median_cihs` `hdquantiles_sd` `compare_medians_ms` `rsh` `sen_seasonal_slopes` `kendalltau_seasonal` | one stage after the shared sort |
| weights 1 and 0 | `trimmed_mean` `trimmed_var` `trimmed_std` `trimmed_stde` | the shared sums over a line |
| a mask | `trim` (values) `trima` `argstoarray` `msign` | one pass |

## A NaN that is not masked

It counts, as in SciPy: the slice it stands in answers NaN and the others do not change. `gmean`, `hmean`, `zmap`, `zscore`, `spearmanr`
and `winsorize` take `nan_policy`. `pointbiserialr` and `argstoarray` treat it as masked, as SciPy's do.

## Gradients

52 functions have a derivative rule (`metricsfn/rules_mstats.mojo`). A masked value has the gradient 0, except in `trim`, `trima`,
`trimr`, `trimboth`, `trimtail`, `winsorize` and `argstoarray`, which hand the data on: what stands at a masked place moves the answer
at that place. A count is a value of the program, so one program serves every mask of a shape.

16 have none: `mode`, `find_repeats`, `count_tied_groups` count equal values; `rankdata`, `plotting_positions`, `meppf`, `msign`,
`spearmanr`, `kendalltau`, `kendalltau_seasonal`, `mannwhitneyu`, `brunnermunzel`, `kruskal` and `friedmanchisquare` are made of ranks or
signs, constant between ties; `ks_1samp` and `ks_2samp` are a largest distance between step functions.

## Where it differs from SciPy

- `tvar` and `tsem` work along `axis` with and without limits. SciPy flattens the array when there are none.
- A slice whose every value is masked answers NaN; SciPy answers `masked`.
- `skew` and `kurtosis` of a constant slice are NaN, as in `stats`.
- `kendalltau(use_missing=True)` and `winsorize(inplace=True)` are refused.
- `count_tied_groups` answers the sizes and their counts as two arrays, not a dict, and `kendalltau_seasonal` names its fields
  `seasonal_tau`, `global_tau`, `global_tau_alt` and so on.
- Values are read as float32 where the function of `stats` reads them so; the quantiles, trims and limits are float64.
