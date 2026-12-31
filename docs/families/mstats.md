# stats.mstats: statistics of masked arrays (`src/x_prep/stats_masked*.mojo`)

SciPy's `scipy.stats.mstats`: 74 functions with its names, argument order and results.

## A masked array

The values, and a mask of the same shape beside them: 1 (or True) where a value does not count. `<array>_mask` is the mask of `<array>`,
and a function of `*args` takes `masks`, one a sample. Every language gives and gets both by name, and three have a form of their own:

| Language | An array given alone | An answer |
|---|---|---|
| Python | a `numpy.ma.MaskedArray`: its data and its mask | a `numpy.ma.MaskedArray` where SciPy answers one; a single number that is masked is `numpy.ma.masked` |
| R | the `NA` of an array are its mask (a `NaN` is a value) | the values and the mask, by name |
| Julia | the `missing` of an array are its mask | the values and the mask, by name |
| C, C++, Rust, Go, JavaScript, Java and the others | values and mask | the values and the mask, by name |

Arrays and masks lent on a device are read there. An answer that stays on a device keeps its mask beside it in Python too.

What a masked place of an answer holds is no number of it: read the mask.

## Which body a function runs

No statistic is written a second time. The mask is turned into one of three things.

| The mask becomes | Functions | The body |
|---|---|---|
| NaNs left out (`nan_policy='omit'`) | `gmean` `hmean` `moment` `skew` `kurtosis` `variation` `mode` `zmap` `zscore` `tmean` `tvar` `tsem` `tmin` `tmax` | the summary statistics of `stats` |
| | `describe` `sem` `spearmanr` `f_oneway` | the measures of `stats` |
| | `kendalltau` | the counts of `stats.kendalltau`, finished by the same body compiled for masked pairs |
| | `ttest_1samp` (`ttest_onesamp`) `ttest_rel` `ttest_ind` `mannwhitneyu` | the tests of `stats` |
| | `pearsonr` `pointbiserialr` `linregress` `theilslopes` `siegelslopes` `brunnermunzel` | the paired tests of `stats` |
| | `ks_1samp` `ks_2samp` (`ks_twosamp`) `kstest` `skewtest` `kurtosistest` `normaltest` `kruskal` (`kruskalwallis`) `friedmanchisquare` | the goodness-of-fit and rank tests of `stats` |
| | `chisquare`, `obrientransform` | `stats.chisquare`, `stats.obrientransform` |
| a sort key past every number | `mquantiles` `scoreatpercentile` `mquantiles_cimj` | `stats.quantile`'s value between two sorted ones, at the place two plotting positions give |
| | `hdquantiles` `hdmedian` `mjci` | `stats.quantile`'s Harrell and Davis weights |
| | `trim` (shares) `trimr` `trimboth` `trimtail` `winsorize` `rankdata` `plotting_positions` (`meppf`) `find_repeats` `count_tied_groups` `idealfourths` `median_cihs` `hdquantiles_sd` `stde_median` `compare_medians_ms` `rsh` `sen_seasonal_slopes` `kendalltau_seasonal` | one stage after the shared sort |
| weights 1 and 0 | `trimmed_mean` `trimmed_var` `trimmed_std` `trimmed_stde` `trimmed_mean_ci` | the shared sums over a line |
| a mask | `trim` (values) `trima` `argstoarray` `msign` | one pass |

A name in brackets is SciPy's second name of the function before it.

## A NaN that is not masked

It counts, as in SciPy: the slice it stands in answers NaN and the others do not change. `gmean`, `hmean`, `zmap`, `zscore`, `spearmanr`,
`chisquare` and `winsorize` take `nan_policy`. `pointbiserialr` and `argstoarray` treat it as masked, as SciPy's do.

## A slice without a value

`moment`, `skew`, `kurtosis`, `variation`, `sem`, `tmean`, `tvar`, `tsem`, `tmin`, `tmax`, `trimmed_mean`, `trimmed_var`, `trimmed_std`,
`mquantiles`, `scoreatpercentile`, `hdquantiles` and `hdmedian` answer it masked, as SciPy does: the value is NaN and its mask is 1. So is a
variance of no more than `ddof` values. The other functions answer NaN.

## Gradients

57 functions have a derivative rule (`metricsfn/rules_mstats.mojo`). A masked value has the gradient 0, except in `trim`, `trima`,
`trimr`, `trimboth`, `trimtail`, `winsorize` and `argstoarray`, which hand the data on: what stands at a masked place moves the answer
at that place. A count is a value of the program, so one program serves every mask of a shape.

17 have none: `mode`, `find_repeats` and `count_tied_groups` count equal values; `rankdata`, `plotting_positions`, `meppf`, `msign`,
`spearmanr`, `kendalltau`, `kendalltau_seasonal`, `mannwhitneyu`, `brunnermunzel`, `kruskal`, `kruskalwallis`, `friedmanchisquare`,
`ks_2samp` and `ks_twosamp` are made of ranks or signs, constant between ties. `ks_1samp`, and `kstest` against a named law, have one: the
distance moves with the value it is reached at.

## Where it is not `stats`

- `skew` of values that are all equal is 0 and `kurtosis` -3 (0 with `fisher=False`), as SciPy's module has them; `stats` answers NaN.
- `mannwhitneyu` answers the smaller U, and takes the half of its continuity term off where U is its mean too.
- `tvar` and `tsem` always flatten the array, as SciPy's code does whatever its documentation says of `axis`.
- `count_tied_groups` answers a mapping `{size: how many groups}` in every language.

## Where it differs from SciPy

- `winsorize(inplace=True)` is refused. In SciPy it writes the answer into the memory of `a`; here the functions only read their arrays.
- `kendalltau(use_missing=True)` with an exact p-value is refused where the masked pairs count more concordant pairs than there are pairs.
- One number is taken as both `limits` by every function that has them, not by the trimmed statistics and `winsorize` alone.
- `kendalltau_seasonal` names its fields `seasonal_tau`, `global_tau`, `global_tau_alt` and so on.
- Values are read as float32 where the function of `stats` reads them so; the quantiles, trims and limits are float64.
