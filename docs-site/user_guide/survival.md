# Survival analysis

Survival methods model the time until an event, such as a failure, a relapse or a default, when some
subjects leave the study before their event is seen (right censoring). The estimators follow `lifelines`
and the metrics follow `scikit-survival`, with their parameter and attribute names. Computation is
float64.

| Use | Names |
|---|---|
| Survival curve of one group | `KaplanMeierFitter` |
| Do groups survive differently? | `logrank_test`, `multivariate_logrank_test` |
| Effect of covariates on the hazard | `CoxPHFitter` |
| Score predicted risks | `concordance_index`, `concordance_index_censored`, `concordance_index_ipcw` |
| Score predictions over time | `cumulative_dynamic_auc`, `brier_score`, `integrated_brier_score` |

Durations are times; `event_observed` is 1 where the event was seen and 0 where the subject was censored.

## Kaplan-Meier curves

```python
import mojolearn

durations = [5, 6, 6, 2, 4, 4]
events = [1, 0, 0, 1, 1, 1]

km = mojolearn.KaplanMeierFitter().fit(durations, events)
print(km.median_survival_time_)
print(km.timeline_, km.survival_function_)
print(km.confidence_interval_)                  # pointwise band, level 1 - alpha
print(km.survival_function_at_times([3, 5]))
```

`fit(..., entry=)` handles late entry (left truncation). `ci_transform=` chooses the scale of the band.
The estimator runs on the CPU.

## Log-rank tests

```python
r = mojolearn.logrank_test([6, 7, 10, 15, 19, 25], [1, 3, 4, 5, 8, 9])
print(r.test_statistic, r.p_value)

r = mojolearn.multivariate_logrank_test([3, 5, 7, 2, 8, 9, 4, 6, 10], [0, 0, 0, 1, 1, 1, 2, 2, 2])
print(r.degrees_of_freedom)
```

`weightings=` gives the Wilcoxon, Tarone-Ware, Peto and Fleming-Harrington versions.

## Cox proportional hazards

```python
X = [[0.0], [1.0], [0.5], [2.0], [1.5], [0.2]]
cph = mojolearn.CoxPHFitter().fit(X, [5, 3, 6, 2, 4, 8], [1, 1, 0, 1, 1, 0])
print(cph.params_, cph.hazard_ratios_)
print(cph.summary["p"])
curves = cph.predict_survival_function(X)     # one row per time, one column per subject
```

The coefficients maximize the partial likelihood with Efron's handling of ties (`ties="breslow"` for
Breslow's). `penalizer=` and `l1_ratio=` add a ridge, lasso or elastic-net penalty; `fit(strata=...)` gives
each stratum its own baseline hazard; `fit(robust=True)` gives sandwich standard errors. The model fits
on the GPU or the CPU, with the same result on both.

`compute_residuals` gives lifelines' residuals of the training data, passed again as at fit:

```python
durations, events = [5, 3, 6, 2, 4, 8], [1, 1, 0, 1, 1, 0]
table, index = cph.compute_residuals(X, durations, "martingale", events)   # duration, event, residual
dfbeta, index = cph.compute_residuals(X, durations, "delta_beta", events)  # one column per covariate
```

`kind` is `"martingale"`, `"deviance"`, `"score"`, `"schoenfeld"`, `"scaled_schoenfeld"` or `"delta_beta"`. The
rows come in lifelines' order (stratum, then duration, censored subjects first at a tied duration) and `index`
gives each row's position in `X`; the Schoenfeld kinds return the rows with an event only. Pass `strata=`,
`weights=` and `entry=` as at fit.

## Random survival forest

```python
y = [[1, 5], [1, 3], [0, 6], [1, 2], [1, 4], [0, 8]]            # (event, time) per subject
rsf = mojolearn.survx.RandomSurvivalForest(n_estimators=50, oob_score=True, random_state=0).fit(X, y)
print(rsf.oob_score_)                                          # concordance of the out-of-bag risks
risk = rsf.predict(X)
```

The trees are grown with the log-rank splitting rule, as `scikit-survival`. With `oob_score=True` the fit also
sets `oob_prediction_`, each subject's risk averaged over the trees whose bootstrap sample left it out, and
`oob_score_`, Harrell's concordance index of those risks with the training data.

## Survival metrics

```python
import numpy as np

train = (np.array([True, False, True, True, False, True]), np.array([2.0, 3.0, 4.0, 5.0, 6.0, 8.0]))
test = (np.array([True, True, False, True]), np.array([2.5, 3.5, 4.5, 5.5]))
risk = [0.9, 0.6, 0.4, 0.2]

cindex = mojolearn.concordance_index_censored(test[0], test[1], risk)[0]
uno = mojolearn.concordance_index_ipcw(train, test, risk)[0]
auc, mean_auc = mojolearn.cumulative_dynamic_auc(train, test, risk, [3.0, 4.0, 5.0])
```

`concordance_index` takes predicted survival times (higher means later), as `lifelines`; the
`scikit-survival` metrics take risks (higher means earlier). The training data's censoring distribution
weights the IPCW metrics, the AUC and the Brier scores.

## Reproducibility

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs. See
[Numeric modes](numeric_modes.md).
