# Causal inference and uplift

Mojolearn estimates treatment effects from observational or experimental data. The names follow `causalml`
and `econml`: a propensity model, estimators of the average effect, meta-learners for the effect of each
row, and the curves that judge a ranking by predicted uplift.

| Question | Use |
|---|---|
| How likely is each row to be treated? | `LogisticRegressionPropensityModel`, `compute_propensity_score` |
| Do the treated and control rows overlap? | `overlap_diagnostics`, `trim_propensity` |
| What is the average effect? | `IPWEstimator` (inverse probability weighting), `DRLearner` (doubly robust), `NearestNeighborMatch` |
| What is the effect for each row? | `SLearner`, `TLearner`, `XLearner`, `DRLearner` |
| How good is a ranking by predicted uplift? | `uplift_curve`, `qini_curve`, `uplift_auc_score`, `qini_auc_score` |

The functions are in the `mojolearn.causal` module (`mojolearn.causal.uplift_curve`, ...).

## Uplift and Qini curves

`uplift_curve` orders the rows by predicted uplift, highest first, and returns the cumulative gain after
each row: the difference between the treated and the control response rates so far, times the number of
rows taken.

```python
import numpy as np
import mojolearn

y_true = np.array([1.0, 0.0, 1.0, 0.0])      # the outcome of each row
uplift = np.array([0.9, 0.8, 0.7, 0.6])      # the predicted uplift of each row
treatment = np.array([1, 1, 0, 0])           # 1 where the row was treated

x, y = mojolearn.causal.uplift_curve(y_true, uplift, treatment)
print(x)   # [0. 1. 2. 3. 4.]
print(y)   # [ 0.   1.   1.  -1.5  0. ]
```

`qini_curve` takes the same arguments. `perfect_uplift_curve` and `perfect_qini_curve` give the curve of
the best possible ranking for the same outcomes, and `uplift_auc_score` and `qini_auc_score` divide the
area under a ranking's curve by the area under the perfect one.

## Propensity scores and overlap

`compute_propensity_score` fits a logistic regression of the treatment on the covariates and returns each
row's probability of treatment. `overlap_diagnostics` summarizes a score (its range, the common support,
the rows outside it, the effective sample size), and `trim_propensity` marks the rows inside a trimming
band. `IPWEstimator(estimand="ate").fit(X, treatment, y)` weights the outcomes by the inverse of the
propensity; give it a `propensity_model=`, or scores you already have as `fit(..., p=scores)`, and read
the interval of its estimate with `conf_int()`. `NearestNeighborMatch` pairs treated and control rows on a
score, within a caliper.

## Effects per row

The meta-learners wrap outcome models you choose. `SLearner` fits one model with the treatment as a
feature, `TLearner` one model per arm, and `XLearner` adds imputed effects blended by a propensity model.
`DRLearner` combines outcome and propensity models with cross-fitting. An outcome model is any regressor and a
propensity model any classifier with `predict_proba`, a `Pipeline` or a `GridSearchCV` included. Each follows `econml`:
`fit(Y, T, X=X)`, then `effect(X)` for the effect of each row and `ate(X)` for their average.
`fit(Y, T, X=X, inference="bootstrap")` also fits the learner on `n_bootstrap_samples` (100) resamples of the
rows, after which `effect_interval(X)` and `ate_interval(X)` return confidence intervals. The resampling is
seeded, so the intervals repeat.

`SLearner` and `DRLearner` can also be fitted without `X`, for one effect of the whole sample: `SLearner().fit(Y, T)`
and `DRLearner().fit(Y, T, W=W)`, then `effect()`.

The treatment may have more than two values. The smallest is the control, or `categories` lists the values with
the control's first; `effect(X, T0=1, T1=2)` is then the effect of treatment 2 over treatment 1.
