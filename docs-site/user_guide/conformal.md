# Conformal prediction

Conformal prediction turns the predictions of any model into intervals (regression) or sets of classes
(classification) that cover the truth with a chosen probability, using held-out rows to measure how wrong
the model usually is. The names follow MAPIE.

| You have | Use |
|---|---|
| Predictions on a held-out set, regression | `split_conformal_interval`, or `SplitConformalRegressor` around an estimator |
| Class probabilities on a held-out set | `split_conformal_set`, or `SplitConformalClassifier` |
| No rows to spare for a held-out set | `conformal_folds` and `cross_conformal_interval`, or `CrossConformalRegressor` (CV+, jackknife+) |
| A lower and an upper quantile model | `conformalized_quantile_interval`, or `ConformalizedQuantileRegressor` |
| A time series whose errors drift | `adaptive_conformal_interval` |
| Intervals or sets to judge | `regression_coverage_score`, `regression_mean_width_score`, `classification_coverage_score`, `classification_mean_width_score` |

The functions are in the `mojolearn.conformal` module; the classes are also top-level names.

## From predictions to an interval

`split_conformal_interval` needs three arrays: the predictions to put an interval around, and the targets
and predictions of the held-out (conformalization) rows.

```python
import numpy as np
from mojolearn import conformal

y_conformalize = np.array([1.0, 2.0, 3.0, 4.0])        # held-out targets
y_pred_conformalize = np.array([1.5, 2.0, 2.0, 5.0])   # the model's predictions for them
y_pred = np.array([10.0])                              # a new prediction

intervals = conformal.split_conformal_interval(
    y_pred, y_conformalize, y_pred_conformalize, confidence_level=0.5)
print(intervals[:, 0, 0], intervals[:, 1, 0])   # [9.] [11.]
```

`intervals` has the shape (rows, 2, confidence levels): `[:, 0, :]` holds the lower and `[:, 1, :]` the upper
bounds.

The held-out errors are 0.5, 0, 1 and 1. At `confidence_level=0.5` the third smallest of them, 1, is the
half-width, so the interval around 10 is 9 to 11. `conformity_score="residual_normalized"` scales the
errors by `sigma=` and `sigma_conformalize=`, an estimate of each row's spread. `SplitConformalRegressor` takes the
same word and makes that estimate itself, from a part of the conformalization rows.

## Around an estimator

The classes do the same work around a regressor or classifier, with MAPIE's three steps.

```python
import mojolearn

model = mojolearn.SplitConformalRegressor(mojolearn.Ridge(), confidence_level=0.9, prefit=False)
model.fit(X_train, y_train)                          # fit the regressor
model.conformalize(X_conformalize, y_conformalize)   # measure its errors on held-out rows
y_pred, y_pred_intervals = model.predict_interval(X_test)
print(y_pred_intervals[:, 0, 0], y_pred_intervals[:, 1, 0])   # lower and upper bounds
```

`predict_interval` returns MAPIE's pair: the predictions and the intervals, shaped (rows, 2, confidence levels).

With `prefit=True` (the default) the regressor you pass is already fitted and `fit` is skipped.
`CrossConformalRegressor.fit_conformalize(X, y)` replaces the first two steps with cross-validation, so
every row serves both to fit and to conformalize.
