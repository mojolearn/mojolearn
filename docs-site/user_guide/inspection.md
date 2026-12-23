# Inspecting a fitted model

`mojolearn.inspection` asks a fitted estimator questions about its features. Both functions call the estimator's
own predict (or predict_proba, decision_function) on blocks of rows, batched into few calls, so they run where the
estimator runs; for trees, partial dependence can read the fitted model itself. In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

## Permutation importance

`permutation_importance` scores the estimator on X and y, then again with one column's rows shuffled, `n_repeats`
times per column; a column's importance is how much the score drops.

```python
from mojolearn import RandomForestRegressor
from mojolearn.inspection import permutation_importance

model = RandomForestRegressor(random_state=0).fit(X_train, y_train)
result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=0)
result["importances_mean"], result["importances_std"]   # one value per column
result["importances"]                                    # (n_features, n_repeats)
```

`scoring` is a scorer name or a `make_scorer` specification; `None` uses the estimator's own `score`.
`max_samples` scores each shuffle on a drawn subset of the rows. The shuffles come from Mojolearn's own random
stream: the same on every device, different from scikit-learn's for the same `random_state`.

## Partial dependence

`partial_dependence` sets one or two feature columns to each point of a grid and averages the estimator's response
over the rows: how the prediction moves with those features, the others as they are in X.

```python
from mojolearn.inspection import partial_dependence

pd = partial_dependence(model, X, [0], grid_resolution=20)
pd["grid_values"][0]          # the feature's grid
pd["average"]                 # (n_outputs, 20)
pd = partial_dependence(model, X, [0, 1], kind="both")
pd["individual"]              # (n_outputs, n_samples, len(grid 0), len(grid 1))
```

A feature's grid is its unique values when it has fewer than `grid_resolution` of them or is listed in
`categorical_features`; otherwise `grid_resolution` evenly spaced values between the `percentiles` of the column.
For a classifier the response is `predict_proba` (the second class's column for two classes) or
`decision_function`; for a regressor it is `predict`.

`method='brute'` averages the estimator's response over the rows. `method='recursion'` reads the answer from the
fitted trees instead, much faster: at a split on another feature both sides count, each by its share of the training
rows. It is for `DecisionTreeRegressor`, `ExtraTreeRegressor`, `RandomForestRegressor`, `GradientBoostingClassifier`,
`GradientBoostingRegressor`, `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor`, with
`kind='average'` and no `sample_weight`. For a boosting model it is the raw score without the constant the boosting
starts from. `method='auto'` picks `'recursion'` where it applies, as scikit-learn does.
