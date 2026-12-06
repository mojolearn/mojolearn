# Using Mojolearn with tidymodels

Mojolearn adds an engine named `"mojolearn"` to parsnip, so a tidymodels model specification can be fitted by
Mojolearn's estimators, alone or inside a workflow with a recipe. parsnip is optional: installing Mojolearn installs
nothing from tidymodels, and the engine appears once both packages are loaded.

```r
library(mojolearn)
library(parsnip)

spec <- rand_forest(trees = 200, mtry = 2) |>
  set_engine("mojolearn", random_state = 1) |>
  set_mode("classification")

fitted <- fit(spec, Species ~ ., data = iris)
predict(fitted, iris)                  # .pred_class, a factor with the levels of Species
predict(fitted, iris, type = "prob")   # .pred_setosa, .pred_versicolor, .pred_virginica
```

`show_engines("rand_forest")` lists `mojolearn` for both modes. The fitted Mojolearn model is `fitted$fit`: every
Mojolearn method and `attribute()` work on it.

A fit through parsnip is the same fit as calling the estimator directly with the parameters in the table below:
the predictions are identical, bit for bit. The package runs on the core library it was installed against (the CPU
library by default; `mojolearn_column()` says which).

## Models, arguments and predictions

| parsnip model | mode | Mojolearn estimator | parsnip argument -> estimator parameter | prediction types |
|---|---|---|---|---|
| `rand_forest()` | classification | `random_forest_classifier()` | `trees` -> `n_estimators`; `mtry` -> `max_features` (a count of columns); `min_n` -> `min_samples_split` | `class`, `prob` |
| `rand_forest()` | regression | `random_forest_regressor()` | as above | `numeric` |
| `decision_tree()` | classification | `decision_tree_classifier()` | `tree_depth` -> `max_depth`; `min_n` -> `min_samples_split` | `class`, `prob` |
| `decision_tree()` | regression | `decision_tree_regressor()` | as above | `numeric` |
| `linear_reg()` | regression | `linear_regression()`, or `elastic_net()` when `penalty` or `mixture` is given | `penalty` -> `alpha`; `mixture` -> `l1_ratio` | `numeric` |
| `logistic_reg()` | classification | `logistic_regression()` | `penalty` -> `C = 1 / penalty` (`penalty = 0`: no penalty); `mixture` -> `penalty = "l2"` (0), `"l1"` (1) or `"elasticnet"` with `l1_ratio = mixture` | `class`, `prob` |
| `nearest_neighbor()` | classification | `k_neighbors_classifier()` | `neighbors` -> `n_neighbors`; `weight_func` -> `weights` (`"rectangular"` -> `"uniform"`, `"inv"` -> `"distance"`); `dist_power` -> `p` with `metric = "minkowski"` | `class`, `prob` |
| `nearest_neighbor()` | regression | `k_neighbors_regressor()` | as above | `numeric` |
| `svm_rbf()` | classification | `svc(kernel = "rbf")` | `cost` -> `C`; `rbf_sigma` -> `gamma` | `class`, `prob` (fit with `probability = TRUE`) |
| `svm_rbf()` | regression | `svr(kernel = "rbf")` | as above; `margin` -> `epsilon` | `numeric` |
| `svm_poly()` | classification | `svc(kernel = "poly")` | `cost` -> `C`; `degree` -> `degree`; `scale_factor` -> `gamma` | `class`, `prob` (fit with `probability = TRUE`) |
| `svm_poly()` | regression | `svr(kernel = "poly")` | as above; `margin` -> `epsilon` | `numeric` |
| `svm_linear()` | classification | `linear_svc()` | `cost` -> `C` | `class` |
| `svm_linear()` | regression | `linear_svr()` | `cost` -> `C`; `margin` -> `epsilon` | `numeric` |
| `mlp()` | classification | `mlp_classifier()` | `hidden_units` -> `hidden_layer_sizes`; `penalty` -> `alpha`; `epochs` -> `max_iter`; `learn_rate` -> `learning_rate_init`; `activation` -> `activation` (`"relu"`, `"tanh"`, `"sigmoid"` -> `"logistic"`, `"linear"` -> `"identity"`) | `class`, `prob` |
| `mlp()` | regression | `mlp_regressor()` | as above | `numeric` |

Notes on the arguments:

- An argument you leave unset takes the estimator's own default, the same default as in Python. For example
  `nearest_neighbor()` weighs neighbors uniformly, `svm_poly()` uses `coef0 = 0`, and `rand_forest()` grows 100
  trees, unless you say otherwise.
- `linear_reg(penalty, mixture)` minimizes the elastic-net objective `(1 / (2 n)) RSS + penalty * (mixture * |b|_1 +
  (1 - mixture) / 2 * |b|_2^2)`, the objective glmnet uses for the same `penalty` and `mixture`.
- `logistic_reg(penalty)` sets the inverse regularization strength `C` of a summed loss to `1 / penalty`. glmnet
  averages the loss over the rows instead, so glmnet's `penalty` corresponds to `n * penalty` here. The `l1` and
  elastic-net penalties are for two classes.
- `margin` is the width of the regression tube (`epsilon`) and is refused for a classifier.
- Arguments that are not in the table (for example `cost_complexity`, `dropout`, `stop_iter`) are not served by
  the engine. `boost_tree()` has no `mojolearn` engine.
- Every other parameter of the estimator is given to `set_engine()` by its own name, for example
  `set_engine("mojolearn", criterion = "entropy", max_depth = 8)`. A parsnip argument and its estimator spelling
  given together (`trees = 100` with `n_estimators = 200`) are refused.
- The tuning ranges of the arguments are parsnip's own (`dials::mtry()`, `dials::penalty()`, ...), so `tune` works
  with the engine as with any other.

## Predictors and outcomes

- With a formula (`fit(spec, y ~ ., data)`) or in a workflow, factor predictors are turned into indicator columns
  by parsnip (one column per level after the first), so the estimator receives numbers. With `fit_xy()`, give
  numeric predictors: a factor column is refused naming it (see
  [Fitting from a data frame or tibble](data_frames.md)).
- A classification outcome is a factor. Its levels come back exactly: `.pred_class` has the outcome's levels, and
  the probability columns are `.pred_<level>` in the order of the levels.
- `.pred_class` and `.pred` are in the row order of `new_data`.

## Seeds

The random estimators take their seed from `random_state`, given to `set_engine()`:
`set_engine("mojolearn", random_state = 42)`. A fit draws no random numbers from R's generator, so `set.seed()` does
not change it, and the same specification fitted twice on the same data gives the same model.

## A workflow with a recipe

```r
library(workflows)
library(recipes)

rec <- recipe(Species ~ ., data = iris) |>
  step_normalize(all_numeric_predictors())

wf <- workflow() |>
  add_recipe(rec) |>
  add_model(rand_forest(trees = 100) |> set_engine("mojolearn", random_state = 3) |> set_mode("classification"))

wf_fit <- fit(wf, data = iris)
predict(wf_fit, iris)
```

## `fit()` and tidymodels' `fit()`

Mojolearn and tidymodels both have a function called `fit()`. Either order of `library()` calls works: Mojolearn's
`fit()` hands a model specification or a workflow to tidymodels, and tidymodels' `fit()` fits a Mojolearn model.
