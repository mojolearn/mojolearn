# CatBoost, XGBoost and LightGBM parameter names

<!-- The table the product applies is the schema's: src/core/schema/gbdt.json, each parameter's "aliases" and
GradientBoosting's "refused_names". Edit this page and those rows together. -->

`GradientBoosting` takes CatBoost's parameter names, and CatBoost's order for the first four:
`iterations`, `learning_rate`, `depth`, `l2_leaf_reg`; every other parameter is given by name. It
also accepts the other names CatBoost, XGBoost and LightGBM use, wherever the name means the same
thing. The value is stored under CatBoost's name, and `get_params` reports that name, so a model
built with `n_estimators=500` reports `iterations=500`.

- A name is accepted in the constructor, in `set_params` and as a key of a search's grid.
- Giving two names of one parameter raises `ValueError`, whatever the values. (In the constructor, a
  parameter's own name at its default value counts as not given: `iterations=1000, n_estimators=8`
  is 8 trees.)
- Every language takes these names. A typed parameter, such as a struct field or a builder's setter,
  has CatBoost's name only; the other names go through the language's open keywords: `**kwargs` in
  Python, `...` in R, keywords in Julia, name-value pairs in MATLAB, `Params::kwargs` in C++, `set`
  in Rust, `Set` in Go, `make` in Lean, and `kwargs_keys` with `kwargs_values` in Mojo.
- A name that means something different in another library raises `ValueError` and names the
  parameter to use instead. It is never mapped.
- `OrderedRMSE` accepts `num_boost_round`, `n_estimators` and `num_trees` for `iterations`,
  `max_depth` for `depth`, `eta` for `learning_rate` and `reg_lambda` for `l2_leaf_reg`.
  `ExperimentalTwoLevelFeatureFreq` accepts `random_state` for `random_seed`, `eta` and
  `reg_lambda`.
- `GradientBoostingClassifier`, `GradientBoostingRegressor` and the `HistGradientBoosting` pair take
  scikit-learn's parameters, which have no other names.

## Accepted names

| Name | Parameter | Used by |
| --- | --- | --- |
| `max_iter` | `iterations` | LightGBM |
| `n_estimators` | `iterations` | CatBoost, XGBoost, LightGBM |
| `n_iter` | `iterations` | LightGBM |
| `nrounds` | `iterations` | LightGBM |
| `num_boost_round` | `iterations` | CatBoost, XGBoost, LightGBM |
| `num_iteration` | `iterations` | LightGBM |
| `num_iterations` | `iterations` | LightGBM |
| `num_round` | `iterations` | LightGBM |
| `num_rounds` | `iterations` | LightGBM |
| `num_tree` | `iterations` | LightGBM |
| `num_trees` | `iterations` | CatBoost, LightGBM |
| `eta` | `learning_rate` | CatBoost, XGBoost |
| `shrinkage_rate` | `learning_rate` | LightGBM |
| `max_depth` | `depth` | CatBoost, XGBoost, LightGBM |
| `l2_regularization` | `l2_leaf_reg` | LightGBM |
| `lambda` | `l2_leaf_reg` | XGBoost, LightGBM |
| `lambda_l2` | `l2_leaf_reg` | LightGBM |
| `reg_lambda` | `l2_leaf_reg` | CatBoost, XGBoost, LightGBM |
| `objective` | `loss_function` | CatBoost, XGBoost, LightGBM |
| `random_state` | `random_seed` | CatBoost, XGBoost, LightGBM |
| `seed` | `random_seed` | XGBoost, LightGBM |
| `colsample_bylevel` | `rsm` | CatBoost |
| `max_leaf` | `max_leaves` | LightGBM |
| `max_leaf_nodes` | `max_leaves` | LightGBM |
| `num_leaves` | `max_leaves` | CatBoost, LightGBM |
| `min_child_samples` | `min_data_in_leaf` | CatBoost |
| `bagging_fraction` | `subsample` | LightGBM |
| `sub_row` | `subsample` | LightGBM |
| `od_pval` | `od_pvalue` | CatBoost |
| `cat_column` | `cat_features` | LightGBM |
| `cat_feature` | `cat_features` | LightGBM |
| `categorical_column` | `cat_features` | LightGBM |
| `categorical_feature` | `cat_features` | LightGBM |
| `categorical_features` | `cat_features` | LightGBM |
| `colsample_bytree` | `feature_fraction` | XGBoost, LightGBM |
| `sub_feature` | `feature_fraction` | LightGBM |
| `min_hessian` | `min_child_weight` | LightGBM |
| `min_sum_hessian` | `min_child_weight` | LightGBM |
| `min_sum_hessian_in_leaf` | `min_child_weight` | LightGBM |
| `min_sum_hessian_per_leaf` | `min_child_weight` | LightGBM |
| `l1_regularization` | `reg_alpha` | LightGBM |
| `lambda_l1` | `reg_alpha` | LightGBM |
| `max_leaf_output` | `max_delta_step` | LightGBM |
| `max_tree_output` | `max_delta_step` | LightGBM |
| `mc` | `monotone_constraints` | LightGBM |
| `monotone_constraint` | `monotone_constraints` | LightGBM |
| `monotonic_cst` | `monotone_constraints` | LightGBM |
| `mc_method` | `monotone_constraints_method` | LightGBM |
| `monotone_constraining_method` | `monotone_constraints_method` | LightGBM |
| `mc_penalty` | `monotone_penalty` | LightGBM |
| `monotone_splits_penalty` | `monotone_penalty` | LightGBM |
| `ms_penalty` | `monotone_penalty` | LightGBM |
| `bin_construct_sample_cnt` | `border_build_max_samples` | LightGBM |
| `subsample_for_bin` | `border_build_max_samples` | LightGBM |
| `device_type` | `device` | LightGBM |

## The loss and its parameters

`loss_function` is written as CatBoost writes it: the loss's name, then its parameters after a
colon, for example `loss_function="Quantile:alpha=0.3"`.

| Loss | Parameter | Rule |
| --- | --- | --- |
| `Quantile`, `LogLinQuantile` | `alpha` | 0.5 when not written |
| `Expectile` | `alpha` | must be written |
| `Lq` | `q` | must be written, at least 1 |
| `Huber` | `delta` | must be written |
| `Tweedie` | `variance_power` | must be written, above 1 and below 2 |
| `Logloss` | `border` | 0.5 when not written |

A parameter the loss does not have raises `ValueError`.

## Refused names

| Name | Use instead | Why |
| --- | --- | --- |
| `boost`, `boosting` (LightGBM) | `boosting_type` | LightGBM's name picks gbdt, dart, goss or rf; `boosting_type` here is CatBoost's 'Plain' or 'Ordered' (LightGBM's gbdt is 'Plain') |
| `max_bin` (CatBoost, XGBoost, LightGBM) | `border_count` | it counts bins in XGBoost and LightGBM but split borders in CatBoost; `border_count` is the number of split borders per numeric feature |
| `auto_class_weights` (CatBoost) | `class_weights` | it computes weights; `class_weights` is one weight per class in label order |
| `class_weight` (LightGBM) | `class_weights` | it takes a dict or 'balanced'; `class_weights` is one weight per class in label order |
| `is_unbalance`, `unbalance`, `unbalanced_sets` (LightGBM) | `scale_pos_weight` | they compute the weight from the labels; give `scale_pos_weight` the weight itself |
| `alpha` (XGBoost, LightGBM) | `reg_alpha`, or the loss's own parameter in `loss_function` | it is the L1 penalty in XGBoost and the Huber and quantile level in LightGBM |
| `task_type` (CatBoost) | `device` | it takes 'CPU' or 'GPU'; use `device="cpu"` or `device="gpu"` |
| `colsample_bynode` (XGBoost), `feature_fraction_bynode` (LightGBM) | `feature_fraction` | they sample features per node; `feature_fraction` samples features once per tree |
| `min_data`, `min_data_per_leaf`, `min_samples_leaf` (LightGBM) | `min_data_in_leaf` | they bound each child's rows; `min_data_in_leaf` has CatBoost's meaning: a leaf with fewer than that many rows is not split |
| `gamma`, `min_split_loss` (XGBoost), `min_gain_split`, `min_gain_to_split` (LightGBM) | `min_split_gain` | they are a loss reduction; the units of `min_split_gain` follow `score_function` |
| `early_stopping`, `early_stopping_round`, `n_iter_no_change` (LightGBM), `early_stopping_rounds` (CatBoost, XGBoost, LightGBM) | `od_wait` | early stopping here is the overfitting detector: use `od_type="Iter"` and `od_wait=<rounds>`, with `eval_set` in `fit` |
| `max_cat_to_onehot` (XGBoost, LightGBM), `one_hot_max_size` (CatBoost) | `one_hot_features` | they are a cardinality threshold; `one_hot_features` is the column indices to one-hot encode |

## Same name, other values

These are `GradientBoosting`'s own parameter names, so they are taken as given; values from another
library's vocabulary raise `ValueError`.

| Name | Other library | Values |
| --- | --- | --- |
| `boosting_type` | LightGBM | LightGBM's 'gbdt', 'dart', 'goss' or 'rf'; here CatBoost's 'Plain' or 'Ordered' |
| `grow_policy` | XGBoost | XGBoost's 'depthwise' or 'lossguide'; here CatBoost's 'SymmetricTree', 'Depthwise' or 'Lossguide' |
| `min_data_in_leaf` | LightGBM | LightGBM bounds each child's rows; here a leaf with fewer than that many rows is not split (CatBoost) |
| `device` | XGBoost, LightGBM | 'cuda' is refused; here None, 'gpu' or 'cpu' |
