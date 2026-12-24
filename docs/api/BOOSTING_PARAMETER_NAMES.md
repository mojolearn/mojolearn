# CatBoost, XGBoost and LightGBM parameter names

<!-- First written from the old Python package's parameter-name table by a generator deleted 2026-12-08
(recoverable at 78147d0095). The table the product applies is the core's: src/core/gbdt_schema.mojo
`_alias_row`. Edit this page and that table together. -->

`GradientBoosting`, `GradientBoostingClassifier` and `GradientBoostingRegressor` accept the
parameter names of CatBoost, XGBoost and LightGBM wherever the name means the same thing as one
of their own parameters. The value is stored under Mojolearn's name, and `get_params` reports
that name, so a model built with `iterations=500` reports `n_estimators=500`.

- A name is accepted in the constructor and in `set_params`, and nowhere else.
- Giving two names for one parameter with different values raises `ValueError`.
- A name that means something different in another library raises `ValueError` and names the
  parameter to use instead. It is never mapped.
- A name is accepted only by a class that has the parameter it stands for (the loss and
  categorical names only by `GradientBoosting`).

## Accepted names

| Name | Mojolearn parameter | Used by |
| --- | --- | --- |
| `bin_construct_sample_cnt` | `border_build_max_samples` | LightGBM |
| `subsample_for_bin` | `border_build_max_samples` | LightGBM |
| `cat_column` | `cat_features` | LightGBM |
| `cat_feature` | `cat_features` | LightGBM |
| `categorical_column` | `cat_features` | LightGBM |
| `categorical_feature` | `cat_features` | LightGBM |
| `categorical_features` | `cat_features` | LightGBM |
| `device_type` | `device` | LightGBM |
| `colsample_bytree` | `feature_fraction` | XGBoost, LightGBM |
| `sub_feature` | `feature_fraction` | LightGBM |
| `l2_regularization` | `l2_leaf_reg` | LightGBM |
| `lambda` | `l2_leaf_reg` | XGBoost, LightGBM |
| `lambda_l2` | `l2_leaf_reg` | LightGBM |
| `reg_lambda` | `l2_leaf_reg` | CatBoost, XGBoost, LightGBM |
| `eta` | `learning_rate` | CatBoost, XGBoost |
| `shrinkage_rate` | `learning_rate` | LightGBM |
| `loss_function` | `loss` | CatBoost |
| `objective` | `loss` | CatBoost, XGBoost, LightGBM |
| `depth` | `max_depth` | CatBoost |
| `max_leaf` | `max_leaves` | LightGBM |
| `max_leaf_nodes` | `max_leaves` | LightGBM |
| `num_leaves` | `max_leaves` | CatBoost, LightGBM |
| `min_child_weight` | `min_child_hessian` | XGBoost, LightGBM |
| `min_hessian` | `min_child_hessian` | LightGBM |
| `min_sum_hessian` | `min_child_hessian` | LightGBM |
| `min_sum_hessian_in_leaf` | `min_child_hessian` | LightGBM |
| `min_sum_hessian_per_leaf` | `min_child_hessian` | LightGBM |
| `iterations` | `n_estimators` | CatBoost |
| `max_iter` | `n_estimators` | LightGBM |
| `n_iter` | `n_estimators` | LightGBM |
| `nrounds` | `n_estimators` | LightGBM |
| `num_boost_round` | `n_estimators` | CatBoost, XGBoost, LightGBM |
| `num_iteration` | `n_estimators` | LightGBM |
| `num_iterations` | `n_estimators` | LightGBM |
| `num_round` | `n_estimators` | LightGBM |
| `num_rounds` | `n_estimators` | LightGBM |
| `num_tree` | `n_estimators` | LightGBM |
| `num_trees` | `n_estimators` | CatBoost, LightGBM |
| `od_pval` | `od_pvalue` | CatBoost |
| `random_seed` | `random_state` | CatBoost, LightGBM |
| `seed` | `random_state` | XGBoost, LightGBM |
| `bagging_fraction` | `subsample` | LightGBM |
| `sub_row` | `subsample` | LightGBM |

## Refused names

| Name | Use instead | Why |
| --- | --- | --- |
| `boost` (LightGBM) | `boosting_type` | LightGBM's boost picks gbdt, dart, goss or rf; boosting_type here is CatBoost's 'Plain' or 'Ordered' (LightGBM's gbdt is 'Plain') |
| `boosting` (LightGBM) | `boosting_type` | LightGBM's boosting picks gbdt, dart, goss or rf; boosting_type here is CatBoost's 'Plain' or 'Ordered' (LightGBM's gbdt is 'Plain') |
| `max_bin` (CatBoost, XGBoost, LightGBM) | `border_count` | max_bin counts bins in XGBoost and LightGBM but split borders in CatBoost; use border_count, the number of split borders per numeric feature |
| `auto_class_weights` (CatBoost) | `class_weights` | auto_class_weights computes weights; use class_weights, one weight per class in label order |
| `class_weight` (LightGBM) | `class_weights` | LightGBM's class_weight takes a dict or 'balanced'; use class_weights, one weight per class in label order |
| `scale_pos_weight` (XGBoost, LightGBM) | `class_weights` | scale_pos_weight weights the positive class only; use class_weights=[1.0, <weight>] for two classes |
| `task_type` (CatBoost) | `device` | CatBoost's task_type takes 'CPU' or 'GPU'; use device='cpu' or device='gpu' |
| `colsample_bylevel` (CatBoost, XGBoost) | `feature_fraction` | colsample_bylevel samples features per level; use feature_fraction, which samples features once per tree |
| `colsample_bynode` (XGBoost) | `feature_fraction` | colsample_bynode samples features per node; use feature_fraction, which samples features once per tree |
| `feature_fraction_bynode` (LightGBM) | `feature_fraction` | feature_fraction_bynode samples features per node; use feature_fraction, which samples features once per tree |
| `rsm` (CatBoost) | `feature_fraction` | CatBoost's rsm samples features at each split; use feature_fraction, which samples features once per tree |
| `min_child_samples` (CatBoost, LightGBM) | `min_data_in_leaf` | min_child_samples bounds each child's rows in LightGBM; use min_data_in_leaf, CatBoost's meaning: a leaf with fewer than that many rows is not split |
| `min_data` (LightGBM) | `min_data_in_leaf` | LightGBM's min_data bounds each child's rows; use min_data_in_leaf, CatBoost's meaning: a leaf with fewer than that many rows is not split |
| `min_data_per_leaf` (LightGBM) | `min_data_in_leaf` | LightGBM's min_data_per_leaf bounds each child's rows; use min_data_in_leaf, CatBoost's meaning: a leaf with fewer than that many rows is not split |
| `min_samples_leaf` (LightGBM) | `min_data_in_leaf` | LightGBM's min_samples_leaf bounds each child's rows; use min_data_in_leaf, CatBoost's meaning: a leaf with fewer than that many rows is not split |
| `gamma` (XGBoost) | `min_split_gain` | XGBoost's gamma is a loss reduction; use min_split_gain, whose units follow score_function |
| `min_gain_split` (LightGBM) | `min_split_gain` | LightGBM's min_gain_split is a loss reduction; use min_split_gain, whose units follow score_function |
| `min_gain_to_split` (LightGBM) | `min_split_gain` | LightGBM's min_gain_to_split is a loss reduction; use min_split_gain, whose units follow score_function |
| `min_split_loss` (XGBoost) | `min_split_gain` | XGBoost's min_split_loss is a loss reduction; use min_split_gain, whose units follow score_function |
| `early_stopping` (LightGBM) | `od_wait` | early stopping here is the overfitting detector: use od_type='Iter' and od_wait=<rounds>, with eval_set in fit |
| `early_stopping_round` (LightGBM) | `od_wait` | early stopping here is the overfitting detector: use od_type='Iter' and od_wait=<rounds>, with eval_set in fit |
| `early_stopping_rounds` (CatBoost, XGBoost, LightGBM) | `od_wait` | early stopping here is the overfitting detector: use od_type='Iter' and od_wait=<rounds>, with eval_set in fit |
| `n_iter_no_change` (LightGBM) | `od_wait` | early stopping here is the overfitting detector: use od_type='Iter' and od_wait=<rounds>, with eval_set in fit |
| `max_cat_to_onehot` (XGBoost, LightGBM) | `one_hot_features` | max_cat_to_onehot is a cardinality threshold; use one_hot_features, the column indices to one-hot encode |
| `one_hot_max_size` (CatBoost) | `one_hot_features` | one_hot_max_size is a cardinality threshold; use one_hot_features, the column indices to one-hot encode |

## Same name, other values

These are Mojolearn's own parameter names, so they are taken as given; values from another
library's vocabulary raise `ValueError`.

| Name | Other library | Values |
| --- | --- | --- |
| `boosting_type` | LightGBM | LightGBM's 'gbdt', 'dart', 'goss' or 'rf'; here CatBoost's 'Plain' or 'Ordered' |
| `grow_policy` | XGBoost | XGBoost's 'depthwise' or 'lossguide'; here CatBoost's 'SymmetricTree', 'Depthwise' or 'Lossguide' |
| `min_data_in_leaf` | LightGBM | LightGBM bounds each child's rows; here a leaf with fewer than that many rows is not split (CatBoost) |
| `device` | XGBoost, LightGBM | 'cuda' is refused; here None, 'gpu' or 'cpu' |
