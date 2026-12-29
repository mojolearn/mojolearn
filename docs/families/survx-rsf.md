# Random survival forests in the survx family (lane nf-portfolio-rsf, 2026-12-01)

Plan row "Random survival forests" of `~/CascadeProjects/mlsys/FUTURE_FAMILIES_PLAN.md` ("CPU and GPU"; growth of a
one-bit difference: "flips a decision: split ties"; reuses: forests). Release family `survx` (the survx family's
other estimators are in `docs/families/survx.md`); public name `mojolearn.survx.RandomSurvivalForest`; bindings
`_mojolearn_x_survx_rsf` (GPU) and `_mojolearn_x_survx_rsf_host` (CPU column); table "mojolearn.survx_rsf.v3"
(`src/survx/rsf_words.mojo`).

## Method

| public name | reference | method | columns |
|---|---|---|---|
| `RandomSurvivalForest(...).fit(X, y)` | scikit-survival `RandomSurvivalForest` (0.23: n_estimators, max_depth, min_samples_split 6, min_samples_leaf 3, max_features 'sqrt', bootstrap, max_samples, random_state) | trees grown by the random forest's builder with the log-rank split rule over quantile bins (`n_bins`, default 128) | GPU: the forest's device builder (`fit_forest[RsfObjective]`); CPU: the forest's host builder with its log-rank branch; leaf curves one thread / task per node |
| `predict(X)`, `predict_cumulative_hazard_function(X)`, `predict_survival_function(X)` | the same (`return_array=True`) | each row walks every tree; the leaves' Nelson-Aalen and Kaplan-Meier curves averaged in tree order; the risk is the summed hazard | GPU: one thread per row; CPU: chunks of rows; same body (`rsf_predict_row`) |

`y` is scikit-survival's structured array (event, time). The curves are given at `unique_times_`, the distinct
event times. Everything is float32.

## How the forest builder is reused (no second builder)

The random forest's device builder takes its split rule as a type (`ObjectiveLike`). `src/survx/rsf_objective.mojo`
(the one interface file) is that type for survival: the classification objective over class codes
`2 * slot + event` (slot = the number of event times <= the subject's time), whose per-class histogram is exactly the
per-time event and censoring counts of each side of a split; its gain is replaced by the log-rank statistic, and
its leaf vector (the class shares) is turned into the leaf's curves. The bins, quantile thresholds, level-wise node
batches, column sampling, bootstrap streams (`src/core/philox.mojo`, per tree) and the pinned split order are the
forest's own, unchanged. The CPU column is the forest's host builder (`src/ensemble/host/rf_oracle.mojo`, node for node
the device builder) with one branch (`RF_LOGRANK`, `_node_best_split`) that calls the
same statistic body (`rsf_host_logrank_gain` over `rsf_lr_step`).

## The pinned decisions (the family's rows for the paper's hazards table)

| row | decision | what is pinned |
|---|---|---|
| G1 | event-time grid | event times sorted by (time, index), deduplicated by exact equality |
| G2 | slot | the number of grid times <= t (binary search); code 2 slot + event |
| F1 | log-rank fold | slots from the last down, at-risk counts added first; O - E as dL - d (nL / n); variance ((d r)(1 - r))(n - d) / (n - 1) when n > 1 |
| F2 | statistic | abs(sum) / sqrt(variance) when the variance is > 0, else the split is rejected |
| F3 | split choice | statistic > min_impurity_decrease, both children >= min_samples_leaf; the forest's total order (higher statistic, then its feature tie-break, the range midpoint) |
| F4 | leaf curves | at-risk folded from the last slot; h = d / n (0 when n is not > 0); H += h, S *= (1 - h), ascending |
| F5 | walk | ftz(x) <= threshold goes left (equality left) |
| F8 | a NaN in x | a missing value, by scikit-survival's stated rule: each threshold is scored with the node's missing rows right, then left; the node stores the better side, or its child with more training rows when it held none; the walk of rows that hold a NaN follows it, for a forest whose fit held none too (the child with more training rows, from the row counts the fit keeps); a prediction reads x once to find one, and finite rows are walked by the plain compare |
| F6 | ensemble | sum over trees in tree order, times 1 / n_trees (one division); risk the ascending sum over the event times |

Growth of a one-bit difference: a flipped split (F2, F3) changes a tree's whole subtree; the curves (F4) and the
average (F6) carry a one-bit difference to the last bit only. The split ties are the forest's pinned order, which is
why the statistic's fold order is pinned.

## Digest

`RandomSurvivalForest` takes `digest_` and `training_digest_` from `CheckMixin` (`python/mojolearn/_mode.py`). Rule 3
of `_digest_fields.py` hashes `unique_times_` and `n_features_in_`; the registration adds the private fitted arrays
(`_offsets`, `_colid`, `_quesval`, `_left`, `_curves`, `_slots`) to `EXTRA_BY_NAME`, so the digest covers every
array the predictions read.

## Comparison owed (not run)

scikit-survival 0.23 `RandomSurvivalForest(n_estimators=100, min_samples_split=6, min_samples_leaf=3,
max_features="sqrt", bootstrap=True, random_state=0, low_memory=False)` on the GBSG2, WHAS500 and veterans datasets
(numerical features): Harrell's concordance of `predict` on a held-out split (within 0.01), the integrated Brier
score of `predict_survival_function` at the test times, and fit and predict time. Settings to pin: the same
n_estimators, depth, leaf and split sizes, max_features; expected differences: the thresholds come from `n_bins`
quantiles (scikit-survival tries every midpoint; set `n_bins=1024` for the closest comparison), the random streams
differ, and float32.

## Left

- Gradient-boosted survival (the plan row's second method), case weights, `low_memory=True`, the out-of-bag
  concordance (`oob_score`), and step-function objects for `return_array=False`.
