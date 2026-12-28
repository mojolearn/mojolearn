# Provenance of the absolute-error trees

What `criterion='absolute_error'` of `DecisionTreeRegressor`, `ExtraTreeRegressor`, `RandomForestRegressor` and
`ExtraTreesRegressor` was written from (`forest_absolute_body.mojo`, `forest_absolute_plan.mojo`,
`forest_absolute_host.mojo`, `forest_absolute_device.mojo`, `forest_absolute_export.mojo`, the two layouts' entries
`forest_absolute_rf_host.mojo` / `forest_absolute_rf_device.mojo` and `extratrees/absolute_error_host.mojo` /
`extratrees/absolute_error_device.mojo`). Every source is a public description of behaviour or of an algorithm. No
code of another library was copied or ported, and no Modular source was read (`docs/MODULAR_LICENSE_REVIEW.md`;
`AGENTS.md`, "Modular MAX licensing"). The arithmetic (exact integers in a fixed point), the parallel form (cells of
rows, weight and weight x target a leaf block of a node's rows kept in target order), the stages, the tie rules and
the random splitter's draw are Mojolearn's own and are stated in each file's module note.

| What | File | Source |
| --- | --- | --- |
| The meaning: a node's value is the weighted median, its impurity the weighted mean absolute deviation (the mean over the outputs), the mid-point when the cumulative weight is exactly half | `forest_absolute_body.mojo` | scikit-learn 1.9.1, `sklearn/tree/_criterion.pyx` class `MAE` (its docstring and comments, read for behaviour; BSD-3-Clause) and the User Guide's "Mathematical formulation" of the trees |
| The identity sum w abs(y - m) = (sum of w y above m - m x weight above) + (m x weight below - sum of w y below) | `forest_absolute_body.mojo` `abs_sad` | The pinball-loss identity as stated in the same docstring; elementary |
| Leaf rules, `min_impurity_decrease`, best-first `max_leaf_nodes`, the constraint's bounds, the search past `max_features` | `forest_absolute_plan.mojo` | scikit-learn 1.9.1, `sklearn/tree/_tree.pyx` and `_splitter.pyx` (behaviour: the documented parameters; BSD-3-Clause) |
| `criterion='friedman_mse'` fits `squared_error` with a FutureWarning; `'mse'` and `'mae'` are refused | `forest_member_run.mojo`, `core/member_notice_text.mojo`, the schemas | scikit-learn 1.9.1, `sklearn/tree/_classes.py` and `sklearn/ensemble/_forest.py` (the warning's words and the parameter check's words) |
| One uniform threshold a column between the node's least and greatest value | `forest_absolute_body.mojo` `abs_threshold` | P. Geurts, D. Ernst and L. Wehenkel, "Extremely randomized trees", *Machine Learning* 63 (2006), 3-42 |
| The hash of a node's words | `forest_absolute_body.mojo` `abs_mix` | The finalizer steps of MurmurHash3 (A. Appleby; public domain) |
| A node's order of the columns | `forest_absolute_plan.mojo` `abs_perm` | A balanced Feistel network walked back into its domain: J. Black and P. Rogaway, "Ciphers with arbitrary finite domains", CT-RSA 2002 |
| The stable radix sort and the scan of the stable partition | `forest_absolute_host.mojo`, `forest_absolute_device.mojo` | The least-significant-digit radix sort (D. E. Knuth, *The Art of Computer Programming*, volume 3, section 5.2.5) and this repository's own `core/stable_radix_sort.mojo` and `core/fast_radix_sort.mojo` |
| A row's bin among a column's split values | `forest_absolute_body.mojo` `abs_bin_of` | This repository's own forest binning (`ensemble/host/rf_oracle.mojo` `host_lower_bound`): a lower bound clamped to the last bin |

## What the installed reference answers (audit w1048a, 2026-12-28)

Run by the orchestrator on the installed scikit-learn 1.9.1 (behaviour only; the numbers are the tests'
`identity.absolute-error.tree-reference` and `tree-reference-weighted`, each also worked by hand in its note):

- `DecisionTreeRegressor(criterion='absolute_error', max_depth=1)` on `X = [[0], [1], [2], [3]]`, `y = [0, 1, 5, 9]`:
  `tree_.value = [3.0, 0.5, 7.0]`, `tree_.impurity = [3.25, 0.5, 2.0]`, threshold 1.5. So the median of an even node
  is the mean of its two middle values, the impurity is the mean of `|y - median|`, and of two splits with equal
  summed deviations (here `x <= 1` and `x <= 2`, both 5) the lower threshold is kept.
- The same with `sample_weight = [1, 1, 1, 3]`: `value = [7.0, 0.5, 9.0]`, `impurity = [3.5, 0.5, 1.0]`, threshold 1.5.
  So when the cumulative weight is exactly half the total at a value, the weighted median is the mean of that value
  and the next, and the weighted impurity is `sum w |y - median| / sum w`.

Mojolearn's values, impurities, node sizes and the rows on each side are these on every column. The stored
threshold is not: the reference's tree is exact and stores the mid-point of the two neighbouring values (1.5); the
tree and forest classes here are binned by design for every criterion (`ensemble/host/rf_oracle.mojo`: a split's
threshold is the bin's own value, here 1, with `x <= threshold` going left), and the absolute error follows its
class's one rule. The drawn-threshold classes (`ExtraTree*`, `splitter='random'`) store the drawn value, as the
reference's random splitter does.

`criterion='friedman_mse'`: the reference warns at construction (`sklearn/tree/_classes.py`
`DecisionTreeRegressor.__init__`: a `FutureWarning`, "Value `"friedman_mse"` for `criterion` is deprecated and will be
removed in 1.11. It maps to `"squared_error"` as both were always equivalent. Use `criterion="squared_error"` to
remove this warning."). Mojolearn has no construction-time warning that reaches every adapter, so the same words are
a fit notice, once a fit. `'mse'` and `'mae'` are refused as the reference's parameter check refuses them ("The
'criterion' parameter of DecisionTreeRegressor must be a str among {...}. Got 'mse' instead."); the reference prints
its set in no fixed order, and Mojolearn names the accepted words in one fixed order: 'squared_error',
'absolute_error', 'poisson', then its own 'gamma' and 'inverse_gaussian'.
