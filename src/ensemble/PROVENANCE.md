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
