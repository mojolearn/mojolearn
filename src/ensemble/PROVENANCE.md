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

## The hand values against the installed reference (audit w1048a, second run, 2026-12-28)

Run by the orchestrator on scikit-learn 1.9.1 (value / impurity / n_node_samples / children_left):

| Case | scikit-learn 1.9.1 | The test | Agrees |
| --- | --- | --- | --- |
| 70 rows, y = 35 zeros then 35 ones, `max_depth=1` | [0.5, 0, 1] / [0.5, 0, 0] / [70, 35, 35] / [1, -1, -1], threshold 34.5 | `tree-blocks` | yes; the threshold is the class's bin value 34 |
| y = [0, 0, 1, 10], `max_depth=1` | [0.5, 0, 10] / [2.75, 1/3, 0] / [4, 3, 1] / [1, -1, -1] | `tree-best` | yes |
| the same, grown out | [0.5, 0, 0, 1, 10] / [2.75, 1/3, 0, 0, 0] / [4, 3, 2, 1, 1] / [1, 2, -1, -1, -1] | `tree-best-grown` | the same five nodes; numbered otherwise (below) |
| the same, `sample_weight=[1, 1, 2, 2]`, `max_depth=1` | [1, 0.5, 10] / [10/3, 0.5, 0] / [4, 3, 1] | `tree-weighted` | yes |
| y = [5, 5, 6, 15], `ccp_alpha=0.3` | [5.5, 5, 15] / [2.75, 1/3, 0] / [4, 3, 1] | `tree-pruned` | yes |
| y = [0, 2, 10, 16], `max_leaf_nodes=3` | [6, 1, 13, 10, 16] / [6, 1, 3, 0, 0] / [4, 2, 2, 1, 1] / [1, -1, 3, -1, -1] | `tree-leaf-limit` | yes |
| two targets (0, 0), (0, 0), (1, 0), (10, 8), `max_depth=1` | [0.5, 0, 0, 0, 10, 8] / [2.375, 1/6, 0] / [4, 3, 1] | `tree-two-targets` | yes |

No product rule was changed for these and no test was restated. The weighted median rule gives both of the
reference's weighted roots: weights 1, 1, 2, 2 pass half (3) at the target 1 with cumulative weight 4, so the median is
1; weights 1, 1, 1, 3 reach exactly half (3) at the target 5, so it is the middle of 5 and 9, 7.

The grown tree's node NUMBERS differ and are not a rule of this criterion: scikit-learn's depth-first builder numbers
a left subtree before the right child ([root, left, left-left, left-right, right]); every tree of this library, for
every criterion, appends a split's two children together ([root, left, right, left-left, left-right]: the forest
layout the walk reads). `tree_.children_left`, `value`, `impurity` and `n_node_samples` hold the same nodes in that
order.

The stored threshold: of the bins that part a node's rows alike, the middle one's value
(`forest_absolute_body.mojo` `abs_range_middle`, the class's rule for every criterion,
`ensemble/decisiontree/batched_levelalgo/split.mojo` `select_split_range_midpoint`, written from this repository's
own statement of it), so a node whose two neighbouring values are several bins apart stores a value between them, as
the reference's mid-point is.

## Missing values (NaN in X) in the trees and forests (lane w1101, 2026-12-29)

The rule followed is scikit-learn 1.9.1's, read from the source text of the installed package (BSD-3-Clause; no
code of it was copied, the builder here is this repository's binned one). What was read and what each part decides:

- `sklearn/ensemble/_forest.py`, RandomForestClassifier's docstring: "During training, the tree grower learns at each
  split point whether samples with missing values should go to the left or right child, based on the potential gain.
  When predicting, samples with missing values are assigned to the left or right child consequently. If no missing
  values were encountered for a given feature during training, then samples with missing values are mapped to
  whichever child has the most samples."
- `sklearn/tree/_splitter.pyx:392-469` (the best splitter): the thresholds are evaluated twice, "with missing values
  going to the right node" first and then to the left, and a candidate replaces the best only when
  `current_proxy_improvement > best_proxy_improvement`, so a tie between the two sides keeps the right; `:453-455`,
  the candidate with every non-missing value on the left "because nan <= inf is false"; `:466-469`,
  `best_split.missing_go_to_left = best_split.n_left > best_split.n_right` (stated through the children's counts)
  when the feature held no missing value in the node.
- `sklearn/tree/_splitter.pyx:632-700` (the random splitter): the missing rows' side is drawn (`rand_int(0, 2)`).
  The random-threshold builder's form of it, and IsolationForest's, are the two sections below.
- `sklearn/tree/_classes.py:183-224` (`_compute_missing_values_in_feature_mask`): a NaN is taken, an infinity is
  refused. `sklearn/ensemble/_weight_boosting.py` `fit`: AdaBoost validates X itself and refuses a NaN whatever its
  estimator takes; `sklearn/ensemble/_bagging.py`: a Bagging's tag is its estimator's.

Where this library differs, on purpose:

- The "every non-missing value left" threshold is stored as the largest finite float32 (`ensemble/missing_side.mojo`
  `MISSING_ALL_LEFT`), not infinity: every finite value is at or under it and the model keeps finite thresholds.
- Thresholds are bin edges of the builder's quantile table (as for every fit of this builder), so a stored threshold
  is a training value where the reference stores a mid-point; the partition of the training rows is the same.
- A tie between two columns goes to the higher column and, within a column, to the missing rows on the right: the
  split record's own order over the column word `4 * column + side`.
- A forest made from its arrays with node counts and without `missing_go_to_left` sends a missing value by those counts,
  which may be summed weights (`ensemble/forest_missing.mojo` `missing_sides_from_counts`). Every other model goes by
  the rows, as the reference counts them.
- `criterion='absolute_error'` takes a NaN (`ensemble/forest_absolute_body.mojo`): the reference's class note says it does
  not (`sklearn/tree/_criterion.pyx:1240`, "`init_missing` raises"), but no `init_missing` is left in 1.9.1's
  `sklearn/tree/` sources and its tags allow a NaN for every criterion, so its best splitter serves it. Read, not run.

The tests (`core/schema/verify_lanes.d/missing_values_w1101.json`) are worked by hand from the rule above; none is
the reference's output and no reference run was made.

## Missing values in the random-threshold trees, and the walks (lane w1101b, 2026-12-29)

Reference, read (not run): scikit-learn 1.9.1's random splitter, `sklearn/tree/_splitter.pyx` `node_split_random`
(:607-:700) and `sklearn/tree/_partitioner.pyx` `find_min_max` (:129-:167), `partition_samples` (:217-:246);
`sklearn/tree/_classes.py:1724`, `:1981` (an ExtraTree takes a NaN with `splitter='random'`), `:1092`, `:1439` (a
DecisionTree's tag), `sklearn/ensemble/_forest.py:700` (a forest takes what its tree takes).

- The threshold is drawn between the smallest and largest NON-missing value of the node. A feature is constant when every
  row is missing, or when none is and the extremes are within 1e-7. "If there are missing values, then we randomly make
  all missing values go to the right or left" (`missing_go_to_left = rand_int(0, 2, random_state)`), one side for all the
  node's missing rows of that feature, drawn after the threshold. The best splitter's "missing rows alone on the right"
  candidate is not tried. The node stores the drawn side when it held a missing row in the split's feature, else
  `n_left > n_right`.
- Ours (`extratrees/impl/decisiontree/batched_levelalgo/missing_draw.mojo`): the same rule; the side is the second draw
  of the (seed, tree, node, feature) cell's own generator (its first is the threshold), its top bit. Not the reference's
  stream: a fit with a NaN has new bits, the same on every vendor and the host column. `criterion='absolute_error'` on
  this layout: the next section.
- A prediction's walks: every walk that reads a fitted forest has a MISSING compile-time form over the caller's own rows
  and a model whose split nodes' column words are `4 * column + side` (`ensemble/missing_side.mojo`, THE PREDICTION'S
  COLUMN WORD). Our own design; the reference reads `missing_go_to_left` beside each node (`_tree.pyx`).
- Kernel and Permutation explainers hand a tree model its rows with a NaN (shap evaluates the model on rows mixed of X's
  and the background's values and scikit-learn's trees predict them). Read, not run; shap is not consulted for a rule
  beyond that.

The tests (`core/schema/verify_lanes.d/missing_values_w1101b.json`) are worked by hand to hold for either drawn side;
none is the reference's output and no reference run was made.

## Missing values in IsolationForest and under absolute error's drawn threshold (lane w1101c, 2026-12-29)

Reference, read (not run by this lane; the orchestrator's probe Q3 of lane w1101b confirmed that scikit-learn 1.9.1's
`IsolationForest(...).fit(X).score_samples(X)` and `ExtraTreesRegressor(criterion='absolute_error')` answer for an X
with a NaN): the random splitter's rule quoted in the section above. An IsolationForest's trees are
`ExtraTreeRegressor(splitter='random')` on a random target, so that rule is the whole of it.

- IsolationForest, ours (`isolation_forest/impl/missing_word.mojo`): the threshold is drawn among the node's NON-missing
  values; when the node holds a missing row in the chosen column, ONE more draw of the tree's own stream (its top bit)
  sends all of them left or right; the node stores that side, else the child with more training rows. A node with one
  known value beside missing rows: drawn left, the right child is empty, the reference rejects the draw
  (`_splitter.pyx:664`) and, with `max_features=1` (`_iforest.py:282`), its loop ends, so the node is a LEAF; drawn
  right, it is parted, the known rows left. Ours is the same (lane w1101d; until then such a node was always parted).
  scikit-learn 1.9.1 over 20,000 trees on 0, 0, NaN: the root is a leaf in 0.497 of them, every other one stores (right, 0), and
  the scores are -0.3977 and -0.5309 (by hand -0.3983 and -0.5307): probe P1, `~/mojolearn-evidence/w1101/probe_runs2`. The stream is this
  builder's XORWOW stream, not the reference's: bits are ours, the same on every vendor and the host column. A forest
  fitted without a NaN keeps no row counts; the larger child of a node is read from its leaves' stored path lengths
  (`depth + c(rows)`, c increasing).
- `criterion='absolute_error'` on the random-threshold layout (`ensemble/forest_absolute_body.mojo`, MISSING VALUES UNDER
  A DRAWN THRESHOLD): the same rule; the side is the top bit of the hash after the threshold's, of the same (tree, node,
  round) word and column. The bin that sends every number left and the missing rows right is not tried, as the reference
  says of its random splitter (`_splitter.pyx:643`).

The tests (`core/schema/verify_lanes.d/missing_values_w1101c.json`) are worked by hand: for every draw, or, where an answer
is an average over many trees' draws, as its expected value with a tolerance several standard deviations wide.

## Missing values in the survival forest (lane w1101d, 2026-12-29)

Reference: scikit-survival's published
documentation, no source of it. SurvivalTree.fit: "In addition to evaluating each potential threshold on the non-missing
data, the splitter will evaluate the split with all the missing values going to the left node or the right node."; its
0.23 release notes: "Add missing values support to sksurv.ensemble.RandomSurvivalForest". That is the binned
builder's rule above, so the survival forest is that builder with the log-rank statistic (`rsf_body.mojo` F8), its fit
storing one side a node where its X held a NaN and its walks then reading it in their MISSING form. The documentation does
not say what a node that held no missing row in its split's column stores; scikit-survival 0.28.0 sends a NaN there to the
child with more training rows (probe P2: 6.6667 and 2), scikit-learn's rule and ours, for a forest whose fit held a NaN. A
forest whose fit held none stores no side but each node's training rows (lane w1101e): a survival prediction reads its X
once, and a NaN goes to the larger child there too, the references' answer. So do the other calls no admission reads for:
apply, staged_predict, predict_with_leaves, decision_path, an embedding's transform and apply, a prediction inside a
meta-estimator, TreeExplainer (`core/schema/verify_lanes.d/missing_values_w1101e.json`).

The tests (`core/schema/verify_lanes.d/missing_values_w1101d.json`) are worked by hand and agree with the probe.
