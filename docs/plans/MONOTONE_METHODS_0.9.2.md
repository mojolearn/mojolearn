# `monotone_constraints_method` 'intermediate' and 'advanced', and `rsm`: what was built and from what (lane w1074, audit w1074a, 2026-12-28)

Written, not compiled, not run. Three words that were refused are served on the Depthwise and Lossguide trees of
`GradientBoosting`, with the same statements on every GPU vendor and the CPU:

- `monotone_constraints_method='intermediate'` and `'advanced'` (LightGBM's names; aliases `mc_method`,
  `monotone_constraining_method`);
- `rsm` below 1 (CatBoost's name; alias `colsample_bylevel`).

## The reference, and the four questions the lane left

LightGBM's MIT-licensed source at v4.6.0, read for behaviour only (`src/gbdt/PROVENANCE.md`):
`src/treelearner/monotone_constraints.hpp` (MC), `feature_histogram.hpp` (FH), `serial_tree_learner.cpp` (STL).

- **Q1, which leaves bound a threshold range under 'advanced'** (`GoUpToFindConstrainingLeaves` MC :1082,
  `GoDownToFindConstrainingLeaves` MC :1002). From the leaf up, one ancestor at a time, with the kept splits and the
  "other child left alone" rule of the 'intermediate' walk; at a constrained ancestor where the leaf lies on the side
  the bound is for, down the other child through the nodes that share bins with the leaf; at a constrained node only
  the more binding child (`LeftRightContainsRelevantInformation` MC :979), except for the constraint of the feature that
  node splits, which reads both children over their own thresholds. A leaf found bounds the thresholds of its own
  range (`UpdateConstraints` MC :871); a candidate's left side reads the runs that start at or under its threshold, its
  right side the run holding the next bin and all later ones (`CumulativeFeatureConstraint` MC :217-259). A split's two
  sides start with a copy of the split leaf's constraints (MC :548), and a visit recomputes one side, the one that
  split bounds (MC :384-417). `monotone_refresh_plan.mojo` `TAdvancedPlan` holds this as entries of nodes.
- **Q2, the two outputs handed to `Update`**: each side's Newton step held to that side's bounds, before the learning
  rate (`CalculateSplittedLeafOutput<USE_MC>` FH :740-755; written to the split at FH :1034-1049; passed at STL
  :909-913). As the lane took it.
- **Q3, a leaf whose bound moved**: its best split is found again over the histogram it holds and nothing else is done
  to it (`RecomputeBestSplitForLeaf` STL :915-917, :1019). As the lane took it.
- **Q4, a constraint on a categorical feature**: in these three files a categorical split carries no monotone type
  (FH sets `output->monotone_type` on the numerical paths only, :196, :214) and both walks step over a categorical
  split (MC :601-619), so the sign has no effect on that feature's splits. Whether LightGBM also raises at the
  construction is not in the files fetched: `~/mojolearn-evidence/w1074/needs.txt` asks the package. Mojolearn refuses
  the pair by name (no parameter is accepted and ignored); 'basic' serves a one-hot column.

## What Mojolearn does

`src/gbdt/methods/greedy_subsets_searcher/leafwise_score_body.mojo`, section "LIGHTGBM'S INTERMEDIATE AND ADVANCED
METHODS", holds the rule and the arithmetic once for the device kernels (`kernel/monotone_refresh.mojo`) and the CPU
search (`src/gbdt/host/gbdt_oracle_depthwise.mojo`); `monotone_refresh_plan.mojo` holds the walks over the tree's
structure once for both.

| Step | Device | CPU |
| --- | --- | --- |
| each side's bound from the other side's value | `refresh_install_kernel` | `_NsConstraintState.refresh_split` |
| which leaves are next to a split | host: `TMonotonePlan.split` (integers, once per split) | the same call |
| the new values into those leaves' bounds ('intermediate') | `refresh_update_kernel`: ONE launch a round over the host's list; which bounds moved comes home in the wait the round already takes | `refresh_neighbour_bound` over the same list |
| 'advanced': the entries of a leaf the split reaches | host: `TAdvancedPlan.refresh`; staged for the next score launch | the same call |
| 'advanced': each side's bounds at each threshold | inside the score launch (`compute_optimal_splits_region_advanced_kernel`), off the scored leaf's entries, the nodes' boxes and values | `_score_leaves_advanced` |
| the leaf walker's pair | `refresh_bin_bounds_kernel` / `advanced_bin_bounds_kernel`, one launch a tree | `_NsConstraintState.walker_bounds` |

- **One leaf splits a round, the leaf of the best gain**, under either grow policy: LightGBM's leaf-wise order
  (`ArgMax(best_split_per_leaf_)`, STL :225). Lossguide already takes it; Depthwise takes the best of its improving
  leaves, so a Depthwise tree of depth d is LightGBM's tree of `max_depth` d.
- **A bounded leaf keeps the value its split was scored with**, as LightGBM's does (FH :1034-1049, STL :794-806;
  nothing touches a leaf after the tree is grown). The leaf walker is handed that value as both ends of its pair. One
  guard of ours moves nothing while the search's bounds hold: the value is first held between the mid-points of the
  value and each of its bounds, which keeps two ordered leaves apart whatever was recomputed last.
- **Only a fit that asks for these pays for them**: the search runs them in two more instantiations
  (`NS_VARIANT_EXTENDED`, `NS_VARIANT_DRAWN_EXTENDED`), chosen once per fit.

What LightGBM does and Mojolearn does not, each stated in the section note: a leaf with no valid split still has its
'intermediate' bound moved (it is not scored again); a split that breaks the direction is forbidden where LightGBM
gives it gain 0; the leaf's own term is the gain at its bounded value (the exact objective reduction, as under
'basic') where LightGBM subtracts the unbounded gain; LightGBM's merge of threshold runs (`UpdateConstraints`) is
taken as the function it computes, not line for line.

## `rsm`

`src/gbdt/methods/greedy_subsets_searcher/split_feature_draw.mojo` states the rule. CatBoost documents the parameter
("the percentage of features to use at each split selection, when features are selected over again at random") and
not the draw, so the draw is Mojolearn's: each leaf of a Depthwise or Lossguide tree takes K = max(1, floor(rsm x
eligible + 1/2)) of the features with borders, from a stream keyed by the fit's seed, the tree (counted by the draw),
the leaf's depth and the leaf's id; the stream's constant is the ASCII bytes of "RSMSPLIT", as the once-a-tree draw's
is "FEATURES". It is one more mask over a leaf's allowed features, so `rsm` 1 and None run the search they ran.

STILL REFUSED, in words, and owed (`~/mojolearn-evidence/w1074a/left.txt` has each as a brief-ready item):
`grow_policy='SymmetricTree'` (CatBoost's default policy: one draw a level, through the per-cell skip mask the
symmetric score kernels already read), `use_pointwise_searcher`, `boosting_type='Ordered'`, `OrderedRMSE` and the
feature-frequency class. CatBoost has no refusal of its own for any of them.
