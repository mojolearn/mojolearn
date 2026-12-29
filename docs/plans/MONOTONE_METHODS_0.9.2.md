# `monotone_constraints_method` 'intermediate' and 'advanced', and `rsm`: what was built and from what (lanes w1074, w1074a, w1074b, 2026-12-28)

Written, not compiled, not run. Served by `GradientBoosting`, with the same statements on every GPU vendor and the
CPU:

- `monotone_constraints_method='intermediate'` and `'advanced'` (LightGBM's names; aliases `mc_method`,
  `monotone_constraining_method`), on its Depthwise and Lossguide trees;
- `rsm` below 1 (CatBoost's name; alias `colsample_bylevel`), under every grow policy, with the greedy and the
  pointwise searcher and under Ordered boosting.

## The reference, and the questions the lanes left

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
  :909-913).
- **Q3, a leaf whose bound moved**: its best split is found again over the histogram it holds and nothing else is done
  to it (`RecomputeBestSplitForLeaf` STL :915-917, :1019).
- **Q4, a constraint on a categorical feature**: LightGBM stops the fit under all three methods, "The output cannot be
  monotone with respect to categorical features" (lightgbm 4.7.0, `~/mojolearn-evidence/w1074/oracle_lgb.out`).
  Mojolearn refuses a sign on a one-hot column under these two methods in those words, on the device and the CPU
  ('basic' serves a one-hot column: XGBoost's rule).
- **The gain** (lane w1074b). A candidate's gain is its sides' terms at their bounded values less the leaf's gain at
  its UNBOUNDED value (LightGBM's `min_gain_shift`, FH :198, `BeforeNumerical`), so a leaf held at a bound needs sides
  that improve on what it could reach with no bound. Mojolearn took the leaf's term at its bounded value (as its
  'basic', XGBoost's, does); it is LightGBM's now, under these two methods: `constrained_parent_score` with the open
  pair (the scan's `free_parent` instantiation on the device, the extended instantiation on the CPU, the 'advanced'
  kernel and its CPU twin directly). Bits change for these two methods.

## What the first oracle runs showed (lane w1074b)

lightgbm 4.7.0 on the first tests' six rows (`oracle_lgb.out`) made ONE split, on feature 0, under every method. The
cause is not a monotone method: LightGBM does not score, in the leaves under a leaf, a feature with no improving
candidate in that leaf (`is_splittable`: reset at FH :195, set at FH :918 only by a candidate whose gain is above the
leaf's own, read at STL :391-394 and :1050). On those rows the constrained feature's root split broke its direction
(gain 0, FH :788-791), so the feature was never scored again, and the third feature was outside the interaction group
of the path. Mojolearn scores every feature a leaf is allowed, in every leaf; the two agree wherever each feature a
leaf splits on improved in every leaf above it.

The tests were restated on rows where that holds and where LightGBM's own three methods grow three different trees,
worked by hand from the source above (`core/schema/verify_lanes.d/boosting_draws_monotone_w1074.json`):

| Rows (a constrained to rise) | 'basic' | 'intermediate' | 'advanced' |
| --- | --- | --- | --- |
| (a, b): (0, 0) x 3 y 4; (0, 1) y 0; (1, 0) x 3 y 12; (1, 1) y 2; predict of the four cells | 4, 0, 12, 6.25 | 3, 0, 12, 3 | 4, 0, 12, 3 |
| (a, c): (0, 0) x 2 y 0; (0, 1) y 14; (0, 2) y 22; (1, 0) x 5 y 16; predict of the four cells (the own term) | | 0, 16, 16, 16 | 0, 16, 16, 16 |

They are UNCONFIRMED against the package until `~/mojolearn-evidence/w1074/needs.txt` item 7 is run.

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
| 'intermediate': the score, the leaf's own term under no bound | `compute_optimal_splits_region_constrained_kernel[.., False, True]`, both grow policies | `_score_leaves_constrained[False, True]` |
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
  (`NS_VARIANT_EXTENDED`, `NS_VARIANT_DRAWN_EXTENDED`), chosen once per fit; what those read at run time (the fit
  draws, its method refreshes, it is 'advanced') is set once per tree under `comptime if`.

What LightGBM does and Mojolearn does not, each stated in the section note: a leaf with no valid split still has its
'intermediate' bound moved (it is not scored again); a split that breaks the direction is forbidden where LightGBM
gives it gain 0; every leaf scores every feature it is allowed (the pruning above); LightGBM's merge of threshold runs
(`UpdateConstraints`) is taken as the function it computes, not line for line.

## `rsm`

`src/gbdt/methods/greedy_subsets_searcher/split_feature_draw.mojo` states the rule. CatBoost documents the parameter
("the percentage of features to use at each split selection, when features are selected over again at random") and
not the draw, so the draw is Mojolearn's: a split selection takes K = max(1, floor(rsm x eligible + 1/2)) of the
features with borders, from a stream keyed by the fit's seed, the tree (counted by the draw), the depth and the leaf's
id; the stream's constant is the ASCII bytes of "RSMSPLIT", as the once-a-tree draw's is "FEATURES". `rsm` 1 and None
run the search they ran.

- **A leaf of a Depthwise or Lossguide tree** is a split selection: it takes its own draw, one more mask over its
  allowed features.
- **A level of a symmetric tree** is a split selection (lane w1074b): the level takes ONE draw, keyed as leaf 0 at
  its depth, which every leaf of the level shares. CatBoost's default grow policy is `SymmetricTree`, and an unset
  `grow_policy` stays there with `rsm` below 1.

| Search of symmetric trees | Device | CPU |
| --- | --- | --- |
| the greedy searcher (every loss the Plain loop grows) | `level_draw_device.mojo`: a tree's levels drawn and staged in one copy; `run_tree_layout_traced[.., True]`'s score launch reads its level's row of skip bytes | `gbdt_host_boost[True]`, `gbdt_losses_host_fit[True]`, `gbdt_multi_host_fit[True]`: the cells of the features a level left out are taken out of its winner |
| the pointwise searcher, and Ordered boosting's folds | `ScoresCalcerOnCompressedDataSet.stage_level_draws`: a table of candidates a level whose skip word is set; `fit_oblivious_tree_structure_levels[True]` (and `fit_ordered[True]`) | `_ordered_tree_structure_levels[True]`: every helper's score blocks skip those candidates |

No other fit pays: each of these is an instantiation its caller takes for a fit that draws (one test a fit, or one a
tree in the boosting loop).

Refused, in words: `rsm` below 1 with feature combinations (`max_ctr_complexity` above 1), whose columns are made
inside the level that scores them, after the level's draw is taken; left unset, `max_ctr_complexity` is 1 with `rsm`
below 1, as with `feature_fraction` below 1. `OrderedRMSE` and `ExperimentalTwoLevelFeatureFreq` have no `rsm`
parameter (it is `GradientBoosting`'s): the refusal lane w1074 wrote for them could not be raised and is deleted.
