# `monotone_constraints_method` 'intermediate' and 'advanced', and `rsm`: what was built and from what (lane w1074, 2026-12-28)

Written, not compiled, not run. Three words that were refused are served on the Depthwise and Lossguide trees of
`GradientBoosting`, with the same statements on every GPU vendor and the CPU:

- `monotone_constraints_method='intermediate'` and `'advanced'` (LightGBM's names; aliases `mc_method`,
  `monotone_constraining_method`);
- `rsm` below 1 (CatBoost's name; alias `colsample_bylevel`).

## What LightGBM does, as recorded

Read by the orchestrator from LightGBM's public documentation and its MIT-licensed
`src/treelearner/monotone_constraints.hpp` (master), for behaviour only. The first 39,890 of the file's 47,958 characters
were read; the end of `AdvancedLeafConstraints`' `GoDownToFindConstrainingLeaves` / `GoUpToFindConstrainingLeaves` and
the `Create` factory were not, and neither was `feature_histogram.hpp` (where a split's two outputs are clipped and its
gain formed).

- **basic** (`BasicLeafConstraints::Update`): each leaf holds one pair [min, max]. After a numerical split the two
  sides copy the parent's pair, then with mid = (left output + right output) / 2 an increasing feature gives the left
  side max = mid and the right side min = mid (a decreasing one the reverse). No other leaf is touched.
- **intermediate** (`UpdateConstraintsWithOutputs`): the other side's OUTPUT in the mid-point's place; then
  `GoUpToFindLeavesToUpdate` from the split node to the root and, at each ancestor on a constrained feature,
  `GoDownToFindLeavesToUpdate` into its other child: a leaf found there takes the new outputs as a bound (the pair's
  larger as a min, its smaller as a max; the pair is the two outputs in order when the leaf is next to both new leaves,
  one output twice when next to one), only where that is tighter, and a leaf whose bound changed has its best split
  computed again. `OppositeChildShouldBeUpdated` and `ShouldKeepGoingLeftRight` leave out the subtrees that are not next
  to the split node. A leaf whose best gain is `kMinScore` is not visited.
- **advanced** (`AdvancedLeafConstraints`): per leaf and feature, constraints that hold on ranges of bins, with running
  extrema from each end, so that a candidate at a threshold reads its own left and right min and max. A leaf reached by
  the walk above is always computed again, from scratch.
- **monotone_penalty** (`ComputeMonotoneSplitGainPenalty`): the factor on the gain of a split on a constrained feature
  by its depth (served since the constraints were: `leafwise_score_body.mojo`, rule 4).

## What Mojolearn does

`src/gbdt/methods/greedy_subsets_searcher/leafwise_score_body.mojo`, section "LIGHTGBM'S INTERMEDIATE AND ADVANCED
METHODS", holds the arithmetic once for the device kernels (`kernel/monotone_refresh.mojo`) and the CPU search
(`src/gbdt/host/gbdt_oracle_depthwise.mojo`); `monotone_refresh_plan.mojo` holds the walk over the tree's structure once
for both.

| Step | Device | CPU |
| --- | --- | --- |
| each side's bound from the other side's value | `refresh_install_kernel` | `_NsConstraintState.refresh_split` |
| which leaves are next to a split | host: `TMonotonePlan.split` (the tree's paths; integers, once per split) | the same call |
| the new values into those leaves' bounds | `refresh_update_kernel`: ONE launch a round over the host's list; which bounds moved comes home in the wait the round already takes | `refresh_neighbour_bound` over the same list |
| 'advanced': each side's bounds at each threshold | inside the score launch (`compute_optimal_splits_region_advanced_kernel`), off each scored leaf's related leaves (`TAdvancedPlan`) and their ranges of bins | `_score_leaves_advanced` |
| the leaf walker's bounds | `refresh_bin_bounds_kernel` / `advanced_bin_bounds_kernel`, one launch a tree | `_NsConstraintState.walker_bounds` |

Three things are Mojolearn's own and are not LightGBM's:

1. **One leaf splits a round, under either grow policy.** A split changes what other leaves may do, so the next leaf
   is chosen after the bounds are in place and the leaves they touched are scored again. Lossguide already takes one
   leaf a round (the best gain). Depthwise takes, of its improving leaves, the shallowest and then the least id: the
   level's order, one leaf at a time. LightGBM grows leaf-wise only.
2. **The leaves are estimated after the tree is grown**, as every tree of this learner is (CatBoost's order). A bound
   that is another leaf's value in the search does not by itself hold two later estimates in order, so the walker is
   given each leaf between the mid-point of its lower bound and its own search value and the mid-point of that value and
   its upper bound. Two leaves the constraint orders have search values in that order and each other's value (or a
   tighter one) as a bound, so the lower one's upper mid-point is at or below the higher one's lower mid-point: the
   prediction is monotone for any estimate. 'basic' needs no such step. LightGBM's leaf keeps the output its split was
   scored with.
3. **A leaf LightGBM would not visit** (no valid split) still has its bound moved, because the walker reads it; it is
   not scored again, so the trees searched are the same.

One-hot columns: these two methods bound leaves across splits on numeric features (LightGBM's walk treats a
categorical split as never a reason to prune and never as constrained). A constraint on a one-hot column is refused by
name under them; 'basic' serves it.

## Open questions (each test that depends on one is marked UNCONFIRMED)

These go to `src/treelearner/monotone_constraints.hpp` and `src/treelearner/feature_histogram.hpp` of LightGBM's public
source; the exact lines are in `~/mojolearn-evidence/w1074/needs.txt`.

1. `AdvancedLeafConstraints::GoUpToFindConstrainingLeaves` and `GoDownToFindConstrainingLeaves`: which leaves give a
   leaf its constraint on a range of a feature's bins, and over which bins. Built here from the definition: two leaves
   bound each other when their ranges are apart in exactly one feature and that feature is constrained; a related leaf
   bounds the side of a candidate that shares a bin of the candidate's feature with it. If LightGBM's walk prunes
   differently the search could differ on some trees. Test: `identity.w1074.monotone-advanced`.
2. `feature_histogram.hpp`: whether the two outputs a split passes to `Update` are the ones clipped to the leaf's
   constraints (taken here: yes, the values the candidate was scored with, before the learning rate).
3. `serial_tree_learner.cpp`, where `leaves_need_update` is consumed: that a leaf whose bound moved is scored again over
   its standing histogram and nothing else (taken here: yes).

## `rsm`

`src/gbdt/methods/greedy_subsets_searcher/split_feature_draw.mojo` states the rule. CatBoost documents the parameter
("the percentage of features to use at each split selection, when features are selected over again at random") and
not the draw, so the draw is Mojolearn's: each leaf of a Depthwise or Lossguide tree takes K = max(1, floor(rsm x
eligible + 1/2)) of the features with borders, from a stream keyed by the fit's seed, the tree, the leaf's depth and
the leaf's id. It is one more mask over a leaf's allowed features: the constrained search's per-leaf row, taken for the
draw alone when the fit sets nothing else, so `rsm` 1 and None run the search they ran and pay nothing. A symmetric
tree's search has no such row for a level; `grow_policy=None` resolves to 'Depthwise' with `rsm` below 1, and
'SymmetricTree', `use_pointwise_searcher=True` and `boosting_type='Ordered'` are refused in words.
