# `monotone_constraints_method` 'intermediate' and 'advanced', and `rsm`: what was built and from what (lanes w1074, w1074a, w1074b, w1074c, 2026-12-28)

Written, not compiled, not run. Served by `GradientBoosting`, with the same statements on every GPU vendor and the
CPU:

- `monotone_constraints_method='intermediate'` and `'advanced'` (LightGBM's names; aliases `mc_method`,
  `monotone_constraining_method`), on its Depthwise and Lossguide trees; `'basic'` given by name as LightGBM's
  'basic' (lane w1074c);
- `rsm` below 1 (CatBoost's name; alias `colsample_bylevel`), under every grow policy, with the greedy and the
  pointwise searcher, under Ordered boosting, and with feature combinations (lane w1074c).

## The word given, and the word not given (lane w1074c)

`monotone_constraints_method` is LightGBM's parameter. Its default here is `None`.

- **A word given, any of the three, is LightGBM's method whole**, its own term included: a candidate's gain is taken
  against the leaf's gain at its UNBOUNDED value (the section "The gain" below). `'basic'` given by name bounds the two
  sides of a split by the mid-point of their values (LightGBM's `BasicLeafConstraints::Update`, MC :487-503: the new
  leaf takes a copy of the split leaf's bounds, then the mid-point of the two outputs bounds the low side from above
  and the high side from below; the rule Mojolearn's constrained search already has), and scores with that own term
  (`min_gain_shift` is taken the same way under every method, FH :198): code 3 of
  `gbdt/options/split_constraints_request.mojo` (`MONOTONE_METHOD_BASIC_NAMED`). It runs the extended instantiation of
  the search, the scan's `free_parent` instantiation on the device and on the CPU, and the mid-point prospect and
  install every constrained fit runs. A sign on a one-hot column is refused under every word given, in LightGBM's
  words (`TSplitConstraints.check_method_one_hot`, one body for both columns).
- **The word not given keeps exactly the search and the bits a monotone fit had**: the mid-point bounds with the
  leaf's own term at its bounded value (XGBoost's rule), code 0, the instantiation such a fit always ran. No request
  string changes (`SplitConstraintsRequest.has_tail`), and a sign on a one-hot column is served as before.
- Each word is read only with `monotone_constraints` (given alone it is refused in words: it would be accepted and
  ignored). `'basic'` was the default's own value and was taken alone; it is a word like the two others now.

The two differ only where a leaf is held at a bound when its split is scored and the split's terms fall between
the leaf's two own terms. The tests: `identity.w1074.monotone-basic-own-term` (0, 14.5, 14.5, 20) and
`identity.w1074.monotone-unset-own-term` (0, 10, 14.5, 20), nine rows, worked by hand.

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
  Mojolearn refuses a sign on a one-hot column under a method given by name in those words, on the device and the CPU
  (a fit that names no method serves a one-hot column: XGBoost's rule).
- **The gain** (lane w1074b; 'basic' given by name: lane w1074c). A candidate's gain is its sides' terms at their
  bounded values less the leaf's gain at its UNBOUNDED value (LightGBM's `min_gain_shift`, FH :198,
  `BeforeNumerical`), so a leaf held at a bound needs sides that improve on what it could reach with no bound.
  Mojolearn took the leaf's term at its bounded value (as a fit that names no method does: XGBoost's rule); it is
  LightGBM's under every method given by name: `constrained_parent_score` with the open pair (the scan's
  `free_parent` instantiation on the device and on the CPU, the 'advanced' kernel and its CPU twin directly).

## Where the tree can differ from LightGBM's under a method given by name: `is_splittable` (lanes w1074b, w1074c)

LightGBM does not score, in the leaves under a leaf, a feature with no improving candidate in that leaf
(`is_splittable`: reset at FH :195, set at FH :918 only by a candidate whose gain is above the leaf's own, read at STL
:391-394 and :1050). That pruning is LightGBM's tree learner's, under every method and with no constraint at all; it
is not part of a monotone method, and it is NOT Mojolearn's: Mojolearn scores every feature a leaf is allowed, in
every leaf. So under `'basic'`, `'intermediate'` or `'advanced'` given by name the two libraries grow the same tree
wherever each feature a leaf splits on improved in every leaf above it, and can grow different trees where a feature
that improved nowhere in a leaf improves below it. The parameter's docstring says so in one sentence
(`src/core/schema/gbdt.json`), with this example.

THE STATED EXAMPLE, the first oracle run's six rows (`~/mojolearn-evidence/w1074/oracle_lgb.out`): (c, a, b) =
(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 0) with y = -20, 8, -10, 30, 1000, 1000,
`monotone_constraints=[0, 1, 0]`, `interaction_constraints=[[0, 1], [1, 2]]`, one tree of depth 3, learning rate 1, no
regularization. lightgbm 4.7.0 makes ONE split, on c, under every method, and predicts 2, 2, 2, 2, 1000 on the five
distinct rows: at the root the split on a breaks its direction (its a = 0 side 497, its a = 1 side 10: gain 0, FH
:788-791), so a is never scored under the root, and b is outside the interaction group of the path. Mojolearn scores
a again under the split on c, where it does improve (the sides -6 and 10, rising, gain 256), and goes on:
-20, -6, -6, 30, 1000 under 'intermediate', -20, 8, -6, 30, 1000 under 'advanced', -20, 2, 2, 30, 1000 under 'basic'.
No code follows LightGBM here: pruning a feature by what its candidates did in a parent is a choice of that learner's
search, and a Mojolearn tree under a constraint never leaves an allowed improving split unscored.

The tests were restated on rows where that holds and where LightGBM's own three methods grow three different trees,
worked by hand from the source above (`core/schema/verify_lanes.d/boosting_draws_monotone_w1074.json`):

| Rows (a constrained to rise) | 'basic' | 'intermediate' | 'advanced' |
| --- | --- | --- | --- |
| (a, b): (0, 0) x 3 y 4; (0, 1) y 0; (1, 0) x 3 y 12; (1, 1) y 2; predict of the four cells | 4, 0, 12, 6.25 | 3, 0, 12, 3 | 4, 0, 12, 3 |
| (a, c): (0, 0) x 2 y 0; (0, 1) y 14; (0, 2) y 22; (1, 0) x 5 y 16; predict of the four cells (the own term) | | 0, 16, 16, 16 | 0, 16, 16, 16 |
| (a, c): (0, 0) x 2 y 0; (0, 1) y 10; (0, 2) y 26; (1, 0) x 5 y 20; predict of the four cells (lane w1074c: the own term under 'basic'; the word not given answers 0, 10, 14.5, 20) | 0, 14.5, 14.5, 20 | | |

lightgbm 4.7.0 answers the first two rows of this table exactly (`~/mojolearn-evidence/w1074/oracle_lgb2.out`: the
five one-liners of `needs.txt` item 7 (a) to (e), run by the orchestrator). The third row is UNCONFIRMED against the
package until `needs.txt` item 7 (f) is run.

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
| 'intermediate' and 'basic' given by name: the score, the leaf's own term under no bound | `compute_optimal_splits_region_constrained_kernel[.., False, True]`, both grow policies | `_score_leaves_constrained[False, True, True]` |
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
  (`NS_VARIANT_EXTENDED`, `NS_VARIANT_DRAWN_EXTENDED`), chosen once per fit. What those read at run time (the fit
  draws, its method refreshes, it is 'advanced', its own term is free) is read off the fit's workspace and spec at
  each place, under `comptime if cons_extended` on the CPU and as the second operand of `cons_extended and ...` on the
  device (lane w1074c): the five other instantiations hold no local, no assignment and no test of it.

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

- **A level of a symmetric tree with feature combinations** (`max_ctr_complexity` above 1; lane w1074c). CatBoost
  states no limit of `rsm` there, and its "features selected over again at each split selection" covers every
  candidate a split selection scores. A level's candidates are made inside the tree: the combinations a level scores
  are minted from the splits before it. So the level is drawn AT the level, among its own candidates: the base
  columns with borders, the persist slots that hold a combination the tree split on, and the candidate slots that
  hold a combination of this level, in the layout's column order (`TSplitDraw.level_slots`, then `draw_level`; the
  key is the level's). A slot that holds nothing is no candidate and is masked like a column the level left out. Left
  unset, `max_ctr_complexity` is CatBoost's 4 with `rsm` below 1 as without it.

| Search of symmetric trees with feature combinations | Device | CPU |
| --- | --- | --- |
| the greedy searcher (the level-synchronized driver) | `run_tree_ctr_tree[True]`: `TCombinationLevelDraw.stage_level`, one copy of the level's skip bytes into the state's own skip plane, queued in front of the level's score launch; no wait beyond the level's own | `_tree_ctr_levels_host[True]` (the three boosting loops call it): the level's gains masked |
| Ordered boosting (the level driver) | `fit_oblivious_tree_structure_levels_drawn`: the level's tables staged at the level (`ScoresCalcerOnCompressedDataSet.stage_level_row`), one copy a policy, settled by the driver's wait for the level | `_ordered_tree_structure_levels_drawn`: the level's candidates skipped |

No other fit pays, and none tests the draw in its trees (lane w1074c): `fit_with_test` takes `level_draws` as a
compile-time parameter, which `train` picks once per fit; the structure searches of a fit that does not draw are
entered through functions with the arguments they always had (`_ordered_tree_structure_levels`,
`fit_oblivious_tree_structure_levels` and the two without tree CTRs), the three words of the draw being arguments of
the `_drawn` ones alone, over one inlined body each.

`OrderedRMSE` and `ExperimentalTwoLevelFeatureFreq` have no `rsm` parameter (it is `GradientBoosting`'s): the refusal
lane w1074 wrote for them could not be raised and is deleted. The use_pointwise_searcher with `max_ctr_complexity`
above 1 is refused with or without `rsm` (that searcher mints no combinations).
