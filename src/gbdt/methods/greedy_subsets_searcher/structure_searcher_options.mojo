# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The eleven knobs the structure searcher reads, and nothing else.

Reference: `TTreeStructureSearcherOptions`,
`catboost/cuda/methods/greedy_subsets_searcher/structure_searcher_options.h`
(CatBoost `54a8143a`).

The reference is a plain struct with defaults, built once per fit by
`CreateStructureSearcher` and then read by `TGreedySearchHelper` at every
level. It is worth having as its own type rather than eleven parameters
because THREE of its fields change meaning with `Policy`, and a struct is
where that can be said once:

* `MaxLeaves` is a real bound only under Lossguide; for the other three
  policies `catboost_options.cpp:993-1001` pins it to `1 << MaxDepth`, where
  it is reached exactly when the depth bound is.
* `MinLeafSize` is DEAD under SymmetricTree and LIVE under every other
  policy -- `IsTerminalLeaf` guards the size test with
  `Options.Policy != EGrowPolicy::SymmetricTree`
  (`greedy_search_helper.cpp:691`). This lane is the first to make it live.
* `ModelSizeReg` is read ONLY inside the SymmetricTree branch of
  `ComputeOptimalSplits` (`:447`, `UpdateFeatureWeightsForBestSplits`), so
  Depthwise and Lossguide never run it. It is carried anyway, because the
  field exists in their struct for all four policies and a missing field is
  a silent divergence the day a fourth policy reads it. (CatBoost's CPU
  trainer reads it under every policy: a leafwise fit that gives the parameter
  hands its search a `TSizedLeaves`, `gbdt/methods/model_size_reg.mojo`.)

TWO FIELDS OF THEIRS ARE NOT HERE, both deliberately.
-----------------------------------------------------
`BootstrapOptions` (`TBootstrapConfig`) is not a field because in this implementation
the BOOSTING DRIVER bootstraps and hands the searcher stat planes that are
already sampled -- their `ComputeTarget` calls `objective.StochasticDer(
bootstrapConfig, ...)` INSIDE `CreateInitialSubsets`
(`greedy_search_helper.cpp:376-380`), and ours does it one level up. Adding
the field here would put a second, unread copy of the bootstrap
configuration in the tree. Recorded in `archive/plans/UNWIRED.md` with the call site that
would consume it if the split ever moves.

`FixedBinarySplits` is not here either. It is CatBoost's mechanism for
forcing the first `k` levels onto named binary features
(`greedy_search_helper.cpp:394`, `:470`, `:606`) and it is fed only by
`fixed_binary_splits`, an option this implementation refuses by name in
`catboost_options.check()`. A refused option must not grow a field that
reads as supported.
"""

from gbdt.options.child_hessian import child_hessian_threshold
from std.math import isfinite

from gbdt.options.catboost_options import (
    GROW_DEPTHWISE,
    GROW_LOSSGUIDE,
    GROW_SYMMETRIC,
    SCORE_FUNCTION_COSINE,
    SCORE_FUNCTION_L2,
    SCORE_FUNCTION_NEWTON_COSINE,
    SCORE_FUNCTION_NEWTON_L2,
    grow_policy_name,
)


@fieldwise_init
struct TTreeStructureSearcherOptions(Copyable, Movable):
    """`TTreeStructureSearcherOptions` (`structure_searcher_options.h:12`).

    Their defaults, exactly: Cosine, 64 leaves, depth 6, L2 3.0, model size
    reg 0.5, SymmetricTree, min leaf size 1, random strength 0.

    `random_strength` arrives ALREADY MULTIPLIED by the boosting loop's
    `CalcScoreModelLengthMult` -- their `CreateStructureSearcher` does
    `options.RandomStrength *= randomStrengthMult`
    (`greedy_subsets_searcher.h:73-76`) before the searcher ever sees it.
    Same contract as `run_tree_layout`'s parameter of the same name.
    """

    var score_function: Int
    """`ScoreFunction`, default `EScoreFunction::Cosine`."""

    var max_leaves: Int
    """`MaxLeaves`, default 64. See the module docstring: a real bound only
    under Lossguide."""

    var max_depth: Int
    """`MaxDepth`, default 6."""

    var l2_reg: Float32
    """`L2Reg`, default 3.0. Theirs is `double`; the whole score path in this
    implementation is Float32 for the Metal reason recorded in
    `kernel/compute_scores.mojo`."""

    var model_size_reg: Float32
    """`ModelSizeReg`, default 0.5. Read by the SymmetricTree branch only."""

    var policy: Int
    """`Policy`, default `EGrowPolicy::SymmetricTree`."""

    var min_leaf_size: Float64
    """`MinLeafSize`, default 1.

    THEIRS IS A DOUBLE AND THE COMPARISON IS `leaf.Size <= MinLeafSize`
    (`greedy_search_helper.cpp:693`), NOT `<`. So the default of 1 marks a
    one-row leaf terminal, and `min_data_in_leaf=1` means "a leaf of one row
    does not split" rather than "a leaf of one row is allowed". Getting that
    boundary wrong builds a tree one row deeper than CatBoost's on every
    unbalanced branch. The type stays Float64 because their comparison is
    against a double and an integer field would quietly change which side of
    a fractional bound a leaf falls on."""

    var min_child_hessian: Float64
    """-1 disabled; minimum weighted scalar Newton Hessian per child."""

    var min_split_gain: Float64
    """Optional minimum selected-score improvement. -1 disables the guard.

    A MojoLearn GPU growth control, not a CatBoost option. Units follow the
    selected score function (including its feature weights and score noise),
    not an interchangeable XGBoost gamma or loss reduction.
    """

    var random_strength: Float32
    """`RandomStrength`, default 0, already multiplied. Zero is their off
    switch."""

    var feature_weights: List[Float32]
    """`FeatureWeights`. One per FEATURE (not per bin-feature), multiplied
    into every candidate's gain (`compute_scores.cu:136-137`). Empty means
    the searcher fills 1.0 for every feature, which is what
    `UpdateFeatureWeightsForBestSplits` leaves them at when there are no
    CTRs (`update_feature_weights.cpp:14-22`)."""

    def __init__(out self):
        """Their aggregate defaults, field for field."""
        self.score_function = SCORE_FUNCTION_COSINE
        self.max_leaves = 64
        self.max_depth = 6
        self.l2_reg = Float32(3.0)
        self.model_size_reg = Float32(0.5)
        self.policy = GROW_SYMMETRIC
        self.min_leaf_size = Float64(1.0)
        self.min_split_gain = Float64(-1)
        self.min_child_hessian = Float64(-1)
        self.random_strength = Float32(0.0)
        self.feature_weights = List[Float32]()

    def check(self) raises:
        """What this LANE can honor, refused by name rather than ignored.

        There is no counterpart of this in their struct -- theirs is a POD
        and the validation lives in `catboost_options.cpp`. It is here
        because a searcher option that is accepted and dropped is exactly
        the failure `CONTRIBUTING.md` (Evidence must be able to fail) exists to prevent, and the
        depthwise lane is the first caller that can reach a policy this
        struct does not implement.
        """
        _ = child_hessian_threshold(self.min_child_hessian, self.policy, self.score_function)
        if (not isfinite(self.min_split_gain)
            or (self.min_split_gain < 0 and self.min_split_gain != -1)):
            raise Error("min_split_gain must be -1 (disabled) or finite nonnegative")
        if self.min_split_gain >= 0 and self.policy == GROW_SYMMETRIC:
            raise Error("min_split_gain is only supported for Depthwise and Lossguide")
        # SymmetricTree, Depthwise and Lossguide each have a searcher in
        # this directory; `EGrowPolicy::Region` has none and no lane.
        #
        # THIS STRUCT DOES NOT DISPATCH. Each searcher raises on a policy
        # that is not its own -- `fit_depthwise_tree`'s first statement --
        # so accepting a policy here is not accepting it anywhere. What it
        # refuses is a policy with no implementation at all, which is the
        # only thing an options struct can honestly refuse.
        if (
            self.policy != GROW_SYMMETRIC
            and self.policy != GROW_DEPTHWISE
            and self.policy != GROW_LOSSGUIDE
        ):
            raise Error(
                String("grow_policy=")
                + grow_policy_name(self.policy)
                + " has no searcher in this implementation; SymmetricTree, Depthwise"
                " and Lossguide are grown, Region is not."
            )
        if self.max_depth < 1:
            raise Error(
                String("the depth of a tree must be at least 1, got ")
                + String(self.max_depth)
            )
        # `catboost_options.cpp:993-1001`: every policy but Lossguide is
        # pinned to `1 << MaxDepth`, and a user value that differs is
        # REFUSED rather than clamped.
        if self.policy != GROW_LOSSGUIDE:
            var pinned = 1 << self.max_depth
            if self.max_leaves != pinned:
                raise Error(
                    String("max_leaves option works only with lossguide")
                    + " tree growing; for "
                    + grow_policy_name(self.policy)
                    + " CatBoost requires max_leaves == 1 << depth == "
                    + String(pinned)
                    + ", got "
                    + String(self.max_leaves)
                )
        # ============ THE SCORE FUNCTION, REFUSED BY NAME ============
        # Their launcher has a case per calcer and `default: { throw
        # std::exception(); }` (`compute_scores.cu:509-546`). This implementation has
        # calcers for two of the five: Cosine/NewtonCosine and L2/NewtonL2.
        #
        # THE DRIVER'S DISPATCH IS AN `if L2 else COSINE`, so SolarL2, SatL2
        # and LOOL2 -- all live constants in `catboost_options` -- fell into
        # the `else` and SILENTLY GOT THE COSINE CALCER. `catboost_options
        # .check()` refuses them, but no searcher calls that, so nothing
        # stood between a caller and a wrong score. Their `default: throw`
        # is what belongs here, and this is it. Found by an audit against
        # their source, 2026-08-22.
        if (
            self.score_function != SCORE_FUNCTION_COSINE
            and self.score_function != SCORE_FUNCTION_NEWTON_COSINE
            and self.score_function != SCORE_FUNCTION_L2
            and self.score_function != SCORE_FUNCTION_NEWTON_L2
        ):
            raise Error(
                String("score_function=")
                + String(self.score_function)
                + " has no calcer in this implementation; only Cosine, NewtonCosine,"
                " L2 and NewtonL2 are implemented (SolarL2, SatL2 and LOOL2 are"
                " not)"
            )
        if self.min_leaf_size < Float64(0.0):
            raise Error(
                String("min_data_in_leaf must be non-negative, got ")
                + String(self.min_leaf_size)
            )


# THE INSTANTIATIONS OF THE NON-SYMMETRIC SEARCHER (lanes
# gbdt-constraints-2 and -3, 2026-11-29; the two extended ones, audit w1074a,
# 2026-12-28). A fit resolves ONE of them, once,
# and every tree of the fit runs that instantiation; the device driver
# (`fit_non_symmetric_tree`) and the CPU driver (`_grow_non_symmetric_tree`)
# take the value as a comptime parameter, so what a variant does not need is
# not compiled into it (no runtime test of "is this fit constrained").
#: no min_child_hessian and no `TSplitConstraints`: the plain score kernels
comptime NS_VARIANT_PLAIN = 0
#: min_child_hessian only: the plain score kernels with the child-Hessian
#: rejection compiled in, and the terminal flags of rejected leaves
comptime NS_VARIANT_HESSIAN_GUARD = 1
#: a `TSplitConstraints` (with or without min_child_hessian): the
#: constrained score kernels and the per-leaf constraint records
comptime NS_VARIANT_CONSTRAINED = 2
#: (lane w707b) NS_VARIANT_HESSIAN_GUARD whose `min_leaf_size` counts a leaf's
#: DRAWN rows (kernel/drawn_rows.mojo): the booster's min_data_in_leaf above 1
#: under Bernoulli or Poisson sampling, and scikit-learn's min_samples_split
#: (`GbdtStageOptions.drawn_rows`)
comptime NS_VARIANT_DRAWN = 3
#: (lane w707c) NS_VARIANT_CONSTRAINED with that count
comptime NS_VARIANT_DRAWN_CONSTRAINED = 4
#: (audit w1074a) NS_VARIANT_CONSTRAINED for a `TSplitConstraints` that is
#: `extended()`: each leaf draws its own features (CatBoost's rsm below 1), or
#: a split bounds leaves beyond its own two sides (LightGBM's
#: monotone_constraints_method 'intermediate' / 'advanced': one leaf a round,
#: the leaves it bounds scored again). What those ask of the search is
#: compiled into this instantiation and its drawn-row form only, so a
#: constrained fit that asks for neither runs the statements it ran.
comptime NS_VARIANT_EXTENDED = 5
#: NS_VARIANT_EXTENDED with the drawn-row count
comptime NS_VARIANT_DRAWN_EXTENDED = 6
#: (lane w1089h) CatBoost's model_size_reg on a fit with category statistics:
#: NS_VARIANT_HESSIAN_GUARD whose rounds split one leaf and score its two
#: sides at the statistics' weights of that moment
#: (`gbdt/methods/model_size_reg.mojo`, THE LEAFWISE TREES). The boosting
#: loops of such a fit name it themselves; `ns_variant_for` never returns it
comptime NS_VARIANT_SIZED = 7
#: (lane w1089i) the most levels of a Depthwise tree under model_size_reg: a
#: level of such a tree scores at most two pairs of siblings, and that the
#: second pair reads the first one's marks is printed (Q41 of
#: w1089/probes7.txt). The order of three and more pairs is not (Q44 of
#: probes8.txt asks it), so a deeper tree is refused
comptime SIZED_DEPTHWISE_LEVELS = 3


def sized_drawn_rows_refusal() -> String:
    """(lane w1089h) The words of model_size_reg on a leafwise fit whose
    min_data_in_leaf counts a draw's rows (NS_VARIANT_DRAWN), one body for both
    columns."""
    return String(
        "model_size_reg with grow_policy Depthwise or Lossguide runs"
        " min_data_in_leaf=1 under a Bernoulli or Poisson bootstrap_type; leave"
        " one of them out"
    )


def ns_variant_for(
    min_child_hessian: Float64,
    has_split_constraints: Bool,
    drawn_rows: Bool = False,
    extended: Bool = False,
) -> Int:
    """The instantiation a fit runs; called once per fit. `drawn_rows`: a
    leaf's rows are the tree's sample's. `extended`: the fit's
    `TSplitConstraints.extended()` (read with `has_split_constraints`)."""
    if drawn_rows:
        if has_split_constraints and extended:
            return NS_VARIANT_DRAWN_EXTENDED
        return NS_VARIANT_DRAWN_CONSTRAINED if has_split_constraints else NS_VARIANT_DRAWN
    if has_split_constraints:
        if extended:
            return NS_VARIANT_EXTENDED
        return NS_VARIANT_CONSTRAINED
    if min_child_hessian >= Float64(0):
        return NS_VARIANT_HESSIAN_GUARD
    return NS_VARIANT_PLAIN


def monotone_one_hot_refusal(feature: Int) -> String:
    """(lane w1074c) The words of a monotone sign on a one-hot column under
    a method given by name: LightGBM's own (lightgbm 4.7.0 stops the fit
    with them under 'basic', 'intermediate' and 'advanced'), then what
    serves the column. One text for the device fit and the CPU fit."""
    return (
        String("The output cannot be monotone with respect to categorical")
        + " features under monotone_constraints_method 'basic',"
        + " 'intermediate' or 'advanced' (LightGBM's methods, and its"
        + " refusal); feature " + String(feature) + " is a one-hot column"
        + " with a constraint. Leave monotone_constraints_method unset for"
        + " it"
    )


struct TSplitConstraints(Copyable, Movable):
    """What a fit asks of the non-symmetric learner beyond
    `TTreeStructureSearcherOptions`: monotone constraints, interaction
    constraints, the L1 leaf penalty and the leaf step limit. Built once per
    fit and handed to every tree by reference; a fit that sets none of them
    has no instance.

    Features are the searcher's feature indices (the index
    `feature_weights` uses)."""

    var monotone: List[Int32]
    """Per feature: +1 the prediction never decreases in the feature, -1
    never increases, 0 free. Empty: no monotone constraint. On a one-hot
    column the direction is of the split-off category against the rest."""

    var group_offsets: List[Int]
    """Interaction groups in CSR form: group `g` is
    `group_features[group_offsets[g]:group_offsets[g + 1]]`. Empty: every
    feature may interact with every other."""

    var group_features: List[Int]

    var reg_alpha: Float32
    """L1 penalty on leaf values (soft threshold on the leaf's sum; an
    explicit `2 * reg_alpha * |value|` term in the gain). 0 off."""

    var max_delta_step: Float32
    """Largest absolute leaf value before the learning rate. 0 or below: no
    limit."""

    var monotone_penalty: Float32
    """LightGBM's `monotone_penalty`: splits on a constrained feature are
    forbidden above this depth and discounted just below it. 0 off."""

    var rows_rule: Bool
    """(audit w1056a) The fit is HistGradientBoosting's: scikit-learn's
    bounded search in place of XGBoost's (`leafwise_score_body.mojo`,
    "SCIKIT-LEARN'S BOUNDED CALCER"). The search planes are three: the summed
    Hessian (or weight, where the Hessian is 1), the gradient, and the rows
    themselves, whose count `min_child_hessian` then bounds; a side's gain is
    its gradient sum times its bounded value. Lossguide with an L2 score only;
    none of the three scalars above."""

    var monotone_method: Int
    """(lane w1074) LightGBM's `monotone_constraints_method` by its code
    (`gbdt/options/split_constraints_request.mojo` MONOTONE_METHOD_*): 0
    the word not given (the mid-point of a split's two values bounds its
    sides, and no other leaf; the leaf's own term at its bounded value: the
    search every fit ran before the word was read), 1 'intermediate' (each
    side is bounded by the other's value, and the leaves next to the split
    across an earlier constrained split are bounded again and scored again),
    2 'advanced' (those bounds held for each threshold of each feature), 3
    'basic' given by name (the mid-point bounds of code 0 with LightGBM's own
    term: the leaf's gain at its unbounded value, as under 1 and 2). Read
    with `monotone` only."""

    var rsm: Float64
    """(lane w1074) CatBoost's `rsm`: the share of the features with borders
    drawn anew, without replacement, at each split selection (each leaf of a
    Depthwise or Lossguide tree). 1 draws nothing."""

    var draw_seed: UInt64
    """The fit's seed, which with the tree, the leaf's depth and the leaf's
    id keys that draw (`split_feature_draw.mojo`)."""

    var set_feature: List[Int]
    """(lane w1070) The CATEGORY-SET columns of a `rows_rule` fit, ascending
    (scikit-learn's `categorical_features`): each is a one-hot column of the
    layout whose splits send a set of its categories left
    (`set_split_body.mojo`). Empty: the fit has none. A fit with some holds
    no other one-hot column."""

    var set_count: List[Int]
    """Per set column, the categories its fit's map holds: codes
    0 .. count - 1, the unseen category's code `count`."""

    var set_missing: List[Int32]
    """Per set column, its missing word (`set_split_body.set_missing_code`):
    the missing category's code when a training row is missing, -(code + 2)
    when only rows the trees are not grown on are, -1 for none."""

    var categorical: Bool
    """The fit was given categorical_features (the request's format 3),
    whether or not it names a column of this X (a boolean mask may select
    none): its rounds are the synchronous ones of a fit with per-leaf state
    (`shapes_tree`), so the bounded search runs with no other constraint."""

    var sized: Bool
    """(lane w1089d) CatBoost's `model_size_reg` was given: a symmetric fit's
    candidate splits on a category statistic no tree has used yet are scored
    down (`gbdt/methods/model_size_reg.mojo`, THE RULE). False: the fit
    scores every candidate at its own weight, as it always did."""

    var size_reg: Float64
    """The value of `model_size_reg`, at least 0; read with `sized` only."""

    def __init__(out self):
        self.sized = False
        self.size_reg = 0.0
        self.rows_rule = False
        self.categorical = False
        self.set_feature = List[Int]()
        self.set_count = List[Int]()
        self.set_missing = List[Int32]()
        self.monotone = List[Int32]()
        self.group_offsets = List[Int]()
        self.group_features = List[Int]()
        self.reg_alpha = Float32(0.0)
        self.max_delta_step = Float32(0.0)
        self.monotone_penalty = Float32(0.0)
        self.monotone_method = 0
        self.rsm = 1.0
        self.draw_seed = UInt64(0)

    def has_monotone(self) -> Bool:
        return len(self.monotone) > 0

    def group_count(self) -> Int:
        return len(self.group_offsets) - 1 if len(self.group_offsets) > 0 else 0

    def draws(self) -> Bool:
        """Whether features are drawn at each split selection."""
        return self.rsm < 1.0

    def refreshes(self) -> Bool:
        """Whether a split bounds leaves other than its own two sides
        ('intermediate' and 'advanced'): then one leaf splits a round, and
        the leaves it bounds are scored again before the next."""
        return (
            self.monotone_method == 1 or self.monotone_method == 2
        ) and self.has_monotone()

    def own_term_free(self) -> Bool:
        """(lane w1074c) Whether the method was GIVEN by one of LightGBM's
        three words (codes 1, 2 and 3): then the method is LightGBM's whole,
        and a candidate's gain is taken against the leaf's gain at its
        UNBOUNDED value (`leafwise_score_body.mojo`, THE LEAF'S OWN TERM).
        Code 0, the word not given, keeps the leaf's term at its bounded
        value."""
        return self.monotone_method != 0 and self.has_monotone()

    def extended(self) -> Bool:
        """Whether the fit runs the extended instantiation of the search
        (NS_VARIANT_EXTENDED): it draws features per leaf, or its monotone
        method was given by name (the leaf's own term under no bound; under
        'intermediate' and 'advanced' its splits bound other leaves too).
        Read once per fit."""
        return self.draws() or self.own_term_free()

    def check_method_one_hot(self, one_hot: List[Bool]) raises:
        """(lane w1074c) A method given by name is LightGBM's, and LightGBM
        stops a fit that constrains a categorical feature under each of its
        three methods: refuse a sign on a one-hot column in its words. One
        body for both columns; once per fit, by a fit whose method was given
        (`one_hot`: one flag a column; a column past the list is not
        one-hot)."""
        if not self.own_term_free():
            return
        for f in range(len(self.monotone)):  # driver-loop: over features (signs against the one-hot flags, once per fit)
            if self.monotone[f] != Int32(0) and f < len(one_hot) and one_hot[f]:
                raise Error(monotone_one_hot_refusal(f))

    def draw_only(self) -> Bool:
        """Whether the draw is all the spec asks: no value bound, no allowed
        set, no L1 penalty and no step limit. Such a fit takes the constrained
        search for its per-leaf feature rows and nothing else of it: every
        loss the non-symmetric learner has, and its own leaf estimate."""
        # ((lane w1089d) `sized`: model_size_reg given asks nothing of the
        # constrained learner either: a spec that carries it alone, or it and
        # the draw, passes where the draw alone passes; its own admission is
        # `check_sized_fit`)
        return (
            (self.draws() or self.sized)
            and not self.has_monotone()
            and self.group_count() == 0
            and not (self.reg_alpha > Float32(0.0))
            and not (self.max_delta_step > Float32(0.0))
        )

    def check_sized_fit(
        self,
        symmetric: Bool,
        loss_served: Bool,
        searcher_served: Bool,
        leafwise_served: Bool = True,
        depthwise_levels: Int = 0,
    ) raises:
        """(lane w1089d) The admission of `model_size_reg`, one body for both
        columns (the device fit, `gbdt/train.mojo`; the CPU fit,
        `gbdt/mojolearn_gbdt_host_run.mojo`), once per fit that gives it.
        Served: symmetric trees for the losses of one
        output (`split_constraints_request.symmetric_rule_loss`; CatBoost
        reads the parameter in every one of them, Q28 of the lane's probes),
        with or without rsm, feature_fraction below 1, monotone_constraints
        (lane w1089e: a level's weights count what the level kept) and
        feature combinations (lane w1089f: a combination counts its own
        distinct values); and (lane w1089h) Depthwise and Lossguide trees
        (`gbdt/methods/model_size_reg.mojo`, THE LEAFWISE TREES). Refused by
        name, each with what serves the fit: on those two policies a draw of
        features, the other split constraints, the ranking losses and
        scikit-learn's stage forms (`leafwise_served`: a statistic a tree
        left out may still be the most its leaves count, which no probe
        asked; the constraints are LightGBM's); a Depthwise fit of more than
        SIZED_DEPTHWISE_LEVELS levels (`depthwise_levels`: its max_depth, 0
        under the other policies); another loss
        (`loss_served`), and a
        ranking loss with Ordered boosting or the pointwise searcher
        (`searcher_served` False; lane w1089g: both serve every other
        loss, `gbdt/methods/size_reg_search.mojo`)."""
        if not self.sized:
            return
        if not symmetric and not (leafwise_served and self.draw_only() and not self.draws()):
            raise Error(
                "model_size_reg with grow_policy Depthwise or Lossguide runs"
                " without rsm, feature_fraction, monotone_constraints,"
                " interaction_constraints, reg_alpha, max_delta_step and the"
                " ranking losses; leave them out, or take grow_policy"
                " SymmetricTree"
            )
        if depthwise_levels > SIZED_DEPTHWISE_LEVELS:
            raise Error(
                "model_size_reg with grow_policy Depthwise runs a max_depth of"
                " at most " + String(SIZED_DEPTHWISE_LEVELS) + ", got "
                + String(depthwise_levels) + "; lower it, or take grow_policy"
                " Lossguide or SymmetricTree"
            )
        if not loss_served:
            raise Error(
                "model_size_reg supports CatBoost's losses of one output; leave"
                " it unset with MultiClass, MultiClassOneVsAll, MultiRMSE,"
                " lambdarank and rank_xendcg"
            )
        if not searcher_served:
            raise Error(
                "model_size_reg with a ranking loss runs boosting_type Plain"
                " with the default searcher; leave it unset with"
                " boosting_type='Ordered' and use_pointwise_searcher"
            )

    def has_sets(self) -> Bool:
        """Whether the fit has category-set columns."""
        return len(self.set_feature) > 0

    def set_at(self, feature: Int) -> Int:
        """The place of column `feature` among the set columns, -1 for a
        column that is none. Model structure only (per column, per split)."""
        for k in range(len(self.set_feature)):  # small-loop(the fit's category-set columns)
            if self.set_feature[k] == feature:
                return k
        return -1

    def shapes_tree(self) -> Bool:
        """Whether per-leaf state (value bounds, allowed-feature sets, a
        leaf's own category set) propagates down the tree. (A fit that draws
        features per leaf, lane w1074, holds per-leaf state too: the extended
        instantiation of the search adds `draws()` itself, so this test is
        the one the other fits ran.)"""
        return self.has_monotone() or self.group_count() > 0 or self.categorical

    def check_sets(self, one_hot: List[Bool]) raises:
        """(lane w1070) Refuse, by name, set columns the search cannot hold,
        against the layout's one-hot flags (one per column; a column past the
        list is not one-hot): one body for both columns, once per fit, nothing
        for a fit without set columns but the length test."""
        if len(self.set_feature) == 0:
            for f in range(len(one_hot) if self.rows_rule else 0):  # small-loop(one flag per column, once per fit)
                if one_hot[f]:
                    raise Error(
                        "the bounded search of HistGradientBoosting reads a"
                        " one-hot column only as a categorical feature"
                    )
            return
        if not self.rows_rule or not self.categorical:
            raise Error(
                "categorical features are split by category sets in"
                " HistGradientBoosting's bounded search only"
            )
        if len(self.set_count) != len(self.set_feature) or len(self.set_missing) != len(self.set_feature):
            raise Error("the category-set columns do not pair up with their counts")
        var sets = 0
        for k in range(len(self.set_feature)):  # small-loop(the fit's category-set columns, once per fit)
            var f = self.set_feature[k]
            if f < 0 or f >= len(one_hot) or not one_hot[f]:
                raise Error(
                    String("categorical feature ") + String(f)
                    + " is not held one bin a category by this fit's layout"
                )
            if k > 0 and f <= self.set_feature[k - 1]:
                raise Error("the category-set columns must ascend")
            # (255: `set_split_body.SET_MAX_CATEGORIES`, the cells of a one-byte one-hot column)
            if self.set_count[k] < 1 or self.set_count[k] > 255:
                raise Error(
                    String("categorical feature ") + String(f) + " holds "
                    + String(self.set_count[k])
                    + " categories; a category-set column holds 1 to 255"
                )
            if len(self.monotone) > f and self.monotone[f] != Int32(0):
                raise Error("Categorical features cannot have monotonic constraints.")
            sets += 1
        for f in range(len(one_hot)):  # small-loop(one flag per column, once per fit)
            if one_hot[f]:
                sets -= 1
        if sets != 0:
            raise Error(
                "a fit with categorical features holds no other one-hot column"
            )

    def check(self, n_features: Int) raises:
        """Refuse a spec the searcher cannot honor, by name."""
        # (widened: the `isfinite` this module already calls is Float64's)
        if not isfinite(Float64(self.reg_alpha)) or self.reg_alpha < Float32(0.0):
            raise Error("reg_alpha must be finite and nonnegative")
        # (0 or any value below it is no limit, as LightGBM documents:
        # "<= 0 means no constraint"; XGBoost's 0 is the same)
        if not isfinite(Float64(self.max_delta_step)):
            raise Error("max_delta_step must be finite (0 or below is no limit)")
        if not isfinite(Float64(self.monotone_penalty)) or self.monotone_penalty < Float32(0.0):
            raise Error("monotone_penalty must be finite and nonnegative")
        if self.monotone_method < 0 or self.monotone_method > 3:
            raise Error(
                "monotone_constraints_method must be 'basic', 'intermediate'"
                " or 'advanced'"
            )
        if not (self.rsm > 0.0 and self.rsm <= 1.0):
            raise Error("rsm must be a number in (0, 1]")
        if len(self.monotone) > 0 and len(self.monotone) != n_features:
            raise Error(
                String("monotone_constraints holds ")
                + String(len(self.monotone))
                + " entries for "
                + String(n_features)
                + " features"
            )
        for i in range(len(self.monotone)):  # driver-loop: over features (spec validation, once per fit)
            if self.monotone[i] < Int32(-1) or self.monotone[i] > Int32(1):
                raise Error("monotone_constraints entries must be -1, 0 or 1")
        var groups = self.group_count()
        if groups > 0 and self.group_offsets[groups] != len(self.group_features):
            raise Error("interaction_constraints: group offsets do not cover the feature list")
        for i in range(len(self.group_features)):  # driver-loop: over listed features (spec validation, once per fit)
            if self.group_features[i] < 0 or self.group_features[i] >= n_features:
                raise Error("interaction_constraints names a feature outside the data")

    def check_rows_fit(
        self, n_features: Int, lossguide: Bool, newton_pair: Bool,
        solved_pair: Bool,
    ) raises:
        """`check_fit` for a `rows_rule` fit, one body for both columns, once
        per fit. `lossguide`: the grow policy. `newton_pair`: a loss of one
        output with its Hessian on the search plane (RMSE, Logloss, Poisson,
        Gamma under NewtonL2) and Newton leaves, which the walker holds to the
        tree's bounds. `solved_pair`: a loss whose Hessian is 1 (MAE,
        Quantile under L2) and whose leaves are percentiles: the bounds shape
        the tree and not the leaves, as scikit-learn's
        `_update_leaves_values`."""
        self.check(n_features)
        if not lossguide or not (newton_pair or solved_pair):
            raise Error(
                "the bounded search of HistGradientBoosting requires"
                " grow_policy Lossguide and the score and leaves of its loss"
            )
        if (
            self.reg_alpha > Float32(0.0)
            or self.max_delta_step > Float32(0.0)
            or self.monotone_penalty > Float32(0.0)
        ):
            raise Error(
                "the bounded search of HistGradientBoosting takes no"
                " reg_alpha, max_delta_step or monotone_penalty"
            )
        if self.draws() or self.monotone_method != 0:
            raise Error(
                "the bounded search of HistGradientBoosting takes no rsm and"
                " no monotone_constraints_method"
            )

    def check_fit(
        self,
        n_features: Int,
        non_symmetric: Bool,
        pointwise_single_output: Bool,
        leaves_newton: Bool,
        leaves_gradient: Bool,
        score_newton: Bool,
        one_leaf_iteration: Bool,
    ) raises:
        """Refuse, by name, a fit the constrained learner does not carry.
        THE admission, one body for both columns (lane gbdt-constraints-5):
        the device fit (`doc_parallel_boosting.fit_with_test`, through
        `gbdt/options/split_constraints_admission.mojo`) and the CPU fit
        (`gbdt/host/gbdt_oracle_depthwise.mojo::_ns_fit_core`) each state
        the facts in their own option values and call this once per fit.

        - `non_symmetric`: Depthwise or Lossguide (the symmetric learner has
          one split per level, not one per leaf).
        - `pointwise_single_output`: RMSE, Logloss or CrossEntropy with one
          output. The exact (quantile) leaf estimate, the ranking losses'
          zero-average shift and the multi-output solves have no
          constrained form here.
        - `leaves_newton` / `leaves_gradient`: the leaf estimation method.
          The constrained walk is Newton's or Gradient's.
        - `score_newton` (NewtonL2 or NewtonCosine): monotone_constraints
          needs it together with Newton leaves, because the value bounds
          are mid-points of score-plane values, which are Newton steps only
          then (`leafwise_score_body.mojo`, rule 5).
        - `one_leaf_iteration`: reg_alpha is the one-step soft threshold of
          XGBoost and LightGBM, and the walker's line search accepts a
          point on the loss alone, which a thresholded step can lower.

        A monotone sign on a one-hot column is carried (rule 6); one on a
        CTR-encoded categorical feature never reaches here
        (`split_constraints_on_columns` refuses it)."""
        self.check(n_features)
        if self.draw_only():
            # (lane w1074) rsm alone: the search's per-leaf feature rows and
            # nothing else of the constrained learner, so no rule below is
            # asked. (lane w1074b) Under either kind of tree: a symmetric
            # tree draws once a level (`split_feature_draw.mojo`, THE RULE),
            # which its own searches read; its refusal stood here.
            return
        if not non_symmetric:
            raise Error(
                "monotone_constraints, interaction_constraints, reg_alpha and"
                " max_delta_step require grow_policy Depthwise or Lossguide"
            )
        if not pointwise_single_output:
            raise Error(
                "monotone_constraints, interaction_constraints, reg_alpha and"
                " max_delta_step support RMSE, Logloss and CrossEntropy"
            )
        if not leaves_newton and not leaves_gradient:
            raise Error(
                "monotone_constraints, interaction_constraints, reg_alpha and"
                " max_delta_step require leaf_estimation_method Newton or Gradient"
            )
        if self.has_monotone() and (not score_newton or not leaves_newton):
            raise Error(
                "monotone_constraints requires score_function NewtonL2 or"
                " NewtonCosine and leaf_estimation_method Newton: the value"
                " bounds are Newton steps"
            )
        if self.reg_alpha > Float32(0.0) and not one_leaf_iteration:
            raise Error(
                "reg_alpha requires leaf_estimation_iterations=1 (the one-step"
                " soft threshold)"
            )

    def symmetric_monotone(self) -> Bool:
        """(lane w1089d) Whether the spec is one a fit of SYMMETRIC trees
        carries by CatBoost's rule (`isotonic_body.mojo`, THE RULE):
        monotone signs, with or without the draw of features a level (rsm),
        and nothing else of the constrained learner. Read once per fit."""
        return (
            self.has_monotone()
            and not self.rows_rule
            and not self.categorical
            and self.group_count() == 0
            and not (self.reg_alpha > Float32(0.0))
            and not (self.max_delta_step > Float32(0.0))
            and not (self.monotone_penalty > Float32(0.0))
            and self.monotone_method == 0
        )

    def check_symmetric_fit(
        self,
        n_columns: Int,
        one_hot: List[Bool],
        loss_served: Bool,
        multiclass: Bool,
        leaves_newton_or_gradient: Bool,
        leaves_exact: Bool,
        searcher_served: Bool,
    ) raises:
        """(lane w1089d) The admission of monotone constraints on SYMMETRIC
        trees, one body for both columns (the device fit, `gbdt/train.mojo`;
        the CPU fit, `gbdt/mojolearn_gbdt_host_run.mojo`), once per fit. The
        spec is over the learner's columns (`split_constraints_on_columns`,
        which refuses a sign on a categorical feature held as target
        statistics). What CatBoost refuses is refused in its words (Q12 and
        Q16 of the lane's probes, catboost 1.2.10):

        - a sign on a one-hot column: "Monotone constraints may be imposed
          only on float features."
        - `multiclass`: "Monotone constraints is unsupported for multiclass."
        - `leaves_exact`: "Monotone constraints are unsupported for Exact
          leaves estimation method."

        and what this library's symmetric trainer does not carry yet is
        refused by name: MultiRMSE and LightGBM's two ranking losses
        (`loss_served`; the served ones,
        `split_constraints_request.symmetric_monotone_loss`, are those
        CatBoost serves, Q30 of the lane's probes, whose rule is known), a leaf
        estimate that is neither Newton's nor Gradient's, a ranking loss or
        MultiRMSE with Ordered boosting or the pointwise searcher
        (`searcher_served` False; both serve every other loss), and the other
        constraints of the
        Depthwise and Lossguide learner (interaction_constraints, reg_alpha,
        max_delta_step, monotone_penalty, monotone_constraints_method)."""
        self.check(n_columns)
        if not self.symmetric_monotone():
            raise Error(
                "interaction_constraints, reg_alpha, max_delta_step,"
                " monotone_penalty and monotone_constraints_method require"
                " grow_policy Depthwise or Lossguide; grow_policy"
                " SymmetricTree takes monotone_constraints alone"
            )
        for f in range(len(self.monotone)):  # driver-loop: over the columns (signs against the one-hot flags, once per fit)
            if self.monotone[f] != Int32(0) and f < len(one_hot) and one_hot[f]:
                raise Error("Monotone constraints may be imposed only on float features.")
        if multiclass:
            raise Error("Monotone constraints is unsupported for multiclass.")
        if leaves_exact:
            raise Error(
                "Monotone constraints are unsupported for Exact leaves"
                " estimation method."
            )
        if not loss_served:
            raise Error(
                "monotone_constraints with grow_policy SymmetricTree support"
                " CatBoost's losses of one output, not MultiRMSE, lambdarank"
                " or rank_xendcg"
            )
        if not leaves_newton_or_gradient:
            raise Error(
                "monotone_constraints with grow_policy SymmetricTree require"
                " leaf_estimation_method Newton or Gradient"
            )
        if not searcher_served:
            raise Error(
                "monotone_constraints with grow_policy SymmetricTree and a"
                " ranking loss or MultiRMSE run boosting_type Plain with the"
                " default searcher; leave boosting_type='Ordered' and"
                " use_pointwise_searcher out"
            )


struct TAllowedRows(Movable):
    """The allowed-feature sets of a tree under interaction constraints,
    one row per split (its two children share it) plus row 0, the root's
    (every feature). One body for the device driver (which stages the rows
    for its score kernel) and the CPU driver (which reads them).

    THE RULE (lane gbdt-constraints-5, from the references' source; quoted
    in `gbdt-refcheck-1-FINDINGS.md` section 4). Below a split on feature
    `f`, a node may split on:
    - every feature already on its path (XGBoost
      `FeatureInteractionConstraintHost::SplitImpl`, `constraints.cc` 58-101:
      "Permit features used in previous splits"), and
    - every feature of every group that holds ANY feature of the path: the
      UNION over the path, which is XGBoost's documented behaviour (the
      tutorial's `[[0, 1], [1, 3, 4]]` example allows `{0, 1, 3, 4}` below
      splits on 0 and 1) and its GPU code (`constraints.cu`: `node |=
      feature; left |= node; right |= node`). XGBoost's CPU code keeps only
      the groups that hold ALL path features, which contradicts its own
      tutorial on chained overlapping groups; that form is not taken.
    The root may split on every feature (`Query` returns all features for
    node 0). A feature in NO group is therefore allowed at the root, and
    below a split on it only the features already on the path are allowed
    (it adds no group). Without groups there is only row 0.
    Built once per fit; `begin_tree` resets it without allocating."""

    var n_features: Int
    var n_groups: Int
    var rows_used: Int
    var leaf_row: List[Int]
    """Row of each leaf id (kept only with groups)."""
    var allowed: List[UInt8]
    """`rows x n_features`: 1 where the row's nodes may split on the feature."""

    def __init__(out self, n_features: Int, rows: Int, n_groups: Int):
        self.n_features = n_features
        self.n_groups = n_groups
        self.rows_used = 1
        self.leaf_row = List[Int]()
        self.leaf_row.append(0)
        var cells = rows if n_groups > 0 else 1
        self.allowed = List[UInt8](length=cells * n_features, fill=UInt8(1))

    def begin_tree(mut self):
        self.rows_used = 1
        self.leaf_row.clear()
        self.leaf_row.append(0)

    def row_of(self, leaf: Int) -> Int:
        if self.n_groups == 0:
            return 0
        return self.leaf_row[leaf]

    def child_row(
        mut self, parent_leaf: Int, feature: Int, spec: TSplitConstraints
    ) -> Int:
        """The row the two children of `parent_leaf` share after a split on
        `feature`; 0 without groups. With groups it records the row for both
        children: the right child's id is the next one, as both drivers
        append leaves in id order, one per split.

        The children's set is the parent's (empty at the root, whose row 0
        is "every feature" and is not inherited) plus `feature` plus every
        feature of every group that holds `feature`: by induction the path's
        features and the union of their groups."""
        if self.n_groups == 0:
            return 0
        var nf = self.n_features
        var ng = self.n_groups
        var prow = self.leaf_row[parent_leaf]
        var row = self.rows_used
        self.rows_used += 1
        for ft in range(nf):  # driver-loop: over features (the allowed set of one new node)
            var inherited = UInt8(0)
            if prow != 0:
                inherited = self.allowed[prow * nf + ft]
            self.allowed[row * nf + ft] = inherited
        self.allowed[row * nf + feature] = UInt8(1)
        for g in range(ng):  # driver-loop: over interaction groups (one new node)
            var holds = False
            for k in range(spec.group_offsets[g], spec.group_offsets[g + 1]):  # driver-loop: over one group's features
                if spec.group_features[k] == feature:
                    holds = True
            if holds:
                for k in range(spec.group_offsets[g], spec.group_offsets[g + 1]):  # driver-loop: over one group's features
                    self.allowed[row * nf + spec.group_features[k]] = UInt8(1)
        self.leaf_row[parent_leaf] = row
        self.leaf_row.append(row)
        return row
