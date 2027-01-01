# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Training options, under CatBoost's own names.

Reference: `catboost/private/libs/options/`, principally
`catboost_options.cpp`, `boosting_options.cpp`, `oblivious_tree_options.cpp`,
`bootstrap_options.h` and `data_processing_options.cpp`. Their spellings are
kept exactly, including the ones this implementation does not honor yet, because a name
that differs from CatBoost's is a name somebody has to translate every time
they read their docs against our source.

**Every option carries an `honored` note.** An option that exists and is
ignored is worse than one that is absent: absent fails loudly, ignored fails
silently, and this repository has already spent a day on machinery that was
present and unreachable.

## A constructor default is not always the shipped default

Three of the values below do NOT come from the option's own constructor, and
reading only `oblivious_tree_options.cpp` gets them wrong:

- `max_leaves` is constructed at 31 (`oblivious_tree_options.cpp:24`) and
  then OVERWRITTEN to `1 << depth` for every policy but Lossguide
  (`catboost_options.cpp:993-1001`), which also refuses any user value that
  is not `1 << depth`. The literal 31 never reaches a symmetric tree.
- `border_count` is 128 on GPU and 254 on CPU
  (`data_processing_options.cpp:14-19`). This is a GPU implementation, so it is 128.
- `leaf_estimation_method` is constructed at `Gradient`
  (`oblivious_tree_options.cpp:14`) and then set per LOSS; RMSE gets
  `Newton` (`catboost_options.cpp:59-64`, `:304-306`).

So each entry below cites the line that actually decides the value, which is
not always the line that names the option.
"""


# THEIR INCLUDE, IN THEIR DIRECTION: `catboost_options.h` includes
# `loss_description.h` and `loss_description.cpp` includes nothing of
# theirs back, so this edge points one way and the graph stays acyclic.
from gbdt.options.loss_description import TLossDescription
from gbdt.targets.ranking_options import uses_grouped_rank_workspace
from gbdt.targets.kernel.pointwise_targets import (
    OBJECTIVE_CROSSENTROPY,
    OBJECTIVE_EXPECTILE,
    OBJECTIVE_EXPONENTIAL,
    OBJECTIVE_GAMMA,
    OBJECTIVE_HUBER,
    OBJECTIVE_LOGLINQUANTILE,
    OBJECTIVE_LOGLOSS,
    OBJECTIVE_LQ,
    OBJECTIVE_MAE,
    OBJECTIVE_MAPE,
    OBJECTIVE_MULTICLASS,
    OBJECTIVE_MULTICLASS_OVA,
    OBJECTIVE_MULTIRMSE,
    OBJECTIVE_POISSON,
    OBJECTIVE_PAIR_LOGIT,
    OBJECTIVE_QUANTILE,
    OBJECTIVE_QUERY_RMSE,
    OBJECTIVE_RMSE,
    OBJECTIVE_TWEEDIE,
    OBJECTIVE_YETI_RANK,
)
from std.memory import bitcast
from gbdt.ctrs.ctr import (
    CTR_BINARIZED_TARGET_MEAN_VALUE,
    CTR_BORDERS,
    CTR_BUCKETS,
    CTR_FEATURE_FREQ,
    TCtrConfig,
    TPrior,
    ctr_reads_target,
    ctr_type_name,
    get_default_priors,
    is_served_ctr_type,
    need_target_classifier,
)
from gbdt.ctrs.ctr_binarization import (
    BORDER_SELECTION_MEDIAN,
    BORDER_SELECTION_MIN_ENTROPY,
    BORDER_SELECTION_UNIFORM,
    TBinarizationOptions,
)


# --- grow_policy -----------------------------------------------------------
comptime GROW_SYMMETRIC = 0
comptime GROW_DEPTHWISE = 1
comptime GROW_LOSSGUIDE = 2
#: ONE PATH OF SPLITS (lane w1289d): Lossguide's grower, whose next leaf is one of the two the last split made
#: (greedy_search_helper_lossguide.mojo `region_select_leaves_to_split`), so a tree of depth d has at most d + 1 leaves. The
#: model is a non-symmetric tree like any other. CatBoost trains it on a GPU alone; here a CPU fit has the same answer.
comptime GROW_REGION = 3


@always_inline
def grows_leaf_by_leaf(p: Int) -> Bool:
    """Whether a round of the grower splits one leaf (Lossguide, Region)."""
    return p == GROW_LOSSGUIDE or p == GROW_REGION


def pinned_max_leaves(p: Int, depth: Int) -> Int:
    """The leaf count of every policy but Lossguide, whose user gives it: the full tree's, or a path's."""
    return depth + 1 if p == GROW_REGION else 1 << depth


def grow_policy_name(p: Int) -> String:
    if p == GROW_SYMMETRIC:
        return String("SymmetricTree")
    if p == GROW_DEPTHWISE:
        return String("Depthwise")
    if p == GROW_REGION:
        return String("Region")
    return String("Lossguide")


def grow_policy_from_name(name: String) raises -> Int:
    """Their `EGrowPolicy` spellings (`enums.h`), `FromString` semantics:
    the four by name; anything else raises
    by name rather than defaulting. An empty string is SymmetricTree, the
    constructed default (`oblivious_tree_options.cpp:23`)."""
    if name == "" or name == "SymmetricTree":
        return GROW_SYMMETRIC
    if name == "Depthwise":
        return GROW_DEPTHWISE
    if name == "Lossguide":
        return GROW_LOSSGUIDE
    if name == "Region":
        return GROW_REGION
    raise Error(
        "grow_policy must be SymmetricTree, Depthwise, Lossguide or Region, got '"
        + name + "'"
    )


# --- score_function --------------------------------------------------------
#
# `enum class EScoreFunction` -- `private/libs/options/enums.h:72-80`. THEIR
# ORDER AND THEIR VALUES, so a number read out of one of their configs means
# the same thing here.
#
# The shipped default is COSINE, not L2:
# `ScoreFunction("score_function", EScoreFunction::Cosine)` --
# `private/libs/options/oblivious_tree_options.cpp:22`. This implementation scored
# every level with L2 and had no option at all, so a run configured as stock
# CatBoost picked a DIFFERENT SPLIT AT EVERY LEVEL. Cosine is not a rescaled
# L2 -- it normalizes by `sqrt(sum(w * mu^2))`, so it ranks candidates by the
# ANGLE between the gradient and the step rather than by the raw drop.

comptime SCORE_FUNCTION_SOLAR_L2 = 0
comptime SCORE_FUNCTION_COSINE = 1
comptime SCORE_FUNCTION_NEWTON_L2 = 2
comptime SCORE_FUNCTION_NEWTON_COSINE = 3
comptime SCORE_FUNCTION_LOO_L2 = 4
comptime SCORE_FUNCTION_SAT_L2 = 5
comptime SCORE_FUNCTION_L2 = 6


def score_function_name(s: Int) -> String:
    if s == SCORE_FUNCTION_SOLAR_L2:
        return String("SolarL2")
    if s == SCORE_FUNCTION_COSINE:
        return String("Cosine")
    if s == SCORE_FUNCTION_NEWTON_L2:
        return String("NewtonL2")
    if s == SCORE_FUNCTION_NEWTON_COSINE:
        return String("NewtonCosine")
    if s == SCORE_FUNCTION_LOO_L2:
        return String("LOOL2")
    if s == SCORE_FUNCTION_SAT_L2:
        return String("SatL2")
    return String("L2")


def is_second_order_score_function(s: Int) raises -> Bool:
    """`IsSecondOrderScoreFunction` (`enum_helpers.cpp:830-846`).

    NewtonL2 and NewtonCosine are second order; Cosine, SolarL2, LOOL2
    and L2 are not. SatL2 is not in their switch at all; it is a score of the
    gradient sums and the weights as SolarL2 and LOOL2 are, so it is first
    order here (lane w1289c; it raised)."""
    if s == SCORE_FUNCTION_NEWTON_L2 or s == SCORE_FUNCTION_NEWTON_COSINE:
        return True
    if (
        s == SCORE_FUNCTION_COSINE
        or s == SCORE_FUNCTION_SOLAR_L2
        or s == SCORE_FUNCTION_LOO_L2
        or s == SCORE_FUNCTION_SAT_L2
        or s == SCORE_FUNCTION_L2
    ):
        return False
    raise Error(
        "Unknown score function " + score_function_name(s)
        + "; pass Cosine, NewtonCosine, L2 or NewtonL2"
    )


def is_pointwise_only_score_function(s: Int) -> Bool:
    """SolarL2, LOOL2 and SatL2 (lane w1289c): the doc-parallel searcher alone
    scores with them (`methods/score_calcer_body.mojo`), on one-output losses."""
    return s == SCORE_FUNCTION_SOLAR_L2 or s == SCORE_FUNCTION_LOO_L2 or s == SCORE_FUNCTION_SAT_L2


# --- bootstrap_type --------------------------------------------------------
#
# `enum class EBootstrapType` -- `private/libs/options/enums.h:92-98`. THEIR
# ORDER AND THEIR VALUES.
#
# The shipped default is BAYESIAN at `bagging_temperature` 1.0 --
# `bootstrap_options.h:15-18`. It is not a sampling refinement that can be
# skipped: `TWeakObjective::StochasticDer` runs `BootstrapAndFilter` BEFORE
# the derivatives are computed (`weak_objective_impl.h:31-36`), so every row's
# weight is multiplied by a fresh random draw once per tree, and the
# histogram, the split scores and the leaf values are all computed from the
# reweighted target. Stock CatBoost therefore grows a DIFFERENT tree from the
# one this implementation grows even when every other option matches.

comptime BOOTSTRAP_POISSON = 0
comptime BOOTSTRAP_BAYESIAN = 1
comptime BOOTSTRAP_BERNOULLI = 2
comptime BOOTSTRAP_MVS = 3
comptime BOOTSTRAP_NO = 4


def bootstrap_type_name(b: Int) -> String:
    if b == BOOTSTRAP_POISSON:
        return String("Poisson")
    if b == BOOTSTRAP_BAYESIAN:
        return String("Bayesian")
    if b == BOOTSTRAP_BERNOULLI:
        return String("Bernoulli")
    if b == BOOTSTRAP_MVS:
        return String("MVS")
    return String("No")


# --- leaf_estimation_method ------------------------------------------------
#
# `enum class ELeavesEstimation` -- `private/libs/options/enums.h:64-70`.
# THEIR ORDER AND THEIR VALUES.

comptime LEAF_ESTIMATION_GRADIENT = 0
comptime LEAF_ESTIMATION_NEWTON = 1
comptime LEAF_ESTIMATION_EXACT = 2
comptime LEAF_ESTIMATION_SIMPLE = 3
# 4 and 5 are not CatBoost's: the scikit-learn classes' two percentile leaves (gbdt/metrics/percentile_body.mojo
# LEAF_PERCENTILE_LINEAR, LEAF_PERCENTILE_LOWER), which no `leaf_estimation_method` text names


#: The most borders a numeric feature takes: the one-byte compressed index
#: holds 255 folds a feature (`grid_policy.policy_max_folds(POLICY_ONE_BYTE)`)
#: and `binarize_float_feature_kernel` stages a feature's borders in a
#: 256-slot shared table.
comptime MAX_BORDER_COUNT = 255

#: CatBoost's depth cap for the full-binary-tree policies
#: (`oblivious_tree_options.cpp:126-129`), which is also what the model text
#: reader holds (`model_text.load_model_text` refuses an oblivious tree past
#: depth 16).
comptime MAX_FULL_TREE_DEPTH = 16


def check_tree_limits(border_count: Int, max_depth: Int, lossguide: Bool) raises:
    """`train`'s limits on `border_count` and `max_depth`, ONE body for the
    device fit (`gbdt/train.mojo::train`) and the host column
    (`gbdt/mojolearn_gbdt_host_run.mojo`), so both refuse in the same words
    (lane gbdt-cpu-rest-4-tail, 2026-11-23). `train` had neither: a
    border count past 255 overran the binarize kernel's shared border table
    and the one-byte packing mask, and a SymmetricTree or Depthwise fit
    past depth 16 trained to the end and was refused by the model reader
    (an oblivious tree deeper than 16, a non-symmetric one past 65536
    nodes). Lossguide's depth is the per-leaf bound and is not capped, as in
    CatBoost's `Validate`; its tree is bounded by `max_leaves` (65536).
    Negative depths keep the searchers' own refusals."""
    if border_count < 1 or border_count > MAX_BORDER_COUNT:
        raise Error(
            "border_count must be in 1.." + String(MAX_BORDER_COUNT)
            + " (the one-byte compressed index holds 255 folds a feature);"
            " got " + String(border_count)
        )
    if not lossguide and max_depth > MAX_FULL_TREE_DEPTH:
        # `CB_ENSURE(MaxDepth <= 16, "Maximum tree depth is 16")`
        raise Error("Maximum tree depth is 16; got " + String(max_depth))


def simple_leaf_iterations_check(leaf_estimation_method: Int, iterations: Int) raises:
    """`catboost_options.cpp:338-341` on the RESOLVED count: Simple runs one
    iteration. The device's `set_leaves_estimation_default` and the host fit
    (gbdt/mojolearn_gbdt_host_run.mojo, the explicit count or 1) both call
    it (lane gbdt-cpu-rest-4-simple, 2026-11-23)."""
    if leaf_estimation_method == LEAF_ESTIMATION_SIMPLE and iterations != 1:
        raise Error(
            "Leaves estimation iterations can't be greater, than 1 for"
            " Simple leaf-estimation mode"
        )


def infinite_score_message(level: Int, live_leaves: Int) -> String:
    """THE ONE TEXT of the fit's "every split scored non-finite" stop
    (lane gbdt-units-10, 2026-11-23): every searcher and both columns raise
    it through this body, so the words are the same everywhere. It names the
    cause a user meets in practice and what to do; it changes no behaviour
    (no clamp, no new guard). The first sentence is CatBoost's own, kept so
    a search for their message finds ours.

    The cause it names: a loss with an EXPONENTIAL link (Poisson, Tweedie,
    LogLinQuantile) starts every approximation at zero, and one Newton step
    from there moves it by about the TARGET'S SCALE (Poisson's leaf is
    `sum(y - 1) / (count + l2_leaf_reg)`), not by its logarithm; times the
    learning rate the approximation passes ~88, `exp` of it passes float32's
    largest value (3.4e38), every derivative is then infinite and no split
    scores finite. Seen on targets in the thousands (verify fixtures
    gbdt-cat-rest and gbdt-weighted-symmetric on the `wide` input)."""
    return (
        "All splits have infinite score. Probably, numerical overflow occurs"
        " in loss function and/or split score calculation"
        " [level " + String(level) + ", live leaves " + String(live_leaves)
        + "]. Every candidate split scored non-finite: the loss or its"
        " derivatives overflowed float32. The usual cause is a loss with an"
        " exponential link (Poisson, Tweedie, LogLinQuantile) on a target"
        " whose values are large: from the zero start one Newton step moves"
        " the approximation by about the target's scale, and exp of it passes"
        " float32's largest value (3.4e38) once the step exceeds about 88."
        " Rescale the target to smaller values, or raise"
        " leaf_estimation_iterations (the line search bounds each step), or"
        " lower learning_rate; for any other loss, increase l2_leaf_reg or"
        " lower learning_rate."
    )


def pointwise_policy_check(use_pointwise_searcher: Bool, grow_policy: Int) raises:
    """THE ONE REFUSAL of `use_pointwise_searcher` under Depthwise or
    Lossguide, for the device fit (`gbdt/train.mojo::train`,
    `doc_parallel_boosting.fit_with_test`) and the host fit
    (`gbdt/mojolearn_gbdt_host_run.mojo`) alike (lane gbdt-pw-multiclass,
    2026-11-23: it was four restatements of one sentence). Both columns call
    it before `simple_leaves_check`, so a Depthwise pointwise fit with Simple
    leaves refuses in this text on both."""
    if use_pointwise_searcher and grow_policy != GROW_SYMMETRIC:
        raise Error(
            "use_pointwise_searcher grows symmetric (oblivious) trees only;"
            " grow_policy=" + grow_policy_name(grow_policy)
            + " needs use_pointwise_searcher=False"
        )


def simple_leaves_check(
    leaf_estimation_method: Int,
    multi_output: Bool,
    ordered: Bool,
    non_symmetric: Bool,
    use_pointwise_searcher: Bool,
) raises:
    """THE ONE ADMISSION of `leaf_estimation_method=Simple`, for the device
    fit (`gbdt/train.mojo::train`, right after `set_leaves_estimation_default`)
    and the host fit (gbdt/mojolearn_gbdt_host_run.mojo) alike (lane
    gbdt-cpu-rest-4-simple, 2026-11-23).

    Simple is their `NeedEstimation() == false` (`greedy_subsets_searcher.h:
    67-69`): the greedy SymmetricTree searcher's own leaves stand
    (`compute_leaf_values_kernel`, `searcher_leaf_body.searcher_leaf_value`,
    one value a leaf from the weight plane and the first gradient plane) and
    only the learn permutation's cursor takes them. That is what both columns
    train. Two families have no such leaves, so they are refused here, before
    any tree, in these words on both columns:
    - the multi-output losses (MultiClass, MultiClassOneVsAll, MultiRMSE):
      the searcher's leaf is one-dimensional; before this check the device
      wrote a one-value-a-leaf tree into a multi-dimensional model;
    - Ordered boosting, Depthwise / Lossguide and the pointwise searcher:
      each returns a structure only and estimates every tree through the
      walker, which has no Simple arm (the device reached
      `_estimate_and_apply`'s "a walk reached no device walker" at the first
      tree, the host refused by name)."""
    if leaf_estimation_method != LEAF_ESTIMATION_SIMPLE:
        return
    if multi_output:
        raise Error(
            "leaf_estimation_method=Simple keeps the structure searcher's own"
            " leaves, one value per leaf; the multi-output losses"
            " (MultiClass, MultiClassOneVsAll, MultiRMSE) need one per"
            " dimension: use Newton or Gradient"
        )
    var arm = String("")
    if ordered:
        arm = String("boosting_type='Ordered'")
    elif non_symmetric:
        arm = String("grow_policy Depthwise / Lossguide")
    elif use_pointwise_searcher:
        arm = String("use_pointwise_searcher")
    if arm != String(""):
        raise Error(
            "leaf_estimation_method=Simple keeps the structure searcher's own"
            " leaves; " + arm + " searches the structure only and estimates"
            " every tree, so it has none to keep: use Newton or Gradient"
        )


def querywise_pointwise_leaf_check(use_pointwise_searcher: Bool, grouped: Bool, leaf_estimation_method: Int) raises:
    """THE ONE ADMISSION of the leaf method on the grouped pointwise search
    (QueryRMSE, PairLogit, YetiRank under use_pointwise_searcher), for the
    device fit (gbdt/methods/doc_parallel_boosting.mojo) and the host fit
    (gbdt/mojolearn_gbdt_host_run.mojo) alike (lane bm-trees, 2026-11-22:
    the host accepted Simple there while the device refused it). The
    pointwise searcher returns a structure, then the native grouped oracle
    estimates its leaves; CatBoost Simple instead keeps the bootstrapped
    search-stat leaves, so routing it through the oracle would silently
    change the algorithm. `leaf_estimation_method` is the resolved code (the
    default is Newton)."""
    if use_pointwise_searcher and grouped:
        if leaf_estimation_method != LEAF_ESTIMATION_NEWTON and leaf_estimation_method != LEAF_ESTIMATION_GRADIENT:
            raise Error(
                "querywise use_pointwise_searcher requires Newton or Gradient"
                " leaf estimation; Simple search-stat leaves and Exact are"
                " not implemented on this arm"
            )


@fieldwise_init
struct CatBoostOptions(Copyable, Movable):
    """Their option names, their defaults, and what this implementation honors."""

    var depth: Int
    """`depth`. CatBoost's default is 6. HONORED: `run_tree`'s `max_depth`."""

    var grow_policy: Int
    """`grow_policy`. Default SymmetricTree. HONORED for all three of
    CatBoost's GPU policies since 2026-08-23 (DEVIATION 259): SymmetricTree
    is `run_tree_layout` / the pointwise searcher; Depthwise and Lossguide
    are `greedy_subsets_searcher/greedy_search_helper_depthwise.
    fit_non_symmetric_tree`, carried by `doc_parallel_boosting.fit_with_test`
    through their `NeedEstimation` arm, applied by
    `models/add_non_symmetric_tree_doc_parallel.mojo` (their
    `TAddModelDocParallel<TNonSymmetricTree>`), and written as `ntree`
    records by `models/model_text.mojo`. Region is Lossguide's grower over
    one path of splits (`GROW_REGION`). `pixi run check-grow-policy` gates the dispatch."""

    var max_leaves: Int
    """`max_leaves`. **Default `1 << depth`, which is 64 at the default depth
    of 6, NOT the 31 the option is constructed with.** For every policy but
    Lossguide, CatBoost overwrites the constructed 31 with `1 << MaxDepth` and
    refuses any user value that differs (`catboost_options.cpp:993-1001`,
    error text "max_leaves option works only with lossguide tree growing").

    HONORED as a terminating condition in the same sense theirs is:
    `ShouldTerminate` stops the tree at `leafCount >= Options.MaxLeaves`
    (`greedy_search_helper.cpp:678-683`), and at `1 << depth` that bound is
    reached exactly when the depth bound is. `check()` enforces the equality
    for every policy but Lossguide so that a caller who sets 31 by hand gets
    CatBoost's refusal rather than a tree silently truncated to depth 5;
    under Lossguide it is the LEAF BUDGET, the user's number, and the only
    bound their Validate puts on it is `<= 1 << 16`
    (`oblivious_tree_options.cpp:130-133`). Since 2026-08-23 (DEVIATION 259)
    `train(grow_policy="Lossguide", max_leaves=...)` reads it."""

    var min_data_in_leaf: Int
    """`min_data_in_leaf`. Default 1.

    **CatBoost IGNORES this option under SymmetricTree.** `IsTerminalLeaf`
    guards the size test with `Options.Policy != EGrowPolicy::SymmetricTree`
    (`greedy_search_helper.cpp:685`), so on the only policy this option
    struct can currently select, their leaf-size test never runs. Our score
    kernel has no minimum-count test either, which for SymmetricTree is
    agreement and not a gap.

    **IT IS LIVE UNDER DEPTHWISE AND LOSSGUIDE** (2026-08-22 in the
    searcher, 2026-08-23 from `train()`, DEVIATION 259): `is_terminal_leaf`
    runs their size test, boundary included -- theirs is `leaf.Size <=
    MinLeafSize`, so a minimum of 1 marks a ONE-ROW LEAF TERMINAL rather
    than permitting it. `checks/depthwise_check.mojo` claim 5 probes that
    `<=` at a leaf size that actually occurs, and `check-grow-policy` claim
    3 shows 1 vs 500 move a boosted model under both policies.

    `check()` refuses anything but 1 UNDER SYMMETRICTREE. That is STRICTER
    than CatBoost, which accepts any value there and discards it
    (`greedy_search_helper.cpp:685`), and it is kept because an option that
    is accepted and dropped is the failure CONTRIBUTING.md (Evidence must be able to fail) names; their
    own docs say the option "can be used only with the Lossguide and
    Depthwise growing policies"."""

    var l2_leaf_reg: Float32
    """`l2_leaf_reg`. Default 3.0 (`oblivious_tree_options.cpp:15`, and
    `GetEstimationMethodDefaults` returns the same 3.0 for RMSE,
    `catboost_options.cpp:38`). HONORED: `run_tree_layout` takes it and passes
    it to both the score kernel's `lambda_l2` and the leaf estimator's `l2`.
    The probe entry points in the same file still hardcode 1.0; they are
    checks, not the training path.

    A zero is not a zero: CatBoost substitutes `1e-20` for it after the
    defaults are resolved (`catboost_options.cpp:357-359`), so that the leaf
    denominator can never be the raw leaf weight. `l2_leaf_reg_effective()`
    below is that substitution and is what a caller should pass down."""

    var score_function: Int
    """`score_function`. **Default Cosine**, which is CatBoost's shipped
    default (`oblivious_tree_options.cpp:22`), NOT L2. HONORED for Cosine,
    NewtonCosine, L2 and NewtonL2: the score kernel selects the calcer at
    comptime. SolarL2, SatL2 and LOOL2 are the doc-parallel searcher's alone
    (`is_pointwise_only_score_function`): `check()`, which is the greedy
    searcher's, refuses them."""

    var model_size_reg: Float32
    """`model_size_reg`. Default 0.5 (`oblivious_tree_options.cpp:28`). It
    feeds `UpdateFeatureWeightsForBestSplits`, which the score kernel then
    multiplies into every gain (`compute_scores.cu:136-137`).

    NOT HONORED, and **NO LONGER A NO-OP, as of the day `train()` gained a
    categorical path.** The paragraph that stood here said the function
    fills the weight vector with 1.0 and RETURNS EARLY when the CTR count is
    zero, so that nothing diverged until CTRs landed. The first half is
    still true and the conclusion is now false, so it is deleted rather than
    annotated: with CTR columns present, `GetCtrsCount() != 0` and the early
    return at `update_feature_weights.cpp:20-22` is not taken. Every CTR
    column that is not yet USED then gets

        pow(1 + maxCtrUniqueValues / maxUniqueValues, -modelSizeReg)

    (`:27-44`) instead of 1.0, and the score kernel multiplies that into
    every gain (`compute_scores.cu:136-137`). So a CTR fit here scores CTR
    candidates HIGHER than stock CatBoost does, by exactly that factor, and
    that is a live divergence rather than a dormant one. `check()` still
    refuses any value but 0.5, which no longer makes the option safe -- it
    only keeps it from being TWO divergences."""

    var border_count: Int
    """`border_count`. **Default 128, not 254.** The value is task-type
    dependent: `type == ETaskType::GPU ? 128 : 254`
    (`data_processing_options.cpp:14-19`), and this is the GPU implementation. 254 is
    CatBoost's CPU default and was ours by mistake, which is a quantization
    twice as fine as stock CatBoost on this backend.

    NOT HONORED: quantization is not implemented, so the implementation consumes fold counts
    a caller has already produced. This is the option that would drive them,
    and the number it would drive them to is 128."""

    var leaf_estimation_method: Int
    """`leaf_estimation_method`. **Default Newton for RMSE.** The option is
    constructed at `Gradient` (`oblivious_tree_options.cpp:14`) and then
    replaced per loss: `GetEstimationMethodDefaults` returns `Newton` for
    RMSE (`catboost_options.cpp:59-64`) and `SetLeavesEstimationDefault`
    installs it (`catboost_options.cpp:304-306`).

    HONORED at Newton. It matters that this is Newton rather than Simple,
    because `NeedEstimation()` is `LeavesEstimationMethod != Simple`
    (`greedy_subsets_searcher.h:67-69`): under the shipped default CatBoost
    RE-ESTIMATES every leaf after the structure search rather than keeping the
    value the search produced. See `leaves_estimation.mojo` for why the two
    land on the same number for MSE at one iteration.

    Gradient is refused even though it also coincides for MSE, because it
    coincides only for MSE and a silent agreement is not an implementation."""

    var leaf_estimation_iterations: Int
    """`leaf_estimation_iterations`. Default 1 for RMSE
    (`catboost_options.cpp:61`, then `:316-321`). HONORED only at 1: the leaf
    estimator is the single Newton step, which is the branch their walker
    takes at `Iterations == 1` before any backtracking exists
    (`descent_helpers.cpp:149-154`). `check()` refuses anything larger.

    `leaf_estimation_backtracking` (default `AnyImprovement`,
    `oblivious_tree_options.cpp:21`) is deliberately absent rather than
    present-and-ignored: at one iteration their walker returns before a step
    estimator is ever constructed, so the option has no effect to honor."""

    var random_strength: Float32
    """`random_strength`. **CatBoost's default is 1.0 and OURS IS 0.0**
    (`oblivious_tree_options.cpp:17`), one of only three places this implementation's
    default differs from theirs; the others are `bootstrap_type` and
    `determinism`.

    HONORED, and what it does depends on WHICH SEARCHER grows the tree.
    Both arms compute the same three factors -- the model-length multiplier
    `CalcScoreModelLengthMult(n, iteration * learning_rate)`, a standard
    deviation of the weak target, and this option -- and hand the product
    to the cosine calcer as `ScoreStdDev`, which draws
    `NextNormal(GlobalSeed + FeatureId)` after four seed advances
    (`score_calcers.cuh:159-167`).

      * `use_pointwise_searcher=True`, their
        `TDocParallelObliviousTreeSearcher`: THE NOISE CHANGES THE MODEL.
        The gain is `noisyScore - scoreBeforeSplit` where
        `scoreBeforeSplit` is an UNNOISED host scalar carried from the
        previous level (`kernel/pointwise_scores.cu:396-402`), so the draw
        survives into the argmin.
      * the default greedy searcher, their `TGreedySubsetsSearcher`: THE
        NOISE CANCELS. `beforeSplitCalcer` is copied from the calcer after
        `NextFeature` (`compute_scores.cu:85`), so it carries the same
        `GlobalSeed + FeatureId` and `GetScore()` adds it the same draw;
        `gain = score - scoreBefore` (`:134`) removes it exactly in real
        arithmetic and to within `ulp(noise)` in float32. That is
        CatBoost's own behaviour on this searcher, not a gap here.

    So a non-zero value is honored on both arms and is only VISIBLE on one.
    Refused below when the score function is L2 or NewtonL2, where no
    calcer of theirs has a noise term at all.

    The DEFAULT stays 0.0 rather than moving to CatBoost's 1.0 because the
    shipped searcher is the greedy one, where 1.0 buys nothing but rounding
    -- and because every benchmark in this repository is pinned against
    CatBoost at `random_strength=0` on both sides."""

    var rsm: Float32
    """`rsm`, the share of the features drawn anew at each split selection.
    Default 1.0 (every feature). Below 1.0 each leaf of a Depthwise or
    Lossguide tree takes its own draw, and each level of a SymmetricTree
    one draw its leaves share."""

    # --- boosting_options.cpp, which had NO representative here at all ------

    var learning_rate: Float32
    """`learning_rate`. **Default 0.03** (`boosting_options.cpp:10`).

    `doc_parallel_boosting.fit` defaulted to 0.3, a tenfold larger step than
    stock CatBoost, which changes every prediction of every fit that did not
    pass one explicitly. HONORED: it is their `step`, applied by
    `iterationModel.Rescale(step)` (`doc_parallel_boosting.h:389-391`) and
    folded into `add_model_value_kernel` here.

    CatBoost also RETUNES this from the data when the user set neither it nor
    the three leaf-estimation options (`options_helper.cpp:269-288`, a fitted
    curve in `iterationCount` and `learnObjectCount`). That retune is not
    implemented: it needs the row count and the loss at option-resolution time, and
    substituting a guess for a fitted curve is exactly the silent deviation
    this file exists to prevent. 0.03 is the value their curve backs off to."""

    var iterations: Int
    """`iterations`. Default 1000 (`boosting_options.cpp:13`). HONORED as
    `fit`'s `n_estimators`, which is a required argument there rather than a
    defaulted one, so nothing can run on an unstated tree budget."""

    var boost_from_average: Bool
    """`boost_from_average`. Default false (`boosting_options.cpp:17`);
    their data-dependent auto-true (`AdjustBoostFromAverageDefaultValue`)
    is resolved by `train`, not here, following their layering. IMPLEMENTED
    2026-08-22 for RMSE, Logloss and CrossEntropy: `fit_with_test` seeds
    every cursor with `CalcOptimumConstApprox`
    (`gbdt/metrics/optimal_const_for_loss.mojo`) and the model records the
    bias (`doc_parallel_boosting.h:174-182`, `:434`). `check()` here
    validates the flag against the implemented loss set."""

    # --- bootstrap_options.h, and this one changes the tree -----------------

    var bootstrap_type: Int
    """`bootstrap` / `type`. **CatBoost's default is Bayesian and OURS IS No**,
    the third and largest place this implementation's default differs from theirs
    (`bootstrap_options.h:18`).

    Not a preference and not a tuning choice. `BootstrapAndFilter` runs once
    per tree BEFORE any derivative is computed
    (`weak_objective_impl.h:31-36`), multiplying every row's weight by a fresh
    random draw, so under stock defaults the histogram, the split scores and
    the leaf values are all computed from a reweighted target. Nothing in this
    implementation samples, so `No` is the value that describes what actually happens,
    and `check()` refuses the rest rather than accepting a name it discards.

    The consequence to state plainly: **a shipped-defaults run of this implementation is
    not a shipped-defaults run of CatBoost**, and any comparison between them
    has to say so."""

    var bagging_temperature: Float32
    """`bagging_temperature`. Default 1.0 (`bootstrap_options.h:16`). Belongs
    to Bayesian bootstrap only. NOT HONORED, and inert while `bootstrap_type`
    is `No`. Carried at their value so the struct is theirs field for field."""

    var subsample: Float32
    """`subsample`. Default 0.66 (`bootstrap_options.h:15`). Belongs to
    Bernoulli, Poisson and MVS. NOT HONORED, and inert while `bootstrap_type`
    is `No`. Their own validator refuses it beside Bayesian
    (`bootstrap_options.cpp:15-19`), so at their default it is unreachable
    too."""

    def l2_leaf_reg_effective(self) -> Float32:
        """`l2_leaf_reg`, with CatBoost's zero substitution applied.

            if (treeConfig.L2Reg == 0.0f) { treeConfig.L2Reg = 1e-20f; }

        -- `catboost_options.cpp:357-359`. They perform this once while
        resolving defaults, so every consumer downstream of that point sees
        the substituted value; here it is a call because the options struct is
        immutable at the point the training path reads it.
        """
        if self.l2_leaf_reg == Float32(0.0):
            return Float32(1e-20)
        return self.l2_leaf_reg

    @staticmethod
    def default() -> Self:
        """CatBoost's defaults, with two deliberate departures.

        `random_strength` is 0.0 rather than 1.0 and `bootstrap_type` is `No`
        rather than `Bayesian`. `bootstrap_type` is unimplemented; the score
        noise IS implemented and 1.0 would pass `check()`, but the shipped
        searcher is the one where CatBoost's own noise cancels, so 0.0 is
        still the value that describes what a default fit does.

        Everything else is theirs, at the line that DECIDES the value rather
        than the line that names it: depth 6, SymmetricTree, max_leaves
        `1 << depth` = 64 (`catboost_options.cpp:993-1001`), min_data_in_leaf
        1, l2_leaf_reg 3.0, score_function Cosine, model_size_reg 0.5,
        border_count 128 for GPU (`data_processing_options.cpp:14-19`),
        leaf_estimation_method Newton for RMSE
        (`catboost_options.cpp:59-64`), leaf_estimation_iterations 1, rsm 1.0,
        learning_rate 0.03 (`boosting_options.cpp:10`), iterations 1000,
        boost_from_average false, bagging_temperature 1.0, subsample 0.66.
        """
        return Self(
            6, GROW_SYMMETRIC, 1 << 6, 1, 3.0, SCORE_FUNCTION_COSINE, 0.5,
            128, LEAF_ESTIMATION_NEWTON, 1, 0.0, 1.0,
            0.03, 1000, False,
            BOOTSTRAP_NO, 1.0, 0.66,
        )

    def check(self) raises:
        """Refuse what is not honored, by name.

        The rule this enforces: an option that is present and ignored is
        worse than one that is absent, because absent fails loudly and
        ignored fails silently.
        """
        # All three GPU policies are grown since 2026-08-23 (DEVIATION
        # 259), and Region since lane w1289d; anything else has no searcher.
        if (
            self.grow_policy != GROW_SYMMETRIC
            and self.grow_policy != GROW_DEPTHWISE
            and not grows_leaf_by_leaf(self.grow_policy)
        ):
            raise Error("grow_policy code " + String(self.grow_policy) + " names no searcher")
        # `CB_ENSURE(MaxDepth <= 16, "Maximum tree depth is 16")` applies to
        # the FULL-BINARY-TREE policies (`IsBuildingFullBinaryTree`:
        # SymmetricTree and Depthwise, `enum_helpers.cpp:870-875`,
        # `oblivious_tree_options.cpp:126-129`); Lossguide's depth is the
        # per-leaf bound and their Validate does not cap it
        if self.depth < 1:
            raise Error("depth must be at least 1; got " + String(self.depth))
        if self.grow_policy != GROW_LOSSGUIDE and self.depth > MAX_FULL_TREE_DEPTH:
            raise Error("Maximum tree depth is 16; got " + String(self.depth))
        # `CB_ENSURE(MaxLeaves == 1u << MaxDepth, "max_leaves option works
        # only with lossguide tree growing")` -- `catboost_options.cpp:993`.
        # Theirs is a hard refusal for every policy but Lossguide, and the
        # value is not merely cosmetic: `ShouldTerminate` stops the tree at
        # `leafCount >= MaxLeaves` (`greedy_search_helper.cpp:678-683`), so
        # the option's constructed 31 would cap a depth-6 symmetric tree at
        # 32 leaves, which is depth 5.
        if self.grow_policy != GROW_LOSSGUIDE:
            if self.max_leaves != pinned_max_leaves(self.grow_policy, self.depth):
                raise Error(
                    "max_leaves option works only with lossguide tree"
                    " growing; for "
                    + grow_policy_name(self.grow_policy)
                    + " it is the tree's own count, which is "
                    + String(pinned_max_leaves(self.grow_policy, self.depth))
                    + " at depth "
                    + String(self.depth)
                    + "; got "
                    + String(self.max_leaves)
                )
        else:
            # `oblivious_tree_options.cpp:130-133`
            if self.max_leaves < 2 or self.max_leaves > (1 << 16):
                raise Error(
                    "Maximum leaves count for Lossguide grow policy is"
                    " 65536 (and at least 2); got "
                    + String(self.max_leaves)
                )
        # `leaf_estimation_method` and `leaf_estimation_iterations` were
        # REFUSED HERE until 2026-08-21, when the descent walker, the
        # Gradient arm and the Exact weighted-quantile estimator landed.
        # The refusals are deleted rather than annotated, per the rule
        # that a document a result falsifies is part of the result.
        #
        # `Simple` turns the estimator OFF (`NeedEstimation()` is
        # `LeavesEstimationMethod != Simple`, `greedy_subsets_searcher.h:
        # 67-69`) and leaves the greedy SymmetricTree searcher's own leaf
        # values standing; lane gbdt-cpu-rest-4-simple (2026-11-23) trains
        # it on both columns there and refuses it where no searcher leaf
        # exists, through the one admission the fits call
        # (`simple_leaves_check`; this record has no loss, boosting type or
        # searcher field, so only the policy is read here).
        simple_leaves_check(
            self.leaf_estimation_method, False, False,
            self.grow_policy != GROW_SYMMETRIC, False,
        )
        if self.leaf_estimation_iterations >= 0:
            simple_leaf_iterations_check(
                self.leaf_estimation_method, self.leaf_estimation_iterations
            )
        if self.leaf_estimation_iterations < -1:
            raise Error(
                "leaf_estimation_iterations must be -1 (their"
                " TOption::NotSet, letting the loss decide) or >= 0; got "
                + String(self.leaf_estimation_iterations)
            )
        if self.random_strength < 0.0:
            raise Error(
                "random_strength must be >= 0; got "
                + String(self.random_strength)
            )
        if self.random_strength != 0.0 and (
            self.score_function == SCORE_FUNCTION_L2
            or self.score_function == SCORE_FUNCTION_NEWTON_L2
        ):
            # NARROWER THAN THE OLD BLANKET REFUSAL, AND STILL A REFUSAL.
            # `TCosineScoreCalcer` is the ONLY one of their five calcers
            # with a noise term (`score_calcers.cuh:159-167`);
            # `TL2ScoreCalcer` (`:40-69`), `TSolarScoreCalcer`,
            # `TLOOL2ScoreCalcer` and `TSatL2ScoreCalcer` have none. So
            # under L2 or NewtonL2 the option is accepted and discarded by
            # CATBOOST ITSELF. Copying that silence would leave a knob that
            # reads as live and is not, which this implementation refuses on
            # principle even where CatBoost does not.
            raise Error(
                "random_strength="
                + String(self.random_strength)
                + " does nothing under score_function="
                + score_function_name(self.score_function)
                + ": only the Cosine scores carry the noise term, the L2"
                " scores have none. Use Cosine or NewtonCosine, or set"
                " random_strength to 0.0."
            )
        # (lane w1074) rsm below 1 is served: each leaf of a Depthwise or
        # Lossguide tree takes its own draw (`gbdt/methods/
        # greedy_subsets_searcher/split_feature_draw.mojo`). (lane w1074b)
        # And each LEVEL of a symmetric tree, the draw its leaves share: the
        # refusal of a symmetric tree stood here.
        if not (self.rsm > 0.0 and self.rsm <= 1.0):
            raise Error("rsm must be a number in (0, 1]")
        if (
            self.score_function != SCORE_FUNCTION_COSINE
            and self.score_function != SCORE_FUNCTION_NEWTON_COSINE
            and self.score_function != SCORE_FUNCTION_L2
            and self.score_function != SCORE_FUNCTION_NEWTON_L2
        ):
            raise Error(
                "score_function="
                + score_function_name(self.score_function)
                + " is not a score of the greedy searcher (Cosine,"
                " NewtonCosine, L2 and NewtonL2 are); the pointwise searcher"
                " computes SolarL2, LOOL2 and SatL2"
            )
        if self.model_size_reg != 0.5:
            raise Error(
                "model_size_reg is not implemented; UpdateFeatureWeightsForBest"
                "Splits is not written, so every feature weight is 1.0 and"
                " any value but the default 0.5 would be silently discarded."
                " NOTE that at 0.5 this is no longer a no-op either once a"
                " fit has CTR columns -- see the option's docstring"
            )
        if self.min_data_in_leaf < 0:
            raise Error(
                "min_data_in_leaf must be non-negative; got "
                + String(self.min_data_in_leaf)
            )
        if self.grow_policy == GROW_SYMMETRIC and self.min_data_in_leaf != 1:
            raise Error(
                "min_data_in_leaf does nothing under SymmetricTree: CatBoost"
                " itself ignores it there and the symmetric score kernel"
                " applies no minimum-count test, so it is refused rather than"
                " accepted and discarded; leave it at 1, or use it with"
                " grow_policy Depthwise or Lossguide"
            )
        # The three boosting options, all honored. `boost_from_average`
        # (IMPLEMENTED 2026-08-22) is validated against the losses whose
        # CalcOptimumConstApprox arm exists
        # (`gbdt/metrics/optimal_const_for_loss.mojo`); their own ENSURE
        # (`catboost_options.cpp:705-709`) allows the quantile family too,
        # whose constant needs the unimplemented CalcSampleQuantile.
        if self.learning_rate <= 0.0:
            raise Error(
                "learning_rate must be positive; got "
                + String(self.learning_rate)
            )
        if self.iterations < 1:
            raise Error(
                "Iterations count should be positive; got "
                + String(self.iterations)
            )
        # `boost_from_average`'s loss validation is THEIR loss-aware
        # ENSURE (`catboost_options.cpp:703-711`) and this struct does not
        # carry the loss, so it lives where the loss is known: `train`'s
        # resolver raises by name for losses whose CalcOptimumConstApprox
        # arm is not implemented. Nothing to check here.
        # Bootstrap. Theirs defaults to Bayesian at temperature 1.0 and
        # reweights every row once per tree BEFORE the derivatives are taken
        # (`weak_objective_impl.h:31-36`), so accepting the name and skipping
        # the sampling would change every split silently.
        if self.bootstrap_type != BOOTSTRAP_NO:
            raise Error(
                "bootstrap_type="
                + bootstrap_type_name(self.bootstrap_type)
                + " is not implemented; no row sampling happens anywhere in this"
                " tree, so set it to No rather than believing the target was"
                " reweighted. CatBoost's own default is Bayesian, which means"
                " a defaults run here is NOT a defaults run of CatBoost"
            )
        if self.bagging_temperature < 0.0:
            raise Error("Bagging temperature should be >= 0")
        if self.subsample <= 0.0 or self.subsample > 1.0:
            raise Error("Subsample should be in (0,1]")


# ==========================================================================
# CATEGORICAL FEATURES AND CTRs
# ==========================================================================
#
# Reference: `private/libs/options/cat_feature_options.{h,cpp}` and the two
# functions of `catboost_options.cpp` that resolve their defaults:
# `CreateDefaultCounter` (`:392-415`) and `SetCtrDefaults` (`:429-478`).
#
# THE ONE THING TO READ IF YOU READ NOTHING ELSE. Their GPU `simple_ctr`
# default is TWO descriptions and the first of them has THREE priors, so a
# categorical feature becomes FOUR numeric columns:
#
#     Borders      priors {0,1},{0.5,1},{1,1}   ctr_binarization Uniform 15
#     FeatureFreq  prior  {0.0,1}               ctr_binarization MinEntropy 15
#
# Both binarizations are real defaults on real code paths and they are
# DIFFERENT. `Uniform, 15` is the two-argument `TCtrDescription`
# constructor's default (`cat_feature_options.cpp:167-170`), which is what
# the Borders description is built with; `MinEntropy, 15` is passed
# explicitly by `CreateDefaultCounter` for a SimpleCtr projection and
# re-applied by `SetDefaultBinarizationsIfNeeded` to FeatureFreq
# descriptions ONLY (`:418-427`, the guard is
# `description.Type.Get() == ECtrType::FeatureFreq`). Reading either as
# "the CTR binarizer" is wrong, and this repository has now made that
# mistake in both directions.


# --- EProjectionType ------------------------------------------------------
#
# The argument `CreateDefaultCounter` switches on, and the only thing that
# separates the SIMPLE-ctr FeatureFreq grid (MinEntropy) from the TREE-ctr
# one (Median).

comptime PROJECTION_TREE_CTR = 0
comptime PROJECTION_SIMPLE_CTR = 1


# --- ECounterCalc ---------------------------------------------------------
#
# Decides WHICH FeatureFreq calcer runs. `SkipTest` is the default
# (`cat_feature_options.cpp:233`) and sends the work to
# `TWeightedBinFreqCalcer`; `Full` sends it to `TCtrBinBuilder`'s pure-freq
# arm. Both are implemented in `gbdt/ctrs/`, and they agree exactly on a fit
# with no test pool.

comptime COUNTER_CALC_FULL = 0
comptime COUNTER_CALC_SKIP_TEST = 1


@fieldwise_init
struct TCtrDescription(Copyable, Movable):
    """`NCatboostOptions::TCtrDescription` (`cat_feature_options.cpp:139-176`).

    FOUR constructors chain in their source and the chain is where the
    defaults come from, so it is worth spelling out which one supplies what:

        (type, priors, ctrBinarization, targetBinarization)  the base
        (type, priors, ctrBinarization) -> base with
            targetBinarization = TBinarizationOptions(MinEntropy, 1)
        (type, priors) -> the above with
            ctrBinarization = TBinarizationOptions(Uniform, 15)
        (type) -> (type, {})

    `PriorEstimation` is `EPriorEstimation::No` in every one of them and is
    not carried here: the GPU refuses anything else for every ctr type but
    Borders (`catboost_options.cpp:524-533`), and no estimator is implemented.
    """

    var ctr_type: Int
    var priors: List[TPrior]
    var ctr_binarization: TBinarizationOptions
    var target_binarization: TBinarizationOptions

    @staticmethod
    def with_priors(ctr_type: Int) raises -> Self:
        """Their two-argument constructor `TCtrDescription(type,
        GetDefaultPriors(type))` (`cat_feature_options.cpp:167-170`), which
        is exactly how `SetCtrDefaults` builds the Borders description --
        and therefore where `Uniform, 15` enters."""
        return Self(
            ctr_type,
            get_default_priors(ctr_type),
            TBinarizationOptions(BORDER_SELECTION_UNIFORM, 15),
            TBinarizationOptions(BORDER_SELECTION_MIN_ENTROPY, 1),
        )


def create_default_counter(projection_type: Int) raises -> TCtrDescription:
    """`TCatBoostOptions::CreateDefaultCounter`
    (`catboost_options.cpp:392-415`), the GPU branch.

    Their CPU branch returns `TCtrDescription(Counter,
    GetDefaultPriors(Counter))`, which is the CPU's spelling of the same
    counts under a different normalization -- and the reason a local
    CatBoost CPU arm can only be an information-matched comparison for our
    FeatureFreq columns, never a bitwise oracle. This is the GPU implementation, so
    this returns the GPU branch and `Counter` never appears.
    """
    var border_selection_type: Int
    if projection_type == PROJECTION_TREE_CTR:
        border_selection_type = BORDER_SELECTION_MEDIAN
    elif projection_type == PROJECTION_SIMPLE_CTR:
        border_selection_type = BORDER_SELECTION_MIN_ENTROPY
    else:
        raise Error("Unknown projection type " + String(projection_type))
    return TCtrDescription(
        CTR_FEATURE_FREQ,
        get_default_priors(CTR_FEATURE_FREQ),
        TBinarizationOptions(border_selection_type, 15),
        TBinarizationOptions(BORDER_SELECTION_MIN_ENTROPY, 1),
    )


struct TCatFeatureParams(Copyable, Movable):
    """`NCatboostOptions::TCatFeatureParams` (`cat_feature_options.cpp:226-239`)
    with the fields this implementation can act on.

    `PerFeatureCtrs`, `StoreAllSimpleCtrs`, `CtrLeafCountLimit` and
    `CtrHistoryUnit` are deliberately ABSENT rather than present and
    ignored, which is this file's standing rule. Each would need machinery
    that does not exist: per-feature descriptions need a feature id map, the
    leaf-count limit bounds a tree-ctr cache that is not built, and
    `CtrHistoryUnit::Group` needs the four groupwise kernels
    `gbdt/ctrs/kernel/ctr_calcers.mojo` documents as unimplemented.
    """

    var simple_ctrs: List[TCtrDescription]
    """`simple_ctrs`. Default on GPU is Borders (three priors) plus
    `CreateDefaultCounter(SimpleCtr)` (`catboost_options.cpp:449-452`)."""

    var feature_ctrs: List[TCtrDescription]
    """(lane w1089h) `per_feature_ctr`: `feature_ctrs[k]` stands in the place
    of `simple_ctrs` for the input column `feature_of[k]`, one a column at
    most. Empty unless the fit gives the parameter (`of_words`)."""

    var feature_of: List[Int]
    """The input column of each of `feature_ctrs`."""

    var combination_ctrs: List[TCtrDescription]
    """`combinations_ctrs`. Same pair with `CreateDefaultCounter(TreeCtr)`.
    HONORED when `max_tensor_complexity` is above 1: these are the CTRs a
    tree computes over each feature combination it mints
    (`combination_ctr_configs`; `gbdt/methods/tree_ctr_search.mojo` on the
    device, `gbdt/host/gbdt_oracle_tree_ctr.mojo` on the host). Unread at
    complexity 1, where no combination exists."""

    var target_binarization: TBinarizationOptions
    """`target_binarization`, whose plain-options spelling is
    `ctr_target_border_count` (`plain_options_helper.cpp:421`). Default
    `(MinEntropy, 1)` (`cat_feature_options.cpp:230`).

    HONORED: `gbdt/ctrs/ctr_binarization.build_target_borders` is one call
    into the MinEntropy DP that `pixi run check-minentropy` already gates
    against CatBoost's own borders.

    ONE grid for the whole fit. The GPU refuses a per-CTR override outright
    (`catboost_options.cpp:505`), which is why `TCtrDescription` carries a
    `target_binarization` field that this struct's value overrides."""

    var max_tensor_complexity: Int
    """`max_ctr_complexity`: how many features one combination may hold.
    CatBoost's default is 4 (`cat_feature_options.cpp:231`), and so is the
    public default (Andrew, 2026-11-25: "do what catboost does"), resolved
    per fit by the fit door (`bindings/trees_public_gbdt_fit_door.mojo`
    `gbdt_config`: 4 with categorical columns under SymmetricTree, the
    greedy searcher and feature_fraction 1; 1 elsewhere). `default()` here
    keeps 1: it is the internal building block every caller sets the
    resolved value on. HONORED above 1: the trees mint
    combinations of each categorical feature with the features already in
    the tree, categorical features and numeric splits alike."""

    var one_hot_max_size: Int
    """`one_hot_max_size`. Default 2 on GPU (`cat_feature_options.cpp:232`).
    HONORED: `train()` takes a per-feature `one_hot` flag list, and a
    feature at or below this cardinality gets equality splits instead of
    CTRs -- their dispatch, where a one-hot feature never gets a CTR."""

    var counter_calc_method: Int
    """`counter_calc_method`. Default `SkipTest`
    (`cat_feature_options.cpp:233`). HONORED, and both sides are
    implemented (see the constants above); with no test pool they agree
    exactly, which is what makes the default safe to exercise on either
    arm."""

    def __init__(
        out self,
        var simple_ctrs: List[TCtrDescription],
        var combination_ctrs: List[TCtrDescription],
        target_binarization: TBinarizationOptions,
        max_tensor_complexity: Int,
        one_hot_max_size: Int,
        counter_calc_method: Int,
    ):
        self.simple_ctrs = simple_ctrs^
        self.combination_ctrs = combination_ctrs^
        self.feature_ctrs = List[TCtrDescription]()
        self.feature_of = List[Int]()
        self.target_binarization = target_binarization
        self.max_tensor_complexity = max_tensor_complexity
        self.one_hot_max_size = one_hot_max_size
        self.counter_calc_method = counter_calc_method

    @staticmethod
    def default() raises -> Self:
        """`SetCtrDefaults`'s `default:` branch
        (`catboost_options.cpp:449-452`) for the GPU task type, plus their
        constructor's values for the rest.

        The loss switch above it sends PairLogit and PairLogitPairwise to a
        counter-only pair; neither is a implemented loss, so the `default:`
        branch is the only one reachable here.

        ONE DEPARTURE: `max_tensor_complexity` is 1 here rather than
        CatBoost's 4. The public default IS 4; the fit door resolves it per
        fit and the estimator sets the resolved value on this struct
        (`max_tensor_complexity`'s own note), so a direct `train()` caller
        that passes no options gets no combinations.
        """
        var simple = List[TCtrDescription]()
        simple.append(TCtrDescription.with_priors(CTR_BORDERS))
        simple.append(create_default_counter(PROJECTION_SIMPLE_CTR))

        var combos = List[TCtrDescription]()
        combos.append(TCtrDescription.with_priors(CTR_BORDERS))
        combos.append(create_default_counter(PROJECTION_TREE_CTR))

        return Self(
            simple^,
            combos^,
            TBinarizationOptions(BORDER_SELECTION_MIN_ENTROPY, 1),
            1,
            2,
            COUNTER_CALC_SKIP_TEST,
        )

    @staticmethod
    def feature_freq_only() raises -> Self:
        """`default()` WITH THE Borders DESCRIPTION REMOVED. An OPT-IN
        surface, not the fallback: `train()` falls back to `default()`,
        which is CatBoost's own GPU `simple_ctr`, and the two sentences
        that used to stand here saying otherwise are deleted rather than
        annotated.

        The first said this implementation had no permutation machinery, so the
        ordered statistic would have to run in ROW order -- a different and
        much worse estimator rather than a slower one.
        `gbdt/data/permutation.mojo` implemented `TDataPermutation` on
        2026-08-21. The second said a `Borders` model
        could not carry its apply-time CTR tables, so the fallback stayed
        here to avoid shipping a default that trains and cannot score;
        `build_ctr_tables` grew the target-class histogram arm and that is
        no longer true either.

        What this configuration IS for: a fit restricted to FREQUENCY
        information, which is the arm the AMAZON quality row compares
        against CatBoost's CPU `Counter`, and the permutation-independent
        half of the implementation on its own. It is one column per categorical
        feature instead of four.

        The caveat that survives: this implementation builds ONE set of CTR columns
        where their loop builds `permutation_count` of them, so a `Borders`
        fit here carries more of the ordered statistic's noise than theirs.
        That is deviation 55a -- a quality difference on the same
        estimator, not a different one.

        Both surfaces are exercised: `checks/ctr_device_check.mojo`,
        `checks/ctr_apply_check.mojo` and `checks/ctr_train_check.mojo`
        each run `default()` and this one side by side, because a switch
        with one side unexercised is an unchecked branch
        (`CONTRIBUTING.md` (Non-default paths)).
        """
        var simple = List[TCtrDescription]()
        simple.append(create_default_counter(PROJECTION_SIMPLE_CTR))
        var combos = List[TCtrDescription]()
        combos.append(create_default_counter(PROJECTION_TREE_CTR))
        return Self(
            simple^,
            combos^,
            TBinarizationOptions(BORDER_SELECTION_MIN_ENTROPY, 1),
            1,
            2,
            COUNTER_CALC_SKIP_TEST,
        )

    @staticmethod
    def of_words(words: String, max_tensor_complexity: Int) raises -> Self:
        """(lane w1089g) The options of a fit from the request's CTR
        descriptions (`gbdt/options/ctr_descriptions.mojo`, the words'
        layout; "" is `default()`) and its `max_ctr_complexity`. The one body
        of the device and the host fit, once per fit. A list left unset keeps
        its default.

        ONE TARGET GRID A FIT: every description that reads the target must
        ask for the same TargetBorderCount and TargetBorderType, those of
        `per_feature_ctr` included, and those of `combinations_ctr` when the
        fit makes combinations; two
        grids are refused in CatBoost's GPU trainer's words."""
        var out = Self.default()
        out.max_tensor_complexity = max_tensor_complexity
        if words == "":
            return out^
        var at = words.split(" ")
        var n_simple = Int(String(at[0]))
        var n_combinations = Int(String(at[1]))
        var n_features = Int(String(at[2]))
        for k in range(n_features):  # small-loop(the features per_feature_ctr describes)
            out.feature_of.append(Int(String(at[3 + k])))
        var i = 3 + n_features
        var simple = List[TCtrDescription]()
        var combos = List[TCtrDescription]()
        # driver-loop: over the descriptions given (model options)
        for d in range(n_simple + n_combinations + n_features):
            var ctr_type = Int(String(at[i]))
            var of_combination = d >= n_simple and d < n_simple + n_combinations
            var projection = (
                PROJECTION_TREE_CTR if of_combination else PROJECTION_SIMPLE_CTR
            )
            var made: TCtrDescription
            if ctr_type == CTR_FEATURE_FREQ:
                made = create_default_counter(projection)
            else:
                made = TCtrDescription.with_priors(ctr_type)
            made.ctr_binarization.border_count = Int(String(at[i + 1]))
            made.target_binarization = TBinarizationOptions(
                Int(String(at[i + 3])), Int(String(at[i + 2]))
            )
            var n_priors = Int(String(at[i + 4]))
            made.priors.clear()
            for p in range(n_priors):  # small-loop(one description's priors)
                made.priors.append(
                    TPrior(
                        bitcast[DType.float32](UInt32(Int(String(at[i + 5 + p])))),
                        Float32(1.0),
                    )
                )
            i += 5 + n_priors
            if d < n_simple:
                simple.append(made^)
            elif of_combination:
                combos.append(made^)
            else:
                out.feature_ctrs.append(made^)
        if n_simple > 0:
            out.simple_ctrs = simple^
        if n_combinations > 0:
            out.combination_ctrs = combos^
        # every description this fit reads
        var asked = out.simple_ctrs.copy()
        for d in range(len(out.feature_ctrs)):  # small-loop(the features' descriptions)
            asked.append(out.feature_ctrs[d].copy())
        if max_tensor_complexity != 1:
            for d in range(len(out.combination_ctrs)):  # small-loop(the combinations' descriptions)
                asked.append(out.combination_ctrs[d].copy())
        var have = False
        for d in range(len(asked)):  # small-loop(the fit's descriptions)
            ref one = asked[d]
            if not ctr_reads_target(one.ctr_type):
                continue
            if not have:
                have = True
                out.target_binarization = one.target_binarization
            elif (
                one.target_binarization.border_count
                != out.target_binarization.border_count
                or one.target_binarization.border_selection_type
                != out.target_binarization.border_selection_type
            ):
                raise Error(
                    "simple_ctr, per_feature_ctr and combinations_ctr: every"
                    " description that reads the target must give the same"
                    " TargetBorderCount and"
                    " TargetBorderType, combinations_ctr's included unless"
                    " max_ctr_complexity is 1 (left unset it is Borders with one"
                    " MinEntropy border): GPU doesn't not support target"
                    " binarization per CTR description currently"
                )
        return out^

    def set_target_classes(mut self, target_classes_count: Int) -> Bool:
        """(lane w1089g) The target's grid may hold fewer borders than asked
        (fewer distinct values): the configs are then made for the borders it
        has, as CatBoost's `TargetBorders.size()`. True when they changed and
        must be made again. A grid without a border keeps the asked count: the
        tables refuse such a target."""
        var have = target_classes_count - 1
        if have < 1 or have >= self.target_binarization.border_count:
            return False
        self.target_binarization.border_count = have
        return True

    def simple_ctr_configs(self) raises -> List[TCtrConfig]:
        """`TBinarizedFeaturesManager::CreateCtrConfigsFromDescription`
        (`cuda/data/binarizations_manager.cpp:394-433`), for the simple-ctr
        descriptions and ONE cat feature.

        **This is the function that turns descriptions into COLUMNS**, and
        the fan-out lives in two places at once:

        * every prior gets its own config (`:395`, the outer loop);
        * `Buckets` and `Borders` additionally get one config per target
          bin, `numBins` being `TargetBorders.size() + 1` for Buckets and
          `TargetBorders.size()` for Borders (`:415-419`), with the
          0-class skipped for BINARY Buckets (`:422-424`).

        At the GPU default -- one target border -- Borders emits ParamId 0
        only, so the count is 3 priors x 1 bin + 1 FeatureFreq = FOUR
        columns per categorical feature.

        `CreateCtrConfigsFromDescription`'s first act is to `continue` on
        any target-needing type when `!HasTargetBinarization()`
        (`:397-399`); that is `need_target_classifier` here, and the guard
        is why a fit with no target grid produces frequency columns only
        rather than raising.
        """
        return self._configs_from(self.simple_ctrs)

    def per_feature(self) -> Bool:
        """(lane w1089h) Whether the fit gives `per_feature_ctr`: its walk of
        the columns then asks `feature_ctr_configs` for each one's."""
        return len(self.feature_ctrs) > 0

    def per_feature_reads_target(self) -> Bool:
        """Whether a description of `per_feature_ctr` reads the target."""
        for k in range(len(self.feature_ctrs)):  # small-loop(the features' descriptions)
            if ctr_reads_target(self.feature_ctrs[k].ctr_type):
                return True
        return False

    def feature_ctr_configs(self, feature: Int) raises -> List[TCtrConfig]:
        """(lane w1089h) The configs of input column `feature`: those of its
        own description under `per_feature_ctr`, `simple_ctr_configs` for a
        column it does not name. A config's `ctr_binarization_config_id` goes
        on past `simple_ctrs` into `feature_ctrs` (`ctr_binarization_for`).
        Both columns' walks call it, once a categorical feature of such a
        fit."""
        for k in range(len(self.feature_of)):  # small-loop(the features' descriptions)
            if self.feature_of[k] != feature:
                continue
            var one = List[TCtrDescription]()
            one.append(self.feature_ctrs[k].copy())
            var configs = self._configs_from(one)
            for c in range(len(configs)):  # small-loop(one feature's configs)
                configs[c].ctr_binarization_config_id = len(self.simple_ctrs) + k
            return configs^
        return self.simple_ctr_configs()

    def combination_ctr_configs(self) raises -> List[TCtrConfig]:
        """The tree-CTR (feature combination) configs: the same fan-out as
        `simple_ctr_configs`, over the `combination_ctrs` descriptions. One
        column per config is computed for every candidate combination of a
        level (`gbdt/methods/tree_ctr_search.mojo`). A config's
        `ctr_binarization_config_id` indexes `combination_ctrs`."""
        return self._configs_from(self.combination_ctrs)

    def _configs_from(
        self, descriptions: List[TCtrDescription]
    ) raises -> List[TCtrConfig]:
        """`CreateCtrConfigsFromDescription` over one description list (the
        statement `simple_ctr_configs` documents)."""
        var target_border_count = self.target_binarization.border_count
        var out = List[TCtrConfig]()
        for d in range(len(descriptions)):
            ref desc = descriptions[d]
            if need_target_classifier(desc.ctr_type) and (
                target_border_count == 0
            ):
                continue
            for p in range(len(desc.priors)):
                var prior = desc.priors[p]
                # `if (defaultConfig.Prior.size() == 1) Prior.push_back(1)`
                # (`:407-409`) -- our TPrior is always a pair, so their
                # one-element case cannot arise.
                if desc.ctr_type == CTR_BUCKETS or (
                    desc.ctr_type == CTR_BORDERS
                ):
                    var num_bins: Int
                    if desc.ctr_type == CTR_BUCKETS:
                        num_bins = target_border_count + 1
                    else:
                        num_bins = target_border_count
                    if num_bins == 2 and desc.ctr_type == CTR_BUCKETS:
                        # one target border: ONE of the two classes. (lane
                        # w1089g) CatBoost's CPU trainer keeps class 0 (Q36 of
                        # w1089's probes: TargetBorderIdx 0) where its GPU one
                        # keeps class 1 (`:422-424`); a fit here has one
                        # answer, the CPU trainer's
                        num_bins = 1
                    for i in range(num_bins):
                        out.append(TCtrConfig(desc.ctr_type, prior, i, d))
                elif desc.ctr_type == CTR_BINARIZED_TARGET_MEAN_VALUE:
                    # (lane w1089g) the class's divisor, the target's borders
                    # (`ctr.mojo` `ctr_mean_scale`)
                    out.append(TCtrConfig(desc.ctr_type, prior, target_border_count, d))
                else:
                    out.append(TCtrConfig(desc.ctr_type, prior, 0, d))
        return out^

    def ctr_binarization_for(
        self, config: TCtrConfig
    ) -> TBinarizationOptions:
        """The grid a given output column is quantized with.

        `TCtrConfig::CtrBinarizationConfigId` indexes the manager's list of
        distinct binarization descriptions (`GetOrCreateCtrBinarizationId`,
        `binarizations_manager.cpp:435-446`); here it indexes the
        description that minted the config, which is the same mapping with
        no deduplication step. Dedup saves memory in their manager and
        decides nothing. (An index past `simple_ctrs` is a feature's own
        description, `feature_ctr_configs`.)
        """
        var own = config.ctr_binarization_config_id - len(self.simple_ctrs)
        if own >= 0:
            return self.feature_ctrs[own].ctr_binarization
        return self.simple_ctrs[
            config.ctr_binarization_config_id
        ].ctr_binarization

    def combination_ctr_binarization_for(
        self, config: TCtrConfig
    ) -> TBinarizationOptions:
        """The grid description of a tree-CTR config (one of
        `combination_ctr_configs`): its border count is what the fit asks
        of the grid. The border RULE is the CTR type's (Median for
        FeatureFreq, Uniform for Borders; `gbdt/ctrs/tree_ctr.mojo`)."""
        return self.combination_ctrs[
            config.ctr_binarization_config_id
        ].ctr_binarization

    def check(self) raises:
        """Refuse what is not honored, by name -- the same rule the rest of
        this file follows."""
        if self.max_tensor_complexity < 1:
            raise Error(
                "max_ctr_complexity must be at least 1; got "
                + String(self.max_tensor_complexity)
            )
        if self.max_tensor_complexity != 1:
            for i in range(len(self.combination_ctrs)):
                ref d = self.combination_ctrs[i]
                if not is_served_ctr_type(d.ctr_type):
                    raise Error(
                        "combinations_ctr: Ctr type "
                        + ctr_type_name(d.ctr_type)
                        + " is not implemented on CPU yet"
                    )
                if len(d.priors) == 0:
                    raise Error("Provide at least one prior for CTR")
                if d.ctr_binarization.border_count < 1 or (
                    d.ctr_binarization.border_count > 255
                ):
                    raise Error(
                        "a combination CTR grid takes 1 to 255 borders; got "
                        + String(d.ctr_binarization.border_count)
                    )
        if self.one_hot_max_size < 0:
            raise Error("one_hot_max_size must be non-negative")
        if self.counter_calc_method != COUNTER_CALC_SKIP_TEST and (
            self.counter_calc_method != COUNTER_CALC_FULL
        ):
            raise Error("counter_calc_method must be SkipTest or Full")
        # (a class is one byte: 255 borders at most)
        if self.target_binarization.border_count < 1 or (
            self.target_binarization.border_count > 255
        ):
            raise Error(
                "TargetBorderCount must be from 1 to 255; got "
                + String(self.target_binarization.border_count)
            )
        for i in range(len(self.simple_ctrs)):
            ref d = self.simple_ctrs[i]
            # `CB_ENSURE(IsSupportedCtrType(taskType, ctrType))`
            # (`catboost_options.cpp:503`): one set on every column (lane
            # w1089g), the CPU trainer's four and the GPU trainer's FeatureFreq
            if not is_served_ctr_type(d.ctr_type):
                raise Error(
                    "simple_ctr: Ctr type "
                    + ctr_type_name(d.ctr_type)
                    + " is not implemented on CPU yet"
                )
            if len(d.priors) == 0:
                raise Error("Provide at least one prior for CTR")
            if d.ctr_binarization.border_count < 1 or (
                d.ctr_binarization.border_count > 255
            ):
                raise Error(
                    "CtrBorderCount must be from 1 to 255; got "
                    + String(d.ctr_binarization.border_count)
                )
            # Their `ValidateCtr` WARNS rather than refuses here, and the
            # warning is worth carrying verbatim because it names both
            # grids (`catboost_options.cpp:537-539`).
            if (
                d.ctr_type == CTR_FEATURE_FREQ
                and d.ctr_binarization.border_selection_type
                == BORDER_SELECTION_UNIFORM
            ):
                print(
                    "warning: Uniform ctr binarization for featureFreq ctr"
                    " is not good choice. Use MinEntropy for simpleCtrs and"
                    " Median for combinations-ctrs instead"
                )


# =========================================================================
# THE LEAF-ESTIMATION DEFAULTS.
#
# Reference: `GetEstimationMethodDefaults` (`catboost_options.cpp:30-271`) and
# `TCatBoostOptions::SetLeavesEstimationDefault` (`:273-360`).
#
# THEY LIVE HERE BECAUSE THEY LIVE THERE. Both were written into
# `gbdt/options/loss_description.mojo` first, beside the loss parameters
# they read, and that was a mirror violation: `loss_description.cpp` holds
# the PARAMETER ACCESSORS and nothing else, and these two are
# `catboost_options.cpp`'s. CONTRIBUTING.md -- their paths are our paths --
# is not a filing preference, it is what makes a reviewer able to open one
# of their files beside one of ours and diff branch for branch.
# =========================================================================


@fieldwise_init
struct TLeavesEstimationDefaults(Copyable, Movable):
    """The tuple their helper returns (`catboost_options.cpp:30-271`)."""

    var newton_iterations: Int
    var gradient_iterations: Int
    var estimation_method: Int
    var l2_reg: Float32


def get_estimation_method_defaults(
    loss: TLossDescription,
) raises -> TLeavesEstimationDefaults:
    """`GetEstimationMethodDefaults(ETaskType::GPU, loss)`.

    Transcribed branch for branch from their switch, GPU arm taken at every
    `taskType` test, for the twelve objectives this implementation trains. Their
    remaining cases are ranking, multi-target and user-defined losses that
    do not reach this file; each is `NOT IMPLEMENTED` rather than defaulted,
    which is why the tail raises instead of falling through to the initial
    values.
    """
    # Their four initializers (`:34-37`) are `1, 1, Newton, 3.0`. Every
    # branch below assigns all four, because the twelve objectives this
    # implementation trains are exactly the ones whose cases are complete in their
    # switch; declaring without initializing keeps that fact checkable by
    # the compiler instead of hiding a missed assignment behind a default.
    var newton: Int
    var gradient: Int
    var method: Int
    var l2 = Float32(3.0)
    var f = loss.loss_function

    if f == OBJECTIVE_RMSE:
        # `:59-64`
        method = LEAF_ESTIMATION_NEWTON
        newton = 1
        gradient = 1
    elif f == OBJECTIVE_LQ:
        # `:82-93`: the method depends on the PARAMETER, not the loss
        method = LEAF_ESTIMATION_NEWTON
        if loss.get_lq_param() < Float32(2.0):
            method = LEAF_ESTIMATION_GRADIENT
        newton = 1
        gradient = 1
    elif (
        f == OBJECTIVE_MAE
        or f == OBJECTIVE_MAPE
        or f == OBJECTIVE_QUANTILE
        or f == OBJECTIVE_LOGLINQUANTILE
    ):
        # `:113-124`
        method = LEAF_ESTIMATION_GRADIENT
        newton = 1
        gradient = 1
    elif f == OBJECTIVE_EXPECTILE:
        # `:125-132`
        if not loss.has_alpha:
            raise Error("Param alpha is mandatory for expectile loss")
        newton = 5
        gradient = 10
        method = LEAF_ESTIMATION_NEWTON
    elif f == OBJECTIVE_POISSON:
        # `:151-156`
        method = LEAF_ESTIMATION_NEWTON
        newton = 10
        gradient = 1
    elif f == OBJECTIVE_LOGLOSS or f == OBJECTIVE_CROSSENTROPY:
        # `:157-164`
        newton = 10
        gradient = 40
        method = LEAF_ESTIMATION_NEWTON
    elif f == OBJECTIVE_HUBER:
        # `:187-192`
        method = LEAF_ESTIMATION_NEWTON
        newton = 1
        gradient = 1
    elif f == OBJECTIVE_MULTICLASS or f == OBJECTIVE_MULTICLASS_OVA:
        # `:106-112`, whose case list is
        # `case MultiClass: case MultiClassOneVsAll:` -- one arm, both
        # losses. NEWTON AT ONE ITERATION, which is what makes the
        # blocked Cholesky worth having: one solve per leaf, once per tree.
        method = LEAF_ESTIMATION_NEWTON
        newton = 1
        gradient = 10
    elif f == OBJECTIVE_MULTIRMSE:
        # `:41-46`: Newton, one iteration each way -- the same arm as RMSE,
        # and one Newton step is exact for a quadratic loss
        method = LEAF_ESTIMATION_NEWTON
        newton = 1
        gradient = 1
    elif f == OBJECTIVE_QUERY_RMSE or uses_grouped_rank_workspace(f):
        # `:94-98`
        method = LEAF_ESTIMATION_NEWTON
        newton = 1
        gradient = 1
    elif f == OBJECTIVE_PAIR_LOGIT:
        # `:120-125`
        method = LEAF_ESTIMATION_NEWTON
        newton = 10
        gradient = 40
    elif f == OBJECTIVE_YETI_RANK:
        # `:166-172`: the one ranking loss whose L2 default is 0, not 3
        l2 = Float32(0.0)
        method = LEAF_ESTIMATION_NEWTON
        newton = 1
        gradient = 1
    elif f == OBJECTIVE_TWEEDIE:
        # `:221-231`. THE GPU ARM: twenty iterations, where their CPU
        # takes one. We are a GPU, so twenty.
        _ = loss.get_tweedie_param()
        method = LEAF_ESTIMATION_NEWTON
        newton = 20
        gradient = 20
    elif f == OBJECTIVE_GAMMA or f == OBJECTIVE_EXPONENTIAL:
        # (lane w1049) scikit-learn's two: one Newton step a leaf (HistGradientBoosting's leaf value of the gamma
        # deviance; sklearn/ensemble/_gb.py `_update_terminal_regions` for the exponential loss), and no leaf
        # regularization of the learner's own (the classes pass their l2)
        l2 = Float32(0.0)
        method = LEAF_ESTIMATION_NEWTON
        newton = 1
        gradient = 1
    else:
        raise Error(
            "no leaf-estimation default for loss '" + loss.name() + "'"
        )

    return TLeavesEstimationDefaults(newton, gradient, method, l2)


def use_exact_leaves(loss: TLossDescription) -> Bool:
    """Their `useExact` (`catboost_options.cpp:289-295`), GPU + Plain arm.

        const bool useExact = EqualToOneOf(loss, MAE, MAPE, RMSPE,
                Quantile, GroupQuantile, MultiQuantile)
            && SystemOptions->IsSingleHost()
            && ((TaskType == GPU && BoostingType == Plain) || ...)

    Both trailing conjuncts are constants here. `IsSingleHost` is true --
    this implementation has one device and no distributed mode. `BoostingType` is
    Plain -- `gbdt/methods/doc_parallel_boosting.mojo` IS their plain
    doc-parallel loop and ordered boosting is NOT IMPLEMENTED, so there is no
    configuration in this tree where the test could go the other way.

    NOTE WHAT IS NOT ON THE LIST: `LogLinQuantile`. It shares the Gradient
    default with the other quantile losses and does NOT get upgraded to
    Exact, because their exact estimator solves a weighted quantile of the
    TARGETS and LogLinQuantile's residual is `target - exp(prediction)`.
    Reading their list as "the quantile family" instead of as the six
    literal names would put a wrong estimator on it.

    A reader comparing against CatBoost's own GPU defaults should know that
    their GPU picks ORDERED boosting by default for these losses
    (`catboost_options.cpp:802-807`), under which their own `useExact` is
    false and Gradient stands. Their CPU -- the arm this implementation is measured
    against, because their GPU does not run on this machine -- takes the
    Exact branch (`:293`), so Exact is what the comparison needs.
    """
    var f = loss.loss_function
    return (
        f == OBJECTIVE_MAE
        or f == OBJECTIVE_MAPE
        or f == OBJECTIVE_QUANTILE
    )


@fieldwise_init
struct TResolvedLeavesEstimation(Copyable, Movable):
    """What the boosting loop actually needs: a method and a count."""

    var method: Int
    var iterations: Int
    var l2_reg: Float32


def set_leaves_estimation_default(
    loss: TLossDescription,
    method_override: Int = -1,
    iterations_override: Int = -1,
    l2_override: Float32 = Float32(-1.0),
    # `BoostingType == Ordered` (lane/catboost-parity): their GPU `useExact`
    # needs Plain (`:290-293`), so an Ordered fit keeps the loss's own
    # default, and an EXPLICIT Exact is refused with their message
    # (`:346-350`)
    ordered: Bool = False,
) raises -> TResolvedLeavesEstimation:
    """`TCatBoostOptions::SetLeavesEstimationDefault` (`:273-360`).

    Their `TOption` carries "is set" with the value, so the body reads
    `NotSet()` / `SetDefault()`; ours takes explicit overrides with a
    sentinel meaning unset, which is the same two states.

    The order is theirs and it matters: `useExact` REPLACES the method the
    switch chose and resets both iteration counts to one (`:296-300`)
    BEFORE the override is consulted, so an explicit
    `leaf_estimation_iterations` still wins over the exact default.
    """
    var d = get_estimation_method_defaults(loss)
    var method = d.estimation_method
    var newton = d.newton_iterations
    var gradient = d.gradient_iterations

    if use_exact_leaves(loss) and not ordered:
        # `:296-300`
        method = LEAF_ESTIMATION_EXACT
        newton = 1
        gradient = 1

    var l2 = d.l2_reg
    if l2_override >= Float32(0.0):
        l2 = l2_override

    if method_override >= 0:
        if method_override != method and loss.loss_function == OBJECTIVE_YETI_RANK:
            # `:307-308`, their message verbatim
            raise Error(
                "At the moment, in the YetiRank mode, changing the"
                " leaf_estimation_method parameter is prohibited."
            )
        method = method_override

    var iterations: Int
    if method == LEAF_ESTIMATION_NEWTON:
        iterations = newton
    elif method == LEAF_ESTIMATION_GRADIENT:
        iterations = gradient
    else:
        # `:326-330`: Exact and Simple are one iteration, always
        iterations = 1

    if iterations_override >= 0:
        iterations = iterations_override

    # `:338-341`, the one body both columns call
    simple_leaf_iterations_check(method, iterations)

    # `Validate()` (`:740-742`) runs on the RESOLVED method, after
    # `SetNotSpecifiedOptionsToDefaults` (`Load`, `:380-382`), and this is
    # the function that resolves it -- so the guard sits here, on the same
    # value theirs sees. DEVIATION 257 (the entry is on
    # `ensure_newton_is_available`).
    if method == LEAF_ESTIMATION_NEWTON:
        ensure_newton_is_available(loss)
    if ordered and method == LEAF_ESTIMATION_EXACT:
        # `CB_ENSURE(BoostingType == Plain || TaskType == CPU, ...)`
        # (`:346-350`), their words
        raise Error(
            "Exact leaf estimation method don't work with ordered boosting"
            " on GPU; pass another leaf_estimation_method or boosting_type='Plain'"
        )

    return TResolvedLeavesEstimation(method, iterations, l2)


# ============================ DEVIATION 257 ============================
# NOT a deviation from their arithmetic -- a CB_ENSURE of theirs that was
# never implemented, found 2026-08-23 while explaining why the E2 matrix's
# `Huber`, `Quantile+Newton` and `MAE+Newton` cells hashed bit-identical
# (66adb9a97127bab9...). That hash is sha256 of 20,000 float32 ZEROS: with
# every |residual| above delta (the fixture's y sits in [3.74, 10.55] and
# the cursor starts at 0 -- Huber is NOT on `AdjustBoostFromAverage`'s
# list, `train_lib/options_helper.cpp:362-368`), Huber's der2 is 0 on
# every row exactly as Quantile's and MAE's always are, the Newton leaf is
# `sum(der) / (0 + l2)` (`pointwise_oracle.cpp:86-89`,
# `descent_helpers.cpp:87`), the Cosine score ties every split at
# sqrt(n) for a constant-sign gradient so each tree is the SAME depth-1
# split (`HasSplit` break, `..._structure_searcher.cpp:134-136`), and the
# next tree's leaf is the exact negation: a period-2 oscillation that
# lands on 0 after an even tree count. CatBoost CPU 1.2.10 on the same
# fixture diverges the same way (Huber delta=1: predictions in
# [-786, 669], MAE 79.8 on a target of std 0.89). Their semantics, kept:
# the Huber arm of `pointwise_targets.mojo` is theirs symbol for symbol
# and `check-loss-oracle` holds it against their CPU on a fixture whose
# residuals straddle delta.
#
# WHAT WAS OURS: the two Newton overrides that made the coincidence
# visible are configurations CatBoost REFUSES. `EnsureNewtonIsAvailable`
# (`catboost_options.cpp:588-601`, called from `Validate`, `:740-742`)
# rejects Newton for Quantile, MultiQuantile, MAE, LogLinQuantile, MAPE,
# StochasticFilter, StochasticRank, and for Lq with q < 2; catboost
# 1.2.10 says so at runtime ("Newton leaves estimation method is not
# supported for Quantile loss function"). This implementation let them through to a
# zero-Hessian Newton step. Implemented below, GPU arm: the CPU-only pairwise
# clause is `false` here and the two Stochastic* losses are not implemented,
# so the list is the five this implementation trains plus the Lq clause.
# =======================================================================


def ensure_newton_is_available(loss: TLossDescription) raises:
    """`EnsureNewtonIsAvailable(ETaskType::GPU, loss)`
    (`catboost_options.cpp:588-601`), their message verbatim."""
    var f = loss.loss_function
    if (
        f == OBJECTIVE_QUANTILE
        or f == OBJECTIVE_MAE
        or f == OBJECTIVE_LOGLINQUANTILE
        or f == OBJECTIVE_MAPE
    ):
        raise Error(
            "Newton leaves estimation method is not supported for "
            + loss.name() + " loss function"
        )
    if f == OBJECTIVE_LQ and loss.get_lq_param() < Float32(2.0):
        raise Error(
            "Newton leaves estimation method is not supported for Lq loss"
            " function with q < 2"
        )
