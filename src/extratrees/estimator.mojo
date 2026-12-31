# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The callable surface: sklearn's parameter names, and refusal by name.

CURRENT PUBLIC CONTRACT (2026-09-10): unsuffixed fits create a DeviceContext
and delegate to the GPU entrypoints. Host bodies are explicitly named
*_reference and are retained for independent checks only. Historical "host
arm" descriptions below refer to those reference routines, not a public CPU
backend. The context-taking *_device APIs and GPU algorithms are unchanged.


**Why this file exists.** `impl/randomforest/randomforest.mojo` already fits
a forest, but its arguments are cuML's: a `DecisionTreeParams` whose
`max_features` is a RATIO, an `n_trees`, a seed. A caller arriving from
scikit-learn holds `max_features='sqrt'`, `max_depth=None`,
`min_weight_fraction_leaf=0.0` and `monotonic_cst=None`, and has no way to know
which of those this implementation honours, which it silently ignores, and which do not
exist. That gap is what DEVIATION 154 recorded as a debt against whoever wrote
this layer, and this file is that layer.

Nothing here is an implementation. `impl/` cites cuML as its reference and is governed by DO NOT
IMPROVE; this file is host-side policy neither cuML nor sklearn has a
counterpart for, in the same category as `checks/`. It follows
`cluster/estimator.mojo` and `neighbors/estimator.mojo`, which are the first
files of this kind in the tree.

THE ONE RULE IT ENFORCES
------------------------
**Every sklearn parameter is either honoured or REFUSED BY NAME.** None is
accepted and ignored. `gbdt/`'s `check()` refuses every unimplemented CatBoost
option the same way and for the same reason: an option that is silently
dropped is indistinguishable, from the caller's side, from an option that
works, and the user finds out from a model that is quietly not what they asked
for.

`params_check` and `estimator_check` between them enumerate BOTH sides of every
switch in here, which rule 8 requires of a parameter that selects behaviour.

THE TWO PARAMETERS THAT NEEDED A DECISION
------------------------------------------
1. **`max_depth=None`.** sklearn grows until every leaf is pure. This implementation has
   no unlimited: cuML's own `validity_check` asserts `max_depth >= 0`
   (`decisiontree.cu:29`), and their documented `-1` default cannot survive it.
   Refusing `None` would reject sklearn's own default, and silently capping is
   the thing this file exists to prevent. So `None` is accepted and mapped to
   `ceil_log2(n_rows) + DEPTH_SLACK`, **and the result reports whether the cap
   actually bound.** A caller who hits it is told, rather than handed a
   shallower forest that looks fine.
2. **`max_features`.** sklearn accepts `'sqrt'`, `'log2'`, `None`, a float
   fraction or an int count, and resolves them to an integer count
   (`max(1, int(np.sqrt(n_features)))` and friends). This implementation takes a RATIO,
   which `n_sampled_cols_for` then truncates back to an integer
   (`builder.cuh:222`). Round-tripping an integer through a ratio and a
   truncation is exactly the kind of arithmetic that lands one short, so the
   count is resolved FIRST, in integers, and the ratio is nudged to the middle
   of its truncation bucket. `resolve_max_features` returns the COUNT so a
   check can compare against sklearn's rule directly rather than against a
   ratio.

THE DEVICE OPTION, AND WHY IT IS A SECOND ENTRY POINT
------------------------------------------------------
This file used to offer no device path at all, and the reason it gave was
DEVIATION 183: the device could not compute the float gain, so
`min_impurity_decrease` was ACCEPTED AND INERT there. A parameter honoured on
one path and ignored on the other is the exact thing this file exists to
prevent, so the device path could not be offered while that was true.

**183 is closed.** The gain is now formed on the host from the exact integers
the score pass already produced, `split_not_valid` applies unchanged, and
`device_tree_check` asserts the device tree equals the host tree at the DEFAULT
gate as well as with the gate disabled. So `min_impurity_decrease` is honoured
on both arms, every other parameter was already path-independent -- every one
of them is resolved by `resolve` BEFORE either trainer is reached -- and the
option can be offered.

**DEVIATION BLOCK -- DEVIATION 187. THE DEVICE IS AN ENTRY POINT, NOT A FIELD
ON `ExtraTreesConfig`.** A `device=True` field would be the obvious shape and
it is wrong twice over. `ExtraTreesConfig` is documented as *sklearn's
constructor, with its names and its defaults*, and sklearn has no such
parameter -- putting one there makes the struct a mix of sklearn's surface and
ours, and the next reader cannot tell which is which by looking. And a flag
cannot carry a `DeviceContext`: the caller must supply one, so the device arm
needs an argument the host arm does not have, which is a signature difference
no boolean can hide. `fit_extra_trees_classifier_device(ctx, ...)` is that
signature.

**The refusals cannot drift between the arms, structurally rather than by
discipline.** Both `fit_extra_trees_classifier` and its `_device` twin call
`classifier_plan`, which is the ONLY place the criterion check and `resolve`
(and therefore `refuse_unported`) are invoked, and both call `depth_cap_bound`
for the report. Neither arm has a line of policy of its own. A refusal added to
`refuse_unported` tomorrow reaches both without either being touched, and there
is no way to add one to a single arm without first splitting that helper.

**Two refusals fire on the device arm and not on the host arm**, and they are
the device trainer's own, raised BY NAME out of `train_classification_device`:
more classes than the score kernel's comptime shared-memory width admits
(DEVIATION 172), and more rows than the published `Int64` Gini numerator is
exact for (DEVIATION 175). Neither bound is restated here, because restating a
bound is how a copy drifts from its constant; they propagate out of the first
tree, before any kernel is enqueued. `device_forest_check` uses the first of
them as its REACH proof that this file's device arm really reaches the device
trainer -- the two arms produce identical forests, so no OUTPUT can tell them
apart, and only a device-exclusive refusal can.

**Regression has the same pair of arms.** DEVIATION 188 refused the device
regressor BY NAME while `train_regression_device` did not exist; deviation 189
gave the device reduction an exact MSE key and deviation 206 brought the
regression device path level with classification, so the refusal's reason is
gone and 188 is CLOSED. `fit_extra_trees_regressor_device(ctx, ...)` follows
187's shape exactly: both regressor arms call `regressor_plan` and nothing
else before their trainer, so a refusal cannot reach one arm and miss the
other. The one thing the device arm does that the host arm does not is
QUANTIZE the labels (deviation 135): the device trainer consumes fixed-point
integers, so this file derives the scale from the whole label vector's
magnitude sum -- the same derivation `device_regression_check` uses -- and the
leaf values it returns differ from the host arm's by at most one quantization
step, which is 135's ruling and not a defect.
"""

from extratrees.checks.fixed_point import ceil_log2
from extratrees.impl.decisiontree.decisiontree import (
    CRITERION_ENTROPY,
    CRITERION_GINI,
    CRITERION_GAMMA,
    CRITERION_INVERSE_GAUSSIAN,
    CRITERION_MSE,
    CRITERION_POISSON,
    DecisionTreeParams,
    validity_check,
)
from extratrees.impl.randomforest.randomforest import (
    Forest,
    class_ids_for_host,
    fit_classification_device,
    fold_min_weight_count,
    fit_regression_device,
    fit_regression_device_f32,
    fit_regression_device_multi,
)
from max.gpu.host import DeviceContext
from core.neural_context import process_ctx
from xtrees.common.weight_compact_device import device_count_nonzero_weights
from checks.numerics import GLOBAL_NUMERIC_MODE as _DEVCTX_MODE, NUMERIC_IDENTICAL as _DEVCTX_IDENTICAL

#: This binding's ONE process-lifetime DeviceContext (core/neural_context.mojo,
#: lane/devctx-lifetime): a context per call exhausts Metal command queues.
comptime _DEVCTX_SLOT = "MojolearnTreesContextIdenticalV3" if _DEVCTX_MODE == _DEVCTX_IDENTICAL else "MojolearnTreesContextFastV3"

from core.accelerator_target import TARGET_HAS_APPLE_GPU

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST


comptime DEPTH_SLACK: Int32 = 16
"""How far past `ceil_log2(n_rows)` an unlimited-depth request is allowed.

A balanced tree over `n` rows is `log2(n)` deep; an unbalanced one can be
`n - 1`. The slack covers the unbalanced tail of any realistic fit without
allowing a pathological one to allocate for millions of levels, and the fit
REPORTS when the cap bound so the number is never load-bearing in silence.
"""

comptime MAX_FEATURES_SQRT: Int = -1
comptime MAX_FEATURES_LOG2: Int = -2
comptime MAX_FEATURES_ALL: Int = -3
"""Sentinels for sklearn's string forms. A positive value is an explicit count;
a value in `(0, 1]` passed to `max_features_fraction` is a fraction."""


def resolve_max_features(
    spec: Int, fraction: Float64, n_features: Int
) raises -> Int:
    """sklearn's `max_features` resolution, as an integer COUNT.

    From `sklearn/ensemble/_forest.py` and `sklearn/tree/_classes.py`:

        'sqrt'  -> max(1, int(np.sqrt(n_features)))
        'log2'  -> max(1, int(np.log2(n_features)))
        None    -> n_features
        float f -> max(1, int(f * n_features))
        int   k -> k

    `int()` truncates in every one of those, which is why this is written in
    integers throughout: `int(np.sqrt(9))` is 3, and a float pipeline that
    computed 2.9999997 would give 2.
    """
    if n_features < 1:
        raise Error("n_features must be >= 1; got " + String(n_features))
    if spec == MAX_FEATURES_ALL:
        return n_features
    if spec == MAX_FEATURES_SQRT:
        # integer isqrt: the largest k with k*k <= n
        var k = 1
        while (k + 1) * (k + 1) <= n_features:
            k += 1
        return k if k >= 1 else 1
    if spec == MAX_FEATURES_LOG2:
        # int(log2(n)) is floor(log2(n)) for n >= 1
        var k = 0
        var acc = 1
        while acc * 2 <= n_features:
            acc *= 2
            k += 1
        return k if k >= 1 else 1
    if spec > 0:
        if spec > n_features:
            raise Error(
                "max_features="
                + String(spec)
                + " exceeds n_features="
                + String(n_features)
            )
        return spec
    if spec == 0:
        # sklearn's fraction form arrives here.
        if not (fraction > 0.0 and fraction <= 1.0):
            raise Error(
                "max_features as a fraction must be in (0, 1]; got "
                + String(fraction)
            )
        var k = Int(fraction * Float64(n_features))
        return k if k >= 1 else 1
    raise Error("unknown max_features spec " + String(spec))


def count_to_ratio(count: Int, n_features: Int) -> Float32:
    """The count as the ratio `n_sampled_cols_for` will truncate back.

    `builder.cuh:222` computes `Int32(max_features * n_cols)`, so the ratio
    must land in the MIDDLE of the bucket that truncates to `count`, not on its
    lower edge: `count / n_features` can round below and truncate to
    `count - 1`.

    CLAMPED AT 1.0, and the clamp is not cosmetic. At `count == n_features` the
    mid-bucket value is `(n + 0.5) / n`, which is greater than one, and
    `validity_check` refuses `max_features > 1.0` because cuML does
    (`decisiontree.cu:33-35`). `estimator_check` caught exactly that on the
    `max_features=None` path -- the most common configuration there is. The
    clamp is safe because `Int32(1.0 * n) == n` exactly: 1.0 is representable
    and the product is an integer-valued float below 2^24 for any column count
    this implementation can hold.
    """
    var ratio = (Float32(count) + 0.5) / Float32(n_features)
    return 1.0 if ratio > 1.0 else ratio


@fieldwise_init
struct ExtraTreesConfig(ImplicitlyCopyable, Movable):
    """sklearn's constructor, with its names and its defaults.

    Defaults are `ExtraTreesClassifier`'s. `for_regression()` switches the two
    that differ (`criterion`, `max_features`).
    """

    var n_estimators: Int32
    var criterion: Int32
    var max_depth: Int32
    """-1 means sklearn's `None`. See DEPTH_SLACK."""
    var min_samples_split: Int32
    var min_samples_leaf: Int32
    var min_weight_fraction_leaf: Float64
    var max_features_spec: Int
    var max_features_fraction: Float64
    var max_leaf_nodes: Int32
    """sklearn's `max_leaf_nodes`; -1 means sklearn's `None`.

    HONOURED SINCE 2026-09-01 (DEVIATION 466), and it was refused by name
    before that. It is NOT the same field as `max_leaves` below and neither
    is an alias for the other: this one SELECTS A GROWTH MODE. Anything but
    -1 runs the best-first builder -- a priority queue on sklearn's impurity
    improvement, the budget spent one expansion at a time, the search moved
    from pop time to push time (`_tree.pyx:374-508`). `max_leaves` is cuML's
    weaker cap on a breadth-first frontier and reorders nothing. Both may be
    set; the tighter binds. sklearn's own bound, `>= 2`, is enforced by
    `validity_check`."""
    var max_leaves: Int32
    """cuML's `DecisionTreeParams::max_leaves` (`decisiontree.hpp:37` AT
    THIS LANE'S 25.08 PIN -- `:83` is a doc comment there and `:29` is the
    struct brace; the field sits at `:29` only in the v26.08.00 checkout the
    SIBLING lanes read, which is the exact pin-mixing the 2026-08-31 map
    audit found), -1 for unlimited. Refused by cuML's own `validity_check`
    (`decisiontree.cu:30-32`) unless -1 or strictly positive. NOT sklearn's `max_leaf_nodes` and deliberately not
    spelled like it: this is a cap on the leaf COUNT of a breadth-first
    frontier, honoured at `builder.cuh:89` (`IsExpandable`) and `:106` (the
    `break` in `Push`), both of which this lane implements at
    `builder.mojo:292-296` and `:341-345`.

    ADDED TO THIS STRUCT 2026-09-01. The implementation was already here and
    already checked by `builder_check`, but `resolve` hard-coded
    `params.max_leaves = -1`, so NO FIT COULD REACH IT -- the lane's own
    rule that an unreachable checked branch is still unverified. This field is
    the host-side half of the fix; the Python half needs a params slot in
    `bindings/_mojolearn_trees.mojo`, which this lane does not own, and
    until that lands the Python classes deliberately expose no keyword for
    it rather than accepting one that does nothing."""
    var min_impurity_decrease: Float32
    var bootstrap: Bool
    var oob_score: Bool
    var random_state: UInt64
    var warm_start: Bool
    var ccp_alpha: Float64
    var has_class_weight: Bool
    var has_monotonic_cst: Bool
    var monotonic: Int
    """(lane w707) scikit-learn's `monotonic_cst` as the fit's request carries
    it (ensemble/forest_fit_request.mojo XF_W_MONOTONIC): the address of
    `n_features` Int32 words -1 / 0 / 1, a classifier's signs flipped by the
    member; 0 for none. (`has_monotonic_cst` is the old parameter slot, which
    names no constraints and stays refused.)"""
    var max_samples: Int
    """sklearn's `max_samples` RESOLVED TO A COUNT by the caller
    (`_bootstrap.py::_get_n_samples_bootstrap`: None -> 0 here, meaning
    `n_rows`; an int -> itself; a float f -> `max(int(f * n_rows), 1)`).
    Honoured when `bootstrap`; refused by name otherwise, as sklearn does
    (`_forest.py:411-416`). DEVIATION 460."""
    var x_missing: Bool
    """(lane w1101b) The fit's X holds a NaN and no infinity, as the request says (ensemble/forest_fit_request.mojo
    XF_SHAPE_X_MISSING: the caller's one scan of X found it): the trainers take their missing-value form
    (impl/decisiontree/batched_levelalgo/missing_draw.mojo), chosen once per fit. False for every other fit."""
    var tree_balanced: Bool
    """scikit-learn's class_weight='balanced_subsample' with a bootstrap (ensemble/forest_fit_request.mojo
    XF_SHAPE_TREE_BALANCED): every tree weighs its own draws by the class weights counted over them
    (ensemble/tree_class_weight.mojo). A one-output classifier's; False for every other fit."""

    def __init__(out self):
        """`ExtraTreesClassifier()`'s defaults, name for name."""
        self.n_estimators = 100
        self.criterion = CRITERION_GINI
        self.max_depth = -1
        self.min_samples_split = 2
        self.min_samples_leaf = 1
        self.min_weight_fraction_leaf = 0.0
        self.max_features_spec = MAX_FEATURES_SQRT
        self.max_features_fraction = 0.0
        self.max_leaf_nodes = -1
        self.max_leaves = -1
        self.min_impurity_decrease = 0.0
        self.bootstrap = False
        self.oob_score = False
        self.random_state = 0
        self.warm_start = False
        self.ccp_alpha = 0.0
        self.has_class_weight = False
        self.has_monotonic_cst = False
        self.monotonic = 0
        self.max_samples = 0
        self.x_missing = False
        self.tree_balanced = False


    def for_regression(self) -> Self:
        """`ExtraTreesRegressor()`'s defaults: the same, except `criterion`
        is `squared_error` and `max_features` is `1.0` (all of them)."""
        var out = self.copy()
        out.criterion = CRITERION_MSE
        out.max_features_spec = MAX_FEATURES_ALL
        return out^


def refuse_unported(config: ExtraTreesConfig) raises:
    """Every sklearn parameter this implementation does NOT honour, refused BY NAME.

    Each entry names the deviation or the `NOT_IMPLEMENTED.tsv` row that explains it,
    so a caller gets a reason rather than a wall.
    """
    # lane sk-kernels: min_weight_fraction_leaf is honoured (a count bound
    # when every row weighs 1, `fold_min_weight_count`; the weighted
    # classifier's `min_weight_units` otherwise). scikit-learn's range and
    # words.
    if not (
        config.min_weight_fraction_leaf >= 0.0
        and config.min_weight_fraction_leaf <= 0.5
    ):
        raise Error(
            "The 'min_weight_fraction_leaf' parameter must be a float in the"
            " range [0.0, 0.5]. Got " + String(config.min_weight_fraction_leaf)
            + " instead."
        )
    if config.has_monotonic_cst:
        raise Error(
            "slot 17 (has_monotonic_cst) names no constraints: monotonic_cst"
            " travels as the fit request's constraint words; pass 0."
        )
    if config.has_class_weight:
        raise Error(
            "class_weight is not implemented: it becomes a per-sample weight, and"
            " sample_weight is unimplemented; pass class_weight=None."
        )
    # `bootstrap=True` is HONOURED since DEVIATION 460 (cuML's
    # `get_row_sample` bootstrap arm, `randomforest.cuh:64-67`, through the
    # RF lane's Philox implementation). What stays refused is what that arm does not
    # bring: out-of-bag scoring, and `max_samples` without a bootstrap.
    if config.oob_score:
        raise Error(
            "oob_score=True is not implemented: out-of-bag scoring needs the"
            " per-tree bootstrap mask, which is not kept. The bootstrap itself"
            " IS implemented; only its complement set is not. Pass"
            " oob_score=False and score on a held-out set."
        )
    if config.max_samples != 0 and not config.bootstrap:
        raise Error(
            "max_samples applies only when bootstrap=True; pass bootstrap=True"
            " or max_samples=None, as scikit-learn requires."
        )
    if config.max_samples < 0:
        raise Error(
            "max_samples must resolve to a count >= 1 (sklearn's"
            " _get_n_samples_bootstrap); got " + String(config.max_samples)
        )

    if config.warm_start:
        raise Error(
            "warm_start=True is not implemented: there is no incremental fit here,"
            " and accepting it would silently refit from scratch."
        )
    if config.ccp_alpha != 0.0:
        raise Error(
            "ccp_alpha is not implemented: cost-complexity pruning is a"
            " post-processing pass over a fitted tree that neither cuML nor"
            " this implementation implements. Only the default 0.0 is accepted."
        )
    # `max_leaf_nodes` WAS REFUSED HERE UNTIL 2026-09-01 and is now
    # honoured (DEVIATION 466). The refusal's own reasoning is what retired
    # it: it argued only that sklearn's name cannot be mapped onto cuML's
    # `max_leaves`, which is still true and is why the two are separate
    # fields, and never that the capability was impossible. The best-first
    # builder is `builder.mojo`'s second growth mode -- see DEVIATION
    # BLOCKS 466 to 469 there and the closed row in NOT_IMPLEMENTED.tsv.
    # The bound (-1, or >= 2, which is sklearn's) is `validity_check`'s,
    # inside `resolve`, for the same reason `max_leaves`'s bound is cuML's:
    # a restated constant is a constant that drifts.
    if config.n_estimators < 1:
        raise Error(
            "n_estimators must be >= 1; got " + String(config.n_estimators)
        )


@fieldwise_init
struct FitPlan(ImplicitlyCopyable, Movable):
    """What `resolve` decided, reported rather than hidden."""

    var params: DecisionTreeParams
    var n_trees: Int32
    var max_features_count: Int
    var depth_was_unlimited: Bool
    """True when the caller passed sklearn's `max_depth=None` and this plan
    substituted a cap. `depth_cap_bound` after the fit says whether it
    mattered."""
    var bootstrap: Bool
    """sklearn's `bootstrap`, rides to `fit_*` unchanged (DEVIATION 460)."""
    var n_sampled_rows: Int32
    """`selected_rows.size()`: `max_samples` resolved (0 = all rows) when
    `bootstrap`, else 0. Reported back as `meta[5]` so a caller can see the
    count the fit used."""



comptime ET_DEVICE_BATCH = _et_device_batch()
"""The frontier batch width every ExtraTrees fit plans with (DEVIATION 2663)."""


def _et_device_batch() -> Int:
    """DEVIATION 2663: the level loop's batch width, chosen at compile time.

    cuML's `max_batch_size` default is 4096 (`decisiontree.hpp:86-95`) and
    this lane plans every fit with it. It is a SCHEDULING parameter: every
    draw is keyed by (seed, tree, node, feature), the score counts are
    integer atomics per cell, the reduction is per node and the partition is
    range addressed, so a wider batch runs the same trees through fewer
    level cycles (`device_batched_check`'s "max_batch_size=3 must not move a
    tree" is the gate). Each cycle ends in one drain and a host pass over
    its splits, and DEVIATION 211's merged frontier puts up to 67 trees in
    one group at 1M rows, so at depth 16 a 4096 batch runs many cycles.

    FLIPPED TO 16384 ON 2026-09-11 (lane forest-finish, H100 pod
    8gsem9f3thnhvu), over all four (lane, dataset) cells this switch reaches,
    pooled across two passes, ours-only, 1M rows:

        et taxi        0.847      et istella     0.914
        et taxireg     0.989      et istellareg  1.006
        geometric mean 0.9371, quality equal in every cell (identical model
        hashes), so section 9 flips it.

    32768 reads 0.9280 over the same four cells, 0.97 percent better, which is
    inside this lane's pre-registered 2 percent margin, and it doubles the
    level workspace (about 800 MB at 220 columns against 400 MB) on every
    vendor. So 16384 ships and 32768 stays a measurement arm.

    WHAT IT ACTUALLY BUYS, because the original argument was wrong. The
    premise was that a 4096-node frontier runs many cycles, each paying a
    drain and a host pass; the cycle probe measured 266 cycles for a 100-tree
    Istella-S forest at 94 percent of capacity, with the whole host family
    about 3 percent of the loop. What pays is DEVIATION 205's rescue: taxi
    samples 4 columns of 16 and 5.0 percent of its nodes draw an all-constant
    sample (Istella-S, 14 of 220, sees 0.8 percent), and every cycle carrying
    a retry runs two extra staged sub-batches, each restaging and draining.
    That cost scales with CYCLES, so a four-times wider batch pays it a
    quarter as often. At `max_features=1.0` a rescue needs every column
    constant at once, so the regression cells are flat (0.989) or slightly
    negative (1.006), and the geometric mean carries them.

    The width is capped by `split_reduce_kernel`, which puts the node count on
    grid axis y (65535). The workspace grows as batch x n_cols cells
    (DEVIATION 205's survey reads every column).
    """
    # TOMBSTONE: MOJOLEARN_ET_DEVICE_BATCH_65536 (DROPPED-slower) deleted 2026-10-03 by e242fb001; code recoverable at e242fb001^.
    # Restore: git apply experiments/removed/MOJOLEARN_ET_DEVICE_BATCH_65536.patch; record in docs/TOMBSTONES.md.
    # TOMBSTONE: MOJOLEARN_ET_DEVICE_BATCH_32768 (unmeasured arm) deleted 2026-11-15 by expdel2-39-trees; code recoverable at the deletion commit^.
    # Restore: git apply experiments/removed/MOJOLEARN_ET_DEVICE_BATCH_32768.patch
    # TOMBSTONE: MOJOLEARN_ET_DEVICE_BATCH_4096 (unmeasured arm) deleted 2026-11-15 by expdel2-39-trees; code recoverable at the deletion commit^.
    # Restore: git apply experiments/removed/MOJOLEARN_ET_DEVICE_BATCH_4096.patch
    # TOMBSTONE: MOJOLEARN_ET_DEVICE_BATCH_16384 (unmeasured arm) deleted 2026-11-15 by expdel2-39-trees; code recoverable at the deletion commit^.
    # Restore: git apply experiments/removed/MOJOLEARN_ET_DEVICE_BATCH_16384.patch
    # APPLE FAST: 32768. Apple M4, 1M rows, alternating processes, same
    # model hash in every arm (2026-09-25): taxi 16384 -> 32768 0.952,
    # 32768 -> 65536 1.046, 16384 -> 4096 1.239; Istella-S 16384 -> 32768
    # 0.953.
    # IDENTICAL on Apple too since 2026-09-28: the width is bit-inert by the
    # argument above (keyed draws, integer cells, per-node reduction).
    comptime if TARGET_HAS_APPLE_GPU:
        return 32768
    return 16384


def resolve(
    config: ExtraTreesConfig, n_rows: Int, n_features: Int,
    fold_min_weight: Bool = True,
) raises -> FitPlan:
    """sklearn's configuration into cuML's, with every refusal applied first.

    `fold_min_weight` (lane sk-kernels): fold `min_weight_fraction_leaf`
    into `min_samples_leaf` for a fit whose rows all weigh 1. A weighted fit
    passes False and its trainer applies the fraction to the weights (or
    folds it itself when they turn out all 1)."""
    refuse_unported(config)

    var count = resolve_max_features(
        config.max_features_spec, config.max_features_fraction, n_features
    )

    var params = DecisionTreeParams()
    params.min_samples_split = config.min_samples_split
    params.min_samples_leaf = config.min_samples_leaf
    params.min_impurity_decrease = config.min_impurity_decrease
    params.split_criterion = config.criterion
    params.max_features = count_to_ratio(count, n_features)
    # cuML's leaf budget, carried from the config instead of pinned at -1.
    # `validity_check` below is cuML's own test (`decisiontree.cu`, and
    # `decisiontree.mojo:138-139` here): -1 or strictly positive.
    params.max_leaves = config.max_leaves
    # sklearn's OWN budget, which is a growth-mode selector rather than a
    # cap (DEVIATION 466). It was refused by name until 2026-09-01 and is
    # now carried; `validity_check` below applies sklearn's `>= 2` bound.
    params.max_leaf_nodes = config.max_leaf_nodes
    # DEVIATION 2663: the device frontier's batch width (see `_et_device_batch`).
    params.max_batch_size = Int32(ET_DEVICE_BATCH)

    var unlimited = config.max_depth < 0
    if unlimited:
        params.max_depth = Int32(ceil_log2(n_rows if n_rows > 1 else 2)) + DEPTH_SLACK
    else:
        params.max_depth = config.max_depth

    var n_sampled = Int32(0)
    if config.bootstrap:
        n_sampled = Int32(config.max_samples) if config.max_samples > 0 else Int32(n_rows)
    if fold_min_weight:
        fold_min_weight_count(
            params, config.min_weight_fraction_leaf,
            Int(n_sampled) if config.bootstrap else n_rows,
        )
    validity_check(params)
    return FitPlan(
        params, config.n_estimators, count, unlimited, config.bootstrap,
        n_sampled,
    )



@fieldwise_init
struct FitResult(Movable):
    """A fitted forest, and what the fit had to decide."""

    var forest: Forest
    var plan: FitPlan
    var depth_cap_bound: Bool
    """True when some tree reached `params.max_depth` exactly. On an unlimited
    request that means the substituted cap CHANGED the model, and the caller is
    told rather than handed a quietly shallower forest."""


def classifier_plan(
    config: ExtraTreesConfig, n_rows: Int32, n_features: Int32,
    fold_min_weight: Bool = True,
) raises -> FitPlan:
    """Every check and every refusal a classifier fit applies, in ONE place.

    Both `fit_extra_trees_classifier` and `fit_extra_trees_classifier_device`
    call this and nothing else before their trainer. That is DEVIATION 187's
    guarantee made structural: there is no line of policy in either arm, so a
    refusal cannot reach one and miss the other, and adding one to a single arm
    would require splitting this function first.
    """
    if config.criterion != CRITERION_GINI and config.criterion != CRITERION_ENTROPY:
        raise Error(
            "the classification criterion must be gini or entropy; the"
            " regression criteria apply to the regressor only"
        )
    return resolve(config, Int(n_rows), Int(n_features), fold_min_weight)


def depth_cap_bound(forest: Forest, plan: FitPlan) -> Bool:
    """Whether any tree reached `params.max_depth` exactly.

    Shared by both arms for the same reason `classifier_plan` is: on an
    unlimited-depth request this is the number that says whether the
    substituted cap CHANGED the model, and an arm that computed it differently
    would report a different model without fitting a different one.
    """
    var bound = False
    for t in range(len(forest.trees)):  # small-loop(forest.trees: per-tree depth words): reads one depth per fitted tree, no rows
        if forest.trees[t].depth_counter >= plan.params.max_depth:
            bound = True
    return bound


def fit_extra_trees_classifier_device(
    ctx: DeviceContext,
    x_col_major: List[Float32],
    labels: List[Float32],
    n_rows: Int32,
    n_features: Int32,
    n_classes: Int32,
    config: ExtraTreesConfig,
    x_addr: Int = 0,
    x_row_major: Bool = False,  # DEVIATION 2637: a borrowed ROW-major X
    tree_start: Int = 0,
    weights_addr: Int = 0,
    x_dev_rows: Int = 0,
    codes_addr: Int = 0,
    codes_dev: Int = 0,
    n_outputs: Int32 = 1,
    stride: Int32 = 0,
) raises -> FitResult:
    """`ExtraTreesClassifier.fit` with the split search on the GPU.

    lane trees-multi2: `n_outputs` > 1 is a multi-output classifier: `codes_addr` the rows x `n_outputs` host int32
    codes, `n_classes` = `n_outputs * stride` (`fit_classification_device`'s multi-output upload).

    `codes_addr` (lane vdf-scope-trees3; 0: none): the labels are `n_rows`
    int32 class codes at that address, borrowed through this call, in place
    of `labels` (`fit_classification_device`).

    lane sk-kernels: `weights_addr` (0: none) is the per-row weight
    (scikit-learn's sample_weight times its class_weight row), `n_rows`
    Float32 words borrowed through this call (`fit_classification_device`).

    DEVIATION BLOCK -- DEVIATION 187, stated in full in the module docstring.
    The signature is `fit_extra_trees_classifier`'s plus a `DeviceContext`, and
    the body is the same three lines with `fit_classification_device` in place
    of `fit_classification`. Every sklearn parameter is resolved and refused by
    `classifier_plan` before either trainer is reached, so the two arms cannot
    honour different sets.

    **The forest it returns is the SAME forest the host arm returns**, tree for
    tree and node for node, because deviation 183 closed the last difference
    between the device and host trees. `device_forest_check` asserts that
    against this entry point, not only against the raw
    `fit_classification_device`.

    **What is NOT the same, and it is the device trainer's own refusals rather
    than this file's:** `train_classification_device` refuses a class count
    above the score kernel's comptime shared width (DEVIATION 172) and a row
    count above the exact Int64 Gini bound (DEVIATION 175). Both raise out of
    the first tree, before any kernel is enqueued, and both propagate from here
    unchanged. A configuration this arm refuses and the host arm accepts is
    therefore possible, is named when it happens, and is what
    `device_forest_check` uses to prove this arm reaches the device at all.
    """
    # lane sk-weq-trees: without bootstrap the fit drops its zero-weight
    # rows (`DeviceDataset.drop_zero_weight_rows`); the plan (its
    # unlimited-depth cap) is resolved from the kept count, as the host
    # column's plan is after its own drop. Every weight nonzero: n_rows.
    var plan_rows = n_rows
    if weights_addr != 0 and not config.bootstrap:
        var kept = device_count_nonzero_weights(ctx, weights_addr, Int(n_rows))
        if kept > 0:
            plan_rows = Int32(kept)
    # (a `tree_balanced` fit folds the leaf's least weight tree by tree, as a weighted one does after its weights are read)
    var weighed = weights_addr != 0 or config.tree_balanced
    var plan = classifier_plan(
        config, plan_rows, n_features, fold_min_weight=not weighed
    )
    var forest = fit_classification_device(
        ctx,
        x_col_major,
        labels,
        n_rows,
        n_features,
        n_classes,
        plan.params,
        plan.n_trees,
        config.random_state,
        plan.bootstrap,
        plan.n_sampled_rows,
        x_addr=x_addr,
        x_row_major=x_row_major, tree_start=tree_start,
        weights_addr=weights_addr,
        min_weight_fraction=(
            config.min_weight_fraction_leaf if weighed else 0.0
        ),
        x_dev_rows=x_dev_rows,
        codes_addr=codes_addr,
        codes_dev=codes_dev,  # lane vdf2-tail2: the codes on the device (XF_FIT_ROWS)
        n_outputs=n_outputs,
        stride=stride,
        monotonic=config.monotonic,
        missing=config.x_missing,  # lane w1101b
        tree_balanced=config.tree_balanced,
    )
    var bound = depth_cap_bound(forest, plan)
    return FitResult(forest^, plan, bound)


def regressor_plan(
    config: ExtraTreesConfig, n_rows: Int32, n_features: Int32,
    fold_min_weight: Bool = True,
) raises -> FitPlan:
    """`classifier_plan`'s regression twin, for DEVIATION 187's reason.

    Both `fit_extra_trees_regressor` and `fit_extra_trees_regressor_device`
    call this and nothing else before their trainer, so neither arm has a line
    of policy of its own and a refusal cannot reach one and miss the other.
    """
    if not _is_regression_criterion(config.criterion):
        raise Error(
            "the regression criterion must be squared_error, poisson, gamma or"
            " inverse_gaussian; the others are refused by validity_check"
        )
    return resolve(config, Int(n_rows), Int(n_features), fold_min_weight)


def _is_regression_criterion(c: Int32) -> Bool:
    """MSE and DEVIATION 5610's three deviances."""
    return c == CRITERION_MSE or c == CRITERION_POISSON or c == CRITERION_GAMMA or c == CRITERION_INVERSE_GAUSSIAN


def fit_extra_trees_regressor_device(
    ctx: DeviceContext,
    x_col_major: List[Float32],
    y: List[Float32],
    n_rows: Int32,
    n_features: Int32,
    config: ExtraTreesConfig,
    x_addr: Int = 0,
    x_row_major: Bool = False,  # DEVIATION 2637: a borrowed ROW-major X
    tree_start: Int = 0,
    weights_addr: Int = 0,
    x_dev_rows: Int = 0,
    y_dev: Int = 0,
) raises -> FitResult:
    """`ExtraTreesRegressor.fit` with the split search on the GPU.

    lane sk-final: `weights_addr` (0: none) is scikit-learn's per-row
    sample_weight, `n_rows` Float32 words borrowed through this call
    (`fit_regression_device_f32`).

    DEVIATION BLOCK -- DEVIATION 188, CLOSED. This function refused BY NAME
    while `train_regression_device` did not exist: the device reduction had
    nothing exact to rank MSE candidates by. Deviation 189 published cuML's
    own MSE gain as an exact `Int64` key and deviation 206 brought the
    regression device path level with classification, so the refusal's reason
    is gone and keeping it would be the stale-switch defect the Borders
    default already taught this repository once.

    The shape is DEVIATION 187's, unchanged: the signature is
    `fit_extra_trees_regressor`'s plus a `DeviceContext`, both arms call
    `regressor_plan` and nothing else before their trainer, and the dataset is
    uploaded once for the forest (`fit_regression_device`, deviation 184's
    split applied to regression by 206).

    **What is NOT identical to the host arm, and it is deviation 135's ruling
    rather than a defect:** the device trainer consumes labels QUANTIZED to
    fixed point, so `quantize_labels_host` derives the scale here, the tree
    STRUCTURE is bit-identical to the host arm's ON THE CHECK'S FIXTURES
    (the device orders candidates by cuML's exact `Int64` MSE key over the
    quantized labels, deviation 189; the host arm `node_split_random_mse`
    orders by sklearn's `Float64` proxy, deviation 153; the two agree in
    exact arithmetic and can disagree bit for bit on a near-tie the
    device's node-uniform shift turns into an exact tie, which is why the
    CPU column runs `fit_extra_trees_regressor_host_exact` and not this
    arm's host twin), and the LEAF VALUES differ by at most one
    quantization step -- they are means of quantized labels where the
    host's are `Float64` means.
    `device_regression_check` asserts all three against THIS entry point, and
    uses the leaf-value difference as the REACH proof that this arm fits on
    the device at all: an arm that silently served the host fit would return
    bit-equal leaves, and the check requires at least one to differ.
    """
    # lane sk-weq-trees: the plan from the kept rows, as in the classifier
    var plan_rows = n_rows
    if weights_addr != 0 and not config.bootstrap:
        var kept = device_count_nonzero_weights(ctx, weights_addr, Int(n_rows))
        if kept > 0:
            plan_rows = Int32(kept)
    var plan = regressor_plan(
        config, plan_rows, n_features, fold_min_weight=weights_addr == 0
    )
    # cpu3-trees: the labels are quantized on the device (the scale's sum and
    # the per-row truncation), `quantize_labels_host`'s Int32s and scale
    var forest = fit_regression_device_f32(
        ctx,
        x_col_major,
        y,
        n_rows,
        n_features,
        plan.params,
        plan.n_trees,
        config.random_state,
        plan.bootstrap,
        plan.n_sampled_rows,
        x_addr=x_addr,
        x_row_major=x_row_major, tree_start=tree_start,
        weights_addr=weights_addr,
        min_weight_fraction=(
            config.min_weight_fraction_leaf if weights_addr != 0 else 0.0
        ),
        x_dev_rows=x_dev_rows,
        y_dev=y_dev,  # lane vdf2-tail2: the labels on the device (XF_FIT_ROWS)
        monotonic=config.monotonic,
        missing=config.x_missing,  # lane w1101b
    )
    var bound = depth_cap_bound(forest, plan)
    return FitResult(forest^, plan, bound)


def fit_extra_trees_regressor_device_multi(
    ctx: DeviceContext,
    x_col_major: List[Float32],
    y_addr: Int,
    n_rows: Int32,
    n_features: Int32,
    n_targets: Int32,
    config: ExtraTreesConfig,
    x_addr: Int = 0,
    x_row_major: Bool = False,
    tree_start: Int = 0,
    weights_addr: Int = 0,
) raises -> FitResult:
    """audit trees-multi2: `ExtraTreesRegressor.fit` on a y of shape (n_samples, n_targets), n_targets >= 2, with the
    split search on the GPU: `fit_extra_trees_regressor_device`'s plan (from the kept rows of a weighted fit without
    bootstrap) and `fit_regression_device_multi` (each target at its own fixed-point scale; the split by the mean over
    the targets of each target's gain, scikit-learn's multi-output criterion; one mean per target a leaf). `y_addr`
    the host float32 targets rows x targets, row-major, borrowed through this call."""
    var plan_rows = n_rows
    if weights_addr != 0 and not config.bootstrap:
        var kept = device_count_nonzero_weights(ctx, weights_addr, Int(n_rows))
        if kept > 0:
            plan_rows = Int32(kept)
    var plan = regressor_plan(
        config, plan_rows, n_features, fold_min_weight=weights_addr == 0
    )
    var forest = fit_regression_device_multi(
        ctx,
        x_col_major,
        y_addr,
        n_rows,
        n_features,
        n_targets,
        plan.params,
        plan.n_trees,
        config.random_state,
        plan.bootstrap,
        plan.n_sampled_rows,
        x_addr=x_addr,
        x_row_major=x_row_major,
        tree_start=tree_start,
        weights_addr=weights_addr,
        min_weight_fraction=(
            config.min_weight_fraction_leaf if weights_addr != 0 else 0.0
        ),
        missing=config.x_missing,  # lane w1101b
    )
    var bound = depth_cap_bound(forest, plan)
    return FitResult(forest^, plan, bound)


# Public no-context convenience entrypoints train on the GPU. The explicit
# *_reference routines (the independent host oracle for checks) and the CPU
# column's *_host_exact fits live in `extratrees/host_estimator.mojo`.
def fit_extra_trees_classifier(
    x_col_major: List[Float32], labels: List[Float32],
    n_rows: Int32, n_features: Int32, n_classes: Int32,
    config: ExtraTreesConfig,
) raises -> FitResult:
    """GPU-only public fit; the context is owned for this call."""
    var ctx = process_ctx[_DEVCTX_SLOT]()
    return fit_extra_trees_classifier_device(
        ctx, x_col_major, labels, n_rows, n_features, n_classes, config
    )


def fit_extra_trees_regressor(
    x_col_major: List[Float32], y: List[Float32],
    n_rows: Int32, n_features: Int32, config: ExtraTreesConfig,
) raises -> FitResult:
    """GPU-only public fit; use *_reference only for independent checks."""
    var ctx = process_ctx[_DEVCTX_SLOT]()
    return fit_extra_trees_regressor_device(
        ctx, x_col_major, y, n_rows, n_features, config
    )
