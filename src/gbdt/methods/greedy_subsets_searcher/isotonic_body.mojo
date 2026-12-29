# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Monotone constraints on SYMMETRIC trees: the statements, written once
(AGENTS.md "One body per operation"; lane w1089d, 2026-12-28).

`GradientBoosting(monotone_constraints=..., grow_policy='SymmetricTree')`.
A symmetric tree takes ONE split a level for all its leaves, so a constraint
cannot be met by refusing a split in one leaf: CatBoost's rule is to keep every
candidate and to PROJECT the leaf values onto the constraint, in the score of
a candidate and again in the leaf estimate. GPU-free: the device kernels
(`kernel/isotonic_scores.mojo`, `leaves_estimation/isotonic_walk.mojo`) and the
CPU column (`gbdt/host/gbdt_oracle.mojo` `_iso_gains`, `_estimate_leaves_walk`)
call the bodies below, so a candidate is scored and a leaf is projected with
the same statements on every column.

THE RULE (CatBoost's CPU trainer; read for behaviour from its documentation
and from the lane's probes of catboost 1.2.10, Q12 and Q16 of
~/mojolearn-evidence/w1089/probes.txt and probes2.txt, whose printed trees the
rule below reproduces by hand; gbdt/PROVENANCE.md):

1. THE LINEAR ORDER. A split on a float column with a sign is a MONOTONE
   level; a split on any other column (no sign, a one-hot column, a category
   statistic) is a free level. The leaves that agree on every free level are
   one SUBTREE, and inside a subtree the leaves are put in one line: the first
   monotone level of the tree is the most significant key, the last the least,
   and a level of sign -1 counts its two sides the other way round. Along that
   line the values may not fall. (Q16, "two depth 3 +1 on 0": the empty leaf
   between the two borders of one feature takes the value of the leaf before
   it, which the other order of the keys does not give.)
2. THE PROJECTION is the weighted isotonic regression of the values along the
   line (pool adjacent violators): a value is put on the line with its weight;
   while the pool before it has a mean at or above its own the two are one
   pool, of their summed weights. A leaf of no row holds the value 0 with the
   weight of the regularizer alone, and takes its pool's value.
3. A CANDIDATE'S SCORE. Each leaf's two sides of the candidate are values
   `sum / (weight + l2)` of weight `weight + l2`. A candidate on a monotone
   column adds one level at the end of the line (each leaf's two sides next to
   each other, in the candidate's direction); a candidate on a free column
   makes two subtrees of each. The projected values `v` are then scored as the
   unprojected ones are: L2 `sum of v * sum`, Cosine `sum of v * sum` over the
   root of `sum of weight * v * v`. No candidate is left out.
4. THE LEAVES. After every step of the leaf estimate the moved point is
   projected the same way, its weights the step's own denominators (Newton:
   the summed second derivatives plus l2; Gradient: the summed weights plus
   l2). (Q16, "Logloss 3 Newton steps" and "3 gradient steps", worked by hand
   to the printed values under these two weights and under no other.)

5. THE MODEL SHRINK. CatBoost resolves `model_shrink_rate` to 0.01 for a fit
   with monotone constraints that does not give it, `model_shrink_mode`
   'Constant' (probe Q22 of ~/mojolearn-evidence/w1089/probes3.txt: its
   `get_all_params` prints 0.009999999776482582, the Float32 of 0.01, and
   'Constant'). At the start of every iteration after the first the whole
   model so far is multiplied by `1 - model_shrink_rate * learning_rate`:
   every row's running prediction (the starting value in it), the stored
   leaf values of every earlier tree, and the model's bias. (Q22, "constraint,
   no average", three trees at learning_rate 0.5: the first tree's leaves
   print 1.2870325 and 0.8910225, which are 1.3 and 0.9 times 0.995 twice;
   "constraint, average": the bias prints 2.7225687506, the targets' mean
   2.75 times 0.995 twice, so the bias is shrunk with the rest.)
   `iso_model_shrink` is the factor and `iso_shrunk` the statement of a
   running prediction, for the device's cursors
   (`kernel/isotonic_scores.iso_shrink_kernel`) and the host column's. The
   stored leaves and the bias take their factors once, when the fit is over
   (`iso_shrink_scales`, `iso_shrunk_leaf`): tree `t` of a model of `n` trees
   was shrunk `n - 1 - t` times, the bias `n - 1` times. `n` counts the trees
   the model KEEPS: a fit cut to its best held-out iteration is the model as
   it stood after that iteration, the one whose held-out loss was read, so
   the shrinks of the iterations it dropped are not in it.
   CatBoost constrains symmetric trees only (Q12: "Monotone constraints are
   unsupported for non-symmetric trees yet"), so its shrink has no other fit:
   the Depthwise and Lossguide trees' constraints are LightGBM's rule
   (`leafwise_score_body.mojo`), which has no shrink.

6. SEVERAL OUTPUTS (MultiRMSE; lane w1089h). A candidate's values are
   projected ONE OUTPUT AT A TIME, each output's line by its own means at the
   leaves' one weight, and the sums over the outputs are the candidate's score
   (Q42 of ~/mojolearn-evidence/w1089/probes7.txt: of six rules on 400 random
   tables of real targets this one picks CatBoost's split on 399 under Cosine,
   the next one on 347; Q45 of probes8.txt: on 1200 tables it picks it on 1196
   under Cosine and 1197 under L2, and in each of the other seven CatBoost's
   split and this rule's best score within 1.5e-14 of each other in doubles:
   candidates whose outputs are pooled to the same totals. Here the smaller
   cell wins equal scores, on every column). THE LEAVES ARE NOT PROJECTED: on all 400 the printed leaf values
   are the two sides' own, falling ones included, so rule 4 is not this
   fit's. The model shrink is (Q42's last line: three trees at learning_rate
   0.5 print 0.660016667 = 0.666666667 x 0.995 x 0.995 in the first), over
   every output's prediction and start. Under ORDERED boosting the same: a
   fold pair of an output is one line (`methods/isotonic_fold_body.mojo`; Q45:
   the rule's split on 1188 of 1200 tables under Cosine, the other 12 ties),
   and Q47 of probes9.txt prints the sides' own means on 300 of 300 tables,
   172 of them falling, and Plain's three shrunk trees to the digit.

What CatBoost refuses is refused in its words by the fit's admission
(`gbdt/options/split_constraints_admission.mojo`): a sign on a categorical
feature, MultiClass, the Exact leaf estimate.

ARITHMETIC. The search projects in Float32 with every stored value flushed
(`ftz`) and each pool's mean one division of its sums, so two candidates that
pool the same leaves score the same bits. The leaf estimate projects in the
walker's doubles (`core/soft_f64`, correctly rounded: the same bits as
hardware doubles), a pool of one leaf keeping its value untouched.

SERIAL BY NATURE: pooling adjacent violators walks one line in order (a
pool's fate depends on the pools before it). A line is a subtree's leaves,
model structure, never rows; the lines of a level and the candidates of a
level are independent and run one a device thread.
"""
from checks.numerics import ftz, identical_mul_add
from core.soft_f64 import (
    SF64_ZERO,
    sf64_add,
    sf64_div,
    sf64_from_f32,
    sf64_gt,
    sf64_is_nan,
    sf64_lt,
    sf64_mul,
    sf64_to_f32,
)
from gbdt.gpu_util.kernel.random_gen import advance_seed_k, next_normal_f
from gbdt.methods.score_calcer_body import cosine_gain


#: the Float32 words one pool of the search's line holds: its summed
#: gradients, its summed `weight + l2` and its summed weights
comptime ISO_POOL_WORDS = 3


#: CatBoost's resolved `model_shrink_rate` of a fit with monotone constraints
#: (rule 5), the Float32 its options hold
comptime ISO_MODEL_SHRINK_RATE = Float32(0.01)


# ---------------------------------------------------------------------------
# THE MODEL SHRINK (rule 5)
# ---------------------------------------------------------------------------


def iso_model_shrink(learning_rate: Float32) -> Float64:
    """The factor the model so far is multiplied by at the start of every
    iteration after the first (rule 5, 'Constant' mode):
    `1 - model_shrink_rate * learning_rate`, in doubles from the two Float32
    options as CatBoost's. Host only, once per fit."""
    var rate = Float64(ISO_MODEL_SHRINK_RATE)
    return 1.0 - rate * Float64(learning_rate)


@always_inline
def iso_shrunk(value: Float32, scale: Float32) -> Float32:
    """One running prediction under the model shrink: one Float32 multiply
    (correctly rounded, nothing to contract), flushed. The device's kernel
    and the host column's rows call it."""
    return ftz(value * scale)


def iso_shrink_scales(trees: Int, shrink: Float64) -> List[Float64]:
    """The factor of each stored tree of a model that keeps `trees` trees
    (rule 5): `shrink` to the power `trees - 1 - t`, a running product from
    the last tree (1) back to the first, whose factor is the bias's too. Host
    doubles, one multiply a tree, once per fit."""
    var scales = List[Float64](length=max(1, trees), fill=1.0)
    var scale = Float64(1.0)
    var t = trees - 1
    while t > 0:  # driver-loop: over the model's trees, last first (a running product, serial by nature)
        scale = scale * shrink
        t -= 1
        scales[t] = scale
    return scales^


def iso_shrunk_leaf(value: Float32, scale: Float64) -> Float32:
    """One stored leaf value under its tree's factor: one product in doubles
    rounded to the Float32 the model holds, flushed. Host only, both
    columns' models."""
    return ftz(Float32(Float64(value) * scale))


# ---------------------------------------------------------------------------
# THE LINEAR ORDER (rule 1)
# ---------------------------------------------------------------------------


@always_inline
def iso_order_leaf(mono_mask: Int, neg_mask: Int, depth: Int, mono: Int, k: Int) -> Int:
    """The leaf at position `k` of the linear order of a tree of `depth`
    levels: bit `d` of `mono_mask` says level `d` is monotone, bit `d` of
    `neg_mask` that its sign is -1, `mono` is the count of monotone levels.
    Positions `[g * 2^mono, (g + 1) * 2^mono)` are subtree `g`, in line. A
    leaf's index holds its side of level `d` in bit `d` (0: at or below the
    border). At most 16 steps; integers only."""
    var key = k & ((1 << mono) - 1)
    var rest = k >> mono
    var left = mono
    var leaf = 0
    for d in range(depth):  # one tree's levels (at most 16)
        var bit = 0
        if ((mono_mask >> d) & 1) != 0:
            left -= 1
            bit = (key >> left) & 1
            if ((neg_mask >> d) & 1) != 0:
                bit = 1 - bit
        else:
            bit = rest & 1
            rest = rest >> 1
        leaf = leaf | (bit << d)
    return leaf


def iso_level_masks(signs: List[Int32]) -> Tuple[Int, Int, Int]:
    """(mono_mask, neg_mask, mono) of a tree whose levels have the signs
    `signs` (0 for a free level). Host only, once per tree."""
    var mono_mask = 0
    var neg_mask = 0
    var mono = 0
    for d in range(len(signs)):  # driver-loop: over one tree's levels
        if signs[d] != Int32(0):
            mono_mask = mono_mask | (1 << d)
            mono += 1
            if signs[d] < Int32(0):
                neg_mask = neg_mask | (1 << d)
    return (mono_mask, neg_mask, mono)


def iso_linear_order(signs: List[Int32]) -> List[UInt32]:
    """The whole linear order of a tree whose levels have the signs `signs`:
    `1 << len(signs)` leaf indices, the subtrees one after another, each
    `1 << mono` long (`iso_level_masks`). Host only, once per tree: a loop
    over the tree's leaves, never rows."""
    var masks = iso_level_masks(signs)
    var depth = len(signs)
    var order = List[UInt32](capacity=1 << depth)
    for k in range(1 << depth):  # driver-loop: over one tree's leaves
        order.append(UInt32(iso_order_leaf(masks[0], masks[1], depth, masks[2], k)))
    return order^


# ---------------------------------------------------------------------------
# THE SEARCH (rules 2 and 3), Float32
# ---------------------------------------------------------------------------


@always_inline
def iso_mean(sum: Float32, weight: Float32) -> Float32:
    """A pool's value: its summed gradients over its summed `weight + l2`;
    0 for a pool of no weight (leaves of no row under l2 = 0)."""
    if weight > Float32(0.0):
        return ftz(sum / weight)
    return Float32(0.0)


@always_inline
def iso_push(
    stack: MutPointer[Float32, MutAnyOrigin],
    base: Int,
    mut top: Int,
    sum_in: Float32,
    weight: Float32,
    lambda_l2: Float32,
):
    """One side of one leaf onto the line (rule 2): its summed gradients
    `sum_in` and summed weights `weight`, pooled with the pools before it
    while their mean is at or above its own. `stack[base ...]` holds the
    line's `top` pools, `ISO_POOL_WORDS` words each."""
    var s = sum_in
    if not (weight > Float32(0.0)):
        # a side of no row: the value 0 (a difference of two folds may leave
        # a last bit there)
        s = Float32(0.0)
    var big = ftz(weight + lambda_l2)
    var raw = weight
    var mean = iso_mean(s, big)
    while top > 0:  # the pools before this one that it joins (serial by nature)
        var at = base + ISO_POOL_WORDS * (top - 1)
        var qs = stack.unsafe_load(at)
        var qb = stack.unsafe_load(at + 1)
        if iso_mean(qs, qb) < mean:
            break
        s = ftz(qs + s)
        big = ftz(qb + big)
        raw = ftz(stack.unsafe_load(at + 2) + raw)
        mean = iso_mean(s, big)
        top -= 1
    var to = base + ISO_POOL_WORDS * top
    stack.unsafe_store(to, s)
    stack.unsafe_store(to + 1, big)
    stack.unsafe_store(to + 2, raw)
    top += 1


@always_inline
def iso_flush[cosine: Bool](
    stack: MutPointer[Float32, MutAnyOrigin],
    base: Int,
    mut top: Int,
    mut score: Float32,
    mut denum_sqr: Float32,
):
    """The line's pools into the candidate's score (rule 3), first pool
    first, and the line emptied: `score += sum * v` and, for the Cosine
    scores, `denum_sqr += weight * v * v`, the pinned mul-adds of
    `leafwise_score_body.add_leaf_score_at_value`."""
    for b in range(top):  # one line's pools
        var at = base + ISO_POOL_WORDS * b
        var s = stack.unsafe_load(at)
        var v = iso_mean(s, stack.unsafe_load(at + 1))
        score = ftz(identical_mul_add(s, v, score))
        comptime if cosine:
            denum_sqr = ftz(
                identical_mul_add(ftz(stack.unsafe_load(at + 2) * v), v, denum_sqr)
            )
    top = 0


@always_inline
def iso_candidate_sums[cosine: Bool](
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    hist_cells: Int,
    stat_count: Int,
    plane: Int,
    bf: Int,
    order: MutPointer[UInt32, MutAnyOrigin],
    n_live: Int,
    run: Int,
    cand_sign: Int32,
    lambda_l2: Float32,
    stack: MutPointer[Float32, MutAnyOrigin],
    base: Int,
    mut score: Float32,
    mut denum_sqr: Float32,
):
    """Candidate cell `bf` of a level of `n_live` leaves (rule 3), its output
    of gradient plane `plane`, into `score` / `denum_sqr`, which the caller
    starts at 0 and 1e-10 as the plain score kernel does and hands to each
    output in turn (rule 6; one output: plane 1). `order` is the level's
    linear order (`n_live` leaf indices, subtrees of `run`), `cand_sign` the
    sign of the candidate's column (0: free). `histograms` and `part_stats`
    are the plain kernel's, `stat_count` planes (the weights, then a plane of
    gradients an output): a cell holds the
    side at or below the border, and the other side is the leaf's total less
    it, with the plain kernel's own statements. `stack[base ...]` is this
    caller's scratch of `2 * n_live` pools."""
    var subtrees = n_live // run
    for g in range(subtrees):  # the level's subtrees (model structure)
        var first = g * run
        var top = 0
        if cand_sign != Int32(0):
            # one line: each leaf's two sides next to each other
            for k in range(first, first + run):  # one subtree's leaves, in line
                var leaf = Int(order.unsafe_load(k))
                var leaf_base = leaf * stat_count * hist_cells
                var weight_left = max(histograms.unsafe_load(leaf_base + bf), Float32(0.0))
                var weight_right = ftz(max(part_stats.unsafe_load(stat_count * leaf) - weight_left, Float32(0.0)))
                var sum_left = histograms.unsafe_load(leaf_base + plane * hist_cells + bf)
                var sum_right = ftz(part_stats.unsafe_load(stat_count * leaf + plane) - sum_left)
                if cand_sign > Int32(0):
                    iso_push(stack, base, top, sum_left, weight_left, lambda_l2)
                    iso_push(stack, base, top, sum_right, weight_right, lambda_l2)
                else:
                    iso_push(stack, base, top, sum_right, weight_right, lambda_l2)
                    iso_push(stack, base, top, sum_left, weight_left, lambda_l2)
            iso_flush[cosine](stack, base, top, score, denum_sqr)
        else:
            # two subtrees: the sides at or below the border, then the others
            for k in range(first, first + run):  # one subtree's leaves, in line
                var leaf = Int(order.unsafe_load(k))
                var leaf_base = leaf * stat_count * hist_cells
                var weight_left = max(histograms.unsafe_load(leaf_base + bf), Float32(0.0))
                var sum_left = histograms.unsafe_load(leaf_base + plane * hist_cells + bf)
                iso_push(stack, base, top, sum_left, weight_left, lambda_l2)
            iso_flush[cosine](stack, base, top, score, denum_sqr)
            for k in range(first, first + run):  # one subtree's leaves, in line
                var leaf = Int(order.unsafe_load(k))
                var leaf_base = leaf * stat_count * hist_cells
                var weight_left = max(histograms.unsafe_load(leaf_base + bf), Float32(0.0))
                var weight_right = ftz(max(part_stats.unsafe_load(stat_count * leaf) - weight_left, Float32(0.0)))
                var sum_left = histograms.unsafe_load(leaf_base + plane * hist_cells + bf)
                var sum_right = ftz(part_stats.unsafe_load(stat_count * leaf + plane) - sum_left)
                iso_push(stack, base, top, sum_right, weight_right, lambda_l2)
            iso_flush[cosine](stack, base, top, score, denum_sqr)


@always_inline
def iso_finish_gain[cosine: Bool](
    score: Float32,
    denum_sqr: Float32,
    score_std_dev: Float32,
    global_seed: UInt64,
    feature_id: Int,
    feature_weight: Float32,
) -> Float32:
    """The tail of one symmetric candidate, the plain score kernel's own
    statements (`kernel/compute_scores.mojo` `compute_optimal_splits_kernel`):
    the Cosine normalization, the noise draw per FEATURE on the score and on
    the zero it is compared with, and the gain times the feature weight. The
    L2 scores have no normalization and no noise."""
    var final_score = score
    var score_before = Float32(0.0)
    comptime if cosine:
        final_score = cosine_gain(score, denum_sqr)
        if score_std_dev != Float32(0.0):
            var seed = advance_seed_k(global_seed + UInt64(feature_id), 4)
            var draw = next_normal_f(seed)
            var neg_draw = -draw[0]
            final_score = ftz(identical_mul_add(neg_draw, score_std_dev, final_score))
            score_before = ftz(identical_mul_add(neg_draw, score_std_dev, score_before))
    return ftz(ftz(final_score - score_before) * feature_weight)


# ---------------------------------------------------------------------------
# THE LEAVES (rules 2 and 4), the walker's doubles
# ---------------------------------------------------------------------------


@always_inline
def iso_pool_value(sum: UInt64, weight: UInt64) -> UInt64:
    """A pool's value as double bits: its summed `value * weight` over its
    summed weight; 0 for a pool of no weight."""
    if (not sf64_is_nan(weight)) and sf64_gt(weight, SF64_ZERO):
        return sf64_div(sum, weight)
    return SF64_ZERO


@always_inline
def iso_project_run(
    points: MutPointer[Float32, MutAnyOrigin],
    order: MutPointer[UInt32, MutAnyOrigin],
    hessians: MutPointer[UInt64, MutAnyOrigin],
    first: Int,
    run: Int,
    pool_sum: MutPointer[UInt64, MutAnyOrigin],
    pool_weight: MutPointer[UInt64, MutAnyOrigin],
    pool_count: MutPointer[UInt32, MutAnyOrigin],
):
    """One subtree's leaf values projected in place (rules 2 and 4):
    `points[leaf]` for the leaves `order[first .. first + run)`, in line,
    each of weight `hessians[leaf]` (double bits: the step's denominator; a
    weight that is not above 0 counts as none). `pool_*[first .. first + run)`
    is this subtree's scratch, which no other subtree touches. A pool of one
    leaf leaves the leaf's value as it is."""
    var top = 0
    for k in range(run):  # one subtree's leaves, in line (serial by nature)
        var leaf = Int(order.unsafe_load(first + k))
        var h = hessians.unsafe_load(leaf)
        if sf64_is_nan(h) or not sf64_gt(h, SF64_ZERO):
            h = SF64_ZERO
        var s = sf64_mul(sf64_from_f32(points.unsafe_load(leaf)), h)
        var count = UInt32(1)
        var value = iso_pool_value(s, h)
        while top > 0:  # the pools before this one that it joins
            var at = first + top - 1
            var qs = pool_sum.unsafe_load(at)
            var qw = pool_weight.unsafe_load(at)
            if sf64_lt(iso_pool_value(qs, qw), value):
                break
            s = sf64_add(qs, s)
            h = sf64_add(qw, h)
            count += pool_count.unsafe_load(at)
            value = iso_pool_value(s, h)
            top -= 1
        pool_sum.unsafe_store(first + top, s)
        pool_weight.unsafe_store(first + top, h)
        pool_count.unsafe_store(first + top, count)
        top += 1
    var at_leaf = 0
    for b in range(top):  # the subtree's pools, in line
        var members = Int(pool_count.unsafe_load(first + b))
        if members > 1:
            var v = sf64_to_f32(
                iso_pool_value(pool_sum.unsafe_load(first + b), pool_weight.unsafe_load(first + b))
            )
            for j in range(members):  # one pool's leaves
                points.unsafe_store(Int(order.unsafe_load(first + at_leaf + j)), v)
        at_leaf += members
