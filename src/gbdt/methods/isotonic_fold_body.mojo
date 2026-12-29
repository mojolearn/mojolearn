# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Monotone constraints on SYMMETRIC trees in the FOLD SEARCHER (Ordered
boosting and the pointwise searcher; lane w1089g): a candidate's score under
the projection, written once for both columns. GPU-free. The rule is
`greedy_subsets_searcher/isotonic_body.mojo` (THE RULE); its order of a tree's
leaves and its pool mean are called from here.

What differs from that file's `iso_candidate_sums` is what the searcher holds.

- THE HISTOGRAMS. A cell is two words side by side (the weight, the gradient
  sum), a slot a (leaf, fold); a part is three words (weight, sum, count), its
  slots `stripe` apart a leaf.
- THE FOLDS (`paired`). Under Ordered boosting the folds come in pairs, an
  ESTIMATE slice and the TEST slice behind it. The values are the estimate
  slice's, `sum / (weight + l2)` of weight `weight + l2`, and are projected
  along the line one fold pair at a time; the score reads them against the test
  slice's sums and weights (probes Q33 and Q40 of
  ~/mojolearn-evidence/w1089/probes5.txt and probes7.txt: of five candidate
  rules this one alone picks CatBoost 1.2.10's split on every one of 900 random
  tables, 840 of them outright; in the other 60 CatBoost's split and this
  rule's first best score within 6e-15 of each other in doubles). With one fold
  (the pointwise searcher) the two slices are the same rows, and the score is
  `iso_candidate_sums`'s.
- TIES. Columns of two values often tie under the projection: a candidate whose
  sides pool scores the leaf's own totals whatever its border. CatBoost has no
  rule for them beyond `greater than the best so far` on doubles, whose last
  bit decides: in Q40's trials 0 and 152 the first and third columns score the
  same double, and it takes the third in one and the first in the other. Here
  the smaller cell wins equal scores, as in every other search.
- THE SCORE is a cost the searcher minimizes, with its kernels' own tails
  (`kernel/pointwise_scores.mojo`): one fold, the noise before the column's
  weight and the gain in one rounding; fold pairs, the weight, then the noise.

A pool holds four words: the estimate's summed gradients and summed
`weight + l2`, and the test's summed gradients and weights.

SERIAL BY NATURE as that file's: a line is a subtree's leaves, model
structure; the lines and the candidates are independent."""
from checks.numerics import ftz, identical_mul_add
from gbdt.gpu_util.kernel.random_gen import advance_seed_k, next_normal_f
from gbdt.methods.greedy_subsets_searcher.isotonic_body import iso_mean
from gbdt.methods.score_calcer_body import cosine_cost

#: the Float32 words one pool of a line holds
comptime ISO_FOLD_POOL_WORDS = 4


@always_inline
def iso_fold_push(
    stack: MutPointer[Float32, MutAnyOrigin],
    base: Int,
    mut top: Int,
    est_sum: Float32,
    est_weight: Float32,
    test_sum: Float32,
    test_weight: Float32,
    lambda_l2: Float32,
):
    """One side of one leaf onto the line (`isotonic_body.iso_push`, with the
    test slice's two sums carried along): a slice of no row adds the sum 0."""
    var s = est_sum if est_weight > Float32(0.0) else Float32(0.0)
    var ts = test_sum if test_weight > Float32(0.0) else Float32(0.0)
    var tw = test_weight
    var big = ftz(est_weight + lambda_l2)
    var mean = iso_mean(s, big)
    while top > 0:  # the pools before this one that it joins (serial by nature)
        var at = base + ISO_FOLD_POOL_WORDS * (top - 1)
        var qs = stack.unsafe_load(at)
        var qb = stack.unsafe_load(at + 1)
        if iso_mean(qs, qb) < mean:
            break
        s = ftz(qs + s)
        big = ftz(qb + big)
        ts = ftz(stack.unsafe_load(at + 2) + ts)
        tw = ftz(stack.unsafe_load(at + 3) + tw)
        mean = iso_mean(s, big)
        top -= 1
    var to = base + ISO_FOLD_POOL_WORDS * top
    stack.unsafe_store(to, s)
    stack.unsafe_store(to + 1, big)
    stack.unsafe_store(to + 2, ts)
    stack.unsafe_store(to + 3, tw)
    top += 1


@always_inline
def iso_fold_flush[cosine: Bool](
    stack: MutPointer[Float32, MutAnyOrigin],
    base: Int,
    mut top: Int,
    mut score: Float32,
    mut denum_sqr: Float32,
):
    """The line's pools into the candidate's sums, first pool first, and the
    line emptied: `score += test sum * v` and, for Cosine,
    `denum_sqr += test weight * v * v`."""
    for b in range(top):  # one line's pools
        var at = base + ISO_FOLD_POOL_WORDS * b
        var v = iso_mean(stack.unsafe_load(at), stack.unsafe_load(at + 1))
        score = ftz(identical_mul_add(stack.unsafe_load(at + 2), v, score))
        comptime if cosine:
            denum_sqr = ftz(
                identical_mul_add(ftz(stack.unsafe_load(at + 3) * v), v, denum_sqr)
            )
    top = 0


@always_inline
def iso_fold_push_side[paired: Bool](
    bin_sums: MutPointer[Float32, MutAnyOrigin],
    parts: MutPointer[Float32, MutAnyOrigin],
    cells: Int,
    b: Int,
    leaf: Int,
    fold: Int,
    fold_count: Int,
    stripe: Int,
    right: Bool,
    lambda_l2: Float32,
    stack: MutPointer[Float32, MutAnyOrigin],
    base: Int,
    mut top: Int,
):
    """The side of leaf `leaf` at or below candidate `b`'s border, or above it
    (`right`), of fold (pair) `fold`, onto the line. The side above is the
    part less the cell, its weight never under 0, as the plain kernels'."""
    var cell = (leaf * fold_count + fold) * cells * 2 + 2 * b
    var weight = bin_sums.unsafe_load(cell)
    var total = bin_sums.unsafe_load(cell + 1)
    if right:
        var part = 3 * (leaf * stripe + fold)
        weight = ftz(max(parts.unsafe_load(part) - weight, Float32(0.0)))
        total = ftz(parts.unsafe_load(part + 1) - total)
    var test_weight = weight
    var test_total = total
    comptime if paired:
        var test_cell = cell + 2 * cells
        test_weight = bin_sums.unsafe_load(test_cell)
        test_total = bin_sums.unsafe_load(test_cell + 1)
        if right:
            var test_part = 3 * (leaf * stripe + fold + 1)
            test_weight = ftz(max(parts.unsafe_load(test_part) - test_weight, Float32(0.0)))
            test_total = ftz(parts.unsafe_load(test_part + 1) - test_total)
    iso_fold_push(
        stack, base, top, total, weight, test_total, test_weight, lambda_l2
    )


@always_inline
def iso_fold_candidate_sums[cosine: Bool, paired: Bool](
    bin_sums: MutPointer[Float32, MutAnyOrigin],
    parts: MutPointer[Float32, MutAnyOrigin],
    cells: Int,
    b: Int,
    order: MutPointer[UInt32, MutAnyOrigin],
    n_live: Int,
    run: Int,
    cand_sign: Int32,
    fold_count: Int,
    stripe: Int,
    lambda_l2: Float32,
    stack: MutPointer[Float32, MutAnyOrigin],
    base: Int,
    mut score: Float32,
    mut denum_sqr: Float32,
):
    """Candidate `b` of a level of `n_live` leaves into `score` / `denum_sqr`,
    which the caller starts as its plain kernel does. Fold pair by fold pair,
    subtree by subtree in the level's linear order `order` (subtrees of `run`
    leaves): one line on a column with a sign, `cand_sign`, two on a free one.
    `stack[base ...]` is this caller's scratch of `2 * n_live` pools."""
    var step = 2 if paired else 1
    var fold = 0
    while fold < fold_count:  # the fold pairs (at most the fit's folds)
        for g in range(n_live // run):  # the level's subtrees (model structure)
            var first = g * run
            var top = 0
            if cand_sign != Int32(0):
                var falling = cand_sign < Int32(0)
                for k in range(first, first + run):  # one subtree's leaves, in line
                    var leaf = Int(order.unsafe_load(k))
                    iso_fold_push_side[paired](
                        bin_sums, parts, cells, b, leaf, fold, fold_count,
                        stripe, falling, lambda_l2, stack, base, top,
                    )
                    iso_fold_push_side[paired](
                        bin_sums, parts, cells, b, leaf, fold, fold_count,
                        stripe, not falling, lambda_l2, stack, base, top,
                    )
                iso_fold_flush[cosine](stack, base, top, score, denum_sqr)
            else:
                for side in range(2):  # the sides at or below the border, then the others
                    for k in range(first, first + run):  # one subtree's leaves, in line
                        iso_fold_push_side[paired](
                            bin_sums, parts, cells, b, Int(order.unsafe_load(k)),
                            fold, fold_count, stripe, side == 1, lambda_l2,
                            stack, base, top,
                        )
                    iso_fold_flush[cosine](stack, base, top, score, denum_sqr)
        fold += step


@always_inline
def iso_fold_cost[cosine: Bool, paired: Bool](
    score: Float32,
    denum_sqr: Float32,
    score_std_dev: Float32,
    global_seed: UInt64,
    feature_id: Int,
    weight: Float32,
) -> Float32:
    """The candidate's cost, at its column's weight (module note, THE SCORE).
    One fold: the noise of the Cosine score, then the weight is the caller's
    (`iso_fold_gain` reads the cost before it); fold pairs: the weight, then
    the noise."""
    var cost = -score
    comptime if cosine:
        cost = cosine_cost(score, denum_sqr)
        comptime if paired:
            cost = cost * weight
        if score_std_dev != Float32(0.0):
            var seed = advance_seed_k(global_seed + UInt64(UInt32(feature_id)), 4)
            var draw = next_normal_f(seed)
            cost = identical_mul_add(draw[0], score_std_dev, cost)
    return cost


@always_inline
def iso_fold_gain[paired: Bool](
    cost: Float32, weight: Float32, score_before: Float32
) -> Float32:
    """The cost less the level before it, the word the searcher minimizes:
    one fold, `cost * weight - before` in one rounding; fold pairs, the cost
    (its weight already in it) less before."""
    comptime if paired:
        return cost - score_before
    return identical_mul_add(cost, weight, -score_before)


@always_inline
def iso_fold_stored[paired: Bool](cost: Float32, weight: Float32) -> Float32:
    """The score the winner's record carries to the next level."""
    comptime if paired:
        return cost
    return cost * weight
