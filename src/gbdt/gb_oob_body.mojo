# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GradientBoosting's out-of-bag curve (lane w520-s4a, XG_GB_OOB): the one body of the host column and the device.

scikit-learn's BaseGradientBoosting with subsample < 1 keeps, per stage i, oob_scores_[i] = factor * loss(y, raw) over
the rows stage i left out of its subsample, and oob_improvement_[i] = previous - oob_scores_[i] with previous the
initial prediction's loss over stage 0's out-of-bag rows (i = 0) or oob_scores_[i - 1]; oob_score_ is the last. The
factor makes the reference's own numbers: 2 for the half squared error (the mean squared error) and the half binomial
loss (the deviance), 1 for the absolute, pinball and multinomial losses.

HOW, here. The fitted model's raw predictions after every stage over the training rows (the staged capture of
gbdt/train.mojo, one pass) and each stage's subsample REGENERATED from the fit's seed by the fit's own Bernoulli draw
(gbdt/gpu_util/bootstrap_body.mojo `bootstrap_draw` over the seeds `bootstrap_seed` makes, each of the 65536 seed
slots walking rows gid, gid + stride, ... as gbdt/gpu_util/kernel/bootstrap.mojo's kernel does, its state carried from
stage to stage: the subsample the fit drew, nothing kept per fit). Each row's term in soft binary64 (every vendor and
the host column the same word), the weighted sums exact (xtrees/exact_oob_sum.mojo limbs: order-free), each stage's
mean one correctly rounded division.

GPU-free: the host column and the device both import it."""
from core.soft_f64 import (
    SF64_SIGN, SF64_ZERO, sf64_add, sf64_sub, sf64_mul, sf64_div, sf64_from_f32, sf64_from_int, sf64_exp, sf64_log,
    SF64_ONE, SF64_NAN, sf64_gt,
)
from gbdt.gpu_util.bootstrap_body import bootstrap_draw, bootstrap_seed, BOOTSTRAP_BODY_BERNOULLI
from gbdt.methods.stage_tree_body import stage_abs_residual

comptime GB_OOB_SQUARED = 0
comptime GB_OOB_ABSOLUTE = 1
comptime GB_OOB_QUANTILE = 2
comptime GB_OOB_BINOMIAL = 3
comptime GB_OOB_MULTINOMIAL = 4
#: (lane w1049) GradientBoostingClassifier(loss='exponential')
comptime GB_OOB_EXPONENTIAL = 5
#: (audit w1049a) GradientBoostingRegressor(loss='huber'): each stage's term reads that stage's threshold, the level's
#: lower percentile of every row's absolute residual at the scores the stage started from, taken again here from the
#: staged predictions as the fit took it (gbdt/methods/stage_boosting.mojo); the curve's `alpha` is the level. The
#: initial prediction is scored at GB_OOB_HUBER_FIRST: scikit-learn scores it before it sets the first threshold, at its
#: loss object's own default (sklearn/_loss/loss.py HuberLoss, delta=0.5; _gb.py `_fit_stages`, `initial_loss`)
comptime GB_OOB_HUBER = 6
comptime GB_OOB_HUBER_FIRST = UInt64(0x3FE0000000000000)
#: the fit's seed slots and block width (gbdt/gpu_util/kernel/bootstrap.mojo BOOTSTRAP_SEED_COUNT and
#: BOOTSTRAP_BLOCK_SIZE: the walk's stride is min(seeds, rows rounded up to blocks), the kernel's grid)
comptime GB_OOB_SEEDS = 65536
comptime GB_OOB_BLOCK = 256


def gb_oob_stride(n: Int) -> Int:
    """The bootstrap walk's stride over `n` rows (`bootstrap_grid_blocks` x the block width)."""
    var blocks = GB_OOB_SEEDS // GB_OOB_BLOCK
    var by_rows = (n + GB_OOB_BLOCK - 1) // GB_OOB_BLOCK
    if by_rows < blocks:
        blocks = by_rows
    if blocks < 1:
        blocks = 1
    return blocks * GB_OOB_BLOCK


@always_inline
def gb_oob_flag(subsample: Float32, mut s: UInt64) -> Bool:
    """One row's subsample draw (the fit's Bernoulli `u < subsample`), the seed advanced: True in bag."""
    return bootstrap_draw(BOOTSTRAP_BODY_BERNOULLI, subsample, s) != Float32(0.0)


@always_inline
def gb_oob_term(loss: Int, alpha: UInt64, y: Float32, raw: MutPointer[Float32, MutAnyOrigin], dim: Int) -> UInt64:
    """One row's loss in the reference's units, soft binary64, over its `dim` raw scores at `raw` (a stage's, or the
    initial prediction's). A multinomial model holds one score column a class, `dim` of them, none held at 0 (lane
    w1067; it held a column a class but the last, whose score was 0): the row's loss is its largest score plus the log
    of the sum of exp(score - largest) over the classes, less its own class's score."""
    var yv = sf64_from_f32(y)
    if loss == GB_OOB_MULTINOMIAL:
        var best = sf64_from_f32(raw[unsafe_offset=0])
        for k in range(1, dim):
            var v = sf64_from_f32(raw[unsafe_offset=k])
            if sf64_gt(v, best):
                best = v
        var total = SF64_ZERO
        for k in range(dim):
            total = sf64_add(total, sf64_exp(sf64_sub(sf64_from_f32(raw[unsafe_offset=k]), best)))
        var cls = Int(y)
        var own = sf64_from_f32(raw[unsafe_offset=cls]) if (cls >= 0 and cls < dim) else SF64_ZERO
        return sf64_sub(sf64_add(best, sf64_log(total)), own)
    var p = sf64_from_f32(raw[unsafe_offset=0])
    var d = sf64_sub(yv, p)
    if loss == GB_OOB_SQUARED:
        return sf64_mul(d, d)
    if loss == GB_OOB_ABSOLUTE:
        return d & ~SF64_SIGN
    if loss == GB_OOB_QUANTILE:
        if (d & SF64_SIGN) == UInt64(0):
            return sf64_mul(alpha, d)
        return sf64_mul(sf64_sub(alpha, sf64_from_int(1)), d)
    if loss == GB_OOB_BINOMIAL:  # before the two losses lanes w1049 added, whose tests its rows need not take
        # 2 (log(1 + exp(p)) - y p), as log(1 + exp(-|p|)) + max(p, 0) - y p (no soft log1p exists)
        var absp = p & ~SF64_SIGN
        var softplus = sf64_add(sf64_log(sf64_add(SF64_ONE, sf64_exp(absp | SF64_SIGN))),
                                SF64_ZERO if (p & SF64_SIGN) != UInt64(0) else p)
        var half = sf64_sub(softplus, sf64_mul(yv, p))
        return sf64_add(half, half)
    if loss == GB_OOB_EXPONENTIAL:
        # exp(-p) for class 1, exp(p) for class 0 (scikit-learn's factor is 1)
        return sf64_exp(p ^ SF64_SIGN if y > Float32(0.5) else p)
    if loss == GB_OOB_HUBER:
        # `alpha` the threshold: d^2 / 2 up to it, threshold (|d| - threshold / 2) past it
        var a = d & ~SF64_SIGN
        if sf64_gt(a, alpha):
            return sf64_mul(alpha, sf64_sub(a, sf64_mul(GB_OOB_HUBER_FIRST, alpha)))
        return sf64_mul(GB_OOB_HUBER_FIRST, sf64_mul(a, a))
    return SF64_NAN  # no such loss (the member sends the seven above)


@always_inline
def gb_oob_place(n: Int, stages: Int, stage: Int, initial_step: Int) -> Tuple[Int, Int]:
    """Where a stage's scores lie in the staged block, in rows of `dim` words: (first, step), row i's at first + i step.
    `stage` -1: the initial prediction's, behind the stages' n x stages: one for every row (`initial_step` 0), or (lane
    w1072: a fit that starts from an estimator) each row's own (1). Once per launch or host pass, never per row."""
    if stage < 0:
        return (n * stages, initial_step)
    return (stage, stages)


@always_inline
def gb_oob_residual(staged: MutPointer[Float32, MutAnyOrigin], y: Float32, i: Int, first: Int, step: Int) -> Float32:
    """Row i's absolute residual at the scores a stage of a one-output fit started from: those of the stage before it, or
    the initial prediction's, `gb_oob_place`'s (gbdt/methods/stage_tree_body.mojo `stage_abs_residual`)."""
    return stage_abs_residual(y, staged[unsafe_offset=first + i * step])


@always_inline
def gb_oob_mean(loss_sum: UInt64, weight_sum: UInt64) -> UInt64:
    """A stage's mean loss: one correctly rounded division; NaN for a stage that left out no row of positive weight
    (`gb_oob_carry` replaces it)."""
    return SF64_NAN if weight_sum == SF64_ZERO else sf64_div(loss_sum, weight_sum)


def gb_oob_carry(curve: MutPointer[UInt64, MutAnyOrigin], count: Int):
    """The stages that left out no row take the loss of the measured stage before them (their oob_improvement_ is 0),
    those before the first measured one its loss; a curve with no measured stage stays NaN. scikit-learn leaves out an
    exact count of rows, never none; the learner's Bernoulli draw takes each row on its own, so a stage over few rows
    can draw them all, and the fit was refused for it (lane w722). One pass over the curve, once per fit."""
    var first = 0
    while first < count and curve[unsafe_offset=first] == SF64_NAN:  # small-loop(the leading unmeasured stages)
        first += 1
    if first == count:
        return
    for k in range(first):  # small-loop(the leading unmeasured stages)
        curve[unsafe_offset=k] = curve[unsafe_offset=first]
    for k in range(first + 1, count):  # small-loop(the stages)
        if curve[unsafe_offset=k] == SF64_NAN:
            curve[unsafe_offset=k] = curve[unsafe_offset=k - 1]


def gb_oob_flags_host(mut seeds: List[UInt64], mut flags: List[UInt8], n: Int, subsample: Float32):
    """One stage's subsample on the host column: seed slot gid walks rows gid, gid + stride, ... (the kernel's grid
    stride walk), its state kept for the next stage; flags[i] 1 in bag. Each slot's rows are its own."""
    var stride = gb_oob_stride(n)
    for gid in range(stride):  # driver-loop: over the seed slots (each a serial RNG chain over its rows)
        var s = seeds[gid]
        var i = gid
        while i < n:
            flags[i] = UInt8(1) if gb_oob_flag(subsample, s) else UInt8(0)
            i += stride
        seeds[gid] = s


def gb_oob_seeds(seed: UInt64) -> List[UInt64]:
    """The fit's 65536 bootstrap seeds (`create_bootstrap_seeds`' splitmix64 from the fit's random seed)."""
    var seeds = List[UInt64](capacity=GB_OOB_SEEDS)
    for i in range(GB_OOB_SEEDS):  # small-loop(the seed slots, once per curve)
        seeds.append(bootstrap_seed(seed, i))
    return seeds^
