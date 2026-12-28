# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVIANCE A GENERALIZED LINEAR REGRESSOR IS SCORED BY, one body per family for the host column and every device
(PoissonRegressor, GammaRegressor and TweedieRegressor; XL_OP_DEVIANCE of x_linear/linear_entry_table_ext.mojo).

scikit-learn's `_GeneralizedLinearRegressor.score` (1.9.1 linear_model/_glm/glm.py) is D^2, the fraction of deviance
explained:

    D^2 = 1 - D(y, mu) / D(y, mean(y))

D the deviance of the estimator's own family, summed over the rows (each by its sample_weight), mean(y) the weighted
mean: the null model, an intercept alone. A constant factor of the deviance cancels, so the sums hold HALF of it:

    power 0       (y - mu)^2 / 2
    power 1       y log(y / mu) - y + mu           (y log y is 0 at y = 0)
    power 2       log(mu / y) + y / mu - 1
    any other p   max(y, 0)^(2 - p) / ((1 - p)(2 - p)) - y mu^(1 - p) / (1 - p) + mu^(2 - p) / (2 - p)

mu is exp(eta) with the log link and eta with the identity link, eta = X coef + intercept (`decision_one`), read before
the link: log mu is then eta itself, and no rounding of mu to float32 stands between the model and its score.

FLOAT64 on every column, over core/d64_words.mojo's words (an Apple GPU has no float64 type): each y, eta and weight is
widened exactly, every product is pinned, exp and log are the library's own. THE ORDER is x_metrics/wsum.mojo's:
WSUM_BLOCK rows a leaf, ascending from 0.0, then the fixed tree fold of the leaves (`wsum_fold_at`, two sums a leaf).
It depends on the row count only.

Two passes: the leaves of sum(w y) and sum(w) (`deviance_mean_leaf`; a target outside the family's range makes the
first sum NaN, which is how the caller learns of it: the targets were finite), then, with the null model's mean, the
leaves of the two deviances (`deviance_leaf`). No launch or allocation here.
"""
from core.d64_words import D64, D64_ZERO, D64_ONE, D64_HALF, D64_NAN, D64_TWO
from core.d64_words import dadd, dsub, dmul, ddiv, dexp, dlog, dlt, dfrom_f32
from x_decomp.ops import FP
from x_metrics.tail import ld64, st64
from x_metrics.wsum import WSUM_BLOCK

#: the families (compile-time: a kernel holds one formula)
comptime DEV_SQUARE = 0
comptime DEV_POISSON = 1
comptime DEV_GAMMA = 2
comptime DEV_POWER = 3


def deviance_family(power: Float64) -> Int:
    """The family of a Tweedie power."""
    if power == 0.0:
        return DEV_SQUARE
    if power == 1.0:
        return DEV_POISSON
    if power == 2.0:
        return DEV_GAMMA
    return DEV_POWER


def deviance_floor(power: Float64) -> Int:
    """The targets a family takes: 0 any (power <= 0), 1 nonnegative (0 < power < 2), 2 positive (power >= 2)."""
    if power >= 2.0:
        return 2
    return 1 if power > 0.0 else 0


@always_inline
def deviance_mean_leaf(b: Int, y: FP, w: FP, weighted: Bool, floor: Int, n: Int, slots: FP):
    """Leaf b of the null model's mean: [sum of w y, sum of w] (float64, 4 words at 4 b). A target outside the family's
    range (`deviance_floor`) makes the first sum NaN."""
    var lo = b * WSUM_BLOCK
    var hi = min(n, lo + WSUM_BLOCK)
    var total = D64_ZERO
    var weight = D64_ZERO
    for i in range(lo, hi):
        var yi = dfrom_f32(y.unsafe_load(i))
        if (floor == 1 and dlt(yi, D64_ZERO)) or (floor == 2 and not dlt(D64_ZERO, yi)):
            yi = D64_NAN
        var wi = D64_ONE
        if weighted:
            wi = dfrom_f32(w.unsafe_load(i))
            yi = dmul(wi, yi)
        total = dadd(total, yi)
        weight = dadd(weight, wi)
    st64(slots, 4 * b, total)
    st64(slots, 4 * b + 2, weight)


@always_inline
def _target_word[family: Int](y: D64, q1: D64, q2: D64) -> D64:
    """What a row's deviances read of y beside y itself, made once a row: log y, or max(y, 0)^(2 - p) / ((1 - p)(2 -
    p)) (q1 = 1 - p, q2 = 2 - p)."""
    comptime if family == DEV_SQUARE:
        return D64_ZERO
    else:
        if not dlt(D64_ZERO, y):
            return D64_ZERO
        var log_y = dlog(y)
        comptime if family == DEV_POWER:
            return ddiv(dexp(dmul(q2, log_y)), dmul(q1, q2))
        else:
            return log_y


@always_inline
def _mean_words[family: Int](mu: D64, log_mu: D64, q1: D64, q2: D64) -> SIMD[DType.uint64, 2]:
    """What a row's deviance reads of a mean: [mu, log mu], or [mu^(1 - p) / (1 - p), mu^(2 - p) / (2 - p)]."""
    comptime if family == DEV_POWER:
        return SIMD[DType.uint64, 2](ddiv(dexp(dmul(q1, log_mu)), q1), ddiv(dexp(dmul(q2, log_mu)), q2))
    else:
        return SIMD[DType.uint64, 2](mu, log_mu)


@always_inline
def _half_deviance[family: Int](y: D64, target: D64, mean: SIMD[DType.uint64, 2]) -> D64:
    """Half the unit deviance of y at a mean (the module note's table), from `_target_word` and `_mean_words`."""
    comptime if family == DEV_SQUARE:
        var e = dsub(y, mean[0])
        return dmul(D64_HALF, dmul(e, e))
    elif family == DEV_POISSON:
        var apart = dsub(mean[0], y)
        if dlt(D64_ZERO, y):
            return dadd(dmul(y, dsub(target, mean[1])), apart)
        return apart
    elif family == DEV_GAMMA:
        return dadd(dsub(mean[1], target), dsub(ddiv(y, mean[0]), D64_ONE))
    else:
        return dadd(dsub(target, dmul(y, mean[0])), mean[1])


@always_inline
def deviance_leaf[family: Int, log_link: Bool](b: Int, eta: FP, y: FP, w: FP, weighted: Bool, n: Int, power: D64,
                                               means: FP, slots: FP):
    """Leaf b of the two deviances: [the model's, the null model's] (float64, 4 words at 4 b of `slots`). `eta` the rows'
    linear predictor, `means` the folded [sum of w y, sum of w]. The null model's mean words are made once a leaf."""
    var q1 = dsub(D64_ONE, power)
    var q2 = dsub(D64_TWO, power)
    var centre = ddiv(ld64(means, 0), ld64(means, 2))
    var log_centre = D64_ZERO
    comptime if family != DEV_SQUARE:
        log_centre = dlog(centre)
    var flat = _mean_words[family](centre, log_centre, q1, q2)
    var lo = b * WSUM_BLOCK
    var hi = min(n, lo + WSUM_BLOCK)
    var model = D64_ZERO
    var null = D64_ZERO
    for i in range(lo, hi):
        var yi = dfrom_f32(y.unsafe_load(i))
        var mu = dfrom_f32(eta.unsafe_load(i))
        var log_mu = mu
        comptime if log_link:
            comptime if family != DEV_POWER:  # (the power family reads log mu alone)
                mu = dexp(mu)
        else:
            comptime if family != DEV_SQUARE:
                log_mu = dlog(mu)
        var target = _target_word[family](yi, q1, q2)
        var one = _half_deviance[family](yi, target, _mean_words[family](mu, log_mu, q1, q2))
        var two = _half_deviance[family](yi, target, flat)
        if weighted:
            var wi = dfrom_f32(w.unsafe_load(i))
            one = dmul(wi, one)
            two = dmul(wi, two)
        model = dadd(model, one)
        null = dadd(null, two)
    st64(slots, 4 * b, model)
    st64(slots, 4 * b + 2, null)
