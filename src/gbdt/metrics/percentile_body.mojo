# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCIKIT-LEARN CLASSES' PERCENTILE (audit w1049a): which value of a set the absolute error, the quantile loss and the
Huber loss start from and give a leaf, one body for the host column and every device. GPU-free.

scikit-learn 1.9.1 has two rules and picks by the class and by whether the rows carry weights:

- THE LINEAR PERCENTILE of an unweighted set (numpy.percentile, numpy.median): the sorted value at level (n - 1),
  between two values the straight line. The start of GradientBoostingRegressor (sklearn/ensemble/_gb.py `_init_state`:
  DummyRegressor(strategy='quantile')) and of HistGradientBoostingRegressor (_loss/loss.py `fit_intercept_only`), and
  the leaves of HistGradientBoostingRegressor (_hist_gradient_boosting/gradient_boosting.py `_update_leaves_values`);
- THE LOWER PERCENTILE of a weighted set (sklearn/utils/stats.py `_weighted_percentile`, average=False: the inverted
  CDF): the first sorted value whose running weight reaches level times the whole weight. The same places with
  sample_weight; and EVERY leaf of GradientBoostingRegressor, whose `fit` makes unit weights when none are given, with
  the Huber loss's threshold (`set_huber_delta`).

CatBoost's rule, GradientBoosting's (gbdt/metrics/sample_quantile.mojo, gbdt/methods/kernel/exact_estimation.mojo), is
the lower one with a tie step of 1e-6 on the start and a sort of the leaves' residuals on the upper 22 bits; it is not
changed. A scikit-learn class's fit carries one of the two codes below as its leaf estimation method
(gbdt/gbdt_member.mojo `_sk_fit_config`), and its start reads the same code.

THE LEVEL arrives as a float32 (the loss descriptor's), which lies within half an ulp of the caller's: a running weight
that equals level times the total would be missed by that much, so the lower rule asks for a hair less, 2^-23 of the
need in binary64 (2^-22 where the need itself is a float32)."""
from checks.numerics import ftz
from core.soft_f64 import (
    SF64_ONE, sf64_add, sf64_from_f32, sf64_from_int, sf64_lt, sf64_mul, sf64_sub, sf64_to_f32, sf64_to_int,
)

#: the leaf estimation methods: 2 is Exact, CatBoost's (gbdt/options/catboost_options.mojo LEAF_ESTIMATION_EXACT);
#: 4 and 5 are the scikit-learn classes' (3 is Simple): 4 the linear percentile of an unweighted leaf, 5 the lower one;
#: both the lower one of a weighted leaf
comptime LEAF_EXACT_METHOD = 2
comptime LEAF_PERCENTILE_LINEAR = 4
comptime LEAF_PERCENTILE_LOWER = 5

#: 1 - 2^-23 as a binary64 word, and 1 - 2^-22 as a float32 (both exact)
comptime _LEVEL_HAIR = UInt64(0x3FEFFFFFC0000000)
comptime PERCENTILE_NEED_HAIR = Float32(0.9999997615814209)
comptime _HALF = UInt64(0x3FE0000000000000)


@always_inline
def leaf_is_percentile(method: Int) -> Bool:
    """Whether the method is one of the scikit-learn classes' two percentiles."""
    return method == LEAF_PERCENTILE_LINEAR or method == LEAF_PERCENTILE_LOWER


@always_inline
def leaf_is_solved(method: Int) -> Bool:
    """Whether the method solves a leaf as a quantile of its residuals (Exact and the two percentiles), in place of a
    walk along the loss's derivatives."""
    return method == LEAF_EXACT_METHOD or leaf_is_percentile(method)


@always_inline
def percentile_linear_rank(level: Float32, count: Int, mut part: UInt64) -> Int:
    """The rank (from 0) of the sorted value at or below level (count - 1), and in `part` how far past it the point
    lies, a binary64 word in [0, 1). `count` is at least 1."""
    var at = sf64_mul(sf64_from_f32(level), sf64_from_int(count - 1))
    var low = min(sf64_to_int(at), count - 1)
    part = sf64_sub(at, sf64_from_int(low))
    return low


@always_inline
def percentile_between(low: Float32, high: Float32, part: UInt64) -> Float32:
    """The value `part` of the way from `low` to `high`, numpy's own form: from the nearer end, so the ends and the
    midpoint are exact, in binary64, rounded once."""
    var a = sf64_from_f32(low)
    var b = sf64_from_f32(high)
    var gap = sf64_sub(b, a)
    if sf64_lt(part, _HALF):
        return ftz(sf64_to_f32(sf64_add(a, sf64_mul(gap, part))))
    return ftz(sf64_to_f32(sf64_sub(b, sf64_mul(gap, sf64_sub(SF64_ONE, part)))))


@always_inline
def percentile_lower_rank(level: Float32, count: Int) -> Int:
    """The rank (from 0) of the first of `count` sorted values of unit weight whose running count reaches level times
    `count`."""
    var need = sf64_mul(sf64_mul(sf64_from_f32(level), sf64_from_int(count)), _LEVEL_HAIR)
    var reached = sf64_to_int(need)
    if sf64_lt(sf64_from_int(reached), need):
        reached += 1
    return min(max(reached, 1), count) - 1


def percentile_rank_level(rank: Int, count: Int) -> Float64:
    """The level at which the sample quantile (gbdt/metrics/sample_quantile.mojo `calc_sample_quantile`) of `count`
    unit weights answers the sorted value of that rank: half a row past the one before it, so no rounding moves it.
    A scalar of the starting point, once or twice a fit."""
    return (Float64(rank) + 0.5) / Float64(count)


def percentile_weighted_level(level: Float64) -> Float64:
    """A weighted starting point's level less the hair (the module note). A scalar, once a fit."""
    return level * 0.99999988079071044921875
