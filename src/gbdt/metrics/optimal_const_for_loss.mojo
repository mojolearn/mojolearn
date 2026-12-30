# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The optimum constant starting approx, per loss.

Reference: `catboost/libs/metrics/optimal_const_for_loss.h`. This is what
`boost_from_average` seeds the cursors with and what the model records as
its bias (`doc_parallel_boosting.h:174-182`, `:434`).

WHAT IS IMPLEMENTED AND WHAT IS NOT, by their switch
(`CalcOneDimensionalOptimumConstApprox`):

    RMSE                 IMPLEMENTED  (CalculateWeightedTargetAverage)
    Logloss/CrossEntropy IMPLEMENTED  (Logit of the weighted average)
    Quantile/MAE         IMPLEMENTED  (CalculateWeightedTargetQuantile over
                                  CalcSampleQuantile with their delta adjust,
                                  `gbdt/metrics/sample_quantile.mojo`,
                                  lane/catboost-parity)
    MAPE                 IMPLEMENTED  (CalculateOptimalConstApproxForMAPE)
    RMSPE / LogCosh / multi-dim
                         NOT YET (refused by name below, never approximated)

THE FLOAT32 TRUNCATION IS THEIRS AND IT IS LOAD-BEARING for bit parity:
`CalculateWeightedTargetAverage` accumulates in double and RETURNS FLOAT
(`inline float`, the narrowing at the return). For RMSE that float is the
answer, widened back to double by the `TMaybe<double>` return; for Logloss
`const double bestProbability = <that float>` widens BEFORE the Logit. A
implementation that kept the average in double end to end would be one ulp off their
bias on real data.

`Logit` is their `math_utils.h` `-log(1 / x - 1)`. HISTORY: the first implementation
took `std.math.log`, whose ~5e-8 error re-decides last bits (the
`checks/pointwise_target_check.mojo` finding); the recorded fix was the
host libm's `log` through `external_call`. NOW (DEVIATION 2262, 2026-09-08):
the library's own `portable_log64` (`checks/numerics.mojo` -- Cephes double
log through fma and basic ops only, measured within 2 ulp of libm by
`check-portable-log64`, the same bits on every host and every device), so
the identical path no longer depends on which C library the host links.
CONSEQUENCE, stated rather than hoped away: the bias's bits now come from
OUR log rather than the host's libm. CatBoost computes theirs with the
host's libm, so the recorded bias can differ from CatBoost's by the ULP
difference between the two logs at that one operand; `check-bfa-oracle`
demands `==` on the bits and may need re-baselining to a documented
1-ULP tolerance on that arm (its RMSE arms carry no log and are
unaffected). Operand order and spelling are theirs, unchanged.
"""

from checks.numerics import portable_exp64, portable_log64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work

# lane gbdt-cpu-rest-4-pwl (2026-11-23): the codes from the GPU-free body
# module (the kernel module's `OBJECTIVE_*` are these), so the host column's
# pointwise searcher calls this function, the one statement of the starting
# constant, instead of restating its arms; this module imports no kernel.
from gbdt.targets.pointwise_bodies import (
    BODY_OBJ_CROSSENTROPY,
    BODY_OBJ_EXPONENTIAL,
    BODY_OBJ_GAMMA,
    BODY_OBJ_LOGLOSS,
    BODY_OBJ_MAE,
    BODY_OBJ_MAPE,
    BODY_OBJ_POISSON,
    BODY_OBJ_QUANTILE,
    BODY_OBJ_RMSE,
)
from gbdt.metrics.sample_quantile import (
    bfa_tree_sum,
    calculate_weighted_target_average,
    calculate_optimal_const_approx_for_mape,
    calculate_weighted_target_quantile,
)

#: their Quantile / MAE `delta` loss parameter's default
#: (`optimal_const_for_loss.h:198`), which this surface does not expose
comptime QUANTILE_CONST_DELTA = 1e-6


#: scikit-learn's clip of a class's share (sklearn/ensemble/_gb.py `_init_raw_predictions`, _loss/loss.py
#: HalfMultinomialLoss `fit_intercept_only`): float64's epsilon
comptime CLASS_SHARE_EPS = 2.220446049250313e-16


def poisson_start_of_mean(mean: Float32) raises -> Float64:
    """The Poisson loss's starting score (lane w707b): the log of the weighted mean target, scikit-learn's baseline of
    HistGradientBoostingRegressor(loss='poisson') (_loss/loss.py `fit_intercept_only` under the log link). One body for
    the host and the device mean. CatBoost's list has no Poisson."""
    if not (mean > Float32(0.0)):
        raise Error("boost_from_average with loss Poisson needs a positive weighted mean target, got " + String(mean))
    return portable_log64(Float64(mean))


def exponential_start_of_logit(logit: Float64) -> Float64:
    """The exponential loss's starting score (lane w1049) from the log-odds of the weighted share of class 1:
    GradientBoostingClassifier(loss='exponential') starts at its half logit link of the prior (sklearn/ensemble/_gb.py
    `_init_raw_predictions`, _loss/link.py HalfLogitLink), half the log-odds, an exact halving. One body for the host's
    and the device's mean."""
    return 0.5 * logit


def class_starts_of_sums(sums: List[Float64], centred: Bool = False) raises -> List[Float64]:
    """MultiClass's starting scores (lane w707b) from each class's summed weight: scikit-learn starts a multinomial fit
    at the log of each class's share (GradientBoostingClassifier's DummyClassifier(strategy='prior'),
    HistGradientBoostingClassifier's baseline), centered over the classes.
    - `centred` (lane w1067; the scikit-learn classes' fits, one tree and one score column a class): K starts,
      log(share_k) less the mean of the K logs, scikit-learn's own numbers (sklearn/_loss/link.py MultinomialLogit
      `link`: the symmetric multinomial logit), so the model's stored starts are the reference's and no predict
      centres anything.
    - else (the learner's MultiClass loop, whose last class is fixed at 0): K - 1 starts, log(share_k) -
      log(share_last), the same probabilities.
    One body for the host's sums (`calc_class_starts`) and the device's (optimal_const_device.mojo
    `class_starts_device`). Once per fit."""
    var classes = len(sums)
    var total = 0.0
    for k in range(classes):  # small-loop(the classes)
        total += sums[k]
    if classes < 2 or not (total > 0.0):
        raise Error("the starting scores need two classes and a positive sum of weights")
    var logs = List[Float64](capacity=classes)
    for k in range(classes):  # small-loop(the classes)
        logs.append(portable_log64(min(max(sums[k] / total, CLASS_SHARE_EPS), 1.0 - CLASS_SHARE_EPS)))
    if centred:
        # the reference's own statements: the geometric mean of the clipped shares (the exponential of the mean of
        # their logs, summed in class order), then log(share_k / geometric mean), in binary64 by the library's one
        # exp and log on every column
        var total_log = 0.0
        for k in range(classes):  # small-loop(the classes)
            total_log += logs[k]
        var geometric = portable_exp64(total_log / Float64(classes))
        var free = List[Float64](capacity=classes)
        for k in range(classes):  # small-loop(the classes)
            free.append(portable_log64(
                min(max(sums[k] / total, CLASS_SHARE_EPS), 1.0 - CLASS_SHARE_EPS) / geometric))
        return free^
    var starts = List[Float64](capacity=classes - 1)
    for k in range(classes - 1):  # small-loop(the classes)
        starts.append(logs[k] - logs[classes - 1])
    return starts^


def calc_class_starts(
    target: List[Float32], weights: List[Float32], has_weights: Bool, classes: Int, centred: Bool = False,
) raises -> List[Float64]:
    """`class_starts_of_sums` of the host's class codes: each class's weights summed in `bfa_tree_sum`'s order (a row
    of another class +0.0), the device's words; unweighted its row count, which those sums are exactly. Unweighted
    the rows are split over the host's cores, weighted the classes. `centred`: `class_starts_of_sums`'s."""
    var n = len(target)
    var sums = List[Float64](length=classes, fill=0.0)
    var tp = Pointer(to=target)
    if not has_weights:
        var tasks = max(host_predict_task_count_work(n, n), 1)
        var chunk = host_predict_chunk(n, tasks)
        var parts = List[Int](length=tasks * classes, fill=0)
        var cp = Pointer(to=parts)

        def count(task: Int) {imm tp, imm cp, imm chunk, imm n, imm classes}:
            for i in range(task * chunk, min((task + 1) * chunk, n)):  # native data loop (one task's rows)
                cp[][task * classes + Int(tp[][i])] += 1

        host_parallelize(count, tasks)
        for k in range(classes):  # small-loop(the classes)
            var held = 0
            for t in range(tasks):  # small-loop(the tasks)
                held += parts[t * classes + k]
            sums[k] = Float64(held)
        return class_starts_of_sums(sums, centred)
    var wp = Pointer(to=weights)
    var sp = Pointer(to=sums)

    def fold(k: Int) {imm tp, imm wp, imm sp, imm n}:
        var vals = List[Float64](length=n, fill=0.0)
        for i in range(n):  # native data loop (one class's plane)
            if Int(tp[][i]) == k:
                vals[i] = Float64(wp[][i])
        sp[][k] = bfa_tree_sum(vals)

    host_parallelize(fold, classes, 4 * classes * n)
    return class_starts_of_sums(sums, centred)


def calc_target_starts(
    target: List[Float32], weights: List[Float32], has_weights: Bool, n_rows: Int, dims: Int,
) raises -> List[Float64]:
    """MultiRMSE's starting scores (lane w1089): each of the `dims` target planes of `n_rows` starts at its own weighted
    mean, the RMSE loss's start a plane (CatBoost's `CalcOptimumConstApprox`, optimal_const_for_loss.h:230-239). The
    statements, the fold order and the narrowing are `calculate_weighted_target_average`'s; the device's are
    optimal_const_device.mojo `target_starts_device`. The planes are split over the host's cores. Once per fit."""
    if n_rows <= 0 or len(target) != dims * n_rows or (has_weights and len(weights) != n_rows):
        raise Error("optimal const approx: " + String(len(target)) + " targets and " + String(len(weights))
            + " weights for " + String(dims) + " dimensions of " + String(n_rows) + " rows")
    # the planes' sums and behind them the weights' total, one unit more of the same fold (lane w1170b: it was summed by
    # one core before the planes); unweighted the row count
    var units = dims + 1 if has_weights else dims
    var sums = List[Float64](length=dims + 1, fill=Float64(n_rows))
    var tp = Pointer(to=target)
    var wp = Pointer(to=weights)
    var sp = Pointer(to=sums)

    def fold(d: Int) {imm tp, imm wp, imm sp, imm n_rows, imm dims, imm has_weights}:
        var vals = List[Float64](length=n_rows, fill=0.0)
        if d == dims:
            for i in range(n_rows):  # native data loop (the weights)
                vals[i] = Float64(wp[][i])
            sp[][d] = bfa_tree_sum(vals)
            return
        for i in range(n_rows):  # native data loop (one target plane)
            vals[i] = Float64(tp[][d * n_rows + i])
        if has_weights:
            for i in range(n_rows):  # native data loop (one target plane)
                vals[i] = vals[i] * Float64(wp[][i])
        sp[][d] = bfa_tree_sum(vals)

    host_parallelize(fold, units, 4 * units * n_rows)
    var total = sums[dims]
    var starts = List[Float64](capacity=dims)
    for d in range(dims):  # small-loop(the target dimensions)
        starts.append(Float64(Float32(sums[d] / total)))
    return starts^


def calc_one_dimensional_optimum_const_approx(
    objective: Int,
    target: List[Float32],
    weights: List[Float32],
    has_weights: Bool,
    # the Quantile level from the loss params map, default 0.5
    # (`optimal_const_for_loss.h:196-197`); MAE's is 0.5
    alpha: Float64 = 0.5,
) raises -> Float64:
    """`NCB::CalcOneDimensionalOptimumConstApprox`'s implemented arms.

    Their unimplemented arms raise BY NAME rather than returning zero: a zero
    from this function is a valid answer (a centered target), so a silent
    fallback would be indistinguishable from arithmetic.
    """
    if objective == BODY_OBJ_RMSE:
        return Float64(
            calculate_weighted_target_average(target, weights, has_weights)
        )
    if objective == BODY_OBJ_POISSON or objective == BODY_OBJ_GAMMA:
        return poisson_start_of_mean(
            calculate_weighted_target_average(target, weights, has_weights)
        )
    if (objective == BODY_OBJ_LOGLOSS or objective == BODY_OBJ_CROSSENTROPY
            or objective == BODY_OBJ_EXPONENTIAL):
        # `const double bestProbability = CalculateWeightedTargetAverage(...)`
        # -- the float32 average widened, THEN their `Logit`.
        var best_probability = Float64(
            calculate_weighted_target_average(target, weights, has_weights)
        )
        if best_probability <= 0.0 or best_probability >= 1.0:
            # their Logit would return +-inf; CB_ENSUREs in the reference keep a
            # constant-label pool out of training before this is reached,
            # and an infinite cursor seed is a poisoned fit. Named here.
            raise Error(
                "boost_from_average: the weighted mean target is "
                + String(best_probability)
                + ", outside (0, 1); a one-class pool has no finite"
                " log-odds"
            )
        # their `Logit` is `-log(1 / x - 1)` (`math_utils.h:27-29`), NOT
        # `log(x / (1 - x))`: the two round differently and the
        # check-bfa-oracle differential measured the naive spelling ONE
        # ULP off CatBoost's bias on both Logloss fixtures. Their operand
        # order, kept exactly; the log is `portable_log64` since
        # DEVIATION 2262 (was the host libm through `external_call`) --
        # see the module docstring for the ULP consequence.
        if objective == BODY_OBJ_EXPONENTIAL:
            return exponential_start_of_logit(-portable_log64(1.0 / best_probability - 1.0))
        return -portable_log64(1.0 / best_probability - 1.0)
    if objective == BODY_OBJ_QUANTILE or objective == BODY_OBJ_MAE:
        # their `inline float` return, widened back by `TMaybe<double>`
        return Float64(
            calculate_weighted_target_quantile(
                target, weights, has_weights,
                0.5 if objective == BODY_OBJ_MAE else alpha,
                QUANTILE_CONST_DELTA,
            )
        )
    if objective == BODY_OBJ_MAPE:
        return Float64(
            calculate_optimal_const_approx_for_mape(target, weights, has_weights)
        )
    raise Error(
        "boost_from_average is not implemented for this loss yet: RMSE,"
        " Logloss, CrossEntropy, Quantile, MAE and MAPE have"
        " CalcOptimumConstApprox arms here; the rest are refused by name"
        " rather than approximated."
    )
