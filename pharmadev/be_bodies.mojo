# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Average bioequivalence by two one-sided tests (Schuirmann 1987) on log-transformed exposure metrics (lane
nf-pharmadev, 2026-12-01). HOST ONLY, float64, CPU column only (`device="cpu"`): one analysis is O(subjects x
metrics) words and ends in Student's t quantile and tail (core/tails64.mojo, the tree's one float64 tail home), the
"small sequential step" case of the family brief; no kernel, so nothing here is compiled for Metal. Each metric (a
column of the inputs: AUC, Cmax, ...) is one independent unit, run across the host cores.

Designs (the PowerTOST / FDA conventions):
    "2x2"      two-sequence two-period crossover. delta_i = log T_i - log R_i; sequence 0 = TR (test first), 1 = RT.
               The period effect cancels: estimate = (mean_TR(delta) + mean_RT(delta)) / 2; the pooled
               within-sequence variance s^2 of delta (n1 + n2 - 2 degrees of freedom) gives
               se = sqrt(s^2 / 4 (1 / n1 + 1 / n2)); the ANOVA residual mean square is MSE = s^2 / 2 and the
               intra-subject CV = sqrt(exp(MSE) - 1).
    "paired"   one sequence, no period term: estimate = mean(delta), se = sqrt(s^2 / n), n - 1 degrees of freedom,
               MSE = s^2 / 2.
    "parallel" two groups, pooled variance: estimate = mean(log T) - mean(log R), s^2 the pooled variance,
               se = sqrt(s^2 (1 / n_T + 1 / n_R)), n_T + n_R - 2 degrees of freedom, MSE = s^2 (CV the total CV).
The 100 (1 - 2 alpha) % interval is estimate +- t_{1 - alpha, df} se, back-transformed. TOST: p_lower =
P(T_df > (estimate - log theta1) / se), p_upper = P(T_df < (estimate - log theta2) / se), p_value the larger.

THE PINNED DECISIONS: every sum over subjects is ONE fixed pairwise (binary tree) fold over the subject index
(`_tree64`), the means before the centred sums (two passes); logarithms and exponentials through the portable
float64 seams (checks/numerics.mojo identical_log64 / identical_exp64), square roots IEEE. `bioequivalent` is 1 iff
log-scale lower bound >= log theta1 AND upper bound <= log theta2 (both inclusive), compared on the float64 words.
"""
from std.math import sqrt
from std.memory import bitcast
from checks.numerics import identical_log64, identical_exp64
from core.tails64 import student_ppf, student_p, nan64, TAIL_LESS, TAIL_GREATER
from core.host_parallel import host_parallelize

comptime PD_BE_2X2 = 0
comptime PD_BE_PAIRED = 1
comptime PD_BE_PARALLEL = 2

#: The float64 output rows (out[k * metrics + j]): the door hands each row back as its own array.
comptime PD_BE_POINT = 0        # point_estimate: exp(estimate), the geometric mean ratio T / R
comptime PD_BE_CI_LOWER = 1
comptime PD_BE_CI_UPPER = 2
comptime PD_BE_P_LOWER = 3
comptime PD_BE_P_UPPER = 4
comptime PD_BE_P_VALUE = 5
comptime PD_BE_LOG_DIFF = 6     # the estimate on the log scale
comptime PD_BE_SE = 7
comptime PD_BE_DF = 8
comptime PD_BE_MSE = 9
comptime PD_BE_CV = 10
comptime PD_BE_EQUIV = 11       # 1.0 or 0.0 (the door writes it as a uint8 array)
comptime PD_BE_WORDS = 12

#: a metric's refusal (err[2 j]); 0 is none
comptime PD_BE_ERR_VALUE = 1      # a value that is not positive and finite (its row in err[2 j + 1])
comptime PD_BE_ERR_SEQUENCE = 2   # a sequence word other than 0 (TR) and 1 (RT)
comptime PD_BE_ERR_FEW = 3        # too few subjects for one residual degree of freedom (2x2: both sequences needed)

comptime F64Ptr = MutPointer[Float64, MutAnyOrigin]
comptime I32Ptr = MutPointer[Int32, MutAnyOrigin]


def _tree64(mut v: List[Float64]) -> Float64:
    """The sum of v in the fixed pairwise order (neighbours at distance 1, 2, 4, ...); overwrites v."""
    var count = len(v)
    if count == 0:
        return 0.0
    var step = 1
    while step < count:  # the tree's levels
        var i = 0
        while i + step < count:  # the pairs of one level, ascending
            v[i] = v[i] + v[i + step]
            i += 2 * step
        step *= 2
    return v[0]


@fieldwise_init
struct _MeanSS(Copyable, Movable):
    var mean: Float64
    var ss: Float64


def _mean_ss(vals: List[Float64]) -> _MeanSS:
    """The mean and the sum of squared deviations of vals: two tree folds."""
    var n = len(vals)
    var a = vals.copy()
    var mean = _tree64(a) / Float64(n)
    var sq = List[Float64](length=n, fill=0.0)
    for i in range(n):
        var d = vals[i] - mean
        sq[i] = d * d
    return _MeanSS(mean, _tree64(sq))


@always_inline
def _positive_finite(v: Float64) -> Bool:
    return v > 0.0 and v - v == 0.0


def pd_be_metric(design: Int, test: F64Ptr, n_t: Int, reference: F64Ptr, n_r: Int, sequence: I32Ptr, metrics: Int,
                 j: Int, alpha: Float64, theta1: Float64, theta2: Float64, dst: F64Ptr, err: I32Ptr):
    """Metric j (column j of the row-major test and reference values): its PD_BE_WORDS outputs into
    dst[k * metrics + j], or a refusal into err[2 j] (PD_BE_ERR_*) and err[2 j + 1] (the row: test rows first, then
    the reference rows after n_t), which the door raises by name. The checks come first, so every logarithm and every
    degree of freedom below is defined."""
    err[2 * j] = Int32(0)
    err[2 * j + 1] = Int32(-1)
    for i in range(n_t):
        if not _positive_finite(test[i * metrics + j]):
            err[2 * j] = Int32(PD_BE_ERR_VALUE)
            err[2 * j + 1] = Int32(i)
            return
    for i in range(n_r):
        if not _positive_finite(reference[i * metrics + j]):
            err[2 * j] = Int32(PD_BE_ERR_VALUE)
            err[2 * j + 1] = Int32(n_t + i)
            return
    if design == PD_BE_2X2:
        var k1 = 0
        for i in range(n_t):
            var q = Int(sequence[i])
            if q != 0 and q != 1:
                err[2 * j] = Int32(PD_BE_ERR_SEQUENCE)
                err[2 * j + 1] = Int32(i)
                return
            k1 += 1 - q
        if k1 < 1 or n_t - k1 < 1 or n_t < 3:
            err[2 * j] = Int32(PD_BE_ERR_FEW)
            return
    elif design == PD_BE_PAIRED:
        if n_t < 2:
            err[2 * j] = Int32(PD_BE_ERR_FEW)
            return
    elif n_t < 1 or n_r < 1 or n_t + n_r < 3:
        err[2 * j] = Int32(PD_BE_ERR_FEW)
        return
    var est: Float64
    var s2: Float64
    var var_est: Float64
    var df: Float64
    var mse: Float64
    if design == PD_BE_PARALLEL:
        var lt = List[Float64](length=n_t, fill=0.0)
        var lr = List[Float64](length=n_r, fill=0.0)
        for i in range(n_t):
            lt[i] = identical_log64(test[i * metrics + j])
        for i in range(n_r):
            lr[i] = identical_log64(reference[i * metrics + j])
        var mt = _mean_ss(lt)
        var mr = _mean_ss(lr)
        est = mt.mean - mr.mean
        df = Float64(n_t + n_r - 2)
        s2 = (mt.ss + mr.ss) / df
        var_est = s2 * (1.0 / Float64(n_t) + 1.0 / Float64(n_r))
        mse = s2
    else:
        var n = n_t
        var d1 = List[Float64]()
        var d2 = List[Float64]()
        for i in range(n):
            var delta = identical_log64(test[i * metrics + j]) - identical_log64(reference[i * metrics + j])
            if design == PD_BE_2X2 and Int(sequence[i]) == 1:
                d2.append(delta)
            else:
                d1.append(delta)
        if design == PD_BE_PAIRED:
            var m = _mean_ss(d1)
            est = m.mean
            df = Float64(n - 1)
            s2 = m.ss / df
            var_est = s2 / Float64(n)
        else:
            var m1 = _mean_ss(d1)
            var m2 = _mean_ss(d2)
            var n1 = len(d1)
            var n2 = len(d2)
            est = 0.5 * (m1.mean + m2.mean)
            df = Float64(n1 + n2 - 2)
            s2 = (m1.ss + m2.ss) / df
            var_est = 0.25 * s2 * (1.0 / Float64(n1) + 1.0 / Float64(n2))
        mse = 0.5 * s2
    var se = sqrt(var_est)
    var tq = student_ppf(1.0 - alpha, df)
    var lo = est - tq * se
    var hi = est + tq * se
    var l1 = identical_log64(theta1)
    var l2 = identical_log64(theta2)
    var p_lower = nan64()
    var p_upper = nan64()
    if se > 0.0:
        p_lower = student_p((est - l1) / se, df, TAIL_GREATER)
        p_upper = student_p((est - l2) / se, df, TAIL_LESS)
    var p_value = p_lower if p_lower >= p_upper else p_upper
    dst[PD_BE_POINT * metrics + j] = identical_exp64(est)
    dst[PD_BE_CI_LOWER * metrics + j] = identical_exp64(lo)
    dst[PD_BE_CI_UPPER * metrics + j] = identical_exp64(hi)
    dst[PD_BE_P_LOWER * metrics + j] = p_lower
    dst[PD_BE_P_UPPER * metrics + j] = p_upper
    dst[PD_BE_P_VALUE * metrics + j] = p_value
    dst[PD_BE_LOG_DIFF * metrics + j] = est
    dst[PD_BE_SE * metrics + j] = se
    dst[PD_BE_DF * metrics + j] = df
    dst[PD_BE_MSE * metrics + j] = mse
    dst[PD_BE_CV * metrics + j] = sqrt(identical_exp64(mse) - 1.0)
    dst[PD_BE_EQUIV * metrics + j] = 1.0 if (lo >= l1 and hi <= l2) else 0.0


def pd_be_run(design: Int, test_addr: Int, n_t: Int, reference_addr: Int, n_r: Int, sequence_addr: Int,
              metrics: Int, alpha: Float64, theta1: Float64, theta2: Float64, dst_addr: Int, err_addr: Int):
    """Every metric, one host task each (the metrics are independent). `sequence_addr` may be 0 (no sequence: the
    paired and parallel designs never read it)."""
    var test = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=test_addr).unsafe_origin_cast[MutAnyOrigin]()
    var reference = MutPointer[Float64, MutUntrackedOrigin](
        unsafe_from_address=reference_addr).unsafe_origin_cast[MutAnyOrigin]()
    var sequence = MutPointer[Int32, MutUntrackedOrigin](
        unsafe_from_address=sequence_addr).unsafe_origin_cast[MutAnyOrigin]()
    var dst = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst_addr).unsafe_origin_cast[MutAnyOrigin]()
    var err = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=err_addr).unsafe_origin_cast[MutAnyOrigin]()

    def task(j: Int) {imm design, imm test, imm n_t, imm reference, imm n_r, imm sequence, imm metrics, imm alpha,
                      imm theta1, imm theta2, imm dst, imm err}:
        pd_be_metric(design, test, n_t, reference, n_r, sequence, metrics, j, alpha, theta1, theta2, dst, err)

    host_parallelize(task, metrics)
