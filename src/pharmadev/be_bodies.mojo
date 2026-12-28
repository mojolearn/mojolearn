# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Average bioequivalence by two one-sided tests (Schuirmann 1987) on log-transformed exposure metrics (lane
nf-pharmadev, 2026-12-01; the GPU path lane cov-nf-c-gpu-bayesbe, 2026-12-01).

ONE BODY, TWO COLUMNS. `pd_be_metric` is written over float64 WORDS (core/d64_words.mojo: the native double operation
on the host, the soft binary64 twin in a kernel, the same IEEE word) with every per-metric buffer in a workspace span
of `pd_be_ws_words(n_t, n_r)` words (no List inside the body). The host column (`pd_be_run`, one host task per
metric) and the device column (pharmadev/kernels.mojo `pd_be_kernel`, one thread per metric: the batch is the
metrics, pharmadev/pharmadev_device_run.mojo `pd_be_device`) both call it. Student's t quantile and tail are the
one body of the distribution tails, core/tails_d64.mojo (`d_stdtrit`, `d_student_p`), on both columns.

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
(`_tree`), the means before the centred sums (two passes); products through `dmul` (never fused); logarithms and
exponentials the portable float64 functions (`dlog` / `dexp`), square roots IEEE. A value is admitted when it is
positive and finite (a word test). `bioequivalent` is 1 iff log-scale lower bound >= log theta1 AND upper bound <=
log theta2 (both inclusive), compared on the words. p_value is p_lower when p_lower >= p_upper, else p_upper (false
for a NaN p_lower, as the host's `>=`). Every published word is canonical (`dcanon`).
BITS (2026-12-01, against the host-only float64 version): the same operations in the same order on the host, except
Student's quantile, whose starting value's power is exp(p log x) over words (core/tails_d64.mojo), so ci_lower, ci_upper
and bioequivalent can move in the last bits; a NaN p-value is the canonical word. The device equals the host by IEEE.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_INF, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog, dgt, dge, dle,
    dcanon, dfrom_int,
)
from core.host_parallel import host_parallelize
from core.tails_d64 import d_stdtrit, d_student_p, D_TAIL_LESS, D_TAIL_GREATER  # lane w530-t2: the one tail body (pharmadev/be_tails.mojo, its copy, deleted)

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

#: float64 values as their IEEE words; int32 words
comptime WPtr = MutPointer[UInt64, MutAnyOrigin]
comptime I32Ptr = MutPointer[Int32, MutAnyOrigin]

comptime _QUARTER = UInt64(0x3FD0000000000000)  # 0.25


@always_inline
def pd_be_ws_words(n_t: Int, n_r: Int) -> Int:
    """The workspace words of one metric: the values (test logs then reference logs, or the deltas of each
    sequence) and a scratch copy of the same length for the folds."""
    return 2 * (n_t + n_r)


def _tree(v: WPtr, count: Int) -> D64:
    """The sum of v[0:count] in the fixed pairwise order (neighbours at distance 1, 2, 4, ...); overwrites v."""
    if count == 0:
        return D64_ZERO
    var step = 1
    while step < count:  # the tree's levels
        var i = 0
        while i + step < count:  # the pairs of one level, ascending
            v[unsafe_offset=i] = dadd(v[unsafe_offset=i], v[unsafe_offset=i + step])
            i += 2 * step
        step *= 2
    return v[unsafe_offset=0]


def _mean(vals: WPtr, count: Int, scratch: WPtr) -> D64:
    for i in range(count):
        scratch[unsafe_offset=i] = vals[unsafe_offset=i]
    return ddiv(_tree(scratch, count), dfrom_int(count))


def _ss(vals: WPtr, count: Int, mean: D64, scratch: WPtr) -> D64:
    """The sum of squared deviations from `mean`: one tree fold."""
    for i in range(count):
        var d = dsub(vals[unsafe_offset=i], mean)
        scratch[unsafe_offset=i] = dmul(d, d)
    return _tree(scratch, count)


@always_inline
def _positive_finite(v: D64) -> Bool:
    """v > 0 and finite: a positive word below +infinity (NaN and -0 fail)."""
    return dgt(v, D64_ZERO) and v < D64_INF


@always_inline
def _refuse(j: Int, metrics: Int, code: Int, row: Int, dst: WPtr, err: I32Ptr):
    """Metric j's refusal: the code and row into err[2 j], err[2 j + 1], and every one of its PD_BE_WORDS table words
    the canonical NaN. A refused metric's words are defined by the body, never left to the caller's buffer: the host
    column's table is zero-filled by its caller and the device column's is a fresh uninitialised device buffer, so a
    word the body skipped differed between the columns (GPU job nvc1-0001, 2026-12-14, be_suite "refusal" word 1)."""
    err[unsafe_offset=2 * j] = Int32(code)
    err[unsafe_offset=2 * j + 1] = Int32(row)
    for k in range(PD_BE_WORDS):  # the metric's 12 output rows, on the refusal path only
        dst[unsafe_offset=k * metrics + j] = D64_NAN


@always_inline
def pd_be_metric(design: Int, test: WPtr, n_t: Int, reference: WPtr, n_r: Int, sequence: I32Ptr, metrics: Int,
                 j: Int, alpha: D64, theta1: D64, theta2: D64, ws: WPtr, dst: WPtr, err: I32Ptr):
    """Metric j (column j of the row-major test and reference values): its PD_BE_WORDS outputs into
    dst[k * metrics + j], or a refusal into err[2 j] (PD_BE_ERR_*) and err[2 j + 1] (the row: test rows first, then
    the reference rows after n_t), which the door raises by name, with every word of the metric the canonical NaN
    (`_refuse`). `ws` is the metric's own pd_be_ws_words span. The
    checks come first, so every logarithm and every degree of freedom below is defined. The host loop and the device
    kernel call this, nothing else."""
    err[unsafe_offset=2 * j] = Int32(0)
    err[unsafe_offset=2 * j + 1] = Int32(-1)
    for i in range(n_t):
        if not _positive_finite(test[unsafe_offset=i * metrics + j]):
            _refuse(j, metrics, PD_BE_ERR_VALUE, i, dst, err)
            return
    for i in range(n_r):
        if not _positive_finite(reference[unsafe_offset=i * metrics + j]):
            _refuse(j, metrics, PD_BE_ERR_VALUE, n_t + i, dst, err)
            return
    if design == PD_BE_2X2:
        var k1 = 0
        for i in range(n_t):
            var q = Int(sequence[unsafe_offset=i])
            if q != 0 and q != 1:
                _refuse(j, metrics, PD_BE_ERR_SEQUENCE, i, dst, err)
                return
            k1 += 1 - q
        if k1 < 1 or n_t - k1 < 1 or n_t < 3:
            _refuse(j, metrics, PD_BE_ERR_FEW, -1, dst, err)
            return
    elif design == PD_BE_PAIRED:
        if n_t < 2:
            _refuse(j, metrics, PD_BE_ERR_FEW, -1, dst, err)
            return
    elif n_t < 1 or n_r < 1 or n_t + n_r < 3:
        _refuse(j, metrics, PD_BE_ERR_FEW, -1, dst, err)
        return
    var vals = ws
    var scratch = ws.unsafe_offset(n_t + n_r)
    var est: D64
    var s2: D64
    var var_est: D64
    var df: D64
    var mse: D64
    if design == PD_BE_PARALLEL:
        for i in range(n_t):
            vals[unsafe_offset=i] = dlog(test[unsafe_offset=i * metrics + j])
        for i in range(n_r):
            vals[unsafe_offset=n_t + i] = dlog(reference[unsafe_offset=i * metrics + j])
        var mt = _mean(vals, n_t, scratch)
        var sst = _ss(vals, n_t, mt, scratch)
        var mr = _mean(vals.unsafe_offset(n_t), n_r, scratch)
        var ssr = _ss(vals.unsafe_offset(n_t), n_r, mr, scratch)
        est = dsub(mt, mr)
        df = dfrom_int(n_t + n_r - 2)
        s2 = ddiv(dadd(sst, ssr), df)
        var_est = dmul(s2, dadd(ddiv(D64_ONE, dfrom_int(n_t)), ddiv(D64_ONE, dfrom_int(n_r))))
        mse = s2
    else:
        var n = n_t
        # the deltas of sequence 0 (TR, and every subject of a paired design) at vals[0:n1], of sequence 1 (RT)
        # after them, each in subject order (the original's two appended lists)
        var n1 = 0
        for i in range(n):
            if not (design == PD_BE_2X2 and Int(sequence[unsafe_offset=i]) == 1):
                n1 += 1
        var a1 = 0
        var a2 = n1
        for i in range(n):
            var delta = dsub(dlog(test[unsafe_offset=i * metrics + j]), dlog(reference[unsafe_offset=i * metrics + j]))
            if design == PD_BE_2X2 and Int(sequence[unsafe_offset=i]) == 1:
                vals[unsafe_offset=a2] = delta
                a2 += 1
            else:
                vals[unsafe_offset=a1] = delta
                a1 += 1
        if design == PD_BE_PAIRED:
            var m = _mean(vals, n, scratch)
            var ss = _ss(vals, n, m, scratch)
            est = m
            df = dfrom_int(n - 1)
            s2 = ddiv(ss, df)
            var_est = ddiv(s2, dfrom_int(n))
        else:
            var n2 = n - n1
            var m1 = _mean(vals, n1, scratch)
            var ss1 = _ss(vals, n1, m1, scratch)
            var m2 = _mean(vals.unsafe_offset(n1), n2, scratch)
            var ss2 = _ss(vals.unsafe_offset(n1), n2, m2, scratch)
            est = dmul(D64_HALF, dadd(m1, m2))
            df = dfrom_int(n1 + n2 - 2)
            s2 = ddiv(dadd(ss1, ss2), df)
            var_est = dmul(dmul(_QUARTER, s2), dadd(ddiv(D64_ONE, dfrom_int(n1)), ddiv(D64_ONE, dfrom_int(n2))))
        mse = dmul(D64_HALF, s2)
    var se = dsqrt(var_est)
    var tq = d_stdtrit(df, dsub(D64_ONE, alpha))
    var lo = dsub(est, dmul(tq, se))
    var hi = dadd(est, dmul(tq, se))
    var l1 = dlog(theta1)
    var l2 = dlog(theta2)
    var p_lower = D64_NAN
    var p_upper = D64_NAN
    if dgt(se, D64_ZERO):
        p_lower = d_student_p(ddiv(dsub(est, l1), se), df, D_TAIL_GREATER)
        p_upper = d_student_p(ddiv(dsub(est, l2), se), df, D_TAIL_LESS)
    var p_value = p_lower if dge(p_lower, p_upper) else p_upper
    dst[unsafe_offset=PD_BE_POINT * metrics + j] = dcanon(dexp(est))
    dst[unsafe_offset=PD_BE_CI_LOWER * metrics + j] = dcanon(dexp(lo))
    dst[unsafe_offset=PD_BE_CI_UPPER * metrics + j] = dcanon(dexp(hi))
    dst[unsafe_offset=PD_BE_P_LOWER * metrics + j] = dcanon(p_lower)
    dst[unsafe_offset=PD_BE_P_UPPER * metrics + j] = dcanon(p_upper)
    dst[unsafe_offset=PD_BE_P_VALUE * metrics + j] = dcanon(p_value)
    dst[unsafe_offset=PD_BE_LOG_DIFF * metrics + j] = dcanon(est)
    dst[unsafe_offset=PD_BE_SE * metrics + j] = dcanon(se)
    dst[unsafe_offset=PD_BE_DF * metrics + j] = dcanon(df)
    dst[unsafe_offset=PD_BE_MSE * metrics + j] = dcanon(mse)
    dst[unsafe_offset=PD_BE_CV * metrics + j] = dcanon(dsqrt(dsub(dexp(mse), D64_ONE)))
    dst[unsafe_offset=PD_BE_EQUIV * metrics + j] = D64_ONE if (dge(lo, l1) and dle(hi, l2)) else D64_ZERO


def pd_be_run(design: Int, test_addr: Int, n_t: Int, reference_addr: Int, n_r: Int, sequence_addr: Int,
              metrics: Int, alpha: D64, theta1: D64, theta2: D64, dst_addr: Int, err_addr: Int):
    """The host column: every metric, one host task each (the metrics are independent), each with its own
    workspace. `sequence_addr` may be 0 (no sequence: the paired and parallel designs never read it)."""
    var test = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=test_addr).unsafe_origin_cast[MutAnyOrigin]()
    var reference = MutPointer[UInt64, MutUntrackedOrigin](
        unsafe_from_address=reference_addr).unsafe_origin_cast[MutAnyOrigin]()
    var sequence = MutPointer[Int32, MutUntrackedOrigin](
        unsafe_from_address=sequence_addr).unsafe_origin_cast[MutAnyOrigin]()
    var dst = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst_addr).unsafe_origin_cast[MutAnyOrigin]()
    var err = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=err_addr).unsafe_origin_cast[MutAnyOrigin]()
    var words = pd_be_ws_words(n_t, n_r)

    def task(j: Int) {imm design, imm test, imm n_t, imm reference, imm n_r, imm sequence, imm metrics, imm alpha,
                      imm theta1, imm theta2, imm dst, imm err, imm words}:
        var ws = List[UInt64](length=max(words, 1), fill=UInt64(0))
        pd_be_metric(design, test, n_t, reference, n_r, sequence, metrics, j, alpha, theta1, theta2,
                     ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dst, err)
        _ = len(ws)

    host_parallelize(task, metrics, 512 * metrics * (n_t + n_r))
