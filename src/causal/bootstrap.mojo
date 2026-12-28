# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BOOTSTRAP INFERENCE of the causal learners (lane w1047a, 2026-12-28): econml's inference='bootstrap', written from the
public documentation of its BootstrapInference (n_bootstrap_samples 100, bootstrap_type 'pivot').

THE RESAMPLE. Replicate r is the same learner fitted on n rows drawn with replacement. The draw is ours: seeded and fixed,
so a fit is the same everywhere. Row i of the replicate is a row of row i's own arm, at position
`draw_row_index(resample_key(random_state, CAUSAL_KIND_BOOTSTRAP), r, i, the arm's size)` (core/resample_index_map.mojo, a
pure function of (seed, r, i)): the treatment vector, each arm's size and so the cross-fitting folds are the fit's own, and
no replicate can lose an arm. A row's outcome, covariates, weight and group go with it.

THE INTERVALS of an estimate e with replicates b_0 .. b_{B-1}, at level 1 - alpha:
  percentile  [Q(alpha / 2), Q(1 - alpha / 2)], Q the linearly interpolated quantile of the replicates (NumPy's default)
  pivot       [2 e - Q(1 - alpha / 2), 2 e - Q(alpha / 2)]
  normal      e -/+ z(1 - alpha / 2) s, s the replicates' standard deviation (ddof 0, econml's)

THE COST is B whole fits. They are independent: the CPU column runs them over its cores, each holding a copy of its rows; a
GPU column runs them one after another, each fit on the device. Only a fit that asks pays.

ONE BODY: `boot_interval_row` runs over the host's cores here and one thread a row on the device (causal/device_dr.mojo
`op_boot`). No module state; no Float64 in a body (causal/bodies.mojo)."""
from core.d64_words import D64, D64_ZERO, dadd, ddiv, dfrom_int, dlt, dmul, dsqrt, dsub
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.resample_index_map import draw_row_index, resample_key
from causal.bodies import WP64, w64
from causal.common import F64P, normal_inv_cdf64, ptr64, ptri, rows_where, tasks_for

comptime CAUSAL_KIND_BOOTSTRAP: UInt64 = 0xCF02

#: The bootstrap types (core/schema/causal.json `bootstrap_type`); a fitted state keeps the code + 1, 0 without replicates.
comptime BOOT_PIVOT = 0
comptime BOOT_PERCENTILE = 1
comptime BOOT_NORMAL = 2


@fieldwise_init
struct BootLevel(Copyable, ImplicitlyCopyable, Movable):
    """A level's words, made once a call: the two quantiles' lower ranks and fractions, and the normal quantile."""
    var low: Int
    var low_part: Float64
    var high: Int
    var high_part: Float64
    var z: Float64


def boot_level(count: Int, alpha: Float64) raises -> BootLevel:
    if not (alpha > 0.0 and alpha < 1.0):
        raise Error("ValueError: interval: alpha must be in (0, 1)")
    var low = 0.5 * alpha * Float64(count - 1)
    var high = (1.0 - 0.5 * alpha) * Float64(count - 1)
    return BootLevel(Int(low), low - Float64(Int(low)), Int(high), high - Float64(Int(high)),
                     normal_inv_cdf64(1.0 - 0.5 * alpha))


# ---------------------------------------------------------------- the body


@always_inline
def _sift(w: WP64, stride: Int, start: Int, count: Int):
    """One heap step: the word at `start` down to its place among the first `count` (a max-heap, stride words apart)."""
    var at = start
    var value = w[unsafe_offset=at * stride]
    while 2 * at + 1 < count:  # small-loop(the heap's levels)
        var child = 2 * at + 1
        if child + 1 < count and dlt(w[unsafe_offset=child * stride], w[unsafe_offset=(child + 1) * stride]):
            child += 1
        if not dlt(value, w[unsafe_offset=child * stride]):
            break
        w[unsafe_offset=at * stride] = w[unsafe_offset=child * stride]
        at = child
    w[unsafe_offset=at * stride] = value


@always_inline
def _quantile(w: WP64, stride: Int, count: Int, rank: Int, part: D64) -> D64:
    var a = w[unsafe_offset=rank * stride]
    if rank + 1 >= count:
        return a
    return dadd(a, dmul(dsub(w[unsafe_offset=(rank + 1) * stride], a), part))


@always_inline
def boot_interval_row(
    i: Int, reps: WP64, m: Int, count: Int, estimate: D64, kind: Int, low: Int, low_part: D64, high: Int, high_part: D64,
    z: D64, lower: WP64, upper: WP64,
):
    """Row i's interval from its `count` replicates reps[r m + i], which a quantile interval sorts in place (heapsort: no
    second buffer, about 2 B log2 B compares)."""
    var w = reps.unsafe_offset(i)
    if kind == BOOT_NORMAL:
        var total = D64_ZERO
        for r in range(count):  # the replicates
            total = dadd(total, w[unsafe_offset=r * m])
        var mean = ddiv(total, dfrom_int(count))
        var squares = D64_ZERO
        for r in range(count):  # the replicates
            var away = dsub(w[unsafe_offset=r * m], mean)
            squares = dadd(squares, dmul(away, away))
        var half = dmul(z, dsqrt(ddiv(squares, dfrom_int(count))))
        lower[unsafe_offset=i] = dsub(estimate, half)
        upper[unsafe_offset=i] = dadd(estimate, half)
        return
    # one loop of heap steps: the first count // 2 build the heap, the rest each take its largest word out
    var build = count // 2
    for step in range(build + count - 1):  # the heapsort's steps
        var start = build - 1 - step
        var size = count
        if step >= build:
            size = count - 1 - (step - build)
            start = 0
            var largest = w[unsafe_offset=0]
            w[unsafe_offset=0] = w[unsafe_offset=size * m]
            w[unsafe_offset=size * m] = largest
        _sift(w, m, start, size)
    var q0 = _quantile(w, m, count, low, low_part)
    var q1 = _quantile(w, m, count, high, high_part)
    if kind == BOOT_PERCENTILE:
        lower[unsafe_offset=i] = q0
        upper[unsafe_offset=i] = q1
    else:
        var twice = dadd(estimate, estimate)
        lower[unsafe_offset=i] = dsub(twice, q1)
        upper[unsafe_offset=i] = dsub(twice, q0)


# ---------------------------------------------------------------- the host


def boot_intervals(reps: F64P, m: Int, count: Int, estimates: F64P, kind: Int, level: BootLevel, lower: F64P, upper: F64P):
    """The m rows' intervals over the host's cores; `reps` (count x m) is sorted in place."""
    var units = tasks_for(m, 32 * m * count)
    var chunk = host_predict_chunk(m, units)
    var words: List[Float64] = [level.low_part, level.high_part, level.z]
    var given = w64(Int(words.unsafe_ptr()))
    var rw = w64(Int(reps))
    var ew = w64(Int(estimates))
    var lw = w64(Int(lower))
    var uw = w64(Int(upper))

    def rows(unit: Int) {imm chunk, imm m, imm count, imm kind, imm level, imm given, imm rw, imm ew, imm lw, imm uw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            boot_interval_row(i, rw, m, count, ew[unsafe_offset=i], kind, level.low, given[unsafe_offset=0], level.high,
                              given[unsafe_offset=1], given[unsafe_offset=2], lw, uw)

    host_parallelize(rows, units)
    _ = len(words)


def gather_rows_f64(src: F64P, width: Int, rows: List[Int], dst: F64P):
    """dst row r = src row rows[r] (width float64 words each), split over the host's cores."""
    var m = len(rows)
    var rp = ptri(rows)
    var units = tasks_for(m, m * width)
    var chunk = host_predict_chunk(m, units)

    def take(unit: Int) {imm chunk, imm m, imm rp, imm src, imm width, imm dst}:
        for r in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            for c in range(width):
                dst[unsafe_offset=r * width + c] = src[unsafe_offset=rp[unsafe_offset=r] * width + c]

    host_parallelize(take, units)


def boot_rows(t: F64P, n: Int, seed: UInt64, replicate: Int) -> List[Int]:
    """THE RESAMPLE's rows of one replicate, split over the host's cores."""
    var controls = rows_where(t, n, 0.0)
    var treated = rows_where(t, n, 1.0)
    var cp = ptri(controls)
    var tp = ptri(treated)
    var n0 = Int32(len(controls))
    var n1 = Int32(len(treated))
    var key = resample_key(seed, CAUSAL_KIND_BOOTSTRAP)
    var drawn = List[Int](length=n, fill=0)
    var dp = ptri(drawn)
    var units = tasks_for(n, 32 * n)
    var chunk = host_predict_chunk(n, units)

    def draw(unit: Int) {imm chunk, imm n, imm t, imm cp, imm tp, imm n0, imm n1, imm key, imm replicate, imm dp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if t[unsafe_offset=i] == 1.0:
                dp[unsafe_offset=i] = tp[unsafe_offset=Int(draw_row_index(key, replicate, i, n1))]
            else:
                dp[unsafe_offset=i] = cp[unsafe_offset=Int(draw_row_index(key, replicate, i, n0))]

    host_parallelize(draw, units)
    _ = len(controls)
    _ = len(treated)
    return drawn^
