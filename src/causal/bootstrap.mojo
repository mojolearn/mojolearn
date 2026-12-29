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
GPU column runs them one after another, each fit on the device. Only a fit that asks pays. A DRLearner with a model_final or a
featurizer of its own keeps its replicates' pseudo-outcomes at fit; an interval of effect(X) then fits the B final stages
(causal/causal_member.mojo `_final_intervals`), the same way: a member's FIT is one model, so a GPU column launches them in turn.
Over models of another class the CPU column runs them at once too, but for a meta-estimator's (causal/given_models.mojo WHICH
FITS RUN AT ONCE).

ONE BODY: `boot_interval_row` runs over the host's cores here and one thread a row on the device (causal/device_dr.mojo
`op_boot`). No module state; no Float64 in a body (causal/bodies.mojo)."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, deq, dfrom_int, dlt, dmul, dsqrt, dsub
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.resample_index_map import draw_row_index, resample_key
from core.step_words import StepUInt64s, StepWords  # a word by its place: the raw pointer is touched there alone
from causal.bodies import dr_vectors, w64
from causal.common import F64P, normal_inv_cdf64, ptr64, ptri, rows_where, tasks_for

comptime StepFloat64s = StepWords[DType.float64]  # host columns only

comptime CAUSAL_KIND_BOOTSTRAP: UInt64 = 0xCF03  # (0xCF01, 0xCF02: causal/folds.mojo)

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
def _sift(w: StepUInt64s, i: Int, stride: Int, start: Int, count: Int):
    """One heap step: the word at `start` down to its place among the first `count` (a max-heap, stride words apart, its
    first word at i)."""
    var at = start
    var value = w.load(i + at * stride)
    while 2 * at + 1 < count:  # small-loop(the heap's levels)
        var child = 2 * at + 1
        var larger = w.load(i + child * stride)
        if child + 1 < count:
            var other = w.load(i + (child + 1) * stride)
            if dlt(larger, other):
                child += 1
                larger = other
        if not dlt(value, larger):
            break
        w.store(i + at * stride, larger)
        at = child
    w.store(i + at * stride, value)


@always_inline
def _quantile(w: StepUInt64s, i: Int, stride: Int, count: Int, rank: Int, part: D64) -> D64:
    var a = w.load(i + rank * stride)
    if rank + 1 >= count:
        return a
    return dadd(a, dmul(dsub(w.load(i + (rank + 1) * stride), a), part))


@always_inline
def _sorted(w: StepUInt64s, i: Int, stride: Int, count: Int):
    """The `count` words w[i + r stride] put in ascending order in place (heapsort: no second buffer, about 2 count log2 count
    compares)."""
    # one loop of heap steps: the first count // 2 build the heap, the rest each take its largest word out
    var build = count // 2
    for step in range(build + count - 1):  # the heapsort's steps
        var start = build - 1 - step
        var size = count
        if step >= build:
            size = count - 1 - (step - build)
            start = 0
            var largest = w.load(i)
            w.store(i, w.load(size * stride + i))
            w.store(size * stride + i, largest)
        _sift(w, i, stride, start, size)


@always_inline
def iterations_word(w: StepUInt64s, i: Int, stride: Int, count: Int, median: Bool) -> D64:
    """One row's quantity over its `count` cross-fitting iterations w[i + r stride] (causal/dr.mojo THE ITERATIONS): their
    mean, folded in the iterations' order, or their median, which sorts them in place: the mean of all of them, or of the middle
    one or two, so a kernel holds one addition and one division (AGENTS.md part 6, the inlined size)."""
    var first = 0
    var end = count
    if median:
        _sorted(w, i, stride, count)
        first = (count - 1) // 2
        end = count // 2 + 1
    var total = w.load(i + first * stride)
    if end - first == 1:
        return total
    for r in range(first + 1, end):  # the iterations
        total = dadd(total, w.load(i + r * stride))
    return ddiv(total, dfrom_int(end - first))


@always_inline
def dr_combine_row(i: Int, n: Int, arms: Int, t: StepUInt64s, table: StepUInt64s, count: Int, median: Bool, cols: StepUInt64s):
    """Row i of causal/dr.mojo THE ITERATIONS and THE CONTRASTS: `table` holds each iteration's THE TABLE (causal/bodies.mojo
    `dr_vectors`); every word of the first becomes the mean or the median of the `count`, and then each treatment j's three
    vectors of `cols` are written: its pseudo-outcome phi_j (its doubly robust outcome less the control's), its ATT term and
    1(T = j)."""
    var vectors = dr_vectors(arms)
    if count > 1:
        for v in range(vectors):  # the table's vectors
            table.store(v * n + i, iterations_word(table, v * n + i, vectors * n, count, median))
    var control = table.load(2 * arms * n + i)
    var own = t.load(i)
    for j in range(1, arms):  # the treatments
        var at = 3 * (j - 1) * n + i
        cols.store(at, dsub(table.load((2 * arms + j) * n + i), control))
        cols.store(at + n, table.load((3 * arms + j - 1) * n + i))
        cols.store(at + 2 * n, D64_ONE if deq(own, dfrom_int(j)) else D64_ZERO)


@always_inline
def boot_interval_row(
    i: Int, w: StepUInt64s, m: Int, count: Int, estimates: StepUInt64s, kind: Int, low: Int, high: Int, given: StepUInt64s,
    lower: StepUInt64s, upper: StepUInt64s,
):
    """Row i's interval from its `count` replicates w[r m + i], which a quantile interval sorts in place (`_sorted`).
    `given`: the level's two fractions and its normal quantile."""
    var estimate = estimates.load(i)
    if kind == BOOT_NORMAL:
        var total = D64_ZERO
        for r in range(count):  # the replicates
            total = dadd(total, w.load(r * m + i))
        var mean = ddiv(total, dfrom_int(count))
        var squares = D64_ZERO
        for r in range(count):  # the replicates
            var away = dsub(w.load(r * m + i), mean)
            squares = dadd(squares, dmul(away, away))
        var half = dmul(given.load(2), dsqrt(ddiv(squares, dfrom_int(count))))
        lower.store(i, dsub(estimate, half))
        upper.store(i, dadd(estimate, half))
        return
    _sorted(w, i, m, count)
    var q0 = _quantile(w, i, m, count, low, given.load(0))
    var q1 = _quantile(w, i, m, count, high, given.load(1))
    if kind == BOOT_PERCENTILE:
        lower.store(i, q0)
        upper.store(i, q1)
    else:
        var twice = dadd(estimate, estimate)
        lower.store(i, dsub(twice, q1))
        upper.store(i, dsub(twice, q0))


# ---------------------------------------------------------------- the host


def boot_intervals(reps: F64P, m: Int, count: Int, estimates: F64P, kind: Int, level: BootLevel, lower: F64P, upper: F64P):
    """The m rows' intervals over the host's cores; `reps` (count x m) is sorted in place."""
    var units = tasks_for(m, 32 * m * count)
    var chunk = host_predict_chunk(m, units)
    var words: List[Float64] = [level.low_part, level.high_part, level.z]
    var given = StepUInt64s(w64(Int(ptr64(words))))
    var rw = StepUInt64s(w64(Int(reps)))
    var ew = StepUInt64s(w64(Int(estimates)))
    var lw = StepUInt64s(w64(Int(lower)))
    var uw = StepUInt64s(w64(Int(upper)))

    def rows(unit: Int) {imm chunk, imm m, imm count, imm kind, imm level, imm given, imm rw, imm ew, imm lw, imm uw}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            boot_interval_row(i, rw, m, count, ew, kind, level.low, level.high, given, lw, uw)

    host_parallelize(rows, units)
    _ = len(words)


def gather_rows_f64(src: F64P, width: Int, rows: List[Int], dst: F64P):
    """dst row r = src row rows[r] (width float64 words each), split over the host's cores."""
    var m = len(rows)
    var units = tasks_for(m, m * width)
    var chunk = host_predict_chunk(m, units)
    var given = StepFloat64s(src)
    var taken = StepFloat64s(dst)

    def take(unit: Int) {imm chunk, imm m, imm rows, imm given, imm width, imm taken}:
        for r in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's rows
            for c in range(width):
                taken.store(r * width + c, given.load(rows[r] * width + c))

    host_parallelize(take, units)


def boot_rows(t: F64P, n: Int, seed: UInt64, replicate: Int, arm_count: Int = 2) -> List[Int]:
    """THE RESAMPLE's rows of one replicate, split over the host's cores. `t`: each row's arm, 0 .. arm_count - 1."""
    var others = List[List[Int]]()
    for a in range(2, arm_count):  # small-loop(the arms past the first treatment)
        others.append(rows_where(t, n, Float64(a)))
    var controls = rows_where(t, n, 0.0)
    var treated = rows_where(t, n, 1.0)
    var arms = StepFloat64s(t)
    var n0 = Int32(len(controls))
    var n1 = Int32(len(treated))
    var key = resample_key(seed, CAUSAL_KIND_BOOTSTRAP)
    var drawn = List[Int](length=n, fill=0)
    var dp = ptri(drawn)
    var units = tasks_for(n, 32 * n)
    var chunk = host_predict_chunk(n, units)

    def draw(unit: Int) {imm chunk, imm n, imm arms, imm controls, imm treated, imm others, imm n0, imm n1, imm key,
                         imm replicate, imm dp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var row = 0
            var arm = arms.load(i)
            if arm == 1.0:
                row = treated[Int(draw_row_index(key, replicate, i, n1))]
            elif arm > 1.0:
                ref own = others[Int(arm) - 2]
                row = own[Int(draw_row_index(key, replicate, i, Int32(len(own))))]
            else:
                row = controls[Int(draw_row_index(key, replicate, i, n0))]
            dp[unsafe_offset=i] = row

    host_parallelize(draw, units)
    return drawn^
