# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SUMS OF THE DEFAULT REGRESSION METRICS (r2_score, mean_squared_error, mean_absolute_error,
root_mean_squared_error: one output, no option), of kl_divergence and of silhouette_score's mean: one row's term and one
tree of additions, for the host here and for the kernels of metrics/impl/regression_errors.mojo and
metrics/impl/stats/detail/kl_divergence.mojo.

A TERM is a Float32 (the residual, then its square or size, each rounded once, as x_metrics/regression.mojo's terms are),
widened exactly; with weights, times the row's weight, an exact product. THE SUM IS BINARY64, as scikit-learn's: the
accumulation loses nothing that grows with the number of rows, where a Float32 sum of ones stops at 16,777,216.

THE TREE: chunks of SLAB_W consecutive rows (0.0 past the last), each folded by halving (slot t takes slot t + step, step 128
.. 1), then the chunks' totals by the same tree, level by level, until one is left. A function of the number of rows alone:
no thread count, block, grid or vendor reaches an addition.

No accelerator import: the CPU column compiles this module. In the shared floor: a host leaf of the metrics reads it."""
from std.sys.compile import is_defined
from checks.numerics import ftz, identical_mul
from core.d64_words import D64, D64_NAN, dfrom_f32, dmul, dsqrt64, dsub, dv
from core.host_parallel import host_parallelize
from core.host_predict_threads import HOST_MIN_TASK_WORK, host_predict_chunk, host_predict_task_count_work

#: NUMERIC: the slab's width; another width is another tree.
comptime SLAB_W = 256

#: What a row adds: its value a, (a - b)^2, or |a - b|.
comptime SUM_VALUES = 0
comptime SUM_SQUARED = 1
comptime SUM_ABSOLUTE = 2

#: The old arm of kl_divergence's sum and of silhouette_score's mean, a Float32 sum over the pinned slab tree
#: (metrics/checks/pinned_sum.mojo), kept behind this define on both columns until its A/B on NVIDIA
#: (docs/apple-fast/EXPERIMENTS.md `MOJOLEARN_METRIC_SUMS_FLOAT32`); the default sums in binary64 here.
comptime METRIC_SUMS_FLOAT32 = is_defined["MOJOLEARN_METRIC_SUMS_FLOAT32"]()

comptime HostF32 = MutPointer[Float32, MutUntrackedOrigin]
comptime HostF64 = MutPointer[Float64, MutUntrackedOrigin]

#: The host image's negative control (every prediction read as itself + 1 + |target|, the first weight dropped). Only the
#: host build ever defines it.
comptime REGRESSION_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()
#: The operations of one row, for the split over the cores; below twice a task's least work no split is asked.
comptime _ROW_WORK = 8
comptime _SPLIT_ROWS = 2 * HOST_MIN_TASK_WORK // _ROW_WORK


@always_inline
def regression_term[KIND: Int](a: Float32, b: Float32) -> D64:
    """One row's term (module note), every operand flushed. ONE BODY of the host loop and the kernels."""
    comptime if KIND == SUM_VALUES:
        return dfrom_f32(ftz(a))
    else:
        var d = ftz(ftz(a) - ftz(b))
        comptime if KIND == SUM_ABSOLUTE:
            return dfrom_f32(abs(d))
        else:
            return dfrom_f32(ftz(identical_mul(d, d)))


@always_inline
def regression_weighed(term: D64, w: Float32) -> D64:
    """The term times its row's weight: the exact product of two Float32 values."""
    return dmul(term, dfrom_f32(ftz(w)))


def regression_mean(total: Float64, over: Float64, root: Bool) -> Float64:
    """A metric's mean from its sum, or that mean's square root. Host arithmetic on every column."""
    var value = total / over
    return dsqrt64(value) if root else value


def sum_one_nan(total: Float64) -> Float64:
    """A sum as it leaves: a NaN (only from terms outside a metric's contract) with one payload on every column."""
    return total if total == total else dv(D64_NAN)


def regression_centre(total: Float64, over: Float64) -> Float32:
    """The targets' mean as the second pass reads it: the Float32 nearest it."""
    return ftz(Float32(total / over))


def r2_ratio(errors: Float64, spread: Float64) -> Float64:
    """1 - errors / spread; a target without spread scores 1 where it is met and 0 where not (scikit-learn's
    force_finite=True). A NaN (both sums infinite) leaves with one payload."""
    if spread == 0.0:
        return 1.0 if errors == 0.0 else 0.0
    var value = 1.0 - errors / spread
    return value if value == value else dv(D64_NAN)


@always_inline
def score_squared(a: Float32, less: D64) -> D64:
    """(a - less)^2 in binary64, each operation rounded once: one row's term of a regressor's own `score`, whose residuals and
    spread are not rounded to Float32 (metricsfn/member_score.mojo). ONE BODY of the host loop and the kernel."""
    var d = dsub(dfrom_f32(ftz(a)), less)
    return dmul(d, d)


@always_inline
def score_quotient(residual: Float64, spread: Float64) -> Float64:
    """R^2 of one column of a regressor's own `score`; a target with no variance scores 1 where it is met, else 0."""
    if spread != 0.0:
        return 1.0 - residual / spread
    return 1.0 if residual == 0.0 else 0.0


def score_weight_check(total: Float64) raises:
    """The refusal of a regressor's own `score` for weights whose sum is `total`."""
    if total - total != 0.0:
        raise Error("ValueError: weighted r2_score: the weights must be finite")
    if not total > 0.0:
        raise Error("ValueError: weighted r2_score: the weights must have positive total")


@always_inline
def halved(mut slab: List[Float64]) -> Float64:
    """The chunk's total (module note, THE TREE): `slab` holds its SLAB_W terms and is written over."""
    var step = SLAB_W // 2
    while step > 0:
        for t in range(step):
            slab[t] = slab[t] + slab[t + step]
        step //= 2
    return slab[0]


def host_fold_total(partials: HostF64, chunks: Int) -> Float64:
    """The levels above the chunks (module note, THE TREE): the one total of the `chunks` chunks' totals at `partials`, which
    are written over."""
    var slab = List[Float64](length=SLAB_W, fill=0.0)
    var m = chunks
    while True:  # small-loop(the levels: log256 of the chunks)
        var fewer = (m + SLAB_W - 1) // SLAB_W
        for c in range(fewer):
            for t in range(SLAB_W):
                var i = c * SLAB_W + t
                slab[t] = partials[unsafe_offset=i] if i < m else 0.0
            partials[unsafe_offset=c] = halved(slab)  # (its own chunk's words are read, and the later chunks' lie past it)
        m = fewer
        if m == 1:
            break
    return partials[unsafe_offset=0]


def host_regression_sum[KIND: Int, CENTRED: Bool, WEIGHTED: Bool](
    a: HostF32, b: HostF32, centre: Float32, w: HostF32, n: Int,
) raises -> Float64:
    """The sum of n rows' terms of `a` against `b` (CENTRED: against `centre`), WEIGHTED by `w`; an operand the kind does not
    read is not touched. n is at least 1. The chunks' trees run across the host's cores, the levels above them on one."""
    var chunks = (n + SLAB_W - 1) // SLAB_W
    var partials = List[Float64](length=chunks, fill=0.0)
    var at = partials.unsafe_ptr()
    var tasks = host_predict_task_count_work(chunks, _ROW_WORK * n) if n >= _SPLIT_ROWS else 1
    var per = host_predict_chunk(chunks, tasks)

    def trees(task: Int) {imm a, imm b, imm centre, imm w, imm n, imm chunks, imm per, imm at}:
        var slab = List[Float64](length=SLAB_W, fill=0.0)
        for c in range(task * per, min((task + 1) * per, chunks)):
            for t in range(SLAB_W):
                var i = c * SLAB_W + t
                if i >= n:
                    slab[t] = 0.0
                    continue
                var other = centre
                comptime if KIND != SUM_VALUES and not CENTRED:
                    other = b[unsafe_offset=i]
                    comptime if REGRESSION_HOST_SABOTAGE:
                        other = ftz(ftz(other + Float32(1.0)) + abs(a[unsafe_offset=i]))
                var term = regression_term[KIND](a[unsafe_offset=i], other)
                comptime if WEIGHTED:
                    var weight = w[unsafe_offset=i]
                    comptime if REGRESSION_HOST_SABOTAGE:
                        if i == 0 and n > 1:
                            weight = Float32(0.0)
                    term = regression_weighed(term, weight)
                slab[t] = dv(term)
            at[unsafe_offset=c] = halved(slab)

    if tasks == 1:
        trees(0)
    else:
        host_parallelize(trees, tasks)
    var total = host_fold_total(HostF64(unsafe_from_address=Int(partials.unsafe_ptr())), chunks)
    _ = len(partials)  # read through its address by the fold
    return total


def _refuse_rows(name: String, n: Int) raises:
    if n <= 0 or n > 2147483647:
        raise Error("ValueError: " + name + ": n must be in [1, 2^31 - 1], got " + String(n))


def host_regression_error(y: HostF32, prediction: HostF32, n: Int, absolute: Bool, root: Bool) raises -> Float64:
    """mean_squared_error, mean_absolute_error (`absolute`) or root_mean_squared_error (`root`) of n Float32 rows."""
    if n <= 0 or n > 2147483647:
        raise Error("ValueError: regression_error: invalid input length")
    var total: Float64
    if absolute:
        total = host_regression_sum[SUM_ABSOLUTE, False, False](y, prediction, Float32(0.0), y, n)
    else:
        total = host_regression_sum[SUM_SQUARED, False, False](y, prediction, Float32(0.0), y, n)
    return regression_mean(total, Float64(n), root)


def host_r2_score(y: HostF32, prediction: HostF32, n: Int) raises -> Float64:
    """r2_score of n Float32 rows."""
    _refuse_rows("r2_score", n)
    var none = Float32(0.0)
    var centre = regression_centre(host_regression_sum[SUM_VALUES, False, False](y, y, none, y, n), Float64(n))
    return r2_ratio(host_regression_sum[SUM_SQUARED, False, False](y, prediction, none, y, n),
                    host_regression_sum[SUM_SQUARED, True, False](y, y, centre, y, n))


def host_weighted_r2(y: HostF32, prediction: HostF32, w: HostF32, n: Int) raises -> Float64:
    """r2_score with sample_weight."""
    _refuse_rows("weighted r2_score", n)
    var none = Float32(0.0)
    var over = host_regression_sum[SUM_VALUES, False, False](w, w, none, w, n)
    if not over > 0.0:
        raise Error("ValueError: weighted r2_score: the weights must have positive total")
    var centre = regression_centre(host_regression_sum[SUM_VALUES, False, True](y, y, none, w, n), over)
    return r2_ratio(host_regression_sum[SUM_SQUARED, False, True](y, prediction, none, w, n),
                    host_regression_sum[SUM_SQUARED, True, True](y, y, centre, w, n))
