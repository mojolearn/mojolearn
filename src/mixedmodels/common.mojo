# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What every model of the mixed-models family shares (lane nf-mixed, 2026-12-01): the group layout, the fixed
fold over groups, the pinned arithmetic, the mean and variance bodies of the three families and the small dense
linear algebra.

ARITHMETIC (GPU-gap round, lane cov-nf-b, 2026-12-01). Every fit and read is now a body over float64 WORDS
(core/d64_words.mojo: the native IEEE double on the host, the soft double in a kernel, the same bits) in
mixedmodels/gee_words.mojo, lmm_words.mojo, glmm_words.mojo and reads_words.mojo, run by the host column
(gee.mojo, lmm.mojo, glmm.mojo, reads.mojo) and by the device column (the *_device.mojo files). What stays here is
the group layout (admission: an integer stable placement of the admitted group codes, once per fit), the host
gather, the task split, and the float64 helpers of the doors' PACK (`mul`, `logd`, `sqrtd`, `mm_canon_nan`, the
normal tails). A NaN that reaches an output is the one quiet NaN word.

THE ORDER (the hazards table's rows of this family).
  * Rows: a group's rows are taken in the order (group code, time, input row) when a time is given, else (group
    code, input row): `mm_layout` is a stable placement over the codes in that order, integer work only.
  * Inside a group every sum runs over the group's rows in that order, and over coefficients in ascending index.
  * Across groups: groups are cut into leaves of MM_LEAF_GROUPS consecutive groups (a constant, never the core
    count); each leaf folds its groups in ascending order into its own partial (one task owns whole leaves), then
    the leaf partials are folded by the fixed pairwise tree `mm_tree_fold` (stride 1, 2, 4, ...). The words do not
    depend on the core count or on which task ran a leaf.
  * Sums over rows that do not go through groups (the Poisson log-factorial constant) use leaves of MM_ROW_CHUNK
    rows and the same tree.

No Python, no module state.
"""
from std.math import sqrt
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.host_sort64 import host_sort_ids64
from checks.numerics import identical_mul64, identical_log64
from core.tails64 import normal_sf2
from core.normal_dist_helpers_run import normal_inv_cdf64

comptime F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime IP = MutPointer[Int, MutUntrackedOrigin]
comptime I32P = MutPointer[Int32, MutUntrackedOrigin]

#: the distribution families (canonical links only: identity, logit, log)
comptime MM_FAMILY_GAUSSIAN = 0
comptime MM_FAMILY_BINOMIAL = 1
comptime MM_FAMILY_POISSON = 2

#: groups per fold leaf, and rows per leaf of a row sum: constants, so the rounding is one order on every machine
comptime MM_LEAF_GROUPS = 32
comptime MM_ROW_CHUNK = 4096

#: PINNED: the binomial linear predictor is clamped to [-MM_ETA_CAP, MM_ETA_CAP] before the inverse logit (the
#: variance mu (1 - mu) stays a positive word, about 9e-14 at the cap), and the Poisson one to at most
#: MM_POISSON_ETA_CAP before exp (the mean stays finite). A clamped row is a pinned decision made on its own word.
comptime MM_ETA_CAP = 30.0
comptime MM_POISSON_ETA_CAP = 700.0

comptime MM_LOG_2PI = 1.8378770664093454836
comptime MM_TWO_PI = 6.283185307179586477
comptime MM_NAN_WORD = UInt64(0x7FF8000000000000)
comptime MM_INF_WORD = UInt64(0x7FF0000000000000)


@always_inline
def mul(a: Float64, b: Float64) -> Float64:
    return identical_mul64(a, b)


@always_inline
def logd(x: Float64) -> Float64:
    return identical_log64(x)


@always_inline
def mm_nan() -> Float64:
    return bitcast[DType.float64](MM_NAN_WORD)


@always_inline
def mm_inf() -> Float64:
    return bitcast[DType.float64](MM_INF_WORD)


@always_inline
def mm_canon_nan(x: Float64) -> Float64:
    """x, or the one quiet NaN word when x is NaN (the hardware's NaN of an invalid operation differs by machine)."""
    if x != x:
        return mm_nan()
    return x


@always_inline
def sqrtd(x: Float64) -> Float64:
    """The IEEE square root; a negative or NaN x gives the one NaN word."""
    if not (x >= 0.0):
        return mm_nan()
    return sqrt(x)


@always_inline
def mm_tasks(units: Int, work: Int) -> Int:
    """The task count of a split of `units` independent units (each unit's words are its own: the count moves no
    bit)."""
    var t = host_predict_task_count_work(units, work)
    return t if t > 1 else 1


@always_inline
def mm_ptr(values: List[Float64]) -> F64P:
    return F64P(unsafe_from_address=Int(values.unsafe_ptr()))


@always_inline
def mm_iptr(values: List[Int]) -> IP:
    return IP(unsafe_from_address=Int(values.unsafe_ptr()))


# ---------------------------------------------------------------- the group layout


struct MmLayout(Movable):
    """The rows in group order: `order[k]` is the input row at sorted position k; group g holds the positions
    [starts[g], starts[g + 1]); `max_size` is the largest group."""
    var n: Int
    var groups: Int
    var order: List[Int]
    var starts: List[Int]
    var max_size: Int

    def __init__(out self):
        self.n = 0
        self.groups = 0
        self.order = List[Int]()
        self.starts = List[Int]()
        self.max_size = 0


def mm_layout(codes: I32P, n: Int, groups: Int, time: F64P, has_time: Bool) -> MmLayout:
    """The stable placement of the n rows by their group code (0 .. groups - 1, the door's label codes), visiting the
    rows in (time, input row) order when `has_time` (core/host_sort64.mojo, the one parallel stable sort), else in
    input order. SERIAL BY NATURE: a stable placement writes each row after every earlier row of its group; it is
    one integer increment and one store per row, once per fit."""
    var out = MmLayout()
    out.n = n
    out.groups = groups
    var visit = List[Int]()
    if has_time:
        visit = host_sort_ids64(time, n)
    var counts = List[Int](length=groups + 1, fill=0)
    for k in range(n):  # serial by nature (the stable placement's counts, integer only)
        var row = visit[k] if has_time else k
        counts[Int(codes[unsafe_offset=row]) + 1] += 1
    var largest = 0
    for g in range(groups):  # small-loop(groups: an inclusive prefix, integer only)
        if counts[g + 1] > largest:
            largest = counts[g + 1]
        counts[g + 1] += counts[g]
    out.starts = counts.copy()
    var cursor = counts^
    out.order = List[Int](length=n, fill=0)
    for k in range(n):  # serial by nature (the stable placement)
        var row = visit[k] if has_time else k
        var g = Int(codes[unsafe_offset=row])
        out.order[cursor[g]] = row
        cursor[g] += 1
    out.max_size = largest
    _ = len(visit)
    return out^


def mm_gather(src: F64P, cols: Int, order: List[Int]) -> List[Float64]:
    """The rows of the row-major n x cols block `src` in the layout's order (row-independent: across the cores)."""
    var n = len(order)
    var dst = List[Float64](length=n * cols if n * cols > 0 else 1, fill=0.0)
    var dp = mm_ptr(dst)
    var op = mm_iptr(order)
    var units = mm_tasks(n, n * cols)
    var chunk = host_predict_chunk(n, units)

    def task(unit: Int) {imm chunk, imm n, imm cols, imm src, imm dp, imm op}:
        for k in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            var r = op[unsafe_offset=k]
            for c in range(cols):  # small-loop(columns)
                dp[unsafe_offset=k * cols + c] = src[unsafe_offset=r * cols + c]

    host_parallelize(task, units)
    _ = len(order)
    return dst^


@always_inline
def mm_leaf_count(groups: Int) -> Int:
    """The fold leaves of `groups` groups (at least one)."""
    return max(1, (groups + MM_LEAF_GROUPS - 1) // MM_LEAF_GROUPS)


# ---------------------------------------------------------------- the relative covariance factor


@always_inline
def mm_theta_count(q: Int) -> Int:
    """Free words of a q x q lower-triangular factor (row-wise: (0,0), (1,0), (1,1), (2,0), ...)."""
    return (q * (q + 1)) // 2


def mm_theta_identity(q: Int) -> List[Float64]:
    """The words of L = I (the start of every optimizer run of this family)."""
    var out = List[Float64](length=mm_theta_count(q), fill=0.0)
    var t = 0
    for i in range(q):  # small-loop
        for j in range(i + 1):  # small-loop
            if j == i:
                out[t] = 1.0
            t += 1
    return out^


# ---------------------------------------------------------------- the normal tails


def mm_two_sided(z: Float64) -> Float64:
    """P(|N(0, 1)| > |z|), float64 (core/tails64.mojo)."""
    if z != z:
        return mm_nan()
    return normal_sf2(z)


def mm_normal_quantile(p: Float64) -> Float64:
    """The standard normal quantile of p in (0, 1)."""
    return normal_inv_cdf64(p)


# ---------------------------------------------------------------- admission scans (row-independent, across the cores)


def mm_endog_bad(y: F64P, n: Int, family: Int, binary: Bool) -> Bool:
    """Whether a response word is outside its family: binomial in [0, 1] (exactly 0 or 1 when `binary`), Poisson a
    non-negative integer when `binary` (the mixed GLM's likelihood) else non-negative; one flag per task."""
    if family != MM_FAMILY_BINOMIAL and family != MM_FAMILY_POISSON:
        return False
    var units = mm_tasks(n, n)
    var chunk = host_predict_chunk(n, units)
    var flags = List[Int](length=units, fill=0)
    var fp = mm_iptr(flags)

    def scan(unit: Int) {imm chunk, imm n, imm y, imm family, imm binary, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var v = y[unsafe_offset=i]
            var bad = False
            if family == MM_FAMILY_BINOMIAL:
                bad = (v != 0.0 and v != 1.0) if binary else not (v >= 0.0 and v <= 1.0)
            else:
                bad = not (v >= 0.0) or (binary and Float64(Int(v)) != v)
            if bad:
                fp[unsafe_offset=unit] = 1
                return

    host_parallelize(scan, units)
    var found = False
    for u in range(units):  # small-loop(tasks: at most the core count)
        if flags[u] != 0:
            found = True
    return found


