# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The pieces every survival estimate shares (lane survival-1, 2026-11-29): the row order, the unique-time
segments, the step-function lookup and the test tails.

THE ORDER. Every risk-set sum runs over the rows sorted by time, then by the row's own index (a stable index), in
ascending order: `sort_ids` is a parallel merge sort (each task sorts its own run, then merge-path rounds split
every merge across the tasks) whose result is unique for the total order (time, index), so it does not depend on
the task count. `segments` marks the first row of each unique time (integer counts per task, one prefix over the
tasks, then every task writes its own starts): integer work only. Every float sum that follows is a fold in that
one ascending order, written once, so the host gives the same words on every machine and core count.

ARITHMETIC. Float64 on the host (the survival functions have no device implementation: `device="gpu"` is refused
by their door), products through `identical_mul64` (no fused multiply-add), logarithms and exponentials through
the portable `identical_log64` / `identical_exp64`, square roots and divisions IEEE (correctly rounded).

TAILS: the chi-square upper tail Q(dof / 2, x / 2) and the normal two-sided tail Q(1 / 2, z^2 / 2) are float64
(core/tails64.mojo since lane stats-kit-2, survival-2 wrote them as survival/tails.mojo; survival-1 reused the float32 `gammaincc` of x_prep/stats.mojo, so its
p-values carried float32 precision: bits change). The normal quantile of a confidence level is `normal_inv_cdf64`
(bindings/normal_dist_helpers_run.mojo). No Python, no module state.
"""
from std.builtin.sort import sort
from std.math import sqrt
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.host_sort64 import host_sort_ids64
from checks.numerics import identical_mul64, identical_exp64, identical_log64, identical_pow64
from core.normal_dist_helpers_run import normal_inv_cdf64

comptime F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime WP = MutPointer[Int, MutUntrackedOrigin]
comptime I32P = MutPointer[Int32, MutUntrackedOrigin]



@always_inline
def mul(a: Float64, b: Float64) -> Float64:
    return identical_mul64(a, b)


@always_inline
def logd(x: Float64) -> Float64:
    return identical_log64(x)


@always_inline
def expd(x: Float64) -> Float64:
    return identical_exp64(x)


@always_inline
def powd(x: Float64, p: Float64) -> Float64:
    """x^p for x >= 0 (0^0 = 1, 0^p = 0 for p > 0)."""
    if p == 0.0:
        return 1.0
    if x <= 0.0:
        return 0.0
    if p == 1.0:
        return x
    return identical_pow64(x, p)


@always_inline
def tasks_for(n: Int, work: Int) -> Int:
    """The task count of a row-independent split of `n` units (each unit's answer is a function of its own inputs:
    the count moves no bit)."""
    var t = host_predict_task_count_work(n, work)
    return t if t > 1 else 1


#: THE BLOCKED SCANS (lane devices-gaps-a, 2026-11-29). A running sum or product over the unique times (the
#: Kaplan-Meier at-risk counts, log sum and Greenwood sum; the log-rank at-risk scans, Z, V and the Peto and
#: Fleming-Harrington products) runs in chunks of SURV_SCAN_CHUNK times: each chunk folds its own terms ascending
#: (one task each, across the cores), one short pass over the chunk totals forms each chunk's offset in chunk order,
#: then each chunk scans from its offset. The chunk is a constant, never the core count, so the rounding is one
#: order on every machine; a table of at most one chunk folds exactly as the one ascending pass did.
comptime SURV_SCAN_CHUNK = 2048


@always_inline
def scan_chunks(n: Int) -> Int:
    """The chunks of a blocked scan over n times (at least one)."""
    return max(1, (n + SURV_SCAN_CHUNK - 1) // SURV_SCAN_CHUNK)


def sort_ids(keys: F64P, n: Int) -> List[Int]:
    """The indices 0 .. n-1 ordered by (keys[i], i) ascending. `keys` holds no NaN (the doors refuse one). The one
    parallel stable sort, core/host_sort64.mojo (lane devices-gaps-a moved its body there unchanged, so the float64
    multiple-testing correction shares it)."""
    return host_sort_ids64(keys, n)


def segments(keys: F64P, ids: List[Int]) -> List[Int]:
    """The first sorted position of every unique key, then len(ids): segment s is [starts[s], starts[s + 1])."""
    var n = len(ids)
    var starts = List[Int]()
    if n < 1:
        starts.append(0)
        return starts^
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var ip = WP(unsafe_from_address=Int(ids.unsafe_ptr()))
    var counts = List[Int](length=units, fill=0)
    var cp = WP(unsafe_from_address=Int(counts.unsafe_ptr()))

    def count(unit: Int) {imm chunk, imm n, imm ip, imm keys, imm cp}:
        var c = 0
        for j in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            if j == 0 or keys[unsafe_offset=ip[unsafe_offset=j]] != keys[unsafe_offset=ip[unsafe_offset=j - 1]]:
                c += 1
        cp[unsafe_offset=unit] = c

    host_parallelize(count, units)
    var total = 0
    for u in range(units):  # small-loop(tasks: at most the core count, an exclusive prefix)
        var c = counts[u]
        counts[u] = total
        total += c
    starts = List[Int](length=total + 1, fill=n)
    var sp = WP(unsafe_from_address=Int(starts.unsafe_ptr()))

    def place(unit: Int) {imm chunk, imm n, imm ip, imm keys, imm cp, imm sp}:
        var at = cp[unsafe_offset=unit]
        for j in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            if j == 0 or keys[unsafe_offset=ip[unsafe_offset=j]] != keys[unsafe_offset=ip[unsafe_offset=j - 1]]:
                sp[unsafe_offset=at] = j
                at += 1

    host_parallelize(place, units)
    _ = len(counts)
    _ = len(ids)
    return starts^


def last_at_or_before(times: F64P, count: Int, t: Float64) -> Int:
    """The largest index j with times[j] <= t over ascending `times`, or -1 when t is before the first."""
    var lo = 0
    var hi = count
    while lo < hi:  # small-loop(log2 count: a binary search)
        var mid = (lo + hi) // 2
        if times[mid] <= t:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


def first_at_or_below(values: F64P, count: Int, q: Float64) -> Int:
    """NumPy's `searchsorted(-values, -q, side="left")` over a non-increasing curve: the first index whose value is
    at most q (lifelines `qth_survival_time`); `count` when none is."""
    var lo = 0
    var hi = count
    while lo < hi:  # small-loop(log2 count: a binary search)
        var mid = (lo + hi) // 2
        if values[mid] > q:
            lo = mid + 1
        else:
            hi = mid
    return lo


# (lane w530-t2a, 2026-12-20: `chi2_sf` and `normal_two_sided`, this file's aliases of core/tails64.mojo `chi2_sf` /
# `normal_sf2`, are removed: their callers import the one tail body's float64 forms directly.)


def normal_quantile(p: Float64) -> Float64:
    """The standard normal quantile of p in (0, 1)."""
    return normal_inv_cdf64(p)


#: The one quiet NaN word every survival output carries (core/soft_f64.mojo SF64_NAN, `portable_log64`'s NaN).
comptime SURV_NAN_WORD = UInt64(0x7FF8000000000000)


@always_inline
def canon_nan(x: Float64) -> Float64:
    """x, or the one quiet NaN word when x is NaN. lane diverge-survival-1 (2026-12-01): the hardware's NaN of an
    invalid operation is not one word across machines (x86-64 `sqrtsd` of a negative gives 0xFFF8000000000000, arm64
    `fsqrt` 0x7FF8000000000000), so a NaN that reaches an output is written as this word on every column."""
    if x != x:
        return bitcast[DType.float64](SURV_NAN_WORD)
    return x


def sqrtd(x: Float64) -> Float64:
    """The IEEE square root; a negative or NaN x gives the one NaN word (`canon_nan`), so the word does not depend
    on the machine (a weighted Kaplan-Meier fit's Greenwood sum can be negative: kaplan_meier_fitter.py:537-540
    takes the integer part of a fractional population, so a term d / (floor(n) (floor(n) - d)) can be negative)."""
    if not (x >= 0.0):
        return bitcast[DType.float64](SURV_NAN_WORD)
    return sqrt(x)


def any_not_positive(p: F64P, n: Int) -> Bool:
    """Whether any of the n words is not > 0 (a weight refusal), one flag per task."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var flags = List[Int](length=units, fill=0)
    var fp = WP(unsafe_from_address=Int(flags.unsafe_ptr()))

    def scan(unit: Int) {imm chunk, imm n, imm p, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            if not (p[unsafe_offset=i] > 0.0):
                fp[unsafe_offset=unit] = 1
                return

    host_parallelize(scan, units)
    var found = False
    for u in range(units):  # small-loop(tasks: at most the core count)
        if flags[u] != 0:
            found = True
    return found


def any_after(a: F64P, b: F64P, n: Int) -> Bool:
    """Whether a[i] > b[i] for any i (an entry after its duration), one flag per task."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var flags = List[Int](length=units, fill=0)
    var fp = WP(unsafe_from_address=Int(flags.unsafe_ptr()))

    def scan(unit: Int) {imm chunk, imm n, imm a, imm b, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            if a[unsafe_offset=i] > b[unsafe_offset=i]:
                fp[unsafe_offset=unit] = 1
                return

    host_parallelize(scan, units)
    var found = False
    for u in range(units):  # small-loop(tasks: at most the core count)
        if flags[u] != 0:
            found = True
    return found


def any_not_binary(p: F64P, n: Int) -> Bool:
    """Whether any of the n words is neither 0 nor 1 (an event-flag refusal), one flag per task (lane survival-2)."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var flags = List[Int](length=units, fill=0)
    var fp = WP(unsafe_from_address=Int(flags.unsafe_ptr()))

    def scan(unit: Int) {imm chunk, imm n, imm p, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            if p[unsafe_offset=i] != 0.0 and p[unsafe_offset=i] != 1.0:
                fp[unsafe_offset=unit] = 1
                return

    host_parallelize(scan, units)
    var found = False
    for u in range(units):  # small-loop(tasks: at most the core count)
        if flags[u] != 0:
            found = True
    return found


def min_max(p: F64P, n: Int) -> Tuple[Float64, Float64]:
    """The smallest and largest of the n words (n >= 1), one pair per task, then over the tasks (lane survival-2)."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var lo = List[Float64](length=units, fill=p[unsafe_offset=0])
    var hi = List[Float64](length=units, fill=p[unsafe_offset=0])
    var lp = F64P(unsafe_from_address=Int(lo.unsafe_ptr()))
    var hp = F64P(unsafe_from_address=Int(hi.unsafe_ptr()))

    def scan(unit: Int) {imm chunk, imm n, imm p, imm lp, imm hp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            lp[unsafe_offset=unit] = min(lp[unsafe_offset=unit], p[unsafe_offset=i])
            hp[unsafe_offset=unit] = max(hp[unsafe_offset=unit], p[unsafe_offset=i])

    host_parallelize(scan, units)
    var a = lo[0]
    var b = hi[0]
    for u in range(units):  # small-loop(tasks: at most the core count)
        a = min(a, lo[u])
        b = max(b, hi[u])
    return (a, b)


def censored_at(t: F64P, e: F64P, n: Int, x: Float64) -> Bool:
    """Whether a subject with time x is censored (e == 0), one flag per task (lane api-gaps-tab: the censoring
    curve G of scikit-survival is 0 past its last time exactly when a censoring sits at that time)."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var flags = List[Int8](length=units, fill=Int8(0))
    var fp_ = MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=Int(flags.unsafe_ptr()))

    def scan(unit: Int) {imm chunk, imm n, imm t, imm e, imm x, imm fp_}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects
            if t[unsafe_offset=i] == x and e[unsafe_offset=i] == 0.0:
                fp_[unsafe_offset=unit] = Int8(1)
                return

    host_parallelize(scan, units)
    for u in range(units):  # small-loop(tasks: at most the core count)
        if flags[u] != 0:
            return True
    return False


def any_at_or_after(a: F64P, b: F64P, n: Int) -> Bool:
    """Whether a[i] >= b[i] for any i (a left-truncation entry not before its duration; lane survival-3), one flag
    per task."""
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var flags = List[Int](length=units, fill=0)
    var fp = WP(unsafe_from_address=Int(flags.unsafe_ptr()))

    def scan(unit: Int) {imm chunk, imm n, imm a, imm b, imm fp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's words
            if a[unsafe_offset=i] >= b[unsafe_offset=i]:
                fp[unsafe_offset=unit] = 1
                return

    host_parallelize(scan, units)
    var found = False
    for u in range(units):  # small-loop(tasks: at most the core count)
        if flags[u] != 0:
            found = True
    return found
