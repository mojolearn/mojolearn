# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The conformal metrics MAPIE users read (lane nf-conformal, 2026-12-01): coverage and mean width of intervals and
of prediction sets, one value per confidence level.

Coverage and set size are integer counts (per task, then added: exact), divided once by n (IEEE). The mean width of
intervals is `fixed_sum` (conformal/common.mojo: fixed chunks, then the chunk totals, ascending) of the widths
hi - lo, divided once by n. Rows run across the cores; no count or order depends on the task count.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from conformal.common import F64P, U8P, WP, tasks_for, fixed_sum


@always_inline
def covered_body(y: Float64, lo: Float64, hi: Float64) -> Bool:
    """y is inside the closed interval [lo, hi]."""
    return lo <= y and y <= hi


def _counts_total(counts: List[Int], units: Int, level: Int, n_levels: Int) -> Int:
    var total = 0
    for u in range(units):  # small-loop(tasks: at most the core count)
        total += counts[u * n_levels + level]
    return total


def regression_coverage(y: F64P, n: Int, intervals: F64P, n_levels: Int) -> List[Float64]:
    """The share of rows whose y lies in its interval, per level. intervals[(i, side, l)], shape (n, 2, L)."""
    var units = tasks_for(n, n * n_levels)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=units * n_levels, fill=0)
    var cp = WP(unsafe_from_address=Int(counts.unsafe_ptr()))

    def body(unit: Int) {imm chunk, imm n, imm y, imm intervals, imm n_levels, imm cp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            for l in range(n_levels):  # small-loop(confidence levels)
                if covered_body(y[i], intervals[(2 * i) * n_levels + l], intervals[(2 * i + 1) * n_levels + l]):
                    cp[unit * n_levels + l] += 1

    host_parallelize(body, units)
    var out = List[Float64](length=n_levels, fill=0.0)
    for l in range(n_levels):  # small-loop(confidence levels)
        out[l] = Float64(_counts_total(counts, units, l, n_levels)) / Float64(n)
    return out^


def regression_width(intervals: F64P, n: Int, n_levels: Int) -> List[Float64]:
    """The mean of hi - lo over the rows, per level."""
    var widths = List[Float64](length=n * n_levels, fill=0.0)
    var wp = F64P(unsafe_from_address=Int(widths.unsafe_ptr()))
    var units = tasks_for(n, n * n_levels)
    var chunk = host_predict_chunk(n, units)

    def body(unit: Int) {imm chunk, imm n, imm intervals, imm n_levels, imm wp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            for l in range(n_levels):  # small-loop(confidence levels)
                wp[l * n + i] = intervals[(2 * i + 1) * n_levels + l] - intervals[(2 * i) * n_levels + l]

    host_parallelize(body, units)
    var out = List[Float64](length=n_levels, fill=0.0)
    for l in range(n_levels):  # small-loop(confidence levels)
        out[l] = fixed_sum(wp + l * n, n) / Float64(n)
    _ = len(widths)
    return out^


def class_coverage(y: F64P, n: Int, sets: U8P, k_classes: Int, n_levels: Int) -> List[Float64]:
    """The share of rows whose true class is in its set, per level. sets[(i, k, l)], shape (n, K, L)."""
    var units = tasks_for(n, n * n_levels)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=units * n_levels, fill=0)
    var cp = WP(unsafe_from_address=Int(counts.unsafe_ptr()))

    def body(unit: Int) {imm chunk, imm n, imm y, imm sets, imm k_classes, imm n_levels, imm cp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            var at = (i * k_classes + Int(y[i])) * n_levels
            for l in range(n_levels):  # small-loop(confidence levels)
                if sets[at + l] != 0:
                    cp[unit * n_levels + l] += 1

    host_parallelize(body, units)
    var out = List[Float64](length=n_levels, fill=0.0)
    for l in range(n_levels):  # small-loop(confidence levels)
        out[l] = Float64(_counts_total(counts, units, l, n_levels)) / Float64(n)
    return out^


def class_width(sets: U8P, n: Int, k_classes: Int, n_levels: Int) -> List[Float64]:
    """The mean set size, per level."""
    var units = tasks_for(n, n * k_classes * n_levels)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=units * n_levels, fill=0)
    var cp = WP(unsafe_from_address=Int(counts.unsafe_ptr()))

    def body(unit: Int) {imm chunk, imm n, imm sets, imm k_classes, imm n_levels, imm cp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            for k in range(k_classes):  # small-loop(classes of one row)
                for l in range(n_levels):  # small-loop(confidence levels)
                    if sets[(i * k_classes + k) * n_levels + l] != 0:
                        cp[unit * n_levels + l] += 1

    host_parallelize(body, units)
    var out = List[Float64](length=n_levels, fill=0.0)
    for l in range(n_levels):  # small-loop(confidence levels)
        out[l] = Float64(_counts_total(counts, units, l, n_levels)) / Float64(n)
    return out^
