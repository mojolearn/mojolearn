# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The cross-fitting folds and the shuffled orders of the causal family (lane nf-causal, 2026-12-01).

THE STREAM. No new generator: the keys are the tree's counter-based stream, core/resample_index_map.mojo
`draw_permutation_key(resample_key(seed, kind), 0, i)` (RAFT's Philox at position (0, i) of the derived key), so
row i's key is a pure function of (seed, kind, i): not of the thread count, the launch order or any earlier draw.
The family's kind bytes are below (the resample module's are 1 to 7).

THE ORDER (pinned). Rows are ordered by (key >> 12 as a float64, row) ascending: the top 52 bits of the key, exact in
a float64, then the row index breaking every tie (core/host_sort64.mojo, the parallel stable sort; the order is one
permutation whatever the task count).

THE FOLDS (pinned). Stratified by treatment, as econml's DRLearner stratifies on a discrete treatment: the j-th row
of an arm in THE ORDER (j counted from 0 within the arm) is in fold j mod k. Each fold then holds floor or ceil of
(arm size / k) rows of each arm.

No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.host_sort64 import host_sort_ids64
from core.resample_index_map import resample_key, draw_permutation_key
from causal.common import F64P, WP, tasks_for, ptr64, ptri, fixed_prefix

#: The causal family's kind bytes of `resample_key` (the resample module's kinds are 1 to 7).
comptime CAUSAL_KIND_CROSSFIT: UInt64 = 0xCF01
comptime CAUSAL_KIND_MATCH_ORDER: UInt64 = 0xCF02


def stream_order(seed: UInt64, kind: UInt64, n: Int) -> List[Int]:
    """THE ORDER (module docstring) of rows 0 .. n-1 under (seed, kind)."""
    var key = resample_key(seed, kind)
    var keys = List[Float64](length=n, fill=0.0)
    var kp = ptr64(keys)
    var units = tasks_for(n, 16 * n)
    var chunk = host_predict_chunk(n, units)

    def draw(unit: Int) {imm chunk, imm n, imm key, imm kp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows: one Philox position each
            kp[unsafe_offset=i] = Float64(Int(draw_permutation_key(key, 0, i) >> UInt64(12)))

    host_parallelize(draw, units)
    var order = host_sort_ids64(kp, n)
    _ = len(keys)
    return order^


def crossfit_folds(t: F64P, n: Int, k: Int, seed: UInt64) -> List[Int]:
    """THE FOLDS (module docstring): fold[i] in [0, k) of each of the n rows."""
    var order = stream_order(seed, CAUSAL_KIND_CROSSFIT, n)
    var op = ptri(order)
    var treated = List[Float64](length=n, fill=0.0)
    var tp = ptr64(treated)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def mark(unit: Int) {imm chunk, imm n, imm op, imm t, imm tp}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            tp[unsafe_offset=r] = t[unsafe_offset=op[unsafe_offset=r]]

    host_parallelize(mark, units)
    var before = List[Float64](length=n, fill=0.0)
    fixed_prefix(tp, n, ptr64(before))  # treated rows at or before each position: exact integers
    var bp = ptr64(before)
    var folds = List[Int](length=n, fill=0)
    var fp = ptri(folds)

    def assign(unit: Int) {imm chunk, imm n, imm op, imm tp, imm bp, imm fp, imm k}:
        for r in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's sorted positions
            var seen1 = Int(bp[unsafe_offset=r])
            var j = seen1 - 1 if tp[unsafe_offset=r] == 1.0 else (r + 1 - seen1) - 1
            fp[unsafe_offset=op[unsafe_offset=r]] = j % k

    host_parallelize(assign, units)
    _ = len(order)
    _ = len(treated)
    _ = len(before)
    return folds^


def rows_matching(folds: List[Int], t: F64P, n: Int, fold: Int, inside: Bool, arm: Int) -> List[Int]:
    """The rows (ascending) whose fold is `fold` (inside) or is not (not inside), of treatment `arm` (-1: either):
    a count per task, the offsets in task order, then each task writes its own rows."""
    var fp = ptri(folds)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)
    var counts = List[Int](length=units, fill=0)
    var cp = ptri(counts)
    var want = Float64(arm)

    def count(unit: Int) {imm chunk, imm n, imm fp, imm t, imm fold, imm inside, imm arm, imm want, imm cp}:
        var c = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if (fp[unsafe_offset=i] == fold) == inside and (arm < 0 or t[unsafe_offset=i] == want):
                c += 1
        cp[unsafe_offset=unit] = c

    host_parallelize(count, units)
    var starts = List[Int](length=units, fill=0)
    var total = 0
    for u in range(units):  # small-loop(one offset per task)
        starts[u] = total
        total += counts[u]
    var rows = List[Int](length=total, fill=0)
    var rp = ptri(rows)
    var sp = ptri(starts)

    def write(unit: Int) {imm chunk, imm n, imm fp, imm t, imm fold, imm inside, imm arm, imm want, imm sp, imm rp}:
        var at = sp[unsafe_offset=unit]
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            if (fp[unsafe_offset=i] == fold) == inside and (arm < 0 or t[unsafe_offset=i] == want):
                rp[unsafe_offset=at] = i
                at += 1

    host_parallelize(write, units)
    _ = len(counts)
    _ = len(starts)
    return rows^
