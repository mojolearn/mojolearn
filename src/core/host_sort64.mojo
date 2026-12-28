# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host's parallel stable sort of float64 keys (lane devices-gaps-a, 2026-11-29: moved here unchanged from
survival/common.mojo `sort_ids`, lane survival-1, so the float64 multiple-testing correction, core/padjust64.mojo,
sorts through the same sort without importing the survival family).

Runs of one task each sorted by (key, index) ascending, then merge rounds whose output spans are cut by the stable
merge path (core/labels_score_keys.mojo `_merge_cut`, the same search on this key), each task writing a disjoint
span. (key, index) is a total order, so the result is one permutation whatever the task count. No module state."""
from std.builtin.sort import sort
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _WP = MutPointer[Int, MutUntrackedOrigin]


@always_inline
def _less(keys: _F64P, a: Int, b: Int) -> Bool:
    var ka = keys[unsafe_offset=a]
    var kb = keys[unsafe_offset=b]
    return ka < kb or (ka == kb and a < b)


def _merge_cut(keys: _F64P, data: _WP, left: Int, middle: Int, end: Int, diagonal: Int) -> Int:
    # Stable merge path (core/labels_score_keys.mojo `_merge_cut`, the same search on this key): a partition starts
    # where its diagonal meets the merge of the two sorted runs; each task writes a disjoint output span.
    var lo = max(0, diagonal - (end - middle))
    var hi = min(diagonal, middle - left)
    while lo < hi:
        var x = (lo + hi) // 2
        var y = diagonal - x
        if y > 0 and x < middle - left and not _less(keys, data[unsafe_offset=middle + y - 1], data[unsafe_offset=left + x]):
            lo = x + 1
        else:
            hi = x
    return lo


def host_sort_ids64(keys: _F64P, n: Int) -> List[Int]:
    """The indices 0 .. n-1 ordered by (keys[i], i) ascending. `keys` holds no NaN (the callers refuse one)."""
    var rows = List[Int](length=n, fill=0)
    if n < 1:
        return rows^
    var levels = 0
    var remaining = n
    while remaining > 1:  # small-loop(log2 n: the merge depth, a work estimate)
        levels += 1
        remaining = (remaining + 1) // 2
    var t = host_predict_task_count_work(n, n * (levels + 1))
    var units = t if t > 1 else 1
    var chunk = host_predict_chunk(n, units)
    var rp = _WP(unsafe_from_address=Int(rows.unsafe_ptr()))

    def initial(unit: Int) {imm chunk, imm n, imm rp, imm keys}:
        var lo = unit * chunk
        var hi = min(lo + chunk, n)
        if lo >= hi:
            return
        for i in range(lo, hi):  # this task's run: its own indices
            rp[unsafe_offset=i] = i
        var part = Span(unsafe_ptr=rp.unsafe_offset(lo), length=hi - lo)

        def less(a: Int, b: Int) {imm keys} -> Bool:
            return _less(keys, a, b)

        sort(part, less)

    host_parallelize(initial, units)
    var scratch = List[Int](length=n, fill=0)
    var sp = _WP(unsafe_from_address=Int(scratch.unsafe_ptr()))
    var width = chunk
    while width < n:  # small-loop(log2 of the run count: the merge rounds)
        var source = rp
        var target = sp
        var run_width = width

        def merge(unit: Int) {imm chunk, imm n, imm run_width, imm keys, imm source, imm target}:
            var lo = unit * chunk
            var hi = min(lo + chunk, n)
            while lo < hi:
                var left = (lo // (2 * run_width)) * (2 * run_width)
                var middle = min(left + run_width, n)
                var end = min(left + 2 * run_width, n)
                var stop = min(hi, end)
                var x = left + _merge_cut(keys, source, left, middle, end, lo - left)
                var y = middle + (lo - left) - (x - left)
                for position in range(lo, stop):  # this task's output span of one merge
                    if x < middle and (y >= end or not _less(keys, source[unsafe_offset=y], source[unsafe_offset=x])):
                        target[unsafe_offset=position] = source[unsafe_offset=x]
                        x += 1
                    else:
                        target[unsafe_offset=position] = source[unsafe_offset=y]
                        y += 1
                lo = stop

        host_parallelize(merge, units)
        var swap = rp
        rp = sp
        sp = swap
        width *= 2
    if Int(rp) != Int(rows.unsafe_ptr()):
        var final = _WP(unsafe_from_address=Int(rows.unsafe_ptr()))
        var src = rp

        def copy(unit: Int) {imm chunk, imm n, imm final, imm src}:
            for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's span
                final[unsafe_offset=i] = src[unsafe_offset=i]

        host_parallelize(copy, units)
    _ = len(scratch)
    return rows^
