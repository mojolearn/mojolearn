# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The random survival forest's time grid and class codes (lane nf-portfolio-rsf, 2026-12-01): operation 1 of
"mojolearn.survx_rsf.v2", the same function on both columns (survx/rsf_native.mojo and survx/rsf_host_native.mojo
both call `rsf_grid`). It is label encoding, the survival counterpart of a classifier's `classes_`: the distinct
event times and each subject's code (survx/rsf_body.mojo "THE ENCODING"). No arithmetic on the data beyond
comparisons; the sort is the tree's one parallel stable host sort (core/host_sort64.mojo). Host only: no GPU import.

THE PINNED DECISIONS:
  G1 the grid: the event times (event != 0) sorted by (time, index) ascending, then deduplicated by exact float
     equality (a -0.0 and a +0.0 are one time).
  G2 a subject's slot: the number of grid times <= its time (a binary search over the ascending grid); its code
     2 * slot + (1 if event != 0 else 0).
"""
from core.host_sort64 import host_sort_ids64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from ensemble.missing_side import MISSING_SIDE_LEFT, MISSING_SIDE_RIGHT, missing_word, missing_word_bound
from survx.rsf_words import MW_D, MW_NODES

comptime _GF32 = MutPointer[Float32, MutUntrackedOrigin]
comptime _GI32 = MutPointer[Int32, MutUntrackedOrigin]
comptime _GF64 = MutPointer[Float64, MutUntrackedOrigin]


def rsf_mark(a: List[Int], p: List[Int]) raises:
    """Operation 7, both columns: the MISSING model's column words (ensemble/missing_side.mojo, THE PREDICTION'S COLUMN
    WORD) of a fitted forest, 4 * column + side at a split node and a leaf's word as it is. a: colid, left, sides (one
    byte a node, 1: left), marked_out (int32, a node). One pass over the model's nodes, once a fitted state, at the
    first rows that hold a NaN."""
    _ = missing_word_bound(p[MW_D])  # refused in words where a word would pass Int32
    var colid = _GI32(unsafe_from_address=a[0])
    var left = _GI32(unsafe_from_address=a[1])
    var sides = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=a[2])
    var marked = _GI32(unsafe_from_address=a[3])
    for k in range(p[MW_NODES]):  # driver-loop: over the model's nodes
        var word = colid[unsafe_offset=k]
        if left[unsafe_offset=k] >= Int32(0):
            word = missing_word(word, Int32(MISSING_SIDE_LEFT) if sides[unsafe_offset=k] != UInt8(0)
                                else Int32(MISSING_SIDE_RIGHT))
        marked[unsafe_offset=k] = word


def _slot_of(grid: _GF32, count: Int, t: Float32) -> Int:
    """G2: the number of grid times <= t."""
    var lo = 0
    var hi = count
    while lo < hi:  # small-loop(log2 count: a binary search)
        var mid = (lo + hi) // 2
        if grid[unsafe_offset=mid] <= t:
            lo = mid + 1
        else:
            hi = mid
    return lo


def rsf_grid(time_addr: Int, event_addr: Int, n: Int, times_out: Int, codes_out: Int) -> Int:
    """Writes the T distinct event times to times_out (at most n words) and the n codes to codes_out; returns T."""
    var tm = _GF32(unsafe_from_address=time_addr)
    var ev = _GF32(unsafe_from_address=event_addr)
    var keys = List[Float64]()
    for i in range(n):  # native data loop (the event subjects' times, as float64 keys: exact)
        if ev[unsafe_offset=i] != Float32(0):
            keys.append(Float64(tm[unsafe_offset=i]))
    var m = len(keys)
    var ids = host_sort_ids64(_GF64(unsafe_from_address=Int(keys.unsafe_ptr())), m)
    var grid = _GF32(unsafe_from_address=times_out)
    var t_count = 0
    for j in range(m):  # native data loop (the sorted event times, deduplicated: G1)
        var v = Float32(keys[ids[j]])
        if t_count == 0 or grid[unsafe_offset=t_count - 1] != v:
            grid[unsafe_offset=t_count] = v
            t_count += 1
    var codes = _GI32(unsafe_from_address=codes_out)
    var units = host_predict_task_count_work(n, n * 16)
    var chunk = host_predict_chunk(n, units)

    def code(unit: Int) {imm chunk, imm n, imm tm, imm ev, imm grid, imm t_count, imm codes}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's subjects (G2)
            var e = 1 if ev[unsafe_offset=i] != Float32(0) else 0
            codes[unsafe_offset=i] = Int32(2 * _slot_of(grid, t_count, tm[unsafe_offset=i]) + e)

    host_parallelize(code, units)
    _ = len(keys)
    return t_count
