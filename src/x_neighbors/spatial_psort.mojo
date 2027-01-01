# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The replicates' permutation sort across the threads (lane devices-gaps-a, 2026-11-29).

Before, spatial_autocorr's and nhood_enrichment's permutation stages (SA_PSORT, NH_PSORT) gave each replicate of a
batch ONE thread, which heap-sorted the replicate's n (key, cell) pairs: with the usual few hundred replicates and
n in the tens of thousands, a few hundred GPU threads each walked n log n dependent loads. Here every pair of the
batch is a thread: runs of PS_RUN pairs are insertion-sorted, then merge passes double the runs, each pair landing at
its run index plus the count of the partner run's pairs below it (a binary search), all within the pair's own
replicate segment (the replicate is the segment, so it never has to enter the key); a last copy returns the pairs to
the first slots when the pass count is odd. The order is the same total order the heap sort used ((library,) key,
cell ascending; the cell breaks every tie, so the pairs are unique and each lands on its own place), so the sorted
permutation is the heap sort's word for word on every column: no bit moves.

The stages are their own range after every older spatial stage (PS_BASE = spatial_nhood's CG_END, asserted in
x_neighbors/spatial_stats.mojo); the executors test them after every older chain.
"""
from std.memory import bitcast
from x_neighbors.items import IP
from x_neighbors.graph_par import GA, GExec, LP
from x_neighbors.spatial_par import _i, _l
from core.resample_index_map import permutation_key_lt

#: the first id after spatial_nhood's CG_END (x_neighbors/spatial_stats.mojo asserts it)
comptime PS_BASE = 122
comptime PS_RUN_ST = PS_BASE + 0
comptime PS_MERGE = PS_BASE + 1
comptime PS_COPY = PS_BASE + 2
comptime PS_END = PS_BASE + 3
#: pairs per first-pass run (an insertion sort: graph_par.mojo's GP_SORT_RUN)
comptime PS_RUN = 16
#: from this many replicates in a batch, one thread per replicate already fills the device and its heap sort stays
#: (the same order, so the same words): a thread-occupancy size, never a dataset's
comptime PS_FILL_REPLICATES = 4096


def ps_replicates_across(batch: Int, replicates: Int) -> Int:
    """The most replicates of one batch that are sorted across the threads, where `replicates` are worked through `batch` at a
    time: what the second slots hold. A batch below PS_FILL_REPLICATES is, and so is the LAST batch of larger ones where
    fewer are left. (Lane w1383: the second slots were laid out by `batch` alone, one word where it fills the device, so the
    last batch's merge passes wrote past them.)"""
    if batch < PS_FILL_REPLICATES:
        return batch
    var left = replicates % batch
    return left if left < PS_FILL_REPLICATES else 0


@always_inline
def _ps_lt(g: GA, ka: Int64, ja: Int, kb: Int64, jb: Int) -> Bool:
    """The permutation order: the cell's library first when n3 names a library slot (nhood_enrichment), then
    `permutation_key_lt` (key, then cell)."""
    if g.n3 >= 0:
        var la = Int(_i(g, g.n3).unsafe_load(ja))
        var lb = Int(_i(g, g.n3).unsafe_load(jb))
        if la != lb:
            return la < lb
    return permutation_key_lt(bitcast[DType.uint64](ka), ja, bitcast[DType.uint64](kb), jb)


@always_inline
def _ps_run(t: Int, g: GA):
    """Run t (q: n0 the pairs, n2 the segment length, n4 / n5 the key / cell slots): an insertion sort of its at most
    PS_RUN pairs in place, inside one segment."""
    var seg = g.n2
    var runs = (seg + PS_RUN - 1) // PS_RUN
    var s = t // runs
    var r = t - s * runs
    var lo = s * seg + r * PS_RUN
    var hi = min(lo + PS_RUN, s * seg + seg)
    var keys = _l(g, g.n4)
    var idx = _i(g, g.n5)
    for a in range(lo + 1, hi):
        var kv = keys.unsafe_load(a)
        var jv = idx.unsafe_load(a)
        var b = a
        while b > lo and _ps_lt(g, kv, Int(jv), keys.unsafe_load(b - 1), Int(idx.unsafe_load(b - 1))):
            keys.unsafe_store(b, keys.unsafe_load(b - 1))
            idx.unsafe_store(b, idx.unsafe_load(b - 1))
            b -= 1
        keys.unsafe_store(b, kv)
        idx.unsafe_store(b, jv)


@always_inline
def _ps_merge(t: Int, g: GA):
    """One merge pass, pair t (q: n0 the pairs, n1 the run width, n2 the segment length, n4 / n5 the source key /
    cell slots, n6 / n7 the destination's): its place in the merged pair of runs of its segment is its index in its
    run plus the partner run's pairs below it."""
    var seg = g.n2
    var w = g.n1
    var s = t // seg
    var i = t - s * seg
    var base_s = s * seg
    var skeys = _l(g, g.n4)
    var sidx = _i(g, g.n5)
    var kv = skeys.unsafe_load(t)
    var jv = sidx.unsafe_load(t)
    var run = i // w
    var lo = run * w
    var plo: Int
    var phi: Int
    var base: Int
    if run % 2 == 0:
        plo = lo + w
        phi = min(plo + w, seg)
        base = lo
    else:
        plo = lo - w
        phi = lo
        base = plo
    if phi < plo:
        phi = plo
    var a = plo
    var b = phi
    while a < b:
        var mid = (a + b) // 2
        if _ps_lt(g, skeys.unsafe_load(base_s + mid), Int(sidx.unsafe_load(base_s + mid)), kv, Int(jv)):
            a = mid + 1
        else:
            b = mid
    var at = base_s + base + (i - lo) + (a - plo)
    _l(g, g.n6).unsafe_store(at, kv)
    _i(g, g.n7).unsafe_store(at, jv)


@always_inline
def _ps_copy(t: Int, g: GA):
    """Pair t from the slots n4 / n5 to n6 / n7."""
    _l(g, g.n6).unsafe_store(t, _l(g, g.n4).unsafe_load(t))
    _i(g, g.n7).unsafe_store(t, _i(g, g.n5).unsafe_load(t))


@always_inline
def ps_item[S: Int](t: Int, g: GA):
    """Stage S's item t (stages PS_BASE .. PS_END - 1)."""
    comptime if S == PS_RUN_ST:
        _ps_run(t, g)
    elif S == PS_MERGE:
        _ps_merge(t, g)
    elif S == PS_COPY:
        _ps_copy(t, g)


def ps_sort_pairs[E: GExec](mut ex: E, g: GA, segs: Int, seg: Int, kslot: Int, islot: Int, kslot2: Int,
                            islot2: Int, lib_slot: Int) raises:
    """Sort each of `segs` segments of `seg` (key, cell) pairs (slots kslot / islot) by the permutation order (with
    the library slot first when lib_slot >= 0), through the second slots; the sorted pairs end in the first slots."""
    var total = segs * seg
    if total <= 0 or seg <= 1:
        return
    var q = g
    q.n0 = total
    q.n2 = seg
    q.n3 = lib_slot
    q.n4 = kslot
    q.n5 = islot
    ex.run(PS_RUN_ST, segs * ((seg + PS_RUN - 1) // PS_RUN), q)
    var sk = kslot
    var si = islot
    var dk = kslot2
    var di = islot2
    var w = PS_RUN
    while w < seg:  # driver-loop: over the merge passes (log2 of the segment length over PS_RUN: sizes only)
        q.n1 = w
        q.n4 = sk
        q.n5 = si
        q.n6 = dk
        q.n7 = di
        ex.run(PS_MERGE, total, q)
        var tk = sk
        var ti = si
        sk = dk
        si = di
        dk = tk
        di = ti
        w *= 2
    if sk != kslot:
        q.n4 = sk
        q.n5 = si
        q.n6 = kslot
        q.n7 = islot
        ex.run(PS_COPY, total, q)
