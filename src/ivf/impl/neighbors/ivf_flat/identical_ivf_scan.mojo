# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""IDENTICAL batched IVF-Flat list scan (Apple; lane/apple-identical-neural,
2026-09-26).

The pinned search serves one query at a time from the host (gather the
probed lists into a candidate row, upload, `pinned_distance_tile_kernel`,
the identical radix selector, download): at 1M rows that is minutes. This
kernel does the same scoring and selection for every query in one launch,
one SIMD group per query, and returns the same k (distance, id) pairs in
the same order:

  * each candidate's squared distance is `pinned_distance_tile_kernel`'s
    arithmetic term for term: the dot `acc = ftz(identical_mul_add(ftz(q_f),
    ftz(y_f), acc))` over f ascending from +0.0, then
    `ftz(identical_mul_add(-2, acc, ftz(ftz(q_norm) + ftz(y_norm))))`,
    clamped to +0.0 when <= 0 (the norms are the ones the pinned path
    computes, `compute_row_norms`);
  * the pinned selector keys on `(twiddle_in(distance) << 32) | position in
    the candidate row`, and that row is ordered by original index
    (DEVIATION 1786), so the key is `(distance bits, original index)`; this
    kernel keeps each lane's ascending top-KM by that same key and merges
    the 32 lane lists, so the selected set and its order do not depend on
    which lane saw a candidate or in what probe order.

The scan is grouped by list (`identical_ivf_scan_grouped_kernel` +
`identical_ivf_merge_kernel`) on every column. The per-query kernels
(`identical_ivf_scan_kernel`, one warp per query over all its probes, and
`identical_ivf_scan_staged_kernel`, the same with the rows staged through
threadgroup memory) lost A/B ab3 and are deleted (see ivf_flat_search.mojo).
"""
from neighbors.classical_distance import direct_distance_step
from core.classical_identical_controls.graph_controls import IVF_DIRECT_DISTANCE


from max.gpu import WARP_SIZE, block_dim, block_idx, thread_idx, lane_id
from max.gpu.primitives.warp import shuffle_xor
from std.memory import bitcast, stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from checks.numerics import ftz, identical_mul_add

comptime IIVF_MAX_DIM = 256


@always_inline
def _key(d: Float32) -> UInt32:
    """`twiddle_in(d, select_min=True)`: unsigned order == float order."""
    var bits = bitcast[DType.uint32](d)
    if (bits & UInt32(0x80000000)) != 0:
        return bits ^ UInt32(0xFFFFFFFF)
    return bits ^ UInt32(0x80000000)


@always_inline
def _kless(a: UInt32, ai: UInt32, b: UInt32, bi: UInt32) -> Bool:
    return a < b or (a == b and ai < bi)


#: The grouped scan's dim chunk and its padded row stride (lane neural-pass35)
comptime IIVF_CH = 32
comptime IIVF_CHP = IIVF_CH + 1


#: The list-grouped scan (lane neural-pass42, 2026-10-01): a block holds ONE
#: probed list and GQPB queries that probe it, so the list's rows are read
#: from device memory once per block instead of once per query (at the
#: board's shape every list is probed by ~125 queries: 44 GB of row reads
#: per search, which is where the L40S's 646 ms goes). Each warp is one
#: query: lane l scores the list's candidates pos = s + l, + WARP_SIZE, ...
#: in that order with the same chain over the dims from +0.0, the same
#: distance epilogue, the same per-lane top-KM insertion and the same lane
#: merge as the deleted per-query `identical_ivf_scan_kernel` (one warp per
#: query over all its probes), but over this list alone; the
#: result, the list's k best by the key (distance bits, original index), is
#: written as that (query, probe)'s partial. `identical_ivf_merge_kernel`
#: then folds a query's probes' partials by the same key into the top-k.
#: The top-k by that key is a SET function of the candidates (the scan's
#: own docstring: lane and probe order do not matter), every candidate's
#: distance is its own chain, and a list's k best contain every member of
#: the global top-k that the list holds, so the bits are the scan's.
comptime GQPB = 8


def identical_ivf_scan_grouped_kernel[KM: Int](
    queries: MutPointer[Float32, MutAnyOrigin],
    q_norm: MutPointer[Float32, MutAnyOrigin],
    list_data: MutPointer[Float32, MutAnyOrigin],
    list_norm: MutPointer[Float32, MutAnyOrigin],
    list_offsets: MutPointer[Int32, MutAnyOrigin],
    list_indices: MutPointer[UInt32, MutAnyOrigin],
    grp_off: MutPointer[Int32, MutAnyOrigin],
    grp_q: MutPointer[Int32, MutAnyOrigin],
    grp_p: MutPointer[Int32, MutAnyOrigin],
    blk_list: MutPointer[Int32, MutAnyOrigin],
    blk_start: MutPointer[Int32, MutAnyOrigin],
    part_dist: MutPointer[Float32, MutAnyOrigin],
    part_idx: MutPointer[UInt32, MutAnyOrigin],
    keep: MutPointer[Int32, MutAnyOrigin],
    keep_len: Int32,
    dim_in: Int32,
    n_probes_in: Int32,
    k_in: Int32,
):
    """`keep` (lane ivf-filter-fix): the sample filter, one int32 per
    original row, 0 removing the row; `keep_len` 0 is no filter. A removed
    candidate is never scored, selected or counted (`filter_candidate_slots`
    drops it before the per-query path scores it), so a filtered search is
    this kernel over the kept set, whose top-k by the key is the oracle's
    over the index with the removed rows deleted, and an all-ones filter is
    the unfiltered search bit for bit."""
    var warp = Int(thread_idx.x) // WARP_SIZE
    var lane = Int(lane_id())
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var l = Int(blk_list[unsafe_offset=b])
    var j = Int(blk_start[unsafe_offset=b]) + warp
    var active = j < Int(grp_off[unsafe_offset=l + 1])
    var dim = Int(dim_in)
    var n_probes = Int(n_probes_in)
    var k = Int(k_in)
    var q = 0
    var p = 0
    if active:
        q = Int(grp_q[unsafe_offset=j])
        p = Int(grp_p[unsafe_offset=j])
    var s_q = stack_allocation[GQPB * IIVF_MAX_DIM, Float32, address_space=AddressSpace.SHARED]()
    var tile = stack_allocation[WARP_SIZE * IIVF_CHP, Float32, address_space=AddressSpace.SHARED]()
    var qv = s_q.unsafe_offset(warp * IIVF_MAX_DIM)
    # lane/no-dim-idn: the query is staged in shared memory when it fits
    # IIVF_MAX_DIM, else read from global memory in the same order.
    var staged_dim = dim if dim <= IIVF_MAX_DIM else 0
    if active:
        var f = lane
        while f < staged_dim:
            qv[unsafe_offset=f] = ftz(queries[unsafe_offset=q * dim + f])
            f += WARP_SIZE
    barrier()
    var qn = Float32(0.0)
    if active:
        qn = ftz(q_norm[unsafe_offset=q])
    var s = Int(list_offsets[unsafe_offset=l])
    var e = Int(list_offsets[unsafe_offset=l + 1])
    var tk = Array[UInt32, KM](fill=UInt32.MAX)
    var td = Array[Float32, KM](fill=Float32(0))
    var ti = Array[UInt32, KM](fill=UInt32.MAX)
    var n_chunks = (dim + IIVF_CH - 1) // IIVF_CH
    var base = s
    while base < e:
        var pos = base + lane
        var mine = active and pos < e
        if mine and keep_len != 0 and keep[unsafe_offset=Int(list_indices[unsafe_offset=pos])] == 0:
            mine = False
        var acc = Float32(0.0)
        for c in range(n_chunks):
            var c0 = c * IIVF_CH
            var cnt = min(IIVF_CH, dim - c0)
            var idx = tid
            while idx < WARP_SIZE * IIVF_CH:
                var r = idx // IIVF_CH
                var f = idx - r * IIVF_CH
                var rp = base + r
                if f < cnt and rp < e:
                    tile[unsafe_offset=r * IIVF_CHP + f] = list_data[unsafe_offset=rp * dim + c0 + f]
                idx += GQPB * WARP_SIZE
            barrier()
            if mine:
                var trow = tile.unsafe_offset(lane * IIVF_CHP)
                for f in range(cnt):
                    acc = direct_distance_step[1](acc,(qv[unsafe_offset=c0 + f] if staged_dim > 0 else ftz(queries[unsafe_offset=q * dim + c0 + f])),ftz(trow[unsafe_offset=f])) if IVF_DIRECT_DISTANCE else ftz(identical_mul_add((qv[unsafe_offset=c0 + f] if staged_dim > 0 else ftz(queries[unsafe_offset=q * dim + c0 + f])), ftz(trow[unsafe_offset=f]), acc))
            barrier()
        if mine:
            var d = acc if IVF_DIRECT_DISTANCE else ftz(identical_mul_add(Float32(-2.0), acc, ftz(qn + ftz(list_norm[unsafe_offset=pos]))))
            if d <= Float32(0.0):
                d = Float32(0.0)
            var key = _key(d)
            var id = list_indices[unsafe_offset=pos]
            if _kless(key, id, tk[KM - 1], ti[KM - 1]):
                var ck = key
                var cd = d
                var ci = id
                comptime for jj in range(KM):
                    if _kless(ck, ci, tk[jj], ti[jj]):
                        var sk = tk[jj]
                        var sd = td[jj]
                        var si = ti[jj]
                        tk[jj] = ck
                        td[jj] = cd
                        ti[jj] = ci
                        ck = sk
                        cd = sd
                        ci = si
        base += WARP_SIZE
    if not active:
        return
    var out = (q * n_probes + p) * KM
    for r in range(KM):
        var bk = tk[0]
        var bd = td[0]
        var bi = ti[0]
        comptime for sh in [32, 16, 8, 4, 2, 1]:
            comptime if sh < WARP_SIZE:
                var ok = shuffle_xor(bk, UInt32(sh))
                var od = shuffle_xor(bd, UInt32(sh))
                var oi = shuffle_xor(bi, UInt32(sh))
                if _kless(ok, oi, bk, bi):
                    bk = ok
                    bd = od
                    bi = oi
        if tk[0] == bk and ti[0] == bi:
            comptime for jj in range(KM - 1):
                tk[jj] = tk[jj + 1]
                td[jj] = td[jj + 1]
                ti[jj] = ti[jj + 1]
            tk[KM - 1] = UInt32.MAX
            ti[KM - 1] = UInt32.MAX
        if lane == 0:
            part_dist[unsafe_offset=out + r] = bd
            part_idx[unsafe_offset=out + r] = bi


def identical_ivf_merge_kernel[KM: Int](
    part_dist: MutPointer[Float32, MutAnyOrigin],
    part_idx: MutPointer[UInt32, MutAnyOrigin],
    out_dist: MutPointer[Float32, MutAnyOrigin],
    out_idx: MutPointer[UInt32, MutAnyOrigin],
    n_queries_in: Int32,
    n_probes_in: Int32,
    k_in: Int32,
):
    """One thread per query: its probes' partials (each a list's KM best by
    the key, ascending) folded into the top-k by the same key, written in
    ascending key order as the scan writes them."""
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if q >= Int(n_queries_in):
        return
    var n_probes = Int(n_probes_in)
    var k = Int(k_in)
    var tk = Array[UInt32, KM](fill=UInt32.MAX)
    var td = Array[Float32, KM](fill=Float32(0))
    var ti = Array[UInt32, KM](fill=UInt32.MAX)
    for p in range(n_probes):
        var base = (q * n_probes + p) * KM
        for r in range(KM):
            var id = part_idx[unsafe_offset=base + r]
            if id == UInt32.MAX:
                break
            var d = part_dist[unsafe_offset=base + r]
            var key = _key(d)
            if _kless(key, id, tk[KM - 1], ti[KM - 1]):
                var ck = key
                var cd = d
                var ci = id
                comptime for jj in range(KM):
                    if _kless(ck, ci, tk[jj], ti[jj]):
                        var sk = tk[jj]
                        var sd = td[jj]
                        var si = ti[jj]
                        tk[jj] = ck
                        td[jj] = cd
                        ti[jj] = ci
                        ck = sk
                        cd = sd
                        ci = si
    for r in range(k):
        out_dist[unsafe_offset=q * k + r] = td[r]
        out_idx[unsafe_offset=q * k + r] = ti[r]
