# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTER LANE'S POST-PROCESSING KERNELS (lane cgr2-cluster,
2026-10-03): the n-sized parts of agglomerative-with-connectivity, OPTICS,
MeanShift, AffinityPropagation, the mixtures and k-means++ that ran on the
host between device calls (`ClusterOps` primitives, `DeviceOps` in
`x_cluster/device_ops.mojo` enqueues them). Every pick is a min of
`post_bodies.order_key` (the value, then the index), every count an integer
(atomics or block sums: any interleaving gives the same integer), every float
sum the fixed blocked-then-tree float-float fold of `post_bodies`, so no
launch shape moves a bit and the host column's loops give the same words.
Only the GPU binding imports this file."""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632

from core.classical_fast_nvamd import CF_IDN_OPTICS_FUSED_STEP
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz, identical_sqrt
from x_cluster.bodies import FPtr, IPtr
from cluster.plus_plus_cells import (  # lane w520-s3a: the float-float fold's cells (was x_cluster/post_bodies.mojo)
    FOLD_CHUNK, FOLD_LANES, ff_lane, ff_mean_cell, ff_strided_lane,
)
from core.pinned_scalar import pk_s as center_cell  # the centered word: one flushed difference of flushed words
from x_cluster.post_bodies import (
    KEY_NONE,
    bin_key,
    bin_value,
    center_greater,
    first_equal_cell,
    optics_relax_cell,
    order_key,
    rand_resp_row,
)
from x_decomp.ff import FF, ff_add

comptime UPtr = MutPointer[UInt64, MutAnyOrigin]
comptime PTPB = 128
#: threads of a reduction / scan block; a scan block covers SCAN_PER values
comptime RTPB = 256
comptime SCAN_PER = RTPB * 4


from core.launch_words import launch_tid as _tid


@always_inline
def pgrid(n: Int) -> Int:
    return (n + PTPB - 1) // PTPB if n > 0 else 1


@always_inline
def _block_min_u64(red: Pointer[UInt64, MutUntrackedOrigin, address_space=AddressSpace.SHARED], mine: UInt64) -> UInt64:
    var tid = Int(thread_idx.x)
    red[unsafe_offset=tid] = mine
    barrier()
    var off = RTPB // 2
    while off > 0:
        if tid < off:
            red[unsafe_offset=tid] = min(red[unsafe_offset=tid], red[unsafe_offset=tid + off])
        barrier()
        off //= 2
    var r = red[unsafe_offset=0]
    barrier()
    return r


# ------------------------------------------------------------- integer scan
def scan_part_kernel(flags: IPtr, n: Int32, part: IPtr):
    """part[b] = the sum of block b's SCAN_PER flags."""
    var red = stack_allocation[RTPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var base = Int(block_idx.x) * SCAN_PER + tid * 4
    var s = Int32(0)
    for q in range(4):
        if base + q < Int(n):
            s += flags[unsafe_offset=base + q]
    red[unsafe_offset=tid] = s
    barrier()
    var off = RTPB // 2
    while off > 0:
        if tid < off:
            red[unsafe_offset=tid] = red[unsafe_offset=tid] + red[unsafe_offset=tid + off]
        barrier()
        off //= 2
    if tid == 0:
        part[unsafe_offset=Int(block_idx.x)] = red[unsafe_offset=0]


def scan_out_kernel(flags: IPtr, n: Int32, part: IPtr, nb: Int32, dst: IPtr, total: IPtr):
    """dst[t] = the sum of flags[0 .. t) (exclusive); total[0] = the sum of
    all (block 0)."""
    var sh = stack_allocation[RTPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var off0 = Int32(0)
    for q in range(b):
        off0 += part[unsafe_offset=q]
    if b == 0 and tid == 0:
        var tt = Int32(0)
        for q in range(Int(nb)):
            tt += part[unsafe_offset=q]
        total[unsafe_offset=0] = tt
    var base = b * SCAN_PER + tid * 4
    var loc = Int32(0)
    for q in range(4):
        if base + q < Int(n):
            loc += flags[unsafe_offset=base + q]
    sh[unsafe_offset=tid] = loc
    barrier()
    var off = 1
    while off < RTPB:
        var v = Int32(0)
        if tid >= off:
            v = sh[unsafe_offset=tid - off]
        barrier()
        sh[unsafe_offset=tid] = sh[unsafe_offset=tid] + v
        barrier()
        off *= 2
    var run = off0 + sh[unsafe_offset=tid] - loc
    for q in range(4):
        if base + q < Int(n):
            dst[unsafe_offset=base + q] = run
            run += flags[unsafe_offset=base + q]


# ------------------------------------------------------------- float-float fold
def ff_chunk_kernel(mode: Int32, a: FPtr, b: FPtr, c: FPtr, n: Int32, oh: FPtr, ol: FPtr, off: Int32):
    """Block q: the fold of chunk q (`post_bodies.ff_lane`, then the tree)
    into oh/ol[off + q]."""
    var sh = stack_allocation[RTPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var sl = stack_allocation[RTPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var base = Int(block_idx.x) * (FOLD_LANES * 4)
    var end = min(Int(n), base + FOLD_LANES * 4)
    var v = ff_lane(Int(mode), a, b, c, base, end, tid)
    sh[unsafe_offset=tid] = v.hi
    sl[unsafe_offset=tid] = v.lo
    barrier()
    var o = FOLD_LANES // 2
    while o > 0:
        if tid < o:
            var r = ff_add(FF(sh[unsafe_offset=tid], sl[unsafe_offset=tid]), FF(sh[unsafe_offset=tid + o], sl[unsafe_offset=tid + o]))
            sh[unsafe_offset=tid] = r.hi
            sl[unsafe_offset=tid] = r.lo
        barrier()
        o //= 2
    if tid == 0:
        oh[unsafe_offset=Int(off) + Int(block_idx.x)] = sh[unsafe_offset=0]
        ol[unsafe_offset=Int(off) + Int(block_idx.x)] = sl[unsafe_offset=0]


def ff_cols_chunk_kernel(
    ff_in: Int32, a: FPtr, b: FPtr, n: Int32, col_stride: Int32, row_stride: Int32,
    oh: FPtr, ol: FPtr, nch_out: Int32, ncols: Int32,
):
    """Block f + q * ncols (a 1-D grid of ncols * nch_out blocks, adjacent
    blocks on adjacent columns): the fold of chunk q of column f, whose element t is
    a[f * col_stride + t * row_stride] (`post_bodies.ff_strided_lane`, then
    `ff_chunk_kernel`'s tree), into oh/ol[f * nch_out + q] (lane
    fix-c1-cluster, `DeviceOps.center_cols`; the host twin is
    `post_bodies.ff_col_fold_host`)."""
    var sh = stack_allocation[RTPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var sl = stack_allocation[RTPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var f = Int(block_idx.x) % Int(ncols)
    var q = Int(block_idx.x) // Int(ncols)
    var base = q * FOLD_CHUNK
    var end = min(Int(n), base + FOLD_CHUNK)
    var v = ff_strided_lane(
        ff_in != Int32(0), a, b, f * Int(col_stride), Int(row_stride), base, end, tid
    )
    sh[unsafe_offset=tid] = v.hi
    sl[unsafe_offset=tid] = v.lo
    barrier()
    var o = FOLD_LANES // 2
    while o > 0:
        if tid < o:
            var r = ff_add(FF(sh[unsafe_offset=tid], sl[unsafe_offset=tid]), FF(sh[unsafe_offset=tid + o], sl[unsafe_offset=tid + o]))
            sh[unsafe_offset=tid] = r.hi
            sl[unsafe_offset=tid] = r.lo
        barrier()
        o //= 2
    if tid == 0:
        oh[unsafe_offset=f * Int(nch_out) + q] = sh[unsafe_offset=0]
        ol[unsafe_offset=f * Int(nch_out) + q] = sl[unsafe_offset=0]


def ff_col_mean_kernel(th: FPtr, tl: FPtr, d: Int32, n: Int32, mean: FPtr):
    """mean[f] = `post_bodies.ff_mean_cell` of column f's folded sum."""
    var f = _tid()
    if f < Int(d):
        mean[unsafe_offset=f] = ff_mean_cell(th[unsafe_offset=f], tl[unsafe_offset=f], Int(n))


def center_cols_kernel(x: FPtr, total: Int64, d: Int32, mean: FPtr, dst: FPtr):
    """dst[i] = `center_cell`(x[i], mean[i % d]), i < total.
    `total` is Int64: a kernel argument cannot be Int (not DevicePassable)."""
    var i = _tid()
    if i < Int(total):
        dst[unsafe_offset=i] = center_cell(x[unsafe_offset=i], mean[unsafe_offset=i % Int(d)])


# lane w520-s3a: kpp_search_kernel and kpp_take_kernel went to x_cluster/kpp_device.mojo (the seeding's draw-and-search,
# choose and take kernels on the rule's cells, picks kept on the device)


# ------------------------------------------------------------- small maps
def nonneg_kernel(x: FPtr, n: Int32, bad: IPtr):
    var t = _tid()
    if t < Int(n) and not (x[unsafe_offset=t] >= Float32(0)):
        bad[unsafe_offset=0] = 1


def negate_kernel(src: FPtr, dst: FPtr, n: Int32):
    var t = _tid()
    if t < Int(n):
        dst[unsafe_offset=t] = -src[unsafe_offset=t]


def count_neg_kernel(x: FPtr, n: Int32, cnt: IPtr):
    var t = _tid()
    if t < Int(n) and x[unsafe_offset=t] < Float32(0):
        _ = Atomic.fetch_add(cnt, Int32(1))


def sign_side_kernel(src: FPtr, n: Int32, neg: Int32, dst: FPtr):
    var t = _tid()
    if t < Int(n):
        var inf = Float32.MAX * Float32(2)
        var v = src[unsafe_offset=t]
        if neg != 0:
            dst[unsafe_offset=t] = -v if v < Float32(0) else inf
        else:
            dst[unsafe_offset=t] = inf if v < Float32(0) else v


def set_diag_kernel(s: FPtr, v: FPtr, n: Int32):
    var i = _tid()
    if i < Int(n):
        s[unsafe_offset=i * Int(n) + i] = v[unsafe_offset=i]


def ap_equal_kernel(s: FPtr, pref: FPtr, n: Int32, bad: IPtr):
    var t = _tid()
    var N = Int(n)
    if t < N * N:
        var i = t // N
        var j = t % N
        if N >= 2 and i != j and s[unsafe_offset=t] != s[unsafe_offset=1]:
            bad[unsafe_offset=0] = 1
    if t >= 1 and t < N and pref[unsafe_offset=t] != pref[unsafe_offset=0]:
        bad[unsafe_offset=0] = 1


def onehot_kernel(idx: IPtr, m: Int32, kc: Int32, by_row: Int32, dst: FPtr):
    var q = _tid()
    if q < Int(m):
        if by_row != 0:
            dst[unsafe_offset=q * Int(kc) + Int(idx[unsafe_offset=q])] = Float32(1)
        else:
            dst[unsafe_offset=Int(idx[unsafe_offset=q]) * Int(kc) + q] = Float32(1)


def rand_resp_kernel(dst: FPtr, n: Int32, kc: Int32, state: UInt64):
    var i = _tid()
    if i < Int(n):
        rand_resp_row(state, Int(kc), dst, i)


def ms_noise_kernel(labels: IPtr, dist: FPtr, n: Int32, bw2: Float32):
    var r = _tid()
    if r < Int(n) and not (dist[unsafe_offset=r] <= bw2):
        labels[unsafe_offset=r] = Int32(-1)


def max_part_kernel(v: IPtr, n: Int32, part: IPtr):
    """part[b] = the max of block b's RTPB values (0 when none)."""
    var red = stack_allocation[RTPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var t = Int(block_idx.x) * RTPB + tid
    red[unsafe_offset=tid] = v[unsafe_offset=t] if t < Int(n) else Int32(0)
    barrier()
    var off = RTPB // 2
    while off > 0:
        if tid < off:
            red[unsafe_offset=tid] = max(red[unsafe_offset=tid], red[unsafe_offset=tid + off])
        barrier()
        off //= 2
    if tid == 0:
        part[unsafe_offset=Int(block_idx.x)] = red[unsafe_offset=0]


# ------------------------------------------------------------- OPTICS
def optics_init_kernel(core: FPtr, n: Int32, max_eps: Float32, reach: FPtr, pred: IPtr, done: IPtr):
    var i = _tid()
    if i < Int(n):
        var inf = Float32.MAX * Float32(2)
        if core[unsafe_offset=i] > max_eps:
            core[unsafe_offset=i] = inf
        reach[unsafe_offset=i] = inf
        pred[unsafe_offset=i] = -1
        done[unsafe_offset=i] = 0


def optics_part_kernel(reach: FPtr, done: IPtr, n: Int32, part: UPtr):
    """part[b] = the min key of (reach[i], i) over block b's unprocessed rows."""
    var red = stack_allocation[RTPB, UInt64, address_space = AddressSpace.SHARED]()
    var mine = KEY_NONE
    var base = Int(block_idx.x) * SCAN_PER
    var end = min(base + SCAN_PER, Int(n))
    for i in range(base + Int(thread_idx.x), end, RTPB):
        if done[unsafe_offset=i] == 0:
            mine = min(mine, order_key(reach[unsafe_offset=i], i))
    var r = _block_min_u64(red, mine)
    if thread_idx.x == 0:
        part[unsafe_offset=Int(block_idx.x)] = r


def optics_step_kernel(
    part: UPtr, nb: Int32, dist: FPtr, core: FPtr, n: Int32, max_eps: Float32, done: IPtr, reach: FPtr,
    pred: IPtr, ordering: IPtr, step: Int32,
):
    """The step's point from the partials (every thread reads them), booked
    by thread 0; every row relaxes against it."""
    var o = _tid()
    var r = KEY_NONE
    for q in range(Int(nb)):
        r = min(r, part[unsafe_offset=q])
    if r == KEY_NONE:
        return
    var point = Int(UInt32(r & UInt64(0xFFFFFFFF)))
    if o == 0:
        done[unsafe_offset=point] = 1
        ordering[unsafe_offset=Int(step)] = Int32(point)
    if o >= Int(n):
        return
    var cp = core[unsafe_offset=point]
    if cp != Float32.MAX * Float32(2):
        optics_relax_cell(dist, Int(n), point, cp, max_eps, done, reach, pred, o)


#: fam-cluster (2026-10-04), IDENTICAL: OPTICS' ordering loop as ONE launch a
#: step (`optics_fused_kernel`: pick from the previous launch's partial keys,
#: relax, scan for the next step's partial keys) in place of two
#: (`optics_part_kernel` then `optics_step_kernel`): n + 2 launches a fit
#: for 2n + 1. The keys (`order_key`), the relaxation (`optics_relax_cell`)
#: and the set each step scans are the two kernels' own, so the picks, the
#: reachabilities and the predecessors are the same words.
#: FAST keeps the two launches.
# TOMBSTONE: MOJOLEARN_IDN_OPTICS_FUSED_STEP_OFF (old path, no A/B row) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 86b423bf4b.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_OPTICS_FUSED_STEP_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch, EXP:2438 DELETED; non-owner sites) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 6837570bd9.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_C41_FUSED_MINIMA (unmeasured arm; non-owner site) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at d8f5e1c77a.
# Restore: git apply experiments/removed/MOJOLEARN_C41_FUSED_MINIMA.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_OPTICS_FUSED_STEP` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_OPTICS_FUSED_STEP = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_OPTICS_FUSED_STEP


def optics_fused_kernel(
    part: UPtr, nb: Int32, dist: FPtr, core: FPtr, n: Int32, max_eps: Float32, done: IPtr, reach: FPtr,
    pred: IPtr, ordering: IPtr, step: Int32,
):
    """Step `step` of the ordering in one launch of `nb` blocks of RTPB
    threads, block b owning rows `[b * SCAN_PER, (b + 1) * SCAN_PER)` (each
    thread a stride of RTPB through them). `step >= 0`: the step's point is
    the min of the `nb` partial keys the previous launch left in half
    `step & 1` of `part`; its owner marks it done, block 0 books it, every
    other unprocessed row relaxes against it. Then (every step, and the
    scan-only `step == -1`) the block's min key over its unprocessed rows
    goes to half `(step + 1) & 1`, which no block reads in this launch."""
    var red = stack_allocation[RTPB, UInt64, address_space = AddressSpace.SHARED]()
    var NB = Int(nb)
    var N = Int(n)
    var s = Int(step)
    var b = Int(block_idx.x)
    var t = Int(thread_idx.x)
    var base = b * SCAN_PER
    var end = min(base + SCAN_PER, N)
    # TOMBSTONE: MOJOLEARN_C41_FUSED_MINIMA (unmeasured arm; non-owner site) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at d8f5e1c77a.
    # Restore: git apply experiments/removed/MOJOLEARN_C41_FUSED_MINIMA.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
    if s >= 0:
        var r = KEY_NONE
        var src = (s & 1) * NB
        for q in range(NB):
            r = min(r, part[unsafe_offset=src + q])
        if r != KEY_NONE:
            var point = Int(UInt32(r & UInt64(0xFFFFFFFF)))
            if b == 0 and t == 0:
                ordering[unsafe_offset=s] = Int32(point)
            var cp = core[unsafe_offset=point]
            var live = cp != Float32.MAX * Float32(2)
            for o in range(base + t, end, RTPB):
                if o == point:
                    done[unsafe_offset=o] = 1
                elif live:
                    optics_relax_cell(dist, N, point, cp, max_eps, done, reach, pred, o)
    var mine = KEY_NONE
    for i in range(base + t, end, RTPB):
        if done[unsafe_offset=i] == 0:
            mine = min(mine, order_key(reach[unsafe_offset=i], i))
    var rr = _block_min_u64(red, mine)
    if t == 0:
        part[unsafe_offset=((s + 1) & 1) * NB + b] = rr


def optics_flag_kernel(ordering: IPtr, reach: FPtr, core: FPtr, n: Int32, eps: Float32, flag: IPtr):
    var q = _tid()
    if q < Int(n):
        var p = Int(ordering[unsafe_offset=q])
        flag[unsafe_offset=q] = 1 if (reach[unsafe_offset=p] > eps and core[unsafe_offset=p] <= eps) else 0


def optics_label_kernel(ordering: IPtr, reach: FPtr, core: FPtr, n: Int32, eps: Float32, flag: IPtr, ex: IPtr, labels: IPtr):
    var q = _tid()
    if q < Int(n):
        var p = Int(ordering[unsafe_offset=q])
        var lab = ex[unsafe_offset=q] + flag[unsafe_offset=q] - 1
        if reach[unsafe_offset=p] > eps and not (core[unsafe_offset=p] <= eps):
            lab = -1
        labels[unsafe_offset=p] = lab


# ------------------------------------------------------------- MeanShift
def bin_key_kernel(x: FPtr, nd: Int32, bin_size: Float32, keys: FPtr):
    var t = _tid()
    if t < Int(nd):
        keys[unsafe_offset=t] = bin_key(x[unsafe_offset=t], bin_size)


def first_equal_kernel(a: FPtr, mask: IPtr, use_mask: Int32, d: Int32, n: Int32, rep: IPtr):
    var s = _tid()
    if s < Int(n):
        rep[unsafe_offset=s] = first_equal_cell(a, mask, use_mask != 0, Int(d), s)


def bin_count_kernel(rep: IPtr, n: Int32, min_freq: Int32, kept: IPtr):
    var u = _tid()
    if u < Int(n):
        var k = Int32(0)
        if Int(rep[unsafe_offset=u]) == u:
            var c = 0
            for r in range(u, Int(n)):
                if Int(rep[unsafe_offset=r]) == u:
                    c += 1
            if c >= Int(min_freq):
                k = 1
        kept[unsafe_offset=u] = k


def bin_scatter_kernel(keys: FPtr, kept: IPtr, pos: IPtr, n: Int32, d: Int32, bin_size: Float32, dst: FPtr):
    var u = _tid()
    if u < Int(n) and kept[unsafe_offset=u] != 0:
        var p = Int(pos[unsafe_offset=u])
        for f in range(Int(d)):
            dst[unsafe_offset=p * Int(d) + f] = bin_value(keys[unsafe_offset=u * Int(d) + f], bin_size)


def ms_last_kernel(rep: IPtr, inten: IPtr, ns: Int32, rv: IPtr):
    """rv[u] = the intensity of the last seed whose center is u's."""
    var u = _tid()
    if u < Int(ns) and Int(rep[unsafe_offset=u]) == u:
        var s = Int(ns) - 1
        while s > u and Int(rep[unsafe_offset=s]) != u:
            s -= 1
        rv[unsafe_offset=u] = inten[unsafe_offset=s]


def ms_rank_kernel(c: FPtr, rep: IPtr, rv: IPtr, ns: Int32, d: Int32, dst: FPtr, cnt: IPtr):
    var u = _tid()
    if u < Int(ns) and Int(rep[unsafe_offset=u]) == u:
        var rank = 0
        for v in range(Int(ns)):
            if v != u and Int(rep[unsafe_offset=v]) == v and center_greater(c, rv, v, u, Int(d)):
                rank += 1
        for f in range(Int(d)):
            dst[unsafe_offset=rank * Int(d) + f] = c[unsafe_offset=u * Int(d) + f]
        _ = Atomic.fetch_add(cnt, Int32(1))


def lowest_part_kernel(und: IPtr, m: Int32, part: IPtr):
    """part[b] = the lowest undecided index of block b (m when none)."""
    var red = stack_allocation[RTPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var mine = m
    var base = Int(block_idx.x) * SCAN_PER
    var end = min(base + SCAN_PER, Int(m))
    for i in range(base + tid, end, RTPB):
        if und[unsafe_offset=i] != 0 and Int32(i) < mine:
            mine = Int32(i)
    red[unsafe_offset=tid] = mine
    barrier()
    var off = RTPB // 2
    while off > 0:
        if tid < off:
            red[unsafe_offset=tid] = min(red[unsafe_offset=tid], red[unsafe_offset=tid + off])
        barrier()
        off //= 2
    if tid == 0:
        part[unsafe_offset=Int(block_idx.x)] = red[unsafe_offset=0]


def ms_mark_kernel(part: IPtr, nb: Int32, dd: FPtr, m: Int32, bw2: Float32, und: IPtr, uni: IPtr):
    var j = _tid()
    var i0 = m
    for q in range(Int(nb)):
        i0 = min(i0, part[unsafe_offset=q])
    if i0 >= m or j >= Int(m):
        return
    if j == Int(i0):
        uni[unsafe_offset=j] = 1
        und[unsafe_offset=j] = 0
    elif und[unsafe_offset=j] != 0 and dd[unsafe_offset=Int(i0) * Int(m) + j] <= bw2:
        und[unsafe_offset=j] = 0


def compact_rows_kernel(src: FPtr, flag: IPtr, pos: IPtr, m: Int32, d: Int32, dst: FPtr):
    var i = _tid()
    if i < Int(m) and flag[unsafe_offset=i] != 0:
        for f in range(Int(d)):
            dst[unsafe_offset=Int(pos[unsafe_offset=i]) * Int(d) + f] = src[unsafe_offset=i * Int(d) + f]


def fill_i_kernel(dst: IPtr, n: Int32, v: Int32):
    var i = _tid()
    if i < Int(n):
        dst[unsafe_offset=i] = v


# ------------------------------------------------------------- AffinityPropagation
def ap_conv_kernel(e: IPtr, ring: IPtr, n: Int32, ci: Int32, it: Int32, st: IPtr):
    """st[0] += every e; st[1] = 1 when a row's window is mixed."""
    var i = _tid()
    if i < Int(n):
        var C = Int(ci)
        ring[unsafe_offset=i * C + Int(it) % C] = e[unsafe_offset=i]
        if e[unsafe_offset=i] != 0:
            _ = Atomic.fetch_add(st, Int32(1))
        if Int(it) >= C:
            var se = 0
            for q in range(C):
                se += Int(ring[unsafe_offset=i * C + q])
            if se != C and se != 0:
                st[unsafe_offset=1] = 1


def ap_exsc_kernel(e: IPtr, rk: IPtr, n: Int32, ex: IPtr):
    var i = _tid()
    if i < Int(n) and e[unsafe_offset=i] != 0:
        ex[unsafe_offset=Int(rk[unsafe_offset=i])] = Int32(i)


@always_inline
def _argmax_ex(s: FPtr, n: Int, i: Int, ex: IPtr, K: Int) -> Int:
    var best = 0
    var bv = s[unsafe_offset=i * n + Int(ex[unsafe_offset=0])]
    for q in range(1, K):
        var v = s[unsafe_offset=i * n + Int(ex[unsafe_offset=q])]
        if v > bv:
            bv = v
            best = q
    return best


def ap_c_kernel(s: FPtr, ex: IPtr, K: Int32, n: Int32, inv: IPtr, c: IPtr):
    """c[i] = the column of ex nearest row i; an exemplar takes its own."""
    var i = _tid()
    if i < Int(n):
        if inv[unsafe_offset=i] >= 0:
            c[unsafe_offset=i] = inv[unsafe_offset=i]
        else:
            c[unsafe_offset=i] = Int32(_argmax_ex(s, Int(n), i, ex, Int(K)))


def ap_inv_kernel(ex: IPtr, K: Int32, inv: IPtr):
    var k = _tid()
    if k < Int(K):
        inv[unsafe_offset=Int(ex[unsafe_offset=k])] = Int32(k)


def ap_acc_kernel(s: FPtr, c: IPtr, n: Int32, acc: FPtr):
    """acc[j] = the sum over the rows i of j's cluster, ascending, of S[i, j]."""
    var j = _tid()
    if j < Int(n):
        var k = c[unsafe_offset=j]
        var a = Float32(0)
        for i in range(Int(n)):
            if c[unsafe_offset=i] == k:
                a = ftz(a + s[unsafe_offset=i * Int(n) + j])
        acc[unsafe_offset=j] = a


def ap_best_kernel(acc: FPtr, c: IPtr, n: Int32, ex: IPtr):
    """Block k: ex[k] = the column of cluster k with the highest acc, the
    lowest on a tie."""
    var red = stack_allocation[RTPB, UInt64, address_space = AddressSpace.SHARED]()
    var k = Int32(block_idx.x)
    var mine = KEY_NONE
    for j in range(Int(thread_idx.x), Int(n), RTPB):
        if c[unsafe_offset=j] == k:
            mine = min(mine, order_key(-acc[unsafe_offset=j], j))
    var r = _block_min_u64(red, mine)
    if thread_idx.x == 0 and r != KEY_NONE:
        ex[unsafe_offset=Int(k)] = Int32(Int(UInt32(r & UInt64(0xFFFFFFFF))))


def ap_isc_kernel(ex: IPtr, c: IPtr, n: Int32, isc: IPtr):
    var i = _tid()
    if i < Int(n):
        isc[unsafe_offset=Int(ex[unsafe_offset=Int(c[unsafe_offset=i])])] = 1


def ap_label_kernel(ex: IPtr, c: IPtr, isc: IPtr, rk: IPtr, n: Int32, centers: IPtr, labels: IPtr):
    var i = _tid()
    if i < Int(n):
        if isc[unsafe_offset=i] != 0:
            centers[unsafe_offset=Int(rk[unsafe_offset=i])] = Int32(i)
        labels[unsafe_offset=i] = rk[unsafe_offset=Int(ex[unsafe_offset=Int(c[unsafe_offset=i])])]


# ------------------------------------------------------------- agglomerative connectivity
def agc_edges_kernel(edges: FPtr, ne: Int32, n: Int32, adj: IPtr, bad: IPtr):
    var t = _tid()
    if t < Int(ne):
        var r = Int(edges[unsafe_offset=2 * t])
        var c = Int(edges[unsafe_offset=2 * t + 1])
        var N = Int(n)
        if r < 0 or r >= N or c < 0 or c >= N:
            bad[unsafe_offset=0] = 1
            return
        if r != c:
            adj[unsafe_offset=r * N + c] = 1
            adj[unsafe_offset=c * N + r] = 1


def agc_prop_kernel(adj: IPtr, n: Int32, lab: IPtr, changed: IPtr):
    """Min-label propagation with a shortcut: labels only fall and stay
    labels of the same component, so the fixed point (every vertex labelled
    by its component's lowest vertex) is reached in any interleaving."""
    var v = _tid()
    var N = Int(n)
    if v < N:
        var m = lab[unsafe_offset=v]
        for u in range(N):
            if adj[unsafe_offset=v * N + u] != 0:
                var l = lab[unsafe_offset=u]
                if l < m:
                    m = l
        var j = lab[unsafe_offset=Int(m)]
        if j < m:
            m = j
        if m < lab[unsafe_offset=v]:
            lab[unsafe_offset=v] = m
            changed[unsafe_offset=0] = 1


def agc_root_kernel(lab: IPtr, n: Int32, isroot: IPtr):
    var v = _tid()
    if v < Int(n):
        isroot[unsafe_offset=v] = 1 if Int(lab[unsafe_offset=v]) == v else 0


def agc_comp_kernel(lab: IPtr, cid: IPtr, n: Int32, comp: IPtr):
    var v = _tid()
    if v < Int(n):
        comp[unsafe_offset=v] = cid[unsafe_offset=Int(lab[unsafe_offset=v])]


def agc_start_kernel(isroot: IPtr, cid: IPtr, comp: IPtr, n: Int32, start: IPtr):
    var v = _tid()
    if v < Int(n) and isroot[unsafe_offset=v] != 0:
        var c = cid[unsafe_offset=v]
        var s = 0
        for u in range(Int(n)):
            if comp[unsafe_offset=u] < c:
                s += 1
        start[unsafe_offset=Int(c)] = Int32(s)


def agc_members_kernel(comp: IPtr, start: IPtr, n: Int32, members: IPtr):
    var a = _tid()
    if a < Int(n):
        var c = comp[unsafe_offset=a]
        var p = 0
        for u in range(a):
            if comp[unsafe_offset=u] == c:
                p += 1
        members[unsafe_offset=Int(start[unsafe_offset=Int(c)]) + p] = Int32(a)


@always_inline
def _comp_size(start: IPtr, c: Int, C: Int, n: Int) -> Int:
    var e = Int(start[unsafe_offset=c + 1]) if c + 1 < C else n
    return e - Int(start[unsafe_offset=c])


def agc_rowbest_kernel(
    dm: FPtr, comp: IPtr, start: IPtr, members: IPtr, n: Int32, C: Int32, c0: Int32, cc: Int32, ward: Int32,
    rowbest: UPtr,
):
    """rowbest[a, j] = the min key of (dissimilarity, a * n + b) over b in
    component c0 + j, for a component below a's (else none)."""
    var t = _tid()
    var N = Int(n)
    var CC = Int(cc)
    if t >= N * CC:
        return
    var a = t // CC
    var cj = Int(c0) + t % CC
    var r = KEY_NONE
    if cj < Int(comp[unsafe_offset=a]):
        var s0 = Int(start[unsafe_offset=cj])
        var sz = _comp_size(start, cj, Int(C), N)
        for q in range(sz):
            var b = Int(members[unsafe_offset=s0 + q])
            var v = dm[unsafe_offset=a * N + b]
            if ward != 0:
                v = identical_sqrt(v)
            r = min(r, order_key(v, a * N + b))
    rowbest[unsafe_offset=t] = r


def agc_join_kernel(
    rowbest: UPtr, comp: IPtr, start: IPtr, members: IPtr, n: Int32, C: Int32, c0: Int32, cc: Int32, adj: IPtr
):
    """For component pair (ci, c0 + j), j below ci: the closest pair over the
    rows of ci becomes an edge."""
    var t = _tid()
    var N = Int(n)
    var CC = Int(cc)
    if t >= Int(C) * CC:
        return
    var ci = t // CC
    var jl = t % CC
    if Int(c0) + jl >= ci:
        return
    var s0 = Int(start[unsafe_offset=ci])
    var sz = _comp_size(start, ci, Int(C), N)
    var r = KEY_NONE
    for q in range(sz):
        var a = Int(members[unsafe_offset=s0 + q])
        r = min(r, rowbest[unsafe_offset=a * CC + jl])
    if r == KEY_NONE:
        return
    var low = Int(UInt32(r & UInt64(0xFFFFFFFF)))
    var a = low // N
    var b = low % N
    adj[unsafe_offset=a * N + b] = 1
    adj[unsafe_offset=b * N + a] = 1
