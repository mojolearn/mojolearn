# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FlowSOM's device kernels (lane flowsom-1, 2026-11-29): one thread per cell of each body in
x_cluster/flowsom_bodies.mojo; a sum over the rows is a part kernel and a fold kernel over the fixed chunks of the
host column (`hm_parts`). Three kernels are ONE block looping over steps that are sequential by their algorithm
(the online SOM's draws, Prim's tree, the power iteration of the PCA initialization), each step's units split over
the block's threads; every pick is the block minimum of `order_key`, so the words are the host column's serial
scan. Only the GPU binding imports this file (x_cluster/device_ops.mojo `DeviceOps.fs_*` launch them)."""
from std.memory import stack_allocation
from core.block_barrier import team_barrier as _fs_barrier
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.memory import AddressSpace
from checks.numerics import ftz, identical_sqrt
from x_cluster.bodies import FPtr, IPtr
from x_cluster.post_bodies import KEY_NONE, order_key
from x_cluster.flowsom_bodies import (
    FS_PCA_ITERS, fs_draw, fs_dist, fs_key_index, fs_assign_row, fs_scale_cell, fs_grid_cell, fs_hood, fs_sched,
    fs_online_update, fs_sums_part, fs_fold_cell, fs_batch_cell, fs_colsum_part, fs_cov_part, fs_scaled_fold_cell,
    fs_matvec_row, fs_normalize_cell, fs_deflate_cell, fs_dot, fs_max_diag, fs_sign_index, fs_pca_code_cell, fs_prim_relax, fs_mst_key_a, fs_mst_key_b, fs_depth_cell,
    fs_hops_cell, fs_cc_sample_rep, fs_cc_dist_cell, fs_cc_consensus_cell, fs_gather_cell, fs_cc_merge_init,
    fs_cc_row_key, fs_cc_merge_update, fs_cc_merge_sizes, fs_cc_merge_relabel, fs_spread_row,
)

#: threads of the one-block kernels (a power of two: the block minimum halves it)
comptime FS_TPB = 256


from core.launch_words import launch_tid as _fs_tid


@always_inline
def _fs_block_min(red: Pointer[UInt64, MutUntrackedOrigin, address_space=AddressSpace.SHARED],
                  mine: UInt64) -> UInt64:
    """The block's minimum key (every thread gets it): an exact minimum, so any tree order gives the same word."""
    var tid = Int(thread_idx.x)
    red[unsafe_offset=tid] = mine
    _fs_barrier()
    var off = FS_TPB // 2
    while off > 0:
        if tid < off:
            red[unsafe_offset=tid] = min(red[unsafe_offset=tid], red[unsafe_offset=tid + off])
        _fs_barrier()
        off //= 2
    var r = red[unsafe_offset=0]
    _fs_barrier()
    return r


def fs_scale_kernel(src: FPtr, d: Int32, w: FPtr, divide: Int32, dst: FPtr, total: Int32):
    var t = _fs_tid()
    if t < Int(total):
        fs_scale_cell(src, Int(d), w, divide != 0, dst, t)


def fs_grid_kernel(xdim: Int32, m: Int32, dst: FPtr):
    var t = _fs_tid()
    if t < Int(m) * Int(m):
        fs_grid_cell(Int(xdim), Int(m), dst, t)


def fs_online_kernel(
    x: FPtr, n: Int32, d: Int32, codes: FPtr, m: Int32, nhbr: FPtr, distf: Int32, gauss: Int32, s0: Int64,
    s1: Int64, niter: Int64, seed: UInt64, a0: Float32, a1: Float32, r0: Float32, r1: Float32,
):
    """ONE block: steps [s0, s1) in order. A thread owns the codes t, t + FS_TPB, ...: it computes their distances
    to the step's row and moves them; only the nearest code's key crosses threads (`_fs_block_min`)."""
    var red = stack_allocation[FS_TPB, UInt64, address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var N = Int(n)
    var D = Int(d)
    var M = Int(m)
    var F = Int(distf)
    var g = gauss != 0
    var total = Int(niter)
    for s in range(Int(s0), Int(s1)):
        var i = fs_draw(seed, s, N)
        var mine = KEY_NONE
        for j in range(t, M, FS_TPB):
            var k = order_key(fs_dist(x, i, codes, j, D, F), j)
            if k < mine:
                mine = k
        var near = fs_key_index(_fs_block_min(red, mine))
        var alpha = fs_sched(a0, a1, s, total)
        var thr = fs_sched(r0, r1, s, total)
        for j in range(t, M, FS_TPB):
            fs_online_update(x, i, codes, j, D, fs_hood(nhbr[unsafe_offset=near * M + j], thr, g), alpha)


def fs_assign_kernel(
    x: FPtr, n: Int32, d: Int32, codes: FPtr, m: Int32, distf: Int32, labels: IPtr, dist: FPtr, report: Int32
):
    var t = _fs_tid()
    if t < Int(n):
        fs_assign_row(x, Int(d), codes, Int(m), Int(distf), labels, dist, report != 0, t)


#: rows of a block of `fs_spread_kernel`
comptime FS_SPREAD_PER = FS_TPB * 4


def fs_spread_kernel(
    x: FPtr, n: Int32, d: Int32, first: Int32, step: Int32, near: FPtr, part: MutPointer[UInt64, MutAnyOrigin],
    nb: Int32, picks: IPtr,
):
    """Step `step` of the well-spread rows (`fs_spread_row`), one launch a step: the pick (`first` at step 0, else the lowest
    of the keys the last step's blocks left in `part`) into picks[step], every row's distance to the picks, and each
    block's lowest key for the next step, in the other half of `part` (2 nb words)."""
    var red = stack_allocation[FS_TPB, UInt64, address_space = AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    var b = Int(block_idx.x)
    var s = Int(step)
    var NB = Int(nb)
    var point = Int(first)
    if s > 0:
        var r = KEY_NONE
        for q in range(tid, NB, FS_TPB):  # (the block shares the keys out: a thread read all of them)
            r = min(r, part[unsafe_offset=((s - 1) & 1) * NB + q])
        point = fs_key_index(_fs_block_min(red, r))
    if b == 0 and tid == 0:
        picks[unsafe_offset=s] = Int32(point)
    var mine = KEY_NONE
    for i in range(b * FS_SPREAD_PER + tid, min((b + 1) * FS_SPREAD_PER, Int(n)), FS_TPB):
        mine = min(mine, fs_spread_row(x, Int(d), point, s == 0, near, i))
    var low = _fs_block_min(red, mine)
    if tid == 0:
        part[unsafe_offset=(s & 1) * NB + b] = low


def fs_sums_part_kernel(x: FPtr, n: Int32, d: Int32, labels: IPtr, m: Int32, np: Int32, parts: FPtr):
    var t = _fs_tid()
    if t < Int(np) * (Int(d) + 1):
        fs_sums_part(x, Int(n), Int(d), labels, Int(m), Int(np), parts, t)


def fs_fold_kernel(parts: FPtr, outs: Int32, np: Int32, dst: FPtr):
    var t = _fs_tid()
    if t < Int(outs):
        fs_fold_cell(parts, Int(outs), Int(np), dst, t)


def fs_batch_kernel(sums: FPtr, m: Int32, d: Int32, nhbr: FPtr, thr: Float32, gauss: Int32, codes: FPtr):
    var t = _fs_tid()
    if t < Int(m) * Int(d):
        fs_batch_cell(sums, Int(m), Int(d), nhbr, thr, gauss != 0, codes, t)


def fs_colsum_part_kernel(x: FPtr, n: Int32, d: Int32, np: Int32, parts: FPtr):
    var t = _fs_tid()
    if t < Int(np) * Int(d):
        fs_colsum_part(x, Int(n), Int(d), Int(np), parts, t)


def fs_cov_part_kernel(x: FPtr, n: Int32, d: Int32, mean: FPtr, np: Int32, parts: FPtr):
    var t = _fs_tid()
    if t < Int(np) * Int(d) * Int(d):
        fs_cov_part(x, Int(n), Int(d), mean, Int(np), parts, t)


def fs_scaled_fold_kernel(parts: FPtr, outs: Int32, np: Int32, div: Float32, dst: FPtr):
    var t = _fs_tid()
    if t < Int(outs):
        fs_scaled_fold_cell(parts, Int(outs), Int(np), div, dst, t)


def fs_pca_kernel(cov: FPtr, mean: FPtr, d: Int32, xdim: Int32, ydim: Int32, work: FPtr, codes: FPtr):
    """ONE block: the two leading axes of cov by FS_PCA_ITERS power iterations each (the rows of every product
    over the threads; each norm, eigenvalue and sign one serial fold by thread 0, the host column's), then the grid.
    work = [a (d x d) | v (d) | y (d) | v1 (d) | v2 (d) | scalars (8)]."""
    var t = Int(thread_idx.x)
    var D = Int(d)
    var a = work
    var v = work.unsafe_offset(D * D)
    var y = v.unsafe_offset(D)
    var v1 = y.unsafe_offset(D)
    var v2 = v1.unsafe_offset(D)
    var sc = v2.unsafe_offset(D)
    for q in range(t, D * D, FS_TPB):
        a[unsafe_offset=q] = cov[unsafe_offset=q]
    _fs_barrier()
    for axis in range(2):
        if t == 0:
            var r0 = fs_max_diag(a, D)
            for q in range(D):
                v[unsafe_offset=q] = Float32(1) if q == r0 else Float32(0)
        _fs_barrier()
        for _ in range(FS_PCA_ITERS):
            for r in range(t, D, FS_TPB):
                fs_matvec_row(a, D, v, y, r)
            _fs_barrier()
            if t == 0:
                sc[unsafe_offset=0] = ftz(identical_sqrt(fs_dot(y, y, D)))
            _fs_barrier()
            var nrm = sc[unsafe_offset=0]
            if nrm > Float32(0):
                for r in range(t, D, FS_TPB):
                    fs_normalize_cell(y, nrm, v, r)
            _fs_barrier()
        if t == 0:
            var si = fs_sign_index(v, D)
            var flip = v[unsafe_offset=si] < Float32(0)
            for q in range(D):
                if flip:
                    v[unsafe_offset=q] = -v[unsafe_offset=q]
            for r in range(D):
                fs_matvec_row(a, D, v, y, r)
            var lam = fs_dot(v, y, D)
            sc[unsafe_offset=1 + axis] = lam if lam > Float32(0) else Float32(0)
            # Store through a branch, never a pointer select: `v1 if axis == 0 else v2` compiled on Metal to a
            # pointer whose accesses miss (autograd/ops.mojo _ld_right), so the Apple GPU alone placed the SOM grid
            # from stale axes (x-cluster-som pcodes / plabels; lane diverge-metal-1). The same words everywhere.
            if axis == 0:
                for q in range(D):
                    v1[unsafe_offset=q] = v[unsafe_offset=q]
            else:
                for q in range(D):
                    v2[unsafe_offset=q] = v[unsafe_offset=q]
        _fs_barrier()
        if axis == 0:
            var lam1 = sc[unsafe_offset=1]
            for q in range(t, D * D, FS_TPB):
                fs_deflate_cell(a, D, lam1, v1, q)
            _fs_barrier()
    var s1 = ftz(identical_sqrt(sc[unsafe_offset=1]))
    var s2 = ftz(identical_sqrt(sc[unsafe_offset=2]))
    var X = Int(xdim)
    var Y = Int(ydim)
    for q in range(t, X * Y * D, FS_TPB):
        fs_pca_code_cell(mean, v1, v2, s1, s2, X, Y, D, codes, q)


def fs_mst_kernel(codes: FPtr, m: Int32, d: Int32, parent: IPtr, order: IPtr, key: FPtr, intree: IPtr):
    """ONE block: Prim's tree from node 0. A thread owns the nodes t, t + FS_TPB, ... (their key, parent and
    membership); each step's node is the candidate whose edge to the tree comes first in THE MST order (lane w530-t7:
    the block minimum of `fs_mst_key_a`, then among its ties of `fs_mst_key_b`; two exact minima, so any tree order
    gives the same node), relaxed by `fs_prim_relax`."""
    var red = stack_allocation[FS_TPB, UInt64, address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var M = Int(m)
    var D = Int(d)
    var inf = Float32.MAX * Float32(2)
    for v in range(t, M, FS_TPB):
        key[unsafe_offset=v] = Float32(0) if v == 0 else inf
        parent[unsafe_offset=v] = Int32(-1)
        intree[unsafe_offset=v] = 0
    _fs_barrier()
    for step in range(M):
        var mine = KEY_NONE
        for v in range(t, M, FS_TPB):
            if intree[unsafe_offset=v] == 0:
                var k = fs_mst_key_a(key, parent, v)
                if k < mine:
                    mine = k
        var best_a = _fs_block_min(red, mine)
        var mine_b = KEY_NONE
        for v in range(t, M, FS_TPB):
            if intree[unsafe_offset=v] == 0 and fs_mst_key_a(key, parent, v) == best_a:
                var k = fs_mst_key_b(parent, v)
                if k < mine_b:
                    mine_b = k
        var u = fs_key_index(_fs_block_min(red, mine_b))
        if t == 0:
            order[unsafe_offset=step] = Int32(u)
        if u % FS_TPB == t:
            intree[unsafe_offset=u] = 1
        _fs_barrier()
        for v in range(t, M, FS_TPB):
            if v != u:
                fs_prim_relax(codes, D, u, key, parent, intree, v)
        _fs_barrier()


def fs_depth_kernel(parent: IPtr, m: Int32, depth: IPtr):
    var t = _fs_tid()
    if t < Int(m):
        fs_depth_cell(parent, Int(m), depth, t)


def fs_hops_kernel(parent: IPtr, depth: IPtr, m: Int32, dst: FPtr):
    var t = _fs_tid()
    if t < Int(m) * Int(m):
        fs_hops_cell(parent, depth, Int(m), dst, t)


def fs_cc_sample_kernel(m: Int32, ms: Int32, reps: Int32, seed: UInt64, idx: IPtr, pos: IPtr, perm: IPtr):
    var t = _fs_tid()
    if t < Int(reps):
        fs_cc_sample_rep(Int(m), Int(ms), seed, idx, pos, perm, t)


def fs_cc_dist_kernel(codes: FPtr, d: Int32, idx: IPtr, ms: Int32, reps: Int32, squared: Int32, dm: FPtr):
    var t = _fs_tid()
    if t < Int(reps) * Int(ms) * Int(ms):
        fs_cc_dist_cell(codes, Int(d), idx, Int(ms), squared != 0, dm, t)


def fs_cc_merge_kernel[LINK: Int](dm: FPtr, ms: Int32, k: Int32, reps: Int32, lab: IPtr, size: FPtr):
    """ONE BLOCK PER REPETITION (grid = reps, FS_TPB threads; lane devices-gaps-b, 2026-11-29: it was one thread per
    repetition walking every merge's ms^2 pairs alone): `fs_cc_merge_rep`'s merges in order, each one's rows (the
    pick: the block minimum of `fs_cc_row_key`, the host column's serial first minimum) and columns (the
    Lance-Williams rows, the relabel) split over the block's threads. The same pieces as the host column, so the
    same words."""
    var red = stack_allocation[FS_TPB, UInt64, address_space = AddressSpace.SHARED]()
    var h = Int(block_idx.x)
    var t = Int(thread_idx.x)
    if h >= Int(reps):
        return
    var M = Int(ms)
    var base = h * M * M
    var lb = h * M
    for a in range(t, M, FS_TPB):
        fs_cc_merge_init(lab, size, lb, a)
    _fs_barrier()
    for _ in range(M - Int(k)):
        var mine = KEY_NONE
        for i in range(t, M, FS_TPB):
            var r = fs_cc_row_key(dm, M, size, lb, base, i)
            if r < mine:
                mine = r
        var best = _fs_block_min(red, mine)
        if best == KEY_NONE:
            return
        var pair = fs_key_index(best)
        var bi = pair // M
        var bj = pair - bi * M
        var na = size[unsafe_offset=lb + bi]
        var nb = size[unsafe_offset=lb + bj]
        for q in range(t, M, FS_TPB):
            fs_cc_merge_update[LINK](dm, M, size, lb, base, bi, bj, na, nb, q)
        for q in range(t, M, FS_TPB):
            fs_cc_merge_relabel(lab, lb, bi, bj, q)
        # every thread read na, nb and the live sizes above before the sizes change
        _fs_barrier()
        if t == 0:
            fs_cc_merge_sizes(size, lb, bi, bj, na, nb)
        _fs_barrier()


def fs_cc_consensus_kernel(pos: IPtr, lab: IPtr, reps: Int32, ms: Int32, m: Int32, cons: FPtr, dist: FPtr):
    var t = _fs_tid()
    if t < Int(m) * Int(m):
        fs_cc_consensus_cell(pos, lab, Int(reps), Int(ms), Int(m), cons, dist, t)


def fs_gather_kernel(src: IPtr, idx: IPtr, n: Int32, dst: IPtr):
    var t = _fs_tid()
    if t < Int(n):
        fs_gather_cell(src, idx, dst, t)
