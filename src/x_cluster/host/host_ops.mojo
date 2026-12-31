# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into the CPU host binding _mojolearn_x_cluster_host.
"""THE CLUSTER LANE'S HOST COLUMN (lane/algos-cluster): `ClusterOps` on the
CPU. HOST ONLY: no `std.gpu`, no `max.gpu`, no DeviceContext. Each primitive
walks the SAME `x_cluster/bodies.mojo` body as the device kernel, over the
same indices, so the arithmetic of the two columns is one source.

THE FAULT ARMS of this file's folds are patches under x_cluster/checks/sabotage/ (5104_meanshift_fold,
5106_host_ap_colfold, 5108_host_gauss_fold); the distances are distance_cells.mojo's (lane w530-t3), faulted by its own.

THE THREAD SPLIT (lane cluster-cpu, 2026-09-28). Every primitive walks
independent indices: each index writes only its own output cells and reads
inputs no other index writes in the same primitive. `host_cells` splits the
index range into contiguous tasks (`cluster/host/host_cells.mojo`: the
caller's floating-point environment, DEVIATION 5900). An index's arithmetic is the serial walk's, in
the same order, so the bits are the same at every thread count; it is not a
numeric row."""
from std.builtin.sort import sort
from std.memory import bitcast, unsafe_memcpy

from checks.numerics import ftz, identical_div, identical_mul
from x_cluster.minibatch_cells import mb_center_update, mb_wdraw_cell
from x_cluster.minibatch_cells import MB_CUM_RUN, mb_cum_base_cell, mb_cum_run_cell, mb_cum_runs, mb_cum_word
from x_cluster.optics_xi_cells import optics_xi_host
from x_cluster.host.spectral_df64_host import cluster_qr_df64_host, discretize_df64_host
from x_decomp.host_cells import ftz_v, host_cells, mul_v
from neighbors.impl.distance.detail.distance_cells import l2_unexp_core_v  # lane w530-t3: the one distance body
from neighbors.impl.distance.detail.distance_cells import sqeuclidean_rows  # lane w530-t4: the body, not the deleted wrapper
from x_cluster.host.moments_gemm import gemm_fold_cov, gemm_fold_means

from x_cluster.bodies import (
    FPtr,
    splitmix_at,
    IPtr,
    argmax_row,
    exp_cell,
    gauss_q_cell,
    nk_cell,
    nk_levels_cell,
    IDN_BGMM_NK_LEVELS,
    pdist_cell,
    METRIC_EUCLIDEAN, METRIC_MANHATTAN, METRIC_CHEBYSHEV, METRIC_MINKOWSKI, METRIC_COSINE,
    METRIC_PAIR, METRIC_PAIR_END, metric_pair_served,
    nearest_mask_row,
    resp_row,
    ap_availability_col,
    ap_exemplar_cell,
    ap_noise_cell,
    ap_responsibility_row,
    meanshift_seed,
    SplitMix64,
    sqrt_cell,
    sqrt_within_cell,
    core_tie_cell,
    flush_cell,
    tree_descend,
)
from cluster.host.kmeans_oracle import host_kmeans_fit, host_spread_squares
from core.host_predict_threads import host_list_ptr
from core.hostptr import read_f32, read_i32
from core.step_words import StepInt32s
from cluster.impl.kmeans_params import METRIC_L2_EXPANDED
from x_cluster.ops import ClusterOps
from x_cluster.harmony_bodies import (
    hm_codes_cell, hm_rownorm_row, hm_count_part, hm_count_fold, hm_scale_row, hm_eo_part, hm_eo_fold,
    hm_block_eo_fold, hm_block_r_cell, hm_objective_row, hm_ridge_a_part,
    hm_ridge_a_fold, hm_ridge_rhs_part, hm_ridge_rhs_fold, hm_chol_block, hm_solve_cell, hm_correct_cell, hm_parts,
    hm_chunk,
    hm_reference_cell,
)
from x_cluster.bgmm_device import bgmm_host_step
from x_cluster.vq_bodies import vq_mean_cell, vq_square_part, vq_spread_cell  # lane w780
# FlowSOM (lane flowsom-1, 2026-11-29): the bodies of the HostOps.fs_* methods
from checks.numerics import identical_sqrt
from x_cluster.bodies import LINK_WARD, LINK_COMPLETE, LINK_AVERAGE, LINK_SINGLE
from x_cluster.tree_bodies import (
    TREE_WALK_SIZE, TREE_WALK_MAX, TREE_WALK_STATS, tree_walk_cell, tree_order_cell, tree_cophenet_cell, tree_tour_cell,
    tree_flat_key_cell, tree_flat_label_cell, tree_node_size, tree_cut_key_cell, olo_reach_cell, olo_cost_cell,
    olo_end_cell, olo_left, olo_pairs, olo_trace, tree_change_cell, tree_leader_key_cell, tree_leader_cell,
    _height_key, merge_falls_cell, merge_label, merge_row_cell,
)
from x_cluster.post_bodies import KEY_NONE, order_key
from x_cluster.flowsom_bodies import (
    FS_PCA_ITERS, fs_draw, fs_nearest, fs_key_index, fs_assign_row, fs_scale_cell, fs_grid_cell, fs_hood, fs_sched,
    fs_online_update, fs_sums_part, fs_fold_cell, fs_batch_cell, fs_colsum_part, fs_cov_part, fs_scaled_fold_cell,
    fs_matvec_row, fs_normalize_cell, fs_deflate_cell, fs_dot, fs_max_diag, fs_sign_index, fs_pca_code_cell,
    fs_prim_relax, fs_mst_key_a, fs_mst_key_b, fs_depth_cell, fs_hops_cell, fs_cc_sample_rep, fs_cc_dist_cell,
    fs_cc_merge_rep,
    fs_cc_consensus_cell, fs_gather_cell, fs_sums_chunks, fs_spread_row,
)
from cluster.plus_plus_cells import (  # lane w520-s3a: the float-float fold's cells (was x_cluster/post_bodies.mojo)
    FM_MIN, FM_PROD, FM_SQDIFF, FM_VAL, FM_WMIN, FOLD_CHUNK, ff_chunk_host, ff_col_fold_host, ff_fold_host,
    ff_mean_cell, ff_of_f64, ff_to_f64, kpp_draw_search_host, kpp_choose_host, kpp_pot0_host,
)
from core.pinned_scalar import pk_s as center_cell  # the centered word: one flushed difference of flushed words
from x_cluster.post_bodies import (
    bin_key,
    bin_value,
    center_greater,
    first_equal_cell,
    optics_relax_cell,
    rand_resp_row,
    single_walk_cell,
)

#: Rows per task in one step of the single-linkage walk.
comptime WALK_CHUNK = 2048
#: Cells per vector in the host moments.
comptime MOMENTS_W = 8
#: Covariance rows per host task.
comptime COV_AB = 4
#: Rows per vector in the host Mahalanobis squares.
comptime GAUSS_W = 8
#: Columns per vector in the host availability update.
comptime AP_W = 8
#: Pairs per vector in the host squared distances.
comptime DIST_W = 8
#: Floats of padding around a task's scratch block (two 64-byte lines).
comptime SCRATCH_PAD = 32



def _feature_major(pb: FPtr, nb: Int, d: Int) -> List[Float32]:
    """`bt[f * (nb + DIST_W) + j] = ftz(b[j, f])`, zero-padded by DIST_W."""
    var mp = nb + DIST_W
    var bt = List[Float32](length=d * mp if d > 0 else 1, fill=Float32(0))
    for j in range(nb):
        for f in range(d):
            bt[f * mp + j] = ftz(pb[unsafe_offset=j * d + f])
    return bt^


@always_inline
def _sq_dists8(pa: FPtr, i: Int, d: Int, btp: FPtr, mp: Int, j0: Int) -> SIMD[DType.float32, DIST_W]:
    """distance_cells.mojo `sqeuclidean_rows(a, i * d, b, j * d, d)` for j = j0 .. j0+7, one per lane: its step lane by lane
    (`l2_unexp_core_v`: `t = ftz(a - b)`, `acc = ftz(fma(t, t, acc))`, lane w530-t3), features ascending; `bt` holds
    the flushed operands."""
    var acc = SIMD[DType.float32, DIST_W](0)
    for f in range(d):
        var av = SIMD[DType.float32, DIST_W](ftz(pa[unsafe_offset=i * d + f]))
        acc = l2_unexp_core_v[DIST_W](acc, av, (btp.unsafe_offset(f * mp).unsafe_offset(j0)).unsafe_load[width=DIST_W]())
    return acc


def _select_u32(mut a: List[UInt32], kk: Int) -> UInt32:
    """The kk-th smallest (0-based) of `a` (reordered in place): quickselect
    with a middle pivot and a three-way partition."""
    var lo = 0
    var hi = len(a) - 1
    while lo < hi:
        var pivot = a[lo + (hi - lo) // 2]
        var lt = lo
        var i = lo
        var gt = hi
        while i <= gt:
            var v = a[i]
            if v < pivot:
                a[i] = a[lt]
                a[lt] = v
                lt += 1
                i += 1
            elif v > pivot:
                a[i] = a[gt]
                a[gt] = v
                gt -= 1
            else:
                i += 1
        if kk < lt:
            hi = lt - 1
        elif kk > gt:
            lo = gt + 1
        else:
            return pivot
    return a[lo]


struct HostOps(ClusterOps):
    var f: List[List[Float32]]
    var i: List[List[Int32]]

    def __init__(out self):
        self.f = List[List[Float32]]()
        self.i = List[List[Int32]]()

    def _fp(mut self, slot: Int) -> FPtr:
        return self.f[slot].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def _ip(mut self, slot: Int) -> IPtr:
        return self.i[slot].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def put(mut self, v: List[Float32]) raises -> Int:
        var c = v.copy()
        if len(c) == 0:
            c.append(Float32(0))
        self.f.append(c^)
        return len(self.f) - 1

    def put_i(mut self, v: List[Int32]) raises -> Int:
        var c = v.copy()
        if len(c) == 0:
            c.append(Int32(0))
        self.i.append(c^)
        return len(self.i) - 1

    def zeros(mut self, n: Int) raises -> Int:
        return self.put(List[Float32](length=n, fill=Float32(0)))

    def zeros_i(mut self, n: Int) raises -> Int:
        return self.put_i(List[Int32](length=n, fill=Int32(0)))

    def get(mut self, slot: Int, n: Int) raises -> List[Float32]:
        if n > len(self.f[slot]):
            raise Error("x_cluster host: get of " + String(n) + " values from a slot of " + String(len(self.f[slot])))
        var out = List[Float32](length=n, fill=Float32(0))
        unsafe_memcpy(dest=out.unsafe_ptr(), src=self.f[slot].unsafe_ptr(), count=n)
        return out^

    def emit(mut self, slot: Int, n: Int, word: Int) raises:
        raise Error("x_cluster host: the host column makes no hand-off slot")

    def emit_i(mut self, slot: Int, n: Int, word: Int) raises:
        raise Error("x_cluster host: the host column makes no hand-off slot")

    def leave_to(mut self, word: Int):
        pass

    def leave_i(mut self, slot: Int, n: Int) raises:
        pass

    def leave_rows(mut self, n: Int, each: Bool) raises:
        pass

    def left(self) -> Bool:
        return False

    def get_i(mut self, slot: Int, n: Int) raises -> List[Int32]:
        if n > len(self.i[slot]):
            raise Error("x_cluster host: get_i of " + String(n) + " values from a slot of " + String(len(self.i[slot])))
        var out = List[Int32](length=n, fill=Int32(0))
        unsafe_memcpy(dest=out.unsafe_ptr(), src=self.i[slot].unsafe_ptr(), count=n)
        return out^

    def gets(mut self, slots: List[Int], ns: List[Int]) raises -> List[List[Float32]]:
        var outs = List[List[Float32]](capacity=len(slots))
        for q in range(len(slots)):
            outs.append(self.get(slots[q], ns[q]))
        return outs^

    def get_if(
        mut self, islot: Int, ni: Int, fslot: Int, nf: Int, mut oi: List[Int32], mut of: List[Float32]
    ) raises:
        oi = self.get_i(islot, ni)
        of = self.get(fslot, nf)

    def set(mut self, slot: Int, v: List[Float32]) raises:
        if len(v) > len(self.f[slot]):
            raise Error("x_cluster host: set of " + String(len(v)) + " values into a slot of " + String(len(self.f[slot])))
        unsafe_memcpy(dest=self._fp(slot), src=v.unsafe_ptr(), count=len(v))

    def sqdist(mut self, a: Int, na: Int, b: Int, nb: Int, d: Int, dst: Int) raises:
        var pa = self._fp(a)
        var pb = self._fp(b)
        var po = self._fp(dst)

        # Rows of `a` as tasks; DIST_W columns of `b` per vector (b
        # feature-major, flushed once): lane j is cell (i, j)'s own chain
        # (distance_cells.mojo `sqeuclidean_rows`).
        var bt = _feature_major(pb, nb, d)
        var btp = bt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var mp = nb + DIST_W

        def row(i: Int) {imm pa, imm btp, imm po, imm nb, imm d, imm mp}:
            var j0 = 0
            while j0 < nb:
                var acc = _sq_dists8(pa, i, d, btp, mp, j0)
                var lim = min(DIST_W, nb - j0)
                for l in range(lim):
                    po[unsafe_offset=i * nb + j0 + l] = acc[l]
                j0 += DIST_W

        host_cells(row, na, 3 * d * nb)
        _ = bt^

    def nearest(mut self, a: Int, na: Int, b: Int, nb: Int, d: Int, labels: Int, dist: Int) raises:
        var pa = self._fp(a)
        var pb = self._fp(b)
        var pl = self._ip(labels)
        var pd = self._fp(dist)

        # `bodies.nearest_row` with DIST_W candidate rows per vector: the
        # distances are each pair's own chain, then the argmin walks the
        # candidates in order under the strict `<` (the lowest index on a tie).
        var bt = _feature_major(pb, nb, d)
        var btp = bt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var mp = nb + DIST_W

        def row(i: Int) {imm pa, imm btp, imm pl, imm pd, imm nb, imm d, imm mp}:
            var best = Float32(0)
            var bi = 0
            var j0 = 0
            while j0 < nb:
                var acc = _sq_dists8(pa, i, d, btp, mp, j0)
                var lim = min(DIST_W, nb - j0)
                for l in range(lim):
                    var j = j0 + l
                    if j == 0 or acc[l] < best:
                        best = acc[l]
                        bi = j
                j0 += DIST_W
            pl[unsafe_offset=i] = Int32(bi)
            pd[unsafe_offset=i] = best

        host_cells(row, na, 3 * d * nb)
        _ = bt^

    def sqrt(mut self, x: Int, n: Int) raises:
        var px = self._fp(x)

        def body(t: Int) {imm px}:
            sqrt_cell(px, t)

        host_cells(body, n, 4)

    def sqrt_within(mut self, x: Int, n: Int, bound2: Float32) raises:
        var px = self._fp(x)

        def body(t: Int) {imm px, imm bound2}:
            sqrt_within_cell(px, bound2, t)

        host_cells(body, n, 4)

    def core_ties(mut self, dm: Int, n: Int, k: Int, max_eps: Float32, core: Int) raises:
        var pd = self._fp(dm)
        var pc = self._fp(core)

        def body(t: Int) {imm pd, imm pc, imm n, imm k, imm max_eps}:
            core_tie_cell(pd, n, k, max_eps, pc, t)

        host_cells(body, n, n)

    def settle(mut self) raises:
        # the host column's operations complete when they return
        pass

    def flush(mut self, x: Int, n: Int) raises:
        var px = self._fp(x)

        def body(t: Int) {imm px}:
            flush_cell(px, t)

        host_cells(body, n, 1)

    def kth(mut self, m: Int, n_rows: Int, n_cols: Int, k: Int, dst: Int) raises:
        var pm = self._fp(m)
        var po = self._fp(dst)

        # TOMBSTONE: the bisection for k outside 1..n_cols (bodies.kth_smallest_row; no caller passes such a k:
        # MeanShift's k = max(1, floor(quantile n)) with quantile 0.3, OPTICS's min_samples in [2, n], the
        # AffinityPropagation median's k in 1..m) deleted 2026-11-23 by lane/verify-gaps; recoverable at aecad68fb8.
        if k < 1 or k > n_cols:
            raise Error("x_cluster kth: k must lie in 1..n_cols")

        # The k-th smallest is ONE value, so any exact selection returns it:
        # the host selects over the row's magnitude bits (-0.0 as +0.0, the
        # body's order) instead of the body's 31 counting passes; a value
        # past +inf (a NaN) reads as +inf, where the body's bisection stops.
        def sel(t: Int) {imm pm, imm po, imm n_cols, imm k}:
            var buf = List[UInt32](length=n_cols, fill=UInt32(0))
            for j in range(n_cols):
                buf[j] = bitcast[DType.uint32](pm[unsafe_offset=t * n_cols + j]) & UInt32(0x7FFFFFFF)
            var v = _select_u32(buf, k - 1)
            if v > UInt32(0x7F800000):
                v = UInt32(0x7F800000)
            po[unsafe_offset=t] = bitcast[DType.float32](v)

        host_cells(sel, n_rows, 4 * n_cols)

    def meanshift(
        mut self, x: Int, n: Int, d: Int, bw2: Float32, stop: Float32, max_iter: Int,
        centers: Int, ns: Int, scratch: Int, intensity: Int, iters: Int,
    ) raises:
        var px = self._fp(x)
        var pc = self._fp(centers)
        var ps = self._fp(scratch)
        var pi = self._ip(intensity)
        var pt = self._ip(iters)

        def body(t: Int) {imm px, imm pc, imm ps, imm pi, imm pt, imm n, imm d, imm bw2, imm stop, imm max_iter}:
            meanshift_seed(px, n, d, bw2, stop, max_iter, pc, ps, pi, pt, t)

        host_cells(body, ns, 3 * n * d)

    def ap_r(mut self, s: Int, a: Int, r: Int, n: Int, damping: Float32) raises:
        var ps = self._fp(s)
        var pa = self._fp(a)
        var pr = self._fp(r)

        def body(t: Int) {imm ps, imm pa, imm pr, imm n, imm damping}:
            ap_responsibility_row(ps, pa, pr, n, damping, t)

        host_cells(body, n, 6 * n)

    def ap_a(mut self, r: Int, a: Int, n: Int, damping: Float32) raises:
        var pr = self._fp(r)
        var pa = self._fp(a)

        # EIGHT COLUMNS PER VECTOR: lane l is column k0 + l, its own chains
        # (`bodies.ap_availability_col`: colsum over i ascending, then each
        # cell's update), read along contiguous rows instead of one strided
        # walk per column. A ragged last group runs the body.
        var n_groups = n // AP_W

        def group(g: Int) {imm pr, imm pa, imm n, imm damping}:
            var k0 = g * AP_W
            var one_minus = ftz(Float32(1) - damping)
            var dv = SIMD[DType.float32, AP_W](damping)
            var om = SIMD[DType.float32, AP_W](one_minus)
            var zero = SIMD[DType.float32, AP_W](0)
            var kidx = SIMD[DType.int64, AP_W](0)
            comptime for l in range(AP_W):
                kidx[l] = Int64(k0 + l)
            var colsum = SIMD[DType.float32, AP_W](0)
            for i in range(n):
                var v = (pr.unsafe_offset(i * n).unsafe_offset(k0)).unsafe_load[width=AP_W]()
                var diag = kidx.eq(SIMD[DType.int64, AP_W](Int64(i)))
                var rp = (diag | v.gt(zero)).select(v, zero)
                colsum = ftz_v[AP_W](colsum + rp)
            for i in range(n):
                var v = (pr.unsafe_offset(i * n).unsafe_offset(k0)).unsafe_load[width=AP_W]()
                var diag = kidx.eq(SIMD[DType.int64, AP_W](Int64(i)))
                var rp = (diag | v.gt(zero)).select(v, zero)
                var nw = ftz_v[AP_W](colsum - rp)
                nw = ((~diag) & nw.gt(zero)).select(zero, nw)
                var old = (pa.unsafe_offset(i * n).unsafe_offset(k0)).unsafe_load[width=AP_W]()
                (pa.unsafe_offset(i * n).unsafe_offset(k0)).unsafe_store(ftz_v[AP_W](ftz_v[AP_W](mul_v[AP_W](old, dv)) + ftz_v[AP_W](mul_v[AP_W](nw, om))))

        host_cells(group, n_groups, 12 * n * AP_W)
        for t in range(n_groups * AP_W, n):
            ap_availability_col(pr, pa, n, damping, t)

    def ap_noise(mut self, s: Int, m: Int, seed: UInt64) raises:
        var ps = self._fp(s)
        for t in range(m):
            ap_noise_cell(ps, seed, t)

    def ap_e(mut self, a: Int, r: Int, n: Int, e: Int) raises:
        var pa = self._fp(a)
        var pr = self._fp(r)
        var pe = self._ip(e)

        def body(t: Int) {imm pa, imm pr, imm pe, imm n}:
            ap_exemplar_cell(pa, pr, n, pe, t)

        host_cells(body, n, 2)

    def descend(mut self, x: Int, n: Int, d: Int, centers: Int, nodes: Int, labels: Int) raises:
        var px = self._fp(x)
        var pc = self._fp(centers)
        var pn = self._ip(nodes)
        var pl = self._ip(labels)

        def body(t: Int) {imm px, imm pc, imm pn, imm pl, imm d}:
            tree_descend(px, d, pc, pn, pl, t)

        host_cells(body, n, 24 * d)

    def kmeans(
        mut self, x: List[Float32], n: Int, d: Int, k: Int, max_iter: Int, tol: Float64,
        seed: UInt64, n_init: Int, init: Int, mut centers: List[Float32], mut labels: List[Int32],
        weights: List[Float32] = List[Float32](),
    ) raises -> Float64:
        centers = List[Float32](length=k * d, fill=Float32(0))
        var lab = List[UInt32](length=n, fill=UInt32(0))
        var r = host_kmeans_fit(
            x, n, d, k, centers, lab, weights, len(weights), max_iter, tol, seed, n_init, init,
            METRIC_L2_EXPANDED,
        )
        labels = List[Int32](capacity=n)
        for t in range(n):
            labels.append(Int32(lab[t]))
        return r.inertia

    def kmeans_slot(
        mut self, xs: Int, n: Int, d: Int, k: Int, max_iter: Int, tol: Float64,
        seed: UInt64, n_init: Int, init: Int, mut centers: List[Float32], mut labels: List[Int32], ws: Int = -1,
    ) raises -> Float64:
        # the host slot's own words (the CPU column holds X on the host)
        var w = self.get(ws, n) if ws >= 0 else List[Float32]()
        return self.kmeans(self.get(xs, n * d), n, d, k, max_iter, tol, seed, n_init, init, centers, labels, w)

    def gather_rows(mut self, src: Int, d: Int, idx: Int, m: Int, dst: Int) raises:
        var ps = self._fp(src)
        var pi = self._ip(idx)
        var pd = self._fp(dst)
        for t in range(m):
            var r = Int(pi[unsafe_offset=t])
            for f in range(d):
                pd[unsafe_offset=t * d + f] = ps[unsafe_offset=r * d + f]

    def kmeans_rows(
        mut self, sub: Int, x: List[Float32], rows: List[Int], d: Int, k: Int, max_iter: Int,
        tol: Float64, seed: UInt64, n_init: Int, init: Int, mut centers: List[Float32],
        mut labels: List[Int32],
    ) raises -> Float64:
        # the gathered copy in slot `sub` (the same words a gather of `x`
        # gives), so `x` may be a placeholder (lane fix-c1-cluster: the
        # centered matrix lives in a slot under IDN_BISECT_DEVICE_CENTER)
        var g = List[Float32](length=len(rows) * d, fill=Float32(0))
        if len(rows) * d > 0:
            unsafe_memcpy(dest=g.unsafe_ptr(), src=self.f[sub].unsafe_ptr(), count=len(rows) * d)
        return self.kmeans(g, len(rows), d, k, max_iter, tol, seed, n_init, init, centers, labels)

    def shrink(mut self, slot: Int) raises:
        self.f[slot] = List[Float32](length=1, fill=Float32(0))

    def empty(mut self, n: Int) raises -> Int:
        return self.zeros(n)

    def lend(mut self, address: Int, n: Int, there: Bool) raises -> Int:
        if n <= 0:
            return self.zeros(1)
        self.f.append(read_f32(address, n))
        return len(self.f) - 1

    def lend_i(mut self, address: Int, n: Int, there: Bool) raises -> Int:
        if n <= 0:
            return self.zeros_i(1)
        self.i.append(read_i32(address, n))
        return len(self.i) - 1

    def at(mut self, slot: Int) -> Int:
        return Int(self.f[slot].unsafe_ptr())

    def at_i(mut self, slot: Int) -> Int:
        return Int(self.i[slot].unsafe_ptr())

    def gauss_q(mut self, x: Int, n: Int, d: Int, means: Int, pchol: Int, kc: Int, dst: Int) raises:
        var px = self._fp(x)
        var pm = self._fp(means)
        var pp = self._fp(pchol)
        var pd = self._fp(dst)

        # EIGHT ROWS PER VECTOR: lane l is cell (i0 + l, k), its own chains
        # (`bodies.gauss_q_cell`: y_j over a ascending, then the sum of y_j^2
        # over j ascending, the same flushes and pinned products). A block's
        # differences are formed once per component and reused across j.
        var n_blocks = n // GAUSS_W

        def block(bi: Int) {imm px, imm pm, imm pp, imm pd, imm d, imm kc}:
            var i0 = bi * GAUSS_W
            # padded per-task scratch (no cache line shared with another task)
            var dscr = List[SIMD[DType.float32, GAUSS_W]](length=d + 8, fill=SIMD[DType.float32, GAUSS_W](0))
            var diff = dscr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().unsafe_offset(4)
            for k in range(kc):
                for a in range(d):
                    var xv = SIMD[DType.float32, GAUSS_W](0)
                    comptime for l in range(GAUSS_W):
                        xv[l] = px[unsafe_offset=(i0 + l) * d + a]
                    diff[unsafe_offset=a] = ftz_v[GAUSS_W](ftz_v[GAUSS_W](xv) - SIMD[DType.float32, GAUSS_W](ftz(pm[unsafe_offset=k * d + a])))
                var acc = SIMD[DType.float32, GAUSS_W](0)
                for j in range(d):
                    var y = SIMD[DType.float32, GAUSS_W](0)
                    for a in range(j + 1):
                        var pv = SIMD[DType.float32, GAUSS_W](pp[unsafe_offset=k * d * d + a * d + j])
                        y = ftz_v[GAUSS_W](y + ftz_v[GAUSS_W](mul_v[GAUSS_W](diff[unsafe_offset=a], pv)))
                    acc = ftz_v[GAUSS_W](acc + ftz_v[GAUSS_W](mul_v[GAUSS_W](y, y)))
                comptime for l in range(GAUSS_W):
                    pd[unsafe_offset=(i0 + l) * kc + k] = acc[l]
            _ = dscr^

        host_cells(block, n_blocks, kc * d * d * 2)
        for t in range(n_blocks * GAUSS_W * kc, n * kc):
            gauss_q_cell(px, d, pm, pp, kc, pd, t)

    def resp(mut self, q: Int, c: Int, n: Int, kc: Int, lpn: Int) raises:
        var pq = self._fp(q)
        var pc = self._fp(c)
        var pl = self._fp(lpn)

        def body(t: Int) {imm pq, imm pc, imm pl, imm kc}:
            resp_row(pq, pc, kc, pl, t)

        host_cells(body, n, 40 * kc)

    def exp(mut self, src: Int, dst: Int, n: Int) raises:
        var ps = self._fp(src)
        var pd = self._fp(dst)

        def body(t: Int) {imm ps, imm pd}:
            exp_cell(ps, pd, t)

        host_cells(body, n, 30)

    # ---------------------------------------------------------------- Harmony (lane sc-stats-1, 2026-11-28)
    # The bodies of x_cluster/harmony_bodies.mojo over `host_cells`, one call per cell as the device's threads; a
    # sum over the cells is the part body then the fold body over the device's chunks (`hm_parts`), so the host
    # column folds in the device's order.

    def hm_codes(mut self, raw: Int, offsets: Int, n: Int, c: Int, dst: Int) raises:
        var pr_ = self._ip(raw)
        var po = self._ip(offsets)
        var pd = self._ip(dst)

        def body(t: Int) {imm pr_, imm po, imm pd, imm n, imm c}:
            hm_codes_cell(pr_, po, n, c, pd, t)

        host_cells(body, n, 3 * c)

    def hm_rownorm(mut self, src: Int, n: Int, d: Int, dst: Int) raises:
        var ps = self._fp(src)
        var pd = self._fp(dst)

        def body(t: Int) {imm ps, imm pd, imm d}:
            hm_rownorm_row(ps, pd, d, t)

        host_cells(body, n, 4 * d)

    def hm_counts(mut self, codes: Int, n: Int, c: Int, nb: Int, dst: Int, parts: Int) raises:
        var pc = self._ip(codes)
        var pd = self._fp(dst)
        var pp = self._fp(parts)
        var np = hm_parts(n, nb)
        var ln = hm_chunk(n, np)

        def body_p(t: Int) {imm pc, imm pp, imm n, imm c, imm nb, imm np}:
            hm_count_part(pc, n, c, nb, np, pp, t)

        host_cells(body_p, np * nb, 2 * ln * c)

        def body_f(t: Int) {imm pp, imm pd, imm nb, imm np}:
            hm_count_fold(pp, nb, np, pd, t)

        host_cells(body_f, nb, 2 * np)

    def hm_scale(mut self, dist: Int, n: Int, k: Int, sigma: Float32, dst: Int, normalize: Bool) raises:
        var px = self._fp(dist)
        var pd = self._fp(dst)

        def body(t: Int) {imm px, imm pd, imm k, imm sigma, imm normalize}:
            hm_scale_row(px, k, sigma, pd, normalize, t)

        host_cells(body, n, 40 * k)

    def hm_eo(
        mut self, r: Int, codes: Int, pr: Int, n: Int, k: Int, c: Int, nb: Int, e: Int, o: Int, parts: Int
    ) raises:
        var pr_ = self._fp(r)
        var pc = self._ip(codes)
        var pp = self._fp(pr)
        var pe = self._fp(e)
        var po = self._fp(o)
        var pq = self._fp(parts)
        var np = hm_parts(n, k * nb)
        var ln = hm_chunk(n, np)

        def body_p(t: Int) {imm pr_, imm pc, imm pq, imm n, imm k, imm c, imm nb, imm np}:
            hm_eo_part(pr_, pc, n, k, c, nb, 1, 0, 0, n, np, pq, t)

        host_cells(body_p, np * k * nb, 3 * ln * c)

        def body_f(t: Int) {imm pq, imm pp, imm pe, imm po, imm k, imm nb, imm np}:
            hm_eo_fold(pq, pp, k, nb, np, pe, po, t)

        host_cells(body_f, k * nb, 4 * np)

    def hm_block_eo(
        mut self, r: Int, codes: Int, pr: Int, n: Int, k: Int, c: Int, nb: Int, a: Int, c0: Int, lo: Int, hi: Int,
        sign: Float32, e: Int, o: Int, parts: Int,
    ) raises:
        var pr_ = self._fp(r)
        var pc = self._ip(codes)
        var pp = self._fp(pr)
        var pe = self._fp(e)
        var po = self._fp(o)
        var pq = self._fp(parts)
        var np = hm_parts(hi - lo, k * nb)
        var ln = hm_chunk(hi - lo, np)

        def body_p(t: Int) {imm pr_, imm pc, imm pq, imm n, imm k, imm c, imm nb, imm a, imm c0, imm lo, imm hi,
                            imm np}:
            hm_eo_part(pr_, pc, n, k, c, nb, a, c0, lo, hi, np, pq, t)

        host_cells(body_p, np * k * nb, 3 * ln * c)

        def body_f(t: Int) {imm pq, imm pp, imm pe, imm po, imm k, imm nb, imm np, imm sign}:
            hm_block_eo_fold(pq, pp, k, nb, np, sign, pe, po, t)

        host_cells(body_f, k * nb, 4 * np)

    def hm_block_r(
        mut self, sd: Int, e: Int, o: Int, codes: Int, theta: Int, n: Int, k: Int, c: Int, nb: Int, a: Int,
        c0: Int, lo: Int, hi: Int, r: Int,
    ) raises:
        var ps = self._fp(sd)
        var pe = self._fp(e)
        var po = self._fp(o)
        var pc = self._ip(codes)
        var pt = self._fp(theta)
        var pr_ = self._fp(r)

        def body(t: Int) {imm ps, imm pe, imm po, imm pc, imm pt, imm pr_, imm n, imm k, imm c, imm nb, imm a,
                          imm c0, imm lo}:
            hm_block_r_cell(ps, pe, po, pc, pt, n, k, c, nb, a, c0, lo, pr_, t)

        host_cells(body, hi - lo, 40 * k * c)

    def hm_objective_cells(
        mut self, r: Int, dist: Int, e: Int, o: Int, codes: Int, theta: Int, n: Int, k: Int, c: Int, nb: Int,
        sigma: Float32, dst: Int,
    ) raises:
        var pr_ = self._fp(r)
        var px = self._fp(dist)
        var pe = self._fp(e)
        var po = self._fp(o)
        var pc = self._ip(codes)
        var pt = self._fp(theta)
        var pd = self._fp(dst)

        def body(t: Int) {imm pr_, imm px, imm pe, imm po, imm pc, imm pt, imm pd, imm k, imm c, imm nb,
                          imm sigma}:
            hm_objective_row(pr_, px, pe, po, pc, pt, k, c, nb, sigma, pd, t)

        host_cells(body, n, 60 * k * c)

    def hm_ridge(
        mut self, r: Int, z: Int, codes: Int, lamb: Int, n: Int, k: Int, d: Int, c: Int, b1: Int, am: Int,
        rhs: Int, parts: Int,
    ) raises:
        var pr_ = self._fp(r)
        var pz = self._fp(z)
        var pc = self._ip(codes)
        var pl = self._fp(lamb)
        var pa = self._fp(am)
        var pb = self._fp(rhs)
        var pq = self._fp(parts)
        # one parts slot for both systems: each host_cells call returns when its work is done
        var npa = hm_parts(n, k * b1 * b1)
        var lna = hm_chunk(n, npa)

        def body_ap(t: Int) {imm pr_, imm pc, imm pq, imm n, imm k, imm c, imm b1, imm npa}:
            hm_ridge_a_part[False](pr_, pc, pc, n, k, c, b1, npa, pq, t)

        host_cells(body_ap, npa * k * b1 * b1, 4 * lna * c)

        def body_af(t: Int) {imm pq, imm pl, imm pa, imm k, imm b1, imm npa}:
            hm_ridge_a_fold(pq, pl, k, b1, npa, pa, t)

        host_cells(body_af, k * b1 * b1, 2 * npa)
        var npr = hm_parts(n, k * b1 * d)
        var lnr = hm_chunk(n, npr)

        def body_bp(t: Int) {imm pr_, imm pz, imm pc, imm pq, imm n, imm k, imm d, imm c, imm b1, imm npr}:
            hm_ridge_rhs_part[False](pr_, pz, pc, pc, n, k, d, c, b1, npr, pq, t)

        host_cells(body_bp, npr * k * b1 * d, 4 * lnr * c)

        def body_bf(t: Int) {imm pq, imm pb, imm k, imm d, imm b1, imm npr}:
            hm_ridge_rhs_fold(pq, k, d, b1, npr, pb, t)

        host_cells(body_bf, k * b1 * d, 2 * npr)

    def hm_reference(mut self, codes: Int, reflev: Int, n: Int, c: Int, moe: Int, refc: Int) raises:
        # lane flowsom-1: a fit given reference values only
        var pc = self._ip(codes)
        var pv = self._ip(reflev)
        var pm = self._ip(moe)
        var pf = self._ip(refc)

        def body(t: Int) {imm pc, imm pv, imm pm, imm pf, imm n, imm c}:
            hm_reference_cell(pc, pv, n, c, pm, pf, t)

        host_cells(body, n, 2 * c)

    def hm_ridge_ref(
        mut self, r: Int, z: Int, moe: Int, refc: Int, lamb: Int, n: Int, k: Int, d: Int, c: Int, b1: Int, am: Int,
        rhs: Int, parts: Int,
    ) raises:
        # lane flowsom-1: `hm_ridge` over the reference design (a fit given reference values only)
        var pr_ = self._fp(r)
        var pz = self._fp(z)
        var pc = self._ip(moe)
        var pf = self._ip(refc)
        var pl = self._fp(lamb)
        var pa = self._fp(am)
        var pb = self._fp(rhs)
        var pq = self._fp(parts)
        var npa = hm_parts(n, k * b1 * b1)
        var lna = hm_chunk(n, npa)

        def body_ap(t: Int) {imm pr_, imm pc, imm pf, imm pq, imm n, imm k, imm c, imm b1, imm npa}:
            hm_ridge_a_part[True](pr_, pc, pf, n, k, c, b1, npa, pq, t)

        host_cells(body_ap, npa * k * b1 * b1, 4 * lna * c)

        def body_af(t: Int) {imm pq, imm pl, imm pa, imm k, imm b1, imm npa}:
            hm_ridge_a_fold(pq, pl, k, b1, npa, pa, t)

        host_cells(body_af, k * b1 * b1, 2 * npa)
        var npr = hm_parts(n, k * b1 * d)
        var lnr = hm_chunk(n, npr)

        def body_bp(t: Int) {imm pr_, imm pz, imm pc, imm pf, imm pq, imm n, imm k, imm d, imm c, imm b1, imm npr}:
            hm_ridge_rhs_part[True](pr_, pz, pc, pf, n, k, d, c, b1, npr, pq, t)

        host_cells(body_bp, npr * k * b1 * d, 4 * lnr * c)

        def body_bf(t: Int) {imm pq, imm pb, imm k, imm d, imm b1, imm npr}:
            hm_ridge_rhs_fold(pq, k, d, b1, npr, pb, t)

        host_cells(body_bf, k * b1 * d, 2 * npr)

    def hm_solve(mut self, am: Int, rhs: Int, k: Int, b1: Int, d: Int, w: Int, y: Int) raises:
        var pa = self._fp(am)
        var pb = self._fp(rhs)
        var pw = self._fp(w)
        var py = self._fp(y)

        def body_c(t: Int) {imm pa, imm b1}:
            hm_chol_block(pa, b1, t)

        host_cells(body_c, k, b1 * b1 * b1)

        def body_s(t: Int) {imm pa, imm pb, imm pw, imm py, imm b1, imm d}:
            hm_solve_cell(pa, pb, b1, d, pw, py, t)

        host_cells(body_s, k * d, 4 * b1 * b1)

    def hm_correct(
        mut self, z: Int, r: Int, w: Int, codes: Int, n: Int, k: Int, d: Int, c: Int, b1: Int, dst: Int
    ) raises:
        var pz = self._fp(z)
        var pr_ = self._fp(r)
        var pw = self._fp(w)
        var pc = self._ip(codes)
        var pd = self._fp(dst)

        def body(t: Int) {imm pz, imm pr_, imm pw, imm pc, imm pd, imm k, imm d, imm c, imm b1}:
            hm_correct_cell(pz, pr_, pw, pc, k, d, c, b1, pd, t)

        host_cells(body, n * d, 4 * k * c)

    # ---------------------------------------------------------------- FlowSOM (lane flowsom-1, 2026-11-29)
    # The bodies of x_cluster/flowsom_bodies.mojo over `host_cells`; fs_online, fs_mst and fs_pca_grid walk their
    # steps in order (sequential by their algorithm) with the device's per-step picks (the lowest `order_key`).

    def fs_scale(mut self, src: Int, n: Int, d: Int, w: Int, divide: Bool, dst: Int) raises:
        var ps = self._fp(src)
        var pw = self._fp(w)
        var pd = self._fp(dst)

        def body(t: Int) {imm ps, imm pw, imm pd, imm d, imm divide}:
            fs_scale_cell(ps, d, pw, divide, pd, t)

        host_cells(body, n * d, 2)

    def fs_grid(mut self, xdim: Int, m: Int, dst: Int) raises:
        var pd = self._fp(dst)

        def body(t: Int) {imm pd, imm xdim, imm m}:
            fs_grid_cell(xdim, m, pd, t)

        host_cells(body, m * m, 2)

    def fs_online(
        mut self, x: Int, n: Int, d: Int, codes: Int, m: Int, nhbr: Int, distf: Int, gauss: Bool, s0: Int, s1: Int,
        niter: Int, seed: UInt64, a0: Float32, a1: Float32, r0: Float32, r1: Float32,
    ) raises:
        # serial by the algorithm: each step reads the codes the step before wrote (the device runs each step's
        # codes over one block's threads; the picks are the same lowest key)
        var px = self._fp(x)
        var pc = self._fp(codes)
        var ph = self._fp(nhbr)
        for s in range(s0, s1):  # driver-loop: over the online SOM's steps (sequential by the algorithm)
            var i = fs_draw(seed, s, n)
            var near = fs_key_index(fs_nearest(px, i, pc, m, d, distf))
            var alpha = fs_sched(a0, a1, s, niter)
            var thr = fs_sched(r0, r1, s, niter)
            for j in range(m):  # small-loop(the map's m codes, model-sized: one step's update is too small to split)
                fs_online_update(px, i, pc, j, d, fs_hood(ph[unsafe_offset=near * m + j], thr, gauss), alpha)

    def fs_assign(
        mut self, x: Int, n: Int, d: Int, codes: Int, m: Int, distf: Int, labels: Int, dist: Int, report: Bool
    ) raises:
        var px = self._fp(x)
        var pc = self._fp(codes)
        var pl = self._ip(labels)
        var pd = self._fp(dist)

        def body(t: Int) {imm px, imm pc, imm pl, imm pd, imm d, imm m, imm distf, imm report}:
            fs_assign_row(px, d, pc, m, distf, pl, pd, report, t)

        host_cells(body, n, 3 * m * d)

    def fs_spread(mut self, x: Int, n: Int, d: Int, m: Int, first: Int, near: Int, picks: Int) raises:
        # each pick depends on the one before; a pick's rows in chunks over the cores, the chunks' lowest keys here
        var px = self._fp(x)
        var pn = self._fp(near)
        var pk = self._ip(picks)
        var chunks = (n + WALK_CHUNK - 1) // WALK_CHUNK
        var part = List[UInt64](length=max(chunks, 1), fill=KEY_NONE)
        var pp = rebind[MutPointer[UInt64, MutAnyOrigin]](part.unsafe_ptr())
        var point = first
        for s in range(m):  # driver-loop: over the picks (sequential by the algorithm)
            pk[unsafe_offset=s] = Int32(point)

            def body(c: Int) {imm px, imm pn, imm pp, imm n, imm d, imm point, imm s}:
                var low = KEY_NONE
                for i in range(c * WALK_CHUNK, min((c + 1) * WALK_CHUNK, n)):
                    low = min(low, fs_spread_row(px, d, point, s == 0, pn, i))
                pp[unsafe_offset=c] = low

            host_cells(body, chunks, 3 * WALK_CHUNK * d)
            var best = KEY_NONE
            for c in range(chunks):  # driver-loop: over the chunks' keys
                best = min(best, part[c])
            point = fs_key_index(best)
        _ = len(part)  # written through its address above

    def fs_code_sums(mut self, x: Int, n: Int, d: Int, labels: Int, m: Int, sums: Int, parts: Int) raises:
        var px = self._fp(x)
        var pl = self._ip(labels)
        var pp = self._fp(parts)
        var ps = self._fp(sums)
        var np = fs_sums_chunks(n, m, d)
        var outs = m * (d + 1)
        var ln = hm_chunk(n, np)

        def body_p(t: Int) {imm px, imm pl, imm pp, imm n, imm d, imm m, imm np}:
            fs_sums_part(px, n, d, pl, m, np, pp, t)

        host_cells(body_p, np * (d + 1), 2 * ln + m)

        def body_f(t: Int) {imm pp, imm ps, imm outs, imm np}:
            fs_fold_cell(pp, outs, np, ps, t)

        host_cells(body_f, outs, 2 * np)

    def fs_batch(mut self, sums: Int, m: Int, d: Int, nhbr: Int, thr: Float32, gauss: Bool, codes: Int) raises:
        var ps = self._fp(sums)
        var ph = self._fp(nhbr)
        var pc = self._fp(codes)

        def body(t: Int) {imm ps, imm ph, imm pc, imm m, imm d, imm thr, imm gauss}:
            fs_batch_cell(ps, m, d, ph, thr, gauss, pc, t)

        host_cells(body, m * d, 4 * m)

    def fs_moments(mut self, x: Int, n: Int, d: Int, mean: Int, cov: Int, parts: Int) raises:
        var px = self._fp(x)
        var pp = self._fp(parts)
        var pm = self._fp(mean)
        var pv = self._fp(cov)
        var npm = hm_parts(n, d)
        var lnm = hm_chunk(n, npm)

        def body_s(t: Int) {imm px, imm pp, imm n, imm d, imm npm}:
            fs_colsum_part(px, n, d, npm, pp, t)

        host_cells(body_s, npm * d, 2 * lnm)
        var fn_ = Float32(n)

        def body_m(t: Int) {imm pp, imm pm, imm d, imm npm, imm fn_}:
            fs_scaled_fold_cell(pp, d, npm, fn_, pm, t)

        host_cells(body_m, d, 2 * npm)
        var npc = hm_parts(n, d * d)
        var lnc = hm_chunk(n, npc)

        def body_c(t: Int) {imm px, imm pm, imm pp, imm n, imm d, imm npc}:
            fs_cov_part(px, n, d, pm, npc, pp, t)

        host_cells(body_c, npc * d * d, 4 * lnc)
        var fn1 = Float32(n - 1)
        var dd = d * d

        def body_v(t: Int) {imm pp, imm pv, imm dd, imm npc, imm fn1}:
            fs_scaled_fold_cell(pp, dd, npc, fn1, pv, t)

        host_cells(body_v, dd, 2 * npc)

    def fs_pca_grid(mut self, cov: Int, mean: Int, d: Int, xdim: Int, ydim: Int, work: Int, codes: Int) raises:
        # the device one-block kernel's phases in its order (x_cluster/flowsom_kernels.mojo), serially, through its cell bodies
        var pw = self._fp(work)
        var pv0 = self._fp(cov)
        var pm = self._fp(mean)
        var pc = self._fp(codes)
        var a = pw
        var v = pw.unsafe_offset(d * d)
        var y = v.unsafe_offset(d)
        var v1 = y.unsafe_offset(d)
        var v2 = v1.unsafe_offset(d)
        var sc = v2.unsafe_offset(d)
        for q in range(d * d):  # driver-loop: over the d x d covariance words (model structure)
            a[unsafe_offset=q] = pv0[unsafe_offset=q]
        for axis in range(2):  # driver-loop: over the two principal axes
            var r0 = fs_max_diag(a, d)
            for q in range(d):  # driver-loop: over the features (model structure)
                v[unsafe_offset=q] = Float32(1) if q == r0 else Float32(0)
            for _ in range(FS_PCA_ITERS):  # driver-loop: over the power iterations
                for r in range(d):  # driver-loop: over the features (model structure)
                    fs_matvec_row(a, d, v, y, r)
                sc[unsafe_offset=0] = ftz(identical_sqrt(fs_dot(y, y, d)))
                var nrm = sc[unsafe_offset=0]
                if nrm > Float32(0):
                    for r in range(d):  # driver-loop: over the features (model structure)
                        fs_normalize_cell(y, nrm, v, r)
            var si = fs_sign_index(v, d)
            var flip = v[unsafe_offset=si] < Float32(0)
            for q in range(d):  # driver-loop: over the features (model structure)
                if flip:
                    v[unsafe_offset=q] = -v[unsafe_offset=q]
            for r in range(d):  # driver-loop: over the features (model structure)
                fs_matvec_row(a, d, v, y, r)
            var lam = fs_dot(v, y, d)
            sc[unsafe_offset=1 + axis] = lam if lam > Float32(0) else Float32(0)
            var dst = v1 if axis == 0 else v2
            for q in range(d):  # driver-loop: over the features (model structure)
                dst[unsafe_offset=q] = v[unsafe_offset=q]
            if axis == 0:
                var lam1 = sc[unsafe_offset=1]
                for q in range(d * d):  # driver-loop: over the d x d words (model structure)
                    fs_deflate_cell(a, d, lam1, v1, q)
        var s1 = ftz(identical_sqrt(sc[unsafe_offset=1]))
        var s2 = ftz(identical_sqrt(sc[unsafe_offset=2]))

        def body(t: Int) {imm pm, imm v1, imm v2, imm s1, imm s2, imm xdim, imm ydim, imm d, imm pc}:
            fs_pca_code_cell(pm, v1, v2, s1, s2, xdim, ydim, d, pc, t)

        host_cells(body, xdim * ydim * d, 8)

    def fs_mst(mut self, codes: Int, m: Int, d: Int, parent: Int, order: Int, key: Int, intree: Int) raises:
        # serial by the algorithm (each step's node depends on the step before), the device kernel's picks: the
        # candidate first in THE MST order (lane w530-t7: `fs_mst_key_a`, then `fs_mst_key_b`; one pair of keys per
        # candidate, compared lexicographically, the device's two block minima)
        var pc = self._fp(codes)
        var pp = self._ip(parent)
        var po = self._ip(order)
        var pk = self._fp(key)
        var pt = self._ip(intree)
        var inf = Float32.MAX * Float32(2)
        for v in range(m):  # driver-loop: over the codes (model structure)
            pk[unsafe_offset=v] = Float32(0) if v == 0 else inf
            pp[unsafe_offset=v] = Int32(-1)
            pt[unsafe_offset=v] = 0
        for step in range(m):  # driver-loop: over Prim's steps (sequential by the algorithm)
            var best_a = KEY_NONE
            var best_b = KEY_NONE
            for v in range(m):  # driver-loop: over the codes (model structure)
                if pt[unsafe_offset=v] == 0:
                    var ka = fs_mst_key_a(pk, pp, v)
                    var kb = fs_mst_key_b(pp, v)
                    if ka < best_a or (ka == best_a and kb < best_b):
                        best_a = ka
                        best_b = kb
            var u = fs_key_index(best_b)
            po[unsafe_offset=step] = Int32(u)
            pt[unsafe_offset=u] = 1
            for v in range(m):  # driver-loop: over the codes (model structure)
                if v != u:
                    fs_prim_relax(pc, d, u, pk, pp, pt, v)

    def fs_hops(mut self, parent: Int, m: Int, depth: Int, dst: Int) raises:
        var pp = self._ip(parent)
        var pd = self._ip(depth)
        var po = self._fp(dst)

        def body_d(t: Int) {imm pp, imm pd, imm m}:
            fs_depth_cell(pp, m, pd, t)

        host_cells(body_d, m, m)

        def body_h(t: Int) {imm pp, imm pd, imm po, imm m}:
            fs_hops_cell(pp, pd, m, po, t)

        host_cells(body_h, m * m, m)

    def fs_consensus(
        mut self, codes: Int, m: Int, d: Int, reps: Int, ms: Int, k: Int, linkage: Int, seed: UInt64, cons: Int,
        dist: Int,
    ) raises:
        var idx = self.zeros_i(reps * ms)
        var pos = self.zeros_i(reps * m)
        var perm = self.zeros_i(reps * m)
        var lab = self.zeros_i(reps * ms)
        var dm = self.zeros(reps * ms * ms)
        var size = self.zeros(reps * ms)
        var pc = self._fp(codes)
        var pi = self._ip(idx)
        var pp = self._ip(pos)
        var pr = self._ip(perm)
        var pl = self._ip(lab)
        var pdm = self._fp(dm)
        var psz = self._fp(size)
        var pcons = self._fp(cons)
        var pdist = self._fp(dist)
        var squared = linkage == LINK_WARD

        def body_s(t: Int) {imm pi, imm pp, imm pr, imm m, imm ms, imm seed}:
            fs_cc_sample_rep(m, ms, seed, pi, pp, pr, t)

        host_cells(body_s, reps, 2 * m)

        def body_d(t: Int) {imm pc, imm pi, imm pdm, imm d, imm ms, imm squared}:
            fs_cc_dist_cell(pc, d, pi, ms, squared, pdm, t)

        host_cells(body_d, reps * ms * ms, 3 * d)

        # the Lance-Williams variant picked once per call, as the device column picks its kernel (any code but ward,
        # complete and single is average, as the run-time choice this replaces had it)
        def body_mw(t: Int) {imm pdm, imm pl, imm psz, imm ms, imm k}:
            fs_cc_merge_rep[LINK_WARD](pdm, ms, k, pl, psz, t)

        def body_mc(t: Int) {imm pdm, imm pl, imm psz, imm ms, imm k}:
            fs_cc_merge_rep[LINK_COMPLETE](pdm, ms, k, pl, psz, t)

        def body_ms(t: Int) {imm pdm, imm pl, imm psz, imm ms, imm k}:
            fs_cc_merge_rep[LINK_SINGLE](pdm, ms, k, pl, psz, t)

        def body_ma(t: Int) {imm pdm, imm pl, imm psz, imm ms, imm k}:
            fs_cc_merge_rep[LINK_AVERAGE](pdm, ms, k, pl, psz, t)

        if linkage == LINK_WARD:
            host_cells(body_mw, reps, ms * ms * ms)
        elif linkage == LINK_COMPLETE:
            host_cells(body_mc, reps, ms * ms * ms)
        elif linkage == LINK_SINGLE:
            host_cells(body_ms, reps, ms * ms * ms)
        else:
            host_cells(body_ma, reps, ms * ms * ms)

        def body_c(t: Int) {imm pp, imm pl, imm pcons, imm pdist, imm reps, imm ms, imm m}:
            fs_cc_consensus_cell(pp, pl, reps, ms, m, pcons, pdist, t)

        host_cells(body_c, m * m, 2 * reps)

    def fs_gather_i(mut self, src: Int, idx: Int, n: Int, dst: Int) raises:
        var ps = self._ip(src)
        var pi = self._ip(idx)
        var pd = self._ip(dst)

        def body(t: Int) {imm ps, imm pi, imm pd}:
            fs_gather_cell(ps, pi, pd, t)

        host_cells(body, n, 2)

    def argmax_rows(mut self, src: Int, n: Int, kc: Int, labels: Int) raises:
        var ps = self._fp(src)
        var pl = self._ip(labels)

        def body(t: Int) {imm ps, imm pl, imm kc}:
            argmax_row(ps, kc, pl, t)

        if n > 0 and kc > 0:
            host_cells(body, n, kc)

    def moments(
        mut self, resp: Int, x: Int, n: Int, d: Int, kc: Int, reg: Float32, nk: Int, means: Int, cov: Int
    ) raises:
        var pr = self._fp(resp)
        var px = self._fp(x)
        var pn = self._fp(nk)
        var pm = self._fp(means)
        var pc = self._fp(cov)

        def nk_body(t: Int) {imm pr, imm pn, imm n, imm kc}:
            comptime if IDN_BGMM_NK_LEVELS:
                nk_levels_cell(pr, n, kc, pn, t)
            else:
                nk_cell(pr, n, kc, pn, t)

        host_cells(nk_body, kc, 2 * n)

        # DEVIATION 5110 (revised 2026-09-29): means and covariances fold the
        # sample axis through the identical GEMM (`x_cluster/host/
        # moments_gemm.mojo`), the device's `identical_gemm_into` bit for bit.
        var nkl = List[Float32](length=kc, fill=Float32(0))
        for k in range(kc):
            nkl[k] = pn[unsafe_offset=k]
        var ml = gemm_fold_means(self.f[resp], self.f[x], nkl, n, d, kc)
        for t in range(kc * d):
            pm[unsafe_offset=t] = ml[t]
        var cl = gemm_fold_cov(self.f[resp], self.f[x], ml, nkl, n, d, kc, reg)
        for t in range(kc * d * d):
            pc[unsafe_offset=t] = cl[t]

    def pdist(
        mut self, a: Int, na: Int, b: Int, nb: Int, d: Int, metric: Int, p: Float32, dst: Int
    ) raises:
        # lane w530-t3: distance_cells.mojo's row bodies, the metric's compile-time instance chosen once per call
        if metric == METRIC_EUCLIDEAN:
            self._pdist[METRIC_EUCLIDEAN](a, na, b, nb, d, p, dst)
        elif metric == METRIC_MANHATTAN:
            self._pdist[METRIC_MANHATTAN](a, na, b, nb, d, p, dst)
        elif metric == METRIC_CHEBYSHEV:
            self._pdist[METRIC_CHEBYSHEV](a, na, b, nb, d, p, dst)
        elif metric == METRIC_MINKOWSKI:
            self._pdist[METRIC_MINKOWSKI](a, na, b, nb, d, p, dst)
        elif metric == METRIC_COSINE:
            self._pdist[METRIC_COSINE](a, na, b, nb, d, p, dst)
        elif metric_pair_served(metric):
            comptime for code in range(METRIC_PAIR, METRIC_PAIR_END):  # the metric's instance, chosen once per call
                comptime if metric_pair_served(code):
                    if metric == code:
                        self._pdist[code](a, na, b, nb, d, p, dst)
        else:
            raise Error("RuntimeError: x_cluster pdist: unknown metric " + String(metric))

    def _pdist[METRIC: Int](mut self, a: Int, na: Int, b: Int, nb: Int, d: Int, p: Float32, dst: Int) raises:
        var pa = self._fp(a)
        var pb = self._fp(b)
        var pd = self._fp(dst)

        def body(t: Int) {imm pa, imm pb, imm pd, imm na, imm nb, imm d, imm p}:
            pdist_cell[METRIC](pa, na, pb, nb, d, p, pd, t)

        host_cells(body, na * nb, 4 * d)

    def nearest_mask(mut self, ds: Int, n: Int, k: Int, dst: Int) raises:
        var pa = self._fp(ds)
        var pd = self._fp(dst)

        def body(i: Int) {imm pa, imm pd, imm n, imm k}:
            nearest_mask_row(pa, n, k, pd, i)

        host_cells(body, n, 2 * n * k)

    def spectral_discretize(
        mut self, x_word: Int, n: Int, k: Int, seed: UInt64, max_svd_restarts: Int, n_iter_max: Int,
        mut n_iter: Int, labels_there: Int,
    ) raises -> List[Int32]:
        # (the host column has no slots: `x_word` is an address and `labels_there` 0)
        return discretize_df64_host(read_f32(x_word, n * k), n, k, seed, max_svd_restarts, n_iter_max, n_iter)

    def spectral_cluster_qr(mut self, x_word: Int, n: Int, k: Int, labels_there: Int) raises -> List[Int32]:
        return cluster_qr_df64_host(read_f32(x_word, n * k), n, k)

    def fast_device(self) -> Bool:
        return False

    def kth_flat(mut self, m: Int, n: Int, k: Int) raises -> Float32:
        var dst = self.zeros(1)
        self.kth(m, 1, n, k, dst)
        return self.f[dst][0]

    def get_diag(mut self, slot: Int, n: Int) raises -> List[Float32]:
        if n * n > len(self.f[slot]):
            raise Error("x_cluster host: get_diag of " + String(n) + " from a slot of " + String(len(self.f[slot])))
        var out = List[Float32](capacity=n)
        for i in range(n):
            out.append(self.f[slot][i * n + i])
        return out^

    def ap_a_split(mut self, r: Int, a: Int, n: Int, damping: Float32) raises:
        # the host column never takes the FAST device paths (`fast_device`)
        self.ap_a(r, a, n, damping)

    def dot_groups(mut self, a: Int, b: Int, n: Int, g: Int, parts: Int) raises:
        var pa = self._fp(a)
        var pb = self._fp(b)
        var po = self._fp(parts)
        var q = 0
        var t0 = 0
        while t0 < n:
            var t1 = t0 + g
            if t1 > n:
                t1 = n
            var acc = Float32(0)
            for t in range(t0, t1):
                acc = acc + pa[unsafe_offset=t] * pb[unsafe_offset=t]
            po[unsafe_offset=q] = acc
            q += 1
            t0 = t1

    def alloc(mut self, n: Int) raises -> Int:
        return self.zeros(n)

    def loop_check_every(self, n: Int, k: Int, d: Int) -> Int:
        return 1

    def agglo_on_device(self) -> Bool:
        return False

    def agglo_mirror(mut self, x: Int, n: Int, dst: Int, condensed: Bool, square: Bool) raises:
        raise Error("x_cluster: agglo_mirror is the GPU column's (the host column runs agglo_tree's loop)")

    def agglo_merge(
        mut self, dm: Int, adj: Int, n: Int, linkage: Int, n_merges: Int, mut children: List[Int32],
        mut dist: List[Float32], ch_slot: Int, h_slot: Int,
    ) raises:
        raise Error("x_cluster: agglo_merge is the GPU column's (the host column runs agglo_tree's loop)")

    def single_walk(mut self, dm: Int, n: Int, mut order: List[Int32], mut step: List[Float32]) raises:
        var pm = self._fp(dm)
        var blocks = (n + WALK_CHUNK - 1) // WALK_CHUNK
        var best = List[Float32](length=n, fill=Float32(0))
        var seen = List[Int32](length=n, fill=Int32(0))
        var part = List[UInt64](length=blocks, fill=KEY_NONE)
        var pb = best.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var ps = seen.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var pk = part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        order = List[Int32](capacity=n)
        step = List[Float32](capacity=n - 1)
        order.append(Int32(0))
        var cur = 0
        for s in range(n - 1):  # driver-loop: over the walk's steps (each reads the last)
            var row = pm.unsafe_offset(cur * n)
            var first = s == 0

            def body(b: Int) {imm row, imm pb, imm ps, imm pk, imm cur, imm first, imm n}:
                var least = KEY_NONE
                for o in range(b * WALK_CHUNK, min(n, (b + 1) * WALK_CHUNK)):
                    least = min(least, single_walk_cell(row, pb, ps, cur, first, o))
                pk[unsafe_offset=b] = least

            host_cells(body, blocks, 4 * WALK_CHUNK)
            var least = KEY_NONE
            for b in range(blocks):  # small-loop(the row chunks' minima)
                least = min(least, pk[unsafe_offset=b])
            cur = Int(UInt32(least & UInt64(0xFFFFFFFF)))
            order.append(Int32(cur))
            step.append(pb[unsafe_offset=cur])
        _ = len(best)  # read and written through their addresses by every step above
        _ = len(seen)
        _ = len(part)

    def agglo_connect(
        mut self, edges: Int, n_edges: Int, n: Int, dm: Int, linkage: Int, adj: Int, edge_mode: Int
    ) raises -> Int:
        raise Error("x_cluster: agglo_connect is the GPU column's (the host column runs agglo_tree's loop)")

    def tree_parent(mut self, children: Int, n: Int, m: Int, parent: Int) raises:
        var pc = self._ip(children)
        var pp = self._ip(parent)
        for j in range(n + m):
            pp[unsafe_offset=j] = Int32(j)
        for t in range(m):
            pp[unsafe_offset=Int(pc[unsafe_offset=2 * t])] = Int32(n + t)
            pp[unsafe_offset=Int(pc[unsafe_offset=2 * t + 1])] = Int32(n + t)

    def merge_falls(mut self, hgt: Int, m: Int) raises -> Bool:
        var ph = self._fp(hgt)
        for t in range(m):  # small-loop(one compare a merge, up to the first fall)
            if merge_falls_cell(t, ph):
                return True
        return False

    def merge_sort(mut self, children: Int, hgt: Int, n: Int, m: Int, dst: Int, dst_hgt: Int) raises:
        var order = self.zeros_i(m)
        var work = self.zeros_i(2 * (n + m))
        var ph = self._fp(hgt)
        var po = self._ip(order)
        # the order `merge_rank_cell` counts out on a GPU, by a sort: by height, then by the order the merges were made in
        var keys = List[UInt64](capacity=m)
        for t in range(m):  # driver-loop: over the merges
            keys.append((UInt64(_height_key(ph[unsafe_offset=t])) << 32) | UInt64(t))
        sort(keys)
        for r in range(m):  # driver-loop: over the merges
            po[unsafe_offset=r] = Int32(Int(keys[r] & UInt64(0xFFFFFFFF)))
        merge_label(self._ip(children), ph, po, n, m, self._ip(work), self._ip(dst), self._fp(dst_hgt))

    def merge_rows(mut self, children: Int, hgt: Int, sizes: Int, turned: Int, m: Int, dst: Int) raises:
        var pc = self._ip(children)
        var ph = self._fp(hgt)
        var ps = self._ip(sizes)
        var turns = turned >= 0
        var pt = self._ip(turned if turns else sizes)
        var pd = self._fp(dst)

        def row(t: Int) {imm pc, imm ph, imm ps, imm pt, imm turns, imm pd}:
            merge_row_cell(t, pc, ph, ps, pt, turns, pd)

        host_cells(row, m, 4)

    def tree_roots(mut self, parent: Int, total: Int, rank1: Int) raises -> Int:
        var pp = self._ip(parent)
        var pr = self._ip(rank1)
        var c = 0
        for j in range(total):
            if Int(pp[unsafe_offset=j]) == j:
                c += 1
                pr[unsafe_offset=j] = Int32(c)
            else:
                pr[unsafe_offset=j] = 0
        return c

    def tree_scatter(mut self, nodes: Int, c: Int, rank1: Int) raises:
        var pn = self._ip(nodes)
        var pr = self._ip(rank1)
        for i in range(c):
            pr[unsafe_offset=Int(pn[unsafe_offset=i])] = Int32(i + 1)

    def tree_leaf_label(mut self, parent: Int, rank1: Int, n: Int, labels: Int) raises:
        var pp = self._ip(parent)
        var pr = self._ip(rank1)
        var pl = self._ip(labels)
        for t in range(n):
            var v = t
            var lab = Int32(-1)
            while True:
                if pr[unsafe_offset=v] != 0:
                    lab = pr[unsafe_offset=v] - 1
                    break
                var p = Int(pp[unsafe_offset=v])
                if p == v:
                    break
                v = p
            pl[unsafe_offset=t] = lab

    def count_ge(mut self, x: Int, n: Int, thr: Float32) raises -> Int:
        var p = self._fp(x)
        var c = 0
        for t in range(n):
            if p[unsafe_offset=t] >= thr:
                c += 1
        return c


    # the merge tree (lane w530-t9): the bodies of x_cluster/tree_bodies.mojo over the host's cores (`host_cells`;
    # every unit writes its own words, so the split moves no bit)
    def tree_walk(
        mut self, kind: Int, children: Int, parent: Int, hgt: Int, val: Int, vstride: Int, voff: Int, n: Int,
        limit: Int, dsti: Int, dstf: Int,
    ) raises:
        var m = n - 1
        var pc = self._ip(children)
        var pp = self._ip(parent)
        var ph = self._fp(hgt)
        var pv = self._fp(val)
        var pi = self._ip(dsti)
        var pf = self._fp(dstf)
        def body_size(t: Int) {imm pc, imm pp, imm ph, imm pv, imm vstride, imm voff, imm n, imm limit, imm pi, imm pf}:
            tree_walk_cell[TREE_WALK_SIZE](t, pc, pp, ph, pv, vstride, voff, n, limit, pi, pf)

        def body_max(t: Int) {imm pc, imm pp, imm ph, imm pv, imm vstride, imm voff, imm n, imm limit, imm pi, imm pf}:
            tree_walk_cell[TREE_WALK_MAX](t, pc, pp, ph, pv, vstride, voff, n, limit, pi, pf)

        def body_stats(t: Int) {imm pc, imm pp, imm ph, imm pv, imm vstride, imm voff, imm n, imm limit, imm pi, imm pf}:
            tree_walk_cell[TREE_WALK_STATS](t, pc, pp, ph, pv, vstride, voff, n, limit, pi, pf)

        if kind == TREE_WALK_SIZE:
            host_cells(body_size, m, n)
        elif kind == TREE_WALK_MAX:
            host_cells(body_max, m, n)
        else:
            host_cells(body_stats, m, n)

    def tree_order(
        mut self, children: Int, parent: Int, sizes: Int, n: Int, pos: Int, start: Int, order: Int
    ) raises:
        var pc = self._ip(children)
        var pp = self._ip(parent)
        var ps = self._ip(sizes)
        var ppos = self._ip(pos)
        var pst = self._ip(start)
        var po = self._ip(order)
        def body(t: Int) {imm pc, imm pp, imm ps, imm n, imm ppos, imm pst, imm po}:
            tree_order_cell(t, pc, pp, ps, n, ppos, pst, po)
        host_cells(body, n, n)

    def tree_cophenet(
        mut self, children: Int, sizes: Int, pos: Int, start: Int, order: Int, hgt: Int, n: Int, dst: Int
    ) raises:
        var pc = self._ip(children)
        var ps = self._ip(sizes)
        var ppos = self._ip(pos)
        var pst = self._ip(start)
        var po = self._ip(order)
        var ph = self._fp(hgt)
        var pd = self._fp(dst)
        def body(t: Int) {imm pc, imm ps, imm ppos, imm pst, imm po, imm ph, imm n, imm pd}:
            var pairs = tree_node_size(Int(pc[unsafe_offset=2 * t]), n, ps) * tree_node_size(Int(pc[unsafe_offset=2 * t + 1]), n, ps)
            for k in range(pairs):
                tree_cophenet_cell(t, k, pc, ps, ppos, pst, po, ph, n, pd)
        host_cells(body, n - 1, n)

    def tree_flat(
        mut self, children: Int, parent: Int, sizes: Int, mc: Int, thr: Float32, n: Int, labels: Int
    ) raises -> Int:
        var m = n - 1
        var ent = self.zeros_i(max(m, 1))
        var ext = self.zeros_i(max(m, 1))
        var keys = self.zeros_i(n)
        var nk = 4 * max(m, 1)
        var flags = self.zeros_i(nk)
        var pc = self._ip(children)
        var pp = self._ip(parent)
        var ps = self._ip(sizes)
        var pm = self._fp(mc)
        var pe = self._ip(ent)
        var px = self._ip(ext)
        var pk = self._ip(keys)
        var pfl = self._ip(flags)
        def body_tour(t: Int) {imm pc, imm pp, imm ps, imm n, imm pe, imm px}:
            tree_tour_cell(t, pc, pp, ps, n, pe, px)
        host_cells(body_tour, m, n)
        def body_key(t: Int) {imm pc, imm pp, imm pm, imm thr, imm n, imm pe, imm px, imm pk, imm pfl}:
            tree_flat_key_cell(t, pc, pp, pm, thr, n, pe, px, pk, pfl)
        host_cells(body_key, n, n)
        # the exclusive scan of the key flags: serial by nature on the host (each count is the one before it plus a
        # flag; 4 (n - 1) integer adds once per call); the GPU column scans them in parallel blocks
        var rank = self.zeros_i(nk)
        var pr = self._ip(rank)
        var c = 0
        for q in range(nk):
            pr[unsafe_offset=q] = Int32(c)
            c += Int(pfl[unsafe_offset=q])
        # labels < 0: the count only (no slot is written; the closure below reads the keys slot as a stand-in)
        var pl = self._ip(labels if labels >= 0 else keys)

        def body_label(t: Int) {imm pk, imm pr, imm pl}:
            tree_flat_label_cell(t, pk, pr, pl)

        if labels >= 0:
            host_cells(body_label, n, 1)
        return c

    def tree_leaders(
        mut self, children: Int, parent: Int, sizes: Int, start: Int, order: Int, numbers: Int, n: Int, nodes: Int,
        clusters: Int,
    ) raises -> Int:
        var m = n - 1
        var ent = self.zeros_i(m)
        var ext = self.zeros_i(m)
        var keys = self.zeros_i(2 * n - 1)
        var flags = self.zeros_i(4 * m)
        var changes = self.zeros_i(n + 1)
        var pc = self._ip(children)
        var pp = self._ip(parent)
        var ps = self._ip(sizes)
        var pst = self._ip(start)
        var po = self._ip(order)
        var pnum = self._ip(numbers)
        var pe = self._ip(ent)
        var px = self._ip(ext)
        var pk = self._ip(keys)
        var pfl = self._ip(flags)
        var pch = self._ip(changes)
        var pn = self._ip(nodes)
        var pcl = self._ip(clusters)

        def body_tour(t: Int) {imm pc, imm pp, imm ps, imm n, imm pe, imm px}:
            tree_tour_cell(t, pc, pp, ps, n, pe, px)

        host_cells(body_tour, m, n)

        def body_change(t: Int) {imm po, imm pnum, imm pch}:
            tree_change_cell(t, po, pnum, pch)

        host_cells(body_change, n, 4)
        # the two running counts: serial by nature on the host, as `tree_flat`'s (n + 1 and 4 (n - 1) integer adds)
        var c = Int32(0)
        for k in range(n + 1):
            var here = pch[unsafe_offset=k]
            pch[unsafe_offset=k] = c
            c += here

        def body_key(t: Int) {imm n, imm pc, imm pp, imm ps, imm pst, imm px, imm pch, imm pk, imm pfl}:
            tree_leader_key_cell(t, n, pc, pp, ps, pst, px, pch, pk, pfl)

        host_cells(body_key, 2 * n - 1, 8)
        c = 0
        for k in range(4 * m):
            var here = pfl[unsafe_offset=k]
            pfl[unsafe_offset=k] = c
            c += here

        def body_leader(t: Int) {imm n, imm pst, imm po, imm pnum, imm pk, imm pfl, imm pn, imm pcl}:
            tree_leader_cell(t, n, pst, po, pnum, pk, pfl, pn, pcl)

        host_cells(body_leader, 2 * n - 1, 4)
        return Int(c)

    def vq_means(mut self, sums: Int, k: Int, d: Int, codes: Int) raises:
        var ps = self._fp(sums)
        var pc = self._fp(codes)

        def body(t: Int) {imm ps, imm pc, imm d}:
            vq_mean_cell(ps, d, pc, t)

        host_cells(body, k * d, 4)

    def vq_spread(mut self, z: Int, n: Int, d: Int, dst: Int) raises:
        var np = hm_parts(n, d)
        var parts = self.zeros(np * d)
        var pz = self._fp(z)
        var pp = self._fp(parts)
        var pd = self._fp(dst)

        def body_p(t: Int) {imm pz, imm pp, imm n, imm d, imm np}:
            vq_square_part(pz, n, d, np, pp, t)

        host_cells(body_p, np * d, 2 * hm_chunk(n, np))

        def body_s(f: Int) {imm pp, imm pd, imm n, imm d, imm np}:
            vq_spread_cell(pp, n, d, np, pd, f)

        host_cells(body_s, d, 2 * np)

    def tree_cut(mut self, parent: Int, rank: Int, low: Int, applied: Int, n: Int, cols: Int, labels: Int) raises:
        var keys = self.zeros_i(n)
        var flags = self.zeros_i(n)
        var pp = self._ip(parent)
        var pr = self._ip(rank)
        var pw = self._ip(low)
        var pa = self._ip(applied)
        var pk = self._ip(keys)
        var pf = self._ip(flags)
        var pl = self._ip(labels)
        for c in range(cols):  # driver-loop: over the columns, each split over the host's cores
            var count = Int(pa[unsafe_offset=c])

            def body(t: Int) {imm pp, imm pr, imm pw, imm pk, imm pf, imm count, imm n}:
                tree_cut_key_cell(t, count, pp, pr, pw, n, pk, pf, t)

            host_cells(body, n, 16)
            # the clusters in order of their lowest leaf: a running count (serial by nature, n integer adds); a leaf's
            # key is itself or a lower leaf, whose own number the pass has already written
            var at = Int32(0)
            for v in range(n):
                if pf[unsafe_offset=v] != 0:
                    pl[unsafe_offset=c * n + v] = at
                    at += 1
                else:
                    pl[unsafe_offset=c * n + v] = pl[unsafe_offset=c * n + Int(pk[unsafe_offset=v])]

    def tree_optimal(
        mut self, children: Int, parent: Int, sizes: Int, start: Int, order: Int, d: Int, n: Int, turned: Int,
    ) raises:
        # a merge at a time, in number order (a merge follows the two it joins): `parent`, which gives the device its
        # levels, is not read
        var m = n - 1
        var cost = self.zeros(n * n)
        var arg = self.zeros_i(n * n)
        var pc = self._ip(children)
        var ps = self._ip(sizes)
        var pst = self._ip(start)
        var po = self._ip(order)
        var pd = self._fp(d)
        var pcost = self._fp(cost)
        var parg = self._ip(arg)
        var left = olo_left(n, StepInt32s(pc), ps)
        for t in range(m):  # driver-loop: over the merges (each reads the costs of the two it joins)
            var pairs = olo_pairs(t, StepInt32s(pc), ps, n)

            def reach(c: Int) {imm t, imm pc, imm ps, imm pst, imm po, imm pd, imm n, imm pcost, imm parg}:
                olo_reach_cell(t, c, pc, ps, pst, po, pd, n, pcost, parg)

            host_cells(reach, pairs, Int(ps[unsafe_offset=t]))

            def lay(c: Int) {imm t, imm pc, imm ps, imm pst, imm n, imm pcost, imm parg}:
                olo_cost_cell(t, c, pc, ps, pst, n, pcost, parg)

            host_cells(lay, pairs, Int(ps[unsafe_offset=t]))
        var best = self.zeros(left)
        var end = self.zeros_i(left)
        var pb = self._fp(best)
        var pe = self._ip(end)

        def ends(p: Int) {imm left, imm n, imm pcost, imm pb, imm pe}:
            olo_end_cell(p, left, n, pcost, pb, pe)

        host_cells(ends, left, n)
        var first = self.zeros_i(m)
        var last = self.zeros_i(m)
        olo_trace(left, n, pc, ps, pst, pb, pe, parg, self._ip(first), self._ip(last), self._ip(turned))

    def optics_order_fast(
        mut self, dm: Int, core: Int, n: Int, max_eps: Float32, ordering: Int, reach: Int, pred: Int, proc: Int
    ) raises:
        # the host column never takes the FAST device paths (`fast_device`):
        # the driver's serial loop over the slots, for the trait's sake
        var inf = Float32.MAX * Float32(2)
        var pd = self._fp(dm)
        var pcore = self._fp(core)
        var po = self._ip(ordering)
        var pr = self._fp(reach)
        var pp = self._ip(pred)
        var pq = self._ip(proc)
        for j in range(n):
            pr[unsafe_offset=j] = inf
            pp[unsafe_offset=j] = Int32(-1)
            pq[unsafe_offset=j] = Int32(0)
        for step in range(n):
            var point = -1
            var best = inf
            for j in range(n):
                if pq[unsafe_offset=j] != Int32(0):
                    continue
                if point < 0 or pr[unsafe_offset=j] < best:
                    point = j
                    best = pr[unsafe_offset=j]
            pq[unsafe_offset=point] = Int32(1)
            po[unsafe_offset=step] = Int32(point)
            var cp = pcore[unsafe_offset=point]
            if cp <= max_eps and cp != inf:
                for o in range(n):
                    if pq[unsafe_offset=o] != Int32(0):
                        continue
                    var dd = pd[unsafe_offset=point * n + o]
                    if not (dd <= max_eps):
                        continue
                    var rd = dd if dd > cp else cp
                    if rd < pr[unsafe_offset=o]:
                        pr[unsafe_offset=o] = rd
                        pp[unsafe_offset=o] = Int32(point)

    def minibatch_fast(
        mut self, xs: Int, n: Int, d: Int, k: Int, batch: Int, n_steps: Int, max_no_improvement: Int,
        ratio: Float64, seed: UInt64, mut rng: SplitMix64, mut c: List[Float32], mut w: List[Float32],
        mut steps_done: Int, tol: Float64, cum: Int,
    ) raises -> Bool:
        # the host column never takes the FAST device paths (`fast_device`)
        return False

    def mb_cum_weights(mut self, w: Int, n: Int, cum: Int) raises -> Float64:
        # the device's levels (x_cluster/device_ops.mojo), a run a task
        var pw = self._fp(w)
        var above = List[Int]()  # the slots of the levels over the rows, lowest first
        var sizes: List[Int] = [n]
        while sizes[len(sizes) - 1] > MB_CUM_RUN:  # driver-loop: over the levels (log_1024 n)
            sizes.append(mb_cum_runs(sizes[len(sizes) - 1]))
            above.append(self.zeros_i(2 * sizes[len(sizes) - 1]))
        var flag = self.zeros_i(1)  # (a slot, as the device's: every list of `self.i` is made before a pointer is taken)
        var pb = self._ip(flag)
        for level in range(len(sizes)):  # driver-loop: over the levels, up
            var pc = self._ip(cum) if level == 0 else self._ip(above[level - 1])
            var m = sizes[level]
            if level == 0:

                def rows(r: Int) {imm pw, imm pc, imm pb, imm m}:
                    if not mb_cum_run_cell[True](pw, pc, 0, pc, m, r):
                        pb[unsafe_offset=0] = Int32(1)

                host_cells(rows, mb_cum_runs(m), MB_CUM_RUN)
            else:
                var under = self._ip(cum) if level == 1 else self._ip(above[level - 2])
                var m_under = sizes[level - 1]

                def totals(r: Int) {imm pw, imm under, imm m_under, imm pc, imm m}:
                    _ = mb_cum_run_cell[False](pw, under, m_under, pc, m, r)

                host_cells(totals, mb_cum_runs(m), MB_CUM_RUN)
        for back in range(1, len(sizes)):  # driver-loop: over the levels, down
            var level = len(sizes) - 1 - back
            var pc = self._ip(cum) if level == 0 else self._ip(above[level - 1])
            var over = self._ip(above[level])

            def base(i: Int) {imm pc, imm over}:
                mb_cum_base_cell(pc, over, i + MB_CUM_RUN)

            host_cells(base, sizes[level] - MB_CUM_RUN, 1)
        if self.i[flag][0] != Int32(0):
            return -1.0
        return bitcast[DType.float64](mb_cum_word(self._ip(cum), n - 1))

    def set_i(mut self, slot: Int, v: List[Int32]) raises:
        if len(v) > len(self.i[slot]):
            raise Error("x_cluster host: set_i of " + String(len(v)) + " values into a slot of " + String(len(self.i[slot])))
        unsafe_memcpy(dest=self._ip(slot), src=v.unsafe_ptr(), count=len(v))

    def mb_zero_at(mut self, w: Int, idx: Int, m: Int) raises:
        var pw = self._fp(w)
        var pi = self._ip(idx)
        for t in range(m):  # small-loop(m: at most the centers of an init)
            pw[unsafe_offset=Int(pi[unsafe_offset=t])] = Float32(0)

    def mb_update(mut self, b: Int, batch: Int, labels: Int, c: Int, w: Int, k: Int, d: Int, bw: Int) raises:
        var pb = self._fp(b)
        var pl = self._ip(labels)
        var pc = self._fp(c)
        var pw = self._fp(w)
        var pbw = self._fp_or(bw)  # (unit weights: not read)

        def unit(j: Int) {imm pb, imm batch, imm pl, imm pc, imm pw, imm d, imm pbw}:
            mb_center_update[False](pb, batch, pl, pc, pw, j, d, pbw)

        def weighed(j: Int) {imm pb, imm batch, imm pl, imm pc, imm pw, imm d, imm pbw}:
            mb_center_update[True](pb, batch, pl, pc, pw, j, d, pbw)

        # a center a task (its own words only); its work: one pass over the batch's labels, then one per feature
        if bw >= 0:
            host_cells(weighed, k, batch * (d + 1))
        else:
            host_cells(unit, k, batch * (d + 1))

    def mb_assign(mut self, src: Int, d: Int, idx: Int, m: Int, c: Int, k: Int, labels: Int, dist: Int, dst: Int) raises:
        self.gather_rows(src, d, idx, m, dst)
        self.nearest(dst, m, c, k, d, labels, dist)

    def dist_sel(mut self, a: Int, n: Int, c: Int, d: Int, lab: Int, j: Int, dst: Int) raises:
        var pa = self._fp(a)
        var pc = self._fp(c)
        var pl = self._ip(lab)
        var pd = self._fp(dst)
        for t in range(n):
            var l = Int(pl[unsafe_offset=t])
            if j < 0 or l == j:
                pd[unsafe_offset=t] = sqeuclidean_rows(pa, t * d, pc, l * d, d)
            else:
                pd[unsafe_offset=t] = Float32(0)

    def mb_draw(mut self, idx: Int, m: Int, n: Int, state: UInt64) raises:
        var pi = self._ip(idx)
        for t in range(m):
            pi[unsafe_offset=t] = Int32(Int(splitmix_at(state, UInt64(t + 1)) % UInt64(n)))

    def spread_squares(mut self, x: Int, n: Int, d: Int) raises -> List[Float32]:
        return host_spread_squares(host_list_ptr(self.f[x]), n, d)

    def mb_wdraw(mut self, idx: Int, m: Int, cum: Int, n: Int, state: UInt64) raises:
        var pi = self._ip(idx)
        var pc = self._ip(cum)

        def body(t: Int) {imm pi, imm pc, imm n, imm state}:
            mb_wdraw_cell(pi, pc, n, state, t)

        # a draw is a binary search over n words in soft binary64
        host_cells(body, m, 64)

    def fold_sqdiff_at(
        mut self, a: Int, a_off: Int, b: Int, b_off: Int, n: Int, dst: Int, off: Int, th: Int, tl: Int
    ) raises:
        var pa = self._fp(a).unsafe_offset(a_off)
        var pb = self._fp(b).unsafe_offset(b_off)
        var v = ff_fold_host(FM_SQDIFF, pa, pb, pa, n)
        var po = self._fp(dst)
        po[unsafe_offset=off] = v.hi
        po[unsafe_offset=off + 1] = v.lo

    def fold_at(mut self, a: Int, n: Int, mode: Int, dst: Int, off: Int, th: Int, tl: Int) raises:
        var pa = self._fp(a)
        var v = ff_fold_host(mode, pa, pa, pa, n)
        var po = self._fp(dst)
        po[unsafe_offset=off] = v.hi
        po[unsafe_offset=off + 1] = v.lo

    def copy_from(mut self, src: Int, off: Int, n: Int, dst: Int) raises:
        var source = self._fp(src)
        var target = self._fp(dst)
        for i in range(n):
            target[unsafe_offset=i] = source[unsafe_offset=off+i]

    def copy_at(mut self, src: Int, n: Int, dst: Int, off: Int) raises:
        var ps = self._fp(src)
        var pd = self._fp(dst)
        for t in range(n):
            pd[unsafe_offset=off + t] = ps[unsafe_offset=t]

    # ------------------------------------------------------------------
    # lane cgr2-cluster: the post-processing primitives, host column
    def _fp_or(mut self, slot: Int) -> FPtr:
        return self._fp(slot if slot >= 0 else 0)

    def check_nonneg(mut self, x: Int, n: Int) raises -> Bool:
        var p = self._fp(x)
        for t in range(n):
            if not (p[unsafe_offset=t] >= Float32(0)):
                return False
        return True

    def optics_order(
        mut self, dm: Int, core: Int, n: Int, max_eps: Float32, ordering: Int, reach: Int, pred: Int
    ) raises:
        var inf = Float32.MAX * Float32(2)
        var pd = self._fp(dm)
        var pc = self._fp(core)
        var po = self._ip(ordering)
        var pr = self._fp(reach)
        var pp = self._ip(pred)
        var done = List[Int32](length=n, fill=Int32(0))
        var pdone = done.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        for i in range(n):
            if pc[unsafe_offset=i] > max_eps:
                pc[unsafe_offset=i] = inf
            pr[unsafe_offset=i] = inf
            pp[unsafe_offset=i] = Int32(-1)
        for step in range(n):
            var point = -1
            var best = inf
            for i in range(n):
                if pdone[unsafe_offset=i] != 0:
                    continue
                if point < 0 or pr[unsafe_offset=i] < best:
                    point = i
                    best = pr[unsafe_offset=i]
            pdone[unsafe_offset=point] = 1
            po[unsafe_offset=step] = Int32(point)
            var cp = pc[unsafe_offset=point]
            if cp != inf:
                for o in range(n):
                    optics_relax_cell(pd, n, point, cp, max_eps, pdone, pr, pp, o)
        _ = done^

    def optics_dbscan(mut self, ordering: Int, reach: Int, core: Int, n: Int, eps: Float32, labels: Int) raises:
        var po = self._ip(ordering)
        var pr = self._fp(reach)
        var pc = self._fp(core)
        var pl = self._ip(labels)
        var c = -1
        for q in range(n):
            var p = Int(po[unsafe_offset=q])
            if pr[unsafe_offset=p] > eps and pc[unsafe_offset=p] <= eps:
                c += 1
            pl[unsafe_offset=p] = Int32(c)
        for p in range(n):
            if pr[unsafe_offset=p] > eps and not (pc[unsafe_offset=p] <= eps):
                pl[unsafe_offset=p] = Int32(-1)

    def optics_xi(
        mut self, ordering: Int, reach: Int, pred: Int, n: Int, xc: Float32, min_samples: Int,
        min_cluster_size: Int, predecessor_correction: Bool, labels: Int,
    ) raises -> List[Int32]:
        return optics_xi_host(
            self._ip(ordering), self._fp(reach), self._ip(pred), n, xc, min_samples, min_cluster_size,
            predecessor_correction, self._ip(labels),
        )

    def sum_ff(mut self, a: Int, b: Int, c: Int, n: Int, mode: Int) raises -> Float64:
        return ff_to_f64(ff_fold_host(mode, self._fp(a), self._fp_or(b), self._fp_or(c), n))

    def center_cols(mut self, x: Int, n: Int, d: Int, mean: Int, dst: Int) raises:
        var px = self._fp(x)
        var pm = self._fp(mean)
        var pd = self._fp(dst)
        for f in range(d):
            var v = ff_col_fold_host(px, n, d, f)
            pm[unsafe_offset=f] = ff_mean_cell(v.hi, v.lo, n)
        for r in range(n):
            var row = r * d
            for f in range(d):
                pd[unsafe_offset=row + f] = center_cell(px[unsafe_offset=row + f], pm[unsafe_offset=f])

    def fold_into(mut self, a: Int, b: Int, c: Int, n: Int, mode: Int, dst: Int) raises:
        var v = ff_fold_host(mode, self._fp(a), self._fp_or(b), self._fp_or(c), n)
        var po = self._fp(dst)
        po[unsafe_offset=0] = v.hi
        po[unsafe_offset=1] = v.lo

    def bgmm_step(
        mut self, step: Int, kc: Int, d: Int, cfg: Int, aux: Int, w: Int, p1: Int, p2: Int, p3: Int
    ) raises:
        bgmm_host_step(
            step, self._fp(w), self._fp(p1 if p1 >= 0 else w), self._fp(p2 if p2 >= 0 else w),
            self._fp(p3 if p3 >= 0 else w), kc, d, cfg, aux,
        )

    def bin_seeds(mut self, x: Int, n: Int, d: Int, bin_size: Float32, min_bin_freq: Int, dst: Int) raises -> Int:
        var px = self._fp(x)
        var keys = List[Float32](length=n * d if n * d > 0 else 1, fill=Float32(0))
        var pk = keys.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        for t in range(n * d):
            pk[unsafe_offset=t] = bin_key(px[unsafe_offset=t], bin_size)
        var none = List[Int32](length=1, fill=Int32(0))
        var pn = none.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var cnt = List[Int](length=n, fill=0)
        for r in range(n):
            cnt[Int(first_equal_cell(pk, pn, False, d, r))] += 1
        var pd = self._fp(dst)
        var kept = 0
        for u in range(n):
            if cnt[u] > 0 and cnt[u] >= min_bin_freq:
                for f in range(d):
                    pd[unsafe_offset=kept * d + f] = bin_value(pk[unsafe_offset=u * d + f], bin_size)
                kept += 1
        _ = keys^
        _ = none^
        return kept

    def ms_unique(
        mut self, centers: Int, inten: Int, iters: Int, ns: Int, d: Int, dst: Int, mut n_iter: Int
    ) raises -> Int:
        var pc = self._fp(centers)
        var pi = self._ip(inten)
        var pt = self._ip(iters)
        n_iter = 0
        for s in range(ns):
            if Int(pt[unsafe_offset=s]) > n_iter:
                n_iter = Int(pt[unsafe_offset=s])
        var rep = List[Int32](length=ns, fill=Int32(-1))
        var rv = List[Int32](length=ns, fill=Int32(0))
        var prv = rv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        for s in range(ns):
            rep[s] = first_equal_cell(pc, pi, True, d, s)
            if rep[s] >= 0:
                prv[unsafe_offset=Int(rep[s])] = pi[unsafe_offset=s]
        var pd = self._fp(dst)
        var m = 0
        for u in range(ns):
            if Int(rep[u]) != u:
                continue
            m += 1
            var rank = 0
            for v in range(ns):
                if v != u and Int(rep[v]) == v and center_greater(pc, prv, v, u, d):
                    rank += 1
            for f in range(d):
                pd[unsafe_offset=rank * d + f] = pc[unsafe_offset=u * d + f]
        _ = rv^
        return m

    def ms_suppress(mut self, sorted: Int, dd: Int, m: Int, d: Int, bw2: Float32, dst: Int) raises -> Int:
        var ps = self._fp(sorted)
        var pdd = self._fp(dd)
        var unique = List[Bool](length=m, fill=True)
        for i in range(m):
            if unique[i]:
                for j in range(m):
                    if pdd[unsafe_offset=i * m + j] <= bw2:
                        unique[j] = False
                unique[i] = True
        var po = self._fp(dst)
        var kc = 0
        for i in range(m):
            if unique[i]:
                for f in range(d):
                    po[unsafe_offset=kc * d + f] = ps[unsafe_offset=i * d + f]
                kc += 1
        return kc

    def ms_noise(mut self, labels: Int, dist: Int, n: Int, bw2: Float32) raises:
        var pl = self._ip(labels)
        var pd = self._fp(dist)
        for r in range(n):
            if not (pd[unsafe_offset=r] <= bw2):
                pl[unsafe_offset=r] = Int32(-1)

    def negate(mut self, src: Int, dst: Int, n: Int) raises:
        var ps = self._fp(src)
        var pd = self._fp(dst)
        for t in range(n):
            pd[unsafe_offset=t] = -ps[unsafe_offset=t]

    def count_neg(mut self, x: Int, n: Int) raises -> Int:
        var p = self._fp(x)
        var c = 0
        for t in range(n):
            if p[unsafe_offset=t] < Float32(0):
                c += 1
        return c

    def sign_side(mut self, src: Int, n: Int, neg: Bool, dst: Int) raises:
        var inf = Float32.MAX * Float32(2)
        var ps = self._fp(src)
        var pd = self._fp(dst)
        for t in range(n):
            var v = ps[unsafe_offset=t]
            if neg:
                pd[unsafe_offset=t] = -v if v < Float32(0) else inf
            else:
                pd[unsafe_offset=t] = inf if v < Float32(0) else v

    def ap_equal(mut self, s: Int, pref: Int, n: Int) raises -> Bool:
        var ps = self._fp(s)
        var pp = self._fp(pref)
        if n >= 2:
            var first = ps[unsafe_offset=1]
            for i in range(n):
                for j in range(n):
                    if i != j and ps[unsafe_offset=i * n + j] != first:
                        return False
        for i in range(1, n):
            if pp[unsafe_offset=i] != pp[unsafe_offset=0]:
                return False
        return True

    def set_diag(mut self, s: Int, v: Int, n: Int) raises:
        var ps = self._fp(s)
        var pv = self._fp(v)
        for i in range(n):
            ps[unsafe_offset=i * n + i] = pv[unsafe_offset=i]

    def ap_loop(
        mut self, s: Int, a: Int, r: Int, e: Int, ring: Int, n: Int, damping: Float32, max_iter: Int,
        conv_iter: Int,
    ) raises -> Int:
        return -1

    def ap_conv(mut self, e: Int, ring: Int, n: Int, conv_iter: Int, it: Int) raises -> Bool:
        var pe = self._ip(e)
        var pr = self._ip(ring)
        var K = 0
        for i in range(n):
            pr[unsafe_offset=i * conv_iter + it % conv_iter] = pe[unsafe_offset=i]
            K += Int(pe[unsafe_offset=i])
        if it < conv_iter:
            return False
        for i in range(n):
            var se = 0
            for c in range(conv_iter):
                se += Int(pr[unsafe_offset=i * conv_iter + c])
            if se != conv_iter and se != 0:
                return False
        return K > 0

    def ap_exemplars(mut self, s: Int, e: Int, n: Int, centers: Int, labels: Int) raises -> Int:
        var ps = self._fp(s)
        var pe = self._ip(e)
        var pcen = self._ip(centers)
        var plab = self._ip(labels)
        var ex = List[Int]()
        for i in range(n):
            if pe[unsafe_offset=i] != 0:
                ex.append(i)
        var K = len(ex)
        if K == 0:
            for i in range(n):
                plab[unsafe_offset=i] = Int32(-1)
            return 0
        var c = _ap_argmax_cols(ps, n, ex)
        for k in range(K):
            c[ex[k]] = k
        for k in range(K):
            var ii = List[Int]()
            for i in range(n):
                if c[i] == k:
                    ii.append(i)
            var best = 0
            var best_v = Float32(0)
            for jj in range(len(ii)):
                var acc = Float32(0)
                for q in range(len(ii)):
                    acc = ftz(acc + ps[unsafe_offset=ii[q] * n + ii[jj]])
                if jj == 0 or acc > best_v:
                    best_v = acc
                    best = jj
            ex[k] = ii[best]
        c = _ap_argmax_cols(ps, n, ex)
        for k in range(K):
            c[ex[k]] = k
        var is_center = List[Bool](length=n, fill=False)
        for i in range(n):
            is_center[ex[c[i]]] = True
        var rank = List[Int](length=n, fill=-1)
        var nc = 0
        for i in range(n):
            if is_center[i]:
                rank[i] = nc
                pcen[unsafe_offset=nc] = Int32(i)
                nc += 1
        for i in range(n):
            plab[unsafe_offset=i] = Int32(rank[ex[c[i]]])
        return nc

    def onehot(mut self, idx: Int, m: Int, kc: Int, by_row: Bool, dst: Int) raises:
        var pi = self._ip(idx)
        var pd = self._fp(dst)
        for q in range(m):
            if by_row:
                pd[unsafe_offset=q * kc + Int(pi[unsafe_offset=q])] = Float32(1)
            else:
                pd[unsafe_offset=Int(pi[unsafe_offset=q]) * kc + q] = Float32(1)

    def rand_resp(mut self, dst: Int, n: Int, kc: Int, state: UInt64) raises:
        var pd = self._fp(dst)
        for i in range(n):
            rand_resp_row(state, kc, pd, i)

    # lane w520-s3a: the k-means++ seeding's host primitives are the cluster leaf's bodies (cluster/plus_plus_cells.mojo),
    # which KMeans's host column runs too: one host body each, no slot read back inside the loop over picks
    def kpp_prepare(mut self, m: Int, nt: Int) raises:
        pass  # the host column keeps its few per-pick words in the leaf bodies

    def kpp_pot0(mut self, closest: Int, w: Int, m: Int, pot: Int) raises:
        kpp_pot0_host(self._fp(closest), self._fp_or(w), w >= 0, m, self._fp(pot))

    def kpp_draw_search(mut self, closest: Int, w: Int, m: Int, us: Int, pick: Int, nt: Int, pot: Int,
                        ids: Int) raises:
        kpp_draw_search_host(self._fp(closest), self._fp_or(w), w >= 0, m, self._fp(us), pick, nt, self._fp(pot),
                             self._ip(ids))

    def kpp_choose(mut self, dc: Int, closest: Int, w: Int, nt: Int, m: Int, ids: Int, pot: Int, picks: Int,
                   c: Int) raises:
        kpp_choose_host(self._fp(dc), self._fp(closest), self._fp_or(w), w >= 0, nt, m, self._ip(ids),
                        self._fp(pot), self._ip(picks), c)


def _ap_argmax_cols(s_m: FPtr, n: Int, cols: List[Int]) -> List[Int]:
    """argmax over `cols` of each row of S, the lowest position on a tie."""
    var out = List[Int](capacity=n)
    for i in range(n):
        var best = 0
        var bv = s_m[unsafe_offset=i * n + cols[0]]
        for q in range(1, len(cols)):
            var v = s_m[unsafe_offset=i * n + cols[q]]
            if v > bv:
                bv = v
                best = q
        out.append(best)
    return out^
