# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MiniBatchKMeans' FAST zero-copy entry (`minibatch_entry_ptr`) and its
device-gather helper (`_gather_slot`; its k-means++ copy went to the one body, lane w520-s3a), cut unchanged
from `x_cluster/minibatch_ptr.mojo`, whose module note describes the route.
`cluster_device_execute` (x_cluster/device_execution.mojo) imports the entry
inside `comptime if MBK_ZEROCOPY`. The gates (MBK_ZEROCOPY and the rest), the
message and the identical resident entry stay in `minibatch_ptr.mojo`, which
every build reads and which does not import this module.
"""
from max.gpu.host import DeviceBuffer
from cluster.impl.sum_scale_plan import spread_asked, spread_scaled
from x_cluster.bodies import SplitMix64
from x_cluster.common import nearest_all, sum_f64, greedy_kmeans_pp_indices_slot
from x_cluster.device_ops import DeviceOps
from x_cluster.minibatch import MiniBatchParams
from x_cluster.minibatch_ptr import MBK_NONFINITE_MSG, MBK_ZEROCOPY, XPtr
from core.device_pool import pool_give, pool_take
from core.device_scan import device_first_nonfinite
from x_cluster.out import ClusterOut


def _gather_slot(mut ops: DeviceOps, xs: Int, d: Int, idx: List[Int32]) raises -> Int:
    """The rows `idx` of the resident X slot `xs`, gathered on the device into
    a new slot (`common.gather_rows`' words, no host read of X)."""
    var m = len(idx)
    var ids = ops.put_i(idx)
    var dst = ops.alloc(m * d)
    ops.gather_rows(xs, d, ids, m, dst)
    return dst


# lane w520-s3a: `_kpp_indices_slot`, this module's copy of the k-means++ seeding (the stdlib log,
# otherwise the identical statements), is gone: the FAST route seeds with the one body (cluster/plus_plus_cells.mojo
# `kmeans_plusplus_indices`, through x_cluster/common.mojo `greedy_kmeans_pp_indices_slot`), as every k-means++ does.


def minibatch_entry_ptr(
    mut ops: DeviceOps, xp: XPtr, nx: Int, a: List[Float32], ip: List[Int], fp: List[Float64],
    mut out: ClusterOut,
) raises -> Bool:
    """`entries.minibatch_entry` with X read from `xp` (nx values, alive for
    the call). False (nothing done, `out` untouched) outside the switch or
    for weights, or a shape the device steps refuse before any
    work (the binding then copies X and runs `minibatch_entry`)."""
    comptime if MBK_ZEROCOPY:
        var n = ip[0]
        var d = ip[1]
        var has_w = len(ip) > 11 and ip[11] != 0
        # lane/no-bench-tuning-2: tol > 0 runs here too (the device steps
        # stop on the squared center shift); weights take `minibatch_entry`,
        # whose weighted init and draws run the same device steps
        # TOMBSTONE: MOJOLEARN_X_CLUSTER_FAST_MINIBATCH_GENERAL_OFF (old path: the unit-weight, tol <= 0 gate of the FAST Apple device steps; no A/B row) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 653e50e4f4.
        # Restore: git apply experiments/removed/MOJOLEARN_X_CLUSTER_FAST_MINIBATCH_GENERAL_OFF.patch; record in docs/TOMBSTONES.md.
        # store_history (lane w530-t11b, int word 13): these resident steps keep no host values per step, so a fit
        # that asked takes the one step loop (`minibatch_fit`), once per fit; so does compute_labels=False (int word
        # 14), whose inertia is that loop's weighted average of the batch inertias (lane w849)
        if has_w or n * d != nx or (len(ip) > 13 and ip[13] != 0) or (len(ip) > 14 and ip[14] == 0):
            return False
        var p = MiniBatchParams(
            k=ip[2], max_iter=ip[3], batch_size=ip[4], tol=fp[0], max_no_improvement=ip[5],
            init_size=ip[6], n_init=ip[7], reassignment_ratio=fp[1], seed=UInt64(ip[9]),
            has_init=ip[8] != 0, init_random=len(ip) > 10 and ip[10] != 0, history=0, labels=True,
        )
        var k = p.k
        if k < 1 or k > n:
            raise Error("MiniBatchKMeans: n_samples=" + String(n) + " should be >= n_clusters=" + String(k))
        if p.batch_size < 1:
            raise Error("MiniBatchKMeans: batch_size must be >= 1")
        if p.reassignment_ratio < 0:
            raise Error("reassignment_ratio should be >= 0")
        var batch = p.batch_size if p.batch_size < n else n
        # minibatch_fast_steps' shape caps, checked before any draw so a
        # refusal leaves nothing done
        if k * d > 4096 or k > 256 or batch > 4096:
            return False
        var n_c = k * d if p.has_init else 0
        var centers = List[Float32](capacity=n_c)
        for t in range(n_c):  # small-loop(n_c: user init center words): k * d <= 4096 checked above
            centers.append(a[t])
        var init_size = p.init_size
        if init_size <= 0:
            init_size = 3 * batch
            if init_size < k:
                init_size = 3 * k
        elif init_size < k:
            init_size = 3 * k
        if init_size > n:
            init_size = n
        var rng = SplitMix64(p.seed)
        # X straight from the caller's array: no host list, no synchronize
        # here (the stream orders every later kernel behind the copy; the
        # first read below synchronizes, and `xp` outlives the call)
        # lane/apple-fast-gap-cls2: a pooled buffer, returned below
        # (MBK_CLS2_POOL is MINIBATCH_FAST_DEV, which the enclosing switch requires)
        # TOMBSTONE: MOJOLEARN_X_CLUSTER_FAST_CLS2_MBK_POOL_OFF (old path: a fresh X buffer per FAST Apple MiniBatchKMeans fit; EXP:520 KEEP pool default) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 0c46943130.
        # Restore: git apply experiments/removed/MOJOLEARN_X_CLUSTER_FAST_CLS2_MBK_POOL_OFF.patch; record in docs/TOMBSTONES.md.
        var xbuf: DeviceBuffer[DType.float32] = pool_take["MojolearnXClusterCls2MbkXV3"](ops.ctx, nx)
        ops.ctx.enqueue_copy(dst_buf=xbuf, src_ptr=xp)
        # Python skipped its host scan (ip[12] = 1): scan the device copy
        # (MBK_FAST_DEVSCAN is MBK_ZEROCOPY, the enclosing switch)
        if len(ip) > 12 and ip[12] != 0:
            if device_first_nonfinite(ops.ctx, xbuf, nx) >= 0:
                ops.ctx.synchronize()
                pool_give["MojolearnXClusterCls2MbkXV3"](xbuf^)
                raise Error(MBK_NONFINITE_MSG)
        ops.f.append(xbuf^)
        var xs = len(ops.f) - 1

        # the validation sample: seeded row ids on the host (the serial
        # SplitMix64 stream of `minibatch_fit`), the rows gathered on the device
        var vidx = List[Int32](capacity=init_size)
        for _t in range(init_size):  # small-loop(init_size: seeded sample row ids): serial seeded draws, no data read
            vidx.append(Int32(rng.below(n)))
        var vslot = _gather_slot(ops, xs, d, vidx)
        var best = List[Float32]()
        var best_inertia = Float64(0)
        var n_init = 1 if p.has_init else p.n_init
        for it in range(n_init):  # small-loop(n_init: init restarts): each restart launches device steps
            var cand: List[Float32]
            if p.has_init:
                cand = centers.copy()
            else:
                var iidx = List[Int32](capacity=init_size)
                for _t in range(init_size):  # small-loop(init_size: seeded sample row ids): serial seeded draws, no data read
                    iidx.append(Int32(rng.below(n)))
                var picks: List[Int32]
                if p.init_random:
                    # `weighted_draw` over the 0/1 table of untaken sample
                    # positions, without the table: u * free (free = the
                    # count of untaken positions, an exact Float64 integer)
                    # searched side left lands on the (floor + 1)-th
                    # untaken position, found by stepping over the taken
                    # ones in ascending order (the same pick, word for word)
                    picks = List[Int32](capacity=k)
                    var tk = List[Int](capacity=k)
                    for c in range(k):  # small-loop(k: centers picked): k <= 256 checked above
                        var free = init_size - c
                        var r = Int(rng.unit() * Float64(free))
                        if r > free - 1:
                            r = free - 1
                        var pos = 0
                        for q in range(len(tk)):  # small-loop(tk: taken sample positions): at most k <= 256 entries
                            if tk[q] <= r:
                                r += 1
                                pos = q + 1
                        tk.insert(pos, r)
                        picks.append(iidx[r])
                    # the k picked rows of X, gathered on the device; the
                    # k x d centers come back (k * d <= 4096 words)
                    var csl = _gather_slot(ops, xs, d, picks)
                    cand = ops.get(csl, k * d)
                else:
                    # kmeans++ on the device-gathered sample, its picked
                    # rows gathered there too (`greedy_kmeans_pp`'s words)
                    var isl = _gather_slot(ops, xs, d, iidx)
                    var kp = greedy_kmeans_pp_indices_slot(ops, isl, init_size, d, k, rng)  # the one seeding body
                    picks = List[Int32](capacity=k)
                    for t in range(len(kp)):  # small-loop(k: the picked ids, widened once)
                        picks.append(Int32(kp[t]))
                    var csl = _gather_slot(ops, isl, d, picks)
                    cand = ops.get(csl, k * d)
            var vl = List[Int32]()
            var vd = List[Float32]()
            nearest_all(ops, vslot, init_size, cand, k, d, vl, vd)
            var inertia = sum_f64(vd, init_size)
            if it == 0 or inertia < best_inertia:
                best_inertia = inertia
                best = cand^

        var c = best^
        var w = List[Float32](length=k, fill=Float32(0))
        var n_steps = (p.max_iter * n) // batch
        var steps_done = 0
        # the relative tolerance, as `minibatch_fit`
        var stop_tol = Float64(0)
        if spread_asked(p.tol):
            stop_tol = spread_scaled(ops.spread_squares(xs, n, d), n, p.tol)
        if n_steps > 0:
            if not ops.minibatch_fast(
                xs, n, d, k, batch, n_steps, p.max_no_improvement, p.reassignment_ratio, p.seed, rng, c, w,
                steps_done, stop_tol, List[Float64](),
            ):
                raise Error("MiniBatchKMeans: the device steps refused a shape the zero-copy path admitted")
        var labels = List[Int32]()
        var dist = List[Float32]()
        # TOMBSTONE: MOJOLEARN_X_CLUSTER_FAST_W2_MBK_LABRG (DROPPED-noise) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
        # Tried: the row-group all-rows labelling here.
        # Restore: git apply experiments/removed/MOJOLEARN_X_CLUSTER_FAST_W2_MBK_LABRG.patch; record in docs/TOMBSTONES.md.
        nearest_all(ops, xs, n, c, k, d, labels, dist)
        # nearest_all read its labels back (a synchronize): no launch
        # still reads X; the slot's later entries are not used again
        ops.ctx.synchronize()
        pool_give["MojolearnXClusterCls2MbkXV3"](ops.f.pop(xs))
        var n_iter = (steps_done * batch + n - 1) // n
        var inertia = sum_f64(dist, n)
        out.f.append(c^)
        out.f.append(w^)
        out.i.append(labels^)
        out.s.append(inertia)
        out.s.append(Float64(steps_done))
        out.s.append(Float64(n_iter))
        return True
    return False
