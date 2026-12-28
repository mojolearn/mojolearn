# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE k-means++ SEEDING'S DEVICE PRIMITIVES, FOR A FIT THAT HOLDS ITS OWN CONTEXT (lane w520-s3a, 2026-12-20).

The one seeding body (cluster/plus_plus_cells.mojo `kmeans_plusplus_indices`) runs on x_cluster's DeviceOps for the
cluster lane's own fits. KMeans (cluster/impl/detail/kmeans.mojo) cannot import DeviceOps: DeviceOps imports the
KMeans fit (its `kmeans*` primitives), so that import would close a module cycle. `KmeansPlusPlusDeviceOps` below is
the seeding's primitives on the caller's context over the caller's buffers, and every launch schedule it runs is the
one DeviceOps runs, because both call the functions of this module:

  sqdist_enqueue      the pairwise squared distances (the tiled kernel where the column's threadgroup page holds it,
                      else one thread per cell; both `sqeuclidean_rows`' chain), moved here from x_cluster/device_ops.mojo
  gather_rows_enqueue a block per row (moved likewise)
  ff_fold_enqueue     the float-float fold's chunk passes (`ff_chunk_kernel` until one value is left), was DeviceOps
                      `_fold`
  kpp_pot0_enqueue, kpp_draw_search_enqueue, kpp_choose_enqueue   the seeding's three steps on the rule's cells
                      (cluster/plus_plus_cells.mojo), with the picks, the potential and the chosen candidate left
                      on the device: the tuned no-sync form (lane/gap-nv-classical2, KMEANS_FAST_PP_NOSYNC's A/B)

Imports no module that imports the KMeans fit (x_cluster/device_post.mojo, x_cluster/bodies.mojo, the cluster leaf).
"""
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import stack_allocation
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from checks.kernel_matrix import TARGET_COLUMN, lib_smem_page_fits_for
from checks.numerics import ftz, identical_mul
from neighbors.impl.distance.detail.distance_cells import l2_unexp_core  # lane w530-t3: the one distance body
from cluster.plus_plus_cells import (
    KmeansPlusPlusOps, sqdist_cell, FM_FF, FM_MIN, FM_PROD, FM_VAL, FM_WMIN, FOLD_CHUNK, kpp_search_cell,
    kpp_draw_cell, kpp_best_cell, kpp_take_cell,
)
from x_cluster.bodies import FPtr, IPtr
from x_cluster.device_post import ff_chunk_kernel, pgrid, PTPB, RTPB

comptime KPP_TPB = 128


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def _sqdist_kernel(a: FPtr, na: Int32, b: FPtr, nb: Int32, d: Int32, dst: FPtr):
    var t = _tid()
    if t < Int(na) * Int(nb):
        sqdist_cell(a, Int(na), b, Int(nb), Int(d), dst, t)


def _gather_rows_kernel(src: FPtr, d: Int32, idx: IPtr, m: Int32, dst: FPtr):
    """Block t copies row idx[t] (no division per element)."""
    var t = Int(block_idx.x)
    var dd = Int(d)
    if t < Int(m):
        var s0 = Int(idx[unsafe_offset=t]) * dd
        var d0 = t * dd
        var f = Int(thread_idx.x)
        while f < dd:
            dst[unsafe_offset=d0 + f] = src[unsafe_offset=s0 + f]
            f += Int(block_dim.x)


# lane/neural-pass112 (2026-10-02): the pairwise squared distances in tiles.
# `_sqdist_kernel` is one thread per cell, each reading its two rows from
# device memory (M4, istella 10K x 220 self-distances for MeanShift's
# bandwidth: 0.63 s). Here a block owns SQT_B x SQT_B cells and stages
# SQT_K features of its SQT_B rows of a and of b in threadgroup memory;
# each thread folds SQT_R x SQT_R cells, every cell its own chain over the
# features ascending with `sqeuclidean_rows`' statements (the staged words are
# already flushed: ftz is idempotent), so every word is the same.
# The per-cell `_sqdist_kernel` stays for a column whose threadgroup page
# does not hold SQT_BYTES and for empty shapes. Its forcing switch
# `-D MOJOLEARN_XC_SQDIST_TILED_OFF` was no faster and is gone (A/B
# nvc-ab-20261124T115722Z-d8f8b2, NVIDIA L40S: 10 cells, median 1.00).
# TOMBSTONE: MOJOLEARN_XC_SQDIST_TILED_OFF (old path no faster: NV L40S 10 cells, median 1.00, 0.98..1.07) deleted 2026-11-24 by lane/o3-decomp (ab-outcome-3); code recoverable at 8e05d20993.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XC_SQDIST_TILED_OFF.ab-outcome-3.patch
comptime SQT_R = 4
comptime SQT_TD = 16
comptime SQT_B = SQT_R * SQT_TD
comptime SQT_K = 16
comptime SQT_BYTES = 2 * SQT_B * SQT_K * 4
comptime SQDIST_TILED = lib_smem_page_fits_for[TARGET_COLUMN, SQT_BYTES]()


def _sqdist_tiled_kernel(a: FPtr, na: Int32, b: FPtr, nb: Int32, d: Int32, dst: FPtr):
    var NA = Int(na)
    var NB = Int(nb)
    var D = Int(d)
    var tid = Int(thread_idx.x)
    var ti = tid // SQT_TD
    var tj = tid % SQT_TD
    var i0 = Int(block_idx.y) * SQT_B
    var j0 = Int(block_idx.x) * SQT_B
    var sa = stack_allocation[SQT_B * SQT_K, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var sb = stack_allocation[SQT_B * SQT_K, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var acc = SIMD[DType.float32, SQT_R * SQT_R](0)
    var f0 = 0
    while f0 < D:
        var kc = min(SQT_K, D - f0)
        barrier()
        for u in range(tid, SQT_B * SQT_K, SQT_TD * SQT_TD):
            var r = u // SQT_K
            var k = u % SQT_K
            var ra = i0 + r
            var rb = j0 + r
            var ok = k < kc
            sa[unsafe_offset=u] = ftz(a[unsafe_offset=min(ra, NA - 1) * D + f0 + min(k, kc - 1)]) if (ok and ra < NA) else Float32(0)
            sb[unsafe_offset=u] = ftz(b[unsafe_offset=min(rb, NB - 1) * D + f0 + min(k, kc - 1)]) if (ok and rb < NB) else Float32(0)
        barrier()
        for k in range(kc):
            var av = SIMD[DType.float32, SQT_R]()
            var bv = SIMD[DType.float32, SQT_R]()
            comptime for q in range(SQT_R):
                av[q] = sa[unsafe_offset=(ti + q * SQT_TD) * SQT_K + k]
                bv[q] = sb[unsafe_offset=(tj + q * SQT_TD) * SQT_K + k]
            comptime for qi in range(SQT_R):
                comptime for qj in range(SQT_R):
                    # distance_cells.mojo's step (lane w530-t3: the one body)
                    acc[qi * SQT_R + qj] = l2_unexp_core(acc[qi * SQT_R + qj], av[qi], bv[qj])
        f0 += kc
    comptime for qi in range(SQT_R):
        comptime for qj in range(SQT_R):
            var i = i0 + ti + qi * SQT_TD
            var j = j0 + tj + qj * SQT_TD
            if i < NA and j < NB:
                dst[unsafe_offset=i * NB + j] = acc[qi * SQT_R + qj]


def sqdist_enqueue(ctx: DeviceContext, pa: FPtr, na: Int, pb: FPtr, nb: Int, d: Int, po: FPtr) raises:
    """out[i * nb + j] = distance_cells.mojo `sqeuclidean_rows` of a[i] and b[j], enqueued (DeviceOps `sqdist`'s
    schedule)."""
    comptime if SQDIST_TILED:
        if na > 0 and nb > 0 and d > 0:
            ctx.enqueue_function[_sqdist_tiled_kernel](
                pa, Int32(na), pb, Int32(nb), Int32(d), po,
                grid_dim=((nb + SQT_B - 1) // SQT_B, (na + SQT_B - 1) // SQT_B), block_dim=SQT_TD * SQT_TD,
            )
            return
    var cells = na * nb
    ctx.enqueue_function[_sqdist_kernel](
        pa, Int32(na), pb, Int32(nb), Int32(d), po,
        grid_dim=(cells + KPP_TPB - 1) // KPP_TPB if cells > 0 else 1, block_dim=KPP_TPB,
    )


def gather_rows_enqueue(ctx: DeviceContext, ps: FPtr, d: Int, pi: IPtr, m: Int, pd: FPtr) raises:
    """dst[t * d + f] = src[idx[t] * d + f], t < m: a block a row, as wide as the row (lane/neural-pass133: 4096
    blocks of 128 threads for 15-word taxi rows cost the minibatch step more than its assignment)."""
    ctx.enqueue_function[_gather_rows_kernel](
        ps, Int32(d), pi, Int32(m), pd, grid_dim=max(m, 1), block_dim=min(KPP_TPB, max(32, (d + 31) // 32 * 32)),
    )


def ff_fold_enqueue(ctx: DeviceContext, mode: Int, pa: FPtr, pb: FPtr, pc: FPtr, n: Int, oh: FPtr, ol: FPtr,
                    idx: Int, mut scratch: List[DeviceBuffer[DType.float32]]) raises:
    """The float-float fold of n elements of `mode` into oh/ol[idx], enqueued: chunk passes until one value is left
    (x_cluster/post_bodies.mojo's module note). The partial totals are new buffers appended to `scratch`, alive as long
    as the caller keeps it (the stream reads them later)."""
    if n <= 0:
        scratch.append(ctx.enqueue_create_buffer[DType.float32](1))
        ctx.enqueue_memset(scratch[len(scratch) - 1], Float32(0))
        var z = scratch[len(scratch) - 1].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[ff_chunk_kernel](
            Int32(FM_VAL), z, z, z, Int32(0), oh, ol, Int32(idx), grid_dim=1, block_dim=RTPB,
        )
        return
    var nch = (n + FOLD_CHUNK - 1) // FOLD_CHUNK
    var md = mode
    var a = pa
    var b = pb
    var c = pc
    var cnt = n
    while True:  # driver-loop: over the fold's levels (log_1024 n passes)
        if nch == 1:
            ctx.enqueue_function[ff_chunk_kernel](
                Int32(md), a, b, c, Int32(cnt), oh, ol, Int32(idx), grid_dim=1, block_dim=RTPB,
            )
            return
        scratch.append(ctx.enqueue_create_buffer[DType.float32](nch))
        var th = scratch[len(scratch) - 1].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        scratch.append(ctx.enqueue_create_buffer[DType.float32](nch))
        var tl = scratch[len(scratch) - 1].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[ff_chunk_kernel](
            Int32(md), a, b, c, Int32(cnt), th, tl, Int32(0), grid_dim=nch, block_dim=RTPB,
        )
        md = FM_FF
        a = th
        b = tl
        c = th
        cnt = nch
        nch = (nch + FOLD_CHUNK - 1) // FOLD_CHUNK


def _kpp_draw_search_kernel(mode: Int32, a: FPtr, b: FPtr, th: FPtr, tl: FPtr, n: Int32, us: FPtr, pick: Int32,
                            nt: Int32, pot: FPtr, ids: IPtr):
    """Draw t of the pick: `kpp_draw_cell` (u * pot, float-float) then `kpp_search_cell` over the running table."""
    var t = _tid()
    if t < Int(nt):
        var at = 2 * (Int(pick) * Int(nt) + t)
        var v = kpp_draw_cell(us[unsafe_offset=at], us[unsafe_offset=at + 1], pot[unsafe_offset=0], pot[unsafe_offset=1])
        ids[unsafe_offset=t] = Int32(kpp_search_cell(Int(mode), a, b, th, tl, Int(n), v.hi, v.lo))


def _kpp_choose_kernel(ph: FPtr, pl: FPtr, nt: Int32, ids: IPtr, pot: FPtr, picks: IPtr, c: Int32, best: IPtr):
    """One thread: `kpp_best_cell` (the first strict minimum), then pot, picks[c] and the chosen candidate's index
    for the take, all on the device (the tuned no-sync form: no read-back per pick)."""
    if _tid() != 0:
        return
    var b = kpp_best_cell(ph, pl, Int(nt))
    pot[unsafe_offset=0] = ph[unsafe_offset=b]
    pot[unsafe_offset=1] = pl[unsafe_offset=b]
    picks[unsafe_offset=Int(c)] = ids[unsafe_offset=b]
    best[unsafe_offset=0] = Int32(b)


def _kpp_take_kernel(dc: FPtr, closest: FPtr, m: Int32, best: IPtr):
    """Row j: `kpp_take_cell` of the chosen candidate's distances (its index read on the device)."""
    var j = _tid()
    if j < Int(m):
        kpp_take_cell(dc.unsafe_offset(Int(best[unsafe_offset=0]) * Int(m)), closest, j)


struct KppWork(Copyable, Movable):
    """Every scratch buffer of one seeding's loop over picks, made ONCE before it (as KMEANS_FAST_PP_NOSYNC's form
    made its candidates / costs / scan buffers once) and reused by every pick: the fold's partial totals per level
    (level 0 also the search's chunk totals), the candidates' potentials (hi then lo, 2 x n_trials), the chosen
    candidate's index, and a zero word for an empty fold. Reuse is ordered by the one stream: a launch that reads a
    buffer is queued before the next launch that rewrites it. Lives in the ops value until its seeding drained."""
    var lh: List[DeviceBuffer[DType.float32]]
    var ll: List[DeviceBuffer[DType.float32]]
    var pots: DeviceBuffer[DType.float32]
    var best: DeviceBuffer[DType.int32]
    var zero: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, m: Int, nt: Int) raises:
        self.lh = List[DeviceBuffer[DType.float32]]()
        self.ll = List[DeviceBuffer[DType.float32]]()
        var nch = max((m + FOLD_CHUNK - 1) // FOLD_CHUNK, 1)
        self.lh.append(ctx.enqueue_create_buffer[DType.float32](nch))
        self.ll.append(ctx.enqueue_create_buffer[DType.float32](nch))
        while nch > 1:  # driver-loop: over the fold's levels (log_1024 m sizes)
            nch = (nch + FOLD_CHUNK - 1) // FOLD_CHUNK
            if nch > 1:
                self.lh.append(ctx.enqueue_create_buffer[DType.float32](nch))
                self.ll.append(ctx.enqueue_create_buffer[DType.float32](nch))
        self.pots = ctx.enqueue_create_buffer[DType.float32](2 * max(nt, 1))
        self.best = ctx.enqueue_create_buffer[DType.int32](1)
        self.zero = ctx.enqueue_create_buffer[DType.float32](1)
        ctx.enqueue_memset(self.zero, Float32(0))

    def h(mut self, level: Int) -> FPtr:
        return self.lh[level].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def l(mut self, level: Int) -> FPtr:
        return self.ll[level].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def ff_fold_work_enqueue(ctx: DeviceContext, mode: Int, pa: FPtr, pb: FPtr, pc: FPtr, n: Int, oh: FPtr, ol: FPtr,
                         idx: Int, mut work: KppWork) raises:
    """`ff_fold_enqueue`'s launches (the same kernels, grids and order, so the same words) with its partial totals in
    the seeding's preallocated level buffers: no allocation. `n` is at most the m `work` was made for."""
    if n <= 0:
        var z = work.zero.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[ff_chunk_kernel](
            Int32(FM_VAL), z, z, z, Int32(0), oh, ol, Int32(idx), grid_dim=1, block_dim=RTPB,
        )
        return
    var nch = (n + FOLD_CHUNK - 1) // FOLD_CHUNK
    var md = mode
    var a = pa
    var b = pb
    var c = pc
    var cnt = n
    var level = 0
    while True:  # driver-loop: over the fold's levels (log_1024 n passes)
        if nch == 1:
            ctx.enqueue_function[ff_chunk_kernel](
                Int32(md), a, b, c, Int32(cnt), oh, ol, Int32(idx), grid_dim=1, block_dim=RTPB,
            )
            return
        var th = work.h(level)
        var tl = work.l(level)
        ctx.enqueue_function[ff_chunk_kernel](
            Int32(md), a, b, c, Int32(cnt), th, tl, Int32(0), grid_dim=nch, block_dim=RTPB,
        )
        md = FM_FF
        a = th
        b = tl
        c = th
        cnt = nch
        nch = (nch + FOLD_CHUNK - 1) // FOLD_CHUNK
        level += 1


def kpp_pot0_enqueue(ctx: DeviceContext, pc: FPtr, pw: FPtr, weighted: Bool, m: Int, pot: FPtr,
                     mut work: KppWork) raises:
    """pot[0..1] = the fold of closest (times pw when weighted), enqueued (`kpp_pot0_host`'s words)."""
    ff_fold_work_enqueue(ctx, FM_PROD if weighted else FM_VAL, pc, pw, pc, m, pot, pot.unsafe_offset(1), 0, work)


def kpp_draw_search_enqueue(ctx: DeviceContext, pc: FPtr, pw: FPtr, weighted: Bool, m: Int, us: FPtr, pick: Int,
                            nt: Int, pot: FPtr, pids: IPtr, mut work: KppWork) raises:
    """ids[t] = the row draw t of pick `pick` lands on, enqueued: the chunk totals (`ff_chunk_kernel`, into the level-0
    buffers), then one thread per draw (`kpp_draw_search_host`'s words). Nothing allocated, nothing read back."""
    var mode = FM_PROD if weighted else FM_VAL
    var nch = (m + FOLD_CHUNK - 1) // FOLD_CHUNK
    var th = work.h(0)
    var tl = work.l(0)
    ctx.enqueue_function[ff_chunk_kernel](
        Int32(mode), pc, pw, pc, Int32(m), th, tl, Int32(0), grid_dim=nch, block_dim=RTPB,
    )
    ctx.enqueue_function[_kpp_draw_search_kernel](  # small-launch(nt: the pick's 2 + log(k) draws, one thread each)
        Int32(mode), pc, pw, th, tl, Int32(m), us, Int32(pick), Int32(nt), pot, pids,
        grid_dim=pgrid(nt), block_dim=PTPB,
    )


def kpp_choose_enqueue(ctx: DeviceContext, dc: FPtr, pc: FPtr, pw: FPtr, weighted: Bool, nt: Int, m: Int,
                       pids: IPtr, pot: FPtr, picks: IPtr, c: Int, mut work: KppWork) raises:
    """The pick's candidates' potentials (one fold each, into the preallocated potentials), the first strict minimum
    chosen, taken and recorded, all enqueued (`kpp_choose_host`'s words). Nothing allocated, nothing read back."""
    var ph = work.pots.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    for t in range(nt):  # small-loop(nt: the pick's candidates, one fold launch each)
        ff_fold_work_enqueue(ctx, FM_WMIN if weighted else FM_MIN, dc.unsafe_offset(t * m), pc, pw, m, ph, ph.unsafe_offset(nt), t, work)
    var best = work.best.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[_kpp_choose_kernel](  # small-launch(1: the argmin over 2 + log(k) potentials)
        ph, ph.unsafe_offset(nt), Int32(nt), pids, pot, picks, Int32(c), best, grid_dim=1, block_dim=32,
    )
    ctx.enqueue_function[_kpp_take_kernel](dc, pc, Int32(m), best, grid_dim=pgrid(m), block_dim=PTPB)


struct KmeansPlusPlusDeviceOps(KmeansPlusPlusOps):
    """The seeding's primitives on a caller's context (module note): float slots are device buffers (the caller's X
    and centers ADOPTED as views, never copied; the rest new), int slots likewise. Every launch is the schedule
    DeviceOps runs (the functions above), so the picks are DeviceOps's and the host columns'."""
    var ctx: DeviceContext
    var f: List[DeviceBuffer[DType.float32]]
    var i: List[DeviceBuffer[DType.int32]]
    var work: List[KppWork]
    var pend: List[List[Float32]]
    var pend_i: List[List[Int32]]

    def __init__(out self, ctx: DeviceContext):
        self.ctx = ctx.copy()
        self.f = List[DeviceBuffer[DType.float32]]()
        self.i = List[DeviceBuffer[DType.int32]]()
        self.work = List[KppWork]()
        self.pend = List[List[Float32]]()
        self.pend_i = List[List[Int32]]()

    def __deinit__(deinit self):
        try:
            self.ctx.synchronize()  # the buffers and the pending sources die with this value: drain first
        except:
            pass

    def _sync(mut self) raises:
        self.ctx.synchronize()
        self.pend = List[List[Float32]]()
        self.pend_i = List[List[Int32]]()

    def _fp(mut self, slot: Int) -> FPtr:
        return self.f[slot].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def _ip(mut self, slot: Int) -> IPtr:
        return self.i[slot].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def adopt(mut self, mut buf: DeviceBuffer[DType.float32], n: Int) raises -> Int:
        """A float slot over the first `n` words of the caller's device buffer (a view; the caller keeps it alive)."""
        self.f.append(buf.create_sub_buffer[DType.float32](0, n))
        return len(self.f) - 1

    def put(mut self, v: List[Float32]) raises -> Int:
        var n = len(v)
        self.f.append(self.ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1))
        if n > 0:
            self.pend.append(v.copy())
            self.ctx.enqueue_copy(dst_buf=self.f[len(self.f) - 1], src_ptr=self.pend[len(self.pend) - 1].unsafe_ptr())
        return len(self.f) - 1

    def put_i(mut self, v: List[Int32]) raises -> Int:
        var n = len(v)
        self.i.append(self.ctx.enqueue_create_buffer[DType.int32](n if n > 0 else 1))
        if n > 0:
            self.pend_i.append(v.copy())
            self.ctx.enqueue_copy(dst_buf=self.i[len(self.i) - 1],
                                  src_ptr=self.pend_i[len(self.pend_i) - 1].unsafe_ptr())
        return len(self.i) - 1

    def zeros_i(mut self, n: Int) raises -> Int:
        self.i.append(self.ctx.enqueue_create_buffer[DType.int32](n if n > 0 else 1))
        self.ctx.enqueue_memset(self.i[len(self.i) - 1], Int32(0))
        return len(self.i) - 1

    def alloc(mut self, n: Int) raises -> Int:
        self.f.append(self.ctx.enqueue_create_buffer[DType.float32](n if n > 0 else 1))
        return len(self.f) - 1

    def get_i(mut self, slot: Int, n: Int) raises -> List[Int32]:
        var out = List[Int32](length=n, fill=Int32(0))
        if n > 0:
            var view = self.i[slot].create_sub_buffer[DType.int32](0, n)
            self.ctx.enqueue_copy(dst_ptr=out.unsafe_ptr(), src_buf=view)
        self._sync()
        return out^

    def set_i(mut self, slot: Int, v: List[Int32]) raises:
        var n = len(v)
        if n == 0:
            return
        var view = self.i[slot].create_sub_buffer[DType.int32](0, n)
        self.pend_i.append(v.copy())
        self.ctx.enqueue_copy(dst_buf=view, src_ptr=self.pend_i[len(self.pend_i) - 1].unsafe_ptr())

    def gather_rows(mut self, src: Int, d: Int, idx: Int, m: Int, dst: Int) raises:
        gather_rows_enqueue(self.ctx, self._fp(src), d, self._ip(idx), m, self._fp(dst))

    def sqdist(mut self, a: Int, na: Int, b: Int, nb: Int, d: Int, dst: Int) raises:
        sqdist_enqueue(self.ctx, self._fp(a), na, self._fp(b), nb, d, self._fp(dst))

    def kpp_prepare(mut self, m: Int, nt: Int) raises:
        """The seeding's loop buffers, made once before the loop over picks (`KppWork`)."""
        self.work = List[KppWork]()
        self.work.append(KppWork(self.ctx, m, nt))

    def kpp_pot0(mut self, closest: Int, w: Int, m: Int, pot: Int) raises:
        var pc = self._fp(closest)
        kpp_pot0_enqueue(self.ctx, pc, self._fp(w) if w >= 0 else pc, w >= 0, m, self._fp(pot), self.work[0])

    def kpp_draw_search(mut self, closest: Int, w: Int, m: Int, us: Int, pick: Int, nt: Int, pot: Int,
                        ids: Int) raises:
        var pc = self._fp(closest)
        kpp_draw_search_enqueue(self.ctx, pc, self._fp(w) if w >= 0 else pc, w >= 0, m, self._fp(us), pick, nt,
                                self._fp(pot), self._ip(ids), self.work[0])

    def kpp_choose(mut self, dc: Int, closest: Int, w: Int, nt: Int, m: Int, ids: Int, pot: Int, picks: Int,
                   c: Int) raises:
        var pc = self._fp(closest)
        kpp_choose_enqueue(self.ctx, self._fp(dc), pc, self._fp(w) if w >= 0 else pc, w >= 0, nt, m, self._ip(ids),
                           self._fp(pot), self._ip(picks), c, self.work[0])
