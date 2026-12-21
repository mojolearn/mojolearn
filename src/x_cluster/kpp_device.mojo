# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE k-means++ SEEDING'S DEVICE PRIMITIVES, FOR A FIT THAT HOLDS ITS OWN CONTEXT (lane w520-s3a, 2026-12-20).

The one seeding body (cluster/plus_plus_cells.mojo `kmeans_plusplus_indices`) runs on x_cluster's DeviceOps for the
cluster lane's own fits. KMeans (cluster/impl/detail/kmeans.mojo) cannot import DeviceOps: DeviceOps imports the
KMeans fit (its `kmeans*` primitives), so that import would close a module cycle. `KmeansPlusPlusDeviceOps` below is
the seeding's primitives on the caller's context over the caller's buffers, and every launch schedule it runs is the
one DeviceOps runs, because both call the functions of this module:

  sqdist_enqueue      the pairwise squared distances (the tiled kernel where the column's threadgroup page holds it,
                      else one thread per cell; both `sq_dist_rows`' chain), moved here from x_cluster/device_ops.mojo
  gather_rows_enqueue a block per row (moved likewise)
  ff_fold_enqueue     the float-float fold's chunk passes (`ff_chunk_kernel` until one value is left), was DeviceOps
                      `_fold`
  kpp_search_enqueue  the cumulative table's chunk totals, then one search per draw (`kpp_search_kernel`), was
                      DeviceOps `kpp_search`

Imports no module that imports the KMeans fit (x_cluster/device_post.mojo, x_cluster/bodies.mojo, the cluster leaf).
"""
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import stack_allocation
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from checks.kernel_matrix import TARGET_COLUMN, lib_smem_page_fits_for
from checks.numerics import ftz, identical_mul
from cluster.plus_plus_cells import (
    KmeansPlusPlusOps, sqdist_cell, ff_of_f64, FM_FF, FM_MIN, FM_PROD, FM_VAL, FM_WMIN, FOLD_CHUNK,
)
from x_cluster.bodies import FPtr, IPtr
from x_cluster.device_post import ff_chunk_kernel, kpp_search_kernel, kpp_take_kernel, pgrid, PTPB, RTPB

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
        var s0 = Int(idx[t]) * dd
        var d0 = t * dd
        var f = Int(thread_idx.x)
        while f < dd:
            dst[d0 + f] = src[s0 + f]
            f += Int(block_dim.x)


# lane/neural-pass112 (2026-10-02): the pairwise squared distances in tiles.
# `_sqdist_kernel` is one thread per cell, each reading its two rows from
# device memory (M4, istella 10K x 220 self-distances for MeanShift's
# bandwidth: 0.63 s). Here a block owns SQT_B x SQT_B cells and stages
# SQT_K features of its SQT_B rows of a and of b in threadgroup memory;
# each thread folds SQT_R x SQT_R cells, every cell its own chain over the
# features ascending with `sq_dist_rows`' statements (the staged words are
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
            sa[u] = ftz(a[min(ra, NA - 1) * D + f0 + min(k, kc - 1)]) if (ok and ra < NA) else Float32(0)
            sb[u] = ftz(b[min(rb, NB - 1) * D + f0 + min(k, kc - 1)]) if (ok and rb < NB) else Float32(0)
        barrier()
        for k in range(kc):
            var av = SIMD[DType.float32, SQT_R]()
            var bv = SIMD[DType.float32, SQT_R]()
            comptime for q in range(SQT_R):
                av[q] = sa[(ti + q * SQT_TD) * SQT_K + k]
                bv[q] = sb[(tj + q * SQT_TD) * SQT_K + k]
            comptime for qi in range(SQT_R):
                comptime for qj in range(SQT_R):
                    var t = ftz(av[qi] - bv[qj])
                    acc[qi * SQT_R + qj] = ftz(acc[qi * SQT_R + qj] + ftz(identical_mul(t, t)))
        f0 += kc
    comptime for qi in range(SQT_R):
        comptime for qj in range(SQT_R):
            var i = i0 + ti + qi * SQT_TD
            var j = j0 + tj + qj * SQT_TD
            if i < NA and j < NB:
                dst[i * NB + j] = acc[qi * SQT_R + qj]


def sqdist_enqueue(ctx: DeviceContext, pa: FPtr, na: Int, pb: FPtr, nb: Int, d: Int, po: FPtr) raises:
    """out[i * nb + j] = `sq_dist_rows` of a[i] and b[j], enqueued (DeviceOps `sqdist`'s schedule)."""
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


def kpp_search_enqueue(ctx: DeviceContext, pc: FPtr, pw: FPtr, weighted: Bool, m: Int, vs: List[Float64],
                       pids: IPtr, mut scratch: List[DeviceBuffer[DType.float32]],
                       mut pend: List[List[Float32]]) raises:
    """ids[t] = `kpp_search_cell` of vs[t] over the running table of `pc` (times `pw` when weighted), enqueued: the
    chunk totals, then one thread per draw. The draws' float-float words are uploaded from a copy kept in `pend` until
    the caller's next synchronize."""
    var mode = FM_PROD if weighted else FM_VAL
    var nch = (m + FOLD_CHUNK - 1) // FOLD_CHUNK
    scratch.append(ctx.enqueue_create_buffer[DType.float32](max(nch, 1)))
    var th = scratch[len(scratch) - 1].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    scratch.append(ctx.enqueue_create_buffer[DType.float32](max(nch, 1)))
    var tl = scratch[len(scratch) - 1].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[ff_chunk_kernel](
        Int32(mode), pc, pw, pc, Int32(m), th, tl, Int32(0), grid_dim=nch, block_dim=RTPB,
    )
    var vh = List[Float32](capacity=2 * len(vs))
    for t in range(len(vs)):  # small-loop(vs: candidate uniforms): 2 + log(k) values per kmeans++ pick
        var v = ff_of_f64(vs[t])
        vh.append(v.hi)
        vh.append(v.lo)
    scratch.append(ctx.enqueue_create_buffer[DType.float32](max(len(vh), 1)))
    pend.append(vh^)
    if len(vs) > 0:
        ctx.enqueue_copy(dst_buf=scratch[len(scratch) - 1], src_ptr=pend[len(pend) - 1].unsafe_ptr())
    var pv = scratch[len(scratch) - 1].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[kpp_search_kernel](
        Int32(mode), pc, pw, th, tl, Int32(m), pv, Int32(len(vs)), pids, grid_dim=pgrid(len(vs)), block_dim=PTPB,
    )


struct KmeansPlusPlusDeviceOps(KmeansPlusPlusOps):
    """The seeding's primitives on a caller's context (module note): float slots are device buffers (the caller's X
    and centers ADOPTED as views, never copied; the rest new), int slots likewise. Every launch is the schedule
    DeviceOps runs (the functions above), so the picks are DeviceOps's and the host columns'."""
    var ctx: DeviceContext
    var f: List[DeviceBuffer[DType.float32]]
    var i: List[DeviceBuffer[DType.int32]]
    var scratch: List[DeviceBuffer[DType.float32]]
    var pend: List[List[Float32]]
    var pend_i: List[List[Int32]]

    def __init__(out self, ctx: DeviceContext):
        self.ctx = ctx.copy()
        self.f = List[DeviceBuffer[DType.float32]]()
        self.i = List[DeviceBuffer[DType.int32]]()
        self.scratch = List[DeviceBuffer[DType.float32]]()
        self.pend = List[List[Float32]]()
        self.pend_i = List[List[Int32]]()

    def __del__(deinit self):
        try:
            self.ctx.synchronize()  # the buffers and the pending sources die with this value: drain first
        except:
            pass

    def _sync(mut self) raises:
        self.ctx.synchronize()
        self.scratch = List[DeviceBuffer[DType.float32]]()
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

    def _read_ff(mut self, o: Int, nt: Int) raises -> List[Float64]:
        var h = List[Float32](length=2 * nt, fill=Float32(0))
        self.ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=self.f[o].create_sub_buffer[DType.float32](0, 2 * nt))
        self._sync()
        var out = List[Float64](capacity=nt)
        for t in range(nt):  # small-loop(nt: the folds' float-float words)
            out.append(Float64(h[t]) + Float64(h[nt + t]))
        return out^

    def sum_ff(mut self, a: Int, b: Int, c: Int, n: Int, mode: Int) raises -> Float64:
        var o = self.alloc(2)
        self.ctx.enqueue_memset(self.f[o], Float32(0))
        var po = self._fp(o)
        ff_fold_enqueue(self.ctx, mode, self._fp(a), self._fp(b if b >= 0 else a), self._fp(c if c >= 0 else a), n,
                        po, po + 1, 0, self.scratch)
        return self._read_ff(o, 1)[0]

    def kpp_search(mut self, closest: Int, w: Int, m: Int, vs: List[Float64], ids: Int) raises:
        var pc = self._fp(closest)
        kpp_search_enqueue(self.ctx, pc, self._fp(w) if w >= 0 else pc, w >= 0, m, vs, self._ip(ids), self.scratch,
                           self.pend)

    def kpp_pots(mut self, dc: Int, closest: Int, w: Int, nt: Int, m: Int) raises -> List[Float64]:
        var o = self.alloc(2 * nt)
        self.ctx.enqueue_memset(self.f[o], Float32(0))
        var po = self._fp(o)
        var pc = self._fp(closest)
        var pw = self._fp(w) if w >= 0 else pc
        for t in range(nt):  # small-loop(nt: the pick's candidates, one fold each)
            ff_fold_enqueue(self.ctx, FM_WMIN if w >= 0 else FM_MIN, self._fp(dc) + t * m, pc, pw, m, po, po + nt, t,
                            self.scratch)
        return self._read_ff(o, nt)

    def kpp_take(mut self, dc: Int, closest: Int, best: Int, m: Int) raises:
        self.ctx.enqueue_function[kpp_take_kernel](
            self._fp(dc) + best * m, self._fp(closest), Int32(m), grid_dim=pgrid(m), block_dim=PTPB,
        )
