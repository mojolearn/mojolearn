# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Device-resident matrices for the decomp lane's GPU binding (lane
decomp-apple, 2026-09-28). The host API (x_decomp/api.mojo) uploads every
input and downloads every output of every call, with two syncs and fresh
buffers each time; on Apple that was most of a fit (ew over 1M x 5: ~3 ms a
call, against ~0.3 ms on AMD). Here a matrix lives in a pooled device
buffer named by an integer id; the elementwise, product, fold and distance
entries launch on ids with NO sync, and only `dev_download` waits. The
kernels and their launch sequences are DevExec's own (x_decomp/device.mojo
launch_*), so every value is the same bits as the host API.

POOL: a freed buffer is kept and handed to the next request that fits
(capacity >= n and <= 2n), so a fit allocates each shape once. The one
DeviceContext runs its work in order, so a buffer reused by a later launch
is written only after every earlier launch that read it. Free capacity past
POOL_KEEP_BYTES is released after a sync."""
from core.classical_fast_nvamd import CF_IDN_CD_RESIDENT, CF_IDN_SVD_RESIDENT, CF_IDN_LU_RESIDENT, CF_IDN_CODE_RESIDENT, CF_IDN_EIGH_RESIDENT
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_zero import enqueue_fill
from core.admitted_finite_status import enqueue_finite_word
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL
from core.device_pool import pool_give, pool_take
from core.device_scan import device_first_nonfinite
from core.admitted_finite_status import enqueue_finite_word

from x_decomp.cells import F32Ptr, I32Ptr, LARS_ROW_EXTRA, OP_SCALE, OP_SELECT, ew_cell, rand_cell
from core.philox import philox4x32_10
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import HostBuffer
from core.device_scan import NONFINITE_NONE, SCAN_TPB, _scan_blocks, nonfinite_partial_kernel, min_partials_kernel
from x_decomp.moves import MOVE_FILL0, MOVE_LAST, MOVE_TAKE_ROWS
from x_decomp.moves_device import launch_move
from x_decomp.device import (
    _down,
    _up_into,
    absmax_scratch,
    colsum_scratch,
    launch_absmax,
    orth_on_device,
    orth_on_device_diag,
    gemm_scratch,
    launch_colsum,
    launch_ew,
    launch_gemm,
    launch_project,
    PROJECT_TILED,
    launch_rowsum,
    launch_sqdist,
    launch_trisolve,
    launch_knn_select,
    rand_kernel,
    als_scratch,
    launch_als_rows,
    launch_lda_bound,
    launch_lda_rows,
    rowsum_scratch,
    TPB,
    _blocks,
    xd_ctx,
    _up_i,
    cd_rows_kernel,
    DevExec,
    IDN_QR_R_DIRECT,
    lasso_rows_kernel,
    lars_rows_kernel,
    omp_rows_kernel,
    LU_SCAL_LEN,
    launch_lu,
    _down_i,
    _p,
)
from x_decomp.qr_bounded import QRB_CELLS
from x_decomp.jacobi_par import PJ_TPB, sym_from_triangle_kernel
from decomposition.linalg_types import _validate_shape
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock, shared_slot_wait_lock

comptime POOL_KEEP_BYTES = 1 << 30
comptime POOL_CLASSES = 40
#: at most this many free buffers wait in the pool: every live Metal buffer
#: costs each later dispatch (measured: after MinCovDet's tens of thousands
#: of small matrices, an unrelated lu(512) went 0.05 -> 0.2 s), so the pool
#: holds a fit's working set, not its history
comptime POOL_KEEP_COUNT = 128


def _class_of(n: Int) -> Int:
    """The power-of-two size class holding n floats (capacity 2^c >= n)."""
    var c = 0
    while (1 << c) < n:
        c += 1
    return c


struct _Pool(Defaultable, Movable):
    """Device buffers by id. A freed buffer waits in its power-of-two class
    for the next request of that class (O(1) either way); a released id is
    reused. Free capacity past POOL_KEEP_BYTES is released after a sync, so
    the number of live buffers stays near what a fit holds at once."""
    var bufs: List[DeviceBuffer[DType.float32]]
    var cls: List[Int]          # the size class, -1 for a released id
    var live: List[Bool]
    var free_by_class: List[List[Int]]
    var released: List[Int]
    var free_floats: Int
    var free_count: Int
    var metadata_lock: List[Int64]
    var trimming: Bool

    def __init__(out self):
        self.bufs = List[DeviceBuffer[DType.float32]]()
        self.cls = List[Int]()
        self.live = List[Bool]()
        self.free_by_class = List[List[Int]]()
        for _ in range(POOL_CLASSES):
            self.free_by_class.append(List[Int]())
        self.released = List[Int]()
        self.free_floats = 0
        self.free_count = 0
        self.metadata_lock = List[Int64](length=1, fill=0)
        self.trimming = False


comptime X_DECOMP_POOL = SharedSlot[_Pool, "MojolearnXDecompPoolV2", 2]


def pool_alloc(n: Int) raises -> Int:
    """An id whose buffer holds at least n floats (n >= 1)."""
    var c = _class_of(max(n, 1))
    if c >= POOL_CLASSES:
        raise Error("x_decomp: a device matrix past the pool's largest size class")
    var p = X_DECOMP_POOL.get_or_create_ptr()
    var lock = p[].metadata_lock.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    shared_slot_lock(lock)
    try:
        if len(p[].free_by_class[c]) > 0:
            var id = p[].free_by_class[c].pop()
            p[].live[id] = True
            p[].free_floats -= 1 << c
            p[].free_count -= 1
            return id
    finally:
        shared_slot_unlock(lock)
    # Device allocation does not hold the metadata lock. Other fits can
    # continue using and returning their live buffers while it completes.
    var ctx = xd_ctx()
    var buf = ctx.enqueue_create_buffer[DType.float32](1 << c)
    var displaced = buf
    var result = -1
    shared_slot_lock(lock)
    try:
        if len(p[].released) > 0:
            var id = p[].released.pop()
            displaced = p[].bufs[id]
            p[].bufs[id] = buf^
            p[].cls[id] = c
            p[].live[id] = True
            result = id
        else:
            p[].bufs.append(buf^)
            p[].cls.append(c)
            p[].live.append(True)
            result = len(p[].cls) - 1
    finally:
        shared_slot_unlock(lock)
    _ = displaced^  # the last reference to a replaced tiny buffer dies outside the lock
    return result


def _pool_trim() raises:
    """Detach idle buffers under the lock; drain and destroy them outside it."""
    var p = X_DECOMP_POOL.get_or_create_ptr()
    var lock = p[].metadata_lock.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    while True:  # driver-loop: idle batches returned while this trim drains
        var complete = False
        var repeat = False
        try:
            var ctx = xd_ctx()
            ctx.synchronize()
            var tiny = ctx.enqueue_create_buffer[DType.float32](1)
            var retired = List[DeviceBuffer[DType.float32]]()
            shared_slot_lock(lock)
            try:
                for k in range(POOL_CLASSES):  # driver-loop: existing pool size classes
                    while len(p[].free_by_class[k]) > 0:
                        var f = p[].free_by_class[k].pop()
                        # Retain the allocation before replacing its metadata
                        # slot; no device-buffer destruction runs under the lock.
                        retired.append(p[].bufs[f])
                        p[].bufs[f] = tiny
                        p[].cls[f] = -1
                        p[].released.append(f)
                p[].free_floats = 0
                p[].free_count = 0
            finally:
                shared_slot_unlock(lock)
            ctx.synchronize()
            _ = retired^
            _ = tiny^
            complete = True
        finally:
            shared_slot_lock(lock)
            # A concurrent return may cross the cap during the drain. This
            # trimmer owns that follow-up batch; no overflow is left waiting
            # for an unrelated later call. On an error allow a later retry.
            repeat = complete and (p[].free_floats * 4 > POOL_KEEP_BYTES or p[].free_count > POOL_KEEP_COUNT)
            p[].trimming = repeat
            shared_slot_unlock(lock)
        if not repeat:
            return


def pool_free(id: Int) raises:
    var p = X_DECOMP_POOL.get_or_create_ptr()
    var lock = p[].metadata_lock.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var trim = False
    shared_slot_lock(lock)
    try:
        if id < 0 or id >= len(p[].cls) or not p[].live[id] or p[].cls[id] < 0:
            raise Error("x_decomp: freeing a device matrix that is not live")
        var c = p[].cls[id]
        p[].live[id] = False
        p[].free_by_class[c].append(id)
        p[].free_floats += 1 << c
        p[].free_count += 1
        if (p[].free_floats * 4 > POOL_KEEP_BYTES or p[].free_count > POOL_KEEP_COUNT) and not p[].trimming:
            p[].trimming = True
            trim = True
    finally:
        shared_slot_unlock(lock)
    if trim:
        _pool_trim()


def pool_live_count() raises -> Int:
    """The pool ids in use (allocated and not freed): a test-only readout of
    the resident fitted state the decomposition owners hold (lane
    ne1-a-decomp-resident)."""
    var p = X_DECOMP_POOL.get_or_create_ptr()
    var lock = p[].metadata_lock.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    shared_slot_lock(lock)
    try:
        var live = 0
        for i in range(len(p[].live)):  # driver-loop: over the pool's ids (test readout)
            if p[].live[i]:
                live += 1
        return live
    finally:
        shared_slot_unlock(lock)


def pool_buffer(id: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    """An owned buffer reference, independent of pool List reallocations.

    The caller owns its live ID until its last enqueue. Copies pin storage;
    they do not grant use of an ID after pool_free or prevent its reuse.
    """
    var p = X_DECOMP_POOL.get_or_create_ptr()
    var lock = p[].metadata_lock.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    shared_slot_lock(lock)
    try:
        if id < 0 or id >= len(p[].cls) or not p[].live[id] or p[].cls[id] < 0:
            raise Error("x_decomp: a device matrix id that is not live")
        if (1 << p[].cls[id]) < n:
            raise Error("x_decomp: a device matrix smaller than the call reads")
        return p[].bufs[id]
    finally:
        shared_slot_unlock(lock)


def _ptr(id: Int, n: Int) raises -> F32Ptr:
    # A live ID retains its allocation in the pool until its owner frees it.
    # List movement never moves device storage, and trimming visits only idle
    # IDs. Validate/read under the lock; kernels execute after it is released.
    var p = X_DECOMP_POOL.get_or_create_ptr()
    var lock = p[].metadata_lock.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    shared_slot_lock(lock)
    try:
        if id < 0 or id >= len(p[].cls) or not p[].live[id] or p[].cls[id] < 0:
            raise Error("x_decomp: a device matrix id that is not live")
        if (1 << p[].cls[id]) < n:
            raise Error("x_decomp: a device matrix smaller than the call reads")
        return F32Ptr(unsafe_from_address=Int(p[].bufs[id].unsafe_ptr()))
    finally:
        shared_slot_unlock(lock)


# ---- Typed entries behind the GPU binding's doors (the shell is x_decomp/resident_py*.mojo)
def dev_upload_run(i: Int, src: F32Ptr, cnt: Int) raises -> Int:
    """Host floats into the device matrix; waits (the host store may change
    after this returns)."""
    var buffer = pool_buffer(i, cnt)
    var ctx = xd_ctx()
    _up_into(ctx, buffer, src, cnt)
    ctx.synchronize()
    _ = buffer^
    return cnt


def dev_upload_finite_run(i: Int, src: F32Ptr, cnt: Int) raises -> Int:
    """`dev_upload_run` with the finite test of the uploaded words on the
    device (core/admitted_finite_status.mojo, NaN or infinity on bits), read
    back at the upload's own synchronisation: 0 when every word is finite,
    1 otherwise. No host scan of `src`; the words are copied, never
    converted, so no bit changes. The ONE upload-finite body, reached only
    through the kernel-call op XD_DEV_UPLOAD_FINITE (lane a8d's op; lane
    a8c's duplicate named entry x_decomp_dev_upload_finite was folded into
    it at integration, integ/pre-0867-w5). Callers: the manifold kit's
    resident upload and DecompKit.input_tested (PLS with a deferred X)."""
    var buffer = pool_buffer(i, cnt)
    var dp = F32Ptr(unsafe_from_address=Int(buffer.unsafe_ptr()))
    var ctx = xd_ctx()
    _up_into(ctx, buffer, src, cnt)
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_finite_word(ctx, dp, cnt, status, 0)
    var word = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_ptr=word.unsafe_ptr(), src_buf=status)
    ctx.synchronize()
    var flagged = Int(word.unsafe_ptr()[0])
    _ = word^
    _ = status^
    _ = buffer^
    return flagged


def dev_download_run(i: Int, dst: F32Ptr, cnt: Int) raises -> Int:
    """The device matrix into host floats, after every launch before it."""
    var buffer = pool_buffer(i, cnt)
    var ctx = xd_ctx()
    _down(ctx, buffer, dst, cnt)
    ctx.synchronize()
    _ = buffer^
    return cnt


def dev_ew_run(
    a: Int, b: Int, c: Int, dst: Int, op: Int, count: Int, d: Int, lb: Int, bm: Int, lc: Int, cm: Int, s: Float64
) raises -> Int:
    # p = [op, count, d, lb, bm, lc, cm], as x_decomp_ew
    if d <= 0:
        raise Error("x_decomp: ew needs a positive row width")
    var pa = _ptr(a, count)
    var pb = _ptr(b, lb)
    var pc = _ptr(c, lc)
    var po = _ptr(dst, count)
    launch_ew(xd_ctx(), op, pa, pb, bm, pc, cm, po, count, d, Float32(s))
    return count


# TOMBSTONE: MOJOLEARN_MCD_ORDERED_COV (dev_mcd_cov_run and its persistent gate, the x_decomp_dev_mcd_cov body) deleted
# 2026-11-08 by 65b756872d; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/MOJOLEARN_MCD_ORDERED_COV.patch


def dev_gemm_run(a: Int, b: Int, c: Int, m: Int, k: Int, n: Int, ta: Bool, tb: Bool) raises -> Int:
    if m * n > 2147483647 or m * k > 2147483647 or k * n > 2147483647:
        raise Error("x_decomp: gemm exceeds the Int32 index bound")
    var ns = gemm_scratch(m, k, n)
    var sid = pool_alloc(ns)
    launch_gemm(xd_ctx(), _ptr(a, m * k), _ptr(b, k * n), _ptr(c, m * n), _ptr(sid, ns),
                m, k, n, ta, tb)
    pool_free(sid)
    return m * n


def dev_project_run(a: Int, b: Int, c: Int, flag: Int, m: Int, k: Int, n: Int) raises -> Int:
    """c = a b^T (a m x k, b n x k; `dev_gemm` with tb=1's words) by the
    tiled projection kernel, enqueued (no sync), and flag[0] = 1 when an
    entry of a is not finite, else 0 (the random projection's transform;
    lane gap-nb-maxabs-grp). Returns -1, launching nothing, on a column
    whose shared memory does not hold the tile."""
    if m * n > 2147483647 or m * k > 2147483647 or k * n > 2147483647:
        raise Error("x_decomp: projection exceeds the Int32 index bound")
    comptime if not PROJECT_TILED:
        return -1
    var flags = pool_buffer(flag, 1)
    var pf = F32Ptr(unsafe_from_address=Int(flags.unsafe_ptr()))
    var pa = _ptr(a, m * k)
    var pb = _ptr(b, k * n)
    var pc = _ptr(c, m * n)
    var ctx = xd_ctx()
    enqueue_fill(ctx, flags, Float32(0))
    launch_project(ctx, pa, pb, pc, pf, m, k, n)
    _ = flags^
    return m * n


def dev_rand_run(dst: Int, count: Int, seed_in: Int, stream_in: Int, kind: Int) raises -> Int:
    """p = [count, seed, stream, kind]: `rand_py`'s draws (x_decomp/cells.mojo
    `rand_cell`, the counter-based Philox stream) written into the device
    matrix, enqueued (no sync, no download): the random projections' matrix
    is made where transform reads it (lane gap-nb-maxabs-grp)."""
    var seed = UInt32(seed_in & 0xFFFFFFFF)
    var stream = UInt32(stream_in & 0xFFFFFFFF)
    if count == 0:
        return 0
    xd_ctx().enqueue_function[rand_kernel](
        _ptr(dst, count), Int32(count), seed, stream, Int32(kind), grid_dim=_blocks(count), block_dim=TPB
    )
    return count


def dev_trisolve_run(lu: Int, idx: Int, src: Int, dst: Int, n: Int, nrhs: Int, trans: Int) raises -> Int:
    """`trisolve_py` on device ids, enqueued (no sync)."""
    if n >= 1 << 24:
        raise Error("x_decomp: trisolve row numbers exceed float32's exact integers")
    var sid = pool_alloc(max(n * nrhs, 1))
    launch_trisolve(xd_ctx(), _ptr(lu, n * n), _ptr(idx, n), _ptr(src, n * nrhs),
                    _ptr(dst, n * nrhs), _ptr(sid, n * nrhs), n, nrhs, trans)
    pool_free(sid)
    return n


def dev_colsum_run(a: Int, dst: Int, n: Int, d: Int) raises -> Int:
    var ns = colsum_scratch(n, d)
    var sid = pool_alloc(ns)
    launch_colsum(xd_ctx(), _ptr(a, n * d), _ptr(dst, d), _ptr(sid, ns), n, d)
    pool_free(sid)
    return d


def dev_rowsum_run(a: Int, dst: Int, n: Int, d: Int) raises -> Int:
    var ns = rowsum_scratch(n, d)
    var sid = pool_alloc(ns)
    launch_rowsum(xd_ctx(), _ptr(a, n * d), _ptr(dst, n), _ptr(sid, ns), n, d)
    pool_free(sid)
    return n


def dev_sqdist_run(a: Int, b: Int, dst: Int, na: Int, nb: Int, d: Int, kind: Int, pw_in: Float64) raises -> Int:
    # p = [na, nb, d] or [na, nb, d, kind, pw], as x_decomp_sqdist
    if na * nb > 2147483647:
        raise Error("x_decomp: sqdist exceeds the Int32 index bound")
    var pw = Float32(pw_in)
    launch_sqdist(xd_ctx(), _ptr(a, na * d), _ptr(b, nb * d), _ptr(dst, na * nb), na, nb, d, kind, pw)
    return na * nb


def dev_absmax_run(a: Int, dst: Int, n: Int, d: Int, by_col: Bool) raises -> Int:
    # p = [n, d, by_col], as x_decomp_absmax_sign
    var cnt = d if by_col else n
    var ns = absmax_scratch(n, d, by_col)
    var sid = pool_alloc(ns)
    launch_absmax(xd_ctx(), _ptr(a, n * d), _ptr(dst, cnt), _ptr(sid, ns), n, d, by_col)
    pool_free(sid)
    return cnt


def dev_orth_run(ia: Int, io: Int, m: Int, l: Int) raises -> Int:
    """dst = the orthonormalized columns of a (DevExec.orth's passes on the
    device copy; a is unchanged)."""
    var cells = m * l
    var source = pool_buffer(ia, cells)
    var target = pool_buffer(io, cells)
    var ctx = xd_ctx()
    if cells > 0:
        var sub = target.create_sub_buffer[DType.float32](0, cells)
        ctx.enqueue_copy(dst_buf=sub, src_buf=source.create_sub_buffer[DType.float32](0, cells))
        orth_on_device(ctx, sub, m, l)
    _ = source^
    _ = target^
    return cells


def dev_orth_diag_run(ia: Int, io: Int, pd: F32Ptr, m: Int, l: Int) raises -> Int:
    """`dev_orth_run`, and the host floats at `pd` (l) = the product of the
    two passes' R diagonals (`orth_on_device_diag`, lane neural-pass17)."""
    var cells = m * l
    var source = pool_buffer(ia, cells)
    var target = pool_buffer(io, cells)
    var ctx = xd_ctx()
    var dd = ctx.enqueue_create_buffer[DType.float32](l if l > 0 else 1)
    enqueue_fill(ctx, dd, Float32(1.0))
    if cells > 0:
        var sub = target.create_sub_buffer[DType.float32](0, cells)
        ctx.enqueue_copy(dst_buf=sub, src_buf=source.create_sub_buffer[DType.float32](0, cells))
        orth_on_device_diag(ctx, sub, m, l, dd, True)
    if l > 0:
        ctx.enqueue_copy(dst_ptr=pd, src_buf=dd.create_sub_buffer[DType.float32](0, l))
    ctx.synchronize()
    _ = dd^
    _ = source^
    _ = target^
    return cells


def dev_lda_rows_run(
    x: Int, ew: Int, d: Int, e: Int, n: Int, k: Int, v: Int, max_iter: Int, prior_in: Float64, tol_in: Float64
) raises -> Int:
    """`x_decomp_lda_rows` on device matrices (lane/py-decomp-nbrs): d and e
    (n x k) updated in place on the device; DevExec.lda_rows' kernel and
    launch shape, with no upload, download or sync. p = [n, k, v, max_iter],
    f = [prior, tol], as x_decomp_lda_rows. Before, the host-only entry
    downloaded the resident X (n x v) and uploaded it again every E-step
    (12 GB per iteration at 1M x 1000)."""
    if n * (v + k) > 2147483647:
        raise Error("x_decomp: lda_rows exceeds the Int32 index bound")
    var prior = Float32(prior_in)
    var tol = Float32(tol_in)
    var px = _ptr(x, n * v)
    var pw = _ptr(ew, k * v)
    var pd = _ptr(d, n * k)
    var pe = _ptr(e, n * k)
    if n == 0:
        return 0
    var sid = pool_alloc(n * (v + k))
    var iid = pool_alloc(n)
    launch_lda_rows(xd_ctx(), px, pw, pd, pe, _ptr(sid, n * (v + k)), _ptr(iid, n), n, k, v, prior, max_iter, tol)
    pool_free(sid)
    pool_free(iid)
    return n


def dev_lda_bound_run(
    x: Int, ddt: Int, dcomp: Int, dst: Int, n: Int, k: Int, v: Int, floor_in: Float64
) raises -> Int:
    """LatentDirichletAllocation._approx_bound's word-term cells on device
    matrices (lane gap-lda-als): dst (n x v) = x * logsumexp_t(ddt[:, t] +
    dcomp[t, :]) through the same `ew_cell` chain the composed path runs, with
    no n x v term matrix per topic. p = [n, k, v], f = [floor]."""
    if n * v > 2147483647:
        raise Error("x_decomp: lda_bound exceeds the Int32 index bound")
    var floor = Float32(floor_in)
    launch_lda_bound(
        xd_ctx(), _ptr(x, n * v), _ptr(ddt, n * k), _ptr(dcomp, k * v), _ptr(dst, n * v),
        n, k, v, floor,
    )
    return n * v


# ---- lane fam-decomp (2026-10-04): IDN_CD_RESIDENT (IDENTICAL default) ----
#: NMF's coordinate-descent sweep (`cd_rows_kernel`, the launch
#: `DevExec.cd_rows` makes) on device matrices: W is swept in place where it
#: lives and the per-row violations land in a device matrix, so W, H^T H and
#: X H^T no longer come down and go up again around every half sweep (W
#: crossed four times and X H^T twice per half sweep through the host-address
#: entry); only the permutation (k ints) goes up and the folded violation
#: (one float, the kit's `total`) comes down. The same kernel on the same
#: values: the same words. A FAST build leaves the entry out and Python keeps the
#: host-address call.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition (non-owner; owner expdel2-37-series); code recoverable at 7fa6378a2a.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-18-decomposition.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_CD_RESIDENT_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition; code recoverable at ee37c009aa.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CD_RESIDENT_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_CD_RESIDENT` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_CD_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_CD_RESIDENT


# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_decomp.patch


# ---- lane fam-decomp (2026-10-04): IDN_SVD_RESIDENT (IDENTICAL default) ----
#: The kit's tall SVD on a device matrix: `DevExec._svd_on` (the launches
#: `DevExec.svd` makes) on a device copy of the operand, so a product or an
#: elementwise result that is already resident (FactorAnalysis scales X
#: every EM step and takes its SVD; LLE's null-space iteration takes the SVD
#: of F^ X every step; randomized_svd and linalg.svd likewise) is not
#: downloaded and uploaded again around the solve; only s (n) and V (n x n)
#: come down. The same launches on the same values: the same words.
#: A FAST build leaves the entry out and Python keeps the host-address call.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition (non-owner; owner expdel2-37-series); code recoverable at 7fa6378a2a.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-18-decomposition.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_SVD_RESIDENT_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition; code recoverable at d4f807923d.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SVD_RESIDENT_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_SVD_RESIDENT` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_SVD_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_SVD_RESIDENT


def dev_svd_run(ia: Int, ps: F32Ptr, pv: F32Ptr, m: Int, n: Int) raises -> Int:
    """`x_decomp_svd` of the device matrix a (m x n, left as it is: the QR
    overwrites a device copy); s (n) and v (n x n) are host addresses.
    p = [m, n]. Waits."""
    if n <= 0 or m < n:
        raise Error("x_decomp: svd needs m >= n >= 1 (a tall matrix)")
    var cells = m * n
    if cells > 2147483647:
        raise Error("x_decomp: svd exceeds the Int32 index bound")
    var source = pool_buffer(ia, cells)
    var ctx = xd_ctx()
    var da = ctx.enqueue_create_buffer[DType.float32](cells)
    ctx.enqueue_copy(dst_buf=da, src_buf=source.create_sub_buffer[DType.float32](0, cells))
    DevExec._svd_on(ctx, da, m, n, ps, pv, QRB_CELLS)
    _ = da^
    ctx.synchronize()
    _ = source^
    return n


# ---- lane fam-decomp (2026-10-04): IDN_LU_RESIDENT (IDENTICAL default) ----
#: The kit's LU and its companions on device matrices. `Kit.lu` copied its
#: operand on the host (downloading it when it was a device result),
#: uploaded the copy, and downloaded the factor; `lu_aux` uploaded the
#: factor again and (with clamp) downloaded it again; the resident
#: `trisolve` then uploaded it a third time. At LLE's n = 10,000 that is a
#: 400 MB matrix crossing five times around one factorization. Here the
#: factor is made in a device matrix from a device copy of the operand
#: (`launch_lu`, DevExec.lu's launches) and `DevExec._lu_aux_on` reads and
#: clamps it where it lives; only the pivots (n ints), info, the row orders
#: (2 n), the diagonal (n) and the four stats come down. The same launches
#: on the same values: the same words.
#: A FAST build leaves the entries out and Python keeps the host-address calls.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition (non-owner; owner expdel2-37-series); code recoverable at 7fa6378a2a.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-18-decomposition.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_LU_RESIDENT_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition; code recoverable at 5621d30bd9.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LU_RESIDENT_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_LU_RESIDENT` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_LU_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_LU_RESIDENT


def dev_lu_run(ia: Int, il: Int, pp: I32Ptr, pi: F32Ptr, n: Int) raises -> Int:
    """`x_decomp_lu` on device matrices: lu (n x n) = the factor of a (n x n,
    left as it is); piv (n int32) and info (1 float32) are host addresses.
    p = [n]. Waits."""
    if n < 1:
        raise Error("x_decomp: the resident lu needs n >= 1")
    var cells = n * n
    if cells > 2147483647:
        raise Error("x_decomp: lu exceeds the Int32 index bound")
    var source = pool_buffer(ia, cells)
    var target = pool_buffer(il, cells)
    var pl = F32Ptr(unsafe_from_address=Int(target.unsafe_ptr()))
    var ctx = xd_ctx()
    if ia != il:
        ctx.enqueue_copy(
            dst_buf=target.create_sub_buffer[DType.float32](0, cells),
            src_buf=source.create_sub_buffer[DType.float32](0, cells),
        )
    var dp = ctx.enqueue_create_buffer[DType.int32](n)
    var di = ctx.enqueue_create_buffer[DType.float32](1)
    var ds = ctx.enqueue_create_buffer[DType.float32](LU_SCAL_LEN)
    var dact = ctx.enqueue_create_buffer[DType.float32](n)
    launch_lu(ctx, pl, I32Ptr(unsafe_from_address=Int(dp.unsafe_ptr())), _p(di), _p(ds), _p(dact), n)
    _down_i(ctx, dp, pp, n)
    _down(ctx, di, pi, 1)
    ctx.synchronize()
    _ = dp^
    _ = di^
    _ = ds^
    _ = dact^
    _ = source^
    _ = target^
    return n


def dev_lu_aux_run(
    lu: Int, pv: I32Ptr, p1: F32Ptr, p2: F32Ptr, pd: F32Ptr, ps: F32Ptr, n: Int, clamp: Int
) raises -> Int:
    """`x_decomp_lu_aux` on the device factor lu (n x n, clamped in place
    with p[1]); piv (n int32), pm, im, diag (n each) and stats (4) are host
    addresses. p = [n, clamp]. Waits."""
    if n < 1 or n >= 16777216:
        raise Error("x_decomp: lu_aux needs 1 <= n < 2^24")
    if n * n > 2147483647:
        raise Error("x_decomp: lu_aux exceeds the Int32 index bound")
    var pl = _ptr(lu, n * n)
    var ctx = xd_ctx()
    DevExec._lu_aux_on(ctx, pl, pv, p1, p2, pd, ps, n, clamp)
    return n


# ---- lane fam-decomp (2026-10-04): IDN_QR_R_RESIDENT (IDENTICAL default) ----
#: The kit's `qr_r` on a device matrix: `DevExec._qr_r_on` on a device copy
#: of the operand, so a resident operand (FactorAnalysis's centered X, an
#: elementwise result of the whole n x d input) is not downloaded and
#: uploaded again for its QR; only R (d x d) comes down. The same launch on
#: the same values: the same words. Needs IDN_QR_R_DIRECT (its helper).
#: A FAST build leaves the entry out and Python keeps the host-address call.
# TOMBSTONE: MOJOLEARN_IDN_QR_R_RESIDENT_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition; code recoverable at e25d523eff.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_QR_R_RESIDENT_OFF.patch; record in docs/TOMBSTONES.md.
comptime IDN_QR_R_RESIDENT = IDN_QR_R_DIRECT
# lane fix-d1-decomp (2026-10-04, audit F8): the resident QR held X twice
# (the operand and the device copy the factorization destroys). When the
# caller gives the operand up (p[2] != 0: FactorAnalysis's centered X, never
# read after its R), the QR runs in place on the operand's own pooled buffer
# and no second m x n buffer is made. The same launch on the same values:
# the same words.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition (non-owner; owner expdel2-37-series); code recoverable at 7fa6378a2a.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-18-decomposition.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_QR_R_INPLACE_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition; code recoverable at c735434b00.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_QR_R_INPLACE_OFF.patch; record in docs/TOMBSTONES.md.
comptime IDN_QR_R_INPLACE = IDN_QR_R_RESIDENT


def dev_qr_r_run(ia: Int, pr: F32Ptr, m: Int, n: Int, consume: Bool) raises -> Int:
    """`x_decomp_qr_r` of the device matrix a (m x n); r (n x n) is a host
    address. p = [m, n] or [m, n, consume]. Without consume (or outside
    IDN_QR_R_INPLACE) a is left as it is: the QR destroys a device copy.
    With consume != 0 and IDN_QR_R_INPLACE the QR destroys a itself (the
    caller must not read a again). Returns 1 when a was consumed, else 0.
    Waits."""
    if n <= 0 or m < n:
        raise Error("x_decomp: qr_r needs m >= n >= 1")
    _validate_shape(m, n, "qr")
    var cells = m * n
    if cells > 2147483647:
        raise Error("x_decomp: qr_r exceeds the Int32 index bound")
    var source = pool_buffer(ia, cells)
    var ctx = xd_ctx()
    comptime if IDN_QR_R_INPLACE:
        if consume:
            var dv = source.create_sub_buffer[DType.float32](0, cells)
            DevExec._qr_r_on(ctx, dv, m, n, pr)
            _ = dv^
            ctx.synchronize()
            _ = source^
            return 1
    var da = ctx.enqueue_create_buffer[DType.float32](cells)
    ctx.enqueue_copy(dst_buf=da, src_buf=source.create_sub_buffer[DType.float32](0, cells))
    DevExec._qr_r_on(ctx, da, m, n, pr)
    _ = da^
    ctx.synchronize()
    _ = source^
    return 0


# ---- lane fam-decomp (2026-10-04): IDN_CODE_RESIDENT (IDENTICAL default) ----
#: sparse_encode's row solvers (Lasso CD, Lars, OMP on the Gram) on device
#: matrices: the Gram D D^T and Q = X D^T are device products already, and
#: the host-address entries downloaded both, uploaded both again, and
#: brought the n x k codes down only for the next product to upload them
#: (DictionaryLearning, SparsePCA and their mini-batch forms call it every
#: iteration). Here the same kernel (`lasso_rows_kernel`, `lars_rows_kernel`,
#: `omp_rows_kernel`: DevExec's launches) reads them where they are and
#: writes the codes into a device matrix. The same words.
#: A FAST build leaves the entry out and Python keeps the host-address calls.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition (non-owner; owner expdel2-37-series); code recoverable at 7fa6378a2a.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-18-decomposition.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_CODE_RESIDENT_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition; code recoverable at bf0328cef9.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CODE_RESIDENT_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_CODE_RESIDENT` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_CODE_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_CODE_RESIDENT


def dev_code_rows_run(
    ig: Int, iq: Int, iw: Int, kind: Int, n: Int, k: Int, a: Int, b: Int, alpha_in: Float64, tol_in: Float64
) raises -> Int:
    """g (k x k), q (n x k) and w (n x k) are device matrices.
    p = [kind, n, k, a, b]: kind 0 Lasso CD (w the warm start, updated in
    place; a = max_iter, b = positive; f = [alpha, tol]), kind 1 Lars (w
    written; a = m, b = nnz), kind 2 OMP (w written; a = nnz). Waits."""
    if n == 0 or k == 0:
        return 0
    if kind < 0 or kind > 2:
        raise Error("x_decomp: dev_code_rows kind must be 0 (lasso), 1 (lars) or 2 (omp)")
    if n * (k * k + LARS_ROW_EXTRA * k) > 2147483647:
        raise Error("x_decomp: code rows exceed the Int32 index bound")
    var cells = n * k
    var pg = _ptr(ig, k * k)
    var pq = _ptr(iq, cells)
    var weights = pool_buffer(iw, cells)
    var pw = F32Ptr(unsafe_from_address=Int(weights.unsafe_ptr()))
    var alpha = Float32(alpha_in)
    var tol = Float32(tol_in)
    var per = cells
    if kind == 1:
        per = n * (k * k + LARS_ROW_EXTRA * k)
    elif kind == 2:
        per = n * (k * k + 3 * k)
    var ctx = xd_ctx()
    # the scratch at its exact size (DevExec's; a pooled buffer rounds n (k^2 +
    # 7 k) floats up to a power of two)
    var dn = ctx.enqueue_create_buffer[DType.float32](n)
    var ds = ctx.enqueue_create_buffer[DType.float32](per)
    if kind == 0:
        ctx.enqueue_function[lasso_rows_kernel](
            pg, pq, pw, _p(ds), _p(dn), Int32(n), Int32(k), alpha, Int32(a), tol,
            Int32(1 if b != 0 else 0), grid_dim=_blocks(n), block_dim=TPB,
        )
    else:
        # the host-address entries start from a zeroed w
        var wsub = weights.create_sub_buffer[DType.float32](0, cells)
        enqueue_fill(ctx, wsub, Float32(0.0))
        if kind == 1:
            ctx.enqueue_function[lars_rows_kernel](
                pg, pq, pw, _p(ds), _p(dn), Int32(n), Int32(k), Int32(a), Int32(b),
                grid_dim=_blocks(n), block_dim=TPB,
            )
        else:
            ctx.enqueue_function[omp_rows_kernel](
                pg, pq, pw, _p(ds), _p(dn), Int32(n), Int32(k), Int32(a), grid_dim=_blocks(n), block_dim=TPB
            )
    # the scratch dies here: wait for the launch that uses it
    ctx.synchronize()
    _ = weights^
    _ = dn^
    _ = ds^
    return n


# ---- lane fam-decomp (2026-10-04): IDN_EIGH_RESIDENT (IDENTICAL default) ----
#: The kit's `eigh` on a device matrix: `DevExec._eigh_on` (DevExec.eigh's
#: launches) on a device copy of the operand, so a resident n x n operand
#: (KernelPCA's centered Gram, ClassicalMDS / Isomap's double-centered
#: distances, a covariance product) is not downloaded and uploaded again
#: for its solve; w (n) and V (n x n) come down as before. The same launches
#: on the same values: the same words.
#: A FAST build leaves the entry out and Python keeps the host-address call.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition (non-owner; owner expdel2-37-series); code recoverable at 7fa6378a2a.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-18-decomposition.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_EIGH_RESIDENT_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition; code recoverable at 2eb3f33e29.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_EIGH_RESIDENT_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_IDN_EIGH_RESIDENT` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime IDN_EIGH_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_IDN_EIGH_RESIDENT


def dev_eigh_run(ia: Int, pw: F32Ptr, pv: F32Ptr, n: Int, uplo: Int) raises -> Int:
    """`x_decomp_eigh` of the device matrix a (n x n, left as it is: the
    solve overwrites a device copy); w (n) and v (n x n) are host addresses.
    p = [n, uplo]. Waits."""
    if n < 1:
        raise Error("x_decomp: the resident eigh needs n >= 1")
    if uplo > 2:
        raise Error("x_decomp: eigh uplo is 0, 1 (L) or 2 (U)")
    var cells = n * n
    if cells > 2147483647:
        raise Error("x_decomp: eigh exceeds the Int32 index bound")
    var source = pool_buffer(ia, cells)
    var ctx = xd_ctx()
    var da = ctx.enqueue_create_buffer[DType.float32](cells)
    ctx.enqueue_copy(dst_buf=da, src_buf=source.create_sub_buffer[DType.float32](0, cells))
    DevExec._eigh_on(ctx, da, pw, pv, n, uplo)
    _ = da^
    _ = source^
    return n


comptime _EIGH_REV_TPB = 256


def eigh_rev_kernel(w_asc: F32Ptr, v_asc: F32Ptr, w_out: F32Ptr, v_out: F32Ptr, n_in: Int32):
    """Cell t of the descending answer (copies): v_out[i, j] = v_asc[i,
    n - 1 - j], and for t < n w_out[t] = w_asc[n - 1 - t]
    (`A.take_cols(range(c - 1, -1, -1))` of both)."""
    var n = Int(n_in)
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= n * n:
        return
    var i = t // n
    var j = t - i * n
    v_out.unsafe_store(t, v_asc.unsafe_load(i * n + (n - 1 - j)))
    if t < n:
        w_out.unsafe_store(t, w_asc.unsafe_load(n - 1 - t))


def dev_eigh_desc_run(ia: Int, iw: Int, iv: Int, n: Int) raises:
    """The n x n device matrix a (left as it is) into the device matrices w
    (1 x n, eigenvalues DESCENDING) and v (n x n, the matching vectors in
    columns): `DevExec.eigh_into` on a device copy, then `eigh_rev_kernel`
    (the column reversal the owners' host `_reversed_columns` copied), w and
    V resident (lane n9-decomp-eigh-families: IncrementalPCA, FastICA's
    whitening and FactorAnalysis's owner; was w and V home, reversed,
    uploaded again). Lane perf-decomp-eigh (2026-11-13): `eigh_into` (the
    0.8.66 route, multi-block Jacobi) replaces `eigh_enq`'s one-block
    Jacobi; an unconverged solve raises inside it."""
    if n < 1:
        raise Error("x_decomp: the resident eigh needs n >= 1")
    var cells = n * n
    if cells > 2147483647:
        raise Error("x_decomp: eigh exceeds the Int32 index bound")
    var source = pool_buffer(ia, cells)
    var pw = _ptr(iw, n)
    var pv = _ptr(iv, cells)
    var ctx = xd_ctx()
    var da = ctx.enqueue_create_buffer[DType.float32](cells)
    ctx.enqueue_copy(dst_buf=da, src_buf=source.create_sub_buffer[DType.float32](0, cells))
    var dw = ctx.enqueue_create_buffer[DType.float32](n)
    var dv = ctx.enqueue_create_buffer[DType.float32](cells)
    DevExec.eigh_into(ctx, da, dw, dv, n)
    ctx.enqueue_function[eigh_rev_kernel](
        F32Ptr(unsafe_from_address=Int(dw.unsafe_ptr())), F32Ptr(unsafe_from_address=Int(dv.unsafe_ptr())),
        pw, pv, Int32(n), grid_dim=(cells + _EIGH_REV_TPB - 1) // _EIGH_REV_TPB, block_dim=_EIGH_REV_TPB,
    )
    ctx.synchronize()
    _ = da^
    _ = dw^
    _ = dv^
    _ = source^


def dev_eigh_to_run(ia: Int, iw: Int, iv: Int, n: Int, uplo: Int) raises -> Int:
    """`x_decomp_eigh` of the device matrix a (n x n, left as it is) into the
    device matrices w (n) and v (n x n, vectors in columns): the executor op
    `DevExec.eigh_into` (`DevExec.eigh`'s route and words) on a device copy;
    w and V stay on the device (lane n9-decomp-eigh-families, 2026-11-09:
    the resident kits' eigh no longer brings w and V down to upload them
    again). An unconverged solve raises. Lane perf-decomp-eigh
    (2026-11-13): was `eigh_enq` (one-block Jacobi fallback)."""
    if n < 1:
        raise Error("x_decomp: the resident eigh needs n >= 1")
    if uplo > 2:
        raise Error("x_decomp: eigh uplo is 0, 1 (L) or 2 (U)")
    var cells = n * n
    if cells > 2147483647:
        raise Error("x_decomp: eigh exceeds the Int32 index bound")
    var source = pool_buffer(ia, cells)
    var weights = pool_buffer(iw, n)
    var vectors = pool_buffer(iv, cells)
    var ctx = xd_ctx()
    var da = ctx.enqueue_create_buffer[DType.float32](cells)
    ctx.enqueue_copy(dst_buf=da, src_buf=source.create_sub_buffer[DType.float32](0, cells))
    if uplo != 0:
        ctx.enqueue_function[sym_from_triangle_kernel](
            da.unsafe_ptr(), Int32(n), Int32(uplo), grid_dim=(cells + PJ_TPB - 1) // PJ_TPB, block_dim=PJ_TPB
        )
    var dw = weights.create_sub_buffer[DType.float32](0, n)
    var dv = vectors.create_sub_buffer[DType.float32](0, cells)
    DevExec.eigh_into(ctx, da, dw, dv, n)
    ctx.synchronize()
    _ = da^
    _ = dw^
    _ = dv^
    _ = source^
    _ = weights^
    _ = vectors^
    return n


# ---- lane/apple-fast-gap-cls2 (2026-10-03): GaussianRandomProjection.fit -----
# Board (M3 FAST): gaussian-rp istella 53.7 ms vs scikit-learn 24.3, taxi 3.3
# vs 1.6. The fit's matrix is a 10 x d device draw; the time is the host
# finiteness walk over X (bindings/mojolearn/_expansion_decomp.py
# `_M.shape_of_input` -> `_host_all_finite` -> bindings/host_helpers.mojo
# `all_finite_f32_binding`, one thread, a branch per word: 900k x 220 words
# on Istella). Three FAST + Apple switches (DEVSCAN default on, below), Python routes read
# back from `grp_cls2_py` (no env read):
#   MOJOLEARN_XD_FAST_CLS2_GRP_NOSCAN  bit 1: fit reads the shape only;
#       transform's device projection (`dev_project_py`) flags a non-finite X,
#       as SparseRandomProjection's MOJOLEARN_SPARSE_RP_DEVICE fit does.
#   MOJOLEARN_XD_FAST_CLS2_GRP_DEVSCAN bit 2: the refusal stays in fit, as a
#       device scan (`dev_first_nonfinite_py`: X up from the caller's buffer
#       into a pooled buffer, core/device_scan.mojo `device_first_nonfinite`).
#   MOJOLEARN_XD_FAST_CLS2_GRP_LAZY    bit 4: components_ is downloaded on
#       first read, not in fit (the fit then ends with no synchronize).
# The matrix (and so every output word) is main's under every switch.
# DEVSCAN is the FAST + Apple default since the M3 A/B (n=1, quality
# identical): gaussian-rp istella 54.3 -> 15.9 ms, taxi 4.7 -> 3.9 ms. NOSCAN and LAZY
# stay opt-in (they move the NaN/inf refusal from fit to transform; pending
# Andrew's decision); NOSCAN, when defined, replaces the device scan.
#: M3 A/B 2026-10-04 (afc_ab_def, full board size, 1 run per arm, main a16fada80), gaussian-rp taxi,
#: mean_abs_distortion identical (0.345752395): NOSCAN 2.135 -> 1.143 ms; LAZY 2.165 -> 2.057 ms.
#: Still opt-in: both gains come from not doing in fit what sklearn does in fit (NOSCAN skips the
#: NaN/inf refusal, LAZY defers components_ out of the timed fit). Default needs Andrew's API decision.

comptime _CLS2_FAST_APPLE = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
# TOMBSTONE: MOJOLEARN_XD_FAST_CLS2_GRP_NOSCAN (unmeasured Apple FAST opt-in arm, EXP:466 PARKED) deleted 2026-11-15 by lane/expdel2-18-decomposition; code recoverable at 081ec2e9c2.
# Restore: git apply experiments/removed/MOJOLEARN_XD_FAST_CLS2_GRP_NOSCAN.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime GRP_CLS2_NOSCAN removed; its flag-bit readers folded (bit 1 stays 0).)
#: lane/idn-gates (2026-10-04): DEVSCAN alone is also the IDENTICAL default
#: on every vendor (the refusal is a predicate: no output word depends on
#: where it runs). NOSCAN, LAZY and FUSED stay FAST + Apple.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-18-decomposition (non-owner; owner expdel2-37-series); code recoverable at 7fa6378a2a.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-18-decomposition.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_GATES_OFF (old path; EXP:2479 DELETED) deleted 2026-11-15 by lane/expdel2-18-decomposition (non-owner; owner expdel2-16-decomposition); code recoverable at 17dc13843a.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GATES_OFF.expdel2-18-decomposition.patch; record in docs/TOMBSTONES.md.
from checks.mode_policy import KERNEL_FORM_IDENTICAL as _CLS2_IDN
# TOMBSTONE: MOJOLEARN_XD_FAST_CLS2_GRP_DEVSCAN_OFF (old path beside the FAST + Apple default, EXP:467 KEEP) deleted 2026-11-15 by lane/expdel2-18-decomposition; code recoverable at 772bf55066.
# Restore: git apply experiments/removed/MOJOLEARN_XD_FAST_CLS2_GRP_DEVSCAN_OFF.patch; record in docs/TOMBSTONES.md.
comptime GRP_CLS2_DEVSCAN = (
    _CLS2_FAST_APPLE or _CLS2_IDN
)
# TOMBSTONE: MOJOLEARN_XD_FAST_CLS2_GRP_LAZY (unmeasured Apple FAST opt-in arm) deleted 2026-11-15 by lane/expdel2-18-decomposition; code recoverable at 17fa14cc92.
# Restore: git apply experiments/removed/MOJOLEARN_XD_FAST_CLS2_GRP_LAZY.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_XD_FAST_CLS2_GRP_LAZY: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
# (Sweep 2026-11-15: comptime GRP_CLS2_LAZY removed; its flag-bit readers folded (bit 4 stays 0).)
#: lane apple-fast-gap-kapprox2 (2026-10-03), the FAST + Apple default since
#: the M3 A/Bs kap2-grp-fused-{taxi,istella}, kap2-srp-fused-{taxi,istella}
#: (gaussian-rp taxi 3.4 -> 2.1 ms, istella -4.6%; sparse-rp taxi -10.7%,
#: istella -8.5%; distortion identical; its `_OFF` rollback was deleted
#: 2026-11-15): the
#: random projections' whole fit in ONE binding call and ONE synchronize
#: (`grp_fit_fused_py`): X up into the pooled scan buffer, the nonfinite
#: partials into a pooled device buffer, the matrix drawn AND scaled by one
#: kernel (`rand_cell` then `ew_cell(OP_SCALE)`, the words of main's
#: `x_decomp_dev_rand` + `ew scale`), the partials and the matrix down in
#: the same queue. Main's DEVSCAN fit waits twice (scan, then the matrix
#: download), allocates the partials and a pinned host buffer per fit and
#: launches rand and scale separately. Refusal stays in fit; bit 8 of
#: `x_decomp_grp_cls2`. Needs DEVSCAN (not NOSCAN).
# TOMBSTONE: MOJOLEARN_XD_FAST_GRP_FUSED_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-02-decomposition-series; code recoverable at 436f8d47d1.
# Restore: git apply experiments/removed/MOJOLEARN_XD_FAST_GRP_FUSED_OFF.patch; record in docs/TOMBSTONES.md.
comptime GRP_FAST_FUSED = _CLS2_FAST_APPLE and GRP_CLS2_DEVSCAN
#: lane apple-fast-w2-kfeat (2026-10-04), DEFAULT in FAST + Apple (needs
#: GRP_FAST_FUSED). Quality fix: w2-kfeat-srp-q PASS, istella 40-seed mean
#: distortion 0.946 -> 0.571, board seed 7 1.883 -> 0.475 (sklearn 0.474);
#: taxi mean 0.346 -> 0.233, seed 7 0.147 -> 0.264 (sklearn 0.381); M3
#: speed istella 15.7 -> 15.9 ms (neutral). SparseRandomProjection's nonzero PATTERN is drawn column
#: by column by systematic sampling (`srp_strat_kernel`): column j takes a
#: uniform 24-bit offset o_j (Philox stream 4 at counter j) and component c
#: is nonzero iff floor(((c+1) D + o_j) / 2^24) > floor((c D + o_j) / 2^24),
#: D = the 2^-24 grid count main's `u <= density - 2^-25` keeps. Every entry
#: is still nonzero with probability D / 2^24 (main's), entries of different
#: columns stay independent, and the signs and the scale are main's words
#: (stream 3); only the within-column count changes, from Binomial(k, density)
#: to floor or ceil of k * density. WHY: sparse-rp istella's distortion
#: 1.883 vs sklearn's 0.474 is that count on one dominant raw column: with
#: k = 10 and density 1/sqrt(220), a column picked twice gives
#: |2 * 1.483 - 1| = 1.97 and once |1.483 - 1| = 0.48 (the projected squared
#: distance of a pair separated along that column is count * s^2 * dx^2,
#: s^2 = 1/(k density) = 1.483); main's seed-7 draw has 27 of 220 columns at
#: count >= 2 (sklearn's draw has its own luck). Stratifying removes that
#: variance term for every input and leaves the off-diagonal terms' law
#: alone. The 'auto' n_components and compute_inverse_components routes
#: (not fused) keep main's draw.
# TOMBSTONE: MOJOLEARN_XD_FAST_SRP_STRAT_OFF (old path beside the FAST + Apple default, no A/B recorded) deleted 2026-11-15 by lane/expdel2-18-decomposition; code recoverable at f45bdace85.
# Restore: git apply experiments/removed/MOJOLEARN_XD_FAST_SRP_STRAT_OFF.patch; record in docs/TOMBSTONES.md.
comptime GRP_FAST_SRP_STRAT = GRP_FAST_FUSED
comptime GRP_CLS2_ANY = GRP_CLS2_DEVSCAN


# grp_cls2_py (the compiled-in switch bits) lives in the shell next to this file.


def dev_move_run(
    src: Int, idx: Int, dst: Int, op: Int, count: Int, a1: Int, a2: Int, a3: Int, ist: Int, ioff: Int,
    nsrc: Int, ndst: Int, nidx: Int,
) raises -> Int:
    """`x_decomp_move` on device ids, enqueued (no sync); p = [op, count, a1,
    a2, a3, ist, ioff, nsrc, ndst, nidx] (lane apple-fast-py2mojo-decomp)."""
    if op < MOVE_TAKE_ROWS or op > MOVE_LAST:
        raise Error("x_decomp: unknown move op")
    if op != MOVE_FILL0 and a1 <= 0 and count > 0:
        raise Error("x_decomp: move needs a positive width")
    var ps = _ptr(src, max(nsrc, 1))
    var pi = _ptr(idx, max(nidx, 1))
    var pd = _ptr(dst, max(ndst, 1))
    launch_move(xd_ctx(), op, ps, pi, pd, count, a1, a2, a3, ist, ioff)
    return count


# ---- GRP_FAST_FUSED (lane apple-fast-gap-kapprox2)
def grp_rand_scale_kernel(dst: F32Ptr, count: Int32, seed: UInt32, mode: Int32, s: Float32, thr: Float32):
    """The projection matrix in one pass. mode 0 (Gaussian): `rand_kernel`
    (stream 1, kind 1) then `ew_kernel(OP_SCALE)` with unit operands. mode 1
    (sparse, density < 1): the sign (stream 3, kind 2) scaled by s, kept
    where the uniform (stream 2, kind 0) is not above thr, else 0: main's
    `ew select(u, 0, scale(sign))`. mode 2: the scaled sign alone (density
    1). The same `rand_cell` / `ew_cell` words as main's three launches."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        var v: Float32
        if mode == 0:
            v = ew_cell(OP_SCALE, rand_cell(i, seed, UInt32(1), 1), Float32(1), Float32(1), s)
        else:
            var sg = ew_cell(OP_SCALE, rand_cell(i, seed, UInt32(3), 2), Float32(1), Float32(1), s)
            if mode == 1:
                v = ew_cell(OP_SELECT, rand_cell(i, seed, UInt32(2), 0), Float32(0), sg, thr)
            else:
                v = sg
        dst.unsafe_store(i, v)


def srp_strat_kernel(dst: F32Ptr, count: Int32, d: Int32, seed: UInt32, dgrid: UInt32, s: Float32):
    """GRP_FAST_SRP_STRAT: the sparse matrix (row-major, k x d, entry i =
    c d + j) with the column-stratified pattern (module comment above):
    nonzero iff the systematic-sampling boundary falls in [c D, (c+1) D)
    after column j's offset; the value is main's scaled sign
    (`ew_cell(OP_SCALE, rand_cell(i, seed, 3, 2))`), else 0. Integer
    arithmetic only (Metal has no float64); one Philox call per entry for
    the offset (recomputed per row: no scratch, no second launch)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        var dd = Int(d)
        var c = i // dd
        var j = i - c * dd
        var r = philox4x32_10(
            SIMD[DType.uint32, 4](UInt32(j & 0xFFFFFFFF), UInt32(4), UInt32(j >> 32), 0),
            SIMD[DType.uint32, 2](seed, UInt32(0x5EED)),
        )
        var off = UInt64(r[0] >> 8)
        var g = UInt64(dgrid)
        var lo = (UInt64(c) * g + off) >> 24
        var hi = (UInt64(c + 1) * g + off) >> 24
        var v = Float32(0)
        if hi != lo:
            v = ew_cell(OP_SCALE, rand_cell(i, seed, UInt32(3), 2), Float32(1), Float32(1), s)
        dst.unsafe_store(i, v)


# THE STAGE'S LEASE (lane linalg-owner, 2026-11-22). One stage per process
# and no lock: two fused fits at once raced its first creation (a buffer
# dropped under queued kernels), folded each other's partials and overwrote
# the pinned word before the other read it (a wrong non-finite position). Now
# the lock word is held from the stage's creation through the scan kernels,
# the wait and the read of the word.
struct _GrpStage(Defaultable, Movable):
    """The fused fit's pooled scan partials (device) and their pinned copy."""
    var part: Optional[DeviceBuffer[DType.int32]]
    var host: Optional[HostBuffer[DType.int32]]
    var lock: List[Int64]

    def __init__(out self):
        self.part = Optional[DeviceBuffer[DType.int32]]()
        self.host = Optional[HostBuffer[DType.int32]]()
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime GRP_STAGE = SharedSlot[_GrpStage, "MojolearnXDecompGrpFusedStageV2", 2]


def grp_fit_fused_run(
    src: F32Ptr, cnt: Int, dst: Int, host_out: F32Ptr, count: Int, seed_in: Int, mode: Int, sd: Int, sgrid: Int,
    sc_in: Float64, thr_in: Float64,
) raises -> Int:
    """p = [count, seed, mode], s = [scale, threshold]: the first flat
    index of a NaN or infinity among the n floats at xaddr (or -1), the
    count-entry matrix (`grp_rand_scale_kernel` mode) into the device
    matrix dst, and its words copied
    to the host floats at out; one synchronize. Registered only under
    GRP_FAST_FUSED. sd and sgrid are p[3] and p[4] in the stratified sparse
    mode (mode 3 under GRP_FAST_SRP_STRAT), else 1 and 0."""
    var seed = UInt32(seed_in & 0xFFFFFFFF)
    comptime if GRP_FAST_SRP_STRAT:
        if mode == 3:
            if sd <= 0 or count % sd != 0 or sgrid <= 0 or sgrid > 16777216:
                raise Error("x_decomp_grp_fit_fused: stratified sparse mode needs n_features > 0 dividing count and 0 < D <= 2^24")
    var sc = Float32(sc_in)
    var thr = Float32(thr_in)
    var pd = _ptr(dst, max(count, 1))
    var best = NONFINITE_NONE
    var ctx = xd_ctx()
    var buf = pool_take["MojolearnXDecompCls2ScanV2"](ctx, max(cnt, 1))
    var st = GRP_STAGE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](st[].lock.unsafe_ptr())
    shared_slot_wait_lock(lock)  # lane concurrency: held across the scan's wait, so a waiter yields instead of spinning
    try:
        if not st[].part:
            # 512 partials plus the slot their device-folded minimum lands in
            st[].part = ctx.enqueue_create_buffer[DType.int32](513)
            st[].host = ctx.enqueue_create_host_buffer[DType.int32](1)
        var blocks = _scan_blocks(cnt) if cnt > 0 else 0
        if cnt > 0:
            ctx.enqueue_copy(dst_buf=buf.create_sub_buffer[DType.float32](0, cnt), src_ptr=src)
            ctx.enqueue_function[nonfinite_partial_kernel](
                st[].part.value().unsafe_ptr(), buf.unsafe_ptr(), Int32(cnt),
                grid_dim=(blocks, 1, 1), block_dim=(SCAN_TPB, 1, 1),
            )
            # the partials fold on the device; one word home (lane cpu3-core)
            ctx.enqueue_function[min_partials_kernel](
                st[].part.value().unsafe_ptr() + 512, st[].part.value().unsafe_ptr(),
                Int32(blocks), grid_dim=(1, 1, 1), block_dim=(SCAN_TPB, 1, 1),
            )
            ctx.enqueue_copy(dst_ptr=st[].host.value().unsafe_ptr(),
                             src_buf=st[].part.value().create_sub_buffer[DType.int32](512, 1))
        if count > 0:
            var strat = False
            comptime if GRP_FAST_SRP_STRAT:
                # p = [count, seed, 3, n_features, D]: the stratified sparse
                # pattern (srp_strat_kernel); modes 0-2 are main's kernel
                strat = mode == 3
                if strat:
                    ctx.enqueue_function[srp_strat_kernel](
                        pd, Int32(count), Int32(sd), seed, UInt32(sgrid), sc,
                        grid_dim=_blocks(count), block_dim=TPB,
                    )
            if not strat:
                ctx.enqueue_function[grp_rand_scale_kernel](
                    pd, Int32(count), seed, Int32(mode), sc, thr, grid_dim=_blocks(count), block_dim=TPB
                )
            ctx.enqueue_copy(dst_ptr=host_out, src_buf=_pool_buf_view(dst, count))
        ctx.synchronize()
        if cnt > 0:
            best = st[].host.value().unsafe_ptr()[0]
    finally:
        shared_slot_unlock(lock)
    pool_give["MojolearnXDecompCls2ScanV2"](buf^)
    return -1 if best == NONFINITE_NONE else Int(best)


def _pool_buf_view(id: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """The first `count` floats of pooled matrix id as a sub-buffer."""
    var buffer = pool_buffer(id, count)
    var view = buffer.create_sub_buffer[DType.float32](0, count)
    _ = buffer^
    return view^


# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_decomp.patch


# TOMBSTONE: MOJOLEARN_MCD_ORDERED_COV (mcd_cov_probe_run, the x_decomp_mcd_cov_probe test seam of its quality tool) deleted
# 2026-11-08 by 65b756872d; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/MOJOLEARN_MCD_ORDERED_COV.patch
