# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The native drivers' kit on the device, resident (lane hr-kit, 2026-10-02).

MinCovDet's fast_mcd (x_decomp/mcd.mojo) and LatentDirichletAllocation's
online pass (x_decomp/lda_online.mojo) make thousands of kit calls on
operands of a few hundred values. `Kit[DevExec]` would pay an upload, a
launch, a download and two syncs for each one. Here every matrix lives in a
pooled device buffer (x_decomp/resident.mojo) and every kit call is an
enqueued launch, with no sync:

- the launch sequences are DevExec's own (`launch_ew`, `launch_gemm`,
  `launch_colsum`, `launch_rowsum`, `launch_lu`, `rand_kernel`,
  `gamma_kernel`, `launch_lda_rows`, `DevExec.eigh_into`), so every value
  is the same bits as `Kit[DevExec]`, which is the same bits as the CPU
  column's kit (every x-decomp lane's GPU == CPU claim);
- the host reads a value only where the search branches on it: a C-step's
  log determinant (the LU's diagonal and pivots, and the summed logs, in
  ONE sync), the distances it selects the next support from, the Philox
  draws a permutation sorts, and the eigenvalues the eigen solve already
  hands back. Online LDA's pass reads its (offset + n_batch_iter)^-decay
  weights for every mini-batch in ONE sync before the loop, then runs the
  whole pass with no sync until the final download;
- copies only (no arithmetic) in the three kernels below: a row gather, a
  diagonal gather and the pinvh mask.

Host floats a launch reads are held (`hold_f`, `hold_i`) until the next
sync, so an enqueued upload never reads freed memory."""
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext

from x_decomp.cells import F32Ptr, I32Ptr
from checks.numerics import ftz
from x_decomp.pinv_cell import pinv_cutoff, pinv_weight, pinv_rtol_default  # lane w530-t13: the one pinv cell
from x_decomp.svd_ops import qr_op_q, qr_op_q_words
from core.step_gate import step_gate_open_word
from x_decomp.eigh_tridiag import EighTdScratch, td_solves_queued
from x_decomp.device import (
    DevExec,
    EighTail,
    SvdTail,
    LU_SCAL_LEN,
    TPB,
    _blocks,
    _down,
    colsum_scratch,
    gamma_kernel,
    gemm_scratch,
    launch_colsum,
    launch_ew,
    launch_gemm,
    launch_gemm_ordered,
    launch_lu,
    launch_rowsum,
    launch_sqdist,
    launch_trisolve,
    lasso_rows_kernel,
    lars_rows_kernel,
    omp_rows_kernel,
    launch_lda_bound,
    absmax_scratch,
    launch_absmax,
    cd_rows_kernel,
    launch_lda_rows,
    rand_kernel,
    rowsum_scratch,
    xd_ctx,
    XD_EIGH_ONE_BLOCK_N,
    eigh_batch_one_block_pays,
)
from x_decomp.qr_bounded import QRB_CELLS
from x_decomp.kit import (
    Mat, OP_GTS, OP_SELECT, mat_const, OP_ABS, OP_ADD, OP_ADDS, OP_DIGAMMA, OP_DIV, OP_EXP, OP_LOGS, OP_MUL, OP_RECIP, OP_SCALE, OP_SUB,
    mat_from,
)
from std.atomic import Atomic
from std.builtin.sort import sort
from core.device_zero import enqueue_fill
from core.device_fold import device_exclusive_scan_total_from, scan_total_blocks
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len
from x_decomp.mcd import MCD_LOCKSTEP
from x_decomp.mcd import _key, _F32_EPS, _FLT_MIN, _neg_inf, _pos_inf, det_rose
from x_decomp.fast_gates import DECOMP_FAST_DICT_DEV, MCD_DEVICE_CSTEPS
# (`fast_mcd_fast`, x_decomp/mcd_fast.mojo, and `dict_update_dev`, x_decomp/dict_fast.mojo, are fast-only: each is
# imported inside the `comptime if` branch that calls it, never here)
from x_decomp.resident import pool_buffer, _pool_buf_view, _ptr, pool_alloc, pool_free
from x_decomp.moves import MOVE_FILL0, MOVE_TAKE_COLS, MOVE_TRANSPOSE
from x_decomp.cells import LARS_ROW_EXTRA
from x_decomp.moves_device import launch_move
from x_decomp.select_dev import enqueue_sel_reduce, order_small_kernel
from x_decomp.select_ops import SEL_ORDER_MAX, order_rank

#: `_expansion_decomp._F64_EPS`, the `adds` of LDA's `norm_phi`
comptime _F64_EPS: Float64 = 2.220446049250313e-16


# ---- copies (no arithmetic)
def gather_rows_kernel(src: F32Ptr, idx: I32Ptr, dst: F32Ptr, m: Int32, c: Int32):
    """dst row a = src row idx[a] (`take_rows`)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(m) * Int(c):
        var a = t // Int(c)
        var j = t % Int(c)
        dst.unsafe_store(t, src.unsafe_load(Int(idx.unsafe_load(a)) * Int(c) + j))


def put_gated_kernel(gate: I32Ptr, dst: F32Ptr, src: F32Ptr, n: Int32):
    """dst[i] = src[i] while the loop's done word gate[0] is 0 (`DKit.put_gated`)."""
    if gate.unsafe_load(0) != Int32(0):
        return
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        dst.unsafe_store(i, src.unsafe_load(i))


def diag_kernel(a: F32Ptr, dst: F32Ptr, n: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        dst.unsafe_store(i, a.unsafe_load(i * Int(n) + i))


def pinv_mask_dev_kernel(keep: F32Ptr, w: F32Ptr, dst: F32Ptr, n: Int32, eps: Float32):
    """dst[j] = keep[j] where |w[j]| > cut, else 0 (`_pinvh`'s mask; the
    comparison on the bit patterns of the two non-negative values, which
    order them as IEEE does, subnormals included, NaN never above), with
    the cut taken on the device from the
    ascending w (lane n9-decomp-eigh-families: was two words home and a
    sync): wmax = |w[0]|, replaced by |w[n-1]| when larger (Python max()),
    cut = (wmax n) eps. In binary64 on the host that product was exact
    (24-bit wmax times n < 2^29) and eps = 2^-23 an exact scale, so the
    float32 product's one rounding then the exact scale is the same word."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nn = Int(n)
    if j >= nn:
        return
    var wmax = abs(w.unsafe_load(0))
    var a_last = abs(w.unsafe_load(nn - 1))
    if a_last > wmax:
        wmax = a_last
    var cut = (wmax * Float32(nn)) * eps
    var ab = bitcast[DType.uint32](w.unsafe_load(j)) & UInt32(0x7FFFFFFF)
    var cb = bitcast[DType.uint32](cut) & UInt32(0x7FFFFFFF)
    var take = ab <= UInt32(0x7F800000) and cb <= UInt32(0x7F800000) and ab > cb
    dst.unsafe_store(j, keep.unsafe_load(j) if take else Float32(0))


def pinv_inv_dev_kernel(s: F32Ptr, inv: F32Ptr, r_in: Int32, rtol: Float32):
    """inv[j] = the pseudo-inverse's weight of s[j] (x_decomp/pinv_cell.mojo `pinv_weight`: OP_SELECT then OP_RECIP)
    with the cutoff `pinv_cutoff(s[0], 0, rtol)` taken here (PLS's `_pinv`; lane n9b-device-svd-qr: was s[0] home
    and the product in binary64). lane w530-t13: the cutoff and the weight are the one pinv cell's, the same
    `linalg.pinv` and PLS's host kits use (was the product spelled here as f32(f32(s[0] mx) eps): the same word
    outside the subnormal edge, and no longer infinite when s[0] mx overflows while s[0] rtol does not)."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j >= Int(r_in):
        return
    var cut = pinv_cutoff(s.unsafe_load(0), Float32(0), rtol)
    inv.unsafe_store(j, pinv_weight(s.unsafe_load(j), cut))


# TOMBSTONE: MOJOLEARN_XD_FAST_SVD_ONE_BLOCK (NOISE: NV L40S 8 cells, median 1.00, 0.97..1.05) deleted 2026-11-24 by lane/o3-decomp (ab-outcome-3); code recoverable at c23cb55fda.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XD_FAST_SVD_ONE_BLOCK.ab-outcome-3.patch
# (dk_eig_sticky_kernel: the one-block SVD op's sticky status word, read only by that arm.)


def dk_rev_vec_kernel(src: F32Ptr, dst: F32Ptr, n: Int32):
    """dst[i] = src[n - 1 - i]: an ascending spectrum descending (a copy)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        dst.unsafe_store(i, src.unsafe_load(Int(n) - 1 - i))


def dk_rev_cols_t_kernel(src: F32Ptr, dst: F32Ptr, n: Int32):
    """dst = (src with its columns reversed)^T for an n x n src: row i of
    dst is column n - 1 - i of src (`mat_t(rev_cols(V))`, a copy)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nn = Int(n)
    if t >= nn * nn:
        return
    var i = t // nn
    var j = t - i * nn
    dst.unsafe_store(t, src.unsafe_load(j * nn + (nn - 1 - i)))


def dk_eig_floor_kernel(w: F32Ptr, dst: F32Ptr, n: Int32, eps: Float32, fmin: Float32):
    """FastICA's floored spectrum on the device (lane n9-decomp-eigh-families:
    was w home and a sync): floor = max(w[n-1] eps, fmin), dst[i] =
    OP_MAXS(w[i], floor). eps = 2^-23 is an exact scale, so the float32
    product is the binary64 product's word."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nn = Int(n)
    if i >= nn:
        return
    var top = ftz(w.unsafe_load(nn - 1)) * eps
    var fl = fmin
    if top > fl:
        fl = top
    var x = ftz(w.unsafe_load(i))
    dst.unsafe_store(i, x if x > fl else fl)



# ---- the C-step's selections on the device (lane cpu3-core) ---------------
# The search used to download every distance vector and every draw vector and
# select / sort on the host (`smallest_sorted`, `argsort_values`). Here the
# (value, index) order is a stable radix sort of the values' monotone images
# (ties keep index order, so the order is Python's tuple order), the h
# smallest are marked and compacted in index order by a scan, and the rows
# are gathered from the resident index vector: the same rows, the same
# order, so the same bits as the host column.
comptime U32Ptr = MutPointer[UInt32, MutAnyOrigin]


def mcd_sort_keys_kernel(v: F32Ptr, n: Int32, keys: U32Ptr, vals: U32Ptr, bad: I32Ptr):
    """keys[i] = `_key(v[i], i)`'s high word (v's monotone image, -0.0 as
    +0.0), vals[i] = i; a NaN sets bad[0] (`_key`'s refusal)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        # NaN and the zero test on the bit pattern (lane cpu4-misc review):
        # no fast-math fold of `x != x` and no flush of a subnormal to the
        # +0.0 key, so the key is `_key`'s on every vendor
        var ub = bitcast[DType.uint32](v.unsafe_load(i))
        var mag = ub & UInt32(0x7FFFFFFF)
        if mag > UInt32(0x7F800000):
            bad.unsafe_store(0, Int32(1))
        if mag == UInt32(0):
            ub = UInt32(0)
        var tw = ub ^ UInt32(0xFFFFFFFF) if (ub >> 31) == UInt32(1) else ub | UInt32(0x80000000)
        keys.unsafe_store(i, tw)
        vals.unsafe_store(i, UInt32(i))


def u32_to_idx_kernel(vals: U32Ptr, n: Int32, dst: I32Ptr):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        dst.unsafe_store(i, Int32(Int(vals.unsafe_load(i))))


def mark_head_kernel(order: U32Ptr, h: Int32, flag: I32Ptr):
    """flag[order[a]] = 1 for a < h (flag zeroed before)."""
    var a = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if a < Int(h):
        flag.unsafe_store(Int(order.unsafe_load(a)), Int32(1))


def emit_marked_kernel(flag: I32Ptr, scan: I32Ptr, n: Int32, dst: I32Ptr):
    """dst[scan[i]] = i for every marked i: the marked rows in index order."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        if flag.unsafe_load(i) != Int32(0):
            dst.unsafe_store(Int(scan.unsafe_load(i)), Int32(i))


def mark_rows_kernel(dst: F32Ptr, idx: I32Ptr, m: Int32):
    """dst[idx[a]] = 1 for a < m (the support vector)."""
    var a = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if a < Int(m):
        dst.unsafe_store(Int(idx.unsafe_load(a)), Float32(1))


def mark_rows_of_kernel(dst: F32Ptr, base: I32Ptr, idx: I32Ptr, m: Int32):
    """dst[base[idx[a]]] = 1 for a < m (a support inside a row subset)."""
    var a = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if a < Int(m):
        dst.unsafe_store(Int(base.unsafe_load(Int(idx.unsafe_load(a)))), Float32(1))


def scatter_rows_kernel(dst: F32Ptr, idx: I32Ptr, src: F32Ptr, m: Int32):
    """dst[idx[a]] = src[a] for a < m (distances back to their rows)."""
    var a = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if a < Int(m):
        dst.unsafe_store(Int(idx.unsafe_load(a)), src.unsafe_load(a))


def logdet_sign_kernel(diag: F32Ptr, piv: I32Ptr, n: Int32, dst: I32Ptr):
    """`_slogdet`'s sign rule on the device: dst[0] = 1 when a pivot is 0;
    dst[1] counts the negative pivots plus the row swaps (integer atomics,
    exact). dst zeroed before."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        var x = diag.unsafe_load(i)
        if x == Float32(0):
            dst.unsafe_store(0, Int32(1))
        var c = Int32(0)
        if x < Float32(0):
            c += 1
        if Int(piv.unsafe_load(i)) != i:
            c += 1
        if c != Int32(0):
            _ = Atomic.fetch_add(dst.unsafe_offset(1), c)


def order_small_i32_kernel(src: F32Ptr, dst: I32Ptr, n: Int32):
    """`order_small_kernel`'s stable ascending order stored as int32 words
    (dst[rank(i)] = i), the coordinate order `cd_rows_kernel` reads: the same
    rank, the same integer the host read back as `Int(Float32(i))`."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nn = Int(n)
    if i < nn:
        dst.unsafe_store(order_rank(src, nn, i), Int32(i))


# ---- the resident matrix
struct DMat(Movable):
    """A row-major float32 matrix in a pooled device buffer, or a view of
    rows of one (`own` False: the view never frees)."""
    var id: Int
    var off: Int
    var r: Int
    var c: Int
    var own: Bool

    def __init__(out self, r: Int, c: Int) raises:
        self.id = pool_alloc(max(r * c, 1))
        self.off = 0
        self.r = r
        self.c = c
        self.own = True

    def __init__(out self, *, borrowed_pool: Int, r: Int, c: Int):
        """A view of a whole pool buffer this matrix never frees (lane vdf-scope-neural4: a resident X the caller
        owns, such as a fold the XDecomp member took on the device, read in place by a solver)."""
        self.id = borrowed_pool
        self.off = 0
        self.r = r
        self.c = c
        self.own = False

    def __init__(out self, *, rows_of: DMat, row0: Int, rows: Int):
        self.id = rows_of.id
        self.off = rows_of.off + row0 * rows_of.c
        self.r = rows
        self.c = rows_of.c
        self.own = False

    def __init__(out self, *, pool: Int, rows: Int, cols: Int):
        """A caller's pool buffer of at least `rows * cols` words read in
        place (an addition, lane vdf-scope-pls: the PLS fit's centred X and
        Y, already resident in the door's kit). The caller owns it: this
        view never frees."""
        self.id = pool
        self.off = 0
        self.r = rows
        self.c = cols
        self.own = False

    def __deinit__(deinit self):
        if self.own:
            try:
                pool_free(self.id)
            except:
                pass

    def n(self) -> Int:
        return self.r * self.c

    def p(self) raises -> F32Ptr:
        return _ptr(self.id, self.off + max(self.n(), 1)).unsafe_offset(self.off)


def _mode(xr: Int, xc: Int, ar: Int, ac: Int) raises -> Int:
    """`Kit.mode`: `_Kit.ew`'s `mode_of`, in its order."""
    if xr == ar and xc == ac:
        return 0
    if xr == 1 and xc == ac:
        return 1
    if xc == 1 and xr == ar:
        return 2
    if xr == 1 and xc == 1:
        return 3
    raise Error("x_decomp: cannot broadcast")


struct _Eig(Movable):
    """`DKit.eigh`'s answer, resident: w (1 x n ascending) and V (n x n,
    vectors in columns). Nothing comes home (lane n9-decomp-eigh-families:
    the host copy `wh` and its sync are gone)."""
    var wd: DMat
    var vd: DMat

    def __init__(out self, var wd: DMat, var vd: DMat):
        self.wd = wd^
        self.vd = vd^


struct QrQScratch(Movable):
    """`DKit.qr_q`'s work copy, scratch and open gate for matrices of up to
    m rows and n columns (qc columns of Q). Queued calls run in order, so
    they may share one."""
    var gate: DeviceBuffer[DType.int32]
    var a: DeviceBuffer[DType.float32]
    var words: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, m: Int, n: Int, qc: Int) raises:
        self.gate = step_gate_open_word(ctx)
        self.a = ctx.enqueue_create_buffer[DType.float32](max(m * n, 1))
        self.words = ctx.enqueue_create_buffer[DType.float32](qr_op_q_words(max(m, 1), max(n, 1), max(qc, 1)))


struct DKit(Movable):
    """`Kit`'s calls on resident matrices, enqueued on x_decomp's one
    context."""
    var ctx: DeviceContext
    var one: DMat
    var hold_f: List[List[Float32]]
    var hold_i: List[List[Int32]]
    # `smallest_dev`'s NaN refusal word, resident for the kit's life and
    # read at the next `sync` (lane idn-regress: was a sync a selection)
    var nan_word: DMat
    var nan_host: List[Int32]
    var nan_pending: Bool
    # TOMBSTONE: the eigh op's sticky status word (`eig_word`, `eig_host`, `eig_pending`, read at `sync`) deleted
    # 2026-11-13 by lane perf-decomp-eigh: `eigh` runs `DevExec.eigh_into`, which raises on an unconverged
    # solve itself; code recoverable at the lane's base (origin/main bc85d7e247).
    # TOMBSTONE: MOJOLEARN_XD_FAST_SVD_ONE_BLOCK (NOISE: NV L40S 8 cells, median 1.00, 0.97..1.05) deleted 2026-11-24 by lane/o3-decomp (ab-outcome-3); code recoverable at c23cb55fda.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XD_FAST_SVD_ONE_BLOCK.ab-outcome-3.patch
    # (DKit's svd_word / svd_host_word / svd_pending: the one-block SVD op's status words.)
    # lane mcd-per-step-cost (2026-11-14): `eigh_deferred`'s status words
    # (one per narrow solve since the last sync), read at the next `sync`,
    # so MinCovDet's narrow pinvh adds no drain of its own to a C-step
    # whose log determinant already waits there
    var eig_status: List[DeviceBuffer[DType.int32]]
    var eig_host: List[Int32]
    # what the last `eigh`'s and `svd`'s queued tails read, held to the next `sync` and released there (lane w697f).
    # The callers sync before any larger buffer is made: see `eigh_deferred` for the one that does not
    var eig_tail: Optional[EighTail]
    var svd_tail: Optional[SvdTail[DType.float32]]
    # the selection scratch (`_sorted_order`, `smallest_dev`): keys, vals,
    # temp keys, temp vals as uint32; counts, flag, scan as int32. Created
    # on the first selection and grown to the largest n, then reused by
    # every later selection of the fit (was seven device buffers created a
    # selection, one selection a C-step)
    var sel_cap: Int
    var sel_u32: List[DeviceBuffer[DType.uint32]]
    var sel_i32: List[DeviceBuffer[DType.int32]]
    # the drains this kit's `sync` ran (checks/mcd_step_cost_check.mojo)
    var drains: Int

    def __init__(out self) raises:
        self.ctx = xd_ctx()
        self.one = DMat(1, 1)
        self.hold_f = List[List[Float32]]()
        self.hold_i = List[List[Int32]]()
        self.nan_word = DMat(1, 1)
        self.nan_host = List[Int32](length=1, fill=Int32(0))
        self.nan_pending = False
        self.eig_status = List[DeviceBuffer[DType.int32]]()
        self.eig_host = List[Int32]()
        self.eig_tail = None
        self.svd_tail = None
        self.sel_cap = 0
        self.sel_u32 = List[DeviceBuffer[DType.uint32]]()
        self.sel_i32 = List[DeviceBuffer[DType.int32]]()
        self.drains = 0
        # the unused broadcast operand: Kit's `one`, a 0
        var z = List[Float32](length=1, fill=Float32(0))
        self.ctx.enqueue_copy(
            dst_buf=_pool_buf_view(self.one.id, 1),
            src_ptr=F32Ptr(unsafe_from_address=Int(z.unsafe_ptr())),
        )
        self.hold_f.append(z^)
        var nv = _pool_buf_view(self.nan_word.id, 1)
        enqueue_fill(self.ctx, nv, Float32(0))
        _ = nv^

    # ---- movement
    def _sub(self, D: DMat) raises -> DeviceBuffer[DType.float32]:
        var buffer = pool_buffer(D.id, D.off + max(D.n(), 1))
        var view = buffer.create_sub_buffer[DType.float32](D.off, max(D.n(), 1))
        _ = buffer^
        return view^

    def upload_into(mut self, D: DMat, var src: List[Float32]) raises:
        if D.n() > 0:
            var sp = F32Ptr(unsafe_from_address=Int(src.unsafe_ptr()))
            self.ctx.enqueue_copy(dst_buf=self._sub(D), src_ptr=sp)
        self.hold_f.append(src^)

    def upload(mut self, A: Mat) raises -> DMat:
        var out = DMat(A.r, A.c)
        self.upload_into(out, A.d.copy())
        return out^

    def get(self, D: DMat) raises -> Mat:
        """D's values into a host matrix, ENQUEUED: read it after `sync`."""
        if D.off != 0:
            raise Error("x_decomp: a row view is not downloaded")
        var out = Mat(D.r, D.c)
        if D.n() > 0:
            var buffer = pool_buffer(D.id, D.n())
            _down(self.ctx, buffer, out.p(), D.n())
            _ = buffer^
        return out^

    def sync(mut self) raises:
        var check = self.nan_pending
        if check:
            self.ctx.enqueue_copy(
                dst_ptr=F32Ptr(unsafe_from_address=Int(self.nan_host.unsafe_ptr())),
                src_buf=_pool_buf_view(self.nan_word.id, 1),
            )
        var ne = len(self.eig_status)
        while len(self.eig_host) < ne:  # driver-loop: grows once to the most solves between two syncs
            self.eig_host.append(Int32(0))
        for i in range(ne):  # small-loop(eig_status: narrow eigh solves since the last sync, one or two a C-step)
            self.ctx.enqueue_copy(
                dst_ptr=I32Ptr(unsafe_from_address=Int(self.eig_host.unsafe_ptr()) + 4 * i),
                src_buf=self.eig_status[i],
            )
        self.ctx.synchronize()
        self.drains += 1
        self.eig_tail = None
        self.svd_tail = None
        self.hold_f.clear()
        self.hold_i.clear()
        if ne > 0:
            self.eig_status.clear()
            for i in range(ne):  # small-loop(eig_status: as above)
                if self.eig_host[i] != Int32(0):
                    raise Error(
                        "eigh: " + String(Int(self.eig_host[i])) + " solve(s) did not converge"
                        " (a resident narrow solve read at the next sync). An unconverged decomposition"
                        " is not returned as if it were one; check the input for NaN or infinity and"
                        " rescale columns of very different size."
                    )
        if check:
            self.nan_pending = False
            if self.nan_host[0] != Int32(0):
                # `_key`'s refusal, as the host sort raised it; every fit
                # ends in a sync (`fast_mcd_dev`), so none goes unread
                raise Error("x_decomp MinCovDet: a NaN distance or draw has no order (refused)")

    def copy(self, A: DMat) raises -> DMat:
        var out = DMat(A.r, A.c)
        if A.n() > 0:
            self.ctx.enqueue_copy(dst_buf=self._sub(out), src_buf=self._sub(A))
        return out^

    def put(self, dst: DMat, src: DMat) raises:
        """src's words into dst (same shape; either may be a row view)."""
        if dst.r != src.r or dst.c != src.c:
            raise Error("x_decomp: put needs equal shapes")
        if src.n() > 0:
            self.ctx.enqueue_copy(dst_buf=self._sub(dst), src_buf=self._sub(src))

    # ---- selections on the device (lane cpu3-core)
    def _sel_scratch(mut self, n: Int) raises:
        """The selection scratch at capacity >= n. Growing it releases buffers
        an earlier selection's queued launches may still read, so a kit's
        FIRST selection is its largest: MinCovDet, the one user, opens with
        `argsort_dev` over all n rows or selects over all n rows every time."""
        if n <= self.sel_cap and len(self.sel_u32) == 4:
            return
        var cap = max(max(n, self.sel_cap), 1)
        self.sel_u32.clear()
        self.sel_i32.clear()
        for _ in range(4):  # driver-loop: over the four uint32 scratch roles
            self.sel_u32.append(self.ctx.enqueue_create_buffer[DType.uint32](cap))
        self.sel_i32.append(self.ctx.enqueue_create_buffer[DType.int32](max(frs_counts_len(cap), 1)))
        self.sel_i32.append(self.ctx.enqueue_create_buffer[DType.int32](cap))
        # the marks' scan (cap + 1), then its segment totals
        self.sel_i32.append(self.ctx.enqueue_create_buffer[DType.int32](cap + 1 + scan_total_blocks(cap)))
        self.sel_cap = cap

    def _sorted_order(mut self, v: DMat, bad: I32Ptr) raises -> DeviceBuffer[DType.uint32]:
        """v's indices in (value, index) order, resident (a stable radix
        sort of the monotone images); a NaN sets the word at `bad`. The
        answer is the kit's selection scratch: read it before the next
        selection."""
        var n = v.n()
        self._sel_scratch(n)
        # shared references to the kit's scratch (no allocation)
        var keys = self.sel_u32[0]
        var vals = self.sel_u32[1]
        var tk = self.sel_u32[2]
        var tv = self.sel_u32[3]
        var cnt = self.sel_i32[0]
        if n > 0:
            self.ctx.enqueue_function[mcd_sort_keys_kernel](
                v.p(), Int32(n), keys.unsafe_ptr(), vals.unsafe_ptr(), bad, grid_dim=_blocks(n), block_dim=TPB,
            )
            fast_radix_sort_pairs_u32(self.ctx, n, keys, vals, tk, tv, cnt)
        _ = keys^
        _ = tk^
        _ = tv^
        _ = cnt^
        return vals^

    # TOMBSTONE: DKit._bad_flag / DKit._refuse_nan (argsort_dev's own NaN word and its immediate drain) deleted
    # 2026-11-14 by lane mcd-per-step-cost: argsort_dev sets the kit's resident NaN word, read at the next sync
    # like smallest_dev's (two drains a MinCovDet fit); code recoverable at origin/preinteg/wave2-20261113.

    def argsort_dev(mut self, v: DMat) raises -> DMat:
        """`argsort_values(v)` as a resident (n x 1) index vector."""
        var n = v.n()
        var badp = self.nan_word.p().unsafe_bitcast[Int32]()
        var order = self._sorted_order(v, badp)
        var out = DMat(n, 1)
        if n > 0:
            self.ctx.enqueue_function[u32_to_idx_kernel](
                order.unsafe_ptr(), Int32(n), out.p().unsafe_bitcast[Int32](),
                grid_dim=_blocks(n), block_dim=TPB,
            )
        # the NaN word is read at the next sync, as smallest_dev's: the order
        # is a permutation either way, so every gather before it stays in range
        self.nan_pending = True
        _ = order^
        return out^

    def smallest_dev(mut self, v: DMat, h: Int) raises -> DMat:
        """`smallest_sorted(v, h)` as a resident (h x 1) index vector: the h
        rows with the smallest (value, index) keys, in index order."""
        var n = v.n()
        if h <= 0:
            return DMat(0, 1)
        var take = min(h, n)
        var badp = self.nan_word.p().unsafe_bitcast[Int32]()
        var order = self._sorted_order(v, badp)
        var flag = self.sel_i32[1]
        var scan = self.sel_i32[2]
        enqueue_fill(self.ctx, flag, Int32(0))
        var out = DMat(take, 1)
        if n > 0:
            self.ctx.enqueue_function[mark_head_kernel](
                order.unsafe_ptr(), Int32(take), flag.unsafe_ptr(), grid_dim=_blocks(take), block_dim=TPB,
            )
            var bsum = scan.create_sub_buffer[DType.int32](n + 1, scan_total_blocks(n))
            device_exclusive_scan_total_from(self.ctx, flag, scan, n, bsum)
            self.ctx.enqueue_function[emit_marked_kernel](
                flag.unsafe_ptr(), scan.unsafe_ptr(), Int32(n), out.p().unsafe_bitcast[Int32](),
                grid_dim=_blocks(n), block_dim=TPB,
            )
        # the NaN word is read at the next sync (the C-step's log
        # determinant): the order is a permutation either way, so every
        # gather before it stays in range
        self.nan_pending = True
        _ = order^
        _ = flag^
        _ = scan^
        return out^

    def gather_dev(mut self, X: DMat, idx: DMat) raises -> DMat:
        """`take_rows(X, idx)` with the index vector resident (in range by
        construction: every index came from a device selection over X)."""
        var m = idx.n()
        var out = DMat(m, X.c)
        if m * X.c == 0:
            return out^
        self.ctx.enqueue_function[gather_rows_kernel](
            X.p(), idx.p().unsafe_bitcast[Int32](), out.p(), Int32(m), Int32(X.c),
            grid_dim=_blocks(m * X.c), block_dim=TPB,
        )
        return out^

    # ---- the kit's calls (Kit's operands, modes and float32 scalars)
    def ew1(self, op: Int, A: DMat, s: Float64) raises -> DMat:
        var out = DMat(A.r, A.c)
        if A.n() == 0:
            return out^
        launch_ew(self.ctx, op, A.p(), self.one.p(), 3, self.one.p(), 3, out.p(), A.n(), A.c, Float32(s))
        return out^

    def ew2(self, op: Int, A: DMat, B: DMat) raises -> DMat:
        var bm = _mode(B.r, B.c, A.r, A.c)
        var out = DMat(A.r, A.c)
        if A.n() == 0:
            return out^
        launch_ew(self.ctx, op, A.p(), B.p(), bm, self.one.p(), 3, out.p(), A.n(), A.c, Float32(0))
        return out^

    def zeros(self, r: Int, c: Int) raises -> DMat:
        """`_M.zeros(r, c)` on the device."""
        var out = DMat(r, c)
        if r * c > 0:
            var sb = self._sub(out)
            enqueue_fill(self.ctx, sb, Float32(0))
            _ = sb^
        return out^

    def ew2s(self, op: Int, A: DMat, B: DMat, s: Float64) raises -> DMat:
        """`ew(op, A, B, s=s)` (lane py-runtime-b)."""
        var bm = _mode(B.r, B.c, A.r, A.c)
        var out = DMat(A.r, A.c)
        if A.n() == 0:
            return out^
        launch_ew(self.ctx, op, A.p(), B.p(), bm, self.one.p(), 3, out.p(), A.n(), A.c, Float32(s))
        return out^

    def ew3(self, op: Int, A: DMat, B: DMat, C: DMat, s: Float64) raises -> DMat:
        """`ew(op, A, B, C, s=s)` (lane py-runtime-b)."""
        var bm = _mode(B.r, B.c, A.r, A.c)
        var cm = _mode(C.r, C.c, A.r, A.c)
        var out = DMat(A.r, A.c)
        if A.n() == 0:
            return out^
        launch_ew(self.ctx, op, A.p(), B.p(), bm, C.p(), cm, out.p(), A.n(), A.c, Float32(s))
        return out^

    def reduce(self, A: DMat, op: Int) raises -> DMat:
        """`_Kit.reduce` on the device (x_decomp/select_dev.mojo)."""
        if A.n() == 0:
            raise Error("x_decomp: reduce of an empty matrix")
        var out = DMat(1, 1)
        enqueue_sel_reduce(A.p(), A.n(), op, out.p())
        return out^

    def place_row(self, D: DMat, V: DMat, row: Int) raises:
        """`_Kit.place_rows(D, V, row)`: V's words into D from row `row`."""
        if V.n() == 0:
            return
        var view = DMat(rows_of=D, row0=row, rows=V.n() // D.c)
        self.ctx.enqueue_copy(dst_buf=self._sub(view), src_buf=self._sub(V))

    def rows(self, D: DMat, a: Int, b: Int) raises -> DMat:
        """`_M.rows(a, b)` as an exact device copy."""
        var view = DMat(rows_of=D, row0=a, rows=b - a)
        return self.copy(view)

    # TOMBSTONE: `DKit.svd_host` (s and V home through `DevExec._svd_on`, a wait per XD_SVD_GROUP sweeps, the
    # order on the host, both uploaded again) deleted 2026-11-09 by lane n9b-device-svd-qr; code recoverable at
    # the lane's base origin/integ/pre-0867-w3 (5b5490960d). Restore: git apply experiments/removed/N9B_RESIDENT_SVD.patch

    def sqdist(self, A: DMat, B: DMat) raises -> DMat:
        """`_Kit.sqdist(A, B)` on the device (`launch_sqdist`)."""
        var out = DMat(A.r, B.r)
        if A.r * B.r > 0 and A.c > 0:
            launch_sqdist(self.ctx, A.p(), B.p(), out.p(), A.r, B.r, A.c, 0, Float32(2))
        return out^

    def trisolve(self, lu: DMat, idx: DMat, B: DMat, trans: Int) raises -> DMat:
        """`_Kit.trisolve` on device matrices (`launch_trisolve`)."""
        var n = lu.r
        var w = B.c
        var out = DMat(n, w)
        if n * w > 0:
            if n >= 1 << 24:
                raise Error("x_decomp: trisolve row numbers exceed float32's exact integers")
            var tmp = DMat(n * w, 1)
            launch_trisolve(self.ctx, lu.p(), idx.p(), B.p(), out.p(), tmp.p(), n, w, trans)
            self.ctx.synchronize()
        return out^

    def pad_zero_row(self, X: DMat) raises -> DMat:
        """`_Kit.pad_zero_row`: [X; 0] (copies only)."""
        var out = self.zeros(X.r + 1, X.c)
        if X.n() > 0:
            var view = DMat(rows_of=out, row0=0, rows=X.r)
            self.ctx.enqueue_copy(dst_buf=self._sub(view), src_buf=self._sub(X))
        return out^

    def const(mut self, v: Float64, r: Int, c: Int) raises -> DMat:
        return self.upload(mat_const(v, r, c))

    def cols(mut self, A: DMat, a: Int, b: Int) raises -> DMat:
        """`_M.cols(a, b)` on the device (the TAKE_COLS move)."""
        var w = b - a
        var out = DMat(A.r, w)
        if A.r * w == 0:
            return out^
        var ix = Mat(1, w)
        for j in range(w):  # small-loop(w: selected columns): the move's exact float column numbers
            ix.d[j] = Float32(a + j)
        var idx = self.upload(ix)
        launch_move(self.ctx, MOVE_TAKE_COLS, A.p(), idx.p(), out.p(), A.r * w, w, A.c, 0, 0, 0)
        self.sync()
        return out^

    def take_col(mut self, A: DMat, j: Int) raises -> DMat:
        return self.cols(A, j, j + 1)

    def neg_signs(mut self, V: DMat) raises -> DMat:
        var m1 = self.const(-1.0, 1, 1)
        var p1 = self.const(1.0, 1, 1)
        return self.ew3(OP_SELECT, self.ew1(OP_SCALE, V, -1.0), m1, p1, 0.0)

    def absmax_signs(mut self, A: DMat, by_col: Bool) raises -> DMat:
        var cnt = A.c if by_col else A.r
        var out = DMat(1, cnt)
        if cnt > 0 and A.n() > 0:
            var ns = absmax_scratch(A.r, A.c, by_col)
            var sc = DMat(max(ns, 1), 1)
            launch_absmax(self.ctx, A.p(), out.p(), sc.p(), A.r, A.c, by_col)
            self.ctx.synchronize()
        if not by_col:
            out = self.vec_t(out^)
        return self.neg_signs(out)

    def count_gt(mut self, A: DMat, s: Float64) raises -> Int:
        if A.n() == 0:
            return 0
        return Int(self.word(self.total(self.ew1(OP_GTS, A, s))))

    def svd(mut self, A: DMat, mut S: DMat, mut Vt: DMat) raises:
        """`_Kit.svd` of a resident tall A (m >= n >= 1) on a device copy:
        `DevExec.svd_desc_into`, 0.8.66's round launches with the order on the
        device, S (1 x n, descending) and Vt (n x n, row a the right singular
        vector of S[a]) left resident, ENQUEUED.

        Lane perf-decomp-eigh (2026-11-13): the one-block executor op
        (`svd_op_tall`) measured factor-analysis/istella NVIDIA 6525 -> 15992
        ms (2.45x), AMD 4143 -> 19733 ms (4.76x) against 0.8.66. As the B arm
        -D MOJOLEARN_XD_FAST_SVD_ONE_BLOCK it was no faster on the NVIDIA L40S
        (A/B nvc-ab-20261124T115722Z-d8f8b2, 8 cells, median 1.00) and was
        deleted with the op."""
        # TOMBSTONE: MOJOLEARN_XD_FAST_SVD_ONE_BLOCK (unmeasured opt-in arm, EXP:2366 PENDING) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 0564fdef0e.
        # Restore: git apply experiments/removed/MOJOLEARN_XD_FAST_SVD_ONE_BLOCK.patch; record in docs/TOMBSTONES.md.
        # (Sweep 2026-11-15: the always-False one-block branch, dk_eig_sticky_kernel and DKit's svd_word / svd_host_word / svd_pending status words removed.)
        # RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature; the sweep's folds above (7c6df8f9f7) reverted with it.
        # TOMBSTONE: MOJOLEARN_XD_FAST_SVD_ONE_BLOCK (NOISE: NV L40S 8 cells, median 1.00, 0.97..1.05) deleted 2026-11-24 by lane/o3-decomp (ab-outcome-3); code recoverable at c23cb55fda.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XD_FAST_SVD_ONE_BLOCK.ab-outcome-3.patch
        var m = A.r
        var n = A.c
        if n <= 0 or m < n:
            raise Error("x_decomp: svd needs m >= n >= 1 (a tall matrix)")
        S = DMat(1, n)
        Vt = DMat(n, n)
        var da = self.ctx.enqueue_create_buffer[DType.float32](m * n)
        self.ctx.enqueue_copy(dst_buf=da, src_buf=self._sub(A))
        var ds0 = self._sub(S)
        var dv0 = self._sub(Vt)
        self.svd_tail = Optional[SvdTail[DType.float32]](DevExec.svd_desc_into(self.ctx, da, m, n, QRB_CELLS, ds0, dv0))
        _ = da^  # consumed by the QR, whose passes waited
        _ = ds0^
        _ = dv0^

    def pinv_inv(self, S: DMat, r: Int, mx: Int) raises -> DMat:
        """PLS's pinv weights: 1 / s over s > the pinv cell's cutoff (s[0] times max(shape) 2^-23), else 0, on
        the device (`pinv_inv_dev_kernel`); mx = max(shape)."""
        if mx < 1 or mx >= 1 << 24:
            raise Error("x_decomp: the pinv cut needs 1 <= max(shape) < 2^24")
        var inv = DMat(1, r)
        if r > 0:
            self.ctx.enqueue_function[pinv_inv_dev_kernel](
                S.p(), inv.p(), Int32(r), pinv_rtol_default(mx, 1), grid_dim=_blocks(r), block_dim=TPB
            )
        return inv^

    def qr_q(mut self, A: DMat, qc: Int, mut scratch: QrQScratch) raises -> DMat:
        """The first qc columns of Q of the sliced Householder QR of a
        resident A (`DevExec.geqrf` + `DevExec.orgqr`'s launches, the executor
        op `qr_op_q`) on a device copy, resident, ENQUEUED (lane
        n9b-device-svd-qr: was A home, the host-address forms, Q up again).
        `scratch` covers A's shape and is the caller's: the queued launches
        read it to the caller's next sync."""
        var Q = DMat(A.r, qc)
        if A.n() == 0 or qc <= 0:
            return Q^
        var da = scratch.a.create_sub_buffer[DType.float32](0, A.n())
        self.ctx.enqueue_copy(dst_buf=da, src_buf=self._sub(A))
        var dq = self._sub(Q)
        qr_op_q(self.ctx, scratch.gate, da, dq, A.r, A.c, qc, scratch.words)
        return Q^

    def lda_bound(self, X: DMat, ddt: DMat, dcomp: DMat, floor: Float64) raises -> DMat:
        """The `_approx_bound` term matrix (`lda_bound_kernel`)."""
        var P = DMat(X.r, X.c)
        if X.n() > 0:
            launch_lda_bound(self.ctx, X.p(), ddt.p(), dcomp.p(), P.p(), X.r, ddt.c, X.c, Float32(floor))
        return P^

    def diag(mut self, A: DMat) raises -> DMat:
        """`_Kit.diag` (the strided TAKE_COLS move)."""
        var n = A.r
        var out = DMat(1, n)
        if n > 0:
            var idx = self.const(0.0, 1, 1)
            launch_move(self.ctx, MOVE_TAKE_COLS, A.p(), idx.p(), out.p(), n, 1, n + 1, 0, 0, 0)
            self.sync()
            _ = idx^  # the launch reads idx's pooled buffer: returned to the pool only after the sync
        return out^

    def fill0(self, A: DMat, start: Int, stride: Int, count: Int) raises:
        """`_Kit.fill0` (the FILL0 move), in place."""
        if count > 0:
            launch_move(self.ctx, MOVE_FILL0, A.p(), self.one.p(), A.p(), count, start, stride, 0, 0, 0)

    def _code_rows(self, kind: Int, G: DMat, Q: DMat, W: DMat, a: Int, b: Int, alpha: Float64, tol: Float64) raises:
        """`dev_code_rows_py`'s launches (DevExec's): kind 0 lasso (W the
        warm start), 1 lars, 2 omp (W zeroed first)."""
        var n = Q.r
        var k = Q.c
        if n == 0 or k == 0:
            return
        if n * (k * k + LARS_ROW_EXTRA * k) > 2147483647:
            raise Error("x_decomp: code rows exceed the Int32 index bound")
        var per = n * k
        if kind == 1:
            per = n * (k * k + LARS_ROW_EXTRA * k)
        elif kind == 2:
            per = n * (k * k + 3 * k)
        var dn = self.ctx.enqueue_create_buffer[DType.float32](n)
        var ds = self.ctx.enqueue_create_buffer[DType.float32](per)
        # TOMBSTONE: MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES (its use here: the bucketed code-row solves) deleted 2026-11-15 by lane/expdel2-17-decomposition (owner lane/expdel2-06-base); code recoverable at 0794ada190.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C28_BUCKET_SOLVES.expdel2-17-decomposition.patch.
        if kind == 0:
            self.ctx.enqueue_function[lasso_rows_kernel](
                G.p(), Q.p(), W.p(), ds.unsafe_ptr(), dn.unsafe_ptr(), Int32(n), Int32(k), Float32(alpha), Int32(a),
                Float32(tol), Int32(1 if b != 0 else 0), grid_dim=_blocks(n), block_dim=TPB,
            )
        else:
            var wsub = self._sub(W)
            enqueue_fill(self.ctx, wsub, Float32(0.0))
            if kind == 1:
                self.ctx.enqueue_function[lars_rows_kernel](
                    G.p(), Q.p(), W.p(), ds.unsafe_ptr(), dn.unsafe_ptr(), Int32(n), Int32(k), Int32(a), Int32(b),
                    grid_dim=_blocks(n), block_dim=TPB,
                )
            else:
                self.ctx.enqueue_function[omp_rows_kernel](
                    G.p(), Q.p(), W.p(), ds.unsafe_ptr(), dn.unsafe_ptr(), Int32(n), Int32(k), Int32(a),
                    grid_dim=_blocks(n), block_dim=TPB,
                )
        # lane n10-dictl-arima-loops: no drain, so a caller's loop reads
        # nothing home per encode.
        # KNOWN, LEFT AS IT IS (lane w697f): the scratch is released with
        # the solve queued. Held to the loop's next read it adds n + per
        # floats beside the dictionary update's and the cost's buffers; a
        # wait here costs one drain an encode.
        _ = dn^
        _ = ds^

    def lasso_rows(self, G: DMat, Q: DMat, mut W: DMat, alpha: Float64, max_iter: Int, tol: Float64,
                   positive: Bool) raises:
        self._code_rows(0, G, Q, W, max_iter, 1 if positive else 0, alpha, tol)

    def lars_rows(self, G: DMat, Q: DMat, m: Int, nnz: Int) raises -> DMat:
        var W = DMat(Q.r, Q.c)
        self._code_rows(1, G, Q, W, m, nnz, 0.0, 0.0)
        return W^

    def omp_rows(self, G: DMat, Q: DMat, nnz: Int) raises -> DMat:
        var W = DMat(Q.r, Q.c)
        self._code_rows(2, G, Q, W, nnz, 0, 0.0, 0.0)
        return W^

    def dict_fused(self, D: DMat, A: DMat, B: DMat, Y: DMat, ystd: DMat, code: DMat, counter: DMat, seed: Int,
                   mut Dn: DMat) raises -> Bool:
        """`_Kit._dict_dev`'s fused atom update (FAST builds), else False. An
        unused atom is resampled from Y's rows on the device (its per-row std
        `ystd`, `code`'s column zeroed, the resample count word `counter`)."""
        comptime if DECOMP_FAST_DICT_DEV:
            from x_decomp.dict_fast import dict_update_dev
            if D.n() == 0:
                return False
            Dn = DMat(D.r, D.c)
            _ = dict_update_dev(
                D.id, A.id, B.id, Dn.id, D.r, D.c, Y.p(), ystd.p(), Y.r, code.p(), code.r, counter.p(), seed,
            )
            return True
        else:
            return False

    def word(mut self, A: DMat) raises -> Float64:
        """`A.s[0]` as Python reads it: one word home (a sync)."""
        var h = self.get(A)
        self.sync()
        return Float64(h.d[0])

    def t(self, A: DMat) raises -> DMat:
        """`_M.T`: a vector's same words, else the TRANSPOSE move on the device."""
        var out = DMat(A.c, A.r)
        if A.n() == 0:
            return out^
        if A.r == 1 or A.c == 1:
            self.ctx.enqueue_copy(dst_buf=self._sub(out), src_buf=self._sub(A))
            return out^
        launch_move(self.ctx, MOVE_TRANSPOSE, A.p(), A.p(), out.p(), A.n(), A.r, A.c, 0, 0, 0)
        return out^

    def vec_t(self, var A: DMat) -> DMat:
        """A vector's transpose: the same buffer, the dimensions swapped."""
        var r = A.r
        A.r = A.c
        A.c = r
        return A^

    def order_small(mut self, A: DMat) raises -> List[Int32]:
        """`_Kit.order_small` read as ints (the kernel's exact floats, home)."""
        var n = A.n()
        if n > SEL_ORDER_MAX:
            raise Error("x_decomp: order_small exceeds its bound")
        var out = DMat(n, 1)
        if n > 0:
            self.ctx.enqueue_function[order_small_kernel](A.p(), out.p(), Int32(n), grid_dim=_blocks(n), block_dim=TPB)
        var h = self.get(out)
        self.sync()
        var res = List[Int32](length=max(n, 1), fill=Int32(0))
        for i in range(n):  # small-loop(n: components): the coordinate order's int32 words for cd_rows
            res[i] = Int32(Int(h.d[i]))
        return res^

    def order_small_dev(self, A: DMat) raises -> DMat:
        """`order_small` kept on the device: the stable ascending order of A's
        words as int32 bits in a (n, 1) matrix, enqueued (no download)."""
        var n = A.n()
        if n > SEL_ORDER_MAX:
            raise Error("x_decomp: order_small exceeds its bound")
        var out = DMat(n, 1)
        if n > 0:
            self.ctx.enqueue_function[order_small_i32_kernel](
                A.p(), out.p().unsafe_bitcast[Int32](), Int32(n), grid_dim=_blocks(n), block_dim=TPB
            )
        return out^

    def iota_i32(mut self, n: Int) raises -> DMat:
        """The identity coordinate order 0..n-1 as int32 bits, uploaded once."""
        var out = DMat(n, 1)
        var words = List[Float32](length=max(n, 1), fill=Float32(0))
        for j in range(n):  # small-loop(n: components): the identity order's int32 bits as upload words
            words[j] = bitcast[DType.float32](Int32(j))
        self.upload_into(out, words^)
        return out^

    def cd_rows_enq(self, W: DMat, HHt: DMat, XHt: DMat, perm: DMat) raises -> DMat:
        """`_Kit.cd_rows` on device matrices (`cd_rows_kernel`), enqueued: W
        swept in place, the violation folded by `total` into a (1, 1) matrix
        that stays on the device. `perm` is the coordinate order's W.c int32
        words, resident (`order_small_dev`, `iota_i32`).
        Lane n4-mds-labelprop-nmf-loops (2026-11-09): NMF's CD sweep runs as
        the executor's bounded loop, so the violation is the loop's criterion
        operand on the device; `cd_rows`, which read it home on every half
        sweep, is gone."""
        # TOMBSTONE: DKit.cd_rows (REFACTORED onto the bounded device loop) deleted 2026-11-09 by lane/n4-mds-labelprop-nmf-loops; code recoverable at f59d913b0b.
        # Restore: git apply -3 experiments/removed/N4_MDS_LABELPROP_NMF_HOST_LOOPS.patch; record in docs/TOMBSTONES.md.
        var n = W.r
        var kc = W.c
        if n * kc == 0:
            return self.zeros(1, 1)
        if perm.n() < kc:
            raise Error("x_decomp: cd_rows needs a coordinate order of W's columns")
        var viol = DMat(n, 1)
        self.ctx.enqueue_function[cd_rows_kernel](
            W.p(), HHt.p(), XHt.p(), perm.p().unsafe_bitcast[Int32](), viol.p(), Int32(n), Int32(kc),
            grid_dim=_blocks(n), block_dim=TPB,
        )
        return self.total(viol)

    def put_gated(self, gate: I32Ptr, dst: DMat, src: DMat) raises:
        """src's words into dst (same shape) while the bounded device loop
        whose register block is `gate` runs (word 0, the done word, is 0);
        nothing once it has stopped. The carried state of a loop body is
        written only through this, so iterations enqueued past the stop leave
        it as the stopping iteration left it."""
        if dst.r != src.r or dst.c != src.c:
            raise Error("x_decomp: put_gated needs equal shapes")
        var n = src.n()
        if n > 0:
            self.ctx.enqueue_function[put_gated_kernel](
                gate, dst.p(), src.p(), Int32(n), grid_dim=_blocks(n), block_dim=TPB
            )

    def mm(self, A: DMat, B: DMat, ta: Bool, tb: Bool) raises -> DMat:
        var m = A.c if ta else A.r
        var k = A.r if ta else A.c
        var k2 = B.c if tb else B.r
        var n = B.r if tb else B.c
        if k != k2:
            raise Error("x_decomp: gemm inner dimensions differ")
        if m * n > 2147483647 or m * k > 2147483647 or k * n > 2147483647:
            raise Error("x_decomp: gemm exceeds the Int32 index bound")
        var out = DMat(m, n)
        if m * n == 0:
            return out^
        var ns = gemm_scratch(m, k, n)
        var sid = pool_alloc(max(ns, 1))
        launch_gemm(self.ctx, A.p(), B.p(), out.p(), _ptr(sid, max(ns, 1)), m, k, n, ta, tb)
        pool_free(sid)
        return out^

    def mm_ordered(self, A: DMat, B: DMat, ta: Bool, tb: Bool) raises -> DMat:
        var m = A.c if ta else A.r
        var k = A.r if ta else A.c
        var k2 = B.c if tb else B.r
        var n = B.r if tb else B.c
        if k != k2:
            raise Error("x_decomp: gemm inner dimensions differ")
        if m * n > 2147483647 or m * k > 2147483647 or k * n > 2147483647:
            raise Error("x_decomp: gemm exceeds the Int32 index bound")
        var out = DMat(m, n)
        if m * n == 0:
            return out^
        var ns = gemm_scratch(m, k, n)
        var sid = pool_alloc(max(ns, 1))
        launch_gemm_ordered(self.ctx, A.p(), B.p(), out.p(), _ptr(sid, max(ns, 1)), m, k, n, ta, tb)
        pool_free(sid)
        return out^

    def colsum(self, A: DMat) raises -> DMat:
        var out = DMat(1, A.c)
        var ns = colsum_scratch(A.r, A.c)
        var sid = pool_alloc(max(ns, 1))
        launch_colsum(self.ctx, A.p(), out.p(), _ptr(sid, max(ns, 1)), A.r, A.c)
        pool_free(sid)
        return out^

    def rowsum(self, A: DMat) raises -> DMat:
        var out = DMat(A.r, 1)
        var ns = rowsum_scratch(A.r, A.c)
        var sid = pool_alloc(max(ns, 1))
        launch_rowsum(self.ctx, A.p(), out.p(), _ptr(sid, max(ns, 1)), A.r, A.c)
        pool_free(sid)
        return out^

    def total(self, A: DMat) raises -> DMat:
        """`_Kit.total`: colsum(rowsum(A))."""
        return self.colsum(self.rowsum(A))

    def colmean(self, A: DMat) raises -> DMat:
        return self.ew1(OP_SCALE, self.colsum(A), 1.0 / Float64(A.r))

    def rand(self, r: Int, c: Int, seed: Int, stream: Int, kind: Int) raises -> DMat:
        var out = DMat(r, c)
        var cnt = r * c
        if cnt == 0:
            return out^
        self.ctx.enqueue_function[rand_kernel](
            out.p(), Int32(cnt), UInt32(seed & 0xFFFFFFFF), UInt32(stream & 0xFFFFFFFF), Int32(kind),
            grid_dim=_blocks(cnt), block_dim=TPB,
        )
        return out^

    def rand_gamma(self, r: Int, c: Int, seed: Int, stream: Int, shape: Float64) raises -> DMat:
        var out = DMat(r, c)
        var cnt = r * c
        if cnt == 0:
            return out^
        var a = Float32(shape)
        if not (a > Float32(0)):  # lane w530-t18: randstreams' gamma sampler takes every positive shape
            raise Error("x_decomp: the gamma sampler takes shape > 0")
        self.ctx.enqueue_function[gamma_kernel](
            out.p(), Int32(cnt), UInt32(seed & 0xFFFFFFFF), UInt32(stream & 0xFFFFFFFF), a,
            grid_dim=_blocks(cnt), block_dim=TPB,
        )
        return out^

    def lda_rows(self, X: DMat, EW: DMat, Dt: DMat, Et: DMat, prior: Float64, max_iter: Int, tol: Float64) raises:
        """`Kit.lda_rows`: Dt and Et (n x k) updated in place on the device."""
        var n = X.r
        var k = EW.r
        var v = X.c
        if n * (v + k) > 2147483647:
            raise Error("x_decomp: lda_rows exceeds the Int32 index bound")
        if n == 0:
            return
        var sid = pool_alloc(n * (v + k))
        var iid = pool_alloc(n)
        # lane fix-lda-text-time (2026-11-08): DevExec's own launch sequence,
        # one block per document (`lda_block_kernel`, same bits as
        # `lda_doc_row`), not `lda_rows_kernel` (ONE THREAD per document,
        # scanning all v words for every topic on every inner iteration).
        # The batch fit's E-step (`e_step_dev`) and the online pass reach this
        # call; on the measurement smoke's text set (2000 x 4096, 16 topics,
        # max_iter 20) the per-thread kernel ran past the 300 s step limit on
        # gfx942 while transform, already on the block kernel, was quick.
        launch_lda_rows(
            self.ctx, X.p(), EW.p(), Dt.p(), Et.p(), _ptr(sid, n * (v + k)), _ptr(iid, n), n, k, v,
            Float32(prior), max_iter, Float32(tol),
        )
        pool_free(sid)
        pool_free(iid)

    # TOMBSTONE: `DKit.eigh`'s host words (`_Eig.wh`, w and V home through `DevExec._eigh_on`, uploaded again) deleted
    # 2026-11-09 by lane n9-decomp-eigh-families; code recoverable at f59d913b0b.
    # Restore: git apply experiments/removed/N9_RESIDENT_EIGH.patch
    def eigh(mut self, A: DMat) raises -> _Eig:
        """`Kit.eigh` on the device: `DevExec.eigh_into` (`DevExec.eigh`'s
        route and words) on a device copy of A, w and V left resident. The
        route reads its refusal word and convergence tests on the host and
        raises on an unconverged solve.

        Lane n9-decomp-eigh-families (2026-11-09): this ran `DevExec._eigh_on`
        into host Mats and uploaded both again; FastICA, FactorAnalysis, the
        rotation and MinCovDet's pinvh read them on the device now.
        Lane perf-decomp-eigh (2026-11-13): n9's read-free op (`eigh_enq`,
        `eigh_op_sym`) ran the Jacobi in ONE block for 33 <= n < TD_MIN_N and
        for every refused tridiagonal solve (MinCovDet's singular covariances
        on istella, 220 wide): min-cov-det/istella fit NVIDIA 303881 ->
        2707673 ms (8.91x vs 0.8.66), AMD smoke timeout. `eigh_into` is the
        0.8.66 route (multi-block rounds) with the outputs kept resident."""
        var n = A.r
        var wd = DMat(1, n)
        var vd = DMat(n, n)
        if n == 0:
            return _Eig(wd^, vd^)
        var da = self.ctx.enqueue_create_buffer[DType.float32](n * n)
        self.ctx.enqueue_copy(dst_buf=da, src_buf=self._sub(A))
        var dw = self._sub(wd)
        var dv = self._sub(vd)
        self.eig_tail = DevExec.eigh_into(self.ctx, da, dw, dv, n)
        _ = da^  # only launches the solve's own waits drained read it
        _ = dw^
        _ = dv^
        return _Eig(wd^, vd^)

    def eigh_deferred(mut self, A: DMat) raises -> _Eig:
        """`eigh` with the narrow solve's status read at the kit's NEXT
        `sync` instead of a drain of its own (lane mcd-per-step-cost,
        2026-11-14). Up to XD_EIGH_ONE_BLOCK_N this is `eigh_into`'s own
        route (`DevExec._eigh_batch_on`: the one-block batched Jacobi with a
        batch of one) minus its wait, the same launches and words; an
        unconverged solve raises at that sync, before any host decision
        reads a value computed from it. Above it it is `eigh`. Only for callers whose every
        result is followed by a kit `sync` (MinCovDet's C-step: its log
        determinant, and `fast_mcd_dev`'s own at the end of the fit)."""
        var n = A.r
        # TOMBSTONE: MOJOLEARN_IDN_EIGH_BLOCK_ON (its use here: the quarantined block-eigh build took `eigh` at every n) deleted 2026-11-15 by lane/expdel2-17-decomposition (owner another lane); code recoverable at 46b2b32aff.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_EIGH_BLOCK_ON.expdel2-17-decomposition.patch.
        # TOMBSTONE: MOJOLEARN_IDN_EIGH_BLOCK_OFF (its use here: the same IDN_EIGH_BLOCK test; the alias is False without _ON) deleted 2026-11-15 by lane/expdel2-17-decomposition (owner another lane); code recoverable at 46b2b32aff.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_EIGH_BLOCK_OFF.expdel2-17-decomposition.patch.
        if n >= 1 and n <= XD_EIGH_ONE_BLOCK_N:
            var wd = DMat(1, n)
            var vd = DMat(n, n)
            var da = self.ctx.enqueue_create_buffer[DType.float32](n * n)
            self.ctx.enqueue_copy(dst_buf=da, src_buf=self._sub(A))
            var dw = self._sub(wd)
            var dv = self._sub(vd)
            # KNOWN, LEFT AS IT IS (lane w697f), here and below: a C-step makes its row-sized buffers (n rows by d)
            # before its sync, and the solve's scratch held beside them raises its peak; so the scratch is released
            # with the solve queued (the status word stays)
            var solve = DevExec._eigh_batch_enq(self.ctx, da, 1, n, dw, dv)
            self.eig_status.append(solve.status)
            _ = solve^
            _ = da^
            _ = dw^
            _ = dv^
            return _Eig(wd^, vd^)
        var eig = self.eigh(A)
        self.eig_tail = None
        return eig^

    def rev_vec(self, A: DMat) raises -> DMat:
        """A 1 x n (or n x 1) vector's words reversed, on the device."""
        var out = DMat(A.r, A.c)
        if A.n() > 0:
            self.ctx.enqueue_function[dk_rev_vec_kernel](
                A.p(), out.p(), Int32(A.n()), grid_dim=_blocks(A.n()), block_dim=TPB
            )
        return out^

    def rev_cols_t(self, A: DMat) raises -> DMat:
        """`mat_t(rev_cols(A))` of a square A on the device: row i is column
        n - 1 - i (an ascending eigenvector matrix as descending rows)."""
        var n = A.r
        var out = DMat(n, n)
        if n > 0:
            self.ctx.enqueue_function[dk_rev_cols_t_kernel](
                A.p(), out.p(), Int32(n), grid_dim=_blocks(n * n), block_dim=TPB
            )
        return out^

    def eig_floor(self, w: DMat, eps: Float64, fmin: Float64) raises -> DMat:
        """FastICA's `max(w, max(w[-1] eps, fmin))` on the device."""
        var out = DMat(w.r, w.c)
        if w.n() > 0:
            self.ctx.enqueue_function[dk_eig_floor_kernel](
                w.p(), out.p(), Int32(w.n()), Float32(eps), Float32(fmin),
                grid_dim=_blocks(w.n()), block_dim=TPB,
            )
        return out^

    def lu_logdet(mut self, A: DMat) raises -> Float64:
        """`_fast_logdet` over `_slogdet`: getrf on a copy (DevExec.lu's
        launches), the logs of |diag| summed as `total`, then ONE sync for
        the diagonal, the pivots and the sum the sign rule reads."""
        var n = A.r
        var lu = self.copy(A)
        var pid = pool_alloc(max(n, 1))
        var iid = pool_alloc(1)
        var sid = pool_alloc(LU_SCAL_LEN)
        var aid = pool_alloc(max(n, 1))
        launch_lu(
            self.ctx, lu.p(), _ptr(pid, max(n, 1)).unsafe_bitcast[Int32](), _ptr(iid, 1), _ptr(sid, LU_SCAL_LEN),
            _ptr(aid, max(n, 1)), n,
        )
        var diag = DMat(1, n)
        if n > 0:
            self.ctx.enqueue_function[diag_kernel](lu.p(), diag.p(), Int32(n), grid_dim=_blocks(n), block_dim=TPB)
        var t = self.total(self.ew1(OP_LOGS, self.ew1(OP_ABS, diag, 0.0), _FLT_MIN))
        var th = self.get(t)
        # the sign rule on the device (lane cpu3-core): two words come home
        var sg = DMat(1, 2)
        var sgv = _pool_buf_view(sg.id, 2)
        enqueue_fill(self.ctx, sgv, Float32(0))
        if n > 0:
            self.ctx.enqueue_function[logdet_sign_kernel](
                diag.p(), _ptr(pid, max(n, 1)).unsafe_bitcast[Int32](), Int32(n),
                sg.p().unsafe_bitcast[Int32](), grid_dim=_blocks(n), block_dim=TPB,
            )
        var sh = List[Int32](length=2, fill=Int32(0))
        self.ctx.enqueue_copy(
            dst_ptr=F32Ptr(unsafe_from_address=Int(sh.unsafe_ptr())),
            src_buf=_pool_buf_view(sg.id, 2),
        )
        self.sync()
        pool_free(pid)
        pool_free(iid)
        pool_free(sid)
        pool_free(aid)
        _ = lu^
        _ = sgv^
        _ = sg^
        if sh[0] != Int32(0):
            return _neg_inf()                 # sign 0 -> -inf
        if Int(sh[1]) % 2 != 0:
            return _neg_inf()
        return Float64(th.d[0])


    def lu_logdet_enq(mut self, A: DMat, tot: DMat, sgn: DMat) raises:
        """`lu_logdet`'s launches with nothing read (MCD_LOCKSTEP): the
        summed logs of |diag| go to `tot` (1 x 1) and the sign rule's two
        words to `sgn` (1 x 2, zeroed by the caller), both row views of the
        caller's arenas, which it downloads for every candidate at ONE
        sync and reads through `_ls_det`. The same launches on the same
        operands as `lu_logdet`, so the same words. The LU scratch returns
        to the pool as soon as its launches are enqueued (as every DMat
        temporary of the kit does): a later user's launches are ordered
        after these on the kit's one stream."""
        var n = A.r
        var lu = self.copy(A)
        var pid = pool_alloc(max(n, 1))
        var iid = pool_alloc(1)
        var sid = pool_alloc(LU_SCAL_LEN)
        var aid = pool_alloc(max(n, 1))
        launch_lu(
            self.ctx, lu.p(), _ptr(pid, max(n, 1)).unsafe_bitcast[Int32](), _ptr(iid, 1), _ptr(sid, LU_SCAL_LEN),
            _ptr(aid, max(n, 1)), n,
        )
        var diag = DMat(1, n)
        if n > 0:
            self.ctx.enqueue_function[diag_kernel](lu.p(), diag.p(), Int32(n), grid_dim=_blocks(n), block_dim=TPB)
        var t = self.total(self.ew1(OP_LOGS, self.ew1(OP_ABS, diag, 0.0), _FLT_MIN))
        self.put(tot, t)
        if n > 0:
            self.ctx.enqueue_function[logdet_sign_kernel](
                diag.p(), _ptr(pid, max(n, 1)).unsafe_bitcast[Int32](), Int32(n),
                sgn.p().unsafe_bitcast[Int32](), grid_dim=_blocks(n), block_dim=TPB,
            )
        pool_free(pid)
        pool_free(iid)
        pool_free(sid)
        pool_free(aid)
        _ = t^
        _ = diag^
        _ = lu^


def _ls_det(total: Float32, s0: Float32, s1: Float32) -> Float64:
    """`lu_logdet`'s host rule on one candidate's downloaded words
    (MCD_LOCKSTEP): `s0` / `s1` are the sign kernel's two int32 words as they
    sit in the float arena (read by their bits); a zero pivot or an odd count
    of negative pivots and swaps is -inf, otherwise the summed logs."""
    if bitcast[DType.int32](s0) != Int32(0):
        return _neg_inf()
    if Int(bitcast[DType.int32](s1)) % 2 != 0:
        return _neg_inf()
    return Float64(total)


def _ls_view(A: DMat, B: DMat, which: Int, row0: Int, rows: Int) -> DMat:
    """Rows of arena A (`which` 0) or B (MCD_LOCKSTEP: a candidate's current
    and previous state sit in two arenas and swap by this index)."""
    if which == 0:
        return DMat(rows_of=A, row0=row0, rows=rows)
    return DMat(rows_of=B, row0=row0, rows=rows)


def _ls_applies(d: Int) -> Bool:
    """Whether a `select_*` call of d columns takes the lockstep
    (MCD_LOCKSTEP, whose builds alone ask): every width (lane
    sp-mcd-wide: `DMcd._ls_eigh` runs `eigh_into`'s route at any d)."""
    return d >= 1


# ---- MinCovDet's fast_mcd on the resident kit (x_decomp/mcd.mojo's search)
struct DMcd:
    var k: DKit
    var seed: Int
    var draws: Int
    # the log determinants evaluated (one a C-step: the value the loop
    # branches on; checks/mcd_step_cost_check.mojo)
    var csteps: Int
    # the C-step searches whose log determinant went up (`Mcd.rose`)
    var rose: Int

    def __init__(out self, seed: Int) raises:
        self.k = DKit()
        self.seed = seed
        self.draws = 0
        self.csteps = 0
        self.rose = 0

    def emp_cov(self, Xs: DMat) raises -> DMat:
        var Xc = self.k.ew2(OP_SUB, Xs, self.k.colmean(Xs))
        return self.k.ew1(OP_SCALE, self.k.mm(Xc, Xc, True, False), 1.0 / Float64(Xs.r))

    def emp_cov_at(self, Xs: DMat, loc: DMat) raises -> DMat:
        # TOMBSTONE: MOJOLEARN_CLASSICAL_C23_MCD (its use here: the centered-Gram covariance arm) deleted 2026-11-15 by lane/expdel2-17-decomposition (owner lane/expdel2-06-base); code recoverable at 7b5151da9b.
        # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C23_MCD.expdel2-17-decomposition.patch.
        # TOMBSTONE: MOJOLEARN_C57_CANDIDATE_STATE (its use here: the covariance centred at the candidate's mean) deleted 2026-11-15 by lane/expdel2-17-decomposition (owner lane/expdel2-07-base); code recoverable at 3b6b933bcc.
        # Restore: git apply experiments/removed/MOJOLEARN_C57_CANDIDATE_STATE.expdel2-17-decomposition.patch.
        return self.emp_cov(Xs)

    def mahal(self, X: DMat, loc: DMat, P: DMat) raises -> DMat:
        var Xc = self.k.ew2(OP_SUB, X, loc)
        return self.k.rowsum(self.k.ew2(OP_MUL, self.k.mm(Xc, P, False, False), Xc))

    def pinvh(mut self, A: DMat) raises -> DMat:
        """`_pinvh`: V diag(1/w) V^T over |w| > max|w| * n * float32 eps,
        the cut taken on the device from the ascending w's two ends
        (`pinv_mask_dev_kernel`; lane n9-decomp-eigh-families: was w home
        and a sync)."""
        var n = A.r
        # the narrow solve's status rides the C-step's next sync (lane
        # mcd-per-step-cost: was a drain of its own a pinvh)
        var e = self.k.eigh_deferred(A)
        var keep = self.k.ew1(OP_RECIP, e.wd, 0.0)
        var inv = DMat(1, n)
        if n > 0:
            self.k.ctx.enqueue_function[pinv_mask_dev_kernel](
                keep.p(), e.wd.p(), inv.p(), Int32(n), Float32(_F32_EPS), grid_dim=_blocks(n), block_dim=TPB
            )
        return self.k.mm(self.k.ew2(OP_MUL, e.vd, inv), e.vd, False, True)

    # (kept from the deleted DMcd.chol:)
    # TOMBSTONE: MOJOLEARN_IDN_CHOL_OPS_FIT (decided B arm, the executor Cholesky ops; L40S ba08dac006 14 cells B 0.91-1.10x, same speed) deleted 2026-11-17 by lane/fb12-loser-arms; code recoverable at 2203db7094.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_CHOL_OPS_FIT.fb12-loser-arms.patch; record in docs/TOMBSTONES.md.
    # TOMBSTONE: MOJOLEARN_IDN_MCD_CHOL (LOSER on quality, ab1 2026-11-18) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    def finish(mut self, X: DMat, mut e: DEst) raises:
        """A C-step's final distances, owed since `c_step` (lane
        mcd-per-step-cost, 2026-11-14): `dist = mahal(X - location,
        precision)` with the precision the loop last used, or pinvh(cov)
        when the first log determinant was -inf and the loop never ran
        (the precision sklearn's `_c_step` takes there). The same calls on
        the same operands as before, run only for the candidate whose
        distances are read: `select_candidates` hands every other one on
        as (location, covariance, det), so their final distances (and, at
        a -inf start, their pinvh: every istella candidate, a 220-wide
        eigh each) had no reader."""
        if not e.owed:
            return
        if e.P.r == 0:
            var P = self.pinvh(e.cov)
            e.dist = self.mahal(X, e.loc, P)
        else:
            e.dist = self.mahal(X, e.loc, e.P)
        e.P = DMat(0, 0)
        e.owed = False

    def c_step(
        mut self, X: DMat, h: Int, n_iter: Int, has_init: Bool, loc0: DMat, cov0: DMat
    ) raises -> DEst:
        """x_decomp/mcd.mojo's `c_step` with every selection, gather and
        distance resident (lane cpu3-core): the host reads only the log
        determinants the loop branches on (and the NaN refusal words). The
        final distances are owed to `finish` (lane mcd-per-step-cost)."""
        # TOMBSTONE: MOJOLEARN_IDN_MCD_CHOL (LOSER on quality, ab1 2026-11-18) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
        if has_init:
            var P0 = self.pinvh(cov0)
            return self.c_step_from(X, h, n_iter, True, loc0, P0)
        # no initial estimate: `c_step_from` reads neither operand
        return self.c_step_from(X, h, n_iter, False, loc0, cov0)

    def c_step_from(
        mut self, X: DMat, h: Int, n_iter: Int, has_init: Bool, loc0: DMat, P0: DMat
    ) raises -> DEst:
        """`c_step` from the initial estimate's precision P0 = pinvh(cov0)
        (read only when `has_init`): `c_step`'s statements after that solve,
        in its order. Split out (lane sp-mcd-wide, 2026-11-20) so that
        `select_init_best` can take every candidate's first solve in one
        batch (`_ls_eigh`) and run the rest of each C-step as before."""
        var iters = n_iter
        var dist = DMat(0, 1)
        var sel: DMat
        if not has_init:
            # `sorted(self._perm(n)[:h])`: the next Philox stream's draws
            self.draws += 1
            var r = self.k.rand(1, X.r, self.seed, 1000 + self.draws, 0)
            sel = self.k.smallest_dev(r, h)
        else:
            var d0 = self.mahal(X, loc0, P0)
            sel = self.k.smallest_dev(d0, h)
            dist = d0^
        var Xs = self.k.gather_dev(X, sel)
        var loc = self.k.colmean(Xs)
        var cov = self.emp_cov_at(Xs, loc)
        var det = self.k.lu_logdet(cov)
        self.csteps += 1
        # P empty with has_p: a -inf start, pinvh(cov) owed to `finish`
        # (was computed here on every such C-step and read only by the
        # final distances; lane mcd-per-step-cost)
        var P = DMat(0, 0)
        var has_p = False
        if det == _neg_inf():
            has_p = True
        var prev_det = _pos_inf()
        var have_prev = False
        var prev_loc = DMat(0, 0)
        var prev_cov = DMat(0, 0)
        var prev_sel = DMat(0, 1)
        while det < prev_det and iters > 0 and det != _neg_inf():
            P = self.pinvh(cov)
            has_p = True
            var dd = self.mahal(X, loc, P)
            prev_loc = loc^
            prev_cov = cov^
            prev_sel = sel^
            have_prev = True
            prev_det = det
            sel = self.k.smallest_dev(dd, h)
            dist = dd^
            Xs = self.k.gather_dev(X, sel)
            loc = self.k.colmean(Xs)
            cov = self.emp_cov_at(Xs, loc)
            det = self.k.lu_logdet(cov)
            self.csteps += 1
            iters -= 1
        if not has_p:
            # Python's final `_mahal(k, X, loc, None)` fails here (a +inf or
            # NaN log det at the first step); so does this.
            raise Error("x_decomp MinCovDet: the first C-step's log determinant is not finite")
        # sklearn's checks in its order, the last one that fires wins
        var use_prev = have_prev and det_rose(det, prev_det)
        if use_prev:
            self.rose += 1
        if iters == 0:
            use_prev = False
        if use_prev:
            return DEst(prev_loc^, prev_cov^, prev_det, prev_sel^, dist^, DMat(0, 0), False)
        return DEst(loc^, cov^, det, sel^, DMat(0, 1), P^, True)

    def _ls_pinv(self, W: DMat, V: DMat, a: Int, d: Int) raises -> DMat:
        """`pinvh` from problem `a` of a batched solve (MCD_LOCKSTEP): W is
        batch x d ascending eigenvalues, V batch * d x d eigenvectors in
        columns. `pinvh`'s launches on the same words."""
        var wd = DMat(rows_of=W, row0=a, rows=1)
        var vd = DMat(rows_of=V, row0=a * d, rows=d)
        var keep = self.k.ew1(OP_RECIP, wd, 0.0)
        var inv = DMat(1, d)
        self.k.ctx.enqueue_function[pinv_mask_dev_kernel](
            keep.p(), wd.p(), inv.p(), Int32(d), Float32(_F32_EPS), grid_dim=_blocks(d), block_dim=TPB
        )
        return self.k.mm(self.k.ew2(OP_MUL, vd, inv), vd, False, True)

    def _ls_batch(self, T: Int, d: Int) raises -> Int:
        """How many of T candidates of d columns take their C-steps together
        (MCD_LOCKSTEP), from the device's FREE memory now:

            batch = min(T, max(1, (free_bytes / 4 / 2) // (8 d d + 256 d + 16)))

        A candidate's own floats while its batch runs: two (location,
        covariance) arenas (2 d d + 2 d), the round's stacked copy and its
        eigenvectors (2 d d + d), and up to four d x d of solver work (the
        tridiagonal solve's work copy and vectors, the Jacobi's rotated copy
        and vectors) with the tridiagonal panels and vectors (about 256 d)
        and the status words: 8 d d + 256 d + 16. Half of the free memory
        is left for ONE C-step's row-sized temporaries (centred rows,
        products, the selection scratch): they return to the pool as soon
        as their launches are enqueued and the next candidate reuses them,
        so they do not grow with the batch. No width or row constant: a
        narrow input's batch is every candidate, a wide one's is what fits."""
        var mem = self.k.ctx.get_memory_info()
        var free_floats = Int(mem[0]) // 4
        var per = 8 * d * d + 256 * d + 16
        return max(1, min(T, (free_floats // 2) // per))

    def _ls_eigh(mut self, DA: DMat, m: Int, d: Int, W: DMat, V: DMat) raises:
        """`DKit.eigh_deferred`'s solve of the m stacked d x d problems in
        DA (consumed) into W (m x d, ascending) and V (m * d x d), every
        problem on the route and with the words the batch of one takes
        (MCD_LOCKSTEP):

        - up to XD_EIGH_ONE_BLOCK_N columns ONE enqueued launch of the
          one-block Jacobi, a block a problem (`DevExec._eigh_batch_enq`);
          its status word is read at the kit's next sync, where an
          unconverged solve raises;
        - above it `DevExec.eigh_into`'s route a problem (lane sp-mcd-wide,
          2026-11-20; was the serial candidate loop): where that route tries
          the tridiagonal solve first (`DevExec.eigh_td_tried`), every
          problem's solve is enqueued and their refusal words are read at
          ONE wait; an accepted problem's tail (sign flip, ascending order,
          unscale) is enqueued into its rows of W and V. The Jacobi then
          solves the refused problems, or every problem where the
          tridiagonal solve is not tried: as one batched launch, a block a
          problem, when `eigh_batch_one_block_pays`, otherwise one after
          another on the per-round multi-block route (`_eigh_jacobi_dev`).
          The batched kernel's cells, order and convergence rule are the
          multi-block solver's (x_decomp/rr_batch.mojo), so the words are
          the same whichever runs."""
        var jac = List[Int]()
        if DevExec.eigh_td_tried(d):
            # one scratch for the round's solves (they run in queue order; was one set of buffers a candidate)
            var scratch = EighTdScratch(self.k.ctx, d)
            var queued = td_solves_queued(self.k.ctx, m, d)
            var first = 0
            while first < m:  # driver-loop: over the runs of solves before one wait (one run, but for `td_solves_queued`'s bound)
                var count = min(queued, m - first)
                var zs = List[DeviceBuffer[DType.float32]]()
                var ts = List[DeviceBuffer[DType.float32]]()
                var fs = List[DeviceBuffer[DType.float32]]()
                var infos = List[DeviceBuffer[DType.float32]]()
                var info = List[Float32](length=4 * count, fill=Float32(0))
                for a in range(count):  # driver-loop: over the run's candidates (one tridiagonal solve each, enqueued)
                    var da = self.k._sub(DMat(rows_of=DA, row0=(first + a) * d, rows=d))
                    var dz = self.k.ctx.enqueue_create_buffer[DType.float32](d * d)
                    var dt = self.k.ctx.enqueue_create_buffer[DType.float32](2 * d)  # the values, then the order's positions
                    var di = self.k.ctx.enqueue_create_buffer[DType.float32](4)
                    var df = DevExec._eigh_td_start_dev(self.k.ctx, da, d, dz, dt, di, scratch)
                    self.k.ctx.enqueue_copy(
                        dst_ptr=F32Ptr(unsafe_from_address=Int(info.unsafe_ptr()) + 16 * a), src_buf=di
                    )
                    _ = da^
                    zs.append(dz^)
                    ts.append(dt^)
                    fs.append(df^)
                    infos.append(di^)
                self.k.sync()
                for a in range(count):  # driver-loop: over the run's candidates (one refusal word each)
                    if info[4 * a + 2] != Float32(0.0):
                        jac.append(first + a)
                        continue
                    var dz = zs[a]
                    var dt = ts[a]
                    var df = fs[a]
                    var dw = self.k._sub(DMat(rows_of=W, row0=first + a, rows=1))
                    var dv = self.k._sub(DMat(rows_of=V, row0=(first + a) * d, rows=d))
                    DevExec._eigh_td_finish_dev(self.k.ctx, dz, dt, df, dw, dv, d)
                    _ = dz^
                    _ = dt^
                    _ = df^
                    _ = dw^
                    _ = dv^
                # the host words outlive the wait (Mojo frees at the last NAMED use).
                # KNOWN, LEFT AS IT IS (lane w697f), here and at the Jacobi solves below: the solves' buffers are released
                # with their tails queued. Held to the round's sync they add m (d d + 3 d) floats beside the C-steps'
                # row-sized buffers; a wait here is one more drain a round
                _ = info^
                _ = infos^
                _ = zs^
                _ = ts^
                _ = fs^
                first += count
            _ = scratch^  # (every run waited for the solves that use it)
        else:
            for a in range(m):  # driver-loop: over the round's candidates (every one is the Jacobi's)
                jac.append(a)
        var r = len(jac)
        if r == 0:
            return
        if not eigh_batch_one_block_pays(r, d):
            for i in range(r):  # driver-loop: over the Jacobi's problems (too few for a block each to pay; one after another)
                var a = jac[i]
                var da = self.k.ctx.enqueue_create_buffer[DType.float32](d * d)
                self.k.ctx.enqueue_copy(dst_buf=da, src_buf=self.k._sub(DMat(rows_of=DA, row0=a * d, rows=d)))
                var dw = self.k._sub(DMat(rows_of=W, row0=a, rows=1))
                var dv = self.k._sub(DMat(rows_of=V, row0=a * d, rows=d))
                _ = DevExec._eigh_jacobi_dev(self.k.ctx, da, dw, dv, d)
                _ = da^  # only launches the solve's own waits drained read it
                _ = dw^
                _ = dv^
            return
        if r == m:
            # every problem: DA, W and V are the batch as they stand
            var da = self.k._sub(DA)
            var dw = self.k._sub(W)
            var dv = self.k._sub(V)
            var solve = DevExec._eigh_batch_enq(self.k.ctx, da, m, d, dw, dv)
            self.k.eig_status.append(solve.status)
            _ = solve^
            _ = da^
            _ = dw^
            _ = dv^
            return
        # the refused problems packed side by side, solved as one batch, their rows copied back
        var JA = DMat(r * d, d)
        var JW = DMat(r, d)
        var JV = DMat(r * d, d)
        for i in range(r):  # driver-loop: over the Jacobi's problems (one device copy each)
            self.k.put(DMat(rows_of=JA, row0=i * d, rows=d), DMat(rows_of=DA, row0=jac[i] * d, rows=d))
        var ja = self.k._sub(JA)
        var jw = self.k._sub(JW)
        var jv = self.k._sub(JV)
        var jsolve = DevExec._eigh_batch_enq(self.k.ctx, ja, r, d, jw, jv)
        self.k.eig_status.append(jsolve.status)
        _ = jsolve^
        _ = ja^
        _ = jw^
        _ = jv^
        for i in range(r):  # driver-loop: over the Jacobi's problems (two device copies each)
            self.k.put(DMat(rows_of=W, row0=jac[i], rows=1), DMat(rows_of=JW, row0=i, rows=1))
            self.k.put(DMat(rows_of=V, row0=jac[i] * d, rows=d), DMat(rows_of=JV, row0=i * d, rows=d))
        _ = JA^
        _ = JW^
        _ = JV^

    def select_lockstep(
        mut self, X: DMat, h: Int, trials: Int, keep: Int, n_iter: Int, has_init: Bool, inits: DCands,
        mut output: DCands,
    ) raises:
        """`select_random` (has_init False) or `select_init` (True) with the
        candidates taking each C-step together (MCD_LOCKSTEP, x_decomp/mcd.mojo),
        in batches of `_ls_batch` candidates (every candidate at once when
        they fit the device's free memory), the `keep` best in
        `_order_by_det`'s order appended to `output`. Candidates are
        independent and a trial's draw is numbered in trial order, so the
        batch size changes no word; the order over all candidates is the
        order over each batch's `keep` best, by the same (det, index) key."""
        var B = self._ls_batch(trials, X.c)
        var no_idx = List[Int]()
        # one row set: every candidate's
        var sets = List[DMat]()
        sets.append(DMat(rows_of=X, row0=0, rows=X.r))
        var drawn: List[Int] = [self.draws]
        if not has_init:
            self.draws += trials
        if B >= trials:
            self._ls_chunk(sets, trials, h, 0, trials, keep, n_iter, has_init, inits, drawn, output, no_idx)
            return
        var chunks = (trials + B - 1) // B
        var kept = DCands(chunks * keep, X.c)
        var gidx = List[Int]()
        var t0 = 0
        while t0 < trials:  # driver-loop: over candidate batches (the free-memory bound)
            var cnt = min(B, trials - t0)
            self._ls_chunk(sets, cnt, h, t0, cnt, keep, n_iter, has_init, inits, drawn, kept, gidx)
            drawn[0] += cnt
            t0 += cnt
        var keys = List[UInt64](capacity=len(gidx))
        for i in range(len(gidx)):  # small-loop(gidx: kept candidates of every batch): one log determinant each
            keys.append(_key(Float32(kept.det[i]), gidx[i]))
        sort(keys)
        for a in range(min(keep, len(keys))):  # small-loop(keep: kept candidates): two device copies a kept candidate
            var gj = Int(keys[a] & UInt64(0xFFFFFFFF))
            var pos = 0
            for i in range(len(gidx)):  # small-loop(gidx: as above): the slot of candidate gj
                if gidx[i] == gj:
                    pos = i
            output.push(self.k, kept.loc(pos), kept.cov(pos), kept.det[pos])
        _ = kept^

    def _ls_chunk(
        mut self, sets: List[DMat], per: Int, h: Int, t0: Int, trials: Int, keep: Int, n_iter: Int, has_init: Bool,
        inits: DCands, drawn: List[Int], mut output: DCands, mut gidx: List[Int],
    ) raises:
        """One batch of `select_lockstep` or `select_sets`: candidates t0 ..
        t0 + trials - 1 (`inits` rows when has_init), `per` of them on each
        of `sets`' equal row sets in turn; each set's `keep` best appended to
        `output` and their candidate numbers to `gidx`. `drawn[g]`: the draws
        made before set g's first random start; sets that start at the same
        draw take the same rows, so those are drawn once for all of them.
        `c_step`'s statements for every candidate, in its order, on the same
        operands; only the order of launches across candidates and the waits
        change (one wait a round for every candidate's log determinant, the
        round's eigen solves together: `_ls_eigh`). A candidate's current and previous
        (location, covariance) sit in two arenas and swap by index; nothing
        else of a candidate outlives its step (the callers read only the
        kept candidates' location, covariance and log determinant)."""
        var d = sets[0].c
        var T = trials
        var same_draws = len(sets) > 1
        for g in range(1, len(sets)):  # driver-loop: over the row sets (where each one's draws begin)
            if drawn[g] != drawn[0]:
                same_draws = False
        var cap = max(T, 1)
        var LA = DMat(cap, d)
        var CA = DMat(cap * d, d)
        var LB = DMat(cap, d)
        var CB = DMat(cap * d, d)
        var TOT = DMat(cap, 1)
        var SGN = DMat(cap, 2)
        var det = List[Float64](length=T, fill=0.0)
        var prev_det = List[Float64](length=T, fill=_pos_inf())
        var have_prev = List[Bool](length=T, fill=False)
        var has_p = List[Bool](length=T, fill=False)
        var iters = List[Int](length=T, fill=n_iter)
        var cur = List[Int](length=T, fill=0)
        # ---- every candidate's first support, covariance and log determinant
        var sv0 = _pool_buf_view(SGN.id, 2 * cap)
        enqueue_fill(self.k.ctx, sv0, Float32(0))
        _ = sv0^
        var W0 = DMat(cap, d)
        var V0 = DMat(cap * d, d)
        var D0 = DMat(cap * d, d)
        if has_init and T > 0:
            for t in range(T):  # driver-loop: over the C-step candidates (one device copy each)
                self.k.put(DMat(rows_of=D0, row0=t * d, rows=d), inits.cov(t0 + t))
            self._ls_eigh(D0, T, d, W0, V0)
        var starts = List[DMat]()  # the random starts' rows, kept while a later set may take them
        for t in range(T):  # driver-loop: over the C-step candidates (each one's first step, enqueued)
            var g = t // per
            if has_init:
                var P0 = self._ls_pinv(W0, V0, t, d)
                var d0 = self.mahal(sets[g], inits.loc(t0 + t), P0)
                starts.clear()
                starts.append(self.k.smallest_dev(d0, h))
            elif g == 0 or not same_draws:
                # `sorted(self._perm(n)[:h])`: this start's Philox stream's draws
                if not same_draws:
                    starts.clear()
                var r = self.k.rand(1, sets[g].r, self.seed, 1000 + drawn[g] + (t - g * per) + 1, 0)
                starts.append(self.k.smallest_dev(r, h))
            var at = t - g * per if same_draws and not has_init else 0
            var Xs = self.k.gather_dev(sets[g], starts[at])
            var loc = self.k.colmean(Xs)
            var cov = self.emp_cov_at(Xs, loc)
            self.k.put(DMat(rows_of=LA, row0=t, rows=1), loc)
            self.k.put(DMat(rows_of=CA, row0=t * d, rows=d), cov)
            self.k.lu_logdet_enq(cov, DMat(rows_of=TOT, row0=t, rows=1), DMat(rows_of=SGN, row0=t, rows=1))
            self.csteps += 1
        var th0 = self.k.get(TOT)
        var sh0 = self.k.get(SGN)
        self.k.sync()
        for t in range(T):  # driver-loop: over the C-step candidates (one log determinant each)
            det[t] = _ls_det(th0.d[t], sh0.d[2 * t], sh0.d[2 * t + 1])
            # P empty with has_p: a -inf start, pinvh(cov) owed to the reader
            if det[t] == _neg_inf():
                has_p[t] = True
        _ = th0^
        _ = sh0^
        _ = D0^
        _ = W0^
        _ = V0^
        # ---- the rounds: `c_step`'s loop, every running candidate one iteration a round
        while True:  # driver-loop: over C-step rounds (at most n_iter)
            var active = List[Int]()
            for t in range(T):  # driver-loop: over the C-step candidates (the loop test)
                if det[t] < prev_det[t] and iters[t] > 0 and det[t] != _neg_inf():
                    active.append(t)
            var m = len(active)
            if m == 0:
                break
            var DA = DMat(m * d, d)
            var W = DMat(m, d)
            var V = DMat(m * d, d)
            for a in range(m):  # driver-loop: over the running candidates (one device copy each)
                var t = active[a]
                self.k.put(DMat(rows_of=DA, row0=a * d, rows=d), _ls_view(CA, CB, cur[t], t * d, d))
            self._ls_eigh(DA, m, d, W, V)
            var sv = _pool_buf_view(SGN.id, 2 * cap)
            enqueue_fill(self.k.ctx, sv, Float32(0))
            _ = sv^
            for a in range(m):  # driver-loop: over the running candidates (each one's C-step, enqueued)
                var t = active[a]
                var P = self._ls_pinv(W, V, a, d)
                has_p[t] = True
                var dd = self.mahal(sets[t // per], _ls_view(LA, LB, cur[t], t, 1), P)
                var sel = self.k.smallest_dev(dd, h)
                var Xs = self.k.gather_dev(sets[t // per], sel)
                var loc = self.k.colmean(Xs)
                var cov = self.emp_cov_at(Xs, loc)
                # the new state into the other arena; the one it leaves is `prev`
                var nxt = 1 - cur[t]
                self.k.put(_ls_view(LA, LB, nxt, t, 1), loc)
                self.k.put(_ls_view(CA, CB, nxt, t * d, d), cov)
                self.k.lu_logdet_enq(cov, DMat(rows_of=TOT, row0=t, rows=1), DMat(rows_of=SGN, row0=t, rows=1))
                self.csteps += 1
                cur[t] = nxt
                have_prev[t] = True
                prev_det[t] = det[t]
                iters[t] -= 1
            var th = self.k.get(TOT)
            var sh = self.k.get(SGN)
            self.k.sync()
            for a in range(m):  # driver-loop: over the running candidates (one log determinant each)
                var t = active[a]
                det[t] = _ls_det(th.d[t], sh.d[2 * t], sh.d[2 * t + 1])
            _ = th^
            _ = sh^
            _ = DA^
            _ = W^
            _ = V^
        # ---- `c_step`'s ending for every candidate, then `_order_by_det`'s order
        var dets = List[Float64](capacity=T)
        var side = List[Int](capacity=T)
        for t in range(T):  # driver-loop: over the C-step candidates (the ending rule)
            if not has_p[t]:
                # Python's final `_mahal(k, X, loc, None)` fails here (a +inf or
                # NaN log det at the first step); so does this.
                raise Error("x_decomp MinCovDet: the first C-step's log determinant is not finite")
            # sklearn's checks in its order, the last one that fires wins
            var use_prev = have_prev[t] and det_rose(det[t], prev_det[t])
            if use_prev:
                self.rose += 1
            if iters[t] == 0:
                use_prev = False
            if use_prev:
                dets.append(prev_det[t])
                side.append(1 - cur[t])
            else:
                dets.append(det[t])
                side.append(cur[t])
        for g in range(len(sets)):  # driver-loop: over the row sets (each keeps its own best)
            var own = List[Float64](capacity=per)
            for t in range(g * per, (g + 1) * per):  # driver-loop: over the set's candidates
                own.append(dets[t])
            var top = _top_of(own, keep)
            for a in range(len(top)):  # small-loop(top: kept candidates): two device copies a kept candidate
                var j = g * per + top[a]
                output.push(self.k, _ls_view(LA, LB, side[j], j, 1), _ls_view(CA, CB, side[j], j * d, d), dets[j])
                gidx.append(t0 + j)
        _ = starts^
        # the arenas outlive every view of them (Mojo frees a value at its last NAMED use)
        _ = LA^
        _ = CA^
        _ = LB^
        _ = CB^
        _ = TOT^
        _ = SGN^

    def select_sets(
        mut self, sets: List[DMat], per: Int, h: Int, keep: Int, n_iter: Int, has_init: Bool, inits: DCands,
        drawn: List[Int], mut output: DCands,
    ) raises:
        """`select_random` (`per` starts a set) or `select_init` (`per` of
        `inits`' rows a set) on every one of `sets`, equal row sets that know
        nothing of each other, each set's `keep` best appended to `output` in
        the sets' order: the words of one call a set. Where the candidates
        take their C-steps together (`_ls_applies`), so do the candidates of
        as many sets as the free memory holds (`_ls_batch`): one eigen solve
        and one wait a round for them all; elsewhere one set after another.
        `drawn` as `_ls_chunk`'s."""
        var count = len(sets)
        var at_once = 1
        comptime if MCD_LOCKSTEP:
            if _ls_applies(sets[0].c):
                at_once = self._ls_batch(count * per, sets[0].c) // per
        var s = 0
        while s < count:  # driver-loop: over batches of row sets (the free-memory bound)
            comptime if MCD_LOCKSTEP:
                var m = min(at_once, count - s)
                if m > 1:
                    var part = List[DMat](capacity=m)
                    var begun = List[Int](capacity=m)
                    for g in range(s, s + m):  # driver-loop: over the batch's row sets (views)
                        part.append(DMat(rows_of=sets[g], row0=0, rows=sets[g].r))
                        begun.append(drawn[g])
                    var no_idx = List[Int]()
                    self._ls_chunk(part, per, h, s * per, m * per, keep, n_iter, has_init, inits, begun, output, no_idx)
                    s += m
                    continue
            if has_init:
                self.select_init(sets[s], h, DCands(view_of=inits, first=s * per, count=per), keep, n_iter, output)
            else:
                self.draws = drawn[s]
                self.select_random(sets[s], h, per, keep, n_iter, output)
            s += 1

    def select_random(
        mut self, X: DMat, h: Int, trials: Int, keep: Int, n_iter: Int, mut output: DCands
    ) raises:
        """`select_candidates` from random subsets: every trial's location
        and covariance packed into one trial arena, then the `keep` best (in
        `_order_by_det`'s order) appended to `output`. The later stages read
        only a kept candidate's location and covariance."""
        comptime if MCD_LOCKSTEP:
            if _ls_applies(X.c):
                var no_inits = DCands(1, X.c)
                self.select_lockstep(X, h, trials, keep, n_iter, False, no_inits, output)
                return
        var tr = DCands(trials, X.c)
        var none = DMat(0, 0)
        for _t in range(trials):  # small-loop(trials: C-step candidates): one enqueued C-step a candidate, the plan's trial count
            var e = self.c_step(X, h, n_iter, False, none, none)
            tr.push(self.k, e.loc, e.cov, e.det)
        var top = _top_of(tr.det, keep)
        for a in range(len(top)):  # small-loop(top: kept candidates): two device copies a kept candidate
            var j = top[a]
            output.push(self.k, tr.loc(j), tr.cov(j), tr.det[j])

    def select_init(
        mut self, X: DMat, h: Int, inits: DCands, keep: Int, n_iter: Int, mut output: DCands
    ) raises:
        """`select_candidates` from initial estimates, the `keep` best
        locations and covariances appended to `output` (packed, as above)."""
        comptime if MCD_LOCKSTEP:
            if _ls_applies(X.c):
                self.select_lockstep(X, h, inits.count(), keep, n_iter, True, inits, output)
                return
        var tr = DCands(inits.count(), X.c)
        for t in range(inits.count()):  # small-loop(inits: C-step candidates): one enqueued C-step per kept candidate
            var e = self.c_step(X, h, n_iter, True, inits.loc(t), inits.cov(t))
            tr.push(self.k, e.loc, e.cov, e.det)
        var top = _top_of(tr.det, keep)
        for a in range(len(top)):  # small-loop(top: kept candidates): two device copies a kept candidate
            var j = top[a]
            output.push(self.k, tr.loc(j), tr.cov(j), tr.det[j])

    def select_init_best(
        mut self, X: DMat, h: Int, inits: DCands, n_iter: Int, want_dist: Bool
    ) raises -> DEst:
        """`select_candidates(...)[0]` from initial estimates: the best
        (det, j) candidate kept whole (support rows and, when `want_dist`,
        its final distances, computed for it alone by `finish`), every
        other one released as soon as it loses. A NaN determinant is
        refused after every C-step ran, as `_order_by_det` refused it.

        MCD_LOCKSTEP (lane sp-mcd-wide, 2026-11-20): the candidates' FIRST
        solves, pinvh(cov0) of every initial estimate, are taken together
        (`_ls_eigh`, in batches of `_ls_batch`), then each candidate runs
        the rest of its C-step as before (`c_step_from`). The same solves on
        the same operands, so the same words. The C-steps themselves stay
        one candidate after another here: each keeps its support rows and
        distances whole, and its launches are products over every row of X,
        which fill the device by themselves."""
        var best = Optional[DEst]()
        var best_key = UInt64(0)
        var nan_seen = False
        var T = inits.count()
        var d = X.c
        var ls = False
        var B = 1
        comptime if MCD_LOCKSTEP:
            ls = _ls_applies(d) and T > 0
            if ls:
                B = self._ls_batch(T, d)
        # the first solves of candidates base .. base + have - 1 (ls only)
        var W0 = DMat(0, 0)
        var V0 = DMat(0, 0)
        var base = 0
        var have = 0
        for t in range(T):  # small-loop(inits: C-step candidates): one enqueued C-step per kept candidate
            var e: DEst
            if ls:
                if t >= base + have:
                    base = t
                    have = min(B, T - t)
                    var D0 = DMat(have * d, d)
                    W0 = DMat(have, d)
                    V0 = DMat(have * d, d)
                    for a in range(have):  # driver-loop: over the batch's candidates (one device copy each)
                        self.k.put(DMat(rows_of=D0, row0=a * d, rows=d), inits.cov(base + a))
                    self._ls_eigh(D0, have, d, W0, V0)
                    _ = D0^
                var P0 = self._ls_pinv(W0, V0, t - base, d)
                e = self.c_step_from(X, h, n_iter, True, inits.loc(t), P0)
            else:
                e = self.c_step(X, h, n_iter, True, inits.loc(t), inits.cov(t))
            var f = Float32(e.det)
            if f != f:
                nan_seen = True
                continue
            var key = _key(f, t)
            if not best or key < best_key:
                best_key = key
                best = Optional(e^)
        # the batch's solves outlive every view of them (Mojo frees a value at its last NAMED use)
        _ = W0^
        _ = V0^
        if nan_seen:
            raise Error("x_decomp MinCovDet: a NaN distance or draw has no order (refused)")
        if not best:
            raise Error("x_decomp MinCovDet: no candidate to select from")
        var out = best.take()
        if want_dist:
            self.finish(X, out)
        return out^


struct DCands(Movable):
    """Candidate locations (1 x d) and covariances (d x d) packed in two
    pooled buffers, with their log determinants (lane idn-regress). The
    search used to keep every candidate as its own four device buffers
    (location, covariance, support rows, distances): 333 subsets x 10 kept
    at 100k rows is 13k+ live Metal allocations, and every Metal launch pays
    ~0.25 us per live allocation (MTLResourceList residency), so each
    C-step launch cost milliseconds. Views of one allocation cost nothing.
    The values are copied word for word: no bit changes."""
    var L: DMat
    var C: DMat
    var det: List[Float64]
    var d: Int

    def __init__(out self, cap: Int, d: Int) raises:
        self.L = DMat(max(cap, 1), d)
        self.C = DMat(max(cap, 1) * d, d)
        self.det = List[Float64]()
        self.d = d

    def __init__(out self, *, view_of: DCands, first: Int, count: Int):
        """Candidates `first` .. `first + count - 1` of another arena, read in place (never freed here)."""
        self.L = DMat(rows_of=view_of.L, row0=first, rows=count)
        self.C = DMat(rows_of=view_of.C, row0=first * view_of.d, rows=count * view_of.d)
        self.det = List[Float64](capacity=count)
        self.d = view_of.d
        for j in range(first, first + count):  # small-loop(count: candidates): one log determinant each
            self.det.append(view_of.det[j])

    def count(self) -> Int:
        return len(self.det)

    def loc(self, j: Int) raises -> DMat:
        return DMat(rows_of=self.L, row0=j, rows=1)

    def cov(self, j: Int) raises -> DMat:
        return DMat(rows_of=self.C, row0=j * self.d, rows=self.d)

    def push(mut self, k: DKit, loc: DMat, cov: DMat, det: Float64) raises:
        var j = len(self.det)
        if j >= self.L.r:
            raise Error("x_decomp MinCovDet: candidate arena full")
        k.put(self.loc(j), loc)
        k.put(self.cov(j), cov)
        self.det.append(det)


struct DEst(Movable):
    """`Est` with every matrix resident: location, covariance, the log
    determinant, the support rows (an index vector) and the distances.
    `owed`: the final distances are not computed yet (`DMcd.finish` runs
    them from P, the precision the loop last used, or from pinvh(cov) when
    P is empty)."""
    var loc: DMat
    var cov: DMat
    var det: Float64
    var sel: DMat
    var dist: DMat
    var P: DMat
    var owed: Bool

    def __init__(
        out self, var loc: DMat, var cov: DMat, det: Float64, var sel: DMat, var dist: DMat, var P: DMat,
        owed: Bool,
    ):
        self.loc = loc^
        self.cov = cov^
        self.det = det
        self.sel = sel^
        self.dist = dist^
        self.P = P^
        self.owed = owed


def _top_of(dets: List[Float64], keep: Int) raises -> List[Int]:
    """`_order_by_det`'s order: `sorted(range(len(dets)), key=(det, j))[:keep]`."""
    var keys = List[UInt64](capacity=len(dets))
    for j in range(len(dets)):  # small-loop(dets: C-step candidates): one log determinant per candidate
        keys.append(_key(Float32(dets[j]), j))
    sort(keys)
    var out = List[Int]()
    for a in range(min(keep, len(keys))):  # small-loop(keep: kept candidates): the kept candidates' slots
        out.append(Int(keys[a] & UInt64(0xFFFFFFFF)))
    return out^


@fieldwise_init
struct McdSteps(Copyable, Movable):
    """A `fast_mcd_dev` run's counts: the resident kit's drains (its
    `sync`s) and the log determinants evaluated (one a C-step), read by
    checks/mcd_step_cost_check.mojo and zero on the FAST batched route; and
    the C-step searches whose determinant rose, on every route."""
    var drains: Int
    var csteps: Int
    var rose: Int


def fast_mcd_dev(
    p: List[Int], x_id: Int, loc_id: Int, cov_id: Int, sup_id: Int, dist_id: Int,
) raises -> McdSteps:
    """`fast_mcd` (x_decomp/mcd.mojo) with X resident: the same plan, the
    same C-steps, the same draws and orders. Every permutation, selection,
    support and distance stays on the device (lane cpu3-core), and so do the
    answers: X is read at the caller's pool id `x_id`, and the location (d),
    the covariance (d x d), the support mask (n, 0 or 1) and the distances (n)
    are written at the caller's four ids, where the steps after the search
    read them. Only log determinants and refusal words come home. Returns the
    run's drain and C-step counts."""
    # FAST on Apple, under MCD_BATCH_COMPAT (the old -D MOJOLEARN_MCD_DEVICE_CSTEPS
    # arm was DROPPED-quality, see x_decomp/mcd_fast.mojo): every candidate's
    # C-steps together on the device (lane/apple-fast-robust; M3 A/B min-cov-det
    # taxi 79,925 -> 215 ms, M2 robust-ee-taxi-x 64,578 -> 267.5 ms)
    comptime if MCD_DEVICE_CSTEPS:
        from x_decomp.mcd_fast import fast_mcd_fast
        var rose = fast_mcd_fast(p, x_id, loc_id, cov_id, sup_id, dist_id)
        if rose >= 0:
            return McdSteps(0, 0, rose)
    var n = p[0]
    var d = p[1]
    var h = p[2]
    var run = DMcd(p[3])
    var Xd = DMat(pool=x_id, rows=n, cols=d)
    var to_loc = DMat(pool=loc_id, rows=1, cols=d)
    var to_cov = DMat(pool=cov_id, rows=d, cols=d)
    var sup = DMat(pool=sup_id, rows=n, cols=1)
    var dist = DMat(pool=dist_id, rows=n, cols=1)
    var supv = _pool_buf_view(sup_id, max(n, 1))
    enqueue_fill(run.k.ctx, supv, Float32(0))
    _ = supv^
    var best: DEst
    if n > 500:
        var n_sub = p[4]
        var n_ss = p[5]
        var h_sub = p[6]
        var n_trials = p[7]
        var n_m = p[8]
        var h_m = p[9]
        var n_best_m = p[10]
        var shuf = run.k.argsort_dev(run.k.rand(1, n, run.seed, 1000 + run.draws + 1, 0))
        run.draws += 1
        var cands = DCands(n_sub * min(10, n_trials), d)
        for i in range(n_sub):  # small-loop(n_sub: row subsets): one gather and its C-steps a subset, the plan's subset count
            var rows = DMat(rows_of=shuf, row0=i * n_ss, rows=n_ss)
            var cur = run.k.gather_dev(Xd, rows)
            run.select_random(cur, h_sub, n_trials, 10, 2, cands)
        # lane apple-holes: a row view does not own its parent, so the parent
        # is kept alive past every use of its views (Mojo frees a value at its
        # last NAMED use; `rows` / `selection` are views of shuf /
        # selection_all, whose ids the pool may release and hand out again)
        _ = shuf^
        var selection_all = run.k.argsort_dev(run.k.rand(1, n, run.seed, 1000 + run.draws + 1, 0))
        run.draws += 1
        var selection = DMat(rows_of=selection_all, row0=0, rows=n_m)
        var Xm = run.k.gather_dev(Xd, selection)
        if n < 1500:
            # merged[0]: the best merged candidate, kept whole
            var m0 = run.select_init_best(Xm, h_m, cands, 30, True)
            var selp = selection.p().unsafe_bitcast[Int32]()
            # (n_m is n here: the selection is a permutation, so every row's distance is written)
            if n_m > 0:
                run.k.ctx.enqueue_function[scatter_rows_kernel](
                    dist.p(), selp, m0.dist.p(), Int32(n_m), grid_dim=_blocks(n_m), block_dim=TPB,
                )
            var ms = m0.sel.n()
            if ms > 0:
                run.k.ctx.enqueue_function[mark_rows_of_kernel](
                    sup.p(), selp, m0.sel.p().unsafe_bitcast[Int32](), Int32(ms),
                    grid_dim=_blocks(ms), block_dim=TPB,
                )
            run.k.put(to_loc, m0.loc)
            run.k.put(to_cov, m0.cov)
            run.k.sync()
            _ = selection_all^
            _ = m0^
            return McdSteps(run.k.drains, run.csteps, run.rose)
        var merged = DCands(n_best_m, d)
        run.select_init(Xm, h_m, cands, n_best_m, 30, merged)
        _ = cands^
        best = run.select_init_best(Xd, h, merged, 30, True)
        _ = selection_all^
    else:
        var first = DCands(10, d)
        run.select_random(Xd, h, 30, 10, 2, first)
        best = run.select_init_best(Xd, h, first, 30, True)
    var bs = best.sel.n()
    if bs > 0:
        run.k.ctx.enqueue_function[mark_rows_kernel](
            sup.p(), best.sel.p().unsafe_bitcast[Int32](), Int32(bs),
            grid_dim=_blocks(bs), block_dim=TPB,
        )
    run.k.put(to_loc, best.loc)
    run.k.put(to_cov, best.cov)
    run.k.put(dist, best.dist)
    run.k.sync()
    _ = best^
    return McdSteps(run.k.drains, run.csteps, run.rose)


def fast_mcd_groups_dev(p: List[Int], groups: Int, x_id: Int, loc_id: Int, cov_id: Int) raises -> Int:
    """`fast_mcd_dev`'s location and covariance of each of `groups` runs of
    p[0] rows, one run after the other in the pool buffer `x_id`: a row a run
    at `loc_id`, a d x d a run at `cov_id`, the words of one search a run from
    the same seed (x_decomp/mcd.mojo `fast_mcd_groups`). The runs are
    independent, so their candidates take their C-steps together
    (`select_sets`); no support and no distance is made. Returns the searches
    whose determinant rose, over every run."""
    comptime if MCD_DEVICE_CSTEPS:
        from x_decomp.mcd_fast import fast_mcd_groups_fast
        var rose = fast_mcd_groups_fast(p, groups, x_id, loc_id, cov_id)
        if rose >= 0:
            return rose
    var n = p[0]
    var d = p[1]
    var h = p[2]
    var run = DMcd(p[3])
    var all_rows = DMat(pool=x_id, rows=groups * n, cols=d)
    var to_loc = DMat(pool=loc_id, rows=groups, cols=d)
    var to_cov = DMat(pool=cov_id, rows=groups * d, cols=d)
    var runs = List[DMat](capacity=groups)
    for g in range(groups):  # driver-loop: over the runs (views)
        runs.append(DMat(rows_of=all_rows, row0=g * n, rows=n))
    var unread = List[Int](length=groups, fill=0)
    var none = DCands(1, d)
    var best = DCands(groups, d)
    if n > 500:
        var n_sub = p[4]
        var n_ss = p[5]
        var n_trials = p[7]
        var n_m = p[8]
        var n_best_m = p[10]
        # every run's search draws the same numbers: one shuffle and one selection serve them all
        var shuf = run.k.argsort_dev(run.k.rand(1, n, run.seed, 1000 + 1, 0))
        var parts = List[DMat](capacity=groups * n_sub)
        var drawn = List[Int](capacity=groups * n_sub)
        for g in range(groups):  # driver-loop: over the runs
            for i in range(n_sub):  # small-loop(n_sub: row subsets): one gather a subset
                parts.append(run.k.gather_dev(runs[g], DMat(rows_of=shuf, row0=i * n_ss, rows=n_ss)))
                drawn.append(1 + i * n_trials)
        var cands = DCands(groups * n_sub * min(10, n_trials), d)
        run.select_sets(parts, n_trials, p[6], 10, 2, False, none, drawn, cands)
        parts.clear()
        _ = shuf^
        var selection_all = run.k.argsort_dev(run.k.rand(1, n, run.seed, 1000 + 1 + n_sub * n_trials + 1, 0))
        var pooled = List[DMat](capacity=groups)
        for g in range(groups):  # driver-loop: over the runs
            pooled.append(run.k.gather_dev(runs[g], DMat(rows_of=selection_all, row0=0, rows=n_m)))
        _ = selection_all^
        var each = n_sub * min(10, n_trials)
        if n < 1500:
            run.select_sets(pooled, each, p[9], 1, 30, True, cands, unread, best)
        else:
            var merged = DCands(groups * n_best_m, d)
            run.select_sets(pooled, each, p[9], n_best_m, 30, True, cands, unread, merged)
            run.select_sets(runs, n_best_m, h, 1, 30, True, merged, unread, best)
            _ = merged^
        _ = pooled^
        _ = cands^
    else:
        var first = DCands(groups * 10, d)
        run.select_sets(runs, 30, h, 10, 2, False, none, unread, first)
        run.select_sets(runs, 10, h, 1, 30, True, first, unread, best)
        _ = first^
    run.k.put(to_loc, best.L)
    run.k.put(to_cov, best.C)
    run.k.sync()
    _ = best^
    return run.rose


# ---- LatentDirichletAllocation's online pass on the resident kit
def _dirichlet(k: DKit, A: DMat) raises -> DMat:
    """psi(A) - psi(rowsum(A))."""
    return k.ew2(OP_SUB, k.ew1(OP_DIGAMMA, A, 0.0), k.ew1(OP_DIGAMMA, k.rowsum(A), 0.0))


def lda_online_pass_dev(
    mut k: DKit, Xd: DMat, mut C: DMat, mut ED: DMat, bs: Int, max_doc_iter: Int, seed: Int, mut draw: Int,
    mut n_batch_iter: Int, doc_prior: Float64, topic_prior: Float64, offset: Float64, decay: Float64,
    tol: Float64, total_samples: Float64,
) raises:
    """`lda_online_pass` (x_decomp/lda_online.mojo) on X, the components and
    their Dirichlet expectation already resident: the same cells per
    mini-batch. The pass's weights (one per mini-batch, each
    `offset + n_batch_iter` rounded once to float32 then logs, scale and
    exp, elementwise cells) are computed in one vector and read in one sync
    before the loop. C and ED are replaced by the pass's resident results;
    nothing is downloaded (the fit loop keeps X, C and ED on the device
    across epochs: lane consol-n0-readmission, X was re-uploaded and C, ED
    went home and back every epoch)."""
    var n = Xd.r
    var nc = C.r
    var nb = (n + bs - 1) // bs if n > 0 else 0
    var wts = Mat(nb, 1)
    if nb > 0:
        var base = Mat(nb, 1)
        for j in range(nb):  # small-loop(nb: the pass's mini-batches, n / batch_size): one launch-group scalar per mini-batch, uploaded once
            base.d[j] = Float32(offset + Float64(n_batch_iter + j))
        var bd = k.upload(base)
        var wd = k.ew1(OP_EXP, k.ew1(OP_SCALE, k.ew1(OP_LOGS, bd, 1e-30), -decay), 0.0)
        wts = k.get(wd)
        k.sync()
    var a = 0
    var j = 0
    while a < n:  # driver-loop: over the pass's mini-batches
        var b = min(a + bs, n)
        var Xb = DMat(rows_of=Xd, row0=a, rows=b - a)
        # _e_step(k, Xb, cal_sstats=True, random_init=True)
        draw += 1
        var Dt = k.ew1(OP_SCALE, k.rand_gamma(Xb.r, nc, seed, 61 + draw, 100.0), 0.01)
        var Et = k.ew1(OP_EXP, _dirichlet(k, Dt), 0.0)
        k.lda_rows(Xb, ED, Dt, Et, doc_prior, max_doc_iter, tol)
        var norm_phi = k.ew1(OP_ADDS, k.mm(Et, ED, False, False), _F64_EPS)
        var R = k.ew2(OP_DIV, Xb, norm_phi)
        var ss = k.ew2(OP_MUL, k.mm(Et, R, True, False), ED)
        # the online update (batch_update=False)
        var weight = Float64(wts.d[j])
        var doc_ratio = total_samples / Float64(Xb.r)
        var upd = k.ew1(OP_ADDS, k.ew1(OP_SCALE, ss, doc_ratio), topic_prior)
        C = k.ew2(OP_ADD, k.ew1(OP_SCALE, C, 1.0 - weight), k.ew1(OP_SCALE, upd, weight))
        ED = k.ew1(OP_EXP, _dirichlet(k, C), 0.0)
        n_batch_iter += 1
        j += 1
        a = b


def lda_online_dev(
    X: Mat, mut comps: Mat, mut exp_dir: Mat, bs: Int, max_doc_iter: Int, seed: Int, mut draw: Int,
    mut n_batch_iter: Int, doc_prior: Float64, topic_prior: Float64, offset: Float64, decay: Float64,
    tol: Float64, total_samples: Float64,
) raises:
    """One online pass over host matrices (`partial_fit`): X, the components
    and their Dirichlet expectation up once, `lda_online_pass_dev`, the two
    results home."""
    var k = DKit()
    var Xd = k.upload(X)
    var C = k.upload(comps)
    var ED = k.upload(exp_dir)
    lda_online_pass_dev(k, Xd, C, ED, bs, max_doc_iter, seed, draw, n_batch_iter, doc_prior, topic_prior,
                        offset, decay, tol, total_samples)
    comps = k.get(C)
    exp_dir = k.get(ED)
    k.sync()
    _ = Xd^


# ---- typed entries of the GPU binding doors (their shell is the sibling module)
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_decomp.patch


def lda_online_dev_run(
    px: F32Ptr, pc: F32Ptr, pe: F32Ptr, n: Int, v: Int, nc: Int, bs: Int, mdi: Int, seed: Int,
    mut draw: Int, mut nbi: Int, fv: List[Float64],
) raises:
    """`lda_online_py` on the resident kit over host buffers: comps and
    exp_dir (nc x v) in and out at pc and pe; fv = the six float words."""
    var X = mat_from(px, n, v)
    var C = mat_from(pc, nc, v)
    var ED = mat_from(pe, nc, v)
    lda_online_dev(X, C, ED, bs, mdi, seed, draw, nbi, fv[0], fv[1], fv[2], fv[3], fv[4], fv[5])
    for i in range(nc * v):
        pc.unsafe_store(i, C.d[i])
        pe.unsafe_store(i, ED.d[i])
