# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LU WITH PARTIAL PIVOTING OF A RECTANGULAR MATRIX (lane w729, 2026-12-23), for linalg.lu: a stack of nb matrices of m
rows and n columns, m != n, float32, row major. A square matrix takes the tuned factorizations linalg.lu_factor runs
(x_decomp/fn_entry.mojo `_lu_words`: x_decomp/host.mojo and x_decomp/device.mojo `lu`), which are written for an n x n
array throughout.

ONE BODY: every arithmetic step is the square factorization's own cell (x_decomp/cells.mojo: the row exchange
`lu_swap_elem`, the pivot test `lu_diag`, the multiplier `lu_l_elem`, the update `lu_update_elem`, the result word
`lu_result_word`), whose `n` is the row stride and nothing else, over min(m, n) steps. The pivot is `lu_pivot`'s: the
largest |a[i, k]|, i >= k, the lowest such row; it is found in chunks of LUR_CHUNK rows and folded in row order with a
strict comparison, which chooses the serial scan's row.

THE HOST COLUMN: a stack is one task per matrix; inside a single matrix the pivot chunks and the rows below the pivot
are split over the cores. THE GPU: five launches per step over the whole stack (pivot chunks; their fold; the exchange,
one thread per column; the multipliers, one per row; the update, one per cell), no host read, one download. The steps
are a driver loop: each one's pivot depends on the update before it.

THE ANSWERS OF linalg.lu (lane w778): the row numbers from the interchanges, L, U and the permutation matrix are laid out
where the factor is (`lur_split_host`, `lur_split_launches`: one thread a word), and come down once in place of the factor: a
rectangular stack's in `lur_lu_device`, a square matrix's from the tuned factorization's own device buffers
(x_decomp/s_linalg_fast.mojo `dev_lu_answers_run`).

A STACK ON THE DEVICE (lane w910; core/device_lent.mojo): `there` reads the matrices where they lie and writes the answers
into the RESULT's own device words; nothing crosses, and the launches are the same.

THE FACTORIZATION IS WRITTEN OVER THE WORD W (lane S10ea): float32, or a binary64 number in 64 bits (core/width_words.mojo), which
dmd/reduced.mojo's interpolation rows ask for; the answers' layout is linalg.lu's, float32.

No state: a second binary compiling this file holds nothing. The device context is the linear algebra's one slot, the
session's queue (core/session_queue.mojo XDECOMP_CTX_SLOT; it was linalg.eigh_tridiagonal's until lane w910)."""
from std.math import ceildiv
from std.memory import unsafe_memcpy
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import answer_land, answer_words, device_view
from core.host_parallel import host_parallelize
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.neural_context import process_ctx
from core.session_queue import XDECOMP_CTX_SLOT
from core.width_words import uabs, ueq, uflush, ugt, unum
from x_decomp.cells import (
    F32Ptr, I32Ptr, QrWords, lu_diag, lu_finish_host, lu_l_elem, lu_result_word, lu_swap_elem, lu_take, lu_update_elem,
)

#: rows of one pivot chunk: one thread's (or task's) serial scan
comptime LUR_CHUNK = 256
comptime LUR_TPB = 64
#: words of a matrix's step scratch: `lu_diag`'s pivot and flag
comptime LUR_SCAL = 2
#: linalg.lu's p: not asked for (permute_l), the row numbers (int32, m a matrix), the matrix (float32, m x m)
comptime LUR_P_NONE = 0
comptime LUR_P_ROWS = 1
comptime LUR_P_ONES = 2


@always_inline
def _chunks(rows: Int) -> Int:
    return (rows + LUR_CHUNK - 1) // LUR_CHUNK


@always_inline
def lur_chunk_unit[W: DType](a: QrWords[W], best: QrWords[W], row: I32Ptr, m: Int, n: Int, k: Int, c: Int):
    """Chunk c of step k's pivot search, from row k as the serial scan begins (x_decomp/cells.mojo `lu_pivot`): the first of its
    rows that holds its largest |a[i, k]|, if that is above |a[k, k]|, else row k. So a NaN, which an elimination that overflows
    leaves, wins nowhere and hides nothing: begun at its own first row, a chunk whose first row was NaN lost its other rows."""
    var lo = k + c * LUR_CHUNK
    var top = uabs(uflush(a.unsafe_load(k * n + k)))
    var at = k
    for i in range(max(lo, k + 1), min(lo + LUR_CHUNK, m)):
        var v = uabs(uflush(a.unsafe_load(i * n + k)))
        if ugt(v, top):
            top = v
            at = i
    best.unsafe_store(c, top)
    row.unsafe_store(c, Int32(at))


@always_inline
def lur_fold_unit[W: DType](best: QrWords[W], row: I32Ptr, piv: I32Ptr, m: Int, k: Int):
    """The chunks folded in row order: step k's pivot row."""
    var top = best.unsafe_load(0)
    var at = row.unsafe_load(0)
    for c in range(1, _chunks(m - k)):
        if ugt(best.unsafe_load(c), top):
            top = best.unsafe_load(c)
            at = row.unsafe_load(c)
    piv.unsafe_store(k, at)


# ---------------------------------------------------------------- the host column


def _factor_host[W: DType](a: QrWords[W], piv: I32Ptr, info: F32Ptr, scal: QrWords[W], best: QrWords[W], row: I32Ptr, m: Int, n: Int):
    """One matrix, in place."""
    for k in range(min(m, n)):  # driver-loop: over the factorization's steps

        def chunk(c: Int) {imm a, imm best, imm row, imm m, imm n, imm k}:
            lur_chunk_unit(a, best, row, m, n, k, c)

        host_parallelize(chunk, _chunks(m - k), m - k)
        lur_fold_unit(best, row, piv, m, k)
        if Int(piv.unsafe_load(k)) != k:
            for j in range(n):  # small-loop(one row exchange; no pass over the row when the pivot is in its place)
                lu_swap_elem(a, piv, k, j, n)
        lu_diag(a, info, scal, k, n)
        if ueq(scal.unsafe_load(1), unum[W, 0.0]()):
            continue  # an exactly zero pivot: the step eliminates nothing (`lu_diag`)

        def eliminate(t: Int) {imm a, imm scal, imm n, imm k}:
            var i = k + 1 + t
            lu_l_elem(a, scal, k, i, n)
            # `lu_update_elem`'s statement along the row, the multiplier read once
            var l = a.unsafe_load(i * n + k)
            for j in range(k + 1, n):  # parallel: this task's row
                a.unsafe_store(i * n + j, lu_take(l, uflush(a.unsafe_load(k * n + j)), uflush(a.unsafe_load(i * n + j))))

        host_parallelize(eliminate, m - k - 1, (m - k - 1) * (n - k))
    lu_finish_host(a, m * n)


def lur_factor_host[W: DType](src: QrWords[W], dst: QrWords[W], piv: I32Ptr, nb: Int, m: Int, n: Int):
    """dst = the factors of src (L below the diagonal, its ones not stored, U on and above), piv the min(m, n) row
    exchanges of each matrix."""
    var cells = m * n
    var steps = min(m, n)
    var most = _chunks(m)
    var infol = List[Float32](length=nb, fill=Float32(0.0))
    var scall = List[Scalar[W]](length=nb * LUR_SCAL, fill=unum[W, 0.0]())
    var bestl = List[Scalar[W]](length=nb * most, fill=unum[W, 0.0]())
    var rowl = List[Int32](length=nb * most, fill=Int32(0))
    var info = F32Ptr(unsafe_from_address=Int(infol.unsafe_ptr()))
    var scal = QrWords[W](unsafe_from_address=Int(scall.unsafe_ptr()))
    var best = QrWords[W](unsafe_from_address=Int(bestl.unsafe_ptr()))
    var row = I32Ptr(unsafe_from_address=Int(rowl.unsafe_ptr()))

    def matrix(b: Int) {imm src, imm dst, imm piv, imm info, imm scal, imm best, imm row, imm m, imm n, imm cells,
                        imm steps, imm most}:
        unsafe_memcpy(dest=dst.unsafe_offset(b * cells), src=src.unsafe_offset(b * cells), count=cells)
        _factor_host(dst.unsafe_offset(b * cells), piv.unsafe_offset(b * steps), info.unsafe_offset(b), scal.unsafe_offset(b * LUR_SCAL), best.unsafe_offset(b * most), row.unsafe_offset(b * most),
                     m, n)

    host_parallelize(matrix, nb, nb * cells * steps)
    _ = len(infol)  # every list is read through its pointer by the tasks above
    _ = len(scall)
    _ = len(bestl)
    _ = len(rowl)


# ---------------------------------------------------------------- linalg.lu's answers from a factor


@always_inline
def lur_order_unit(piv: I32Ptr, order: I32Ptr, rows: I32Ptr, m: Int, steps: Int):
    """rows[i] = the row of L @ U that row i of the factored matrix is (SciPy's `p` with p_indices: a = L[p] @ U), from
    the `steps` interchanges of one matrix. `order`: m words of its own."""
    for i in range(m):  # small-loop(the matrix's row numbers)
        order.unsafe_store(i, Int32(i))
    for k in range(steps):  # small-loop(the interchanges, applied in order)
        var other = Int(piv.unsafe_load(k))
        if other != k:
            var held = order.unsafe_load(k)
            order.unsafe_store(k, order.unsafe_load(other))
            order.unsafe_store(other, held)
    for i in range(m):  # small-loop(the matrix's row numbers)
        rows.unsafe_store(Int(order.unsafe_load(i)), Int32(i))


@always_inline
def lur_l_unit(f: F32Ptr, from_row: Int, n: Int, steps: Int, lo: Int, hi: Int, dst: F32Ptr):
    """The words lo .. hi - 1 of a row of L (`steps` words) from the factor's row `from_row`: the multipliers, the
    diagonal's one, zeros."""
    for j in range(lo, min(hi, from_row)):
        dst.unsafe_store(j, f.unsafe_load(from_row * n + j))
    if from_row >= lo and from_row < hi:
        dst.unsafe_store(from_row, Float32(1.0))
    for j in range(max(lo, from_row + 1), hi):
        dst.unsafe_store(j, Float32(0.0))


@always_inline
def lur_u_unit(f: F32Ptr, i: Int, n: Int, lo: Int, hi: Int, dst: F32Ptr):
    """The words lo .. hi - 1 of row i of U: zeros, then the factor's words from the diagonal on."""
    for j in range(lo, min(hi, i)):
        dst.unsafe_store(j, Float32(0.0))
    for j in range(max(lo, i), hi):
        dst.unsafe_store(j, f.unsafe_load(i * n + j))


@always_inline
def lur_p_unit(one: Int, lo: Int, hi: Int, dst: F32Ptr):
    """The words lo .. hi - 1 of a row of the permutation matrix, its one in column `one`."""
    for j in range(lo, hi):
        dst.unsafe_store(j, Float32(1.0) if j == one else Float32(0.0))


def lur_split_host(f: F32Ptr, piv: I32Ptr, nb: Int, m: Int, n: Int, permute: Bool, want: Int, l_out: F32Ptr, u_out: F32Ptr,
                   p_out: F32Ptr):
    """`lur_split_launches`' answers of nb factors on the host column, one task per row."""
    var steps = min(m, n)
    var cells = m * n
    var orderl = List[Int32](length=nb * m, fill=Int32(0))
    var rowsl = List[Int32](length=nb * m, fill=Int32(0))
    var order: I32Ptr = orderl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var rows: I32Ptr = rowsl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if want == LUR_P_ROWS:
        rows = p_out.unsafe_bitcast[Int32]()

    def matrix(b: Int) {imm piv, imm order, imm rows, imm m, imm steps}:
        lur_order_unit(piv.unsafe_offset(b * steps), order.unsafe_offset(b * m), rows.unsafe_offset(b * m), m, steps)

    host_parallelize(matrix, nb, nb * m)

    def lower(t: Int) {imm f, imm rows, imm l_out, imm m, imm n, imm steps, imm cells, imm permute}:
        var b = t // m
        lur_l_unit(f.unsafe_offset(b * cells), Int(rows.unsafe_load(t)) if permute else t - b * m, n, steps, 0, steps,
                   l_out.unsafe_offset(t * steps))

    host_parallelize(lower, nb * m, nb * m * steps)

    def upper(t: Int) {imm f, imm u_out, imm n, imm steps, imm cells}:
        var b = t // steps
        lur_u_unit(f.unsafe_offset(b * cells), t - b * steps, n, 0, n, u_out.unsafe_offset(t * n))

    host_parallelize(upper, nb * steps, nb * steps * n)
    if want == LUR_P_ONES:

        def ones(t: Int) {imm rows, imm p_out, imm m}:
            lur_p_unit(Int(rows.unsafe_load(t)), 0, m, p_out.unsafe_offset(t * m))

        host_parallelize(ones, nb * m, nb * m * m)
    _ = len(orderl)  # read through their pointers by the tasks above
    _ = len(rowsl)


# ---------------------------------------------------------------- the device column


from core.launch_words import launch_tid as _gid


@always_inline
def _grid(count: Int) -> Int:
    return max(ceildiv(count, LUR_TPB), 1)


def lur_chunk_kernel[W: DType](a: QrWords[W], best: QrWords[W], row: I32Ptr, m: Int64, n: Int64, k: Int64, most: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var each = _chunks(Int(m) - Int(k))
        var b = t // each
        lur_chunk_unit(a.unsafe_offset(b * Int(m) * Int(n)), best.unsafe_offset(b * Int(most)), row.unsafe_offset(b * Int(most)), Int(m), Int(n), Int(k),
                       t - b * each)


def lur_fold_kernel[W: DType](best: QrWords[W], row: I32Ptr, piv: I32Ptr, m: Int64, n: Int64, k: Int64, most: Int64, nb: Int64):
    var b = _gid()
    if b < Int(nb):
        lur_fold_unit(best.unsafe_offset(b * Int(most)), row.unsafe_offset(b * Int(most)), piv.unsafe_offset(b * min(Int(m), Int(n))), Int(m), Int(k))


def lur_swap_kernel[W: DType](a: QrWords[W], piv: I32Ptr, info: F32Ptr, scal: QrWords[W], m: Int64, n: Int64, k: Int64, total: Int64):
    """The exchange of one column's two words; column k's thread then reads the pivot, which no other thread writes."""
    var t = _gid()
    if t < Int(total):
        var b = t // Int(n)
        var j = t - b * Int(n)
        var at = a.unsafe_offset(b * Int(m) * Int(n))
        lu_swap_elem(at, piv.unsafe_offset(b * min(Int(m), Int(n))), Int(k), j, Int(n))
        if j == Int(k):
            lu_diag(at, info.unsafe_offset(b), scal.unsafe_offset(b * LUR_SCAL), Int(k), Int(n))


def lur_l_kernel[W: DType](a: QrWords[W], scal: QrWords[W], m: Int64, n: Int64, k: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var each = Int(m) - Int(k) - 1
        var b = t // each
        lu_l_elem(a.unsafe_offset(b * Int(m) * Int(n)), scal.unsafe_offset(b * LUR_SCAL), Int(k), Int(k) + 1 + t - b * each, Int(n))


def lur_update_kernel[W: DType](a: QrWords[W], scal: QrWords[W], m: Int64, n: Int64, k: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var w = Int(n) - Int(k) - 1
        var each = (Int(m) - Int(k) - 1) * w
        var b = t // each
        var c = t - b * each
        lu_update_elem(a.unsafe_offset(b * Int(m) * Int(n)), scal.unsafe_offset(b * LUR_SCAL), Int(k), Int(k) + 1 + c // w, Int(k) + 1 + c % w,
                       Int(n))


def lur_finish_kernel[W: DType](a: QrWords[W], total: Int64):
    var t = _gid()
    if t < Int(total):
        a.unsafe_store(t, lu_result_word(a.unsafe_load(t)))


# (the borrowed buffer's pointer made mutable, as decomposition/tridiag_fn_run.mojo `_dfp` does)
@always_inline
def _dfp(buf: DeviceBuffer[DType.float32]) -> F32Ptr:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _dip(buf: DeviceBuffer[DType.int32]) -> I32Ptr:
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def _factor_launches[W: DType](ctx: DeviceContext, a: QrWords[W], pb: DeviceBuffer[DType.int32], nb: Int,
                               m: Int, n: Int, mut hold_f: List[DeviceBuffer[DType.float32]],
                               mut hold_i: List[DeviceBuffer[DType.int32]]) raises:
    """`lur_factor_host` on this library's GPU (module note), in place in `a`; the scratch goes into the holds, kept
    until the caller's wait."""
    comptime unit = 2 if W == DType.uint64 else 1  # float32 words a number: the holds are of them
    var total = nb * m * n
    var steps = min(m, n)
    var most = _chunks(m)
    var infob = ctx.enqueue_create_buffer[DType.float32](nb)
    infob.enqueue_fill(Float32(0.0))
    var scalb = ctx.enqueue_create_buffer[DType.float32](nb * LUR_SCAL * unit)
    var bestb = ctx.enqueue_create_buffer[DType.float32](nb * most * unit)
    var rowb = ctx.enqueue_create_buffer[DType.int32](nb * most)
    var p = _dip(pb)
    var info = _dfp(infob)
    var scal = QrWords[W](unsafe_from_address=Int(scalb.unsafe_ptr()))
    var best = QrWords[W](unsafe_from_address=Int(bestb.unsafe_ptr()))
    var row = _dip(rowb)
    var columns = nb * n
    for k in range(steps):  # driver-loop: over the factorization's steps
        var chunks = nb * _chunks(m - k)
        ctx.enqueue_function[lur_chunk_kernel[W]](a, best, row, Int64(m), Int64(n), Int64(k), Int64(most), Int64(chunks),
                                                  grid_dim=_grid(chunks), block_dim=LUR_TPB)
        ctx.enqueue_function[lur_fold_kernel[W]](best, row, p, Int64(m), Int64(n), Int64(k), Int64(most), Int64(nb),
                                                 grid_dim=_grid(nb), block_dim=LUR_TPB)
        ctx.enqueue_function[lur_swap_kernel[W]](a, p, info, scal, Int64(m), Int64(n), Int64(k), Int64(columns),
                                                 grid_dim=_grid(columns), block_dim=LUR_TPB)
        var rows = nb * (m - k - 1)
        if rows > 0:
            ctx.enqueue_function[lur_l_kernel[W]](a, scal, Int64(m), Int64(n), Int64(k), Int64(rows),
                                                  grid_dim=_grid(rows), block_dim=LUR_TPB)
        var owed = rows * (n - k - 1)
        if owed > 0:
            ctx.enqueue_function[lur_update_kernel[W]](a, scal, Int64(m), Int64(n), Int64(k), Int64(owed),
                                                       grid_dim=_grid(owed), block_dim=LUR_TPB)
    ctx.enqueue_function[lur_finish_kernel[W]](a, Int64(total), grid_dim=_grid(total), block_dim=LUR_TPB)
    hold_f.append(infob^)
    hold_f.append(scalb^)
    hold_f.append(bestb^)
    hold_i.append(rowb^)


def lur_order_kernel(piv: I32Ptr, order: I32Ptr, rows: I32Ptr, m: Int64, steps: Int64, nb: Int64):
    """One thread per matrix: its interchanges are a chain."""
    var b = _gid()
    if b < Int(nb):
        lur_order_unit(piv.unsafe_offset(b * Int(steps)), order.unsafe_offset(b * Int(m)), rows.unsafe_offset(b * Int(m)), Int(m), Int(steps))


def lur_l_part_kernel(f: F32Ptr, rows: I32Ptr, dst: F32Ptr, m: Int64, n: Int64, permute: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var steps = min(Int(m), Int(n))
        var row = t // steps
        var b = row // Int(m)
        var j = t - row * steps
        var from_row = Int(rows.unsafe_load(row)) if permute != 0 else row - b * Int(m)
        lur_l_unit(f.unsafe_offset(b * Int(m) * Int(n)), from_row, Int(n), steps, j, j + 1, dst.unsafe_offset(row * steps))


def lur_u_part_kernel(f: F32Ptr, dst: F32Ptr, m: Int64, n: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var steps = min(Int(m), Int(n))
        var row = t // Int(n)
        var b = row // steps
        var j = t - row * Int(n)
        lur_u_unit(f.unsafe_offset(b * Int(m) * Int(n)), row - b * steps, Int(n), j, j + 1, dst.unsafe_offset(row * Int(n)))


def lur_p_part_kernel(rows: I32Ptr, dst: F32Ptr, m: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var row = t // Int(m)
        lur_p_unit(Int(rows.unsafe_load(row)), t - row * Int(m), t - row * Int(m) + 1, dst.unsafe_offset(row * Int(m)))


def lur_split_launches(ctx: DeviceContext, f: F32Ptr, piv: I32Ptr, nb: Int, m: Int, n: Int, permute: Bool, want: Int,
                       l_out: F32Ptr, u_out: F32Ptr, p_out: F32Ptr, mut hold_f: List[DeviceBuffer[DType.float32]],
                       mut hold_i: List[DeviceBuffer[DType.int32]], there: Bool = False) raises:
    """linalg.lu's answers of the nb factors at `f`, with their row exchanges at `piv` (both on the device), laid out there and
    copied down into the caller's words, or with `there` written where those lie on the device: L, U and what `want` (LUR_P_*)
    names. Enqueued: the buffers go into the holds, which the caller names after its wait."""
    var steps = min(m, n)
    var orderb = ctx.enqueue_create_buffer[DType.int32](nb * m)
    # (the row numbers are an answer of their own only for LUR_P_ROWS)
    var rowsb = answer_words[DType.int32](ctx, Int(p_out), nb * m, there and want == LUR_P_ROWS)
    var lb = answer_words[DType.float32](ctx, Int(l_out), nb * m * steps, there)
    var ub = answer_words[DType.float32](ctx, Int(u_out), nb * steps * n, there)
    var rows = _dip(rowsb)
    ctx.enqueue_function[lur_order_kernel](piv, _dip(orderb), rows, Int64(m), Int64(steps), Int64(nb),
                                           grid_dim=_grid(nb), block_dim=LUR_TPB)
    ctx.enqueue_function[lur_l_part_kernel](f, rows, _dfp(lb), Int64(m), Int64(n), Int64(1 if permute else 0),
                                            Int64(nb * m * steps), grid_dim=_grid(nb * m * steps), block_dim=LUR_TPB)
    ctx.enqueue_function[lur_u_part_kernel](f, _dfp(ub), Int64(m), Int64(n), Int64(nb * steps * n),
                                            grid_dim=_grid(nb * steps * n), block_dim=LUR_TPB)
    answer_land[DType.float32](ctx, lb, Int(l_out), nb * m * steps, there, MEMBER_F32)
    answer_land[DType.float32](ctx, ub, Int(u_out), nb * steps * n, there, MEMBER_F32)
    if want == LUR_P_ROWS:
        answer_land[DType.int32](ctx, rowsb, Int(p_out), nb * m, there, MEMBER_I32)
    elif want == LUR_P_ONES:
        var words = nb * m * m
        var wb = answer_words[DType.float32](ctx, Int(p_out), words, there)
        ctx.enqueue_function[lur_p_part_kernel](rows, _dfp(wb), Int64(m), Int64(words), grid_dim=_grid(words),
                                                block_dim=LUR_TPB)
        answer_land[DType.float32](ctx, wb, Int(p_out), words, there, MEMBER_F32)
        hold_f.append(wb^)
    hold_i.append(orderb^)
    hold_i.append(rowsb^)
    hold_f.append(lb^)
    hold_f.append(ub^)


def lur_l_on_device(ctx: DeviceContext, source: DeviceBuffer[DType.float32], target: DeviceBuffer[DType.float32], m: Int,
                    n: Int) raises:
    """target's first m n words = P L (`permute`, n <= m) of the m x n matrix source begins with, factored on the device; the
    row order and L by `lur_split_launches`' two kernels. Waits once, for its scratch; nothing crosses to the host."""
    var total = m * n
    var hold_f = List[DeviceBuffer[DType.float32]]()
    var hold_i = List[DeviceBuffer[DType.int32]]()
    var ab = ctx.enqueue_create_buffer[DType.float32](total)
    ctx.enqueue_copy(dst_buf=ab, src_buf=source.create_sub_buffer[DType.float32](0, total))
    var pb = ctx.enqueue_create_buffer[DType.int32](n)
    var orderb = ctx.enqueue_create_buffer[DType.int32](m)
    var rowsb = ctx.enqueue_create_buffer[DType.int32](m)
    _factor_launches(ctx, _dfp(ab), pb, 1, m, n, hold_f, hold_i)
    ctx.enqueue_function[lur_order_kernel](_dip(pb), _dip(orderb), _dip(rowsb), Int64(m), Int64(n), Int64(1),
                                           grid_dim=1, block_dim=LUR_TPB)
    ctx.enqueue_function[lur_l_part_kernel](_dfp(ab), _dip(rowsb), _dfp(target), Int64(m), Int64(n), Int64(1),
                                            Int64(total), grid_dim=_grid(total), block_dim=LUR_TPB)
    ctx.synchronize()
    # every buffer is read by the queued launches above: named past the drain
    _ = ab^
    _ = pb^
    _ = orderb^
    _ = rowsb^
    _ = hold_f^
    _ = hold_i^


def lur_lu_device(src: F32Ptr, nb: Int, m: Int, n: Int, permute: Bool, want: Int, l_out: F32Ptr, u_out: F32Ptr,
                  p_out: F32Ptr, there: Bool = False) raises:
    """linalg.lu's answers of the nb rectangular matrices at `src`: up once, factored and split on the GPU, down once. With
    `there` `src` and the answers are device memory: one device copy (the factor works in place), and nothing crosses."""
    var ctx = process_ctx[XDECOMP_CTX_SLOT]()
    var hold_f = List[DeviceBuffer[DType.float32]]()
    var hold_i = List[DeviceBuffer[DType.int32]]()
    var ab = ctx.enqueue_create_buffer[DType.float32](nb * m * n)
    if there:
        var source = device_view[DType.float32](ctx, Int(src), nb * m * n)
        ctx.enqueue_copy(dst_buf=ab, src_buf=source)
        hold_f.append(source^)
    else:
        ctx.enqueue_copy(dst_buf=ab, src_ptr=src)
    var pb = ctx.enqueue_create_buffer[DType.int32](nb * min(m, n))
    _factor_launches(ctx, _dfp(ab), pb, nb, m, n, hold_f, hold_i)
    lur_split_launches(ctx, _dfp(ab), _dip(pb), nb, m, n, permute, want, l_out, u_out, p_out, hold_f, hold_i, there)
    ctx.synchronize()
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = ab^
    _ = pb^
    _ = hold_f^
    _ = hold_i^
