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

No state: a second binary compiling this file holds nothing. The device context is linalg.eigh_tridiagonal's slot by
name (one context for the linalg functions of the decomposition unit)."""
from std.math import ceildiv
from std.memory import unsafe_memcpy
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from x_decomp.cells import (
    F32Ptr, I32Ptr, lu_diag, lu_finish_host, lu_l_elem, lu_result_word, lu_swap_elem, lu_update_elem, trsm_step,
)

#: rows of one pivot chunk: one thread's (or task's) serial scan
comptime LUR_CHUNK = 256
comptime LUR_TPB = 64
#: words of a matrix's step scratch: `lu_diag`'s pivot and flag
comptime LUR_SCAL = 2
#: decomposition/tridiag_fn_run.mojo TD_CTX_SLOT, restated (this stack module imports no family)
comptime _CTX_SLOT = ("MojolearnLinalgTridiagContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                      else "MojolearnLinalgTridiagContextFastV1")


@always_inline
def _chunks(rows: Int) -> Int:
    return (rows + LUR_CHUNK - 1) // LUR_CHUNK


@always_inline
def lur_chunk_unit(a: F32Ptr, best: F32Ptr, row: I32Ptr, m: Int, n: Int, k: Int, c: Int):
    """Chunk c of step k's pivot search: its largest |a[i, k]| and the lowest row that holds it."""
    var lo = k + c * LUR_CHUNK
    var top = abs(ftz(a.unsafe_load(lo * n + k)))
    var at = lo
    for i in range(lo + 1, min(lo + LUR_CHUNK, m)):
        var v = abs(ftz(a.unsafe_load(i * n + k)))
        if v > top:
            top = v
            at = i
    best.unsafe_store(c, top)
    row.unsafe_store(c, Int32(at))


@always_inline
def lur_fold_unit(best: F32Ptr, row: I32Ptr, piv: I32Ptr, m: Int, k: Int):
    """The chunks folded in row order: step k's pivot row."""
    var top = best.unsafe_load(0)
    var at = row.unsafe_load(0)
    for c in range(1, _chunks(m - k)):
        if best.unsafe_load(c) > top:
            top = best.unsafe_load(c)
            at = row.unsafe_load(c)
    piv.unsafe_store(k, at)


# ---------------------------------------------------------------- the host column


def _factor_host(a: F32Ptr, piv: I32Ptr, info: F32Ptr, scal: F32Ptr, best: F32Ptr, row: I32Ptr, m: Int, n: Int):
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
        if scal.unsafe_load(1) == Float32(0.0):
            continue  # an exactly zero pivot: the step eliminates nothing (`lu_diag`)

        def eliminate(t: Int) {imm a, imm scal, imm n, imm k}:
            var i = k + 1 + t
            lu_l_elem(a, scal, k, i, n)
            # `lu_update_elem`'s statement along the row, the multiplier read once
            var l = a.unsafe_load(i * n + k)
            for j in range(k + 1, n):  # parallel: this task's row
                a.unsafe_store(i * n + j, trsm_step(l, ftz(a.unsafe_load(k * n + j)), ftz(a.unsafe_load(i * n + j))))

        host_parallelize(eliminate, m - k - 1, (m - k - 1) * (n - k))
    lu_finish_host(a, m * n)


def lur_factor_host(src: F32Ptr, dst: F32Ptr, piv: I32Ptr, nb: Int, m: Int, n: Int):
    """dst = the factors of src (L below the diagonal, its ones not stored, U on and above), piv the min(m, n) row
    exchanges of each matrix."""
    var cells = m * n
    var steps = min(m, n)
    var most = _chunks(m)
    var infol = List[Float32](length=nb, fill=Float32(0.0))
    var scall = List[Float32](length=nb * LUR_SCAL, fill=Float32(0.0))
    var bestl = List[Float32](length=nb * most, fill=Float32(0.0))
    var rowl = List[Int32](length=nb * most, fill=Int32(0))
    var info = F32Ptr(unsafe_from_address=Int(infol.unsafe_ptr()))
    var scal = F32Ptr(unsafe_from_address=Int(scall.unsafe_ptr()))
    var best = F32Ptr(unsafe_from_address=Int(bestl.unsafe_ptr()))
    var row = I32Ptr(unsafe_from_address=Int(rowl.unsafe_ptr()))

    def matrix(b: Int) {imm src, imm dst, imm piv, imm info, imm scal, imm best, imm row, imm m, imm n, imm cells,
                        imm steps, imm most}:
        unsafe_memcpy(dest=dst + b * cells, src=src + b * cells, count=cells)
        _factor_host(dst + b * cells, piv + b * steps, info + b, scal + b * LUR_SCAL, best + b * most, row + b * most,
                     m, n)

    host_parallelize(matrix, nb, nb * cells * steps)
    _ = len(infol)  # every list is read through its pointer by the tasks above
    _ = len(scall)
    _ = len(bestl)
    _ = len(rowl)


# ---------------------------------------------------------------- the device column


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(count: Int) -> Int:
    return max(ceildiv(count, LUR_TPB), 1)


def lur_chunk_kernel(a: F32Ptr, best: F32Ptr, row: I32Ptr, m: Int64, n: Int64, k: Int64, most: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var each = _chunks(Int(m) - Int(k))
        var b = t // each
        lur_chunk_unit(a + b * Int(m) * Int(n), best + b * Int(most), row + b * Int(most), Int(m), Int(n), Int(k),
                       t - b * each)


def lur_fold_kernel(best: F32Ptr, row: I32Ptr, piv: I32Ptr, m: Int64, n: Int64, k: Int64, most: Int64, nb: Int64):
    var b = _gid()
    if b < Int(nb):
        lur_fold_unit(best + b * Int(most), row + b * Int(most), piv + b * min(Int(m), Int(n)), Int(m), Int(k))


def lur_swap_kernel(a: F32Ptr, piv: I32Ptr, info: F32Ptr, scal: F32Ptr, m: Int64, n: Int64, k: Int64, total: Int64):
    """The exchange of one column's two words; column k's thread then reads the pivot, which no other thread writes."""
    var t = _gid()
    if t < Int(total):
        var b = t // Int(n)
        var j = t - b * Int(n)
        var at = a + b * Int(m) * Int(n)
        lu_swap_elem(at, piv + b * min(Int(m), Int(n)), Int(k), j, Int(n))
        if j == Int(k):
            lu_diag(at, info + b, scal + b * LUR_SCAL, Int(k), Int(n))


def lur_l_kernel(a: F32Ptr, scal: F32Ptr, m: Int64, n: Int64, k: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var each = Int(m) - Int(k) - 1
        var b = t // each
        lu_l_elem(a + b * Int(m) * Int(n), scal + b * LUR_SCAL, Int(k), Int(k) + 1 + t - b * each, Int(n))


def lur_update_kernel(a: F32Ptr, scal: F32Ptr, m: Int64, n: Int64, k: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        var w = Int(n) - Int(k) - 1
        var each = (Int(m) - Int(k) - 1) * w
        var b = t // each
        var c = t - b * each
        lu_update_elem(a + b * Int(m) * Int(n), scal + b * LUR_SCAL, Int(k), Int(k) + 1 + c // w, Int(k) + 1 + c % w,
                       Int(n))


def lur_finish_kernel(a: F32Ptr, total: Int64):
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


def lur_factor_device(src: F32Ptr, dst: F32Ptr, piv: I32Ptr, nb: Int, m: Int, n: Int) raises:
    """`lur_factor_host` on this library's GPU (module note)."""
    var total = nb * m * n
    var steps = min(m, n)
    var most = _chunks(m)
    var ctx = process_ctx[_CTX_SLOT]()
    var ab = ctx.enqueue_create_buffer[DType.float32](total)
    ctx.enqueue_copy(dst_buf=ab, src_ptr=src)
    var pb = ctx.enqueue_create_buffer[DType.int32](nb * steps)
    var infob = ctx.enqueue_create_buffer[DType.float32](nb)
    infob.enqueue_fill(Float32(0.0))
    var scalb = ctx.enqueue_create_buffer[DType.float32](nb * LUR_SCAL)
    var bestb = ctx.enqueue_create_buffer[DType.float32](nb * most)
    var rowb = ctx.enqueue_create_buffer[DType.int32](nb * most)
    var a = _dfp(ab)
    var p = _dip(pb)
    var info = _dfp(infob)
    var scal = _dfp(scalb)
    var best = _dfp(bestb)
    var row = _dip(rowb)
    var columns = nb * n
    for k in range(steps):  # driver-loop: over the factorization's steps
        var chunks = nb * _chunks(m - k)
        ctx.enqueue_function[lur_chunk_kernel](a, best, row, Int64(m), Int64(n), Int64(k), Int64(most), Int64(chunks),
                                               grid_dim=_grid(chunks), block_dim=LUR_TPB)
        ctx.enqueue_function[lur_fold_kernel](best, row, p, Int64(m), Int64(n), Int64(k), Int64(most), Int64(nb),
                                              grid_dim=_grid(nb), block_dim=LUR_TPB)
        ctx.enqueue_function[lur_swap_kernel](a, p, info, scal, Int64(m), Int64(n), Int64(k), Int64(columns),
                                              grid_dim=_grid(columns), block_dim=LUR_TPB)
        var rows = nb * (m - k - 1)
        if rows > 0:
            ctx.enqueue_function[lur_l_kernel](a, scal, Int64(m), Int64(n), Int64(k), Int64(rows),
                                               grid_dim=_grid(rows), block_dim=LUR_TPB)
        var owed = rows * (n - k - 1)
        if owed > 0:
            ctx.enqueue_function[lur_update_kernel](a, scal, Int64(m), Int64(n), Int64(k), Int64(owed),
                                                    grid_dim=_grid(owed), block_dim=LUR_TPB)
    ctx.enqueue_function[lur_finish_kernel](a, Int64(total), grid_dim=_grid(total), block_dim=LUR_TPB)
    ctx.enqueue_copy(dst_ptr=dst, src_buf=ab)
    ctx.enqueue_copy(dst_ptr=piv, src_buf=pb)
    ctx.synchronize()
    # every buffer is read by the queued launches and copies above: named past the drain
    _ = ab^
    _ = pb^
    _ = infob^
    _ = scalb^
    _ = bestb^
    _ = rowb^
