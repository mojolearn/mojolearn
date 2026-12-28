# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""nnls WITH NO MORE ROWS THAN COLUMNS, ON THE DEVICE (lane w749b, 2026-12-23; AGENTS.md part 2 "a GPU request is
never silently served on the CPU"). A problem with more rows than columns is reduced once by a QR factorization
(`nnls_device_reduce`, called by optimize/lsq_body.mojo `nnls_reduce`); one with m <= n rows has nothing to reduce:
its unknowns are the n columns. Lawson and Hanson's active-set loop (optimize/lsq_body.mojo `nnls_wide`, driver code
over the unknowns) asks the data four things, and each is answered here with A (m x n) resident for the whole solve:

  nnls_device_norms     the columns' norms, one thread a column (optimize/lsq_cells.mojo `nnls_column_norm`)
  nnls_device_dual      the residual b - A x over the passive columns, one thread a row (`nnls_row_residual`), then
                        the dual A^T r, one thread a column (`nnls_column_dual`); the n words of the dual come home
  nnls_device_passive   the passive set's system [A_P | b] gathered one thread a row (`nnls_gather_row`) and
                        factored by the tree's Householder QR on this context (x_decomp/householder_qr.mojo
                        `qr_factor`): its (k + 1) x (k + 1) triangle comes home, k the passive set's size
  nnls_device_residual  the final residual, m words

The host twin is optimize/lsq_body.mojo's `_nnls_*_host` (the same cells in the same order, `host_qr_factor` for the
factorization), so a CPU library and a GPU library write the same words. ONE CONTEXT, the linalg binding's
(optimize/lsq_device.mojo's note). A and b are uploaded once (`nnls_device_open`); a call uploads the passive set's
numbers and values (at most m of each).
"""
from std.math import ceildiv
from max.gpu.host import DeviceBuffer, DeviceContext

from optimize.device import _up_i32
from optimize.linalg_body import PF, PI
from optimize.lsq_cells import (
    NNLS_SIZE_PART, nnls_column_norm, nnls_row_residual, nnls_column_dual, nnls_gather_row, nnls_size_part,
)
from optimize.lsq_device import LSQ_TPB, _ctx, _gid, _grid, _up
from x_decomp.householder_qr import qr_factor, QR_SLICE_ROWS_PER_COL
from x_decomp.linalg_public_device import _download

#: `NnlsDevice.held`'s buffers
comptime _B_A = 0
comptime _B_B = 1
comptime _B_R = 2
comptime _B_W = 3
# the passive system's three, made at the first solve and kept (`_passive_room`)
comptime _B_ROWS = 4
comptime _B_QR = 5
comptime _B_TRI = 6


# ---------------------------------------------------------------------------------------------------- kernels


def nnls_norms_kernel(A: PF, dst: PF, m_in: Int32, n_in: Int32):
    """Thread j: |A_j|."""
    var j = _gid()
    if j >= Int(n_in):
        return
    dst[unsafe_offset=j] = nnls_column_norm(A, j, Int(m_in), Int(n_in))


def nnls_residual_kernel(A: PF, b: PF, passive: PI, xp: PF, r: PF, k_in: Int32, m_in: Int32, n_in: Int32):
    """Thread i: (b - A x)_i over the passive columns."""
    var i = _gid()
    if i >= Int(m_in):
        return
    r[unsafe_offset=i] = nnls_row_residual(A, b, passive, xp, Int(k_in), i, Int(n_in))


def nnls_dual_kernel(A: PF, r: PF, w: PF, m_in: Int32, n_in: Int32):
    """Thread j: (A^T r)_j."""
    var j = _gid()
    if j >= Int(n_in):
        return
    w[unsafe_offset=j] = nnls_column_dual(A, r, j, Int(m_in), Int(n_in))


def nnls_gather_kernel(A: PF, b: PF, passive: PI, rows: PF, k_in: Int32, m_in: Int32, n_in: Int32, tall_in: Int32):
    """Thread i < tall: row i of [A_P | b], the zero row past A's last included when tall is m + 1 (lsq_cells.mojo
    `nnls_gather_row`)."""
    var i = _gid()
    if i >= Int(tall_in):
        return
    var k = Int(k_in)
    nnls_gather_row(A, b, passive, k, i, Int(m_in), Int(n_in), rows.unsafe_offset(i * (k + 1)))


# ---------------------------------------------------------------------------------------------------- the solve's words


struct NnlsDevice(Movable):
    """One solve's words on the device: A, b, the residual, the dual and the passive system's. Empty until
    `nnls_device_open`, and for the whole solve in a CPU library."""

    var held: List[DeviceBuffer[DType.float32]]
    var m: Int
    var n: Int
    var room: Int  # the most columns the passive system's buffers take (0: not made yet)

    def __init__(out self):
        self.held = List[DeviceBuffer[DType.float32]]()
        self.m = 0
        self.n = 0
        self.room = 0


def nnls_size_kernel(b: PF, parts: PF, count: Int64, m: Int64):
    """Thread t: part t of the squares of b (optimize/lsq_cells.mojo `nnls_size_part`)."""
    var t = _gid()
    if t < Int(count):
        parts[unsafe_offset=t] = nnls_size_part(b, t, Int(m))


def nnls_device_size(b_at: Int, m: Int) raises -> List[Float32]:
    """The parts of |b|^2 of the m words lent at device `b_at` (lane w922), one word a NNLS_SIZE_PART of them."""
    var ctx = _ctx()
    var count = ceildiv(m, NNLS_SIZE_PART)
    var db = _up(ctx, b_at, m, True)
    var dn = ctx.enqueue_create_buffer[DType.float32](count)
    ctx.enqueue_function[nnls_size_kernel](db.unsafe_ptr(), dn.unsafe_ptr(), Int64(count), Int64(m),
                                           grid_dim=(_grid(count), 1, 1), block_dim=(LSQ_TPB, 1, 1))
    var parts = _download(ctx, dn, count)
    _ = db^
    _ = dn^
    return parts^


def nnls_device_open(mut dev: NnlsDevice, a_at: Int, b_at: Int, m: Int, n: Int, a_lent: Bool = False,
                     b_lent: Bool = False) raises:
    """A (m x n row major at a_at) and b (m words at b_at) uploaded once, or read where they lie on the device (`a_lent`,
    `b_lent`; no launch writes them); the residual's and the dual's words."""
    var ctx = _ctx()
    dev.held.append(_up(ctx, a_at, m * n, a_lent))
    dev.held.append(_up(ctx, b_at, m, b_lent))
    dev.held.append(ctx.enqueue_create_buffer[DType.float32](m))
    dev.held.append(ctx.enqueue_create_buffer[DType.float32](n))
    ctx.synchronize()
    dev.m = m
    dev.n = n


def nnls_device_close(mut dev: NnlsDevice) raises:
    """The solve's words freed, and the frees drained on the context."""
    if len(dev.held) == 0:
        return
    var ctx = _ctx()
    dev.held = List[DeviceBuffer[DType.float32]]()
    dev.room = 0
    ctx.synchronize()


def nnls_device_norms(mut dev: NnlsDevice) raises -> List[Float32]:
    """The n columns' norms (module note)."""
    var ctx = _ctx()
    var da = dev.held[_B_A].copy()
    var dw = dev.held[_B_W].copy()
    ctx.enqueue_function[nnls_norms_kernel](da.unsafe_ptr(), dw.unsafe_ptr(), Int32(dev.m), Int32(dev.n),
                                            grid_dim=(_grid(dev.n), 1, 1), block_dim=(LSQ_TPB, 1, 1))
    var norms = _download(ctx, dw, dev.n)
    _ = da^
    _ = dw^
    return norms^


def _passive_up(ctx: DeviceContext, passive: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    """The passive columns' numbers on the device (one word, never read, for an empty set)."""
    if len(passive) == 0:
        var none = List[Int32](length=1, fill=Int32(0))
        var stand_in = _up_i32(ctx, none)
        _ = len(none)
        return stand_in^
    return _up_i32(ctx, passive)


def nnls_device_dual(mut dev: NnlsDevice, passive: List[Int32], xp: List[Float32]) raises -> List[Float32]:
    """A^T (b - A x), n words, x the passive columns' values xp (module note): two launches and one wait, the dual's
    download."""
    var ctx = _ctx()
    var k = len(passive)
    var da = dev.held[_B_A].copy()
    var db = dev.held[_B_B].copy()
    var dr = dev.held[_B_R].copy()
    var dw = dev.held[_B_W].copy()
    var dp = _passive_up(ctx, passive)
    var dxp = _up(ctx, Int(xp.unsafe_ptr()), k)
    ctx.enqueue_function[nnls_residual_kernel](
        da.unsafe_ptr(), db.unsafe_ptr(), dp.unsafe_ptr(), dxp.unsafe_ptr(), dr.unsafe_ptr(), Int32(k), Int32(dev.m),
        Int32(dev.n), grid_dim=(_grid(dev.m), 1, 1), block_dim=(LSQ_TPB, 1, 1))
    ctx.enqueue_function[nnls_dual_kernel](da.unsafe_ptr(), dr.unsafe_ptr(), dw.unsafe_ptr(), Int32(dev.m),
                                           Int32(dev.n), grid_dim=(_grid(dev.n), 1, 1), block_dim=(LSQ_TPB, 1, 1))
    var w = _download(ctx, dw, dev.n)  # waits: both launches have read their buffers
    _ = da^
    _ = db^
    _ = dr^
    _ = dw^
    _ = dp^
    _ = dxp^
    _ = len(xp)
    return w^


def nnls_device_residual(mut dev: NnlsDevice, passive: List[Int32], xp: List[Float32]) raises -> List[Float32]:
    """b - A x, m words (module note)."""
    var ctx = _ctx()
    var k = len(passive)
    var da = dev.held[_B_A].copy()
    var db = dev.held[_B_B].copy()
    var dr = dev.held[_B_R].copy()
    var dp = _passive_up(ctx, passive)
    var dxp = _up(ctx, Int(xp.unsafe_ptr()), k)
    ctx.enqueue_function[nnls_residual_kernel](
        da.unsafe_ptr(), db.unsafe_ptr(), dp.unsafe_ptr(), dxp.unsafe_ptr(), dr.unsafe_ptr(), Int32(k), Int32(dev.m),
        Int32(dev.n), grid_dim=(_grid(dev.m), 1, 1), block_dim=(LSQ_TPB, 1, 1))
    var r = _download(ctx, dr, dev.m)  # waits
    _ = da^
    _ = db^
    _ = dr^
    _ = dp^
    _ = dxp^
    _ = len(xp)
    return r^


def _passive_room(ctx: DeviceContext, mut dev: NnlsDevice, wide: Int) raises:
    """The passive system's three buffers with room for `wide` columns: made at the first solve, doubled when a set
    outgrows them (the last call's download has waited, so nothing queued reads the old ones), kept otherwise. The
    QR's scratch: s wide^2 words for s slices, and it cuts s > 1 of them only of tall >= s QR_SLICE_ROWS_PER_COL wide
    rows, so at most tall wide / QR_SLICE_ROWS_PER_COL."""
    if wide <= dev.room:
        return
    var tall = dev.m + 1
    var most = max(wide, min(2 * wide, min(dev.m, dev.n) + 1))
    while len(dev.held) > _B_ROWS:  # small-loop(the three buffers)
        _ = dev.held.pop()
    dev.held.append(ctx.enqueue_create_buffer[DType.float32](tall * most))
    dev.held.append(ctx.enqueue_create_buffer[DType.float32](max(tall * most // QR_SLICE_ROWS_PER_COL, 1)))
    dev.held.append(ctx.enqueue_create_buffer[DType.float32](most * most))
    dev.room = most


def nnls_device_passive(mut dev: NnlsDevice, passive: List[Int32], zero_row: Bool = True) raises -> List[Float32]:
    """R of the QR of the passive set's [A_P | b], (k + 1) x (k + 1) row major (module note), with its zero row unless
    the system is tall without it (`zero_row` False: k < m)."""
    var ctx = _ctx()
    var k = len(passive)
    var wide = k + 1
    var tall = dev.m + 1 if zero_row else dev.m
    _passive_room(ctx, dev, wide)
    var da = dev.held[_B_A].copy()
    var db = dev.held[_B_B].copy()
    var rows = dev.held[_B_ROWS].copy()
    var scratch = dev.held[_B_QR].copy()
    var dr = dev.held[_B_TRI].copy()
    var dp = _passive_up(ctx, passive)
    ctx.enqueue_function[nnls_gather_kernel](
        da.unsafe_ptr(), db.unsafe_ptr(), dp.unsafe_ptr(), rows.unsafe_ptr(), Int32(k), Int32(dev.m), Int32(dev.n),
        Int32(tall), grid_dim=(_grid(tall), 1, 1), block_dim=(LSQ_TPB, 1, 1))
    _ = qr_factor(ctx, rows, scratch, dr, tall, wide)
    var r = _download(ctx, dr, wide * wide)
    _ = da^
    _ = db^
    _ = dp^
    _ = rows^
    _ = scratch^
    _ = dr^
    return r^


def nnls_device_reduce(a_at: Int, b_at: Int, m: Int, n: Int, a_lent: Bool, b_lent: Bool) raises -> List[Float32]:
    """R of the QR of the tall [A | b] (m > n), (n + 1) x (n + 1) row major: every column gathered beside b on the
    device from the two uploads (optimize/lsq_fn_entry.mojo `_nnls_tall`'s note)."""
    var every = List[Int32](capacity=n)
    for j in range(n):  # small-loop(over the unknowns)
        every.append(Int32(j))
    var dev = NnlsDevice()
    var r = List[Float32]()
    try:
        nnls_device_open(dev, a_at, b_at, m, n, a_lent, b_lent)
        r = nnls_device_passive(dev, every, False)
    finally:
        nnls_device_close(dev)
    return r^
