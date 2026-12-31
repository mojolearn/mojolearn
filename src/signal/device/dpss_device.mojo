# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Slepian tapers on the device (lane new-signal, 2026-12-06): signal/dpss.mojo's units, one per thread; the
host column is signal/host/dpss_host.mojo (the same units, the same words).

  dpss_de_kernel         one thread per point (the design's T as two arrays, core/tridiag64.mojo's form)
  dpss_eig_kernel        one thread per taper (bisection)
  dpss_vec_kernel        one thread per taper (inverse iteration; its workspace a device buffer the launch sizes,
                         never the thread's frame: AGENTS.md part 6)
  dpss_lag_kernel        one thread per (taper, lag) word; dpss_ratio_kernel one per taper
  dpss_max_kernel        one block (the max of every word: strided, then a shared-memory tree; exact in any order)
  dpss_corr_kernel       one thread (the correction's ascending sum of the M / 2 + 1 terms)
  dpss_term_kernel       one thread per 'subsample' term
  dpss_out_kernel        one thread per output word
`dpss_device_into` leaves the tapers (and ratios) in device buffers for the multitaper estimators (no download);
`dpss_run_device` downloads them for get_window / windows.dpss, or leaves them in the answer's own device words. No module state beyond the caller's context."""
from std.memory import stack_allocation
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from core.d64_words import D64, D64_ONE, dgt
from core.device_lent import answer_land, answer_words
from core.fn_entry_kit import FN_F64
from signal.design_words import DW
from signal.dpss import (
    DPSS_NORM_L2, DPSS_NORM_SUBSAMPLE, DPSS_WS_PER_POINT, dpss_extended, dpss_cosw, dpss_de_unit, dpss_eig_unit,
    dpss_vec_unit,
    dpss_lag_unit, dpss_ratio_unit, dpss_max_unit, dpss_subsample_term, dpss_correction, dpss_out_unit,
)

comptime _TPB = 256
#: dpss_max_kernel's one block (a power of two: the tree halves it)
comptime _MAX_TPB = 256


from core.launch_words import launch_tid as _tid


@always_inline
def _grid(total: Int) -> Int:
    return max((total + _TPB - 1) // _TPB, 1)


def dpss_de_kernel(m: Int32, cosw: UInt64, d: DW, e: DW):
    var t = _tid()
    if t < Int(m):
        dpss_de_unit(t, Int(m), cosw, d, e)


def dpss_eig_kernel(kmax: Int32, m: Int32, d: DW, e: DW, lam: DW):
    var k = _tid()
    if k < Int(kmax):
        lam[unsafe_offset=k] = dpss_eig_unit(k, Int(m), d, e)


def dpss_vec_kernel(kmax: Int32, m: Int32, d: DW, e: DW, lam: DW, ws: DW, tap: DW):
    var k = _tid()
    if k < Int(kmax):
        var mm = Int(m)
        dpss_vec_unit(k, mm, d, e, lam[unsafe_offset=k], ws.unsafe_offset(k * mm * DPSS_WS_PER_POINT), tap)


def dpss_lag_kernel(total: Int32, m: Int32, tap: DW, lags: DW):
    var e = _tid()
    if e < Int(total):
        var mm = Int(m)
        var k = e // mm
        lags[unsafe_offset=e] = dpss_lag_unit(k, e - k * mm, mm, tap)


def dpss_ratio_kernel(kmax: Int32, m: Int32, nw: UInt64, lags: DW, ratios: DW):
    var k = _tid()
    if k < Int(kmax):
        ratios[unsafe_offset=k] = dpss_ratio_unit(k, Int(m), nw, lags)


def dpss_max_kernel(kmax: Int32, m: Int32, tap: DW, scal: DW):
    """ONE BLOCK of _MAX_TPB threads: scal[0] = the largest word, dpss_max_unit's answer (a max is exact in any
    order: the same word as the host's scan). Each thread strides over the words, then a tree over the block in
    shared memory (care-signal: was one thread scanning every kmax x M word)."""
    var tid = Int(thread_idx.x)
    var total = Int(kmax) * Int(m)
    var best = tap[unsafe_offset=0]
    var i = tid
    while i < total:  # this thread's words
        if dgt(tap[unsafe_offset=i], best):
            best = tap[unsafe_offset=i]
        i += _MAX_TPB
    var sh = stack_allocation[_MAX_TPB, Scalar[DType.uint64], address_space = AddressSpace.SHARED]()
    sh[unsafe_offset=tid] = best
    barrier()
    var half = _MAX_TPB // 2
    while half > 0:  # the tree, every thread passing each barrier
        if tid < half and dgt(sh[unsafe_offset=tid + half], sh[unsafe_offset=tid]):
            sh[unsafe_offset=tid] = sh[unsafe_offset=tid + half]
        barrier()
        half //= 2
    if tid == 0:
        scal[unsafe_offset=0] = sh[unsafe_offset=0]


def dpss_term_kernel(nterm: Int32, m: Int32, tap: DW, scal: DW, terms: DW):
    var k = _tid()
    if k < Int(nterm):
        terms[unsafe_offset=k] = dpss_subsample_term(k, Int(m), tap, scal[unsafe_offset=0])


def dpss_corr_kernel(norm: Int32, m: Int32, nw: UInt64, terms: DW, scal: DW):
    """One thread: scal[1] = the norm's factor."""
    if _tid() == 0:
        scal[unsafe_offset=1] = dpss_correction(Int(norm), Int(m), nw, terms)


def dpss_out_kernel(words: Int32, length: Int32, m: Int32, tap: DW, norm: Int32, scal: DW, dst: DW):
    var e = _tid()
    if e < Int(words):
        var gmax = scal[unsafe_offset=0] if Int(norm) != DPSS_NORM_L2 else D64_ONE
        var corr = scal[unsafe_offset=1] if Int(norm) != DPSS_NORM_L2 else D64_ONE
        dst[unsafe_offset=e] = dpss_out_unit(e, Int(length), Int(m), tap, Int(norm), gmax, corr)


def dpss_ones_kernel(words: Int32, dst: DW):
    var e = _tid()
    if e < Int(words):
        dst[unsafe_offset=e] = D64_ONE


def dpss_device_into(ctx: DeviceContext, length: Int, nw: D64, kmax: Int, norm: Int, sym: Bool, want_ratios: Bool,
                     dst: DeviceBuffer[DType.uint64], ratios: DeviceBuffer[DType.uint64],
                     mut hold: List[DeviceBuffer[DType.uint64]]) raises:
    """The tapers into `dst` (kmax x length words) and, with `want_ratios`, the ratios into `ratios` (kmax words),
    in stream order on `ctx`; the workspaces go into `hold`, kept by the caller until its wait (nothing here waits)."""
    var dp = DW(unsafe_from_address=Int(dst.unsafe_ptr()))
    var rp = DW(unsafe_from_address=Int(ratios.unsafe_ptr()))
    if length <= 1:
        ctx.enqueue_function[dpss_ones_kernel](Int32(kmax * length), dp, grid_dim=_grid(kmax * length),
                                               block_dim=_TPB)
        if want_ratios:
            ctx.enqueue_function[dpss_ones_kernel](Int32(kmax), rp, grid_dim=_grid(kmax), block_dim=_TPB)
        return
    var m = dpss_extended(length, sym)
    var cosw = dpss_cosw(nw, m)
    var lam = ctx.enqueue_create_buffer[DType.uint64](kmax)
    var tap = ctx.enqueue_create_buffer[DType.uint64](kmax * m)
    var ws = ctx.enqueue_create_buffer[DType.uint64](kmax * m * DPSS_WS_PER_POINT)
    var scal = ctx.enqueue_create_buffer[DType.uint64](2)
    var nterm = m // 2 + 1
    var terms = ctx.enqueue_create_buffer[DType.uint64](nterm)
    var lp: DW = lam.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var tp: DW = tap.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var wp: DW = ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var sp: DW = scal.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var qp: DW = terms.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dbuf = ctx.enqueue_create_buffer[DType.uint64](m)
    var ebuf = ctx.enqueue_create_buffer[DType.uint64](m)
    var dq: DW = dbuf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var eq: DW = ebuf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[dpss_de_kernel](Int32(m), cosw, dq, eq, grid_dim=_grid(m), block_dim=_TPB)
    ctx.enqueue_function[dpss_eig_kernel](Int32(kmax), Int32(m), dq, eq, lp, grid_dim=_grid(kmax), block_dim=_TPB)
    ctx.enqueue_function[dpss_vec_kernel](Int32(kmax), Int32(m), dq, eq, lp, wp, tp, grid_dim=_grid(kmax),
                                          block_dim=_TPB)
    if want_ratios:
        var lags = ctx.enqueue_create_buffer[DType.uint64](kmax * m)
        var gp: DW = lags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[dpss_lag_kernel](Int32(kmax * m), Int32(m), tp, gp, grid_dim=_grid(kmax * m),
                                              block_dim=_TPB)
        ctx.enqueue_function[dpss_ratio_kernel](Int32(kmax), Int32(m), nw, gp, rp, grid_dim=_grid(kmax),
                                                block_dim=_TPB)
        hold.append(lags^)
    if norm != DPSS_NORM_L2:
        ctx.enqueue_function[dpss_max_kernel](Int32(kmax), Int32(m), tp, sp, grid_dim=1, block_dim=_MAX_TPB)
        if norm == DPSS_NORM_SUBSAMPLE and m % 2 == 0:
            ctx.enqueue_function[dpss_term_kernel](Int32(nterm), Int32(m), tp, sp, qp, grid_dim=_grid(nterm),
                                                   block_dim=_TPB)
        ctx.enqueue_function[dpss_corr_kernel](Int32(norm), Int32(m), nw, qp, sp, grid_dim=1, block_dim=1)
    var words = kmax * length
    ctx.enqueue_function[dpss_out_kernel](Int32(words), Int32(length), Int32(m), tp, Int32(norm), sp, dp,
                                          grid_dim=_grid(words), block_dim=_TPB)
    hold.append(lam^)
    hold.append(tap^)
    hold.append(ws^)
    hold.append(scal^)
    hold.append(terms^)
    hold.append(dbuf^)
    hold.append(ebuf^)


def dpss_run_device(ctx: DeviceContext, length: Int, nw: D64, kmax: Int, norm: Int, sym: Bool, want_ratios: Bool,
                    dst_addr: Int, ratios_addr: Int, there: Bool = False) raises:
    """get_window / windows.dpss on the device: the tapers (and ratios) into the caller's host words, one download
    each, one wait; `there`: both addresses are device memory, where the words are written and stay."""
    var words = kmax * length
    var gives_ratios = want_ratios and ratios_addr != 0
    var dst = answer_words[DType.uint64](ctx, dst_addr, words, there)
    var ratios = answer_words[DType.uint64](ctx, ratios_addr, kmax, there and gives_ratios)
    var hold = List[DeviceBuffer[DType.uint64]]()
    dpss_device_into(ctx, length, nw, kmax, norm, sym, want_ratios, dst, ratios, hold)
    answer_land(ctx, dst, dst_addr, words, there, FN_F64)
    if gives_ratios:
        answer_land(ctx, ratios, ratios_addr, kmax, there, FN_F64)
    ctx.synchronize()
    _ = hold^
    _ = dst^
    _ = ratios^
