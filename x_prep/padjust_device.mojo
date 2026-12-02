# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of the multiple-testing corrections (lane gpu-owed, 2026-12-02): SC_OP_PADJUST
(`false_discovery_control`) and SC_OP_MULTITEST (`multipletests`) of the x_prep scorecard table, run by
x_prep/scorecard_device.mojo's entry on the x_prep image's context. The arithmetic is core/padjust_words.mojo's units
over float64 words (soft binary64 in a kernel), the host column's bodies (x_prep/host/padjust_host.mojo), so every
column writes the same words.

ONE UPLOAD, ONE DOWNLOAD. The p-values go up once; every stage runs in stream order; the results come down once.
  one wide set     (multipletests; false_discovery_control below PADJ_SPLIT_SETS sets, a driver loop over those few
                   sets) gather (one thread per value), the sort (core/device_sort64.mojo: (key, index) radix order,
                   the host sort's order), the placement (one per position), the forms (one per position), each
                   chunk's extremum (one per chunk), the chunks' starts (one thread over m / PJ_CHUNK words), each
                   chunk's scan (one per chunk), the scatter (one per value, a binary search)
  many sets        (false_discovery_control from PADJ_SPLIT_SETS sets) one set per thread (`pj_set_serial`: its
                   gather, merge sort, step and scatter over a device workspace slice)
  multipletests    hommel's c (one thread per mm) and fold (one per position); the step decisions one thread (serial
                   by nature: a step-up / step-down over one set); the status word comes down with the results
No module state beyond the x_prep context."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from x_prep.store_slot import x_prep_ctx
from core.device_sort64 import device_sort_ids64
from core.d64_words import D64_ZERO, dadd
from core.padjust_words import (
    PW, PB, MT_HOMMEL, pj_chunks, pj_form_unit, pj_extremum_unit, pj_starts, pj_scan_unit,
    pj_last_at, pj_set_serial, pj_set_words, pj_down, pj_positionless, mt_hommel_c_unit, mt_hommel_fold_unit,
    mt_sorted_words,
)

comptime PJ_TPB = 256
#: the host column's split (x_prep/host/padjust_host.mojo PADJ_SPLIT_SETS)
comptime PADJ_SPLIT_SETS_DEVICE = 8

comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _I64P = MutPointer[Int64, MutAnyOrigin]


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(total: Int) -> Int:
    return max((total + PJ_TPB - 1) // PJ_TPB, 1)


# ---------------------------------------------------------------- kernels (one thread per unit)


def k_pj_gather(src: PW, stride: Int32, m: Int32, vals: PW):
    """One thread per value: the set's p-values, -0 read as +0."""
    var i = _tid()
    if i < Int(m):
        vals[i] = dadd(src[i * Int(stride)], D64_ZERO)


def k_pj_place(vals: PW, ids: _U32P, m: Int32, srt: PW):
    """One thread per sorted position: the value the sort put there."""
    var l = _tid()
    if l < Int(m):
        srt[l] = vals[Int(ids[l])]


def k_pj_form(srt: PW, m: Int32, method: Int32, cm: UInt64, q: PW):
    var l = _tid()
    if l < Int(m):
        pj_form_unit(l, srt, Int(m), Int(method), cm, q)


def k_pj_extremum(m: Int32, nc: Int32, q: PW, ext: PW, down: Int32):
    var c = _tid()
    if c < Int(nc):
        pj_extremum_unit(c, Int(m), q, ext, down != 0)


def k_pj_starts(nc: Int32, ext: PW, starts: PW, down: Int32):
    """One thread: the chunks' starts (a pass over m / PJ_CHUNK words)."""
    if _tid() == 0:
        pj_starts(Int(nc), ext, starts, down != 0)


def k_pj_scan(m: Int32, nc: Int32, q: PW, starts: PW, down: Int32):
    var c = _tid()
    if c < Int(nc):
        pj_scan_unit(c, Int(m), q, starts, down != 0)


def k_pj_scatter(vals: PW, srt: PW, m: Int32, sorted_in: Int32, q: PW, dst: PW, dstride: Int32):
    """One thread per value: its run's corrected value (its own position when the set is in sorted order)."""
    var i = _tid()
    if i < Int(m):
        var at = i if sorted_in != 0 else pj_last_at(srt, Int(m), vals[i])
        dst[i * Int(dstride)] = q[at]


def k_pj_sets(src: PW, si: Int32, sc: Int32, m: Int32, d: Int32, method: Int32, cm: UInt64, dst: PW, work: PW):
    """One thread per set: the whole set (`pj_set_serial`) over its workspace slice."""
    var c = _tid()
    if c < Int(d):
        var mm = Int(m)
        pj_set_serial(src + c * Int(sc), Int(si), mm, Int(method), cm, dst + c * Int(sc), Int(si),
                      work + c * pj_set_words(mm))


def k_mt_hommel_c(srt: PW, m: Int32, cim: PW):
    """One thread per mm = 2 .. m."""
    var u = _tid()
    if u < Int(m) - 1:
        mt_hommel_c_unit(u + 2, srt, Int(m), cim)


def k_mt_hommel_fold(srt: PW, m: Int32, cim: PW, q: PW):
    var l = _tid()
    if l < Int(m):
        mt_hommel_fold_unit(l, srt, Int(m), cim, q)


def k_mt_sorted(srt: PW, m: Int32, method: Int32, alpha: UInt64, maxiter: Int32, cm: UInt64, sidak: UInt64,
                bonf: UInt64, q: PW, rej: PB, status: _I64P):
    """One thread: multipletests' step decisions and corrected values on the sorted set (serial by nature)."""
    if _tid() == 0:
        status[0] = Int64(mt_sorted_words(srt, Int(m), Int(method), alpha, Int(maxiter), cm, sidak, bonf, q, rej))


def k_mt_scatter(vals: PW, srt: PW, m: Int32, sorted_in: Int32, q: PW, rej: PB, dst: PW, mask: PB):
    var i = _tid()
    if i < Int(m):
        var at = i if sorted_in != 0 else pj_last_at(srt, Int(m), vals[i])
        dst[i] = q[at]
        mask[i] = rej[at]


# ---------------------------------------------------------------- one wide set on the device


def _sorted_set(ctx: DeviceContext, src: PW, stride: Int, m: Int, mut vals: DeviceBuffer[DType.uint64],
                mut srt: DeviceBuffer[DType.uint64], sort: Bool) raises:
    """The gather into `vals`, then (when `sort`) the radix order and the placement into `srt`."""
    ctx.enqueue_function[k_pj_gather](src, Int32(stride), Int32(m), vals.unsafe_ptr(), grid_dim=_grid(m),
                                      block_dim=PJ_TPB)
    if not sort:
        return
    var ids = ctx.enqueue_create_buffer[DType.uint32](max(m, 1))
    device_sort_ids64(ctx, vals, m, ids)
    ctx.enqueue_function[k_pj_place](vals.unsafe_ptr(), ids.unsafe_ptr(), Int32(m), srt.unsafe_ptr(),
                                     grid_dim=_grid(m), block_dim=PJ_TPB)
    ctx.synchronize()
    _ = ids^


def _wide_set(ctx: DeviceContext, src: PW, stride: Int, m: Int, method: Int, cm: UInt64, dst: PW, dstride: Int) raises:
    """One set of false_discovery_control across the device (the host's ONE WIDE SET stages)."""
    var vals = ctx.enqueue_create_buffer[DType.uint64](max(m, 1))
    var srt = ctx.enqueue_create_buffer[DType.uint64](max(m, 1))
    var q = ctx.enqueue_create_buffer[DType.uint64](max(m, 1))
    var positionless = pj_positionless(method)
    _sorted_set(ctx, src, stride, m, vals, srt, not positionless)
    var sp: PW = srt.unsafe_ptr()
    if positionless:
        sp = vals.unsafe_ptr()
    ctx.enqueue_function[k_pj_form](sp, Int32(m), Int32(method), cm, q.unsafe_ptr(), grid_dim=_grid(m),
                                    block_dim=PJ_TPB)
    var nc = pj_chunks(m)
    var ext = ctx.enqueue_create_buffer[DType.uint64](nc)
    var starts = ctx.enqueue_create_buffer[DType.uint64](nc)
    if not positionless:
        var down = Int32(1 if pj_down(method) else 0)
        ctx.enqueue_function[k_pj_extremum](Int32(m), Int32(nc), q.unsafe_ptr(), ext.unsafe_ptr(), down,
                                            grid_dim=_grid(nc), block_dim=PJ_TPB)
        ctx.enqueue_function[k_pj_starts](Int32(nc), ext.unsafe_ptr(), starts.unsafe_ptr(), down, grid_dim=1,
                                          block_dim=1)
        ctx.enqueue_function[k_pj_scan](Int32(m), Int32(nc), q.unsafe_ptr(), starts.unsafe_ptr(), down,
                                        grid_dim=_grid(nc), block_dim=PJ_TPB)
    ctx.enqueue_function[k_pj_scatter](vals.unsafe_ptr(), sp, Int32(m), Int32(1 if positionless else 0),
                                       q.unsafe_ptr(), dst, Int32(dstride), grid_dim=_grid(m), block_dim=PJ_TPB)
    ctx.synchronize()
    _ = vals^
    _ = srt^
    _ = q^
    _ = ext^
    _ = starts^


def sc_padjust_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]) raises:
    """SC_OP_PADJUST on the device: a [src, dst] (float64 words, the input's layout), p [m, d, si, sc, method, cm
    bits]."""
    var m = p[0]
    var d = p[1]
    var si = p[2]
    var sc = p[3]
    var method = p[4]
    var cm = UInt64(p[5])
    var total = m * d
    var ctx = x_prep_ctx()
    var dsrc = ctx.enqueue_create_buffer[DType.uint64](max(total, 1))
    var ddst = ctx.enqueue_create_buffer[DType.uint64](max(total, 1))
    if total > 0:
        ctx.enqueue_copy(dst_buf=dsrc, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=a[0]))
    if d < PADJ_SPLIT_SETS_DEVICE:
        for c in range(d):  # driver-loop: over a few sets (below PADJ_SPLIT_SETS_DEVICE), each across the device
            _wide_set(ctx, dsrc.unsafe_ptr() + c * sc, si, m, method, cm, ddst.unsafe_ptr() + c * sc, si)
    else:
        var work = ctx.enqueue_create_buffer[DType.uint64](max(d * pj_set_words(m), 1))
        ctx.enqueue_function[k_pj_sets](dsrc.unsafe_ptr(), Int32(si), Int32(sc), Int32(m), Int32(d), Int32(method),
                                        cm, ddst.unsafe_ptr(), work.unsafe_ptr(), grid_dim=_grid(d),
                                        block_dim=PJ_TPB)
        ctx.synchronize()
        _ = work^
    if total > 0:
        ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=a[1]), src_buf=ddst)
    ctx.synchronize()
    _ = dsrc^
    _ = ddst^


def sc_multitest_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]) raises:
    """SC_OP_MULTITEST on the device (x_prep/host/padjust_host.mojo `sc_multitest_host` has the layout)."""
    var m = p[0]
    var method = p[1]
    var maxiter = p[2]
    var is_sorted = (p[3] & 1) != 0
    var in_sorted = (p[3] & 3) != 0
    var status_out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[3])
    status_out[0] = 0
    if m < 1:
        return
    var ctx = x_prep_ctx()
    var dsrc = ctx.enqueue_create_buffer[DType.uint64](m)
    ctx.enqueue_copy(dst_buf=dsrc, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=a[0]))
    var vals = ctx.enqueue_create_buffer[DType.uint64](m)
    var srt = ctx.enqueue_create_buffer[DType.uint64](m)
    _sorted_set(ctx, dsrc.unsafe_ptr(), 1, m, vals, srt, not is_sorted)
    var sp: PW = srt.unsafe_ptr()
    if is_sorted:
        sp = vals.unsafe_ptr()
    var q = ctx.enqueue_create_buffer[DType.uint64](m)
    var rej = ctx.enqueue_create_buffer[DType.uint8](m)
    var cim = ctx.enqueue_create_buffer[DType.uint64](m + 1)
    var status = ctx.enqueue_create_buffer[DType.int64](1)
    if method == MT_HOMMEL:
        if m > 1:
            ctx.enqueue_function[k_mt_hommel_c](sp, Int32(m), cim.unsafe_ptr(), grid_dim=_grid(m - 1),
                                                block_dim=PJ_TPB)
        ctx.enqueue_function[k_mt_hommel_fold](sp, Int32(m), cim.unsafe_ptr(), q.unsafe_ptr(), grid_dim=_grid(m),
                                               block_dim=PJ_TPB)
    ctx.enqueue_function[k_mt_sorted](sp, Int32(m), Int32(method), UInt64(p[4]), Int32(maxiter), UInt64(p[5]),
                                      UInt64(p[6]), UInt64(p[7]), q.unsafe_ptr(), rej.unsafe_ptr(),
                                      status.unsafe_ptr(), grid_dim=1, block_dim=1)
    var dst = ctx.enqueue_create_buffer[DType.uint64](m)
    var mask = ctx.enqueue_create_buffer[DType.uint8](m)
    ctx.enqueue_function[k_mt_scatter](vals.unsafe_ptr(), sp, Int32(m), Int32(1 if in_sorted else 0), q.unsafe_ptr(),
                                       rej.unsafe_ptr(), dst.unsafe_ptr(), mask.unsafe_ptr(), grid_dim=_grid(m),
                                       block_dim=PJ_TPB)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=a[1]), src_buf=dst)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=a[2]), src_buf=mask)
    ctx.enqueue_copy(dst_ptr=status_out, src_buf=status)
    ctx.synchronize()
    _ = dsrc^
    _ = vals^
    _ = srt^
    _ = q^
    _ = rej^
    _ = cim^
    _ = status^
    _ = dst^
    _ = mask^
