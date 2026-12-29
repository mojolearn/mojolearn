# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
  multipletests    hommel's c (one thread per mm) and fold (one per position); then the stages of core/padjust_words.mojo
                   IN STAGES (lane gpu-owed-2): the forms one thread per position, the running extremum and the step
                   decision blocked (one thread per chunk, then one over the chunk words), the decisions one per
                   position; the state's status word comes down with the results
No module state beyond the x_prep context."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from x_prep.store_slot import x_prep_ctx
from core.device_sort64 import device_sort_ids64
from core.d64_words import D64_ZERO, dadd
from core.padjust_words import (
    PW, PB, MT_HOMMEL, MT_SCAN_NONE, MT_SCAN_MIN_TOP, MT_CUT_NONE, MT_ST_WORDS, MT_ST_DONE, MT_ST_STATUS,
    pj_chunks, pj_form_unit, pj_extremum_unit, pj_starts, pj_scan_unit, pj_last_at, pj_set_serial, pj_set_words,
    pj_down, pj_positionless, mt_hommel_c_unit, mt_hommel_fold_unit, mt_two_stage, mt_scan_kind, mt_cut_kind,
    mt_cut_cm, mt_form_unit, mt_scan_unit, mt_cut_unit, mt_cut_finish, mt_ts_alpha_prime, mt_ts_first, mt_ts_stage,
    mt_state_init, mt_decide_unit, MT_LFDR,
)
from core.lfdr_words import LF_CHUNK_WORDS, lf_hull_unit, lf_hull_words, lf_keep_unit, lf_link, lf_value_unit

comptime PJ_TPB = 256
#: the host column's split (x_prep/host/padjust_host.mojo PADJ_SPLIT_SETS)
comptime PADJ_SPLIT_SETS_DEVICE = 8

comptime _U32P = MutPointer[UInt32, MutAnyOrigin]


from core.launch_words import launch_tid as _tid


@always_inline
def _grid(total: Int) -> Int:
    return max((total + PJ_TPB - 1) // PJ_TPB, 1)


# ---------------------------------------------------------------- kernels (one thread per unit)


def k_pj_gather(src: PW, stride: Int32, m: Int32, vals: PW):
    """One thread per value: the set's p-values, -0 read as +0."""
    var i = _tid()
    if i < Int(m):
        vals[unsafe_offset=i] = dadd(src[unsafe_offset=i * Int(stride)], D64_ZERO)


def k_pj_place(vals: PW, ids: _U32P, m: Int32, srt: PW):
    """One thread per sorted position: the value the sort put there."""
    var l = _tid()
    if l < Int(m):
        srt[unsafe_offset=l] = vals[unsafe_offset=Int(ids[unsafe_offset=l])]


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
        var at = i if sorted_in != 0 else pj_last_at(srt, Int(m), vals[unsafe_offset=i])
        dst[unsafe_offset=i * Int(dstride)] = q[unsafe_offset=at]


def k_pj_sets(src: PW, si: Int32, sc: Int32, m: Int32, d: Int32, method: Int32, cm: UInt64, dst: PW, work: PW):
    """One thread per set: the whole set (`pj_set_serial`) over its workspace slice."""
    var c = _tid()
    if c < Int(d):
        var mm = Int(m)
        pj_set_serial(src.unsafe_offset(c * Int(sc)), Int(si), mm, Int(method), cm, dst.unsafe_offset(c * Int(sc)), Int(si),
                      work.unsafe_offset(c * pj_set_words(mm)))


def k_mt_hommel_c(srt: PW, m: Int32, cim: PW):
    """One thread per mm = 2 .. m."""
    var u = _tid()
    if u < Int(m) - 1:
        mt_hommel_c_unit(u + 2, srt, Int(m), cim)


def k_mt_hommel_fold(srt: PW, m: Int32, cim: PW, q: PW):
    var l = _tid()
    if l < Int(m):
        mt_hommel_fold_unit(l, srt, Int(m), cim, q)


def k_lf_hull(srt: PW, m: Int32, nc: Int32, hull: PW, w: PW):
    """One thread per chunk: the upper hull of its points."""
    var c = _tid()
    if c < Int(nc):
        lf_hull_unit(c, srt, Int(m), hull, w, Int(nc))


def k_lf_keep(srt: PW, nc: Int32, hull: PW, w: PW):
    """One thread per chunk: its corners of the whole majorant."""
    var c = _tid()
    if c < Int(nc):
        lf_keep_unit(c, Int(nc), srt, hull, w)


def k_lf_link(m: Int32, nc: Int32, hull: PW, w: PW):
    """One thread: the corners on both sides of each chunk's own (two passes over the chunk words)."""
    if _tid() == 0:
        lf_link(Int(nc), Int(m), hull, w)


def k_lf_value(srt: PW, m: Int32, nc: Int32, hull: PW, w: PW, q: PW):
    var l = _tid()
    if l < Int(m):
        lf_value_unit(l, srt, Int(m), hull, w, Int(nc), q)


def k_mt_init(st: PW, method: Int32, alpha: UInt64):
    """One thread: the state words before the first cut."""
    if _tid() == 0:
        mt_state_init(st, Int(method), alpha)


def k_mt_form(srt: PW, m: Int32, method: Int32, cm: UInt64, q: PW):
    """One thread per position: the value before the running extremum."""
    var l = _tid()
    if l < Int(m):
        mt_form_unit(l, srt, Int(m), Int(method), cm, q)


def k_mt_scan(m: Int32, nc: Int32, q: PW, starts: PW, kind: Int32):
    var c = _tid()
    if c < Int(nc):
        mt_scan_unit(c, Int(m), q, starts, Int(kind))


def k_mt_cut(kind: Int32, srt: PW, m: Int32, nc: Int32, cm: UInt64, st: PW, cut: PW):
    """One thread per chunk: its cut word under the state's alpha."""
    var c = _tid()
    if c < Int(nc):
        mt_cut_unit(c, Int(kind), srt, Int(m), cm, st, cut)


def k_mt_cut_finish(nc: Int32, cut: PW, kind: Int32, st: PW):
    """One thread: the cutoff (a pass over m / PJ_CHUNK chunk words)."""
    if _tid() == 0:
        mt_cut_finish(Int(nc), cut, Int(kind), st)


def k_mt_ts_first(nc: Int32, cut: PW, st: PW, m: Int32, maxiter: Int32, alpha_prime: UInt64):
    """One thread: the two-stage methods after the first step-up (a pass over the chunk words)."""
    if _tid() == 0:
        mt_ts_first(Int(nc), cut, st, Int(m), Int(maxiter), alpha_prime)


def k_mt_ts_stage(nc: Int32, cut: PW, st: PW, m: Int32, maxiter: Int32, alpha_prime: UInt64):
    """One thread: one two-stage iteration's count and stop rules (a pass over the chunk words)."""
    if _tid() == 0:
        mt_ts_stage(Int(nc), cut, st, Int(m), Int(maxiter), alpha_prime)


def k_mt_decide(srt: PW, m: Int32, method: Int32, alpha: UInt64, sidak: UInt64, bonf: UInt64, st: PW, q: PW,
                rej: PB):
    """One thread per position: its reject flag and final value."""
    var l = _tid()
    if l < Int(m):
        mt_decide_unit(l, srt, Int(m), Int(method), alpha, sidak, bonf, st, q, rej)


def k_mt_scatter(vals: PW, srt: PW, m: Int32, sorted_in: Int32, q: PW, rej: PB, dst: PW, mask: PB):
    var i = _tid()
    if i < Int(m):
        var at = i if sorted_in != 0 else pj_last_at(srt, Int(m), vals[unsafe_offset=i])
        dst[unsafe_offset=i] = q[unsafe_offset=at]
        mask[unsafe_offset=i] = rej[unsafe_offset=at]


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
    var sp: PW = srt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if positionless:
        sp = vals.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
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
    var m = p[unsafe_offset=0]
    var d = p[unsafe_offset=1]
    var si = p[unsafe_offset=2]
    var sc = p[unsafe_offset=3]
    var method = p[unsafe_offset=4]
    var cm = UInt64(p[unsafe_offset=5])
    var total = m * d
    var ctx = x_prep_ctx()
    var dsrc = ctx.enqueue_create_buffer[DType.uint64](max(total, 1))
    var ddst = ctx.enqueue_create_buffer[DType.uint64](max(total, 1))
    if total > 0:
        ctx.enqueue_copy(dst_buf=dsrc, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=0]))
    if d < PADJ_SPLIT_SETS_DEVICE:
        for c in range(d):  # driver-loop: over a few sets (below PADJ_SPLIT_SETS_DEVICE), each across the device
            _wide_set(ctx, dsrc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().unsafe_offset(c * sc), si, m, method, cm, ddst.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().unsafe_offset(c * sc), si)
    else:
        var work = ctx.enqueue_create_buffer[DType.uint64](max(d * pj_set_words(m), 1))
        ctx.enqueue_function[k_pj_sets](dsrc.unsafe_ptr(), Int32(si), Int32(sc), Int32(m), Int32(d), Int32(method),
                                        cm, ddst.unsafe_ptr(), work.unsafe_ptr(), grid_dim=_grid(d),
                                        block_dim=PJ_TPB)
        ctx.synchronize()
        _ = work^
    if total > 0:
        ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=1]), src_buf=ddst)
    ctx.synchronize()
    _ = dsrc^
    _ = ddst^


#: two-stage iterations enqueued per read of the state's done word (a finished state makes the rest no-ops)
comptime MT_TS_BATCH = 8


def _multitest_stages(ctx: DeviceContext, sp: PW, m: Int, method: Int, maxiter: Int, alpha: UInt64, cm: UInt64,
                      sidak: UInt64, bonf: UInt64, mut q: DeviceBuffer[DType.uint64],
                      mut rej: DeviceBuffer[DType.uint8], mut st: DeviceBuffer[DType.uint64]) raises:
    """multipletests' stages on the sorted set (core/padjust_words.mojo IN STAGES, the host column's units): the
    forms (one thread per position), the blocked running extremum (one per chunk), the blocked step decision (one per
    chunk, then one thread over the chunk words), the decisions (one per position). The two-stage methods' iterations
    are a driver loop, MT_TS_BATCH stages per read of the done word. MT_HOMMEL: q holds the fold's values. Before
    (lane gpu-owed): `k_mt_sorted`, all of it in one thread."""
    var nc = pj_chunks(m)
    ctx.enqueue_function[k_mt_init](st.unsafe_ptr(), Int32(method), alpha, grid_dim=1, block_dim=1)
    if method != MT_HOMMEL:
        ctx.enqueue_function[k_mt_form](sp, Int32(m), Int32(method), cm, q.unsafe_ptr(), grid_dim=_grid(m),
                                        block_dim=PJ_TPB)
    var ext = ctx.enqueue_create_buffer[DType.uint64](nc)
    var starts = ctx.enqueue_create_buffer[DType.uint64](nc)
    var cut = ctx.enqueue_create_buffer[DType.uint64](nc)
    var kind = mt_scan_kind(method)
    if kind != MT_SCAN_NONE:
        var down = Int32(1 if kind == MT_SCAN_MIN_TOP else 0)
        ctx.enqueue_function[k_pj_extremum](Int32(m), Int32(nc), q.unsafe_ptr(), ext.unsafe_ptr(), down,
                                            grid_dim=_grid(nc), block_dim=PJ_TPB)
        ctx.enqueue_function[k_pj_starts](Int32(nc), ext.unsafe_ptr(), starts.unsafe_ptr(), down, grid_dim=1,
                                          block_dim=1)
        ctx.enqueue_function[k_mt_scan](Int32(m), Int32(nc), q.unsafe_ptr(), starts.unsafe_ptr(), Int32(kind),
                                        grid_dim=_grid(nc), block_dim=PJ_TPB)
    var cut_kind = mt_cut_kind(method)
    var ccm = mt_cut_cm(method, cm)
    if cut_kind != MT_CUT_NONE:
        ctx.enqueue_function[k_mt_cut](Int32(cut_kind), sp, Int32(m), Int32(nc), ccm, st.unsafe_ptr(),
                                       cut.unsafe_ptr(), grid_dim=_grid(nc), block_dim=PJ_TPB)
        if mt_two_stage(method):
            var alpha_prime = mt_ts_alpha_prime(method, alpha)
            ctx.enqueue_function[k_mt_ts_first](Int32(nc), cut.unsafe_ptr(), st.unsafe_ptr(), Int32(m),
                                                Int32(maxiter), alpha_prime, grid_dim=1, block_dim=1)
            var host_st = List[UInt64](length=MT_ST_WORDS, fill=0)
            var hp = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(host_st.unsafe_ptr()))
            var staged = 0
            while staged < maxiter:  # driver-loop: over the two-stage procedure's stages (at most maxiter)
                var batch = min(MT_TS_BATCH, maxiter - staged)
                for _ in range(batch):  # driver-loop: the batch's stages (each a no-op once the state is done)
                    ctx.enqueue_function[k_mt_cut](Int32(cut_kind), sp, Int32(m), Int32(nc), ccm, st.unsafe_ptr(),
                                                   cut.unsafe_ptr(), grid_dim=_grid(nc), block_dim=PJ_TPB)
                    ctx.enqueue_function[k_mt_ts_stage](Int32(nc), cut.unsafe_ptr(), st.unsafe_ptr(), Int32(m),
                                                        Int32(maxiter), alpha_prime, grid_dim=1, block_dim=1)
                staged += batch
                ctx.enqueue_copy(dst_ptr=hp, src_buf=st)
                ctx.synchronize()
                if host_st[MT_ST_DONE] != 0:
                    break
            _ = len(host_st)
        else:
            ctx.enqueue_function[k_mt_cut_finish](Int32(nc), cut.unsafe_ptr(), Int32(cut_kind), st.unsafe_ptr(),
                                                  grid_dim=1, block_dim=1)
    ctx.enqueue_function[k_mt_decide](sp, Int32(m), Int32(method), alpha, sidak, bonf, st.unsafe_ptr(),
                                      q.unsafe_ptr(), rej.unsafe_ptr(), grid_dim=_grid(m), block_dim=PJ_TPB)
    ctx.synchronize()
    _ = ext^
    _ = starts^
    _ = cut^


def _lfdr_stages(ctx: DeviceContext, sp: PW, m: Int, mut q: DeviceBuffer[DType.uint64]) raises:
    """method='lfdr' on the sorted set (core/lfdr_words.mojo, the host column's units): one thread a chunk for its hull and
    for its corners of the whole majorant, one over the chunk words, one a position for the values into q."""
    var nc = pj_chunks(m)
    var hull = ctx.enqueue_create_buffer[DType.uint64](lf_hull_words(m, nc))
    var words = ctx.enqueue_create_buffer[DType.uint64](LF_CHUNK_WORDS * nc)
    ctx.enqueue_function[k_lf_hull](sp, Int32(m), Int32(nc), hull.unsafe_ptr(), words.unsafe_ptr(), grid_dim=_grid(nc),
                                    block_dim=PJ_TPB)
    ctx.enqueue_function[k_lf_keep](sp, Int32(nc), hull.unsafe_ptr(), words.unsafe_ptr(), grid_dim=_grid(nc),
                                    block_dim=PJ_TPB)
    ctx.enqueue_function[k_lf_link](Int32(m), Int32(nc), hull.unsafe_ptr(), words.unsafe_ptr(), grid_dim=1, block_dim=1)
    ctx.enqueue_function[k_lf_value](sp, Int32(m), Int32(nc), hull.unsafe_ptr(), words.unsafe_ptr(), q.unsafe_ptr(),
                                     grid_dim=_grid(m), block_dim=PJ_TPB)
    ctx.synchronize()
    _ = hull^
    _ = words^


def sc_multitest_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]) raises:
    """SC_OP_MULTITEST on the device (x_prep/host/padjust_host.mojo `sc_multitest_host` has the layout)."""
    var m = p[unsafe_offset=0]
    var method = p[unsafe_offset=1]
    var maxiter = p[unsafe_offset=2]
    var is_sorted = (p[unsafe_offset=3] & 1) != 0
    var in_sorted = (p[unsafe_offset=3] & 3) != 0
    var status_out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=3])
    status_out[unsafe_offset=0] = 0
    if m < 1:
        return
    var ctx = x_prep_ctx()
    var dsrc = ctx.enqueue_create_buffer[DType.uint64](m)
    ctx.enqueue_copy(dst_buf=dsrc, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=0]))
    var vals = ctx.enqueue_create_buffer[DType.uint64](m)
    var srt = ctx.enqueue_create_buffer[DType.uint64](m)
    _sorted_set(ctx, dsrc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 1, m, vals, srt, not is_sorted)
    var sp: PW = srt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if is_sorted:
        sp = vals.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var q = ctx.enqueue_create_buffer[DType.uint64](m)
    var rej = ctx.enqueue_create_buffer[DType.uint8](m)
    var cim = ctx.enqueue_create_buffer[DType.uint64](m + 1)
    var st = ctx.enqueue_create_buffer[DType.uint64](MT_ST_WORDS)
    if method == MT_HOMMEL:
        if m > 1:
            ctx.enqueue_function[k_mt_hommel_c](sp, Int32(m), cim.unsafe_ptr(), grid_dim=_grid(m - 1),
                                                block_dim=PJ_TPB)
        ctx.enqueue_function[k_mt_hommel_fold](sp, Int32(m), cim.unsafe_ptr(), q.unsafe_ptr(), grid_dim=_grid(m),
                                               block_dim=PJ_TPB)
    if method == MT_LFDR:
        _lfdr_stages(ctx, sp, m, q)
    _multitest_stages(ctx, sp, m, method, maxiter, UInt64(p[unsafe_offset=4]), UInt64(p[unsafe_offset=5]), UInt64(p[unsafe_offset=6]), UInt64(p[unsafe_offset=7]), q, rej,
                      st)
    var dst = ctx.enqueue_create_buffer[DType.uint64](m)
    var mask = ctx.enqueue_create_buffer[DType.uint8](m)
    ctx.enqueue_function[k_mt_scatter](vals.unsafe_ptr(), sp, Int32(m), Int32(1 if in_sorted else 0), q.unsafe_ptr(),
                                       rej.unsafe_ptr(), dst.unsafe_ptr(), mask.unsafe_ptr(), grid_dim=_grid(m),
                                       block_dim=PJ_TPB)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=1]), src_buf=dst)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=2]), src_buf=mask)
    var host_st = List[UInt64](length=MT_ST_WORDS, fill=0)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(host_st.unsafe_ptr())),
                     src_buf=st)
    ctx.synchronize()
    status_out[unsafe_offset=0] = Int64(host_st[MT_ST_STATUS])
    _ = dsrc^
    _ = vals^
    _ = srt^
    _ = q^
    _ = rej^
    _ = cim^
    _ = st^
    _ = dst^
    _ = mask^
