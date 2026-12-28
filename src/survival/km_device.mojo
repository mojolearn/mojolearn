# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Kaplan-Meier estimator on the device (lane gpu-owed, 2026-12-02): RUN_KM_FIT and RUN_KM_AT of the survival
GPU binding, dispatched by survival/survival_device.mojo `run_device` with its context. The arithmetic is
survival/km_words.mojo's units, the host column's bodies (survival/km.mojo), one unit per thread, so every column
writes the same words.

ONE UPLOAD, ONE DOWNLOAD PER RESULT. The admitted inputs go up once; every stage runs in stream order:
  keys        the birth time (one thread per chunk's minimum, one over the chunks), one thread per subject's keys
  order       core/device_sort64.mojo: the (key, index) order of the host sort; the unique-time starts by flags, a
              chunk count per thread, the offsets (one thread over the chunks) and a placement per thread
  table       one thread per unique time (`km_row_unit`), the at-risk counts as the host's blocked scan (one thread
              per chunk, one thread over the chunks)
  curve       the terms and the curve scan one thread per chunk, the offsets one thread over the chunks
  timeline    the caller's timeline sorted as the keys are; one thread per output time (`km_read_unit`)
  finish      one thread: the medians and lifelines' left-truncation check (serial by nature, over half the table)
THE HOST, per call: the unique-time count (one word: it sizes the table buffers). No host loop over rows or times.
No module state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import bitcast
from core.fold_x_wide import fold_x_wide_fill
from core.transfer import transfer_upload_ptr
from core.device_sort64 import device_sort_ids64
from survival.common import SURV_SCAN_CHUNK
from survival.w64 import WP64, W_ZERO, weq, wint
from survival.km_words import (
    IP64, KM_TABLE_COLUMNS, KM_COL_TIME, KM_COL_REMOVED, KM_COL_OBSERVED, KM_COL_CENSORED, KM_COL_ENTRANCE,
    KM_COL_AT_RISK, km_chunks, km_min_unit, km_base, km_key_unit, km_row_unit, km_sum_unit, km_base_entrance,
    km_risk_offsets, km_risk_scan_unit, km_terms_unit, km_scan_offsets, km_curve_scan_unit, km_read_unit,
    km_quantile, km_quantile_strided, km_exhaust_part_unit, km_exhaust_pick, km_at_part_unit, km_at_offsets,
    km_at_scan_unit, km_at_unit,
)
from survival.run import (
    KmFitRequest, KmAtRequest, KM_OUT_ROWS, KM_OUT_POINTS, KM_OUT_MEDIAN, KM_OUT_MEDIAN_LOWER, KM_OUT_MEDIAN_UPPER,
    KM_OUT_EXHAUSTED, KM_OUT_WORDS,
)

comptime KM_TPB = 256
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _HALF = UInt64(0x3FE0000000000000)


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(total: Int) -> Int:
    return max((total + KM_TPB - 1) // KM_TPB, 1)


def _up(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.uint64]:
    """`n` host words at `addr` in a new device buffer (one word, never read, when n is 0)."""
    if n <= 0:
        return ctx.enqueue_create_buffer[DType.uint64](1)
    return transfer_upload_ptr[DType.uint64](
        ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr), n, n,
    )


def _down(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], n: Int, addr: Int) raises:
    if n <= 0:
        return
    var view = buf.create_sub_buffer[DType.uint64](0, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^


# ---------------------------------------------------------------- kernels (one thread per unit)


def k_km_min(dur: WP64, n: Int32, part: WP64, nc: Int32):
    var c = _tid()
    if c < Int(nc):
        km_min_unit(c, dur, Int(n), part)


def k_km_keys(n: Int32, dur: WP64, entry: WP64, has_entry: Int32, part: WP64, nc: Int32, keys: WP64):
    """One thread per subject: its keys (every thread folds the chunk minima to the birth time: nc words, exact)."""
    var i = _tid()
    if i < Int(n):
        var base = W_ZERO if has_entry != 0 else km_base(Int(nc), part)
        km_key_unit(i, Int(n), dur, entry, has_entry != 0, base, keys)


def k_km_zero(dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        dst[unsafe_offset=i] = W_ZERO


def k_km_widen(ids: _U32P, m: Int32, wide: IP64):
    var j = _tid()
    if j < Int(m):
        wide[unsafe_offset=j] = Int64(ids[unsafe_offset=j])


def k_km_seg_count(keys: WP64, ids: IP64, m: Int32, nc: Int32, counts: IP64):
    """One thread per chunk of sorted positions: the unique-time starts in it."""
    var c = _tid()
    if c < Int(nc):
        var cnt = 0
        for j in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, Int(m))):  # the chunk's positions
            if j == 0 or not weq(keys[unsafe_offset=Int(ids[unsafe_offset=j])], keys[unsafe_offset=Int(ids[unsafe_offset=j - 1])]):
                cnt += 1
        counts[unsafe_offset=c] = Int64(cnt)


def k_km_seg_offsets(nc: Int32, counts: IP64, total: IP64):
    """One thread: the chunks' exclusive offsets (integers) and the unique-time count."""
    if _tid() == 0:
        var at = 0
        for c in range(Int(nc)):  # the chunks
            var cnt = Int(counts[unsafe_offset=c])
            counts[unsafe_offset=c] = Int64(at)
            at += cnt
        total[unsafe_offset=0] = Int64(at)


def k_km_seg_place(keys: WP64, ids: IP64, m: Int32, nc: Int32, counts: IP64, starts: IP64, total: IP64):
    var c = _tid()
    if c < Int(nc):
        var at = Int(counts[unsafe_offset=c])
        for j in range(c * SURV_SCAN_CHUNK, min((c + 1) * SURV_SCAN_CHUNK, Int(m))):  # the chunk's positions
            if j == 0 or not weq(keys[unsafe_offset=Int(ids[unsafe_offset=j])], keys[unsafe_offset=Int(ids[unsafe_offset=j - 1])]):
                starts[unsafe_offset=at] = Int64(j)
                at += 1
        if c == Int(nc) - 1:
            starts[unsafe_offset=Int(total[unsafe_offset=0])] = Int64(m)


def k_km_rows(s_count: Int32, n: Int32, ids: IP64, starts: IP64, keys: WP64, wt: WP64, ev: WP64, has_entry: Int32,
              tp: WP64, rp: WP64, op: WP64, cp: WP64, ep: WP64, bp: IP64):
    var s = _tid()
    if s < Int(s_count):
        km_row_unit(s, Int(n), ids, starts, keys, wt, ev, has_entry != 0, tp, rp, op, cp, ep, bp)


def k_km_sum(count: Int32, nc: Int32, col: WP64, tots: WP64, slot: Int32):
    var c = _tid()
    if c < Int(nc):
        km_sum_unit(c, Int(count), col, tots.unsafe_offset(2 * c).unsafe_offset(Int(slot)))


def k_km_base_entrance(nc: Int32, tots: WP64, bp: IP64, ep: WP64):
    if _tid() == 0:
        km_base_entrance(Int(nc), tots, bp, ep)


def k_km_risk_offsets(nc: Int32, tots: WP64, offs: WP64):
    if _tid() == 0:
        km_risk_offsets(Int(nc), tots, offs)


def k_km_risk_scan(count: Int32, nc: Int32, rp: WP64, ep: WP64, offs: WP64, arp: WP64):
    var c = _tid()
    if c < Int(nc):
        km_risk_scan_unit(c, Int(count), rp, ep, offs, arp)


def k_km_terms(count: Int32, nc: Int32, op: WP64, arp: WP64, ep: WP64, lt: WP64, gt: WP64, tots: WP64,
               first_dead: IP64):
    var c = _tid()
    if c < Int(nc):
        first_dead[unsafe_offset=c] = Int64(count)
        km_terms_unit(c, Int(count), op, arp, ep, lt, gt, tots, first_dead)


def k_km_scan_offsets(nc: Int32, count: Int32, tots: WP64, first_dead: IP64, offs: WP64, dead: IP64):
    if _tid() == 0:
        km_scan_offsets(Int(nc), Int(count), tots, first_dead, offs, dead)


def k_km_curve(count: Int32, nc: Int32, dead: IP64, op: WP64, lt: WP64, gt: WP64, offs: WP64, rs: WP64, rv: WP64):
    var c = _tid()
    if c < Int(nc):
        km_curve_scan_unit(c, Int(count), Int(dead[unsafe_offset=0]), op, lt, gt, offs, rs, rv)


def k_km_place(vals: WP64, ids: _U32P, n: Int32, dst: WP64):
    var j = _tid()
    if j < Int(n):
        dst[unsafe_offset=j] = vals[unsafe_offset=Int(ids[unsafe_offset=j])]


def k_km_read(m: Int32, given: Int32, tl: WP64, tp: WP64, rs: WP64, rv: WP64, count: Int32, z: UInt64, ci: Int32,
              ot: WP64, os: WP64, ov: WP64, ob: WP64, oc: WP64, ocb: WP64):
    var j = _tid()
    if j < Int(m):
        km_read_unit(j, given != 0, tl, tp, rs, rv, Int(count), z, Int(ci), ot, os, ov, ob, oc, ocb)


def k_km_table(count: Int32, tp: WP64, rp: WP64, op: WP64, cp: WP64, ep: WP64, arp: WP64, rows: WP64):
    var s = _tid()
    if s < Int(count):
        var row = rows.unsafe_offset(s * KM_TABLE_COLUMNS)
        row[unsafe_offset=KM_COL_TIME] = tp[unsafe_offset=s]
        row[unsafe_offset=KM_COL_REMOVED] = rp[unsafe_offset=s]
        row[unsafe_offset=KM_COL_OBSERVED] = op[unsafe_offset=s]
        row[unsafe_offset=KM_COL_CENSORED] = cp[unsafe_offset=s]
        row[unsafe_offset=KM_COL_ENTRANCE] = ep[unsafe_offset=s]
        row[unsafe_offset=KM_COL_AT_RISK] = arp[unsafe_offset=s]


def k_km_exhaust(half: Int32, nh: Int32, arp: WP64, rp: WP64, low: WP64, at: IP64):
    var c = _tid()
    if c < Int(nh):
        km_exhaust_part_unit(c, Int(half), arp, rp, low, at)


def k_km_finish(m: Int32, count: Int32, has_entry: Int32, ot: WP64, os: WP64, ob: WP64, nh: Int32, low: WP64,
                at: IP64, sc: WP64):
    """One thread: the medians of S and of the band's two curves (binary searches), the left-truncation check from
    the chunks' lowest rows (`k_km_exhaust`), the counts."""
    if _tid() == 0:
        var mm = Int(m)
        sc[unsafe_offset=KM_OUT_ROWS] = wint(Int(count))
        sc[unsafe_offset=KM_OUT_POINTS] = wint(mm)
        sc[unsafe_offset=KM_OUT_MEDIAN] = km_quantile(ot, os, mm, _HALF)
        sc[unsafe_offset=KM_OUT_MEDIAN_LOWER] = km_quantile_strided(ot, ob, 2, mm, _HALF)
        sc[unsafe_offset=KM_OUT_MEDIAN_UPPER] = km_quantile_strided(ot, ob.unsafe_offset(1), 2, mm, _HALF)
        var gone = km_exhaust_pick(Int(nh), low, at) if has_entry != 0 else -1
        sc[unsafe_offset=KM_OUT_EXHAUSTED] = wint(gone)


def k_km_at_part(table: WP64, table_count: Int32, nc: Int32, tots: WP64):
    var c = _tid()
    if c < Int(nc):
        km_at_part_unit(c, table, Int(table_count), tots)


def k_km_at_offsets(nc: Int32, tots: WP64, offs: WP64):
    if _tid() == 0:
        km_at_offsets(Int(nc), tots, offs)


def k_km_at_scan(table: WP64, table_count: Int32, nc: Int32, offs: WP64, pre: WP64):
    var c = _tid()
    if c < Int(nc):
        km_at_scan_unit(c, table, Int(table_count), offs, pre)


def k_km_at(n_x: Int32, kind: Int32, times: WP64, curve: WP64, count: Int32, interpolate: Int32, xs: WP64, dst: WP64,
            table: WP64, table_count: Int32, pre: WP64):
    var j = _tid()
    if j < Int(n_x):
        km_at_unit(j, Int(kind), times, curve, Int(count), interpolate != 0, xs, dst, table, Int(table_count), pre)


# ---------------------------------------------------------------- the requests


def km_fit_device(ctx: DeviceContext, r: KmFitRequest) raises:
    """RUN of a Kaplan-Meier fit on the device (module docstring); the outputs into the door's buffers."""
    var n = r.n
    var ne = n if r.has_entry else 1
    var m = n + ne
    var he = Int32(1 if r.has_entry else 0)
    var dur = _up(ctx, r.dur, n)
    var ev = _up(ctx, r.ev, n)
    var wt = _up(ctx, r.wt, n)
    var entry = _up(ctx, r.entry, n if r.has_entry else 0)
    var nmin = km_chunks(n)
    var part = ctx.enqueue_create_buffer[DType.uint64](nmin)
    if not r.has_entry:
        ctx.enqueue_function[k_km_min](dur.unsafe_ptr(), Int32(n), part.unsafe_ptr(), Int32(nmin),
                                       grid_dim=_grid(nmin), block_dim=KM_TPB)
    var keys = ctx.enqueue_create_buffer[DType.uint64](m)
    ctx.enqueue_function[k_km_keys](Int32(n), dur.unsafe_ptr(), entry.unsafe_ptr(), he, part.unsafe_ptr(),
                                    Int32(nmin), keys.unsafe_ptr(), grid_dim=_grid(n), block_dim=KM_TPB)
    var ids32 = ctx.enqueue_create_buffer[DType.uint32](m)
    device_sort_ids64(ctx, keys, m, ids32)
    var ids = ctx.enqueue_create_buffer[DType.int64](m)
    ctx.enqueue_function[k_km_widen](ids32.unsafe_ptr(), Int32(m), ids.unsafe_ptr(), grid_dim=_grid(m),
                                     block_dim=KM_TPB)
    var mc = km_chunks(m)
    var counts = ctx.enqueue_create_buffer[DType.int64](mc)
    var total = ctx.enqueue_create_buffer[DType.int64](1)
    var starts = ctx.enqueue_create_buffer[DType.int64](m + 1)
    ctx.enqueue_function[k_km_seg_count](keys.unsafe_ptr(), ids.unsafe_ptr(), Int32(m), Int32(mc),
                                         counts.unsafe_ptr(), grid_dim=_grid(mc), block_dim=KM_TPB)
    ctx.enqueue_function[k_km_seg_offsets](Int32(mc), counts.unsafe_ptr(), total.unsafe_ptr(), grid_dim=1,
                                           block_dim=1)
    ctx.enqueue_function[k_km_seg_place](keys.unsafe_ptr(), ids.unsafe_ptr(), Int32(m), Int32(mc),
                                         counts.unsafe_ptr(), starts.unsafe_ptr(), total.unsafe_ptr(),
                                         grid_dim=_grid(mc), block_dim=KM_TPB)
    # the one host read: the unique-time count sizes the table buffers
    var count_host = List[Int64](length=1, fill=0)
    ctx.enqueue_copy(dst_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(count_host.unsafe_ptr())),
                     src_buf=total)
    ctx.synchronize()
    var s_count = Int(count_host[0])
    var tp = ctx.enqueue_create_buffer[DType.uint64](max(s_count, 1))
    var rp = ctx.enqueue_create_buffer[DType.uint64](max(s_count, 1))
    var op = ctx.enqueue_create_buffer[DType.uint64](max(s_count, 1))
    var cp = ctx.enqueue_create_buffer[DType.uint64](max(s_count, 1))
    var ep = ctx.enqueue_create_buffer[DType.uint64](max(s_count, 1))
    var arp = ctx.enqueue_create_buffer[DType.uint64](max(s_count, 1))
    var bp = ctx.enqueue_create_buffer[DType.int64](1)
    ctx.enqueue_function[k_km_rows](Int32(s_count), Int32(n), ids.unsafe_ptr(), starts.unsafe_ptr(), keys.unsafe_ptr(),
                                    wt.unsafe_ptr(), ev.unsafe_ptr(), he, tp.unsafe_ptr(), rp.unsafe_ptr(),
                                    op.unsafe_ptr(), cp.unsafe_ptr(), ep.unsafe_ptr(), bp.unsafe_ptr(),
                                    grid_dim=_grid(s_count), block_dim=KM_TPB)
    var nc = km_chunks(s_count)
    var tots = ctx.enqueue_create_buffer[DType.uint64](2 * nc)
    var offs = ctx.enqueue_create_buffer[DType.uint64](2 * nc)
    ctx.enqueue_function[k_km_sum](Int32(s_count), Int32(nc), rp.unsafe_ptr(), tots.unsafe_ptr(), Int32(1),
                                   grid_dim=_grid(nc), block_dim=KM_TPB)
    if not r.has_entry:
        ctx.enqueue_function[k_km_base_entrance](Int32(nc), tots.unsafe_ptr(), bp.unsafe_ptr(), ep.unsafe_ptr(),
                                                 grid_dim=1, block_dim=1)
    ctx.enqueue_function[k_km_sum](Int32(s_count), Int32(nc), ep.unsafe_ptr(), tots.unsafe_ptr(), Int32(0),
                                   grid_dim=_grid(nc), block_dim=KM_TPB)
    ctx.enqueue_function[k_km_risk_offsets](Int32(nc), tots.unsafe_ptr(), offs.unsafe_ptr(), grid_dim=1, block_dim=1)
    ctx.enqueue_function[k_km_risk_scan](Int32(s_count), Int32(nc), rp.unsafe_ptr(), ep.unsafe_ptr(),
                                         offs.unsafe_ptr(), arp.unsafe_ptr(), grid_dim=_grid(nc), block_dim=KM_TPB)
    # the curve on the table rows (lt, gt start at 0: a row without a term adds nothing)
    var lt = ctx.enqueue_create_buffer[DType.uint64](max(s_count, 1))
    var gt = ctx.enqueue_create_buffer[DType.uint64](max(s_count, 1))
    ctx.enqueue_function[k_km_zero](lt.unsafe_ptr(), Int32(s_count), grid_dim=_grid(s_count), block_dim=KM_TPB)
    ctx.enqueue_function[k_km_zero](gt.unsafe_ptr(), Int32(s_count), grid_dim=_grid(s_count), block_dim=KM_TPB)
    var first_dead = ctx.enqueue_create_buffer[DType.int64](nc)
    var dead = ctx.enqueue_create_buffer[DType.int64](1)
    var rs = ctx.enqueue_create_buffer[DType.uint64](max(s_count, 1))
    var rv = ctx.enqueue_create_buffer[DType.uint64](max(s_count, 1))
    ctx.enqueue_function[k_km_terms](Int32(s_count), Int32(nc), op.unsafe_ptr(), arp.unsafe_ptr(), ep.unsafe_ptr(),
                                     lt.unsafe_ptr(), gt.unsafe_ptr(), tots.unsafe_ptr(), first_dead.unsafe_ptr(),
                                     grid_dim=_grid(nc), block_dim=KM_TPB)
    ctx.enqueue_function[k_km_scan_offsets](Int32(nc), Int32(s_count), tots.unsafe_ptr(), first_dead.unsafe_ptr(),
                                            offs.unsafe_ptr(), dead.unsafe_ptr(), grid_dim=1, block_dim=1)
    ctx.enqueue_function[k_km_curve](Int32(s_count), Int32(nc), dead.unsafe_ptr(), op.unsafe_ptr(), lt.unsafe_ptr(),
                                     gt.unsafe_ptr(), offs.unsafe_ptr(), rs.unsafe_ptr(), rv.unsafe_ptr(),
                                     grid_dim=_grid(nc), block_dim=KM_TPB)
    # the output timeline: the caller's, sorted as the keys are, or the table's times
    var given = r.n_timeline > 0
    var pts = r.n_timeline if given else s_count
    var tl = ctx.enqueue_create_buffer[DType.uint64](max(pts, 1))
    var tl_raw = _up(ctx, r.timeline, r.n_timeline if given else 0)
    if given:
        var tl_ids = ctx.enqueue_create_buffer[DType.uint32](pts)
        device_sort_ids64(ctx, tl_raw, pts, tl_ids)
        ctx.enqueue_function[k_km_place](tl_raw.unsafe_ptr(), tl_ids.unsafe_ptr(), Int32(pts), tl.unsafe_ptr(),
                                         grid_dim=_grid(pts), block_dim=KM_TPB)
        ctx.synchronize()
        _ = tl_ids^
    var ot = ctx.enqueue_create_buffer[DType.uint64](max(pts, 1))
    var os = ctx.enqueue_create_buffer[DType.uint64](max(pts, 1))
    var ov = ctx.enqueue_create_buffer[DType.uint64](max(pts, 1))
    var ob = ctx.enqueue_create_buffer[DType.uint64](max(2 * pts, 1))
    var oc = ctx.enqueue_create_buffer[DType.uint64](max(pts, 1))
    var ocb = ctx.enqueue_create_buffer[DType.uint64](max(2 * pts, 1))
    var rows = ctx.enqueue_create_buffer[DType.uint64](max(s_count * KM_TABLE_COLUMNS, 1))
    var sc = ctx.enqueue_create_buffer[DType.uint64](KM_OUT_WORDS)
    ctx.enqueue_function[k_km_read](Int32(pts), Int32(1 if given else 0), tl.unsafe_ptr(), tp.unsafe_ptr(),
                                    rs.unsafe_ptr(), rv.unsafe_ptr(), Int32(s_count), bitcast[DType.uint64](r.z),
                                    Int32(r.ci), ot.unsafe_ptr(), os.unsafe_ptr(), ov.unsafe_ptr(), ob.unsafe_ptr(),
                                    oc.unsafe_ptr(), ocb.unsafe_ptr(), grid_dim=_grid(pts), block_dim=KM_TPB)
    ctx.enqueue_function[k_km_table](Int32(s_count), tp.unsafe_ptr(), rp.unsafe_ptr(), op.unsafe_ptr(),
                                     cp.unsafe_ptr(), ep.unsafe_ptr(), arp.unsafe_ptr(), rows.unsafe_ptr(),
                                     grid_dim=_grid(s_count), block_dim=KM_TPB)
    # lifelines' left-truncation check: one unit per chunk of the table's first half (was one thread over it)
    var half = s_count // 2
    var nh = km_chunks(half)
    var ex_low = ctx.enqueue_create_buffer[DType.uint64](nh)
    var ex_at = ctx.enqueue_create_buffer[DType.int64](nh)
    if r.has_entry:
        ctx.enqueue_function[k_km_exhaust](Int32(half), Int32(nh), arp.unsafe_ptr(), rp.unsafe_ptr(),
                                           ex_low.unsafe_ptr(), ex_at.unsafe_ptr(), grid_dim=_grid(nh),
                                           block_dim=KM_TPB)
    ctx.enqueue_function[k_km_finish](Int32(pts), Int32(s_count), he, ot.unsafe_ptr(), os.unsafe_ptr(),
                                      ob.unsafe_ptr(), Int32(nh), ex_low.unsafe_ptr(), ex_at.unsafe_ptr(),
                                      sc.unsafe_ptr(), grid_dim=1, block_dim=1)
    _down(ctx, rows, s_count * KM_TABLE_COLUMNS, r.out_table)
    _down(ctx, ot, pts, r.out_t)
    _down(ctx, os, pts, r.out_s)
    _down(ctx, ov, pts, r.out_v)
    _down(ctx, ob, 2 * pts, r.out_band)
    _down(ctx, oc, pts, r.out_cdf)
    _down(ctx, ocb, 2 * pts, r.out_cdf_band)
    _down(ctx, sc, KM_OUT_WORDS, r.out_scalars)
    _ = dur^
    _ = ev^
    _ = wt^
    _ = entry^
    _ = part^
    _ = keys^
    _ = ids32^
    _ = ids^
    _ = counts^
    _ = total^
    _ = starts^
    _ = len(count_host)
    _ = tp^
    _ = rp^
    _ = op^
    _ = cp^
    _ = ep^
    _ = arp^
    _ = bp^
    _ = tots^
    _ = offs^
    _ = lt^
    _ = gt^
    _ = first_dead^
    _ = dead^
    _ = rs^
    _ = rv^
    _ = tl^
    _ = tl_raw^
    _ = ot^
    _ = os^
    _ = ov^
    _ = ob^
    _ = oc^
    _ = ocb^
    _ = rows^
    _ = sc^
    _ = ex_low^
    _ = ex_at^


def km_at_device(ctx: DeviceContext, r: KmAtRequest) raises:
    """RUN of a fitted curve's read on the device: the curve, the points (and the table) up once, the at-risk prefix
    as a blocked scan (one unit per chunk), one thread per point, the answers down once."""
    var width = 3 if r.kind == 3 else 1
    var times = _up(ctx, r.times, r.count)
    var curve = _up(ctx, r.curve, r.count)
    # the points: host float64 words, or a slot's float32 column widened there (lane w833: core/fold_x_wide.mojo)
    var xs = _up(ctx, r.xs, r.n_x if r.xs > 0 else 0)
    var narrow = List[DeviceBuffer[DType.float32]]()
    if r.xs < 0:
        xs = ctx.enqueue_create_buffer[DType.uint64](max(r.n_x, 1))
        narrow.append(fold_x_wide_fill(ctx, xs, r.xs, r.n_x))
    var tcount = r.table_count if r.table != 0 else 0
    var table = _up(ctx, r.table, tcount * KM_TABLE_COLUMNS)
    var pre = ctx.enqueue_create_buffer[DType.uint64](max(3 * tcount, 1))
    var dst = ctx.enqueue_create_buffer[DType.uint64](max(width * r.n_x, 1))
    # the at-risk prefix as a blocked scan (one unit per chunk; was one thread over the table)
    var pc = km_chunks(tcount)
    var ptots = ctx.enqueue_create_buffer[DType.uint64](3 * pc)
    var poffs = ctx.enqueue_create_buffer[DType.uint64](3 * pc)
    if r.kind == 3 and tcount > 0:
        ctx.enqueue_function[k_km_at_part](table.unsafe_ptr(), Int32(tcount), Int32(pc), ptots.unsafe_ptr(),
                                           grid_dim=_grid(pc), block_dim=KM_TPB)
        ctx.enqueue_function[k_km_at_offsets](Int32(pc), ptots.unsafe_ptr(), poffs.unsafe_ptr(), grid_dim=1,
                                              block_dim=1)
        ctx.enqueue_function[k_km_at_scan](table.unsafe_ptr(), Int32(tcount), Int32(pc), poffs.unsafe_ptr(),
                                           pre.unsafe_ptr(), grid_dim=_grid(pc), block_dim=KM_TPB)
    ctx.enqueue_function[k_km_at](Int32(r.n_x), Int32(r.kind), times.unsafe_ptr(), curve.unsafe_ptr(),
                                  Int32(r.count), Int32(1 if r.interpolate else 0), xs.unsafe_ptr(), dst.unsafe_ptr(),
                                  table.unsafe_ptr(), Int32(tcount), pre.unsafe_ptr(), grid_dim=_grid(r.n_x),
                                  block_dim=KM_TPB)
    _down(ctx, dst, width * r.n_x, r.dst)
    _ = times^
    _ = curve^
    _ = narrow^
    _ = xs^
    _ = table^
    _ = pre^
    _ = dst^
    _ = ptots^
    _ = poffs^
