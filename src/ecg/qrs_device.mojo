# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The ECG beat functions on the GPU column (lane NEW-BIOMED, 2026-12-06): ecg/qrs.mojo's steps as kernels over the
same bodies (ecg/qrs_body.mojo, signal/sig_body.mojo), so the words and the beat indices equal the host column's.

  band-pass        one line per thread (the forward and backward recurrences are serial by nature)
  derivative, squaring, integration, the smoothing of correct_peaks
                   one (line, sample) cell per thread
  decisions        one line per thread (serial by nature: each decision reads the previous ones)
  peak shifts      one (line, peak) cell per thread; the direction choice one line per thread
  matching, RR, heart rate, HRV
                   one line per thread
THE HOST, per call: the band-pass design (ecg/qrs.mojo `pt_design`: a few float64 words, once), one upload of the
lines and one download of each result. No host loop over samples, beats or lines.
Module state: this file's DeviceContext slot (one per tier), nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import answer_words, device_view, publish_words
from core.member_dtypes import MEMBER_F64
from core.neural_context import process_ctx
from core.science_ctx_slots import ECG_CTX_SLOT
from core.session_queue import on_session_queue
from core.transfer import transfer_upload_ptr
from core.d64_words import dw
from signal.sig_body import SigPtr, sosfiltfilt_line
from core.signal_lengths import PAD_ODD
from ecg.qrs_body import (
    IP32, W64, CMP_WORDS, HRV_WORDS, pt_derivative_point, pt_square_point, pt_integrate_point, pt_line_body,
    cp_smooth_point, cp_shift_point, cp_line_choose, cmp_line_body, rr_line_body, mean_hr_line_body,
    hrv_line_body, index_line_refused,
)
from ecg.qrs import PtDesign

comptime ECG_TPB = 256

#: THE LENT WORD of a driver (lane w923; 0, the default: every address is a host one): the first and the second input
#: read where they lie on the device; the first and the second output written, and published, where they stay; bit
#: ECG_LENT_STATS + j the same of statistic j of compare_device and hrv_device.
comptime ECG_LENT_IN0 = 1
comptime ECG_LENT_IN1 = 2
comptime ECG_LENT_OUT0 = 4
comptime ECG_LENT_OUT1 = 8
comptime ECG_LENT_STATS = 8


def _ecg_ctx() raises -> DeviceContext:
    """The family's process context: the session's (core/session_queue.mojo)."""
    comptime assert on_session_queue(ECG_CTX_SLOT), "core/session_queue.mojo lists the slots of core/science_ctx_slots.mojo"
    return process_ctx[ECG_CTX_SLOT]()


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def _grid(total: Int) -> Int:
    return (max(total, 1) + ECG_TPB - 1) // ECG_TPB


# ================================================================ kernels


def k_pt_band(x: SigPtr, y: SigPtr, sos: SigPtr, nsec: Int32, zic: SigPtr, work: SigPtr, st: SigPtr, m: Int32,
              n: Int32, edge: Int32):
    var line = _tid()
    if line >= Int(m):
        return
    sosfiltfilt_line(x, y, sos, Int(nsec), zic, work, st, line, Int(n), 1, Int(edge), PAD_ODD)


def k_pt_diff(f: SigPtr, d: SigPtr, s: SigPtr, total: Int32, n: Int32, scale: Float32):
    var cell = _tid()
    if cell >= Int(total):
        return
    pt_derivative_point(f, d, cell // Int(n), cell % Int(n), Int(n), scale)
    pt_square_point(d, s, cell // Int(n), cell % Int(n), Int(n))


def k_pt_integrate(s: SigPtr, w: SigPtr, total: Int32, n: Int32, width: Int32, inv_width: Float32):
    var cell = _tid()
    if cell >= Int(total):
        return
    pt_integrate_point(s, w, cell // Int(n), cell % Int(n), Int(n), Int(width), inv_width)


def k_pt_decide(m: Int32, n: Int32, fs: Float32, f: SigPtr, d: SigPtr, w: SigPtr, beats: IP32, ws: IP32,
                counts: IP32):
    var line = _tid()
    if line >= Int(m):
        return
    pt_line_body(line, Int(n), fs, f, d, w, beats, ws, counts, Int(n))


def k_cp_smooth(x: SigPtr, y: SigPtr, total: Int32, n: Int32, width: Int32, inv: Float32):
    var cell = _tid()
    if cell >= Int(total):
        return
    cp_smooth_point(x, y, cell // Int(n), cell % Int(n), Int(n), Int(width), inv)


def k_cp_shift(y: SigPtr, peaks: IP32, cells: Int32, k: Int32, n: Int32, radius: Int32, up: IP32, down: IP32,
               both: IP32):
    var cell = _tid()
    if cell >= Int(cells):
        return
    cp_shift_point(y, peaks, cell // Int(k), cell % Int(k), Int(k), Int(n), Int(radius), up, down, both)


def k_cp_choose(y: SigPtr, peaks: IP32, m: Int32, k: Int32, n: Int32, direction: Int32, up: IP32, down: IP32,
                both: IP32, dst: IP32):
    var line = _tid()
    if line >= Int(m):
        return
    cp_line_choose(y, peaks, line, Int(k), Int(n), Int(direction), up, down, both, dst)


def k_cmp(m: Int32, ref_i: IP32, a: Int32, test: IP32, b: Int32, window: Int32, matching: IP32, stats: W64):
    var line = _tid()
    if line >= Int(m):
        return
    cmp_line_body(line, ref_i, Int(a), test, Int(b), Int(window), matching, stats, Int(m))


def k_rr[T: DType, TO_SAMPLES: Bool](
    m: Int32, beats: MutPointer[Scalar[T], MutAnyOrigin], k: Int32, fs: UInt64, seconds: Int32, lo: UInt64,
    has_min: Int32, hi: UInt64, has_max: Int32, rr: W64, counts: IP32,
):
    var line = _tid()
    if line >= Int(m):
        return
    rr_line_body[T, TO_SAMPLES](line, beats, Int(k), fs, seconds != 0, lo, has_min != 0, hi, has_max != 0, rr, counts)


def k_mean_hr(m: Int32, rr: W64, k: Int32, fs: UInt64, seconds: Int32, lo: UInt64, has_min: Int32, hi: UInt64,
              has_max: Int32, dst: W64):
    var line = _tid()
    if line >= Int(m):
        return
    mean_hr_line_body(line, rr, Int(k), fs, seconds != 0, lo, has_min != 0, hi, has_max != 0, dst)


def k_hrv(m: Int32, beats: IP32, k: Int32, to_ms: UInt64, dst: W64):
    var line = _tid()
    if line >= Int(m):
        return
    hrv_line_body(line, beats, Int(k), to_ms, dst, Int(m))


def k_rows_refused(rows: IP32, m: Int32, cap: Int32, limit: Int64, monotone: Int32, flag: IP32):
    """One line a thread; only 1 is ever stored, so the threads' order does not matter."""
    var line = _tid()
    if line < Int(m) and index_line_refused(rows, line, Int(cap), Int(limit), monotone != 0):
        flag[unsafe_offset=0] = Int32(1)


# ================================================================ buffers


def _up_f(ctx: DeviceContext, address: Int, count: Int, there: Bool = False) raises -> DeviceBuffer[DType.float32]:
    return _up[DType.float32](ctx, address, count, there)


def _up[T: DType](ctx: DeviceContext, address: Int, count: Int, there: Bool = False) raises -> DeviceBuffer[T]:
    """The caller's `count` words of T at `address` on the device: where they lie when `there`, else uploaded."""
    if there and count > 0:
        return device_view[T](ctx, address, count)
    return transfer_upload_ptr[T](
        ctx, MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=address), count, max(count, 1),
    )


def _down_i(ctx: DeviceContext, buf: DeviceBuffer[DType.int32], count: Int, address: Int, there: Bool = False) raises:
    if count <= 0:
        return
    if there:  # written where it stays by the last launch: the run's one wait
        ctx.synchronize()
        return
    var view = buf.create_sub_buffer[DType.int32](0, count)
    ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address), src_buf=view)
    ctx.synchronize()
    _ = view^


def _down_w(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], count: Int, address: Int, there: Bool = False) raises:
    """A float64 answer: brought home, or published where it stays (core/device_lent.mojo)."""
    if count <= 0:
        return
    if there:
        publish_words(ctx, address, count, MEMBER_F64)
        ctx.synchronize()
        return
    var view = buf.create_sub_buffer[DType.uint64](0, count)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address), src_buf=view)
    ctx.synchronize()
    _ = view^


def _down_blocks(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], m: Int, addresses: List[Int], lent: Int) raises:
    """Block j (m words) of `buf` into the caller's buffer at addresses[j], device memory where bit ECG_LENT_STATS + j of
    `lent` says so (one publishing pass over the blocks first): one copy per block, then one wait."""
    if m <= 0:
        return
    if (lent >> ECG_LENT_STATS) != 0:
        publish_words(ctx, Int(buf.unsafe_ptr()), m * len(addresses), MEMBER_F64)
    var views = List[DeviceBuffer[DType.uint64]]()
    for j in range(len(addresses)):  # driver-loop: over the output blocks (one copy each)
        var view = buf.create_sub_buffer[DType.uint64](j * m, m)
        if (lent >> (ECG_LENT_STATS + j)) & 1 != 0:
            var stays = device_view[DType.uint64](ctx, addresses[j], m)
            ctx.enqueue_copy(dst_buf=stays, src_buf=view)
            views.append(view^)
            views.append(stays^)
            continue
        ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addresses[j]),
                         src_buf=view)
        views.append(view^)
    ctx.synchronize()
    _ = views^


# ================================================================ the drivers


def rows_refused_device(rows: Int, m: Int, cap: Int, limit: Int, monotone: Bool) raises -> Bool:
    """ecg/qrs.mojo `ecg_rows_check`'s question of an index table lent at device address `rows`: one launch, one word
    home."""
    if m <= 0 or cap <= 0:
        return False
    var ctx = _ecg_ctx()
    var there = device_view[DType.int32](ctx, rows, m * cap)
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(flag, Int32(0))
    ctx.enqueue_function[k_rows_refused](there.unsafe_ptr(), Int32(m), Int32(cap), Int64(limit),
                                         Int32(1) if monotone else Int32(0), flag.unsafe_ptr(),
                                         grid_dim=(_grid(m), 1, 1), block_dim=(ECG_TPB, 1, 1))
    var home = List[Int32](length=1, fill=Int32(0))
    _down_i(ctx, flag, 1, Int(home.unsafe_ptr()))
    _ = there^
    _ = flag^
    return home[0] != 0


def pt_detect_device(sig: Int, m: Int, n: Int, fs: Float64, design: PtDesign, beats: Int, counts: Int,
                     lent: Int = 0) raises:
    """ecg/qrs.mojo `pt_detect_host` on the device, step for step. `lent`: the module's lent word."""
    var ctx = _ecg_ctx()
    var total = m * n
    var e = n + 2 * design.edge
    var x = _up_f(ctx, sig, total, (lent & ECG_LENT_IN0) != 0)
    var sos = _up_f(ctx, Int(design.sos.unsafe_ptr()), 6 * design.nsec)
    var zic = _up_f(ctx, Int(design.zic.unsafe_ptr()), 2 * design.nsec)
    var filt = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    var work = ctx.enqueue_create_buffer[DType.float32](max(m * e, 1))
    var st = ctx.enqueue_create_buffer[DType.float32](max(m * 2 * design.nsec, 1))
    ctx.enqueue_function[k_pt_band](x.unsafe_ptr(), filt.unsafe_ptr(), sos.unsafe_ptr(), Int32(design.nsec),
                                    zic.unsafe_ptr(), work.unsafe_ptr(), st.unsafe_ptr(), Int32(m), Int32(n),
                                    Int32(design.edge), grid_dim=(_grid(m), 1, 1), block_dim=(ECG_TPB, 1, 1))
    var der = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    var sq = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    var mwi = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    ctx.enqueue_function[k_pt_diff](filt.unsafe_ptr(), der.unsafe_ptr(), sq.unsafe_ptr(), Int32(total), Int32(n),
                                    Float32(fs / 8.0), grid_dim=(_grid(total), 1, 1), block_dim=(ECG_TPB, 1, 1))
    ctx.enqueue_function[k_pt_integrate](sq.unsafe_ptr(), mwi.unsafe_ptr(), Int32(total), Int32(n),
                                         Int32(design.width), Float32(1.0 / Float64(design.width)),
                                         grid_dim=(_grid(total), 1, 1), block_dim=(ECG_TPB, 1, 1))
    var out = answer_words[DType.int32](ctx, beats, total, (lent & ECG_LENT_OUT0) != 0)
    var ws = ctx.enqueue_create_buffer[DType.int32](max(total, 1))
    var cnt = answer_words[DType.int32](ctx, counts, m, (lent & ECG_LENT_OUT1) != 0)
    ctx.enqueue_function[k_pt_decide](Int32(m), Int32(n), Float32(fs), filt.unsafe_ptr(), der.unsafe_ptr(),
                                      mwi.unsafe_ptr(), out.unsafe_ptr(), ws.unsafe_ptr(), cnt.unsafe_ptr(),
                                      grid_dim=(_grid(m), 1, 1), block_dim=(ECG_TPB, 1, 1))
    _down_i(ctx, out, total, beats, (lent & ECG_LENT_OUT0) != 0)
    _down_i(ctx, cnt, m, counts, (lent & ECG_LENT_OUT1) != 0)
    _ = x^
    _ = sos^
    _ = zic^
    _ = filt^
    _ = work^
    _ = st^
    _ = der^
    _ = sq^
    _ = mwi^
    _ = out^
    _ = ws^
    _ = cnt^


def correct_peaks_device(sig: Int, m: Int, n: Int, peaks: Int, k: Int, radius: Int, smooth: Int, direction: Int,
                         dst: Int, lent: Int = 0) raises:
    """ecg/qrs.mojo `correct_peaks_host` on the device. `lent`: the module's lent word."""
    if radius < 1:
        raise Error("ValueError: search_radius must be a positive number of samples")
    if smooth < 1:
        raise Error("ValueError: smooth_window_size must be a positive number of samples")
    var ctx = _ecg_ctx()
    var total = m * n
    var cells = m * k
    var x = _up_f(ctx, sig, total, (lent & ECG_LENT_IN0) != 0)
    var pk = _up[DType.int32](ctx, peaks, cells, (lent & ECG_LENT_IN1) != 0)
    var y = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    ctx.enqueue_function[k_cp_smooth](x.unsafe_ptr(), y.unsafe_ptr(), Int32(total), Int32(n), Int32(smooth),
                                      Float32(1.0 / Float64(smooth)), grid_dim=(_grid(total), 1, 1),
                                      block_dim=(ECG_TPB, 1, 1))
    var up = ctx.enqueue_create_buffer[DType.int32](max(cells, 1))
    var down = ctx.enqueue_create_buffer[DType.int32](max(cells, 1))
    var both = ctx.enqueue_create_buffer[DType.int32](max(cells, 1))
    ctx.enqueue_function[k_cp_shift](y.unsafe_ptr(), pk.unsafe_ptr(), Int32(cells), Int32(k), Int32(n), Int32(radius),
                                     up.unsafe_ptr(), down.unsafe_ptr(), both.unsafe_ptr(),
                                     grid_dim=(_grid(cells), 1, 1), block_dim=(ECG_TPB, 1, 1))
    var out = answer_words[DType.int32](ctx, dst, cells, (lent & ECG_LENT_OUT0) != 0)
    ctx.enqueue_function[k_cp_choose](y.unsafe_ptr(), pk.unsafe_ptr(), Int32(m), Int32(k), Int32(n), Int32(direction),
                                      up.unsafe_ptr(), down.unsafe_ptr(), both.unsafe_ptr(), out.unsafe_ptr(),
                                      grid_dim=(_grid(m), 1, 1), block_dim=(ECG_TPB, 1, 1))
    _down_i(ctx, out, cells, dst, (lent & ECG_LENT_OUT0) != 0)
    _ = x^
    _ = pk^
    _ = y^
    _ = up^
    _ = down^
    _ = both^
    _ = out^


def compare_device(m: Int, ref_i: Int, a: Int, test: Int, b: Int, window: Int, matching: Int,
                   stats: List[Int], lent: Int = 0) raises:
    """ecg/qrs.mojo `compare_host` on the device: one line per thread. `lent`: the module's lent word."""
    var ctx = _ecg_ctx()
    var rd = _up[DType.int32](ctx, ref_i, m * a, (lent & ECG_LENT_IN0) != 0)
    var td = _up[DType.int32](ctx, test, m * b, (lent & ECG_LENT_IN1) != 0)
    var md = answer_words[DType.int32](ctx, matching, m * a, (lent & ECG_LENT_OUT0) != 0)
    var sd = ctx.enqueue_create_buffer[DType.uint64](max(m * CMP_WORDS, 1))
    ctx.enqueue_function[k_cmp](Int32(m), rd.unsafe_ptr(), Int32(a), td.unsafe_ptr(), Int32(b), Int32(window),
                                md.unsafe_ptr(), sd.unsafe_ptr(), grid_dim=(_grid(m), 1, 1), block_dim=(ECG_TPB, 1, 1))
    _down_i(ctx, md, m * a, matching, (lent & ECG_LENT_OUT0) != 0)
    _down_blocks(ctx, sd, m, stats, lent)
    _ = rd^
    _ = td^
    _ = md^
    _ = sd^


def rr_device[T: DType, TO_SAMPLES: Bool](
    m: Int, beats: Int, k: Int, fs: Float64, seconds: Bool, min_rr: Float64, has_min: Bool, max_rr: Float64,
    has_max: Bool, rr: Int, counts: Int, lent: Int = 0,
) raises:
    """ecg/qrs.mojo `rr_host` on the device: one line per thread. `lent`: the module's lent word."""
    var ctx = _ecg_ctx()
    var bd = _up[T](ctx, beats, m * k, (lent & ECG_LENT_IN0) != 0)
    var rd = answer_words[DType.uint64](ctx, rr, m * k, (lent & ECG_LENT_OUT0) != 0)
    var cd = answer_words[DType.int32](ctx, counts, m, (lent & ECG_LENT_OUT1) != 0)
    ctx.enqueue_function[k_rr[T, TO_SAMPLES]](Int32(m), bd.unsafe_ptr(), Int32(k), dw(fs), Int32(1) if seconds else Int32(0),
                               dw(min_rr), Int32(1) if has_min else Int32(0), dw(max_rr),
                               Int32(1) if has_max else Int32(0), rd.unsafe_ptr(), cd.unsafe_ptr(),
                               grid_dim=(_grid(m), 1, 1), block_dim=(ECG_TPB, 1, 1))
    _down_w(ctx, rd, m * k, rr, (lent & ECG_LENT_OUT0) != 0)
    _down_i(ctx, cd, m, counts, (lent & ECG_LENT_OUT1) != 0)
    _ = bd^
    _ = rd^
    _ = cd^


def mean_hr_device(m: Int, rr: Int, k: Int, fs: Float64, seconds: Bool, min_rr: Float64, has_min: Bool,
                   max_rr: Float64, has_max: Bool, dst: Int, lent: Int = 0) raises:
    """ecg/qrs.mojo `mean_hr_host` on the device: one line per thread. `lent`: the module's lent word."""
    var ctx = _ecg_ctx()
    var rd = _up[DType.uint64](ctx, rr, m * k, (lent & ECG_LENT_IN0) != 0)
    var od = answer_words[DType.uint64](ctx, dst, m, (lent & ECG_LENT_OUT0) != 0)
    ctx.enqueue_function[k_mean_hr](Int32(m), rd.unsafe_ptr(), Int32(k), dw(fs), Int32(1) if seconds else Int32(0),
                                    dw(min_rr), Int32(1) if has_min else Int32(0), dw(max_rr),
                                    Int32(1) if has_max else Int32(0), od.unsafe_ptr(), grid_dim=(_grid(m), 1, 1),
                                    block_dim=(ECG_TPB, 1, 1))
    _down_w(ctx, od, m, dst, (lent & ECG_LENT_OUT0) != 0)
    _ = rd^
    _ = od^


def hrv_device(m: Int, beats: Int, k: Int, fs: Float64, dst: List[Int], lent: Int = 0) raises:
    """ecg/qrs.mojo `hrv_host` on the device: one line per thread. `lent`: the module's lent word."""
    var ctx = _ecg_ctx()
    var bd = _up[DType.int32](ctx, beats, m * k, (lent & ECG_LENT_IN0) != 0)
    var od = ctx.enqueue_create_buffer[DType.uint64](max(m * HRV_WORDS, 1))
    ctx.enqueue_function[k_hrv](Int32(m), bd.unsafe_ptr(), Int32(k), dw(1000.0 / fs), od.unsafe_ptr(),
                                grid_dim=(_grid(m), 1, 1), block_dim=(ECG_TPB, 1, 1))
    _down_blocks(ctx, od, m, dst, lent)
    _ = bd^
    _ = od^
