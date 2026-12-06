# SPDX-License-Identifier: Apache-2.0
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
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr
from core.d64_words import dw
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from signal.sig_body import SigPtr, sosfiltfilt_line, PAD_ODD
from ecg.qrs_body import (
    IP32, W64, CMP_WORDS, HRV_WORDS, pt_derivative_point, pt_square_point, pt_integrate_point, pt_line_body,
    cp_smooth_point, cp_shift_point, cp_lead_count, cp_line_choose, cmp_line_body, rr_line_body, mean_hr_line_body,
    hrv_line_body,
)
from ecg.qrs import PtDesign

comptime ECG_TPB = 256

comptime _ECG_DEVCTX_SLOT = (
    "MojolearnBiomedEcgContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnBiomedEcgContextFastV1"
)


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


def k_pt_decide(m: Int32, n: Int32, fs: Float32, f: SigPtr, w: SigPtr, beats: IP32, ws: IP32, counts: IP32):
    var line = _tid()
    if line >= Int(m):
        return
    pt_line_body(line, Int(n), fs, f, w, beats, ws, counts, Int(n))


def k_cp_smooth(x: SigPtr, y: SigPtr, total: Int32, n: Int32, width: Int32, inv: Float32):
    var cell = _tid()
    if cell >= Int(total):
        return
    cp_smooth_point(x, y, cell // Int(n), cell % Int(n), Int(n), Int(width), inv)


def k_cp_lead(peaks: IP32, m: Int32, k: Int32, radius: Int32, leads: IP32):
    var line = _tid()
    if line >= Int(m):
        return
    leads[line] = Int32(cp_lead_count(peaks, line, Int(k), Int(radius)))


def k_cp_shift(y: SigPtr, peaks: IP32, cells: Int32, k: Int32, n: Int32, radius: Int32, leads: IP32, up: IP32,
               down: IP32, both: IP32):
    var cell = _tid()
    if cell >= Int(cells):
        return
    var line = cell // Int(k)
    cp_shift_point(y, peaks, line, cell % Int(k), Int(k), Int(n), Int(radius), Int(leads[line]), up, down, both)


def k_cp_choose(y: SigPtr, peaks: IP32, m: Int32, k: Int32, n: Int32, direction: Int32, up: IP32, down: IP32,
                both: IP32, dst: IP32):
    var line = _tid()
    if line >= Int(m):
        return
    cp_line_choose(y, peaks, line, Int(k), Int(n), Int(direction), up, down, both, dst)


def k_cmp(m: Int32, ref: IP32, a: Int32, test: IP32, b: Int32, window: Int32, matching: IP32, stats: W64):
    var line = _tid()
    if line >= Int(m):
        return
    cmp_line_body(line, ref, Int(a), test, Int(b), Int(window), matching, stats, Int(m))


def k_rr(m: Int32, beats: IP32, k: Int32, fs: UInt64, seconds: Int32, lo: UInt64, has_min: Int32, hi: UInt64,
         has_max: Int32, rr: W64, counts: IP32):
    var line = _tid()
    if line >= Int(m):
        return
    rr_line_body(line, beats, Int(k), fs, seconds != 0, lo, has_min != 0, hi, has_max != 0, rr, counts)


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


# ================================================================ buffers


def _up_f(ctx: DeviceContext, address: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    return transfer_upload_ptr[DType.float32](
        ctx, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address), count, max(count, 1),
    )


def _up_i(ctx: DeviceContext, address: Int, count: Int) raises -> DeviceBuffer[DType.int32]:
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address), count, max(count, 1),
    )


def _up_w(ctx: DeviceContext, address: Int, count: Int) raises -> DeviceBuffer[DType.uint64]:
    return transfer_upload_ptr[DType.uint64](
        ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address), count, max(count, 1),
    )


def _down_i(ctx: DeviceContext, buf: DeviceBuffer[DType.int32], count: Int, address: Int) raises:
    if count <= 0:
        return
    var view = buf.create_sub_buffer[DType.int32](0, count)
    ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address), src_buf=view)
    ctx.synchronize()
    _ = view^


def _down_w(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], count: Int, address: Int) raises:
    if count <= 0:
        return
    var view = buf.create_sub_buffer[DType.uint64](0, count)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address), src_buf=view)
    ctx.synchronize()
    _ = view^


def _down_blocks(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], m: Int, addresses: List[Int]) raises:
    """Block j (m words) of `buf` into the caller's buffer at addresses[j]: one copy per block, then one wait."""
    if m <= 0:
        return
    var views = List[DeviceBuffer[DType.uint64]]()
    for j in range(len(addresses)):  # driver-loop: over the output blocks (one copy each)
        var view = buf.create_sub_buffer[DType.uint64](j * m, m)
        ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addresses[j]),
                         src_buf=view)
        views.append(view^)
    ctx.synchronize()
    _ = views^


# ================================================================ the drivers


def pt_detect_device(sig: Int, m: Int, n: Int, fs: Float64, design: PtDesign, beats: Int, counts: Int) raises:
    """ecg/qrs.mojo `pt_detect_host` on the device, step for step."""
    var ctx = process_ctx[_ECG_DEVCTX_SLOT]()
    var total = m * n
    var e = n + 2 * design.edge
    var x = _up_f(ctx, sig, total)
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
    var out = ctx.enqueue_create_buffer[DType.int32](max(total, 1))
    var ws = ctx.enqueue_create_buffer[DType.int32](max(total, 1))
    var cnt = ctx.enqueue_create_buffer[DType.int32](max(m, 1))
    ctx.enqueue_function[k_pt_decide](Int32(m), Int32(n), Float32(fs), filt.unsafe_ptr(), mwi.unsafe_ptr(),
                                      out.unsafe_ptr(), ws.unsafe_ptr(), cnt.unsafe_ptr(), grid_dim=(_grid(m), 1, 1),
                                      block_dim=(ECG_TPB, 1, 1))
    _down_i(ctx, out, total, beats)
    _down_i(ctx, cnt, m, counts)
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
                         dst: Int) raises:
    """ecg/qrs.mojo `correct_peaks_host` on the device."""
    if radius < 1:
        raise Error("ValueError: search_radius must be a positive number of samples")
    if smooth < 1:
        raise Error("ValueError: smooth_window_size must be a positive number of samples")
    var ctx = process_ctx[_ECG_DEVCTX_SLOT]()
    var total = m * n
    var cells = m * k
    var x = _up_f(ctx, sig, total)
    var pk = _up_i(ctx, peaks, cells)
    var y = ctx.enqueue_create_buffer[DType.float32](max(total, 1))
    ctx.enqueue_function[k_cp_smooth](x.unsafe_ptr(), y.unsafe_ptr(), Int32(total), Int32(n), Int32(smooth),
                                      Float32(1.0 / Float64(smooth)), grid_dim=(_grid(total), 1, 1),
                                      block_dim=(ECG_TPB, 1, 1))
    var leads = ctx.enqueue_create_buffer[DType.int32](max(m, 1))
    ctx.enqueue_function[k_cp_lead](pk.unsafe_ptr(), Int32(m), Int32(k), Int32(radius), leads.unsafe_ptr(),
                                    grid_dim=(_grid(m), 1, 1), block_dim=(ECG_TPB, 1, 1))
    var up = ctx.enqueue_create_buffer[DType.int32](max(cells, 1))
    var down = ctx.enqueue_create_buffer[DType.int32](max(cells, 1))
    var both = ctx.enqueue_create_buffer[DType.int32](max(cells, 1))
    ctx.enqueue_function[k_cp_shift](y.unsafe_ptr(), pk.unsafe_ptr(), Int32(cells), Int32(k), Int32(n), Int32(radius),
                                     leads.unsafe_ptr(), up.unsafe_ptr(), down.unsafe_ptr(), both.unsafe_ptr(),
                                     grid_dim=(_grid(cells), 1, 1), block_dim=(ECG_TPB, 1, 1))
    var out = ctx.enqueue_create_buffer[DType.int32](max(cells, 1))
    ctx.enqueue_function[k_cp_choose](y.unsafe_ptr(), pk.unsafe_ptr(), Int32(m), Int32(k), Int32(n), Int32(direction),
                                      up.unsafe_ptr(), down.unsafe_ptr(), both.unsafe_ptr(), out.unsafe_ptr(),
                                      grid_dim=(_grid(m), 1, 1), block_dim=(ECG_TPB, 1, 1))
    _down_i(ctx, out, cells, dst)
    _ = x^
    _ = pk^
    _ = y^
    _ = leads^
    _ = up^
    _ = down^
    _ = both^
    _ = out^


def compare_device(m: Int, ref: Int, a: Int, test: Int, b: Int, window: Int, matching: Int,
                   stats: List[Int]) raises:
    """ecg/qrs.mojo `compare_host` on the device: one line per thread."""
    var ctx = process_ctx[_ECG_DEVCTX_SLOT]()
    var rd = _up_i(ctx, ref, m * a)
    var td = _up_i(ctx, test, m * b)
    var md = ctx.enqueue_create_buffer[DType.int32](max(m * a, 1))
    var sd = ctx.enqueue_create_buffer[DType.uint64](max(m * CMP_WORDS, 1))
    ctx.enqueue_function[k_cmp](Int32(m), rd.unsafe_ptr(), Int32(a), td.unsafe_ptr(), Int32(b), Int32(window),
                                md.unsafe_ptr(), sd.unsafe_ptr(), grid_dim=(_grid(m), 1, 1), block_dim=(ECG_TPB, 1, 1))
    _down_i(ctx, md, m * a, matching)
    _down_blocks(ctx, sd, m, stats)
    _ = rd^
    _ = td^
    _ = md^
    _ = sd^


def rr_device(m: Int, beats: Int, k: Int, fs: Float64, seconds: Bool, min_rr: Float64, has_min: Bool, max_rr: Float64,
              has_max: Bool, rr: Int, counts: Int) raises:
    """ecg/qrs.mojo `rr_host` on the device: one line per thread."""
    var ctx = process_ctx[_ECG_DEVCTX_SLOT]()
    var bd = _up_i(ctx, beats, m * k)
    var rd = ctx.enqueue_create_buffer[DType.uint64](max(m * k, 1))
    var cd = ctx.enqueue_create_buffer[DType.int32](max(m, 1))
    ctx.enqueue_function[k_rr](Int32(m), bd.unsafe_ptr(), Int32(k), dw(fs), Int32(1) if seconds else Int32(0),
                               dw(min_rr), Int32(1) if has_min else Int32(0), dw(max_rr),
                               Int32(1) if has_max else Int32(0), rd.unsafe_ptr(), cd.unsafe_ptr(),
                               grid_dim=(_grid(m), 1, 1), block_dim=(ECG_TPB, 1, 1))
    _down_w(ctx, rd, m * k, rr)
    _down_i(ctx, cd, m, counts)
    _ = bd^
    _ = rd^
    _ = cd^


def mean_hr_device(m: Int, rr: Int, k: Int, fs: Float64, seconds: Bool, min_rr: Float64, has_min: Bool,
                   max_rr: Float64, has_max: Bool, dst: Int) raises:
    """ecg/qrs.mojo `mean_hr_host` on the device: one line per thread."""
    var ctx = process_ctx[_ECG_DEVCTX_SLOT]()
    var rd = _up_w(ctx, rr, m * k)
    var od = ctx.enqueue_create_buffer[DType.uint64](max(m, 1))
    ctx.enqueue_function[k_mean_hr](Int32(m), rd.unsafe_ptr(), Int32(k), dw(fs), Int32(1) if seconds else Int32(0),
                                    dw(min_rr), Int32(1) if has_min else Int32(0), dw(max_rr),
                                    Int32(1) if has_max else Int32(0), od.unsafe_ptr(), grid_dim=(_grid(m), 1, 1),
                                    block_dim=(ECG_TPB, 1, 1))
    _down_w(ctx, od, m, dst)
    _ = rd^
    _ = od^


def hrv_device(m: Int, beats: Int, k: Int, fs: Float64, dst: List[Int]) raises:
    """ecg/qrs.mojo `hrv_host` on the device: one line per thread."""
    var ctx = process_ctx[_ECG_DEVCTX_SLOT]()
    var bd = _up_i(ctx, beats, m * k)
    var od = ctx.enqueue_create_buffer[DType.uint64](max(m * HRV_WORDS, 1))
    ctx.enqueue_function[k_hrv](Int32(m), bd.unsafe_ptr(), Int32(k), dw(1000.0 / fs), od.unsafe_ptr(),
                                grid_dim=(_grid(m), 1, 1), block_dim=(ECG_TPB, 1, 1))
    _down_blocks(ctx, od, m, dst)
    _ = bd^
    _ = od^
