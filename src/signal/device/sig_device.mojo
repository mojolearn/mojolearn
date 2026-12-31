# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The signal family on the device (lane nf-signal, 2026-12-01); the arithmetic is signal/sig_body.mojo's, the host
column is signal/host/sig_host.mojo (the same bodies, the same words).

ONE UPLOAD OF EACH OPERAND, ONE LAUNCH, ONE DOWNLOAD OF EACH RESULT. Every launch covers every line of the call:
  sig_fir_kernel / sig_fir_zf_kernel   one thread per output word / final-state word (lfilter with a = [1])
  sig_upfirdn_kernel                   one thread per output word (upfirdn, resample_poly)
  sig_iir_kernel, sig_sos_kernel,
  sig_filtfilt_kernel,
  sig_sosfiltfilt_kernel               one thread per line: the DF2T recurrence over the line's samples is sequential
                                       by nature; the states (and filtfilt's forward pass) live in a device
                                       workspace the launch sizes, never in the thread's frame (AGENTS.md part 6:
                                       a per-thread frame is reserved for every device thread)
A spectral call's window, its scale and istft's norm are made here too (signal/device/window_device.mojo, lane w778).
The host does no arithmetic on values between the upload and the download: a filter's coefficient and
initial-state tables are made by the door (float64 designs rounded once) and uploaded with the input. The public
designs (get_window, firwin, butter, cheby1, cheby2, lfilter_zi, sosfilt_zi) run here as SIG_OP_DESIGN
(signal/device/design_device.mojo, lane gpu-owed-2).
WELCH (welch, periodogram): sig_wstat_kernel (one thread per segment: its mean and slope), sig_wseg_kernel (one per
segment word: detrended, windowed), the FFT family's device pass over every segment at once
(x_fft/device/fft_device.mojo `fft_device_pass`, on this binding's context, its tables kept in the FFT family's
store), sig_wpower_kernel (one thread per output word: the average over the segments). One download.
(lane w678) average='median': sig_wmedian_kernel / sig_csd_median_kernel, one thread per bin, each writing its nseg
values over its own words of the segment spectra and selecting the median there (audit w678a: one copy, no
workspace). csd of x and y of different shapes: each input's rows over its own lines (sig_wstat_kernel[PAD=True]:
zeros past a line's n) and sig_csd_bc_kernel / sig_csd_median_bc_kernel map each output line to its x and y lines
over the uploaded geometry table (the broadcast median over a workspace of 2 nseg words an output bin, made for it
only). Every such choice is a kernel or a compile-time variant picked once per launch; the one-shape launches take
the arguments they took before.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
# lane w890: an operand lent on the device, an answer that stays there (signal/sig_plan.mojo ARRAYS ON THE DEVICE)
from core.device_lent import device_answer_end, device_view
from core.d64_words import dgt
from core.fn_entry_kit import FN_F32, FN_F64
from core.fold_x_wide import fold_x_wide_fill
from core.hostptr import f32_ptr
from core.neural_context import process_ctx
from core.session_queue import SIGNAL_CTX_SLOT
from core.transfer import transfer_upload_ptr, transfer_download_f32_into
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from std.memory import bitcast
from signal.sig_body import (
    fir_point, fir_zf_point, iir_line, sos_line, filtfilt_line, sosfiltfilt_line, upfirdn_point, welch_stat_point,
    welch_seg_point, welch_power_point, stft_out_point, csd_point, istft_point, dwt_point, idwt_point, cwt_point,
    cusum_line, SIG_DETREND_NONE, gust_line, csd_src_line, welch_median_point, csd_median_point,
    idwt_point_periodic, wave_more, every_point,
)
from core.signal_lengths import PAD_NONE
from signal.sig_plan import (
    SigProgram, SIG_OP_FIR, SIG_OP_IIR, SIG_OP_SOS, SIG_OP_FILTFILT, SIG_OP_SOSFILTFILT, SIG_OP_UPFIRDN, SIG_OP_WELCH,
    SIG_OP_STFT, SIG_OP_CSD, SIG_OP_ISTFT, SIG_OP_DWT, SIG_OP_IDWT, SIG_OP_CWT, SIG_OP_CUSUM, SIG_WORDS,
    welch_centre, welch_sxx, sig_program_read, sig_program_count, SIG_AVG_MEDIAN, SIG_ON_ANSWER, SIG_ON_SECOND,
    SIG_ON_STATE, SIG_ON_TABLES, SIG_ON_X,
)
from signal.changepoint import (
    pelt_body, bocpd_body, pelt_int_words, pelt_d64_words, bocpd_d64_words, pelt_check,
)
from signal.sig_plan import SIG_OP_PELT, SIG_OP_BOCPD, SIG_OP_DESIGN
from signal.sig_plan import SIG_OP_DETREND, SIG_OP_CONV, SIG_OP_FFTCONV, SIG_OP_INTEGRATE
from signal.sig_body import (
    SIG_DETREND_LINEAR, detrend_run_point, detrend_meet_point, detrend_point, conv_point, fftconv_mul_point,
    fftconv_crop_point, conv_point_t, conv_int_store, CONV_OUT_F32, CONV_OUT_I64, CONV_OUT_I32,
)
from signal.integ_body import (
    INTEG_REC, INTEG_TRAPEZOID, INTEG_SIMPSON, INTEG_CUMULATIVE_SIMPSON, INTEG_ROMB, integ_runs, integ_run_point,
    integ_final_point, integ_prefix_point, integ_cumulative_point,
)
from signal.device.design_device import design_run_device
from signal.device.ntt_device import ntt_conv_device
from signal.device.window_device import istft_norm_device, window_device
from core.device_zero import enqueue_fill
from signal.gust import gust_rows
from signal.device.gust_device import gust_tables_device
from x_fft.fft_plan import FftPass
from x_fft.device.fft_device import fft_device_pass

#: Threads per block of every launch.
comptime SIG_TPB = 256

#: This binding's process DeviceContext slot (one per tier, as every binding names its own). The session's queue
#: (core/session_queue.mojo SIGNAL_CTX_SLOT, the same two names as before): the samples a Session lent are read where
#: they lie by every run, with nothing lent for the call.
comptime _SIG_DEVCTX_SLOT = SIGNAL_CTX_SLOT

#: The staging pool of the downloads.
comptime _SIG_POOL = "MojolearnXSignalDownloadV1"


def sig_fir_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    zi: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nc: Int32,
    has_zi: Int32,
    n: Int32,
    inner: Int32,
):
    """Output word e = line x n + t of every line (`fir_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var nn = Int(n)
    var line = e // nn
    fir_point(x, y, b, Int(nc), zi, has_zi != 0, line, e - line * nn, nn, Int(inner))


def sig_fir_zf_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    zf: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    zi: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nc: Int32,
    has_zi: Int32,
    n: Int32,
    inner: Int32,
):
    """Final-state word e = line x (nc - 1) + i of every line (`fir_zf_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var per = Int(nc) - 1
    var line = e // per
    fir_zf_point(x, zf, b, Int(nc), zi, has_zi != 0, line, e - line * per, Int(n), Int(inner))


def sig_upfirdn_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    h: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nh: Int32,
    up: Int32,
    down: Int32,
    r: Int32,
    pre: Int32,
    n_in: Int32,
    n_out: Int32,
    inner: Int32,
):
    """Output word e = line x n_out + m of every line (`upfirdn_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var no = Int(n_out)
    var line = e // no
    upfirdn_point(x, y, h, Int(nh), Int(up), Int(down), Int(r), Int(pre), line, e - line * no, Int(n_in), no,
                  Int(inner))


def sig_iir_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    st: MutPointer[Float32, MutAnyOrigin],
    zi: MutPointer[Float32, MutAnyOrigin],
    zf: MutPointer[Float32, MutAnyOrigin],
    lines: Int32,
    nc: Int32,
    has_zi: Int32,
    has_zf: Int32,
    n: Int32,
    inner: Int32,
):
    """Line `line` of lfilter(b, a, x) (`iir_line`)."""
    var line = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if line >= Int(lines):
        return
    iir_line(x, y, b, a, Int(nc), st, zi, has_zi != 0, zf, has_zf != 0, line, Int(n), Int(inner))


def sig_sos_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    sos: MutPointer[Float32, MutAnyOrigin],
    st: MutPointer[Float32, MutAnyOrigin],
    zi: MutPointer[Float32, MutAnyOrigin],
    zf: MutPointer[Float32, MutAnyOrigin],
    lines: Int32,
    nsec: Int32,
    has_zi: Int32,
    has_zf: Int32,
    n: Int32,
    inner: Int32,
):
    """Line `line` of sosfilt(sos, x) (`sos_line`)."""
    var line = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if line >= Int(lines):
        return
    sos_line(x, y, sos, Int(nsec), st, zi, has_zi != 0, zf, has_zf != 0, line, Int(lines), Int(n), Int(inner))


def sig_filtfilt_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    zic: MutPointer[Float32, MutAnyOrigin],
    work: MutPointer[Float32, MutAnyOrigin],
    st: MutPointer[Float32, MutAnyOrigin],
    lines: Int32,
    nc: Int32,
    n: Int32,
    inner: Int32,
    edge: Int32,
    padtype: Int32,
):
    """Line `line` of filtfilt(b, a, x) (`filtfilt_line`)."""
    var line = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if line >= Int(lines):
        return
    filtfilt_line(x, y, b, a, Int(nc), zic, work, st, line, Int(n), Int(inner), Int(edge), Int(padtype))


def sig_gust_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    pt: MutPointer[Float32, MutAnyOrigin],
    wt: MutPointer[Float32, MutAnyOrigin],
    work: MutPointer[Float32, MutAnyOrigin],
    st: MutPointer[Float32, MutAnyOrigin],
    lines: Int32,
    nc: Int32,
    n: Int32,
    inner: Int32,
    m: Int32,
):
    """lane w671: line `line` of filtfilt(b, a, x, method='gust') (`gust_line`)."""
    var line = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if line >= Int(lines):
        return
    gust_line(x, y, b, a, Int(nc), pt, wt, Int(m), work, st, line, Int(n), Int(inner))


def sig_sosfiltfilt_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    sos: MutPointer[Float32, MutAnyOrigin],
    zic: MutPointer[Float32, MutAnyOrigin],
    work: MutPointer[Float32, MutAnyOrigin],
    st: MutPointer[Float32, MutAnyOrigin],
    lines: Int32,
    nsec: Int32,
    n: Int32,
    inner: Int32,
    edge: Int32,
    padtype: Int32,
):
    """Line `line` of sosfiltfilt(sos, x) (`sosfiltfilt_line`)."""
    var line = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if line >= Int(lines):
        return
    sosfiltfilt_line(x, y, sos, Int(nsec), zic, work, st, line, Int(n), Int(inner), Int(edge), Int(padtype))


def sig_every_kernel(
    full: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    n: Int32,
    n_out: Int32,
    inner: Int32,
    every: Int32,
):
    """Output word e = line x n_out + k: the filtered line's sample k x every (`every_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e < Int(total):
        every_point(full, y, e, Int(n), Int(n_out), Int(inner), Int(every))


def sig_wstat_kernel[PAD: Bool](
    x: MutPointer[Float32, MutAnyOrigin],
    x2: MutPointer[Float32, MutAnyOrigin],
    stats: MutPointer[Float32, MutAnyOrigin],
    rows: Int32,
    units: Int32,
    nseg: Int32,
    n: Int32,
    inner: Int32,
    n2: Int32,
    inner2: Int32,
    nperseg: Int32,
    step: Int32,
    detrend: Int32,
    centre: Float32,
    sxx: Float32,
):
    """Segment row u of every line (`welch_stat_point[PAD]`); rows from `units` on are the second input's (csd),
    read over (n2, inner2) (lane w678: y's own length and lines; n and inner for one shape). PAD: zeros past a
    line's n (csd of different lengths), chosen once per launch."""
    var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if u >= Int(rows):
        return
    var ns = Int(nseg)
    var un = Int(units)
    var r = u - un if u >= un else u
    var line = r // ns
    if u >= un:
        welch_stat_point[PAD](x2, stats, line, r - line * ns, u, Int(n2), Int(inner2), Int(nperseg), Int(step),
                              Int(detrend), centre, sxx)
    else:
        welch_stat_point[PAD](x, stats, line, r - line * ns, u, Int(n), Int(inner), Int(nperseg), Int(step),
                              Int(detrend), centre, sxx)


def sig_wseg_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    x2: MutPointer[Float32, MutAnyOrigin],
    segs: MutPointer[Float32, MutAnyOrigin],
    win: MutPointer[Float32, MutAnyOrigin],
    stats: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    units: Int32,
    nseg: Int32,
    n: Int32,
    inner: Int32,
    n2: Int32,
    inner2: Int32,
    nperseg: Int32,
    step: Int32,
    detrend: Int32,
    centre: Float32,
    edge: Int32,
    padtype: Int32,
):
    """Segment word e = u x nperseg + i of every segment row (`welch_seg_point`); rows from `units` on are the
    second input's (csd), read over (n2, inner2) (lane w678; n and inner for one shape)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var np = Int(nperseg)
    var ns = Int(nseg)
    var un = Int(units)
    var u = e // np
    var r = u - un if u >= un else u
    var line = r // ns
    if u >= un:
        welch_seg_point(x2, segs, win, stats, line, r - line * ns, u, e - u * np, Int(n2), Int(inner2), np, Int(step),
                        Int(detrend), centre, Int(edge), Int(padtype))
    else:
        welch_seg_point(x, segs, win, stats, line, r - line * ns, u, e - u * np, Int(n), Int(inner), np, Int(step),
                        Int(detrend), centre, Int(edge), Int(padtype))


def sig_wpower_kernel(
    spec: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nseg: Int32,
    keep: Int32,
    inner: Int32,
    nfft: Int32,
    onesided: Int32,
    scale: MutPointer[Float32, MutAnyOrigin],
):
    """Output word e = line x keep + k of every line (`welch_power_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var kp = Int(keep)
    var line = e // kp
    welch_power_point(spec, y, line, e - line * kp, Int(nseg), kp, Int(inner), Int(nfft), onesided != 0, scale[unsafe_offset=0])


def sig_stft_kernel(
    spec: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nseg: Int32,
    keep: Int32,
    inner: Int32,
    nfft: Int32,
    onesided: Int32,
    scale: MutPointer[Float32, MutAnyOrigin],
    mode: Int32,
):
    """Output word e = (line x keep + k) x nseg + s (`stft_out_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var ns = Int(nseg)
    var kp = Int(keep)
    var line = e // (kp * ns)
    var rest = e - line * kp * ns
    var k = rest // ns
    stft_out_point(spec, y, line, k, rest - k * ns, ns, kp, Int(inner), Int(nfft), onesided != 0, scale[unsafe_offset=0], Int(mode))


def sig_csd_kernel(
    spec: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nseg: Int32,
    units: Int32,
    keep: Int32,
    inner: Int32,
    nfft: Int32,
    onesided: Int32,
    scale: MutPointer[Float32, MutAnyOrigin],
):
    """Output word e = line x keep + k (`csd_point`): x and y of one shape, output line `line` reads x's and y's line
    `line` (the launch and its arguments as before lane w678)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var kp = Int(keep)
    var line = e // kp
    csd_point(spec, y, line, line, line, e - line * kp, Int(nseg), Int(units), kp, Int(inner), Int(nfft),
              onesided != 0, scale[unsafe_offset=0])


def sig_csd_bc_kernel(
    spec: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    geo: MutPointer[Int64, MutAnyOrigin],
    total: Int32,
    nseg: Int32,
    units: Int32,
    keep: Int32,
    inner: Int32,
    nfft: Int32,
    onesided: Int32,
    scale: MutPointer[Float32, MutAnyOrigin],
):
    """lane w678 (its own kernel since audit w678a, so the one-shape launch takes no table): output word e of csd of
    x and y of different shapes (`csd_point`), the output line's x and y lines by `csd_src_line` over the uploaded
    geometry table `geo`."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var kp = Int(keep)
    var line = e // kp
    csd_point(spec, y, line, csd_src_line(geo, line, 0), csd_src_line(geo, line, 1), e - line * kp, Int(nseg),
              Int(units), kp, Int(inner), Int(nfft), onesided != 0, scale[unsafe_offset=0])


def sig_wmedian_kernel(
    spec: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nseg: Int32,
    keep: Int32,
    inner: Int32,
    nfft: Int32,
    onesided: Int32,
    scale: MutPointer[Float32, MutAnyOrigin],
    bias: Float32,
):
    """lane w678: bin e = line x keep + k of welch(average='median') (`welch_median_point`: the bin's powers written
    over its own words of `spec`, selected there; audit w678a, no workspace)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var kp = Int(keep)
    var line = e // kp
    welch_median_point(spec, y, line, e - line * kp, Int(nseg), kp, Int(inner), Int(nfft), onesided != 0, scale[unsafe_offset=0], bias)


def sig_csd_median_kernel(
    spec: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nseg: Int32,
    units: Int32,
    keep: Int32,
    inner: Int32,
    nfft: Int32,
    onesided: Int32,
    scale: MutPointer[Float32, MutAnyOrigin],
    bias: Float32,
):
    """lane w678: bin e = line x keep + k of csd(average='median') of x and y of one shape (`csd_median_point[False]`:
    the products written over the bin's own X_k words of `spec`, selected there; audit w678a, no workspace)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var kp = Int(keep)
    var line = e // kp
    csd_median_point[False](spec, y, spec, line, line, line, e - line * kp, Int(nseg), Int(units), kp, Int(inner),
                            Int(nfft), onesided != 0, scale[unsafe_offset=0], bias)


def sig_csd_median_bc_kernel(
    spec: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    work: MutPointer[Float32, MutAnyOrigin],
    geo: MutPointer[Int64, MutAnyOrigin],
    total: Int32,
    nseg: Int32,
    units: Int32,
    keep: Int32,
    inner: Int32,
    nfft: Int32,
    onesided: Int32,
    scale: MutPointer[Float32, MutAnyOrigin],
    bias: Float32,
):
    """lane w678: bin e = line x keep + k of csd(average='median') of x and y of different shapes
    (`csd_median_point[True]`: its 2 nseg words of the workspace `work`; the output line's x and y lines by
    `csd_src_line` over `geo`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var kp = Int(keep)
    var line = e // kp
    csd_median_point[True](spec, y, work, line, csd_src_line(geo, line, 0), csd_src_line(geo, line, 1), e - line * kp,
                           Int(nseg), Int(units), kp, Int(inner), Int(nfft), onesided != 0, scale[unsafe_offset=0], bias)


def sig_istft_kernel(
    xsub: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    fac: MutPointer[Float32, MutAnyOrigin],
    norm: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    nseg: Int32,
    nperseg: Int32,
    step: Int32,
    nfft: Int32,
    crop: Int32,
    n_out: Int32,
):
    """Output word e = line x n_out + j (`istft_point`)."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var no = Int(n_out)
    var line = e // no
    istft_point(xsub, y, fac, norm, line, e - line * no, Int(nseg), Int(nperseg), Int(step), Int(nfft), Int(crop), no)


def sig_istft2_kernel(
    xsub: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    fac: MutPointer[Float32, MutAnyOrigin],
    norm: MutPointer[Float32, MutAnyOrigin],
    units: Int32,
    nseg: Int32,
    nperseg: Int32,
    step: Int32,
    nfft: Int32,
    crop: Int32,
    n_out: Int32,
):
    """lane w671: unit u = 2 (line x n_out + j) + part of a two-sided istft (`istft_point[2, part]`): the real or the
    imaginary word of the complex output."""
    var u = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if u >= Int(units):
        return
    var no = Int(n_out)
    var e = u // 2
    var line = e // no
    if u - 2 * e == 0:
        istft_point[2, 0](xsub, y, fac, norm, line, e - line * no, Int(nseg), Int(nperseg), Int(step), Int(nfft),
                          Int(crop), no)
    else:
        istft_point[2, 1](xsub, y, fac, norm, line, e - line * no, Int(nseg), Int(nperseg), Int(step), Int(nfft),
                          Int(crop), no)


def sig_wave_kernel[MORE: Bool](
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    second: MutPointer[Float32, MutAnyOrigin],
    b: MutPointer[Float32, MutAnyOrigin],
    a: MutPointer[Float32, MutAnyOrigin],
    total: Int32,
    op: Int32,
    nc: Int32,
    n: Int32,
    n_out: Int32,
    inner: Int32,
    mode: Int32,
    na: Int32,
    negsq: Float32,
):
    """Output word e = line x n_out + o of dwt (cA into y, cD into `second`), idwt (cA in x, cD in `second`) or one
    cwt scale. MORE (lane w768a, `wave_more`: chosen once per launch): dwt or idwt under the modes of the second body."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(total):
        return
    var no = Int(n_out)
    var line = e // no
    var o = e - line * no
    comptime if MORE:
        if Int(op) == SIG_OP_DWT:
            dwt_point[True](x, y, second, b, a, Int(nc), line, o, Int(n), no, Int(inner), Int(mode))
        else:
            idwt_point_periodic(x, second, b, a, Int(nc), line, o, Int(na), Int(n), no, Int(inner), y)
        return
    if Int(op) == SIG_OP_DWT:
        dwt_point(x, y, second, b, a, Int(nc), line, o, Int(n), no, Int(inner), Int(mode))
    elif Int(op) == SIG_OP_IDWT:
        idwt_point(x, second, b, a, Int(nc), line, o, Int(na), Int(n), no, Int(inner), y)
    else:
        cwt_point(x, y, b, Int(nc), Int(mode), negsq, line, o, Int(n), Int(inner))


def sig_cusum_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    sp: MutPointer[Float32, MutAnyOrigin],
    sn: MutPointer[Float32, MutAnyOrigin],
    lines: Int32,
    n: Int32,
    inner: Int32,
    target: Float32,
    k: Float32,
):
    """Line `line` of cusum (`cusum_line`)."""
    var line = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if line >= Int(lines):
        return
    cusum_line(x, sp, sn, line, Int(n), Int(inner), target, k)


comptime _DP = MutPointer[UInt64, MutAnyOrigin]
comptime _IP = MutPointer[Int64, MutAnyOrigin]


def sig_pelt_kernel(x: _DP, n: Int32, d: Int32, min_size: Int32, jump: Int32, pen: UInt64, dst: _IP, iw: _IP,
                    fw: _DP, series: Int32):
    """One series per thread: `pelt_body` (signal/changepoint.mojo) over this series' slice of the workspaces
    (lane cov-nf-a, the GPU-gap round). The public call passes one series."""
    var s = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if s >= Int(series):
        return
    var nn = Int(n)
    var dd = Int(d)
    pelt_body(x.unsafe_offset(s * nn * dd), nn, dd, Int(min_size), Int(jump), pen, dst.unsafe_offset(s * (nn + 1)),
              iw.unsafe_offset(s * pelt_int_words(nn)), fw.unsafe_offset(s * pelt_d64_words(nn, dd)))


def sig_bocpd_kernel(x: _DP, n: Int32, lam: UInt64, alpha: UInt64, beta: UInt64, kappa: UInt64, mu: UInt64,
                     rr: _DP, maxes: _IP, fw: _DP, series: Int32):
    """One series per thread: `bocpd_body` (signal/changepoint.mojo) over this series' slices."""
    var s = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if s >= Int(series):
        return
    var nn = Int(n)
    bocpd_body(x.unsafe_offset(s * nn), nn, lam, alpha, beta, kappa, mu, rr.unsafe_offset(s * (nn + 1) * (nn + 1)), maxes.unsafe_offset(s * (nn + 1)),
               fw.unsafe_offset(s * bocpd_d64_words(nn)))


def _up64(ctx: DeviceContext, addr: Int, count: Int) raises -> DeviceBuffer[DType.uint64]:
    """`count` float64 words at `addr` (as their UInt64 bits) on the device; below 0 `addr` is the word of a hand-off slot,
    whose float32 words are widened exactly there, or whose float64 ones are copied (core/fold_x_wide.mojo)."""
    if addr < 0:
        var wide = ctx.enqueue_create_buffer[DType.uint64](count)
        var narrow = fold_x_wide_fill(ctx, wide, addr, count)
        ctx.synchronize()
        _ = narrow^  # read by the launch the wait ended
        return wide^
    return transfer_upload_ptr[DType.uint64](
        ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr), count, count,
    )


def _down_u64(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], n: Int, addr: Int) raises:
    var view = buf.create_sub_buffer[DType.uint64](0, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^


def _down_i64(ctx: DeviceContext, buf: DeviceBuffer[DType.int64], n: Int, addr: Int) raises:
    var view = buf.create_sub_buffer[DType.int64](0, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^


def _changepoint_device(ctx: DeviceContext, p: SigProgram) raises:
    """PELT (p.nc dimensions, the float64 bits of pen in w19) and BOCPD (the five float64 parameters in w19 .. w23)
    on the device: the series up once, one launch (one series per thread; a batch of one here), the results down
    once (lane cov-nf-a, the GPU-gap round)."""
    var n = p.n
    if p.op == SIG_OP_PELT:
        var x = _up64(ctx, p.x, n * p.nc)
        var dst = ctx.enqueue_create_buffer[DType.int64](n + 1)
        var iw = ctx.enqueue_create_buffer[DType.int64](pelt_int_words(n))
        var fw = ctx.enqueue_create_buffer[DType.uint64](pelt_d64_words(n, p.nc))
        ctx.enqueue_function[sig_pelt_kernel](
            x.unsafe_ptr(), Int32(n), Int32(p.nc), Int32(p.p0), Int32(p.p1), UInt64(p.w19), dst.unsafe_ptr(),
            iw.unsafe_ptr(), fw.unsafe_ptr(), Int32(1), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )
        _down_i64(ctx, dst, n + 1, p.y)
        _ = x^
        _ = dst^
        _ = iw^
        _ = fw^
        pelt_check(p.y)
        return
    var x: DeviceBuffer[DType.uint64]
    if p.there(SIG_ON_X):
        x = device_view[DType.uint64](ctx, p.x, n)
    else:
        x = _up64(ctx, p.x, n)
    var big = n + 1
    var stays = p.there(SIG_ON_ANSWER)
    var rr: DeviceBuffer[DType.uint64]
    var maxes: DeviceBuffer[DType.int64]
    if stays:
        rr = device_view[DType.uint64](ctx, p.y, big * big)
        maxes = device_view[DType.int64](ctx, p.zf, big)
    else:
        rr = ctx.enqueue_create_buffer[DType.uint64](big * big)
        maxes = ctx.enqueue_create_buffer[DType.int64](big)
    var fw = ctx.enqueue_create_buffer[DType.uint64](bocpd_d64_words(n))
    ctx.enqueue_function[sig_bocpd_kernel](
        x.unsafe_ptr(), Int32(n), UInt64(p.w19), UInt64(p.w20), UInt64(p.w21), UInt64(p.w22), UInt64(p.w23),
        rr.unsafe_ptr(), maxes.unsafe_ptr(), fw.unsafe_ptr(), Int32(1), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
    )
    if stays:
        device_answer_end(ctx, p.y, big * big, FN_F64)
    else:
        _down_u64(ctx, rr, big * big, p.y)
        _down_i64(ctx, maxes, big, p.zf)
    _ = x^
    _ = rr^
    _ = maxes^
    _ = fw^


def _grid(total: Int) -> Int:
    return max((total + SIG_TPB - 1) // SIG_TPB, 1)


def _up(ctx: DeviceContext, addr: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """`count` words at `addr` on the device; an absent operand (addr 0 or no words) is a one-word buffer the
    kernels never index."""
    if addr == 0 or count < 1:
        return ctx.enqueue_create_buffer[DType.float32](1)
    return transfer_upload_ptr[DType.float32](ctx, f32_ptr(addr), count, count)


# lane w890 (signal/sig_plan.mojo ARRAYS ON THE DEVICE): an operand is uploaded once, or read where it lies; an answer is
# downloaded, or written where it stays. One bit test an array, once a program; the kernels are the same.


def _operand(ctx: DeviceContext, p: SigProgram, place: Int, addr: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """`_up` of an operand, or the view of one lent on the device."""
    if p.there(place):
        return device_view[DType.float32](ctx, addr, count)
    return _up(ctx, addr, count)


def _table(ctx: DeviceContext, p: SigProgram, addr: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """`_up` of a filter's table, or the view of one made on the device (lane w1281); an absent one is `_up`'s one word."""
    if p.there(SIG_ON_TABLES) and addr != 0 and count > 0:
        return device_view[DType.float32](ctx, addr, count)
    return _up(ctx, 0 if p.there(SIG_ON_TABLES) else addr, count)


def _operand64(ctx: DeviceContext, p: SigProgram, place: Int, addr: Int, count: Int) raises -> DeviceBuffer[DType.uint64]:
    """`_up64` of an operand, or the view of one lent on the device."""
    if p.there(place):
        return device_view[DType.uint64](ctx, addr, count)
    return _up64(ctx, addr, count)


def sig_climbs_kernel(x: _DP, block: Int64, step: Int64, count: Int64, fell: _IP):
    """One thread a word: 1 stored where a sample is not above the one `step` words before it on its axis (`block` words a
    whole axis). Only 1 is ever stored, so the threads' order does not matter."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count) and i % Int(block) >= Int(step) and not dgt(x[unsafe_offset=i], x[unsafe_offset=i - Int(step)]):
        fell[unsafe_offset=0] = Int64(1)


def sig_climbs_device(address: Int, count: Int, n: Int, step: Int) raises -> Bool:
    """Whether the `count` float64 words at device `address` increase along their axis of n samples `step` words apart:
    signal/fn_entry.mojo `_check_increasing`'s pass over them, where they lie. One word comes back, with its wait."""
    var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
    var x = device_view[DType.uint64](ctx, address, count)
    var fell = ctx.enqueue_create_buffer[DType.int64](1)
    ctx.enqueue_memset(fell, Int64(0))
    ctx.enqueue_function[sig_climbs_kernel](
        x.unsafe_ptr(), Int64(n * step), Int64(step), Int64(count), fell.unsafe_ptr(),
        grid_dim=(_grid(count), 1, 1), block_dim=(SIG_TPB, 1, 1),
    )
    var word = List[Int64](length=1, fill=Int64(0))
    _down_i64(ctx, fell, 1, Int(word.unsafe_ptr()))
    _ = x^
    _ = fell^
    return word[0] == 0


def _answer(ctx: DeviceContext, p: SigProgram, addr: Int, words: Int) raises -> DeviceBuffer[DType.float32]:
    """What the last launch writes: the answer's own device memory, else a buffer to download."""
    if p.there(SIG_ON_ANSWER):
        return device_view[DType.float32](ctx, addr, words)
    return ctx.enqueue_create_buffer[DType.float32](words)


def _land(ctx: DeviceContext, p: SigProgram, buf: DeviceBuffer[DType.float32], words: Int, addr: Int,
          last: Bool = True) raises:
    """The end of an answer: downloaded (waits inside), or published where it is; `last`: the program's one wait then."""
    if p.there(SIG_ON_ANSWER):
        device_answer_end(ctx, addr, words, FN_F32, last)
        return
    transfer_download_f32_into[_SIG_POOL](ctx, buf, words, f32_ptr(addr))


def sig_run_device(p: SigProgram) raises:
    """RUN on the device: the operands up once, one launch (two for lfilter's FIR form with final states), the
    results down once."""
    var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
    if p.op == SIG_OP_DESIGN:
        # lane gpu-owed-2 (2026-12-02): the designs on the device (signal/device/design_device.mojo); before, the
        # door made them on the host for every device
        design_run_device(ctx, p)
        return
    if p.op == SIG_OP_PELT or p.op == SIG_OP_BOCPD:
        _changepoint_device(ctx, p)
        return
    # lane w530-t15: detrend, the convolutions and the integrals (the host column's units, one thread each)
    if p.op == SIG_OP_DETREND:
        _detrend_device(ctx, p)
        return
    if p.op == SIG_OP_CONV:
        _conv_device(ctx, p)
        return
    if p.op == SIG_OP_FFTCONV:
        _fftconv_device(ctx, p)
        return
    if p.op == SIG_OP_INTEGRATE:
        _integrate_device(ctx, p)
        return
    if p.op == SIG_OP_WELCH or p.op == SIG_OP_STFT or p.op == SIG_OP_CSD:
        _segments_device(ctx, p)
        return
    if p.op == SIG_OP_ISTFT:
        _istft_device(ctx, p)
        return
    if p.op == SIG_OP_DWT or p.op == SIG_OP_IDWT or p.op == SIG_OP_CWT or p.op == SIG_OP_CUSUM:
        _wavelet_device(ctx, p)
        return
    if p.op == SIG_OP_FILTFILT and p.p2 != 0:
        _gust_device(ctx, p)
        return
    var lines = p.lines()
    var per_line = p.states()
    var x = _operand(ctx, p, SIG_ON_X, p.x, lines * p.n)
    var b = _table(ctx, p, p.b, p.coef_words())
    var a = _table(ctx, p, p.a, p.nc if p.a != 0 else 0)
    var zic = _table(ctx, p, p.c, per_line if p.c != 0 else 0)
    var zi = _operand(ctx, p, SIG_ON_STATE, p.zi, lines * per_line if p.zi != 0 else 0)
    var out_words = lines * p.n_out
    var every = p.every()
    # (decimate: the filtered lines are a workspace, the samples kept the answer)
    var y: DeviceBuffer[DType.float32]
    if every > 1:
        y = ctx.enqueue_create_buffer[DType.float32](lines * p.n)
    else:
        y = _answer(ctx, p, p.y, out_words)
    var zf_words = lines * per_line if p.zf != 0 else 0
    var zf: DeviceBuffer[DType.float32]
    if zf_words > 0:
        zf = _answer(ctx, p, p.zf, zf_words)
    else:
        zf = ctx.enqueue_create_buffer[DType.float32](1)
    var has_zi = Int32(1 if p.zi != 0 else 0)
    var has_zf = Int32(1 if p.zf != 0 else 0)
    var st = ctx.enqueue_create_buffer[DType.float32](max(lines * per_line, 1))
    var work_words = 1
    if p.op == SIG_OP_FILTFILT or p.op == SIG_OP_SOSFILTFILT:
        work_words = max(lines * p.ext_len(), 1)
    var work = ctx.enqueue_create_buffer[DType.float32](work_words)
    if p.op == SIG_OP_FIR:
        var total = lines * p.n
        ctx.enqueue_function[sig_fir_kernel](
            x.unsafe_ptr(), y.unsafe_ptr(), b.unsafe_ptr(), zi.unsafe_ptr(), Int32(total), Int32(p.nc), has_zi,
            Int32(p.n), Int32(p.inner),
            grid_dim=(_grid(total), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
        if zf_words > 0:
            ctx.enqueue_function[sig_fir_zf_kernel](
                x.unsafe_ptr(), zf.unsafe_ptr(), b.unsafe_ptr(), zi.unsafe_ptr(), Int32(zf_words), Int32(p.nc),
                has_zi, Int32(p.n), Int32(p.inner),
                grid_dim=(_grid(zf_words), 1, 1), block_dim=(SIG_TPB, 1, 1),
            )
    elif p.op == SIG_OP_UPFIRDN:
        ctx.enqueue_function[sig_upfirdn_kernel](
            x.unsafe_ptr(), y.unsafe_ptr(), b.unsafe_ptr(), Int32(out_words), Int32(p.nc), Int32(p.p0), Int32(p.p1),
            Int32(p.p2), Int32(p.p3), Int32(p.n), Int32(p.n_out), Int32(p.inner),
            grid_dim=(_grid(out_words), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    elif p.op == SIG_OP_IIR:
        ctx.enqueue_function[sig_iir_kernel](
            x.unsafe_ptr(), y.unsafe_ptr(), b.unsafe_ptr(), a.unsafe_ptr(), st.unsafe_ptr(), zi.unsafe_ptr(),
            zf.unsafe_ptr(), Int32(lines), Int32(p.nc), has_zi, has_zf, Int32(p.n), Int32(p.inner),
            grid_dim=(_grid(lines), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    elif p.op == SIG_OP_SOS:
        ctx.enqueue_function[sig_sos_kernel](
            x.unsafe_ptr(), y.unsafe_ptr(), b.unsafe_ptr(), st.unsafe_ptr(), zi.unsafe_ptr(), zf.unsafe_ptr(),
            Int32(lines), Int32(p.nc), has_zi, has_zf, Int32(p.n), Int32(p.inner),
            grid_dim=(_grid(lines), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    elif p.op == SIG_OP_FILTFILT:
        ctx.enqueue_function[sig_filtfilt_kernel](
            x.unsafe_ptr(), y.unsafe_ptr(), b.unsafe_ptr(), a.unsafe_ptr(), zic.unsafe_ptr(), work.unsafe_ptr(),
            st.unsafe_ptr(), Int32(lines), Int32(p.nc), Int32(p.n), Int32(p.inner), Int32(p.p0), Int32(p.p1),
            grid_dim=(_grid(lines), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[sig_sosfiltfilt_kernel](
            x.unsafe_ptr(), y.unsafe_ptr(), b.unsafe_ptr(), zic.unsafe_ptr(), work.unsafe_ptr(), st.unsafe_ptr(),
            Int32(lines), Int32(p.nc), Int32(p.n), Int32(p.inner), Int32(p.p0), Int32(p.p1),
            grid_dim=(_grid(lines), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    if every > 1:
        # lane w778 (decimate): only the samples kept come down
        var kept = _answer(ctx, p, p.y, out_words)
        ctx.enqueue_function[sig_every_kernel](
            y.unsafe_ptr(), kept.unsafe_ptr(), Int32(out_words), Int32(p.n), Int32(p.n_out), Int32(p.inner),
            Int32(every), grid_dim=(_grid(out_words), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
        _land(ctx, p, kept, out_words, p.y)  # waits inside
        _ = kept^
    else:
        _land(ctx, p, y, out_words, p.y, zf_words == 0)  # waits inside, but for an answer whose states follow
    if zf_words > 0:
        _land(ctx, p, zf, zf_words, p.zf)
    # every operand and workspace was read by the launches above, drained by the waits
    _ = x^
    _ = b^
    _ = a^
    _ = zic^
    _ = zi^
    _ = st^
    _ = work^
    _ = y^
    _ = zf^


def _segments_device(ctx: DeviceContext, p: SigProgram) raises:
    """welch, periodogram, csd, stft and spectrogram on the device (module note: WELCH); the host column is
    signal/host/sig_host.mojo `_segments_host`, the same bodies and the same FFT pass."""
    var lines = p.lines()
    var nseg = p.nc
    var nperseg = p.p0
    var keep = p.n_out
    var csd = p.op == SIG_OP_CSD
    # lane w678: csd of x and y of different shapes (w21 = 1): each input's own line geometry from the table at `a`
    # (host words the entry made; the table itself goes up for the output's line map); one shape: the output's
    var shapes = csd and p.w21 == 1
    var nx = p.n
    var ix = p.inner
    var lx = lines
    var ny = p.n
    var iy = p.inner
    var ly = lines
    var geo_words = 1
    if shapes:
        var g = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=p.a)
        nx = Int(g[unsafe_offset=0])
        ix = Int(g[unsafe_offset=1])
        lx = Int(g[unsafe_offset=2])
        ny = Int(g[unsafe_offset=3])
        iy = Int(g[unsafe_offset=4])
        ly = Int(g[unsafe_offset=5])
        geo_words = 7 + 3 * Int(g[unsafe_offset=6])
    var units = lx * nseg
    var rows = units + ly * nseg if csd else units
    var x = _operand(ctx, p, SIG_ON_X, p.x, lx * nx)
    var x2 = _operand(ctx, p, SIG_ON_SECOND, p.w22 if csd else 0, ly * ny)
    # lane w778: the window and the scale are made here (signal/device/window_device.mojo) and stay on the device; a
    # program without a request (word 16 = 0) brings both
    var win: DeviceBuffer[DType.float32]
    var narrow = ctx.enqueue_create_buffer[DType.float32](1)
    var held_w = List[DeviceBuffer[DType.uint64]]()
    if not p.window:
        win = _up(ctx, p.b, nperseg)
        enqueue_fill[DType.float32](ctx, narrow, p.scale)
    else:
        win = ctx.enqueue_create_buffer[DType.float32](nperseg)
        _ = window_device[False](ctx, p.window.value(), nperseg, win, narrow, held_w)
    var stats = ctx.enqueue_create_buffer[DType.float32](max(2 * rows, 1))
    # the geometry table on the device for the different-shape form only (its own Int64 buffer, held here and named
    # after the download); the one-shape launches are kernels that take no table (audit w678a: was stats' address
    # reinterpreted as Int64 and handed in its place)
    var held_i = List[DeviceBuffer[DType.int64]]()
    if shapes:
        held_i.append(_up_i64(ctx, p.a, geo_words))
    var segs = ctx.enqueue_create_buffer[DType.float32](max(rows * nperseg, 1))
    # lane w992: the spectra are an answer of a call that keeps them (word 6), else a workspace
    var spec_words = 2 * rows * keep
    var spec: DeviceBuffer[DType.float32]
    if p.zf != 0:
        spec = _answer(ctx, p, p.zf, spec_words)
    else:
        spec = ctx.enqueue_create_buffer[DType.float32](max(spec_words, 1))
    var stft = p.op == SIG_OP_STFT
    var out_words = lines * keep * (nseg if stft else 1) * (2 if (csd or (stft and p.w19 == 0)) else 1)
    var y = _answer(ctx, p, p.y, out_words)
    var centre = welch_centre(nperseg)
    var edge = p.w20 if stft else 0
    var padtype = p.w21 if stft else PAD_NONE
    if p.p3 != SIG_DETREND_NONE:
        if shapes:
            ctx.enqueue_function[sig_wstat_kernel[True]](
                x.unsafe_ptr(), x2.unsafe_ptr(), stats.unsafe_ptr(), Int32(rows), Int32(units), Int32(nseg), Int32(nx),
                Int32(ix), Int32(ny), Int32(iy), Int32(nperseg), Int32(p.p1), Int32(p.p3), centre, welch_sxx(nperseg),
                grid_dim=(_grid(rows), 1, 1), block_dim=(SIG_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[sig_wstat_kernel[False]](
                x.unsafe_ptr(), x2.unsafe_ptr(), stats.unsafe_ptr(), Int32(rows), Int32(units), Int32(nseg), Int32(nx),
                Int32(ix), Int32(ny), Int32(iy), Int32(nperseg), Int32(p.p1), Int32(p.p3), centre, welch_sxx(nperseg),
                grid_dim=(_grid(rows), 1, 1), block_dim=(SIG_TPB, 1, 1),
            )
    var words = rows * nperseg
    ctx.enqueue_function[sig_wseg_kernel](
        x.unsafe_ptr(), x2.unsafe_ptr(), segs.unsafe_ptr(), win.unsafe_ptr(), stats.unsafe_ptr(), Int32(words),
        Int32(units), Int32(nseg), Int32(nx), Int32(ix), Int32(ny), Int32(iy), Int32(nperseg), Int32(p.p1),
        Int32(p.p3), centre, Int32(edge), Int32(padtype),
        grid_dim=(_grid(words), 1, 1), block_dim=(SIG_TPB, 1, 1),
    )
    var dims = List[Int]()
    dims.append(rows)
    dims.append(nperseg)
    # the FFT pass's work buffers and tables, kept until the download's wait (it does not drain the queue)
    var hold = List[DeviceBuffer[DType.float32]]()
    fft_device_pass(ctx, segs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), True, dims,
                    FftPass(1, p.p2, keep, False, False, Float32(1), False), False, False, False,
                    spec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), hold)
    var onesided = Int32(1 if p.onesided else 0)
    # lane w678: average='median'. Audit w678a: the bins' values are written in place over `spec` (signal/sig_body.mojo
    # "ONE COPY"); only csd of broadcast shapes makes a workspace (2 nseg words a bin of the output), for itself only
    var median = not stft and p.w19 == SIG_AVG_MEDIAN
    var held_f = List[DeviceBuffer[DType.float32]]()
    if median and shapes:
        held_f.append(ctx.enqueue_create_buffer[DType.float32](max(lines * keep * 2 * nseg, 1)))
    var bias = bitcast[DType.float32](UInt32(p.w20))
    if stft:
        var total = lines * keep * nseg
        ctx.enqueue_function[sig_stft_kernel](
            spec.unsafe_ptr(), y.unsafe_ptr(), Int32(total), Int32(nseg), Int32(keep), Int32(p.inner), Int32(p.p2),
            onesided, narrow.unsafe_ptr(), Int32(p.w19),
            grid_dim=(_grid(total), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    elif median and shapes:
        var total = lines * keep
        var wk = held_f[0].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var geo = held_i[0].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[sig_csd_median_bc_kernel](
            spec.unsafe_ptr(), y.unsafe_ptr(), wk, geo, Int32(total), Int32(nseg), Int32(units), Int32(keep),
            Int32(p.inner), Int32(p.p2), onesided, narrow.unsafe_ptr(), bias,
            grid_dim=(_grid(total), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    elif median and csd:
        var total = lines * keep
        ctx.enqueue_function[sig_csd_median_kernel](
            spec.unsafe_ptr(), y.unsafe_ptr(), Int32(total), Int32(nseg), Int32(units), Int32(keep), Int32(p.inner),
            Int32(p.p2), onesided, narrow.unsafe_ptr(), bias,
            grid_dim=(_grid(total), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    elif median:
        var total = lines * keep
        ctx.enqueue_function[sig_wmedian_kernel](
            spec.unsafe_ptr(), y.unsafe_ptr(), Int32(total), Int32(nseg), Int32(keep), Int32(p.inner), Int32(p.p2),
            onesided, narrow.unsafe_ptr(), bias,
            grid_dim=(_grid(total), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    elif shapes:
        var total = lines * keep
        var geo = held_i[0].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[sig_csd_bc_kernel](
            spec.unsafe_ptr(), y.unsafe_ptr(), geo, Int32(total), Int32(nseg), Int32(units), Int32(keep),
            Int32(p.inner), Int32(p.p2), onesided, narrow.unsafe_ptr(),
            grid_dim=(_grid(total), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    elif csd:
        var total = lines * keep
        ctx.enqueue_function[sig_csd_kernel](
            spec.unsafe_ptr(), y.unsafe_ptr(), Int32(total), Int32(nseg), Int32(units), Int32(keep), Int32(p.inner),
            Int32(p.p2), onesided, narrow.unsafe_ptr(),
            grid_dim=(_grid(total), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    else:
        var total = lines * keep
        ctx.enqueue_function[sig_wpower_kernel](
            spec.unsafe_ptr(), y.unsafe_ptr(), Int32(total), Int32(nseg), Int32(keep), Int32(p.inner), Int32(p.p2),
            onesided, narrow.unsafe_ptr(),
            grid_dim=(_grid(total), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    _land(ctx, p, y, out_words, p.y, p.zf == 0)  # waits inside, but for an answer whose spectra follow
    if p.zf != 0:
        _land(ctx, p, spec, spec_words, p.zf)
    _ = hold^  # drained by the download's wait
    _ = x^
    _ = x2^
    _ = held_i^  # the geometry table and the median's workspace, read by the launches above
    _ = held_f^
    _ = held_w^
    _ = narrow^
    _ = win^
    _ = stats^
    _ = segs^
    _ = spec^
    _ = y^


def _istft_device(ctx: DeviceContext, p: SigProgram) raises:
    """istft on the device: the FFT family's inverse real pass over every segment's spectrum, the overlap-add (one
    thread per output word); the host column is `_istft_host`."""
    var lines = p.lines()
    var nfft = p.p2
    var nseg = p.nc
    # lane w671: w21 = 1 for a two-sided input: the complex inverse pass and the complex overlap-add (one thread per
    # (output word, part)); w21 = 0 the one-sided path, unchanged
    var two_sided = p.w21 != 0
    var w = 2 if two_sided else 1
    var z = _operand(ctx, p, SIG_ON_X, p.x, 2 * lines * p.n * nseg)
    # lane w778: the factors and the norm are made here (signal/device/window_device.mojo); a program without a request
    # (word 22 = 0) brings both
    var fac: DeviceBuffer[DType.float32]
    var norm: DeviceBuffer[DType.float32]
    var narrow = ctx.enqueue_create_buffer[DType.float32](1)
    var nola = ctx.enqueue_create_buffer[DType.int64](1)
    var held_w = List[DeviceBuffer[DType.uint64]]()
    if not p.window:
        fac = _up(ctx, p.b, p.p0)
        norm = _up(ctx, p.c, p.n_out)
    else:
        fac = ctx.enqueue_create_buffer[DType.float32](p.p0)
        norm = ctx.enqueue_create_buffer[DType.float32](p.n_out)
        var rq = p.window.value()
        var points = window_device[True](ctx, rq, p.p0, fac, narrow, held_w)
        istft_norm_device(ctx, points, p.p0, nseg, p.p1, p.w20, p.n_out, norm, nola)
        ctx.enqueue_copy(dst_ptr=MutPointer(to=rq[].nola), src_buf=nola)
    var xsub = ctx.enqueue_create_buffer[DType.float32](max(w * lines * nfft * nseg, 1))
    var dims = List[Int]()
    dims.append(lines)
    dims.append(p.n)
    dims.append(nseg)
    var hold = List[DeviceBuffer[DType.float32]]()
    fft_device_pass(ctx, z.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False, dims,
                    FftPass(1, nfft, nfft, True, not two_sided, Float32(1.0 / Float64(nfft)), True), False, False,
                    not two_sided, xsub.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), hold)
    var total = lines * p.n_out
    var y = _answer(ctx, p, p.y, w * total)
    if two_sided:
        ctx.enqueue_function[sig_istft2_kernel](
            xsub.unsafe_ptr(), y.unsafe_ptr(), fac.unsafe_ptr(), norm.unsafe_ptr(), Int32(2 * total), Int32(nseg),
            Int32(p.p0), Int32(p.p1), Int32(nfft), Int32(p.w20), Int32(p.n_out),
            grid_dim=(_grid(2 * total), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[sig_istft_kernel](
            xsub.unsafe_ptr(), y.unsafe_ptr(), fac.unsafe_ptr(), norm.unsafe_ptr(), Int32(total), Int32(nseg),
            Int32(p.p0), Int32(p.p1), Int32(nfft), Int32(p.w20), Int32(p.n_out),
            grid_dim=(_grid(total), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    _land(ctx, p, y, w * total, p.y)  # waits inside
    _ = held_w^
    _ = narrow^
    _ = nola^
    _ = hold^
    _ = z^
    _ = fac^
    _ = norm^
    _ = xsub^
    _ = y^


def _wavelet_device(ctx: DeviceContext, p: SigProgram) raises:
    """dwt, idwt, one cwt scale (one thread per output word) and cusum (one per line) on the device."""
    var lines = p.lines()
    var op = p.op
    var in_words = lines * (p.p1 if op == SIG_OP_IDWT else p.n)
    var x = _operand(ctx, p, SIG_ON_X, p.x, in_words)
    var b = _up(ctx, p.b, p.nc if p.b != 0 else 0)
    var a = _up(ctx, p.a, p.nc if p.a != 0 else 0)
    var out_words = lines * p.n_out
    var y = _answer(ctx, p, p.y, out_words)
    # the second array: dwt's cD and cusum's S- (outputs, downloaded), or idwt's cD (an input, uploaded)
    var paired = op == SIG_OP_DWT or op == SIG_OP_CUSUM
    var second: DeviceBuffer[DType.float32]
    if op == SIG_OP_IDWT:
        second = _operand(ctx, p, SIG_ON_STATE, p.zi, lines * p.n)
    elif paired:
        second = _answer(ctx, p, p.zf, out_words)
    else:
        second = ctx.enqueue_create_buffer[DType.float32](1)  # cwt: `cwt_point` reads and writes no second array
    if op == SIG_OP_CUSUM:
        ctx.enqueue_function[sig_cusum_kernel](
            x.unsafe_ptr(), y.unsafe_ptr(), second.unsafe_ptr(), Int32(lines), Int32(p.n), Int32(p.inner), p.scale,
            bitcast[DType.float32](UInt32(p.w19)),
            grid_dim=(_grid(lines), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    elif (op == SIG_OP_DWT or op == SIG_OP_IDWT) and wave_more(p.p0):
        ctx.enqueue_function[sig_wave_kernel[True]](
            x.unsafe_ptr(), y.unsafe_ptr(), second.unsafe_ptr(), b.unsafe_ptr(), a.unsafe_ptr(), Int32(out_words),
            Int32(op), Int32(p.nc), Int32(p.n), Int32(p.n_out), Int32(p.inner), Int32(p.p0), Int32(p.p1), p.scale,
            grid_dim=(_grid(out_words), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[sig_wave_kernel[False]](
            x.unsafe_ptr(), y.unsafe_ptr(), second.unsafe_ptr(), b.unsafe_ptr(), a.unsafe_ptr(), Int32(out_words),
            Int32(op), Int32(p.nc), Int32(p.n), Int32(p.n_out), Int32(p.inner), Int32(p.p0), Int32(p.p1), p.scale,
            grid_dim=(_grid(out_words), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    _land(ctx, p, y, out_words, p.y, not paired)  # waits inside, but for an answer whose second array follows
    if paired:
        _land(ctx, p, second, out_words, p.zf)
    _ = x^
    _ = b^
    _ = a^
    _ = second^
    _ = y^


# ---------------------------------------------------------------- lane w530-t15: detrend, convolve, integrate
# One thread per unit of the host column's split (signal/host/sig_host.mojo), the same bodies:
#   sig_det_run_kernel / sig_det_meet_kernel / sig_det_point_kernel   detrend: a run, a piece, an output word
#   sig_conv_kernel                                                   convolve / correlate 'direct': an output word
#   sig_iconv_kernel (lane w671)                                      two integer / bool inputs: an output word
#   sig_rev_kernel, sig_fftmul_kernel, sig_fftcrop_kernel             'fft': a reversed word, a spectrum word, an
#                                                                     output word (the FFT family's device passes
#                                                                     between them, on this binding's context)
#   sig_integ_run_kernel / _final / _prefix / _cum                     the integrals: a run, a line, a line, a run
# Each table a launch reads is passed ONCE (the Int32 piece tables of detrend are one buffer; the second table is
# found inside the kernel from the first): never two views of one buffer as two arguments (AGENTS.md part 6).

comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]


from core.launch_words import launch_tid as _gid


def sig_det_run_kernel(x: _F32P, part: _F32P, tables: _I32P, cs: _F32P, pieces: Int32, total_runs: Int32,
                       linear: Int32, units: Int32, n: Int32, inner: Int32):
    """Run u = line T + r of every line (`detrend_run_point`)."""
    var u = _gid()
    if u >= Int(units):
        return
    var tr = Int(total_runs)
    var line = u // tr
    detrend_run_point(x, part, tables, tables.unsafe_offset(Int(pieces) + 1), cs, Int(pieces), tr, linear != 0, line,
                      u - line * tr, Int(n), Int(inner))


def sig_det_meet_kernel(part: _F32P, stats: _F32P, tables: _I32P, cs: _F32P, pieces: Int32, total_runs: Int32,
                        linear: Int32, units: Int32):
    """Piece u = line P + p of every line (`detrend_meet_point`)."""
    var u = _gid()
    if u >= Int(units):
        return
    var pc = Int(pieces)
    var line = u // pc
    detrend_meet_point(part, stats, tables, tables.unsafe_offset(pc + 1), cs, pc, Int(total_runs), linear != 0, line,
                       u - line * pc)


def sig_det_point_kernel(x: _F32P, y: _F32P, stats: _F32P, tables: _I32P, cs: _F32P, pieces: Int32, linear: Int32,
                         total: Int32, n: Int32, inner: Int32):
    """Output word e = line n + t of every line (`detrend_point`)."""
    var e = _gid()
    if e >= Int(total):
        return
    var nn = Int(n)
    var line = e // nn
    detrend_point(x, y, stats, tables, cs, Int(pieces), linear != 0, line, e - line * nn, nn, Int(inner))


def sig_conv_kernel(a: _F32P, k: _F32P, y: _F32P, g: _IP, flip: Int32, total: Int32):
    """Output word o of convolve / correlate, method 'direct' (`conv_point`)."""
    var o = _gid()
    if o >= Int(total):
        return
    y[unsafe_offset=o] = conv_point(a, k, g, flip != 0, o)


def sig_iconv_kernel(a: _IP, k: _IP, y: MutPointer[UInt8, MutAnyOrigin], g: _IP, flip: Int32, kind: Int32,
                     total: Int32):
    """lane w671: output word o of convolve / correlate of integer or bool inputs (`conv_point_t[DType.int64]`, the
    exact sum, stored by `conv_int_store` in the output's dtype)."""
    var o = _gid()
    if o >= Int(total):
        return
    conv_int_store(y, Int(kind), o, conv_point_t[DType.int64](a, k, g, flip != 0, o))


def sig_rev_kernel(src: _F32P, dst: _F32P, m: Int32):
    """Word j of in2 reversed on every axis (C order: the words reversed), correlate's kernel for method 'fft'."""
    var j = _gid()
    if j >= Int(m):
        return
    dst[unsafe_offset=j] = src[unsafe_offset=Int(m) - 1 - j]


def sig_fftmul_kernel(sa: _F32P, sb: _F32P, words: Int32):
    """Spectrum word i of fftconvolve, into sa (`fftconv_mul_point`)."""
    var i = _gid()
    if i >= Int(words):
        return
    fftconv_mul_point(sa, sb, sa, i)


def sig_fftcrop_kernel(src: _F32P, y: _F32P, g: _IP, total: Int32):
    """Output word o of fftconvolve's mode (`fftconv_crop_point`)."""
    var o = _gid()
    if o >= Int(total):
        return
    fftconv_crop_point(src, y, g, o)


def sig_integ_run_kernel[kind: Int](y: _DP, x: _DP, has_x: Int32, dx: UInt64, g: _IP, rec: _DP, runs: Int32,
                                    units: Int32, n: Int32, inner: Int32):
    """Run u = line runs + c of every line (`integ_run_point`). The rule is a compile-time parameter, chosen once per
    launch (AGENTS.md part 6: a kernel does not choose among float formulas by a run-time code)."""
    var u = _gid()
    if u >= Int(units):
        return
    var rr = Int(runs)
    var line = u // rr
    integ_run_point(kind, y, x, has_x != 0, dx, g, rec, line, u - line * rr, rr, Int(n), Int(inner))


def sig_integ_final_kernel[kind: Int](y: _DP, x: _DP, has_x: Int32, dx: UInt64, g: _IP, rec: _DP, dst: _DP,
                                      runs: Int32, lines: Int32, n: Int32, inner: Int32):
    """Line `line`'s integral (`integ_final_point`); the rule a compile-time parameter."""
    var line = _gid()
    if line >= Int(lines):
        return
    integ_final_point(kind, y, x, has_x != 0, dx, g, rec, dst, line, Int(runs), Int(n), Int(inner))


def sig_integ_prefix_kernel(rec: _DP, pre: _DP, runs: Int32, lines: Int32):
    """cumulative_trapezoid's prefixes of line `line` (`integ_prefix_point`)."""
    var line = _gid()
    if line >= Int(lines):
        return
    integ_prefix_point(rec, pre, line, Int(runs))


def sig_integ_cum_kernel[kind: Int](y: _DP, x: _DP, has_x: Int32, dx: UInt64, g: _IP, pre: _DP, dst: _DP,
                                    runs: Int32, units: Int32, n: Int32, inner: Int32, initial: Int32):
    """cumulative_trapezoid or cumulative_simpson, run u = line runs + c of every line (`integ_cumulative_point`); the
    rule a compile-time parameter."""
    var u = _gid()
    if u >= Int(units):
        return
    var rr = Int(runs)
    var line = u // rr
    integ_cumulative_point(kind, y, x, has_x != 0, dx, g, pre, dst, line, u - line * rr, rr, Int(n), Int(inner),
                           initial != 0)


def _up_i32(ctx: DeviceContext, addr: Int, count: Int) raises -> DeviceBuffer[DType.int32]:
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr), count, count,
    )


def _up_i64(ctx: DeviceContext, addr: Int, count: Int) raises -> DeviceBuffer[DType.int64]:
    return transfer_upload_ptr[DType.int64](
        ctx, MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr), count, count,
    )


def _detrend_device(ctx: DeviceContext, p: SigProgram) raises:
    """scipy.signal.detrend on the device: the data up once, three launches (runs, pieces, words), one download."""
    var lines = p.lines()
    var pieces = p.nc
    var total_runs = p.p1
    var x = _operand(ctx, p, SIG_ON_X, p.x, lines * p.n)
    var cs = _up(ctx, p.b, 2 * pieces)
    var tables = _up_i32(ctx, p.a, 2 * (pieces + 1))
    var part = ctx.enqueue_create_buffer[DType.float32](max(2 * lines * total_runs, 1))
    var stats = ctx.enqueue_create_buffer[DType.float32](max(2 * lines * pieces, 1))
    var total = lines * p.n
    var y = _answer(ctx, p, p.y, total)
    var linear = Int32(1 if p.p0 == SIG_DETREND_LINEAR else 0)
    var units = lines * total_runs
    ctx.enqueue_function[sig_det_run_kernel](
        x.unsafe_ptr(), part.unsafe_ptr(), tables.unsafe_ptr(), cs.unsafe_ptr(), Int32(pieces), Int32(total_runs),
        linear, Int32(units), Int32(p.n), Int32(p.inner),
        grid_dim=(_grid(units), 1, 1), block_dim=(SIG_TPB, 1, 1),
    )
    var trends = lines * pieces
    ctx.enqueue_function[sig_det_meet_kernel](
        part.unsafe_ptr(), stats.unsafe_ptr(), tables.unsafe_ptr(), cs.unsafe_ptr(), Int32(pieces),
        Int32(total_runs), linear, Int32(trends),
        grid_dim=(_grid(trends), 1, 1), block_dim=(SIG_TPB, 1, 1),
    )
    ctx.enqueue_function[sig_det_point_kernel](
        x.unsafe_ptr(), y.unsafe_ptr(), stats.unsafe_ptr(), tables.unsafe_ptr(), cs.unsafe_ptr(), Int32(pieces),
        linear, Int32(total), Int32(p.n), Int32(p.inner),
        grid_dim=(_grid(total), 1, 1), block_dim=(SIG_TPB, 1, 1),
    )
    _land(ctx, p, y, total, p.y)  # waits inside
    _ = x^
    _ = cs^
    _ = tables^
    _ = part^
    _ = stats^
    _ = y^


def _conv_device(ctx: DeviceContext, p: SigProgram) raises:
    """convolve / correlate, method 'direct', on the device: both inputs and the geometry up once, one launch (one
    thread per output word), one download."""
    var r = p.nc
    if p.p3 != CONV_OUT_F32:
        if p.p2 != 0:
            ntt_conv_device(ctx, p)  # lane w705b: the same exact integers by transform (signal/ntt_body.mojo)
        else:
            _iconv_device(ctx, p)
        return
    var a = _operand(ctx, p, SIG_ON_X, p.x, p.n)
    var k = _operand(ctx, p, SIG_ON_SECOND, p.w22, p.p1)
    var g = _up_i64(ctx, p.b, 1 + 5 * r)
    var total = p.n_out
    var y = _answer(ctx, p, p.y, total)
    ctx.enqueue_function[sig_conv_kernel](
        a.unsafe_ptr(), k.unsafe_ptr(), y.unsafe_ptr(), g.unsafe_ptr(), Int32(p.p0), Int32(total),
        grid_dim=(_grid(total), 1, 1), block_dim=(SIG_TPB, 1, 1),
    )
    _land(ctx, p, y, total, p.y)  # waits inside
    _ = a^
    _ = k^
    _ = g^
    _ = y^


def _gust_device(ctx: DeviceContext, p: SigProgram) raises:
    """lane w671: filtfilt(method='gust') on the device: the signal and the coefficients up once, the tables P and W made
    here (lane w705b: signal/device/gust_device.mojo), one launch over the lines (one thread per line, `gust_line`: the
    four passes are sequential by nature), one download."""
    var lines = p.lines()
    var order = p.nc - 1
    var tab_words = max(2 * order * gust_rows(p.n, p.w21), 1)
    var x = _operand(ctx, p, SIG_ON_X, p.x, lines * p.n)
    var b = _table(ctx, p, p.b, p.nc)
    var a = _table(ctx, p, p.a, p.nc)
    var pt = ctx.enqueue_create_buffer[DType.float32](tab_words)
    var wt = ctx.enqueue_create_buffer[DType.float32](tab_words)
    var hold = List[DeviceBuffer[DType.uint64]]()
    if order > 0:  # a filter of order 0 has no state: `gust_line` reads no table word
        gust_tables_device(ctx, p.w22, p.there(SIG_ON_TABLES), p.nc, p.n, p.w21, pt, wt, hold)
    var out_words = lines * p.n
    var y = _answer(ctx, p, p.y, out_words)
    var st = ctx.enqueue_create_buffer[DType.float32](max(lines * order, 1))
    var work = ctx.enqueue_create_buffer[DType.float32](max(lines * p.ext_len(), 1))
    ctx.enqueue_function[sig_gust_kernel](
        x.unsafe_ptr(), y.unsafe_ptr(), b.unsafe_ptr(), a.unsafe_ptr(), pt.unsafe_ptr(), wt.unsafe_ptr(),
        work.unsafe_ptr(), st.unsafe_ptr(), Int32(lines), Int32(p.nc), Int32(p.n), Int32(p.inner), Int32(p.w21),
        grid_dim=(_grid(lines), 1, 1), block_dim=(SIG_TPB, 1, 1),
    )
    _land(ctx, p, y, out_words, p.y)  # waits inside
    _ = hold^  # the tables' buffers, drained by the wait above
    _ = x^
    _ = b^
    _ = a^
    _ = pt^
    _ = wt^
    _ = st^
    _ = work^
    _ = y^


def _iconv_device(ctx: DeviceContext, p: SigProgram) raises:
    """lane w671: convolve / correlate of two integer or bool inputs on the device: the int64 words and the geometry
    up once, one launch (one thread per output word: the exact int64 sum stored in the output's dtype), one download
    of the output's bytes."""
    var r = p.nc
    var a = _up_i64(ctx, p.x, p.n)
    var k = _up_i64(ctx, p.w22, p.p1)
    var g = _up_i64(ctx, p.b, 1 + 5 * r)
    var total = p.n_out
    var item = 8 if p.p3 == CONV_OUT_I64 else (4 if p.p3 == CONV_OUT_I32 else 1)
    var y = ctx.enqueue_create_buffer[DType.uint8](total * item)
    ctx.enqueue_function[sig_iconv_kernel](
        a.unsafe_ptr(), k.unsafe_ptr(), y.unsafe_ptr(), g.unsafe_ptr(), Int32(p.p0), Int32(p.p3), Int32(total),
        grid_dim=(_grid(total), 1, 1), block_dim=(SIG_TPB, 1, 1),
    )
    var view = y.create_sub_buffer[DType.uint8](0, total * item)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=p.y), src_buf=view)
    ctx.synchronize()
    _ = view^
    _ = a^
    _ = k^
    _ = g^
    _ = y^


def _geo_list(addr: Int, block: Int) -> List[Int]:
    """Block `block` of THE GEOMETRY at host address `addr` (0 s1, 1 s2, 4 f) as r extents (a driver read of the
    request's own words, never of data)."""
    var g = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr)
    var r = Int(g[unsafe_offset=0])
    var out = List[Int](capacity=max(r, 1))
    for d in range(r):  # small-loop(the axes: at most 8)
        out.append(Int(g[unsafe_offset=1 + block * r + d]))
    return out^


def _count(dims: List[Int]) -> Int:
    var c = 1
    for d in range(len(dims)):  # small-loop(the axes: at most 8)
        c *= dims[d]
    return c


def _rfftn_device(ctx: DeviceContext, src: _F32P, var dims: List[Int], f: List[Int],
                  mut hold: List[DeviceBuffer[DType.float32]]) raises -> DeviceBuffer[DType.float32]:
    """fftconvolve's forward transform on the device (the host column's `_rfftn_host`, the same passes): the real pass
    along the last axis, then the complex passes along the others, last to first; the work buffers kept in `hold`."""
    var r = len(dims)
    var keep = f[r - 1] // 2 + 1
    var out_dims = dims.copy()
    out_dims[r - 1] = keep
    var cur = ctx.enqueue_create_buffer[DType.float32](2 * _count(out_dims))
    fft_device_pass(ctx, src, True, dims, FftPass(r - 1, f[r - 1], keep, False, False, Float32(1), False), False,
                    False, False, cur.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), hold)
    dims = out_dims^
    var d = r - 2
    while d >= 0:  # driver-loop: over the other axes, last to first
        var next_dims = dims.copy()
        next_dims[d] = f[d]
        var nxt = ctx.enqueue_create_buffer[DType.float32](2 * _count(next_dims))
        fft_device_pass(ctx, cur.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False, dims,
                        FftPass(d, f[d], f[d], False, False, Float32(1), False), False, False, False,
                        nxt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), hold)
        hold.append(cur^)  # read by the pass just queued; drained by the download's wait
        cur = nxt^
        dims = next_dims^
        d -= 1
    return cur^


def _fftconv_device(ctx: DeviceContext, p: SigProgram) raises:
    """convolve / correlate, method 'fft', on the device (`_fftconv_host`'s stages): both inputs up once, the passes
    and the launches in stream order, one download."""
    var r = p.nc
    var s1 = _geo_list(p.b, 0)
    var s2 = _geo_list(p.b, 1)
    var f = _geo_list(p.b, 4)
    var hold = List[DeviceBuffer[DType.float32]]()
    var a = _operand(ctx, p, SIG_ON_X, p.x, p.n)
    var k = _operand(ctx, p, SIG_ON_SECOND, p.w22, p.p1)
    var g = _up_i64(ctx, p.b, 1 + 5 * r)
    var kr = ctx.enqueue_create_buffer[DType.float32](max(p.p1, 1))
    if p.p0 != 0:
        ctx.enqueue_function[sig_rev_kernel](
            k.unsafe_ptr(), kr.unsafe_ptr(), Int32(p.p1),
            grid_dim=(_grid(p.p1), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    var sa = _rfftn_device(ctx, a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), s1^, f, hold)
    # two calls, not a pointer chosen by a conditional expression (lane nf-integrate-1's rule)
    var sb: DeviceBuffer[DType.float32]
    if p.p0 != 0:
        sb = _rfftn_device(ctx, kr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), s2^, f, hold)
    else:
        sb = _rfftn_device(ctx, k.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), s2^, f, hold)
    var dims = f.copy()
    dims[r - 1] = f[r - 1] // 2 + 1
    var words = _count(dims)
    # (sa is moved into cur below: its pointer under MutAnyOrigin, as every pointer this file takes before a move)
    ctx.enqueue_function[sig_fftmul_kernel](
        sa.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), sb.unsafe_ptr(), Int32(words),
        grid_dim=(_grid(words), 1, 1), block_dim=(SIG_TPB, 1, 1),
    )
    var cur = sa^
    for d in range(r - 1):  # driver-loop: over the axes before the last
        var nxt = ctx.enqueue_create_buffer[DType.float32](2 * words)
        fft_device_pass(ctx, cur.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False, dims,
                        FftPass(d, f[d], f[d], True, False, Float32(1), False), False, False, False,
                        nxt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), hold)
        hold.append(cur^)
        cur = nxt^
    var full = ctx.enqueue_create_buffer[DType.float32](_count(f))
    fft_device_pass(ctx, cur.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False, dims,
                    FftPass(r - 1, f[r - 1], f[r - 1], True, True, Float32(1.0 / Float64(_count(f))), True), False,
                    False, True, full.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), hold)
    var total = p.n_out
    var y = _answer(ctx, p, p.y, total)
    ctx.enqueue_function[sig_fftcrop_kernel](
        full.unsafe_ptr(), y.unsafe_ptr(), g.unsafe_ptr(), Int32(total),
        grid_dim=(_grid(total), 1, 1), block_dim=(SIG_TPB, 1, 1),
    )
    _land(ctx, p, y, total, p.y)  # waits inside
    _ = hold^  # drained by the download's wait
    _ = a^
    _ = k^
    _ = kr^
    _ = g^
    _ = sb^
    _ = cur^
    _ = full^
    _ = y^


def _integrate_device(ctx: DeviceContext, p: SigProgram) raises:
    """scipy.integrate on the device: the rule chosen once per program, a compile-time parameter of its kernels."""
    if p.nc == INTEG_SIMPSON:
        _integrate_rule[INTEG_SIMPSON](ctx, p)
    elif p.nc == INTEG_CUMULATIVE_SIMPSON:
        _integrate_rule[INTEG_CUMULATIVE_SIMPSON](ctx, p)
    elif p.nc == INTEG_ROMB:
        _integrate_rule[INTEG_ROMB](ctx, p)
    else:
        _integrate_rule[INTEG_TRAPEZOID](ctx, p)


def _integrate_rule[kind: Int](ctx: DeviceContext, p: SigProgram) raises:
    """`_integrate_host`'s stages: y (and x) up once, the launches in stream order, one download of the float64
    answers."""
    var lines = p.lines()
    var n = p.n
    var cumulative = p.p0 != 0
    var has_x = p.p2 != 0
    var r = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=p.b)[unsafe_offset=0])
    var x_words = 0
    if has_x:
        x_words = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=p.b)[unsafe_offset=2 + 2 * r])
    var yb = ctx.enqueue_create_buffer[DType.uint64](1)
    if lines * n > 0:
        yb = _operand64(ctx, p, SIG_ON_X, p.x, lines * n)
    var xb = ctx.enqueue_create_buffer[DType.uint64](1)
    if has_x:
        xb = _operand64(ctx, p, SIG_ON_SECOND, p.w22, x_words)
    var g = _up_i64(ctx, p.b, 3 + 2 * r + p.w20)
    var runs = integ_runs(kind, n)
    var units = lines * runs
    var rec = ctx.enqueue_create_buffer[DType.uint64](INTEG_REC * units)
    var stays = p.there(SIG_ON_ANSWER)
    var dst: DeviceBuffer[DType.uint64]
    if stays:
        dst = device_view[DType.uint64](ctx, p.y, p.n_out)
    else:
        dst = ctx.enqueue_create_buffer[DType.uint64](p.n_out)
    var hx = Int32(1 if has_x else 0)
    var dx = UInt64(p.w19)
    ctx.enqueue_function[sig_integ_run_kernel[kind]](
        yb.unsafe_ptr(), xb.unsafe_ptr(), hx, dx, g.unsafe_ptr(), rec.unsafe_ptr(), Int32(runs), Int32(units),
        Int32(n), Int32(p.inner),
        grid_dim=(_grid(units), 1, 1), block_dim=(SIG_TPB, 1, 1),
    )
    var pre = ctx.enqueue_create_buffer[DType.uint64](INTEG_REC * units if cumulative else 1)
    if not cumulative:
        ctx.enqueue_function[sig_integ_final_kernel[kind]](
            yb.unsafe_ptr(), xb.unsafe_ptr(), hx, dx, g.unsafe_ptr(), rec.unsafe_ptr(), dst.unsafe_ptr(), Int32(runs),
            Int32(lines), Int32(n), Int32(p.inner),
            grid_dim=(_grid(lines), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[sig_integ_prefix_kernel](
            rec.unsafe_ptr(), pre.unsafe_ptr(), Int32(runs), Int32(lines),
            grid_dim=(_grid(lines), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
        ctx.enqueue_function[sig_integ_cum_kernel[kind]](
            yb.unsafe_ptr(), xb.unsafe_ptr(), hx, dx, g.unsafe_ptr(), pre.unsafe_ptr(), dst.unsafe_ptr(), Int32(runs),
            Int32(units), Int32(n), Int32(p.inner), Int32(1 if p.p1 != 0 else 0),
            grid_dim=(_grid(units), 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
    if stays:
        device_answer_end(ctx, p.y, p.n_out, FN_F64)  # waits inside, as the download
    else:
        _down_u64(ctx, dst, p.n_out, p.y)
    _ = yb^
    _ = xb^
    _ = g^
    _ = rec^
    _ = pre^
    _ = dst^


def sig_run_device_words(addr: Int, length: Int) raises:
    """Every program of a job, in order (a driver loop over a transform's levels or scales)."""
    var count = sig_program_count(length)
    for i in range(count):  # driver-loop: over the job's programs (levels, scales, nodes)
        var p = sig_program_read(addr + 8 * SIG_WORDS * i, SIG_WORDS)
        sig_run_device(p)
