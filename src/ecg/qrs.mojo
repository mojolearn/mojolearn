# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ECG QRS DETECTION, PEAK CORRECTION, BEAT MATCHING AND HEART-RATE VARIABILITY on the host column (lane
NEW-BIOMED, 2026-12-06). The arithmetic is ecg/qrs_body.mojo (one body per step); ecg/qrs_device.mojo runs the same
bodies on the GPU column. Every function takes m lines (recordings or leads) at once: the lines are independent
units across the host cores; a per-sample step splits (line, sample) cells across them.

  pan_tompkins_detect   the band-pass (a Butterworth band-pass designed once per call by the signal family:
                        signal/design.mojo `iir_design` + `zpk2sos` + `sosfilt_zi_design`, applied forward and
                        backward by signal/sig_body.mojo `sosfiltfilt_line`: scipy's sosfiltfilt, odd padding of
                        3 * ntaps samples), the derivative, the squaring, the integration and the decisions
  correct_peaks         wfdb.processing.correct_peaks
  compare_annotations   wfdb.processing.compare_annotations
  calc_rr, calc_mean_hr wfdb.processing.calc_rr / calc_mean_hr
  hrv_time_domain       the standard time-domain heart-rate variability measures

UNITS: fs in Hz; positions in samples (0-based); the band edges in Hz; radii and windows in samples (wfdb's
`search_radius`, `smooth_window_size`, `window_width`); RR in samples or seconds; HRV in milliseconds, pNN50 in
percent, heart rate in beats per minute. Resampling to another rate and baseline-wander removal are the signal
family's functions (signal.resample_poly; signal.butter + signal.sosfiltfilt with a 0.5 Hz high-pass), applied before
these. No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.d64_words import dw
from checks.numerics import identical_mul64
from survival.common import tasks_for
from signal.sig_body import SigPtr, sosfiltfilt_line, PAD_ODD
from signal.design import iir_design, zpk2sos, sosfilt_zi_design, BT_BANDPASS, FT_BUTTER
from signal.sig_decide import sig_sos_ntaps
from ecg.qrs_body import (
    IP32, W64, CP_UP, CP_DOWN, CP_BOTH, CP_COMPARE, CMP_WORDS, HRV_WORDS, pt_derivative_point, pt_square_point,
    pt_integrate_point, pt_line_body, cp_smooth_point, cp_shift_point, cp_line_choose, cmp_line_body,
    rr_line_body, mean_hr_line_body, hrv_line_body,
)

#: The words of wfdb's refusals of index tables (compare_annotations' Comparator.__init__; numpy's empty argmax in
#: correct_peaks' shift_peaks when a peak's window starts past the signal).
comptime ECG_MONOTONE_TEXT = "ValueError: The sample locations must be monotonically increasing"
comptime ECG_PEAK_RANGE_TEXT = "ValueError: attempt to get argmax of an empty sequence (a peak index is search_radius or more samples past the end of the signal)"


def ecg_rows_check(rows: Int, m: Int, cap: Int, limit: Int, monotone: Bool, text: String) raises:
    """Admission of an m x cap index table (each row's indices up to its first -1): with `monotone`, no index below
    the one before it (wfdb refuses a decreasing location; equal ones are allowed); with `limit` >= 0, every index
    below `limit`. One flag per line across the host cores, then one look at the m flags; once per call, on the
    caller's host buffer, before either column's work."""
    var rp = _ip(rows)
    var flags = List[Int8](length=max(m, 1), fill=Int8(0))
    var fp = MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=Int(flags.unsafe_ptr()))
    var l_par = _cells(m, m * cap)
    var l_units = l_par[0]
    var l_chunk = l_par[1]

    def lines(unit: Int) {imm m, imm cap, imm limit, imm monotone, imm l_chunk, imm rp, imm fp}:
        for line in range(unit * l_chunk, min((unit + 1) * l_chunk, m)):  # this task's lines
            for q in range(cap):  # the line's indices, up to its first -1
                var v = Int(rp[line * cap + q])
                if v < 0:
                    break
                if (monotone and q > 0 and v < Int(rp[line * cap + q - 1])) or (limit >= 0 and v >= limit):
                    fp[line] = Int8(1)
                    break

    if m > 0 and cap > 0:
        host_parallelize(lines, l_units)
    for line in range(m):  # small-loop(m line flags: the refusal is one per call)
        if flags[line] != 0:
            raise Error(text)
    _ = len(flags)


struct PtDesign(Copyable, Movable):
    """The band-pass of one detection call: the float32 second-order sections and sosfilt_zi words, the section
    count, the odd-padding length and the integrator's width."""
    var sos: List[Float32]
    var zic: List[Float32]
    var nsec: Int
    var edge: Int
    var width: Int

    def __init__(out self):
        self.sos = List[Float32]()
        self.zic = List[Float32]()
        self.nsec = 0
        self.edge = 0
        self.width = 1


def pt_design(fs: Float64, lowcut: Float64, highcut: Float64, order: Int, n: Int) raises -> PtDesign:
    """The detector's band-pass (scipy.signal.butter(order, [lowcut, highcut], 'bandpass', fs=fs, output='sos')),
    its sosfilt_zi and sosfiltfilt's padding, once per call; refused in words outside its domain."""
    if not (fs > 0.0):
        raise Error("ValueError: pan_tompkins_detect: fs must be positive")
    if not (lowcut > 0.0 and lowcut < highcut and highcut < fs / 2.0):
        raise Error("ValueError: pan_tompkins_detect: the band must satisfy 0 < lowcut < highcut < fs / 2")
    if order < 1:
        raise Error("ValueError: pan_tompkins_detect: order must be a positive integer")
    var zpk = iir_design(order, [lowcut, highcut], 0.0, 0.0, BT_BANDPASS, False, FT_BUTTER, fs, True)
    var sos = zpk2sos(zpk)
    var nsec = len(sos) // 6
    var zi = sosfilt_zi_design(sos, nsec)
    var out = PtDesign()
    out.nsec = nsec
    out.edge = 3 * sig_sos_ntaps(sos, nsec)
    if n <= out.edge:
        raise Error("ValueError: The length of the input vector x must be greater than padlen, which is "
            + String(out.edge) + ".")
    out.sos = List[Float32](length=max(6 * nsec, 1), fill=Float32(0))
    out.zic = List[Float32](length=max(2 * nsec, 1), fill=Float32(0))
    for i in range(6 * nsec):  # small-loop(the sections' coefficients)
        out.sos[i] = Float32(sos[i])
    for i in range(2 * nsec):  # small-loop(the sections' initial states)
        out.zic[i] = Float32(zi[i])
    # w95-census-c (2026-12-14): the product pinned before the + 0.5 (census site pt_design 1/0, every library)
    out.width = max(Int(identical_mul64(fs, 0.150) + 0.5), 1)
    return out^


@always_inline
def _sp(values: List[Float32]) -> SigPtr:
    return SigPtr(unsafe_from_address=Int(values.unsafe_ptr()))


@always_inline
def _ip(address: Int) -> IP32:
    return IP32(unsafe_from_address=address)


def _cells(count: Int, work: Int) -> Tuple[Int, Int]:
    var units = tasks_for(count, work)
    return (units, host_predict_chunk(count, units))


def pt_detect_host(sig: Int, m: Int, n: Int, fs: Float64, design: PtDesign, beats: Int, counts: Int) raises:
    """Pan-Tompkins on m lines of n float32 samples at `sig` (ecg/qrs_body.mojo): each line's beats into its row of
    the m x n int32 table at `beats` (-1 after the last), their counts into the m int32 words at `counts`."""
    var x = SigPtr(unsafe_from_address=sig)
    var total = m * n
    var e = n + 2 * design.edge
    var filt = List[Float32](length=max(total, 1), fill=Float32(0))
    var work = List[Float32](length=max(m * e, 1), fill=Float32(0))
    var st = List[Float32](length=max(m * 2 * design.nsec, 1), fill=Float32(0))
    var fp = _sp(filt)
    var wp_ = _sp(work)
    var stp = _sp(st)
    var sos = design.sos.copy()
    var zic = design.zic.copy()
    var sosp = _sp(sos)
    var zp = _sp(zic)
    var nsec = design.nsec
    var edge = design.edge
    var l_par = _cells(m, total)
    var l_units = l_par[0]
    var l_chunk = l_par[1]

    def band(unit: Int) {imm m, imm n, imm l_chunk, imm x, imm fp, imm sosp, imm nsec, imm zp, imm wp_, imm stp,
                         imm edge}:
        for line in range(unit * l_chunk, min((unit + 1) * l_chunk, m)):  # this task's lines (serial recurrences)
            sosfiltfilt_line(x, fp, sosp, nsec, zp, wp_, stp, line, n, 1, edge, PAD_ODD)

    host_parallelize(band, l_units)
    var der = List[Float32](length=max(total, 1), fill=Float32(0))
    var sq = List[Float32](length=max(total, 1), fill=Float32(0))
    var mwi = List[Float32](length=max(total, 1), fill=Float32(0))
    var dp_ = _sp(der)
    var sp_ = _sp(sq)
    var mp = _sp(mwi)
    var scale = Float32(fs / 8.0)
    var width = design.width
    var inv_width = Float32(1.0 / Float64(width))
    var c_par = _cells(total, total * 8)
    var c_units = c_par[0]
    var c_chunk = c_par[1]

    def diff(unit: Int) {imm total, imm n, imm c_chunk, imm fp, imm dp_, imm sp_, imm scale}:
        for cell in range(unit * c_chunk, min((unit + 1) * c_chunk, total)):  # this task's (line, sample) cells
            pt_derivative_point(fp, dp_, cell // n, cell % n, n, scale)
            pt_square_point(dp_, sp_, cell // n, cell % n, n)

    host_parallelize(diff, c_units)

    def integrate(unit: Int) {imm total, imm n, imm c_chunk, imm sp_, imm mp, imm width, imm inv_width}:
        for cell in range(unit * c_chunk, min((unit + 1) * c_chunk, total)):  # this task's (line, sample) cells
            pt_integrate_point(sp_, mp, cell // n, cell % n, n, width, inv_width)

    host_parallelize(integrate, c_units)
    var ws = List[Int32](length=max(total, 1), fill=Int32(0))
    var wsp = _ip(Int(ws.unsafe_ptr()))
    var bp_ = _ip(beats)
    var cp = _ip(counts)
    var fs32 = Float32(fs)

    def decide(unit: Int) {imm m, imm n, imm l_chunk, imm fs32, imm fp, imm dp_, imm mp, imm bp_, imm wsp, imm cp}:
        for line in range(unit * l_chunk, min((unit + 1) * l_chunk, m)):  # this task's lines (serial decisions)
            pt_line_body(line, n, fs32, fp, dp_, mp, bp_, wsp, cp, n)

    host_parallelize(decide, l_units)
    _ = len(filt)
    _ = len(work)
    _ = len(st)
    _ = len(sos)
    _ = len(zic)
    _ = len(der)
    _ = len(sq)
    _ = len(mwi)
    _ = len(ws)


def correct_peaks_host(sig: Int, m: Int, n: Int, peaks: Int, k: Int, radius: Int, smooth: Int, direction: Int,
                       dst: Int) raises:
    """wfdb.processing.correct_peaks on m lines (ecg/qrs_body.mojo): the m x k int32 peak table at `peaks` (-1 after
    each line's last) corrected into `dst` (the same shape)."""
    if radius < 1:
        raise Error("ValueError: search_radius must be a positive number of samples")
    if smooth < 1:
        raise Error("ValueError: smooth_window_size must be a positive number of samples")
    var x = SigPtr(unsafe_from_address=sig)
    var total = m * n
    var y = List[Float32](length=max(total, 1), fill=Float32(0))
    var yp = _sp(y)
    var inv = Float32(1.0 / Float64(smooth))
    var c_par = _cells(total, total * smooth)
    var c_units = c_par[0]
    var c_chunk = c_par[1]

    def smooth_cells(unit: Int) {imm total, imm n, imm c_chunk, imm x, imm yp, imm smooth, imm inv}:
        for cell in range(unit * c_chunk, min((unit + 1) * c_chunk, total)):  # this task's (line, sample) cells
            cp_smooth_point(x, yp, cell // n, cell % n, n, smooth, inv)

    host_parallelize(smooth_cells, c_units)
    var pk = _ip(peaks)
    var up = List[Int32](length=max(m * k, 1), fill=Int32(0))
    var down = List[Int32](length=max(m * k, 1), fill=Int32(0))
    var both = List[Int32](length=max(m * k, 1), fill=Int32(0))
    var upp = _ip(Int(up.unsafe_ptr()))
    var dnp = _ip(Int(down.unsafe_ptr()))
    var bop = _ip(Int(both.unsafe_ptr()))
    var cells = m * k
    var p_par = _cells(cells, cells * 2 * radius)
    var p_units = p_par[0]
    var p_chunk = p_par[1]

    def shifts(unit: Int) {imm cells, imm k, imm n, imm p_chunk, imm yp, imm pk, imm radius, imm upp, imm dnp,
                           imm bop}:
        for cell in range(unit * p_chunk, min((unit + 1) * p_chunk, cells)):  # this task's (line, peak) cells
            cp_shift_point(yp, pk, cell // k, cell % k, k, n, radius, upp, dnp, bop)

    if cells > 0:
        host_parallelize(shifts, p_units)
    var out = _ip(dst)
    var l_par = _cells(m, cells)
    var l_units = l_par[0]
    var l_chunk = l_par[1]

    def choose(unit: Int) {imm m, imm k, imm n, imm l_chunk, imm yp, imm pk, imm direction, imm upp, imm dnp, imm bop,
                           imm out}:
        for line in range(unit * l_chunk, min((unit + 1) * l_chunk, m)):  # this task's lines
            cp_line_choose(yp, pk, line, k, n, direction, upp, dnp, bop, out)

    host_parallelize(choose, l_units)
    _ = len(y)
    _ = len(up)
    _ = len(down)
    _ = len(both)


def blocks_out(words: List[UInt64], m: Int, addresses: List[Int]):
    """Block j (m words) of `words` into the caller's buffer at addresses[j] (each a float64 output), every block's
    words across the host cores."""
    var count = len(addresses) * m
    var ap = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(addresses.unsafe_ptr()))
    var src = W64(unsafe_from_address=Int(words.unsafe_ptr()))
    var c_par = _cells(count, count)
    var c_units = c_par[0]
    var c_chunk = c_par[1]

    def copy(unit: Int) {imm count, imm c_chunk, imm m, imm ap, imm src}:
        for cell in range(unit * c_chunk, min((unit + 1) * c_chunk, count)):  # this task's words
            var j = cell // m
            W64(unsafe_from_address=ap[j])[cell - j * m] = src[cell]

    if count > 0:
        host_parallelize(copy, c_units)
    _ = len(addresses)


def compare_host(m: Int, ref_i: Int, a: Int, test: Int, b: Int, window: Int, matching: Int, stats: List[Int]):
    """wfdb.processing.compare_annotations on m lines (one line per task item: the matching is serial by nature);
    the CMP_WORDS statistics into the m-word buffers at `stats`."""
    var rp = _ip(ref_i)
    var tp = _ip(test)
    var mp = _ip(matching)
    var words = List[UInt64](length=max(CMP_WORDS * m, 1), fill=0)
    var sp = W64(unsafe_from_address=Int(words.unsafe_ptr()))
    var l_par = _cells(m, m * (a + b))
    var l_units = l_par[0]
    var l_chunk = l_par[1]

    def lines(unit: Int) {imm m, imm a, imm b, imm l_chunk, imm rp, imm tp, imm window, imm mp, imm sp}:
        for line in range(unit * l_chunk, min((unit + 1) * l_chunk, m)):  # this task's lines
            cmp_line_body(line, rp, a, tp, b, window, mp, sp, m)

    if m > 0:
        host_parallelize(lines, l_units)
    blocks_out(words, m, stats)


def rr_host[T: DType = DType.int32, TO_SAMPLES: Bool = False](
    m: Int, beats: Int, k: Int, fs: Float64, seconds: Bool, min_rr: Float64, has_min: Bool, max_rr: Float64,
    has_max: Bool, rr: Int, counts: Int,
):
    """wfdb.processing.calc_rr on m lines (one line per task item); T and TO_SAMPLES are `rr_line_body`'s."""
    var bp_ = MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=beats)
    var rp = W64(unsafe_from_address=rr)
    var cp = _ip(counts)
    var fsw = dw(fs)
    var lo = dw(min_rr)
    var hi = dw(max_rr)
    var l_par = _cells(m, m * k)
    var l_units = l_par[0]
    var l_chunk = l_par[1]

    def lines(unit: Int) {imm m, imm k, imm l_chunk, imm bp_, imm fsw, imm seconds, imm lo, imm has_min, imm hi,
                          imm has_max, imm rp, imm cp}:
        for line in range(unit * l_chunk, min((unit + 1) * l_chunk, m)):  # this task's lines
            rr_line_body[T, TO_SAMPLES](line, bp_, k, fsw, seconds, lo, has_min, hi, has_max, rp, cp)

    if m > 0:
        host_parallelize(lines, l_units)


def mean_hr_host(m: Int, rr: Int, k: Int, fs: Float64, seconds: Bool, min_rr: Float64, has_min: Bool,
                 max_rr: Float64, has_max: Bool, dst: Int):
    """wfdb.processing.calc_mean_hr of m RR rows (one line per task item)."""
    var rp = W64(unsafe_from_address=rr)
    var dp_ = W64(unsafe_from_address=dst)
    var fsw = dw(fs)
    var lo = dw(min_rr)
    var hi = dw(max_rr)
    var l_par = _cells(m, m * k)
    var l_units = l_par[0]
    var l_chunk = l_par[1]

    def lines(unit: Int) {imm m, imm k, imm l_chunk, imm rp, imm fsw, imm seconds, imm lo, imm has_min, imm hi,
                          imm has_max, imm dp_}:
        for line in range(unit * l_chunk, min((unit + 1) * l_chunk, m)):  # this task's lines
            mean_hr_line_body(line, rp, k, fsw, seconds, lo, has_min, hi, has_max, dp_)

    if m > 0:
        host_parallelize(lines, l_units)


def hrv_host(m: Int, beats: Int, k: Int, fs: Float64, dst: List[Int]):
    """The time-domain HRV of m lines (one line per task item): the HRV_WORDS measures into the m-word buffers at
    `dst`."""
    var bp_ = _ip(beats)
    var words = List[UInt64](length=max(HRV_WORDS * m, 1), fill=0)
    var dp_ = W64(unsafe_from_address=Int(words.unsafe_ptr()))
    var to_ms = dw(1000.0 / fs)
    var l_par = _cells(m, m * k)
    var l_units = l_par[0]
    var l_chunk = l_par[1]

    def lines(unit: Int) {imm m, imm k, imm l_chunk, imm bp_, imm to_ms, imm dp_}:
        for line in range(unit * l_chunk, min((unit + 1) * l_chunk, m)):  # this task's lines
            hrv_line_body(line, bp_, k, to_ms, dp_, m)

    if m > 0:
        host_parallelize(lines, l_units)
    blocks_out(words, m, dst)
