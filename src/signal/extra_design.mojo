# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SINGLE FILTERS AND SMALL FORMS OF scipy.signal (lane w804, 2026-12-23): iirnotch, iirpeak, iircomb, gammatone,
band_stop_obj and abcd_normalize: host float64 arithmetic on a filter's own few numbers, every product pinned
(signal/sig_math.mojo), so the bits are the same everywhere; no array of data is involved, so they answer under either
device word. czt_points, the points of the CZT and ZoomFFT objects and firwin_2d answer as many numbers as are asked for: one
launch on the library's column (signal/more_cells.mojo MC_ROOT .. MC_RADIAL). No function here takes a signal.

SciPy 1.18.1's formulas, order of checks and words. CARE: once per call. No state."""
from std.math import floor
from core.d64_math import dtanpi
from core.d64_words import dv, dw
from core.fn_entry_kit import FnResult
from core.special_ellip_d64 import sx_ellipk
from signal.analog_design import acosh64, pow10m1
from signal.design import firwin_design, firwin_of_window
from signal.filter_forms import StateForm
from signal.more_cells import MC_ARC, MC_PRODUCT, MC_RADIAL, MC_ROOT, MC_SPIRAL
from signal.samples_run import SampleTables, samples_run
from signal.sig_decide import sig_firwin_cut
from signal.sig_math import (
    C64, PI64, c64_abs, c64_add, c64_div, c64_mul, cospi64, exp64, log64, m64, sinpi64, sqrt64,
)
from signal.window_name import WindowName, window_made, window_named


def _tanpi(x: Float64) -> Float64:
    return dv(dtanpi(dw(x)))


def nearest_even(x: Float64) -> Float64:
    """Python's round: to the nearest whole number, a tie to the even one."""
    var near = floor(x + 0.5)
    if near - x == 0.5 and floor(near * 0.5) * 2.0 != near:
        near -= 1.0
    return near


def notch_or_peak(w0_in: Float64, quality: Float64, fs: Float64, peak: Bool, mut a: List[Float64]) raises -> List[Float64]:
    """iirnotch's and iirpeak's b; a is made. The frequencies stay in half turns, whose reduction is exact."""
    var w0 = 2.0 * w0_in / fs
    if not (w0 <= 1.0 and w0 >= 0.0):
        raise Error("ValueError: w0 should be such that 0 < w0 < 1")
    var beta = _tanpi(w0 / quality / 2.0)
    var gain = 1.0 / (1.0 + beta)
    var c = cospi64(w0)
    a = [1.0, -2.0 * m64(gain, c), 2.0 * gain - 1.0]
    if peak:
        var top = m64(beta, gain)  # 1 - gain (lane w831: a narrow peak's was a difference of numbers next to 1)
        return [top, 0.0, -top]
    return [gain, -2.0 * m64(gain, c), gain]


def comb(w0: Float64, quality: Float64, fs: Float64, peak: Bool, pass_zero: Bool, mut a: List[Float64]) raises -> List[Float64]:
    """iircomb's b; a is made."""
    if not (w0 > 0.0 and w0 < fs / 2.0):
        raise Error("ValueError: w0 must be between 0 and " + String(fs / 2.0) + " (Nyquist), but given " + String(w0) + ".")
    var n = Int(nearest_even(fs / w0))
    if abs(w0 - fs / Float64(n)) / fs > 1e-14:
        raise Error("ValueError: fs must be divisible by w0.")
    # tan(n w_delta / 4), w_delta = 2 pi w0 / (fs quality)
    var beta = _tanpi(m64(Float64(n), w0) / m64(fs, quality) / 2.0)
    var ax = (1.0 - beta) / (1.0 + beta)
    var bx = (beta if peak else 1.0) / (1.0 + beta)
    var cx = (-beta if peak else 1.0) / (1.0 + beta)
    var sign = -1.0 if peak == pass_zero else 1.0
    var b = List[Float64](length=n + 1, fill=0.0)
    a = List[Float64](length=n + 1, fill=0.0)
    b[0] = bx
    b[n] = sign * cx
    a[0] = 1.0
    a[n] = sign * ax
    return b^


def _bandwidth(hz: Float64) -> Float64:
    """1.019 equivalent rectangular bandwidths of the ear at `hz`."""
    return m64(1.019, hz / 9.26449 + 24.7)


def gammatone_checks(freq: Float64, fs: Float64) raises:
    if not (freq > 0.0 and freq < fs / 2.0):
        raise Error("ValueError: The frequency must be between 0 and " + String(fs / 2.0) + " (Nyquist), but given "
                    + String(freq) + ".")


def gammatone_taps(freq: Float64, order: Int, numtaps: Int, fs: Float64) raises -> List[Float64]:
    """gammatone(ftype='fir'): t^(order - 1) exp(-2 pi bw t) cos(2 pi f t), of gain 1 at f."""
    if not (order > 0 and order <= 24):
        raise Error("ValueError: Invalid order: order must be > 0 and <= 24.")
    var bw = 2.0 * m64(PI64, _bandwidth(freq))
    var scale = 2.0 / fs
    for k in range(order):  # small-loop(at most 24 factors)
        scale = m64(scale, bw)
        if k > 0:
            scale = scale / Float64(k)
    var b = List[Float64](capacity=max(numtaps, 0))
    for i in range(numtaps):  # small-loop(a filter's taps)
        var t = Float64(i) / fs
        var v = m64(scale, m64(exp64(-m64(bw, t)), cospi64(2.0 * m64(freq, t))))
        for _ in range(order - 1):  # small-loop(at most 23 factors)
            v = m64(v, t)
        b.append(v)
    return b^


def gammatone_sections(freq: Float64, fs: Float64, mut a: List[Float64]) -> List[Float64]:
    """gammatone(ftype='iir'): Slaney's fourth-order digital filter (b of 5, a of 9)."""
    var t = 1.0 / fs
    var bwt = m64(2.0 * m64(PI64, _bandwidth(freq)), t)
    var turns = 2.0 * m64(freq, t)  # fr in half turns
    var c1 = cospi64(turns)
    var s1 = sinpi64(turns)
    var c2 = cospi64(2.0 * turns)
    var s2 = sinpi64(2.0 * turns)
    var c3 = cospi64(3.0 * turns)
    var c4 = cospi64(4.0 * turns)
    var root = sqrt64(8.0)
    var g3 = m64(sqrt64(3.0 + root), s1)
    var g4 = m64(sqrt64(3.0 - root), s1)
    var down = exp64(-bwt)
    # the gain at the center
    var g1 = C64(-2.0 * m64(c2, t), -2.0 * m64(s2, t))
    var g2 = C64(2.0 * m64(m64(down, c1), t), 2.0 * m64(m64(down, s1), t))
    var whole = C64(1.0, 0.0)
    var terms: List[Float64] = [c1 - g4, c1 + g4, c1 - g3, c1 + g3]
    for k in range(4):  # small-loop(four factors)
        whole = c64_mul(whole, c64_add(g1, C64(m64(g2.re, terms[k]), m64(g2.im, terms[k]))))
    var below = C64(-2.0 * m64(down, down) - 2.0 * c2 + 2.0 * m64(1.0 + c2, down), -2.0 * s2 + 2.0 * m64(s2, down))
    var square = c64_mul(below, below)
    var g = c64_abs(c64_div(whole, c64_mul(square, square)))
    var t4 = m64(m64(t, t), m64(t, t)) / g
    var p = List[Float64](capacity=9)  # down^k
    for k in range(9):  # small-loop(nine powers)
        p.append(exp64(-m64(Float64(k), bwt)))
    a = [
        1.0, -8.0 * m64(c1, p[1]), 4.0 * m64(4.0 + 3.0 * c2, p[2]), -8.0 * m64(6.0 * c1 + c3, p[3]),
        2.0 * m64(18.0 + 16.0 * c2 + c4, p[4]), -8.0 * m64(6.0 * c1 + c3, p[5]), 4.0 * m64(4.0 + 3.0 * c2, p[6]),
        -8.0 * m64(c1, p[7]), p[8],
    ]
    return [t4, -4.0 * m64(t4, m64(c1, p[1])), 6.0 * m64(t4, m64(c2, p[2])), -4.0 * m64(t4, m64(c3, p[3])),
            m64(t4, m64(c4, p[4]))]


def band_stop_order(wp: Float64, ind: Int, passb: List[Float64], stopb: List[Float64], gpass: Float64, gstop: Float64,
                    kind: Int) raises -> Float64:
    """band_stop_obj: the (fractional) order that a band-stop filter needs with its pass edge `ind` moved to wp; kind 0
    'butter', 1 'cheby', 2 'ellip'."""
    if gpass <= 0.0:
        raise Error("ValueError: gpass should be larger than 0.0")
    if gstop <= 0.0:
        raise Error("ValueError: gstop should be larger than 0.0")
    if gpass > gstop:
        raise Error("ValueError: gpass should be smaller than gstop")
    if len(passb) != 2 or len(stopb) != 2:
        raise Error("ValueError: mojolearn.signal.band_stop_obj: passb and stopb must hold two frequencies each")
    if ind < 0 or ind > 1:
        raise Error("ValueError: mojolearn.signal.band_stop_obj: ind must be 0 or 1, got " + String(ind))
    var p0 = wp if ind == 0 else passb[0]
    var p1 = wp if ind == 1 else passb[1]
    var nat = 0.0
    for k in range(2):  # small-loop(two edges)
        var v = abs(m64(stopb[k], p0 - p1) / (m64(stopb[k], stopb[k]) - m64(p0, p1)))
        nat = v if k == 0 or v < nat else nat
    var high = pow10m1(0.1 * gstop)
    var low = pow10m1(0.1 * gpass)
    if kind == 0:
        return log64(high / low) / (2.0 * log64(nat))
    if kind == 1:
        return acosh64(sqrt64(high / low)) / acosh64(nat)
    var m1 = low / high
    var m0 = 1.0 / m64(nat, nat)
    var d0 = dv(sx_ellipk(dw(m0), dw(1.0 - m0))) / dv(sx_ellipk(dw(1.0 - m0), dw(m0)))
    var d1 = dv(sx_ellipk(dw(m1), dw(1.0 - m1))) / dv(sx_ellipk(dw(1.0 - m1), dw(m1)))
    return d0 / d1


struct GivenMatrix(Copyable, Movable):
    """One of abcd_normalize's four, or none (0 x 0)."""
    var values: List[Float64]
    var rows: Int
    var cols: Int

    def __init__(out self):
        self.values = List[Float64]()
        self.rows = 0
        self.cols = 0


def _fitted(m: GivenMatrix, rows: Int, cols: Int, name: String) raises -> List[Float64]:
    if len(m.values) == 0:
        return List[Float64](length=rows * cols, fill=0.0)
    if m.rows != rows or m.cols != cols:
        raise Error("ValueError: Parameter " + name + " has shape (" + String(m.rows) + ", " + String(m.cols)
                    + ") but should be (" + String(rows) + ", " + String(cols) + ")!")
    return m.values.copy()


def states_completed(a: GivenMatrix, b: GivenMatrix, c: GivenMatrix, d: GivenMatrix, given: List[Bool]) raises -> StateForm:
    """abcd_normalize: the matrices not given as zeros of the shape the others say."""
    if not (given[0] or given[1] or given[2]):
        raise Error("ValueError: Dimension n is undefined for parameters A = B = C = None!")
    if not (given[1] or given[3]):
        raise Error("ValueError: Dimension p is undefined for parameters B = D = None!")
    if not (given[2] or given[3]):
        raise Error("ValueError: Dimension q is undefined for parameters C = D = None!")
    var n = a.rows if a.rows != 0 else (b.rows if b.rows != 0 else c.cols)
    var p = b.cols if b.cols != 0 else d.cols
    var q = c.rows if c.rows != 0 else d.rows
    var s = StateForm(n, p, q)
    s.a = _fitted(a, n, n, String("A"))
    s.b = _fitted(b, n, p, String("B"))
    s.c = _fitted(c, q, n, String("C"))
    s.d = _fitted(d, q, p, String("D"))
    return s^


def spiral_points[DEVICE: Bool](m: Int, ratio: C64, has_ratio: Bool, start: C64, mut made: FnResult) raises:
    """czt_points: start ratio^-k, k below m; without a ratio the m-th roots of one, times start. Into field 0."""
    if m < 1:
        raise Error("ValueError: Invalid number of CZT output points (" + String(m) + ") specified. "
                    + "m must be positive and integer type.")
    var first: List[UInt64] = [dw(start.re), dw(start.im)]
    var words: List[Int64] = [Int64(m)]
    var step = List[UInt64]()
    if has_ratio:
        # ratio^-k from the squarings of 1 / ratio (signal/more_cells.mojo `_spiral`)
        step = [dw(1.0), dw(0.0)]
        var bit = c64_div(C64(1.0, 0.0), ratio)
        var span = 1
        while span < m:  # small-loop(log2 m squarings)
            step.append(dw(bit.re))
            step.append(dw(bit.im))
            bit = c64_mul(bit, bit)
            span *= 2
    var t = SampleTables(step^, List[UInt64](), first^, words^)
    var dst = made.alloc(0, [m])
    if has_ratio:
        samples_run[MC_SPIRAL, DType.uint64, 2, DEVICE](t, m, 300, dst)
    else:
        samples_run[MC_ROOT, DType.uint64, 2, DEVICE](t, m, 100, dst)


def zoom_points[DEVICE: Bool](m: Int, fn_given: List[Float64], fs: Float64, endpoint: Bool, mut made: FnResult) raises:
    """ZoomFFT's points: exp(2 pi i f / fs) at its m frequencies f of [f1, f2], each angle from its own frequency. Into
    field 0."""
    if len(fn_given) != 1 and len(fn_given) != 2:
        raise Error("ValueError: fn must be a scalar or 2-length sequence")
    if m < 1:
        raise Error("ValueError: Invalid number of CZT output points (" + String(m) + ") specified. "
                    + "m must be positive and integer type.")
    if fs == 0.0 or (endpoint and m == 1):
        raise Error("ZeroDivisionError: division by zero")
    var f1 = fn_given[0] if len(fn_given) == 2 else 0.0
    var step = (fn_given[len(fn_given) - 1] - f1) / Float64(m - 1 if endpoint else m)
    var line: List[UInt64] = [dw(f1), dw(step), dw(fs)]
    var t = SampleTables(List[UInt64](), List[UInt64](), line^, List[Int64]())
    samples_run[MC_ARC, DType.uint64, 2, DEVICE](t, m, 100, made.alloc(0, [m]))


def _tap_words(taps: List[Float64]) -> List[UInt64]:
    var w = List[UInt64](capacity=len(taps))
    for v in taps:  # small-loop(one filter's taps)
        w.append(dw(v))
    return w^


def _line_taps[DEVICE: Bool](numtaps: Int, cut: List[Float64], w: WindowName, pass_zero: Bool, scale: Bool) raises -> List[Float64]:
    """One dimension's design: by a point formula, or (lane w1091) by the points of a window that takes a table, made on
    the column."""
    if w.table == 0:
        return firwin_design(numtaps, cut, w.spec, pass_zero, scale)
    return firwin_of_window(cut, window_made[DEVICE](w, numtaps, True), pass_zero, scale)


def plane_taps[DEVICE: Bool](rows: Int, cols: Int, window: String, cutoff: List[Float64], fs: Float64, circular: Bool,
                             pass_zero: Bool, scale: Bool, mut made: FnResult) raises:
    """firwin_2d: the product of two one-dimensional designs, hsize[0] x hsize[1]; or, circular, one design eight times as
    long read at each point's distance from the center, hsize[1] x hsize[0] as SciPy's meshgrid lays it. Into field 0:
    the taps on the column, one or two filters' own taps on the host."""
    var cut = sig_firwin_cut(cutoff, fs)
    if circular:
        var n = max(rows, cols) * 8
        var h = _line_taps[DEVICE](n, cut, window_named(window, String("firwin_2d")), pass_zero, scale)
        var places: List[Int64] = [Int64(rows), Int64(cols), Int64(n)]
        var plane = SampleTables(_tap_words(h), List[UInt64](), List[UInt64](), places^)
        samples_run[MC_RADIAL, DType.uint64, 1, DEVICE](plane, rows * cols, 40, made.alloc(0, [cols, rows]))
        return
    # two names, or (lane w1091) two (name, *parameters) tuples (core/member_untyped.mojo `_name_tuple`)
    var parts = window.split("\x1e") if window.find("\x1e") >= 0 else window.split("\x1f")
    if len(parts) != 2:
        raise Error("ValueError: window must be a 2-element tuple or list")
    var first = window_named(String(parts[0]), String("firwin_2d"))
    var second = window_named(String(parts[1]), String("firwin_2d"))
    var down = _line_taps[DEVICE](rows, cut, first, pass_zero, scale)
    var across = _line_taps[DEVICE](cols, cut, second, pass_zero, scale)
    var width: List[Int64] = [Int64(cols)]
    var t = SampleTables(_tap_words(down), _tap_words(across), List[UInt64](), width^)
    samples_run[MC_PRODUCT, DType.uint64, 1, DEVICE](t, rows * cols, 4, made.alloc(0, [rows, cols]))
