# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The windows that undo a short-time Fourier transform (lane w804, 2026-12-23; scipy.signal 1.18.1, _short_time_fft.py):
the canonical dual window of a window and a step, and the dual window closest to a wished one (closest_STFT_dual_window).

Made on the call's column (lane w830), float64, every product pinned: signal/more_cells.mojo's cells MC_COMB_POWER ..
MC_DUAL_CLOSEST, one body of both columns. The samples a whole number of steps apart are added once, ascending, for the
`hop` places they share (one unit each), and every sample of an answer is a cell of its own; the sums of the scaling
factor go by runs of DUAL_RUN samples, the runs added here in order. No state."""
from core.d64_words import dcanon, dv, dw
from core.fn_entry_kit import FN_C128, FN_F64, FnIntPtr, FnResult, fn_shape_text
from signal.more_cells import (
    DUAL_RUN, MC_COMB_CROSS, MC_COMB_POWER, MC_DUAL, MC_DUAL_ABOVE, MC_DUAL_BELOW, MC_DUAL_CLOSEST,
)
from signal.more_request import mo_array, mo_complex, mo_is_complex, mo_word
from signal.result_put import put_complex, put_f64
from signal.samples_run import SampleTables, samples_list
from signal.sig_math import C64, c64_abs, c64_abs2, c64_add, c64_div, m64, sqrt64

#: numpy.finfo(float64).resolution
comptime _RESOLUTION = 1e-15


def _pairs(values: List[C64], mut into: List[UInt64]):
    """The samples appended as pairs of float64 words."""
    for i in range(len(values)):  # small-loop(a window's samples, packed for the upload)
        into.append(dw(values[i].re))
        into.append(dw(values[i].im))


def _samples(words: List[UInt64], count: Int) -> List[C64]:
    var out = List[C64](capacity=count)
    for i in range(count):  # small-loop(a window's samples, unpacked)
        out.append(C64(dv(words[2 * i]), dv(words[2 * i + 1])))
    return out^


def _powers[DEVICE: Bool](mut t: SampleTables, m: Int, hop: Int) raises:
    """t.b = the power of each comb of the window in t.a, refused where one adds up to nothing (no inverse)."""
    if hop > m:
        raise Error("ValueError: hop=" + String(hop) + " is larger than window length of " + String(m)
                    + " => STFT not invertible!")
    var power = samples_list[MC_COMB_POWER, 1, DEVICE](t, hop, 8 * (m // hop + 1))
    var most = 0.0
    for i in range(hop):  # small-loop(the step's places)
        most = max(most, dv(power[i]))
    for i in range(hop):  # small-loop(the step's places)
        if not (dv(power[i]) >= m64(_RESOLUTION, most)) or dv(power[i]) == 0.0:
            raise Error("ValueError: Short-time Fourier Transform not invertible!")
    t.b = power^


def canonical_dual[DEVICE: Bool](win: List[C64], hop: Int) raises -> List[C64]:
    """win over the sum of |win|^2 at every step of `hop`."""
    var m = len(win)
    var words = List[UInt64](capacity=2 * m)
    _pairs(win, words)
    var t = SampleTables(words^, List[UInt64](), List[UInt64](), [Int64(m), Int64(hop)], holds_a=True)
    _powers[DEVICE](t, m, hop)
    return _samples(samples_list[MC_DUAL, 2, DEVICE](t, m, 4), m)


def unit_combs[DEVICE: Bool](win: List[C64], hop: Int) raises -> List[C64]:
    """win over the norm of its samples a whole number of steps apart (ShortTimeFFT.from_win_equals_dual)."""
    var m = len(win)
    var words = List[UInt64](capacity=2 * m)
    _pairs(win, words)
    var t = SampleTables(words^, List[UInt64](), List[UInt64](), [Int64(m), Int64(hop)], holds_a=True)
    var power = samples_list[MC_COMB_POWER, 1, DEVICE](t, hop, 8 * (m // hop + 1))
    var most = 0.0
    for i in range(m):  # admission: a window's samples
        most = max(most, sqrt64(c64_abs2(win[i])))
    for i in range(hop):  # small-loop(the step's places)
        var norm = sqrt64(dv(power[i]))
        if not (norm > m64(_RESOLUTION, most)):
            raise Error("ValueError: Parameter desired_win does not have valid STFT dual window for hop=" + String(hop) + "!")
        power[i] = dw(norm)
    t.b = power^
    return _samples(samples_list[MC_DUAL, 2, DEVICE](t, m, 4), m)


def closest_dual[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """closest_STFT_dual_window: arrays 0 win, 1 desired_dual (not given: ones); words 0 hop, 1 scaled."""
    var wx = mo_array(a, q, 0)
    var dx = mo_array(a, q, 1)
    if wx.rank() != 1 or (dx.address != 0 and (dx.rank() != 1 or dx.count() != wx.count())):
        raise Error("ValueError: Parameters `win` and `desired_dual` are not 1d arrays of equal length (win.shape="
                    + fn_shape_text(wx.dims) + ", desired_dual.shape=" + fn_shape_text(dx.dims) + ")!")
    var win = mo_complex(wx, String("win"))
    var m = len(win)
    var wished = mo_complex(dx, String("desired_dual")) if dx.address != 0 else List[C64](length=m, fill=C64(1.0, 0.0))
    for i in range(m):  # admission: a window's samples
        if win[i].re - win[i].re != 0.0 or win[i].im - win[i].im != 0.0:
            raise Error("ValueError: Parameter win must have finite entries!")
        if wished[i].re - wished[i].re != 0.0 or wished[i].im - wished[i].im != 0.0:
            raise Error("ValueError: Parameter desired_dual must have finite entries!")
    var hop = mo_word(q, 0)
    if hop < 1 or hop > m:
        raise Error("ValueError: Parameter hop=" + String(hop) + " is not an integer between 1 and len(win)=" + String(m) + "!")
    var words = List[UInt64](capacity=4 * m)
    _pairs(win, words)
    _pairs(wished, words)
    var t = SampleTables(words^, List[UInt64](), List[UInt64](), [Int64(m), Int64(hop)], holds_a=True)
    _powers[DEVICE](t, m, hop)
    # the wished window's part that is a dual window's is the dual times each comb's sum of conj(win) wished
    var cross = samples_list[MC_COMB_CROSS, 2, DEVICE](t, hop, 8 * (m // hop + 1))
    for i in range(2 * hop):  # small-loop(the step's places)
        t.b.append(cross[i])
    var alpha = C64(1.0, 0.0)
    if mo_word(q, 1) != 0:
        var runs = (m + DUAL_RUN - 1) // DUAL_RUN
        var above_runs = samples_list[MC_DUAL_ABOVE, 2, DEVICE](t, runs, 24 * DUAL_RUN)
        var below_runs = samples_list[MC_DUAL_BELOW, 1, DEVICE](t, runs, 16 * DUAL_RUN)
        var above = C64(0.0, 0.0)
        var below = 0.0
        for r in range(runs):  # small-loop(the runs' sums)
            above = c64_add(above, C64(dv(above_runs[2 * r]), dv(above_runs[2 * r + 1])))
            below += dv(below_runs[r])
        if not (c64_abs(above) > 0.0 and below > _RESOLUTION):
            raise Error("ValueError: Unable to calculate scaled closest dual window due to numerically unstable scaling factor! "
                        + "Try setting parameter `scaled` to False.")
        alpha = c64_div(above, C64(below, 0.0))
    var factor: List[UInt64] = [dcanon(dw(alpha.re)), dcanon(dw(alpha.im))]
    t.c = factor^
    var made = _samples(samples_list[MC_DUAL_CLOSEST, 2, DEVICE](t, m, 24), m)
    var pair = mo_is_complex(wx) or mo_is_complex(dx)
    var names: List[String] = [String("dual_win"), String("alpha")]
    var kinds = List[Int](length=2, fill=FN_C128 if pair else FN_F64)
    var fields = FnResult(names^, kinds^)
    if pair:
        put_complex(fields, 0, made, [m])
        put_complex(fields, 1, [alpha], List[Int]())
        return fields^
    var real = List[Float64](capacity=m)
    for i in range(m):  # small-loop(a window's samples)
        real.append(made[i].re)
    put_f64(fields, 0, real, [m])
    put_f64(fields, 1, [alpha.re], List[Int]())
    return fields^
