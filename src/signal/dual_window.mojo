# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The windows that undo a short-time Fourier transform (lane w804, 2026-12-23; scipy.signal 1.18.1, _short_time_fft.py):
the canonical dual window of a window and a step, and the dual window closest to a wished one (closest_STFT_dual_window).

A window's own numbers, a few thousand at most, in float64 on the host with the other designs, every product pinned: each
sample's sum runs over the window's samples a whole number of steps away, in one order. No state."""
from core.fn_entry_kit import FN_C128, FN_F64, FnIntPtr, FnResult, fn_shape_text
from signal.more_request import mo_array, mo_complex, mo_is_complex, mo_word
from signal.result_put import put_complex, put_f64
from signal.sig_math import C64, c64_abs, c64_abs2, c64_add, c64_conj, c64_div, c64_mul, c64_sub, m64

#: numpy.finfo(float64).resolution
comptime _RESOLUTION = 1e-15


def canonical_dual(win: List[C64], hop: Int) raises -> List[C64]:
    """win over the sum of |win|^2 at every step of `hop`."""
    var m = len(win)
    if hop > m:
        raise Error("ValueError: hop=" + String(hop) + " is larger than window length of " + String(m)
                    + " => STFT not invertible!")
    var sums = List[Float64](capacity=m)
    var most = 0.0
    for i in range(m):  # small-loop(a window's samples)
        var s = c64_abs2(win[i])
        for k in range(hop, m, hop):  # small-loop(the steps)
            if i >= k:
                s += c64_abs2(win[i - k])
            if i + k < m:
                s += c64_abs2(win[i + k])
        sums.append(s)
        most = max(most, s)
    var made = List[C64](capacity=m)
    for i in range(m):  # small-loop(a window's samples)
        if not (sums[i] >= m64(_RESOLUTION, most)) or sums[i] == 0.0:
            raise Error("ValueError: Short-time Fourier Transform not invertible!")
        made.append(C64(win[i].re / sums[i], win[i].im / sums[i]))
    return made^


def closest_dual(a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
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
    var dual = canonical_dual(win, hop)
    var products = List[C64](capacity=m)
    for i in range(m):  # small-loop(a window's samples)
        products.append(c64_mul(c64_conj(win[i]), wished[i]))
    # the wished window's part that is a dual window's: win^d times the sum of conj(win) wished at every step
    var part = List[C64](capacity=m)
    for i in range(m):  # small-loop(a window's samples)
        var s = products[i]
        for k in range(hop, m, hop):  # small-loop(the steps)
            if i >= k:
                s = c64_add(s, products[i - k])
            if i + k < m:
                s = c64_add(s, products[i + k])
        part.append(c64_mul(dual[i], s))
    var alpha = C64(1.0, 0.0)
    if mo_word(q, 1) != 0:
        var above = C64(0.0, 0.0)
        var below = 0.0
        for i in range(m):  # small-loop(a window's samples)
            above = c64_add(above, c64_mul(c64_conj(part[i]), dual[i]))
            below += c64_abs2(part[i])
        if not (c64_abs(above) > 0.0 and below > _RESOLUTION):
            raise Error("ValueError: Unable to calculate scaled closest dual window due to numerically unstable scaling factor! "
                        + "Try setting parameter `scaled` to False.")
        alpha = c64_div(above, C64(below, 0.0))
    var made = List[C64](capacity=m)
    for i in range(m):  # small-loop(a window's samples)
        made.append(c64_add(dual[i], c64_mul(alpha, c64_sub(wished[i], part[i]))))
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
