# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The window functions of `mojolearn.signal` (lane nf-signal, 2026-12-01), with scipy.signal.windows' names,
parameters and definitions, computed once per call on the host in float64 (signal/sig_math.mojo: the same words on
every host). A window is a table: the kernels read its float32 rounding (the FIR designs, the spectral estimates).

ANGLES. Where a window's angle is a rational multiple of 2 pi (the cosine sums, Bohman, Bartlett-Hann, cosine,
Lanczos) the value is the FFT family's twiddle rule `fft_cos_sin64(t, n)` (x_fft/fft_plan.mojo: integer arithmetic
places the angle, no reduction error); the Tukey taper's angle depends on a real `alpha` and uses `cospi64`.

SYMMETRY. scipy's `sym=False` (get_window's default `fftbins=True`) computes the symmetric window of M + 1 points
and drops the last (`_extend` / `_truncate`); the same here.
"""
from std.math import floor
from x_fft.fft_plan import fft_cos_sin64
from signal.sig_math import m64, cospi64, exp64, pow64, sqrt64, bessel_i0_64, PI64

comptime WIN_BOXCAR = 1
comptime WIN_TRIANG = 2
comptime WIN_PARZEN = 3
comptime WIN_BOHMAN = 4
comptime WIN_BLACKMAN = 5
comptime WIN_NUTTALL = 6
comptime WIN_BLACKMANHARRIS = 7
comptime WIN_FLATTOP = 8
comptime WIN_BARTLETT = 9
comptime WIN_HANN = 10
comptime WIN_BARTHANN = 11
comptime WIN_HAMMING = 12
comptime WIN_COSINE = 13
comptime WIN_KAISER = 14
comptime WIN_GAUSSIAN = 15
comptime WIN_GENERAL_GAUSSIAN = 16
comptime WIN_TUKEY = 17
comptime WIN_EXPONENTIAL = 18
comptime WIN_LANCZOS = 19
comptime WIN_GENERAL_HAMMING = 20
#: scipy.signal.windows names that exist and are not implemented here (refused in words, never computed otherwise).
comptime WIN_NOT_BUILT = -2


def window_code(name: String) -> Int:
    """scipy.signal.get_window's names and aliases (`_win_equiv`) -> a code; -1 unknown, WIN_NOT_BUILT for a scipy
    window this family does not compute."""
    if name == "boxcar" or name == "box" or name == "ones" or name == "rect" or name == "rectangular":
        return WIN_BOXCAR
    if name == "triang" or name == "triangle" or name == "tri":
        return WIN_TRIANG
    if name == "parzen" or name == "parz" or name == "par":
        return WIN_PARZEN
    if name == "bohman" or name == "bman" or name == "bmn":
        return WIN_BOHMAN
    if name == "blackman" or name == "black" or name == "blk":
        return WIN_BLACKMAN
    if name == "nuttall" or name == "nutl" or name == "nut":
        return WIN_NUTTALL
    if name == "blackmanharris" or name == "blackharr" or name == "bkh":
        return WIN_BLACKMANHARRIS
    if name == "flattop" or name == "flat" or name == "flt":
        return WIN_FLATTOP
    if name == "bartlett" or name == "bart" or name == "brt":
        return WIN_BARTLETT
    if name == "hann" or name == "han":
        return WIN_HANN
    if name == "barthann" or name == "brthan" or name == "bth":
        return WIN_BARTHANN
    if name == "hamming" or name == "hamm" or name == "ham":
        return WIN_HAMMING
    if name == "cosine" or name == "halfcosine":
        return WIN_COSINE
    if name == "kaiser" or name == "ksr":
        return WIN_KAISER
    if name == "gaussian" or name == "gauss" or name == "gss":
        return WIN_GAUSSIAN
    if (name == "general_gaussian" or name == "general gaussian" or name == "general gauss"
            or name == "general_gauss" or name == "ggs"):
        return WIN_GENERAL_GAUSSIAN
    if name == "tukey" or name == "tuk":
        return WIN_TUKEY
    if name == "exponential" or name == "poisson":
        return WIN_EXPONENTIAL
    if name == "lanczos" or name == "sinc":
        return WIN_LANCZOS
    if name == "general_hamming":
        return WIN_GENERAL_HAMMING
    if (name == "taylor" or name == "taylorwin" or name == "dpss" or name == "chebwin" or name == "cheb"
            or name == "general_cosine" or name == "kaiser_bessel_derived" or name == "kbd"):
        return WIN_NOT_BUILT
    return -1


def window_params_required(code: Int) -> Int:
    """How many parameters a window needs (scipy's `_needs_param` windows need them passed in a tuple)."""
    if code == WIN_KAISER or code == WIN_GAUSSIAN or code == WIN_GENERAL_HAMMING:
        return 1
    if code == WIN_GENERAL_GAUSSIAN:
        return 2
    return 0


def window_params_allowed(code: Int) -> Int:
    """The most parameters a window takes (tukey: alpha; exponential: center, tau)."""
    if code == WIN_TUKEY:
        return 1
    if code == WIN_EXPONENTIAL:
        return 2
    return window_params_required(code)


@fieldwise_init
struct WinSpec(ImplicitlyCopyable, Movable):
    """A window by code with up to two float64 parameters (`count` given; the rest take scipy's defaults)."""

    var code: Int
    var p0: Float64
    var p1: Float64
    var count: Int
    #: exponential's `center` given as None (its default) while `tau` is given
    var center_none: Bool


def _cos_sum(n: Int, m: Int, coeffs: List[Float64]) -> Float64:
    """scipy's general_cosine at point n of m: sum_k a_k cos(k (-pi + 2 pi n / (m - 1))) =
    sum_k (-1)^k a_k cos(2 pi k n / (m - 1)), the angle by the FFT family's twiddle rule; k ascending."""
    var d = m - 1
    var w = coeffs[0]
    for k in range(1, len(coeffs)):  # driver-loop: over the cosine sum's terms (at most five)
        var c = fft_cos_sin64((k * n) % d, d)[0]
        var term = m64(coeffs[k], c)
        if k % 2 == 1:
            w = w - term
        else:
            w = w + term
    return w


def _cos_coeffs(spec: WinSpec) -> List[Float64]:
    """The cosine-sum windows' coefficients (scipy.signal.windows: hann, hamming, general_hamming, blackman,
    nuttall, blackmanharris, flattop)."""
    var c = List[Float64]()
    var code = spec.code
    if code == WIN_HANN:
        c.append(Float64(0.5))
        c.append(Float64(0.5))
    elif code == WIN_HAMMING:
        c.append(Float64(0.54))
        c.append(Float64(0.46))
    elif code == WIN_GENERAL_HAMMING:
        c.append(spec.p0)
        c.append(Float64(1) - spec.p0)
    elif code == WIN_BLACKMAN:
        c.append(Float64(0.42))
        c.append(Float64(0.50))
        c.append(Float64(0.08))
    elif code == WIN_NUTTALL:
        c.append(Float64(0.3635819))
        c.append(Float64(0.4891775))
        c.append(Float64(0.1365995))
        c.append(Float64(0.0106411))
    elif code == WIN_BLACKMANHARRIS:
        c.append(Float64(0.35875))
        c.append(Float64(0.48829))
        c.append(Float64(0.14128))
        c.append(Float64(0.01168))
    else:  # flattop
        c.append(Float64(0.21557895))
        c.append(Float64(0.41663158))
        c.append(Float64(0.277263158))
        c.append(Float64(0.083578947))
        c.append(Float64(0.006947368))
    return c^


def _point(spec: WinSpec, n: Int, m: Int) raises -> Float64:
    """Point n of the SYMMETRIC window of m >= 2 points."""
    var code = spec.code
    var mf = Float64(m)
    var d = Float64(m - 1)
    if code == WIN_BOXCAR:
        return Float64(1)
    if (code == WIN_HANN or code == WIN_HAMMING or code == WIN_GENERAL_HAMMING or code == WIN_BLACKMAN
            or code == WIN_NUTTALL or code == WIN_BLACKMANHARRIS or code == WIN_FLATTOP):
        return _cos_sum(n, m, _cos_coeffs(spec))
    if code == WIN_TRIANG:
        var j = n if n < (m + 1) // 2 else m - 1 - n
        var k = Float64(j + 1)
        if m % 2 == 0:
            return (Float64(2) * k - Float64(1)) / mf
        return Float64(2) * k / (mf + Float64(1))
    if code == WIN_BARTLETT:
        var r = Float64(2) * Float64(n) / d
        if Float64(n) <= d * Float64(0.5):
            return r
        return Float64(2) - r
    if code == WIN_PARZEN:
        var a = abs(Float64(n) - d * Float64(0.5))
        var x = a / (mf * Float64(0.5))
        if a <= d * Float64(0.25):
            var x2 = m64(x, x)
            return (Float64(1) - m64(Float64(6), x2)) + m64(Float64(6), m64(x2, x))
        var u = Float64(1) - x
        return m64(Float64(2), m64(m64(u, u), u))
    if code == WIN_BOHMAN:
        if n == 0 or n == m - 1:
            return Float64(0)
        var t = abs(2 * n - (m - 1))
        var fac = Float64(t) / d
        var cs = fft_cos_sin64(t, 2 * (m - 1))
        return m64(Float64(1) - fac, cs[0]) + m64(Float64(1) / PI64, cs[1])
    if code == WIN_BARTHANN:
        var t = abs(2 * n - (m - 1))
        var fac = Float64(t) / (Float64(2) * d)
        var c = fft_cos_sin64(t, 2 * (m - 1))[0]
        return (Float64(0.62) - m64(Float64(0.48), fac)) + m64(Float64(0.38), c)
    if code == WIN_COSINE:
        return fft_cos_sin64(2 * n + 1, 4 * m)[1]
    if code == WIN_LANCZOS:
        var t = abs(2 * n - (m - 1))
        if t == 0:
            return Float64(1)
        var s = fft_cos_sin64(t, 2 * (m - 1))[1]
        return s / m64(PI64, Float64(t) / d)
    if code == WIN_KAISER:
        var alpha = d * Float64(0.5)
        var r = (Float64(n) - alpha) / alpha
        var arg = Float64(1) - m64(r, r)
        if arg < Float64(0):
            arg = Float64(0)
        return bessel_i0_64(m64(spec.p0, sqrt64(arg))) / bessel_i0_64(spec.p0)
    if code == WIN_GAUSSIAN:
        var c = Float64(n) - d * Float64(0.5)
        return exp64(-(m64(c, c) / m64(Float64(2), m64(spec.p0, spec.p0))))
    if code == WIN_GENERAL_GAUSSIAN:
        var c = abs((Float64(n) - d * Float64(0.5)) / spec.p1)
        return exp64(m64(Float64(-0.5), pow64(c, m64(Float64(2), spec.p0))))
    if code == WIN_EXPONENTIAL:
        var center = d * Float64(0.5)
        var tau = Float64(1)
        if spec.count >= 1 and not spec.center_none:
            center = spec.p0
        if spec.count >= 2:
            tau = spec.p1
        return exp64(-(abs(Float64(n) - center) / tau))
    if code == WIN_TUKEY:
        var alpha = spec.p0 if spec.count >= 1 else Float64(0.5)
        var width = Int(floor(m64(alpha, d) * Float64(0.5)))
        if n <= width:
            var x = Float64(-1) + Float64(2) * Float64(n) / alpha / d
            return m64(Float64(0.5), Float64(1) + cospi64(x))
        if n >= m - width - 1:
            var x = (Float64(-2) / alpha + Float64(1)) + Float64(2) * Float64(n) / alpha / d
            return m64(Float64(0.5), Float64(1) + cospi64(x))
        return Float64(1)
    raise Error("ValueError: mojolearn.signal: unknown window")


def window_values(spec: WinSpec, length: Int, sym: Bool) raises -> List[Float64]:
    """scipy.signal.windows.<name>(length, *params, sym=sym): float64 words, one task (a window is a small table)."""
    if length < 0:
        raise Error("ValueError: Window length M must be a non-negative integer")
    var out = List[Float64]()
    if length <= 1:
        for _ in range(length):  # driver-loop: at most one point
            out.append(Float64(1))
        return out^
    var code = spec.code
    var p0 = spec.p0
    if code == WIN_TUKEY:
        var alpha = p0 if spec.count >= 1 else Float64(0.5)
        if alpha <= Float64(0):
            for _ in range(length):  # driver-loop: over the window's points
                out.append(Float64(1))
            return out^
        if alpha >= Float64(1):
            return window_values(WinSpec(WIN_HANN, Float64(0), Float64(0), 0, False), length, sym)
    if code == WIN_EXPONENTIAL and sym and spec.count >= 1 and not spec.center_none:
        raise Error("ValueError: If sym==True, center must be None.")
    var m = length if sym else length + 1
    for n in range(length):  # driver-loop: over the window's points (the extended window's last point is dropped)
        out.append(_point(spec, n, m))
    return out^
