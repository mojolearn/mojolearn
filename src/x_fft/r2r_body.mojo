# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE COSINE, SINE AND HANKEL TRANSFORMS AROUND ONE FFT PASS (lane w752, 2026-12-23): the arithmetic before and after
the pass, written once for the host column (x_fft/host/r2r_host.mojo) and the kernels (x_fft/device/r2r_device.mojo).
The pass itself is the family's own (`fft_host_pass`, `fft_device_pass`: the radix stages, Bluestein, the half-size real
form), so there is no second transform here.

A line has N values x_0 .. x_{N-1} (SciPy's unscaled definitions; w = exp(-i pi / (2 N))):
  DCT-I    y_k = x_0 + (-1)^k x_{N-1} + 2 sum x_n cos(pi k n / (N - 1))     rfft of the even extension, 2 (N - 1) long
  DST-I    y_k = 2 sum x_n sin(pi (k + 1) (n + 1) / (N + 1))                rfft of the odd extension, 2 (N + 1) long
  DCT-II   y_k = 2 sum x_n cos(pi k (2 n + 1) / (2 N))                      Makhoul 1980: v = x's even places, then its
             odd places backwards; V = rfft(v); y_k = 2 Re(w^k V_k)
  DCT-III  y_k = x_0 + 2 sum_{n > 0} x_n cos(pi (2 k + 1) n / (2 N))        the same steps backwards: V_k = conj(w^k)
             (x_k - i x_{N - k}), x_N = 0; v = the unscaled inverse real transform; y_{2 t} = v_t, y_{2 t + 1} = v_{N-1-t}
  DCT-IV   y_k = 2 sum x_n cos(pi (2 k + 1) (2 n + 1) / (4 N))              z_n = x_n w^n; Z = the first N terms of its
             transform of length 2 N; y_k = 2 Re(exp(-i pi (2 k + 1) / (4 N)) Z_k)
  DST-II   the DCT-II of (-1)^n x_n, read backwards;  DST-III, DST-IV  (-1)^k times the DCT of x read backwards.
The half turns are exact signs, so the sines lose nothing against the cosines.

ARITHMETIC. The words before and after the pass are float64 words (core/d64_words.mojo; the angles are
signal/design_words.mojo `dcos_sin`, the FFT family's twiddle rule over words), each published value rounded once to
float32: the scale (`norm`), the factor 2 and the orthogonal ends enter before that one rounding. The pass is float32.

ERROR BOUND (stated, not a measurement; e = 2^-23, sizes root mean square over a line). The pass of length L is within
(4 S + 1) e / 2 of its own size after S stages (x_fft/fft_plan.mojo), S <= log2 L, so within (2 log2 L + 1/2) e; of a
length with a prime factor above 5, three passes of a power of two below 4 L and two products, within (3 log2 L + 10) e.
The steps around it are exact but for one rounding before and one after, e / 2 each. An answer is read from part of a
pass (half a spectrum, or the first N of 2 N terms), whose size is at least half of what the pass's error is measured
against: twice the sum, (4 log2 L + 6) e and (6 log2 L + 24) e. The Hankel transform without a bias is two passes around
factors of size 1: (8 log2 N + 12) e, or (12 log2 N + 48) e.

THE HANKEL TRANSFORM (scipy.fft.fht: Hamilton's FFTLog): the input times exp(+-bias (j - j_c) dln), rfft, times
u_m = exp(loggamma(xp + i y_m) - loggamma(xm - i y_m) ...) (`hankel_coefficient`), the inverse transform, read backwards
and biased. log Gamma of a complex argument with a positive imaginary part is Stirling's series past Re z = 16, reached by
the recurrence, whose principal logarithms add up to the analytic branch SciPy's loggamma answers.

Nothing here allocates, launches or keeps state."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dexp, dfrom_f32, dfrom_int, dgt,
    disnan, dlog, dlt, dmul, dneg, dsub, dto_f32,
)
from core.d64_math import D64_PI
from core.special_elem_d64 import sx_sincos
from signal.design_words import CW, DW, cw_add, cw_div, cw_mul, cw_sub, dcos_sin
from x_fft.fft_body import FftPtr

#: the largest finite float64 word
comptime _LARGEST = UInt64(0x7FEFFFFFFFFFFFFF)
comptime R2R_SQRT2 = bitcast[DType.uint64](Float64(1.4142135623730951))
comptime R2R_SQRT_HALF = bitcast[DType.uint64](Float64(0.7071067811865476))


# ---------------------------------------------------------------- the lengths of the pass


@always_inline
def r2r_pass_length(kind: Int, sine: Bool, n: Int) -> Int:
    """The length of the pass that serves a line of n values."""
    if kind == 1:
        return 2 * (n + 1) if sine else 2 * (n - 1)
    if kind == 4:
        return 2 * n
    return n


@always_inline
def r2r_pass_source(kind: Int, sine: Bool, n: Int) -> Int:
    """The elements of a line the pass reads (`r2r_before`'s): real words of types 1 and 2, complex ones of 3 and 4."""
    if kind == 1:
        return r2r_pass_length(kind, sine, n)
    if kind == 3:
        return n // 2 + 1
    return n


@always_inline
def r2r_pass_keep(kind: Int, sine: Bool, n: Int) -> Int:
    """The elements of a line the pass answers: complex words of types 1, 2 and 4, real ones of 3."""
    if kind == 1:
        return r2r_pass_length(kind, sine, n) // 2 + 1
    if kind == 2:
        return n // 2 + 1
    return n


# ---------------------------------------------------------------- before the pass


@always_inline
def _value(src: FftPtr, o: Int, j: Int, q: Int, src_len: Int, inner: Int) -> D64:
    """Element j of line (o, q) of an array whose axis is src_len long; zero past it (`n` beyond the axis)."""
    if j >= src_len:
        return D64_ZERO
    return dfrom_f32(src.unsafe_load((o * src_len + j) * inner + q))


@always_inline
def _ended(v: D64, j: Int, last: Int, first_end: Bool, last_end: Bool) -> D64:
    """The orthogonal form's end of a line: times sqrt 2."""
    if (first_end and j == 0) or (last_end and j == last):
        return dmul(v, R2R_SQRT2)
    return v


@always_inline
def r2r_before[KIND: Int, SINE: Bool](src: FftPtr, dst: FftPtr, o: Int, t: Int, q: Int, src_len: Int, n: Int, inner: Int,
                                      ortho: Bool):
    """Element t (below `r2r_pass_source`) of line (o, q) of the pass's input."""
    var length = r2r_pass_source(KIND, SINE, n)
    var at = (o * length + t) * inner + q
    comptime if KIND == 1:
        comptime if SINE:
            var j = t - 1
            var turned = False
            if t > n:
                j = length - t - 1
                turned = True
            if j < 0 or j >= n:
                dst.unsafe_store(at, Float32(0))
                return
            var v = _value(src, o, j, q, src_len, inner)
            dst.unsafe_store(at, dto_f32(dneg(v) if turned else v))
        else:
            var j = t if t < n else length - t
            var v = _ended(_value(src, o, j, q, src_len, inner), j, n - 1, ortho, ortho)
            dst.unsafe_store(at, dto_f32(v))
    elif KIND == 2:
        var j = 2 * t if 2 * t < n else 2 * n - 1 - 2 * t
        var v = _value(src, o, j, q, src_len, inner)
        comptime if SINE:
            if j % 2 == 1:
                v = dneg(v)
        dst.unsafe_store(at, dto_f32(v))
    elif KIND == 3:
        var j = n - 1 - t if SINE else t
        var a = _ended(_value(src, o, j, q, src_len, inner), t, n, ortho, False)
        var b = D64_ZERO
        if t > 0:
            var p = t - 1 if SINE else n - t
            b = _value(src, o, p, q, src_len, inner)
        var cs = dcos_sin(t, 4 * n)
        dst.unsafe_store(2 * at, dto_f32(dadd(dmul(cs.re, a), dmul(cs.im, b))))
        dst.unsafe_store(2 * at + 1, dto_f32(dsub(dmul(cs.im, a), dmul(cs.re, b))))
    else:
        var j = n - 1 - t if SINE else t
        var v = _value(src, o, j, q, src_len, inner)
        var cs = dcos_sin(t, 4 * n)
        dst.unsafe_store(2 * at, dto_f32(dmul(v, cs.re)))
        dst.unsafe_store(2 * at + 1, dto_f32(dneg(dmul(v, cs.im))))


# ---------------------------------------------------------------- after the pass


@always_inline
def r2r_after[KIND: Int, SINE: Bool](src: FftPtr, dst: FftPtr, o: Int, k: Int, q: Int, n: Int, inner: Int, scale: D64,
                                     ortho: Bool):
    """Element k of line (o, q) of the answer, from the pass's output."""
    var keep = r2r_pass_keep(KIND, SINE, n)
    var base = o * keep
    var v: D64
    comptime if KIND == 1:
        comptime if SINE:
            v = dneg(dfrom_f32(src.unsafe_load(2 * ((base + k + 1) * inner + q) + 1)))
        else:
            v = dfrom_f32(src.unsafe_load(2 * ((base + k) * inner + q)))
            if ortho and (k == 0 or k == n - 1):
                v = dmul(v, R2R_SQRT_HALF)
    elif KIND == 2:
        var j = n - 1 - k if SINE else k
        var h = j if j <= n // 2 else n - j
        var re = dfrom_f32(src.unsafe_load(2 * ((base + h) * inner + q)))
        var im = dfrom_f32(src.unsafe_load(2 * ((base + h) * inner + q) + 1))
        if h != j:
            im = dneg(im)
        var cs = dcos_sin(j, 4 * n)
        v = dmul(D64_TWO, dadd(dmul(cs.re, re), dmul(cs.im, im)))
        if ortho and j == 0:
            v = dmul(v, R2R_SQRT_HALF)
    elif KIND == 3:
        var t = k // 2 if k % 2 == 0 else n - 1 - k // 2
        v = dfrom_f32(src.unsafe_load((base + t) * inner + q))
        comptime if SINE:
            if k % 2 == 1:
                v = dneg(v)
    else:
        var re = dfrom_f32(src.unsafe_load(2 * ((base + k) * inner + q)))
        var im = dfrom_f32(src.unsafe_load(2 * ((base + k) * inner + q) + 1))
        var cs = dcos_sin(2 * k + 1, 8 * n)
        v = dmul(D64_TWO, dadd(dmul(cs.re, re), dmul(cs.im, im)))
        comptime if SINE:
            if k % 2 == 1:
                v = dneg(v)
    dst.unsafe_store((o * n + k) * inner + q, dto_f32(dcanon(dmul(v, scale))))


# ---------------------------------------------------------------- the Hankel transform

comptime _P0 = bitcast[DType.uint64](Float64(-8.750608600031904122785e-1))
comptime _P1 = bitcast[DType.uint64](Float64(-1.615753718733365076637e1))
comptime _P2 = bitcast[DType.uint64](Float64(-7.500855792314704667340e1))
comptime _P3 = bitcast[DType.uint64](Float64(-1.228866684490136173410e2))
comptime _P4 = bitcast[DType.uint64](Float64(-6.485021904942025371773e1))
comptime _Q0 = bitcast[DType.uint64](Float64(2.485846490142306297962e1))
comptime _Q1 = bitcast[DType.uint64](Float64(1.650270098316988542046e2))
comptime _Q2 = bitcast[DType.uint64](Float64(4.328810604912902668951e2))
comptime _Q3 = bitcast[DType.uint64](Float64(4.853903996359136964868e2))
comptime _Q4 = bitcast[DType.uint64](Float64(1.945506571482613964425e2))
comptime _TAN_3PI8 = bitcast[DType.uint64](Float64(2.41421356237309504880))
comptime _ATAN_MID = bitcast[DType.uint64](Float64(0.66))
comptime _PI_2 = bitcast[DType.uint64](Float64(1.5707963267948966))
comptime _PI_4 = bitcast[DType.uint64](Float64(0.7853981633974483))
comptime _PI_2_LOW = bitcast[DType.uint64](Float64(6.123233995736766e-17))
comptime _PI_4_LOW = bitcast[DType.uint64](Float64(3.061616997868383e-17))


def datan_pos(x: D64) -> D64:
    """atan x, x >= 0 (infinity included): the rational approximation of the Cephes library on [0, 0.66], the other
    arguments brought there by pi / 2 - atan(1 / x) and pi / 4 + atan((x - 1) / (x + 1)); below 2e-16 relative."""
    var base = D64_ZERO
    var low = D64_ZERO
    var u = x
    if dgt(x, _TAN_3PI8):
        base = _PI_2
        low = _PI_2_LOW
        u = dneg(ddiv(D64_ONE, x))
    elif dgt(x, _ATAN_MID):
        base = _PI_4
        low = _PI_4_LOW
        u = ddiv(dsub(x, D64_ONE), dadd(x, D64_ONE))
    var z = dmul(u, u)
    var p = dadd(dmul(_P0, z), _P1)
    p = dadd(dmul(p, z), _P2)
    p = dadd(dmul(p, z), _P3)
    p = dadd(dmul(p, z), _P4)
    var d = dadd(z, _Q0)
    d = dadd(dmul(d, z), _Q1)
    d = dadd(dmul(d, z), _Q2)
    d = dadd(dmul(d, z), _Q3)
    d = dadd(dmul(d, z), _Q4)
    var r = dadd(dmul(u, ddiv(dmul(z, p), d)), u)
    return dadd(base, dadd(r, low))


def datan2_words(y: D64, x: D64) -> D64:
    """The angle of (x, y) in [-pi, pi], as C's atan2 (the sign of a zero y is kept)."""
    if disnan(x) or disnan(y):
        return D64_NAN
    var below = (y >> UInt64(63)) != UInt64(0)
    var left = (x >> UInt64(63)) != UInt64(0)
    var ay = dabs(y)
    var ax = dabs(x)
    var angle: D64
    if deq(ay, D64_ZERO):
        angle = D64_ZERO
    elif deq(ax, D64_ZERO):
        angle = _PI_2
    elif deq(ax, ay):
        angle = _PI_4  # (two infinities included)
    else:
        angle = datan_pos(ddiv(ay, ax))
    if left:
        angle = dsub(D64_PI, angle)
    return dneg(angle) if below else angle


@always_inline
def clog_words(z: CW) -> CW:
    """The principal logarithm: log |z| by the larger part, so that no square leaves the range."""
    var a = dabs(z.re)
    var b = dabs(z.im)
    var top = a if dgt(a, b) else b
    var small = b if dgt(a, b) else a
    var r = ddiv(small, top)
    var size = dadd(dlog(top), dmul(D64_HALF, dlog(dadd(D64_ONE, dmul(r, r)))))
    return CW(size, datan2_words(z.im, z.re))


comptime _SIXTEEN = bitcast[DType.uint64](Float64(16.0))
comptime _HALF_LOG_2PI = bitcast[DType.uint64](Float64(0.9189385332046727))
comptime _B1 = bitcast[DType.uint64](Float64(1.0 / 12.0))
comptime _B2 = bitcast[DType.uint64](Float64(-1.0 / 360.0))
comptime _B3 = bitcast[DType.uint64](Float64(1.0 / 1260.0))
comptime _B4 = bitcast[DType.uint64](Float64(-1.0 / 1680.0))
comptime _B5 = bitcast[DType.uint64](Float64(1.0 / 1188.0))
comptime _B6 = bitcast[DType.uint64](Float64(-691.0 / 360360.0))
comptime _B7 = bitcast[DType.uint64](Float64(1.0 / 156.0))


def cloggamma_words(z_in: CW) -> CW:
    """log Gamma(z), Im z > 0 or Re z > 0, Re z above -1000 (`hankel_admit`): the analytic branch that is real on the
    positive axis."""
    var z = z_in
    var shift = CW(D64_ZERO, D64_ZERO)
    while dlt(z.re, _SIXTEEN):  # at most 1016 steps of the recurrence
        shift = cw_add(shift, clog_words(z))
        z = CW(dadd(z.re, D64_ONE), z.im)
    var one = CW(D64_ONE, D64_ZERO)
    var r = cw_div(one, z)
    var r2 = cw_mul(r, r)
    var s = CW(_B7, D64_ZERO)
    s = cw_add(cw_mul(s, r2), CW(_B6, D64_ZERO))
    s = cw_add(cw_mul(s, r2), CW(_B5, D64_ZERO))
    s = cw_add(cw_mul(s, r2), CW(_B4, D64_ZERO))
    s = cw_add(cw_mul(s, r2), CW(_B3, D64_ZERO))
    s = cw_add(cw_mul(s, r2), CW(_B2, D64_ZERO))
    s = cw_add(cw_mul(s, r2), CW(_B1, D64_ZERO))
    s = cw_mul(s, r)
    var main = cw_sub(cw_mul(CW(dsub(z.re, D64_HALF), z.im), clog_words(z)), z)
    main = CW(dadd(main.re, _HALF_LOG_2PI), main.im)
    return cw_sub(cw_add(main, s), shift)


@always_inline
def hankel_bias(j: Int, n: Int, rate: D64, shift: D64) -> D64:
    """exp(rate (j - (n - 1) / 2) + shift)."""
    var from_middle = dmul(D64_HALF, dfrom_int(2 * j - (n - 1)))
    return dexp(dadd(dmul(rate, from_middle), shift))


@always_inline
def hankel_start(src: FftPtr, dst: FftPtr, e: Int, n: Int, weights: DW):
    """Element e of the lines, biased by its place's weight (`hankel_bias`, one table for every line)."""
    dst.unsafe_store(e, dto_f32(dmul(dfrom_f32(src.unsafe_load(e)), weights.unsafe_load(e % n))))


@always_inline
def hankel_finish(back: FftPtr, dst: FftPtr, e: Int, n: Int, biased: Bool, weights: DW):
    """Element e of the answer: the inverse transform's line read backwards, biased."""
    var j = e % n
    var v = dfrom_f32(back.unsafe_load(e - j + n - 1 - j))
    if biased:
        v = dmul(v, weights.unsafe_load(j))
    dst.unsafe_store(e, dto_f32(dcanon(v)))


@always_inline
def hankel_coefficient(m: Int, n: Int, dln: D64, xp: D64, xm: D64, log_step: D64, log_scale: D64, first: D64) -> CW:
    """u_m of the transform (0 < m <= n / 2): exp(loggamma(xp + i y) - conj(loggamma(xm + i y)) + log_scale + i log_step y)
    at y = 2 pi m / (n dln) / 2; `first` is u_0 (a real number the entry decides); the last one of an even n is real."""
    if m == 0:
        return CW(first, D64_ZERO)
    var y = ddiv(dmul(D64_PI, dfrom_int(m)), dmul(dfrom_int(n), dln))
    # Gamma's values at conjugate arguments are conjugate: a negative y (dln < 0) is taken from the positive one
    var below = dlt(y, D64_ZERO)
    var height = dabs(y)
    var up = cloggamma_words(CW(xp, height))
    var down = cloggamma_words(CW(xm, height))
    var size = dexp(dadd(dsub(up.re, down.re), log_scale))
    var angle = dadd(dadd(up.im, down.im), dmul(log_step, height))
    var sc = sx_sincos(dneg(angle) if below else angle)
    var im = dmul(size, sc[0])
    if 2 * m == n:
        im = D64_ZERO
    return CW(dmul(size, sc[1]), im)


@always_inline
def hankel_multiply(spectrum: FftPtr, dst: FftPtr, at: Int, u: CW, inverse: Bool):
    """Element `at` of the spectrum times u, or divided by conj(u) (the inverse transform)."""
    var z = CW(dfrom_f32(spectrum.unsafe_load(2 * at)), dfrom_f32(spectrum.unsafe_load(2 * at + 1)))
    var r: CW
    if inverse:
        # u_0 may be infinite (a singular inverse): its quotient is zero
        if dgt(dabs(u.re), _LARGEST):
            r = CW(D64_ZERO, D64_ZERO)
        else:
            r = cw_div(z, CW(u.re, dneg(u.im)))
    else:
        r = cw_mul(z, u)
    dst.unsafe_store(2 * at, dto_f32(dcanon(r.re)))
    dst.unsafe_store(2 * at + 1, dto_f32(dcanon(r.im)))
