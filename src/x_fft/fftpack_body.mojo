# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT scipy.fftpack HAS THAT scipy.fft HAS NOT: FFTPACK's order of a real transform, and the operators on periodic sequences that
multiply a spectrum (derivatives, Hilbert and Tilbert transforms, shifts). One body for the host column (x_fft/host/fftpack_host.mojo)
and the kernels (x_fft/device/fftpack_device.mojo) around the family's own passes (`fft_host_pass`, `fft_device_pass`): no second
transform stands here.

THE ORDER. rfft of n real values is n real values: Re X_0, Re X_1, Im X_1, Re X_2, Im X_2, .., and Re X_{n/2} last for an even n.
irfft reads that order and divides by n. rfftfreq is the frequency of each place: 0, 1, 1, 2, 2, .. over d n.

THE OPERATORS. x is one period, 2 pi long or `period`; X its transform, m a frequency, s = 2 pi / period. The answer's transform is
X_m times
  diff      (i m s)^order          m = 0: 0
  tilbert   i coth(m s h)          m = 0: 0
  itilbert  -i tanh(m s h)         m = 0: 0
  hilbert   i sign(m)              m = 0: 0;  ihilbert its negative
  cs_diff   -i cosh(m s a) / sinh(m s b)    m = 0: 0
  sc_diff   i sinh(m s a) / cosh(m s b)     m = 0: 0
  ss_diff   sinh(m s a) / sinh(m s b)       m = 0: a / b
  cc_diff   cosh(m s a) / cosh(m s b)       m = 0: 1
  shift     exp(i m s a)                    the value at u + a
An even n has the frequency n / 2, which is its own negative: an operator that is odd in m has the value 0 there (what a real sequence
leaves of i sign(m)), shift its real part cos((n / 2) s a), which moves by whole samples exactly. The quotients of hyperbolic
functions are exp(|p| - |q|) times two numbers between 0 and 2, so none overflows that is itself a number.

fftpack.convolve's convolve and convolve_z are the same step with the caller's own weights in FFTPACK's order (`convolve_point`), and
no division by n: the weights hold it.

The parts of a complex x are transformed apart: every operator turns real sequences into real ones.

ARITHMETIC: the factors are float64 words (core/d64_words.mojo), one table for every line; each number of a spectrum is multiplied in
them and rounded once to float32. The passes are float32. Nothing here allocates, launches or keeps state."""
from core.d64_words import (
    D64, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dcanon, ddiv, dexp, dfrom_f32, dfrom_int, dlt, dmul, dneg, dsub, dto_f32,
)
from core.special_d64 import sd_expm1
from core.special_elem_d64 import sx_sincos
from signal.design_words import CW
from x_fft.fft_body import FftPtr
from x_fft.fft_plan import FFT_MAX_N, FFT_MAX_WORDS

#: the operations of the table mojolearn.fftpack.v1 (x_fft/fftpack_entry.mojo)
comptime PACK_RFFT = 0
comptime PACK_IRFFT = 1
comptime PACK_FREQ = 2
comptime PACK_DIFF = 3
comptime PACK_TILBERT = 4
comptime PACK_ITILBERT = 5
comptime PACK_HILBERT = 6
comptime PACK_IHILBERT = 7
comptime PACK_CS = 8
comptime PACK_SC = 9
comptime PACK_SS = 10
comptime PACK_CC = 11
comptime PACK_SHIFT = 12
comptime PACK_CONVOLVE = 13
comptime PACK_CONVOLVE_Z = 14
comptime PACK_OPERATIONS_END = 15


struct PackProgram(Movable):
    """One call, made once by x_fft/fftpack_entry.mojo: `outer` blocks of src_len x `inner` float32 values, the lines along the middle
    axis, n long after it."""
    var operation: Int
    var in_addr: Int  #: x; for rfftfreq the device address of d, or 0 where `a` holds d n
    var out_addr: Int
    var resident: Bool  #: both are device memory (an array lent where it lies, answered there)
    var outer: Int
    var inner: Int
    var src_len: Int
    var n: Int
    var order: Int
    var a: D64  #: s h, s a or s (diff); d n of rfftfreq
    var b: D64  #: s b
    #: the caller's weights (`convolve_point`): where each stands, 0 for none, and whether that is device memory
    var plain: Int
    var plain_resident: Bool
    var turned: Int
    var turned_resident: Bool

    def __init__(out self, operation: Int, outer: Int, src_len: Int, inner: Int, n: Int) raises:
        self.operation = operation
        self.in_addr = 0
        self.out_addr = 0
        self.resident = False
        self.outer = outer
        self.inner = inner
        self.src_len = src_len
        self.n = n
        self.order = 0
        self.a = D64_ZERO
        self.b = D64_ZERO
        self.plain = 0
        self.plain_resident = False
        self.turned = 0
        self.turned_resident = False
        if n > FFT_MAX_N or 4 * outer * inner * max(n, src_len) > FFT_MAX_WORDS:
            raise Error("ValueError: mojolearn.fftpack: the transform needs more than 2**31 - 1 words of work storage")

    def half(self) -> Int:
        """The frequencies from 0 on."""
        return self.n // 2 + 1

    def given(self) -> Int:
        return self.outer * self.src_len * self.inner

    def spectrum(self) -> Int:
        """The complex numbers of the half spectra."""
        return self.outer * self.half() * self.inner

    def answer(self) -> Int:
        return self.outer * self.n * self.inner

    def forms(self) -> Int:
        """`convolve_point`'s: 1 for weights as they are, 2 for weights that exchange the parts."""
        return (1 if self.plain != 0 else 0) + (2 if self.turned != 0 else 0)

    def scale(self) -> Float32:
        """What the transform back multiplies by: 1 / n, but 1 where the caller's weights hold it."""
        return Float32(1) if self.operation >= PACK_CONVOLVE else Float32(Float64(1) / Float64(self.n))


# ---------------------------------------------------------------- FFTPACK's order


@always_inline
def pack_point(src: FftPtr, dst: FftPtr, e: Int, n: Int, inner: Int):
    """Element e of rfft's answer, from the half spectra."""
    var r = e // inner
    var q = e - r * inner
    var o = r // n
    var k = r - o * n
    var at = (o * (n // 2 + 1) + (k + 1) // 2) * inner + q
    dst.unsafe_store(e, src.unsafe_load(2 * at + (1 if k > 0 and k % 2 == 0 else 0)))


@always_inline
def unpack_point(src: FftPtr, dst: FftPtr, e: Int, src_len: Int, n: Int, inner: Int):
    """Element e, a complex number, of the half spectra irfft transforms back; a place past the line's end is 0."""
    var half = n // 2 + 1
    var r = e // inner
    var q = e - r * inner
    var o = r // half
    var m = r - o * half
    var re = 0 if m == 0 else 2 * m - 1
    var im = 2 * m
    var base = o * src_len
    var x = src.unsafe_load((base + re) * inner + q) if re < src_len else Float32(0)
    var y = src.unsafe_load((base + im) * inner + q) if m > 0 and im < min(n, src_len) else Float32(0)
    dst.unsafe_store(2 * e, x)
    dst.unsafe_store(2 * e + 1, y)


@always_inline
def pack_frequency(dst: FftPtr, k: Int, length: D64):
    """Place k of rfftfreq: `length` is d n."""
    dst.unsafe_store(k, dto_f32(dcanon(ddiv(dfrom_int((k + 1) // 2), length))))


@always_inline
def convolve_point(spectrum: FftPtr, dst: FftPtr, plain: FftPtr, turned: FftPtr, forms: Int, e: Int, n: Int):
    """Element e of the half spectra times the caller's weights, n numbers in FFTPACK's order: `plain` multiplies the part of its own
    place; `turned` the other part of the frequency, the product going to its partner's place (i times a real factor k is the
    weights k, -k); at the frequencies 0 and n / 2, which have one part, both multiply it."""
    var m = e % (n // 2 + 1)
    var place = 0 if m == 0 else 2 * m - 1
    var single = m == 0 or 2 * m == n
    var re = dfrom_f32(spectrum.unsafe_load(2 * e))
    var im = dfrom_f32(spectrum.unsafe_load(2 * e + 1))
    var x = D64_ZERO
    var y = D64_ZERO
    if (forms & 1) != 0:
        x = dmul(re, dfrom_f32(plain.unsafe_load(place)))
        if not single:
            y = dmul(im, dfrom_f32(plain.unsafe_load(2 * m)))
    if (forms & 2) != 0:
        if single:
            x = dadd(x, dmul(re, dfrom_f32(turned.unsafe_load(place))))
        else:
            x = dadd(x, dmul(im, dfrom_f32(turned.unsafe_load(2 * m))))
            y = dadd(y, dmul(re, dfrom_f32(turned.unsafe_load(place))))
    dst.unsafe_store(2 * e, dto_f32(dcanon(x)))
    dst.unsafe_store(2 * e + 1, dto_f32(dcanon(y)))


# ---------------------------------------------------------------- the operators


@always_inline
def _power(x: D64, count: Int) -> D64:
    """x^count, count >= 0, by squaring."""
    var r = D64_ONE
    var p = x
    var k = count
    while k > 0:  # at most 63 squarings
        if k % 2 == 1:
            r = dmul(r, p)
        k //= 2
        if k > 0:
            p = dmul(p, p)
    return r


@always_inline
def _ratio[TOP_SINE: Bool, LOW_SINE: Bool](p: D64, q: D64) -> D64:
    """sinh(p) or cosh(p) over sinh(q) or cosh(q) (module note)."""
    var x = dabs(p)
    var y = dabs(q)
    var top: D64
    comptime if TOP_SINE:
        top = dneg(sd_expm1(dneg(dmul(D64_TWO, x))))
    else:
        top = dadd(D64_ONE, dexp(dneg(dmul(D64_TWO, x))))
    var low: D64
    comptime if LOW_SINE:
        low = dneg(sd_expm1(dneg(dmul(D64_TWO, y))))
    else:
        low = dadd(D64_ONE, dexp(dneg(dmul(D64_TWO, y))))
    var r = dmul(dexp(dsub(x, y)), ddiv(top, low))
    var turned = (TOP_SINE and dlt(p, D64_ZERO)) != (LOW_SINE and dlt(q, D64_ZERO))
    return dneg(r) if turned else r


@always_inline
def pack_factor[OP: Int](m: Int, n: Int, order: Int, a: D64, b: D64) -> CW:
    """The factor of frequency m, 0 <= m <= n / 2 (module note)."""
    var middle = 2 * m == n
    comptime if OP == PACK_DIFF:
        if m == 0 or (middle and order % 2 != 0):
            return CW(D64_ZERO, D64_ZERO)
        var size = _power(dmul(a, dfrom_int(m)), abs(order))
        if order < 0:
            size = ddiv(D64_ONE, size)
        var turn = order % 4
        if turn < 0:
            turn += 4
        if turn == 0:
            return CW(size, D64_ZERO)
        if turn == 1:
            return CW(D64_ZERO, size)
        if turn == 2:
            return CW(dneg(size), D64_ZERO)
        return CW(D64_ZERO, dneg(size))
    elif OP == PACK_SHIFT:
        if m == 0:
            return CW(D64_ONE, D64_ZERO)
        var sc = sx_sincos(dmul(a, dfrom_int(m)))
        return CW(sc[1], D64_ZERO if middle else sc[0])
    elif OP == PACK_SS:
        if m == 0:
            return CW(ddiv(a, b), D64_ZERO)
        return CW(_ratio[True, True](dmul(a, dfrom_int(m)), dmul(b, dfrom_int(m))), D64_ZERO)
    elif OP == PACK_CC:
        return CW(_ratio[False, False](dmul(a, dfrom_int(m)), dmul(b, dfrom_int(m))), D64_ZERO)
    else:
        if m == 0 or middle:
            return CW(D64_ZERO, D64_ZERO)
        var im = D64_ONE
        comptime if OP == PACK_TILBERT:
            var p = dmul(a, dfrom_int(m))
            im = _ratio[False, True](p, p)
        elif OP == PACK_ITILBERT:
            var p = dmul(a, dfrom_int(m))
            im = dneg(_ratio[True, False](p, p))
        elif OP == PACK_IHILBERT:
            im = dneg(D64_ONE)
        elif OP == PACK_CS:
            im = dneg(_ratio[False, True](dmul(a, dfrom_int(m)), dmul(b, dfrom_int(m))))
        elif OP == PACK_SC:
            im = _ratio[True, False](dmul(a, dfrom_int(m)), dmul(b, dfrom_int(m)))
        return CW(D64_ZERO, im)
