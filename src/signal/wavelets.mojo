# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The wavelet tables of `mojolearn.signal` (lane nf-signal, 2026-12-01; PyWavelets' names and conventions), made on
the host in float64 (signal/sig_math.mojo pinned arithmetic): the same words on every host. No coefficient is typed
in: every filter is DERIVED, here or (the coiflets) by tools/oracle/gen_wavelet_choices.py. pywt's four filters come
from two: rec_hi_k = (-1)^k dec_lo_k and dec_hi_k = (-1)^(k + 1) rec_lo_k; an orthogonal wavelet's dec_lo is its
rec_lo reversed. w = z^-1, y = (2 - w - 1/w) / 4, P_N(y) = sum_{k<N} C(N - 1 + k, k) y^k (Daubechies, "Ten lectures",
ch. 6 and 8).

DAUBECHIES (pywt "db1".."db38"; "haar" is db1; "sym2" and "sym3" are pywt's names for the same filters as db2 and
db3). For N vanishing moments the extremal-phase low-pass reconstruction filter is
    h(w) = c (1 + w)^N prod_r (1 - z_r w),
where y_r are the N - 1 roots of P_N and z_r is the root of z^2 - 2 (1 - 2 y_r) z + 1 = 0 inside the unit circle; c
makes sum h = sqrt 2. The roots are found by the Durand-Kerner iteration from the fixed starts (0.4 + 0.9 i)^j. A root
and its conjugate make one real factor of degree 2 (a ROOT GROUP), and each factor is multiplied in with as many
(1 + w) / 2 as its degree, so the partial products stay near 1 on the unit circle and a long filter keeps its digits.

SYMLETS ("sym4".."sym20"): the same groups, some with their zeros outside the circle (the factor's coefficients
reversed); which ones is signal/wavelet_choices.mojo `symlet_flips`.

COIFLETS ("coif1".."coif17"): signal/wavelet_choices.mojo `coiflet_rec_lo`, the solution of the coiflet equations.

BIORTHOGONAL ("biorR.D"; Cohen, Daubechies and Feauveau). rec_lo and dec_lo are symmetric and their product is
2 ((1 + w)/2)^(2 L) P_L(y) up to a power of w, 2 L = R + D. For R = 1, 2, 3 rec_lo is the spline ((1 + w)/2)^R and
dec_lo the rest. For 4.4, 5.5 and 6.8 (L = 4, 5, 7) the root groups of P_L, sorted by Re y from the largest, are
divided: the second one goes to rec_lo with the 4th, 6th and 6th power of (1 + w)/2, the others to dec_lo. The shorter
filter is padded with zeros: an even one stands in the middle, an odd one about tap f/2 (dec_lo) or f/2 - 1 (rec_lo).
"rbioR.D" exchanges the two, each reversed.

"dmey" is refused: its 62 taps are an approximation of Meyer's filter that no published formula gives.

CONTINUOUS WAVELETS (pywt.cwt, method 'conv', `precision`, PyWavelets' default 12): "morl" psi(x) = exp(-x^2 / 2)
cos(5 x) and "mexh" psi(x) = 2 / (sqrt(3) pi^(1/4)) (1 - x^2) exp(-x^2 / 2) on numpy.linspace(-8, 8, 2^precision);
the integrated wavelet cumsum(psi) step; per scale the taps int_psi[floor(k / (scale step))] reversed, with the step
of the float32 grid (pywt.cwt casts x to the data's dtype, float32 here); the central frequency from the argmax of
|DFT(psi)| (signal/dft64.mojo `wavelet_central`, over the family's one float64 transform), as
pywt.central_frequency. Lane oracle-3 (2026-12-05): was precision 10 (1024
points) always, 0.4 % off pywt.cwt's default on every coefficient; the DFT was the O(n^2) sum.
"""
from core.signal_lengths import dwt_max_level, wavelet_order  # moved there whole (lane w917a); imported back
from core.signal_lengths import wavelet_taps, WAVE_SYM, WAVE_COIF, WAVE_BIOR, WAVE_RBIO, WAVE_DMEY, bior_moments
from signal.sig_math import C64, m64, sqrt64, exp64, cospi64, pow64, PI64, c64_add, c64_sub, c64_mul, c64_div, c64_abs
from signal.sig_math import c64_sqrt, c64_abs2
from signal.wavelet_choices import symlet_flips, coiflet_rec_lo

comptime _DK_SWEEPS = 400
#: a sweep whose largest step is below 1e-12 is the last: the iteration squares its error, so what is left is rounding.
#: A decision on correctly rounded words, the same on every host
comptime _DK_STEP2 = 1e-24


def _poly_roots(coef: List[Float64]) -> List[C64]:
    """The roots of sum_k coef_k y^k (degree len - 1 >= 1) by Durand-Kerner."""
    var deg = len(coef) - 1
    var monic = List[Float64]()
    for k in range(deg + 1):  # driver-loop: over the coefficients
        monic.append(coef[k] / coef[deg])
    var roots = List[C64]()
    var seed = C64(Float64(0.4), Float64(0.9))
    var cur = C64(Float64(1), Float64(0))
    for _ in range(deg):  # driver-loop: the starts (0.4 + 0.9 i)^j, j = 1 .. deg
        cur = c64_mul(cur, seed)
        roots.append(cur)
    for _ in range(_DK_SWEEPS):  # driver-loop: the sweeps
        var moved = Float64(0)
        for i in range(deg):  # driver-loop: over the roots
            # the monic polynomial at r_i by Horner, then divided by prod_{j != i} (r_i - r_j)
            var v = C64(monic[deg], Float64(0))
            for k in range(deg - 1, -1, -1):
                v = c64_add(c64_mul(v, roots[i]), C64(monic[k], Float64(0)))
            var den = C64(Float64(1), Float64(0))
            for j in range(deg):
                if j != i:
                    den = c64_mul(den, c64_sub(roots[i], roots[j]))
            var step = c64_div(v, den)
            roots[i] = c64_sub(roots[i], step)
            moved = max(moved, c64_abs2(step))
        if moved < Float64(_DK_STEP2):
            break
    return roots^


def _half_band_series(order: Int) -> List[Float64]:
    """P_order's coefficients C(order - 1 + k, k), k < order: whole numbers below 2^53, their float64 roundings above."""
    var q: List[Float64] = [1.0]
    for k in range(1, order):  # driver-loop: over the coefficients
        q.append(m64(q[k - 1], Float64(order - 1 + k)) / Float64(k))
    return q^


def _half_band_roots(order: Int) -> List[C64]:
    """One root of each group of P_order (order >= 2), its imaginary part 0 (the real root, there is one when order is
    even) or positive, sorted by the real part, the largest first."""
    var ys = _poly_roots(_half_band_series(order))
    var real_at = -1
    if len(ys) % 2 == 1:
        real_at = 0
        for i in range(1, len(ys)):  # driver-loop: over the roots
            if abs(ys[i].im) < abs(ys[real_at].im):
                real_at = i
    var kept = List[C64]()
    for i in range(len(ys)):  # driver-loop: over the roots
        if i != real_at and not (ys[i].im > Float64(0)):
            continue
        var y = C64(ys[i].re, Float64(0) if i == real_at else ys[i].im)
        kept.append(y)
        var at = len(kept) - 1
        while at > 0 and kept[at - 1].re < y.re:  # small-loop(at most 19 groups)
            kept[at] = kept[at - 1]
            at -= 1
        kept[at] = y
    return kept^


def _times(a: List[Float64], b: List[Float64]) -> List[Float64]:
    """The product of two polynomials, each coefficient's terms added in the order of a's index."""
    var c = List[Float64](length=len(a) + len(b) - 1, fill=Float64(0))
    for i in range(len(a)):  # driver-loop: over the coefficients
        for j in range(len(b)):
            c[i + j] += m64(a[i], b[j])
    return c^


def _half_power(var poly: List[Float64], count: Int) -> List[Float64]:
    """poly times ((1 + w) / 2)^count."""
    var half: List[Float64] = [0.5, 0.5]
    for _ in range(count):  # driver-loop: over the factors
        poly = _times(poly, half)
    return poly^


def _to_root2(var poly: List[Float64]) -> List[Float64]:
    """poly scaled to the sum sqrt 2."""
    var total = Float64(0)
    for i in range(len(poly)):  # the sum, ascending
        total = total + poly[i]
    var scale = sqrt64(Float64(2)) / total
    for i in range(len(poly)):  # driver-loop: over the taps
        poly[i] = m64(poly[i], scale)
    return poly^


def _orthogonal_rec_lo(order: Int, flips: Int) -> List[Float64]:
    """The low-pass reconstruction filter of `order` vanishing moments whose group g has its zeros outside the unit circle
    where bit g of `flips` is set (module note)."""
    var poly: List[Float64] = [1.0]
    if order > 1:
        var ys = _half_band_roots(order)
        for r in range(len(ys)):  # driver-loop: over the root groups
            var c = C64(Float64(1) - m64(Float64(2), ys[r].re), -m64(Float64(2), ys[r].im))
            var root = c64_sqrt(c64_sub(c64_mul(c, c), C64(Float64(1), Float64(0))))
            var z1 = c64_add(c, root)
            var z2 = c64_sub(c, root)
            var z = z1 if c64_abs(z1) < c64_abs(z2) else z2
            var group: List[Float64] = [1.0, -z.re]
            if ys[r].im != Float64(0):
                group[1] = m64(Float64(-2), z.re)
                group.append(c64_abs2(z))
            var last = len(group) - 1
            if (flips >> r) & 1 == 1:
                var first = group[0]
                group[0] = group[last]
                group[last] = first
            var total = Float64(0)
            for i in range(last + 1):  # small-loop(two or three coefficients)
                total = total + group[i]
            for i in range(last + 1):  # small-loop(two or three coefficients)
                group[i] = group[i] / total
            poly = _half_power(_times(poly, group), last)
    return _to_root2(_half_power(poly^, 1))


def daubechies_rec_lo(order: Int) -> List[Float64]:
    """The extremal-phase Daubechies low-pass reconstruction filter of `order` vanishing moments (module note)."""
    return _orthogonal_rec_lo(order, 0)


def _y_group(y: C64) -> List[Float64]:
    """A root group of P as a polynomial in w, centred: 1 - y/y_r for a real root, (1 - y/y_r)(1 - y/conj y_r) for a pair."""
    if y.im == Float64(0):
        var c = Float64(-1) / y.re
        var linear: List[Float64] = [m64(c, -0.25), 1.0 + m64(c, 0.5), m64(c, -0.25)]
        return linear^
    var b = Float64(1) / c64_abs2(y)
    var a = m64(m64(Float64(-2), y.re), b)
    var side = m64(a, -0.25) - m64(b, 0.25)
    var middle = 1.0 + m64(a, 0.5) + m64(b, 0.375)
    var quadratic: List[Float64] = [m64(b, 0.0625), side, middle, side, m64(b, 0.0625)]
    return quadratic^


def _placed(taps: List[Float64], length: Int, middle: Int) -> List[Float64]:
    """`taps` among zeros: an even count in the middle of `length`, an odd one about the tap `middle`."""
    var at = (length - len(taps)) // 2 if len(taps) % 2 == 0 else middle - len(taps) // 2
    var f = List[Float64](length=length, fill=Float64(0))
    for i in range(len(taps)):  # driver-loop: over the taps
        f[at + i] = taps[i]
    return f^


def _biorthogonal(which: Int, length: Int, mut rec_lo: List[Float64], mut dec_lo: List[Float64]):
    """The two low-pass filters of the biorthogonal pair number `which` (module note)."""
    var moments = bior_moments(which)
    var half = (moments[0] + moments[1]) // 2
    var rec: List[Float64] = [1.0]
    var dec: List[Float64] = [1.0]
    if moments[0] <= 3:
        # P by Horner in y: whole numbers over powers of 4, exact in float64 for these orders
        var q = _half_band_series(half)
        var kernel: List[Float64] = [-0.25, 0.5, -0.25]
        dec[0] = q[half - 1]
        for k in range(half - 2, -1, -1):  # driver-loop: over P's coefficients
            dec = _times(dec, kernel)
            dec[len(dec) // 2] += q[k]
        rec = _half_power(rec^, moments[0])
        dec = _half_power(dec^, moments[1])
    else:
        var ys = _half_band_roots(half)
        for r in range(len(ys)):  # driver-loop: over the root groups
            if r == 1:
                rec = _times(rec, _y_group(ys[r]))
            else:
                dec = _times(dec, _y_group(ys[r]))
        var power = 4 if half == 4 else 6
        rec = _half_power(rec^, power)
        dec = _half_power(dec^, 2 * half - power)
    rec_lo = _placed(_to_root2(rec^), length, length // 2 - 1)
    dec_lo = _placed(_to_root2(dec^), length, length // 2)


def _reversed(f: List[Float64]) -> List[Float64]:
    var r = List[Float64]()
    for i in range(len(f) - 1, -1, -1):  # driver-loop: over the taps
        r.append(f[i])
    return r^


struct WaveletFilters(Movable):
    """The four filters of the discrete wavelet `code` (core/signal_lengths.mojo `wavelet_order`: for haar and dbN the
    vanishing moments)."""
    var dec_lo: List[Float64]
    var dec_hi: List[Float64]
    var rec_lo: List[Float64]
    var rec_hi: List[Float64]

    def __init__(out self, code: Int) raises:
        self.rec_lo = List[Float64]()
        self.dec_lo = List[Float64]()
        if code >= WAVE_DMEY:
            raise Error("ValueError: mojolearn.signal: this wavelet's filter is not available")
        if code >= WAVE_BIOR:
            _biorthogonal((code - WAVE_BIOR) % (WAVE_RBIO - WAVE_BIOR), wavelet_taps(code), self.rec_lo, self.dec_lo)
            if code >= WAVE_RBIO:
                var turned = _reversed(self.dec_lo)
                self.dec_lo = _reversed(self.rec_lo)
                self.rec_lo = turned^
        else:
            if code >= WAVE_COIF:
                self.rec_lo = coiflet_rec_lo(code - WAVE_COIF)
            elif code >= WAVE_SYM:
                self.rec_lo = _orthogonal_rec_lo(code - WAVE_SYM, symlet_flips(code - WAVE_SYM))
            else:
                self.rec_lo = daubechies_rec_lo(code)
            self.dec_lo = _reversed(self.rec_lo)
        self.rec_hi = List[Float64]()
        self.dec_hi = List[Float64]()
        for k in range(len(self.rec_lo)):  # driver-loop: over the taps
            self.rec_hi.append(self.dec_lo[k] if k % 2 == 0 else -self.dec_lo[k])
            self.dec_hi.append(self.rec_lo[k] if k % 2 == 1 else -self.rec_lo[k])


# ---------------------------------------------------------------- continuous wavelets

#: PyWavelets' default `precision` of pywt.cwt (2^12 grid points) and the largest accepted (2^20 points).
comptime CWT_PRECISION = 12
comptime CWT_MAX_PRECISION = 20
comptime CWT_MORL = 1
comptime CWT_MEXH = 2


def cwt_kind(name: String) -> Int:
    if name == "morl":
        return CWT_MORL
    if name == "mexh":
        return CWT_MEXH
    return 0


struct CwtTables(Movable):
    """The sampled wavelet, its grid step and its integral (module note), on 2^precision points
    (1 <= precision <= CWT_MAX_PRECISION: the door refuses others)."""

    var step: Float64
    var int_psi: List[Float64]
    var psi: List[Float64]

    def __init__(out self, kind: Int, precision: Int):
        var n = 1 << precision
        var dx = Float64(16) / Float64(n - 1)
        var xs = List[Float64]()
        for i in range(n):  # numpy.linspace(-8, 8, n): start + i step, the last point exactly the stop
            xs.append(Float64(8) if i == n - 1 else m64(Float64(i), dx) + Float64(-8))
        # pywt.integrate_wavelet integrates with the float64 step; pywt.cwt then casts the grid to the data's dtype
        # (float32) before its own step = x[1] - x[0], the one the taps' indices use
        var step64 = xs[1] - xs[0]
        self.step = Float64(Float32(xs[1]) - Float32(xs[0]))
        var psi = List[Float64]()
        var amp = Float64(2) / m64(sqrt64(Float64(3)), sqrt64(sqrt64(PI64)))
        for i in range(n):  # driver-loop: over the grid
            var x = xs[i]
            var g = exp64(m64(Float64(-0.5), m64(x, x)))
            if kind == CWT_MORL:
                psi.append(m64(g, cospi64(m64(Float64(5), x) / PI64)))
            else:
                psi.append(m64(m64(amp, Float64(1) - m64(x, x)), g))
        self.int_psi = List[Float64]()
        var acc = Float64(0)
        for i in range(n):  # cumsum, ascending, then times the step
            acc = acc + psi[i]
            self.int_psi.append(m64(acc, step64))
        self.psi = psi^


def cwt_taps(t: CwtTables, scale: Float64) raises -> List[Float64]:
    """The taps of one scale: int_psi[floor(k / (scale step))] for k = 0 .. ceil(16 scale + 1) - 1 while the index is
    on the grid, reversed (pywt.cwt)."""
    var stop = m64(scale, Float64(16)) + Float64(1)
    var count = Int(stop)
    if Float64(count) < stop:
        count += 1
    var den = m64(scale, t.step)
    var idx = List[Int]()
    for k in range(count):  # driver-loop: over the scale's taps
        var j = Int(Float64(k) / den)
        if j < len(t.int_psi):
            idx.append(j)
    var out = List[Float64]()
    for i in range(len(idx) - 1, -1, -1):  # reversed
        out.append(t.int_psi[idx[i]])
    return out^
