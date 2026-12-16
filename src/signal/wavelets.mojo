# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The wavelet tables of `mojolearn.signal` (lane nf-signal, 2026-12-01; PyWavelets' names and conventions), made on
the host in float64 (signal/sig_math.mojo pinned arithmetic): the same words on every host. No coefficient is typed
in: every filter is DERIVED here.

DAUBECHIES (pywt "db1".."db8"; "haar" is db1; "sym2" and "sym3" are pywt's names for the same filters as db2 and
db3). For N vanishing moments the extremal-phase low-pass reconstruction filter is
    h(w) = c (1 + w)^N prod_r (1 - z_r w),   w = z^-1,
where y_r are the N - 1 roots of Q(y) = sum_{k<N} C(N - 1 + k, k) y^k and z_r is the root of
z^2 - 2 (1 - 2 y_r) z + 1 = 0 inside the unit circle (Daubechies, "Ten lectures", ch. 6); c makes sum h = sqrt 2.
The roots of Q are found by the Durand-Kerner iteration from the fixed starts (0.4 + 0.9 i)^j, a FIXED number of
sweeps (no convergence test, so no decision on a word). pywt's filters: rec_lo = h, dec_lo = h reversed,
rec_hi_k = (-1)^k dec_lo_k, dec_hi = rec_hi reversed. Symlets of order 4 and more choose another root subset by a
phase criterion; they are refused by name rather than guessed.

CONTINUOUS WAVELETS (pywt.cwt, method 'conv', `precision`, PyWavelets' default 12): "morl" psi(x) = exp(-x^2 / 2)
cos(5 x) and "mexh" psi(x) = 2 / (sqrt(3) pi^(1/4)) (1 - x^2) exp(-x^2 / 2) on numpy.linspace(-8, 8, 2^precision);
the integrated wavelet cumsum(psi) step; per scale the taps int_psi[floor(k / (scale step))] reversed, with the step
of the float32 grid (pywt.cwt casts x to the data's dtype, float32 here); the central frequency from the argmax of
|DFT(psi)| over bins 1 .. n / 2 (TIE -> the lowest bin; the bins above are the mirror images), as
pywt.central_frequency, the DFT by a float64 radix-2 FFT. Lane oracle-3 (2026-12-05): was precision 10 (1024
points) always, 0.4 % off pywt.cwt's default on every coefficient; the DFT was the O(n^2) sum.
"""
from x_fft.fft_plan import fft_cos_sin64
from signal.sig_math import C64, m64, sqrt64, exp64, cospi64, pow64, PI64, c64_add, c64_sub, c64_mul, c64_div, c64_abs
from signal.sig_math import c64_sqrt, c64_neg

comptime _DK_SWEEPS = 400


def _binom(n: Int, k: Int) -> Float64:
    """C(n, k) as an exact float64 (n <= 14 here: every partial product is an integer below 2^53)."""
    var r = Float64(1)
    for i in range(1, k + 1):  # driver-loop: over k
        r = r * Float64(n - k + i) / Float64(i)
    return r


def _poly_roots(coef: List[Float64]) -> List[C64]:
    """The roots of sum_k coef_k y^k (degree len - 1 >= 1) by Durand-Kerner, a fixed number of sweeps."""
    var deg = len(coef) - 1
    var lead = coef[deg]
    var roots = List[C64]()
    var seed = C64(Float64(0.4), Float64(0.9))
    var cur = C64(Float64(1), Float64(0))
    for _ in range(deg):  # driver-loop: the starts (0.4 + 0.9 i)^j, j = 1 .. deg
        cur = c64_mul(cur, seed)
        roots.append(cur)
    for _ in range(_DK_SWEEPS):  # driver-loop: the fixed sweeps
        for i in range(deg):  # driver-loop: over the roots
            # p(r_i) / lead by Horner, then divided by prod_{j != i} (r_i - r_j)
            var v = C64(coef[deg] / lead, Float64(0))
            for k in range(deg - 1, -1, -1):
                v = c64_add(c64_mul(v, roots[i]), C64(coef[k] / lead, Float64(0)))
            var den = C64(Float64(1), Float64(0))
            for j in range(deg):
                if j != i:
                    den = c64_mul(den, c64_sub(roots[i], roots[j]))
            roots[i] = c64_sub(roots[i], c64_div(v, den))
    return roots^


def daubechies_rec_lo(order: Int) -> List[Float64]:
    """The extremal-phase Daubechies low-pass reconstruction filter of `order` vanishing moments (module note)."""
    var poly = List[C64]()
    poly.append(C64(Float64(1), Float64(0)))
    for _ in range(order):  # driver-loop: (1 + w)^N
        var nxt = List[C64]()
        nxt.append(poly[0])
        for i in range(1, len(poly)):
            nxt.append(c64_add(poly[i], poly[i - 1]))
        nxt.append(poly[len(poly) - 1])
        poly = nxt^
    if order > 1:
        var q = List[Float64]()
        for k in range(order):  # Q's coefficients
            q.append(_binom(order - 1 + k, k))
        var ys = _poly_roots(q)
        for r in range(len(ys)):  # driver-loop: over Q's roots
            var c = C64(Float64(1) - m64(Float64(2), ys[r].re), -m64(Float64(2), ys[r].im))
            var root = c64_sqrt(c64_sub(c64_mul(c, c), C64(Float64(1), Float64(0))))
            var z1 = c64_add(c, root)
            var z2 = c64_sub(c, root)
            var z = z1 if c64_abs(z1) < c64_abs(z2) else z2
            var nz = c64_neg(z)
            var nxt = List[C64]()
            nxt.append(poly[0])
            for i in range(1, len(poly)):
                nxt.append(c64_add(poly[i], c64_mul(nz, poly[i - 1])))
            nxt.append(c64_mul(nz, poly[len(poly) - 1]))
            poly = nxt^
    var total = Float64(0)
    for i in range(len(poly)):  # the sum, ascending
        total = total + poly[i].re
    var scale = sqrt64(Float64(2)) / total
    var h = List[Float64]()
    for i in range(len(poly)):  # driver-loop: over the taps
        h.append(m64(poly[i].re, scale))
    return h^


def wavelet_order(name: String) -> Int:
    """Vanishing moments of a supported discrete wavelet: haar / db1 -> 1, db2..db8, sym2 -> 2, sym3 -> 3;
    0 for a pywt wavelet this family does not derive (refused by name), -1 for an unknown name."""
    if name == "haar" or name == "db1":
        return 1
    if name == "sym2":
        return 2
    if name == "sym3":
        return 3
    for k in range(2, 9):  # driver-loop: db2 .. db8
        if name == "db" + String(k):
            return k
    # pywt's builtin discrete names this family does not derive (pywt.wavelist(kind='discrete')): refused by name
    # as "not available". Any other name is pywt's "Unknown wavelet name". Lane tfix2-misc: a prefix test made
    # every "db..." / "sym..." string (db99x) a known pywt wavelet (test_signal_filters::test_wavelet_shapes_and_
    # refusals).
    if (_numbered(name, "db", 1, 38) or _numbered(name, "sym", 2, 20) or _numbered(name, "coif", 1, 17)
            or name == "dmey"):
        return 0
    if name.startswith("bior") or name.startswith("rbio"):
        var pairs: List[String] = ["1.1", "1.3", "1.5", "2.2", "2.4", "2.6", "2.8", "3.1", "3.3", "3.5", "3.7",
                                   "3.9", "4.4", "5.5", "6.8"]
        for i in range(len(pairs)):  # small-loop(pywt's fifteen biorthogonal pairs)
            if name == "bior" + pairs[i] or name == "rbio" + pairs[i]:
                return 0
    return -1


def _numbered(name: String, prefix: String, lo: Int, hi: Int) -> Bool:
    """`name` is `prefix` followed by a decimal number in [lo, hi] without a leading zero (pywt's family names)."""
    if not name.startswith(prefix):
        return False
    var digits = name.as_bytes()[prefix.byte_length():]
    if len(digits) == 0 or len(digits) > 2 or digits[0] == UInt8(ord("0")):
        return False
    var value = 0
    for i in range(len(digits)):  # small-loop(at most two digits)
        var c = Int(digits[i])
        if c < ord("0") or c > ord("9"):
            return False
        value = value * 10 + (c - ord("0"))
    return value >= lo and value <= hi


struct WaveletFilters(Movable):
    var dec_lo: List[Float64]
    var dec_hi: List[Float64]
    var rec_lo: List[Float64]
    var rec_hi: List[Float64]

    def __init__(out self, order: Int):
        self.rec_lo = daubechies_rec_lo(order)
        var f = len(self.rec_lo)
        self.dec_lo = List[Float64]()
        for i in range(f):  # driver-loop: over the taps
            self.dec_lo.append(self.rec_lo[f - 1 - i])
        self.rec_hi = List[Float64]()
        for k in range(f):  # driver-loop: over the taps
            self.rec_hi.append(self.dec_lo[k] if k % 2 == 0 else -self.dec_lo[k])
        self.dec_hi = List[Float64]()
        for i in range(f):  # driver-loop: over the taps
            self.dec_hi.append(self.rec_hi[f - 1 - i])


def dwt_max_level(data_len: Int, filter_len: Int) -> Int:
    """pywt.dwt_max_level: the largest L with (filter_len - 1) 2^L <= data_len (0 when none)."""
    if filter_len <= 1 or data_len < filter_len - 1:
        return 0
    var level = 0
    while (filter_len - 1) * (1 << (level + 1)) <= data_len:  # driver-loop: over the levels
        level += 1
    return level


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
    """The sampled wavelet's grid step, its integral and its central frequency (module note), on 2^precision points
    (1 <= precision <= CWT_MAX_PRECISION: the door refuses others)."""

    var step: Float64
    var int_psi: List[Float64]
    var central: Float64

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
        # pywt.central_frequency: index = argmax |DFT(psi)[1:]| + 2 (TIE -> the lowest bin), folded above n / 2
        var best = _central_bin(psi)
        var index = best + 1
        if Float64(index) > Float64(n) * 0.5:
            index = n - index + 2
        self.central = Float64(1) / (Float64(16) / Float64(index - 1))


def _central_bin(psi: List[Float64]) -> Int:
    """The bin k in 1 .. n / 2 (n = len(psi), a power of two, at least 2) of the largest |DFT(psi)_k| (TIE -> the
    lowest bin): an iterative radix-2 FFT in float64 (bit reversal, then butterflies with the twiddles
    exp(-2 pi i t / n) of `fft_cos_sin64`). psi is real, so bin n - k mirrors bin k and pywt's argmax over 1 .. n - 1
    folds to the same index."""
    var n = len(psi)
    var re = psi.copy()
    var im = List[Float64](length=n, fill=Float64(0))
    var j = 0
    for i in range(1, n):  # driver-loop: the bit-reversal permutation
        var bit = n >> 1
        while (j & bit) != 0:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            var tr = re[i]
            re[i] = re[j]
            re[j] = tr
            var ti = im[i]
            im[i] = im[j]
            im[j] = ti
    var length = 2
    while length <= n:  # driver-loop: over the log2(n) butterfly stages
        var half = length // 2
        var stride = n // length
        for start in range(0, n, length):  # driver-loop: over the stage's blocks
            for k in range(half):  # driver-loop: over the block's butterflies
                var cs = fft_cos_sin64(k * stride, n)
                var xr = re[start + k + half]
                var xi = im[start + k + half]
                var vr = m64(xr, cs[0]) + m64(xi, cs[1])
                var vi = m64(xi, cs[0]) - m64(xr, cs[1])
                var ur = re[start + k]
                var ui = im[start + k]
                re[start + k] = ur + vr
                im[start + k] = ui + vi
                re[start + k + half] = ur - vr
                im[start + k + half] = ui - vi
        length *= 2
    var best = 1
    var bv = Float64(-1)
    for k in range(1, n // 2 + 1):  # driver-loop: over the bins up to the mirror
        var mag = m64(re[k], re[k]) + m64(im[k], im[k])
        if mag > bv:
            bv = mag
            best = k
    return best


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
