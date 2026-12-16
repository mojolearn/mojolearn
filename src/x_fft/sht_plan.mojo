# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The scalar spherical harmonic transforms' tables (lane fft-1, 2026-11-29; torch-harmonics `RealSHT` and
`InverseRealSHT`, v0.6 `quadrature.py` and `legendre.py`, restated). Host code only, float64, made ONCE per
transform object (`mojolearn.fft.RealSHT(...)`) and rounded once to float32: the same words on every vendor,
because they are made here and uploaded.

THE GRIDS (nlat latitudes, theta ascending from the north pole, x = cos theta descending):
  "legendre-gauss"  the nlat Gauss-Legendre nodes and weights: Newton's iteration on P_nlat from the initial
                    guesses cos(pi (k + 3/4) / (nlat + 1/2)), a FIXED count of SHT_NEWTON steps (quadratic
                    convergence makes the last ones no-ops; a fixed count keeps the words independent of any
                    tolerance test), nodes mirrored (x_{nlat-1-k} = -x_k), weights 2 / ((1 - x^2) P'(x)^2).
  "equiangular"     the Clenshaw-Curtis nodes x_k = cos(pi k / (nlat - 1)), poles included, and their weights in
                    the closed form w_k = (c_k / N) (1 - sum_{j=1}^{N/2} b_j cos(2 j theta_k) / (4 j^2 - 1)),
                    N = nlat - 1, c_k = 1 at the poles and 2 between, b_j = 1 for j = N / 2 and 2 below.
  "lobatto"         (lane fft-2, torch-harmonics' `lobatto_weights`) the nlat Gauss-Lobatto-Legendre nodes, poles
                    included: Newton's iteration x <- x - (x P_N - P_{N-1}) / (nlat P_N), N = nlat - 1, from the
                    Chebyshev-Gauss-Lobatto guesses cos(pi k / N), a FIXED count of SHT_NEWTON steps (the poles are
                    fixed points), nodes mirrored, weights 2 / (nlat N P_N(x)^2).
Every cosine is the family's one rule (`fft_cos_sin64`), from an exact integer angle.

THE LEGENDRE FUNCTIONS (torch-harmonics `legpoly`): P_0^0 = f / sqrt(4 pi) with f = 1 ("ortho") or sqrt(4 pi)
("four-pi", "schmidt"), f inverted for the inverse transform;
  P_{l-1}^{l}... in torch's indexing vdm[m, l]: vdm[l - 1, l] = sqrt(2 l + 1) x vdm[l - 1, l - 1],
  vdm[l, l] = sqrt((2 l + 1)(1 + x)(1 - x) / (2 l)) vdm[l - 1, l - 1],
  vdm[m, l] = x sqrt(((2 l - 1) / (l - m)) ((2 l + 1) / (l + m))) vdm[m, l - 1]
              - sqrt(((l + m - 1) / (l - m)) ((2 l + 1) / (2 l - 3)) ((l - m - 1) / (l + m))) vdm[m, l - 2];
"schmidt" divides degree l by sqrt(2 l + 1) (multiplies, for the inverse); the Condon-Shortley phase negates the odd
orders. Each node's recurrence is independent: the nodes run across the host's cores. The forward table is
vdm[m, l](x_k) w_k, the inverse table vdm[m, l](x_k), stored m-major: word (m lmax + l) nlat + k.
"""
from std.math import sqrt
from checks.numerics import identical_mul64
from core.host_parallel import host_parallelize
from x_fft.fft_plan import fft_cos_sin64

comptime SHT_GRID_EQUIANGULAR = 0
comptime SHT_GRID_LEGENDRE_GAUSS = 1
comptime SHT_GRID_LOBATTO = 2
comptime SHT_NORM_ORTHO = 0
comptime SHT_NORM_FOUR_PI = 1
comptime SHT_NORM_SCHMIDT = 2
#: Newton steps per Gauss-Legendre node (fixed; see the module note).
comptime SHT_NEWTON = 16
comptime _FOUR_PI: Float64 = 12.566370614359172


@always_inline
def _m(a: Float64, b: Float64) -> Float64:
    return identical_mul64(a, b)


def _legendre_pair(n: Int, z: Float64) -> SIMD[DType.float64, 2]:
    """(P_n(z), P'_n(z)) by the three-term recurrence."""
    var p1 = Float64(1)
    var p2 = Float64(0)
    for j in range(1, n + 1):  # driver-loop: over the degrees (the recurrence is serial by nature)
        var p3 = p2
        p2 = p1
        p1 = (_m(_m(Float64(2 * j - 1), z), p2) - _m(Float64(j - 1), p3)) / Float64(j)
    var pp = _m(Float64(n), _m(z, p1) - p2) / (_m(z, z) - Float64(1))
    return SIMD[DType.float64, 2](p1, pp)


def _legendre_last_two(n: Int, z: Float64) -> SIMD[DType.float64, 2]:
    """(P_n(z), P_{n-1}(z)) by the three-term recurrence (n >= 1)."""
    var p1 = Float64(1)
    var p2 = Float64(0)
    for j in range(1, n + 1):  # driver-loop: over the degrees (the recurrence is serial by nature)
        var p3 = p2
        p2 = p1
        p1 = (_m(_m(Float64(2 * j - 1), z), p2) - _m(Float64(j - 1), p3)) / Float64(j)
    return SIMD[DType.float64, 2](p1, p2)


def sht_nodes(nlat: Int, grid: Int, mut x: List[Float64], mut w: List[Float64]) raises:
    """The grid's nlat nodes x_k = cos theta_k (theta ascending) and quadrature weights (module note)."""
    # lane audit-devices (2026-11-29): the nodes are independent (each Newton run or fixed sum reads only its own
    # k), so they run across the host's cores like `sht_table`'s; each node's arithmetic is unchanged (same words).
    x = List[Float64](length=nlat, fill=0.0)
    w = List[Float64](length=nlat, fill=0.0)
    var xp = x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var wp = w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if grid == SHT_GRID_LEGENDRE_GAUSS:
        var half = (nlat + 1) // 2

        def gauss(k: Int) {imm xp, imm wp, imm nlat}:
            var z = fft_cos_sin64(4 * k + 3, 8 * nlat + 4)[0]
            var pp = Float64(1)
            for _ in range(SHT_NEWTON):  # driver-loop: the fixed Newton steps
                var pr = _legendre_pair(nlat, z)
                pp = pr[1]
                z = z - pr[0] / pp
            pp = _legendre_pair(nlat, z)[1]
            var wk = Float64(2) / _m(Float64(1) - _m(z, z), _m(pp, pp))
            xp.unsafe_store(k, z)
            xp.unsafe_store(nlat - 1 - k, -z)
            wp.unsafe_store(k, wk)
            wp.unsafe_store(nlat - 1 - k, wk)

        host_parallelize(gauss, half)  # the nodes of one hemisphere, one task each
        _ = len(x)  # written by every task above
        _ = len(w)
        return
    if grid == SHT_GRID_LOBATTO:
        # lane fft-2: torch-harmonics' `lobatto_weights`, a fixed count of Newton steps (module note)
        if nlat < 2:
            raise Error("ValueError: mojolearn.fft: a Lobatto grid needs at least 2 latitudes")
        var nn = nlat - 1
        var half = (nlat + 1) // 2

        def lobatto(k: Int) {imm xp, imm wp, imm nlat, imm nn}:
            var z = fft_cos_sin64(k, 2 * nn)[0]
            for _ in range(SHT_NEWTON):  # driver-loop: the fixed Newton steps
                var pr = _legendre_last_two(nn, z)
                z = z - (_m(z, pr[0]) - pr[1]) / _m(Float64(nlat), pr[0])
            var p = _legendre_last_two(nn, z)[0]
            var wk = Float64(2) / _m(Float64(nlat * nn), _m(p, p))
            xp.unsafe_store(k, z)
            xp.unsafe_store(nlat - 1 - k, -z)
            wp.unsafe_store(k, wk)
            wp.unsafe_store(nlat - 1 - k, wk)

        host_parallelize(lobatto, half)  # the nodes of one hemisphere, one task each
        _ = len(x)  # written by every task above
        _ = len(w)
        return
    if grid != SHT_GRID_EQUIANGULAR:
        raise Error("RuntimeError: x_fft: unknown spherical grid")
    if nlat < 2:
        raise Error("ValueError: mojolearn.fft: an equiangular grid needs at least 2 latitudes")
    var nn = nlat - 1

    def equi(k: Int) {imm xp, imm wp, imm nn}:
        xp.unsafe_store(k, fft_cos_sin64(k, 2 * nn)[0])
        var acc = Float64(0)
        for j in range(1, nn // 2 + 1):  # the fixed sum over j, ascending
            var bj = Float64(1) if 2 * j == nn else Float64(2)
            var cj = fft_cos_sin64((j * k) % nn, nn)[0]
            acc = acc + _m(bj, cj) / Float64(4 * j * j - 1)
        var ck = Float64(1) if (k == 0 or k == nn) else Float64(2)
        wp.unsafe_store(k, _m(ck / Float64(nn), Float64(1) - acc))

    host_parallelize(equi, nlat)  # the nodes, one task each
    _ = len(x)  # written by every task above
    _ = len(w)


def sht_table(nlat: Int, lmax: Int, mmax: Int, grid: Int, norm: Int, csphase: Bool, inverse: Bool) raises -> List[Float32]:
    """The transform object's table, mmax x lmax x nlat float32 (module note), the nodes across the host's cores."""
    var x = List[Float64]()
    var w = List[Float64]()
    sht_nodes(nlat, grid, x, w)
    var table = List[Float32](length=mmax * lmax * nlat, fill=Float32(0))
    var tp = table.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var xp = x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var wp = w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var f = Float64(1) if norm == SHT_NORM_ORTHO else sqrt(_FOUR_PI)
    if inverse:
        f = Float64(1) / f
    var p00 = f / sqrt(_FOUR_PI)

    def node(k: Int) {imm tp, imm xp, imm wp, imm nlat, imm lmax, imm mmax, imm norm, imm csphase, imm inverse,
                       imm p00}:
        var xk = xp[k]
        var wk = wp[k]
        var vals = sht_legpoly_node(xk, lmax, mmax, norm, csphase, inverse, p00)
        for m in range(mmax):  # driver-loop: over the orders
            for l in range(lmax):  # driver-loop: over the degrees of order m
                var out = vals[m * lmax + l]
                if not inverse:
                    out = _m(out, wk)
                tp.unsafe_store((m * lmax + l) * nlat + k, Float32(out))

    host_parallelize(node, nlat)
    _ = len(x)  # read by every task above
    _ = len(w)
    return table^


def sht_p00(norm: Int, inverse: Bool) -> Float64:
    """vdm[0, 0]: f / sqrt(4 pi), f = 1 ("ortho") or sqrt(4 pi), inverted for the inverse transform."""
    var f = Float64(1) if norm == SHT_NORM_ORTHO else sqrt(_FOUR_PI)
    if inverse:
        f = Float64(1) / f
    return f / sqrt(_FOUR_PI)


def sht_legpoly_node(xk: Float64, lmax: Int, mmax: Int, norm: Int, csphase: Bool, inverse: Bool,
                     p00: Float64) -> List[Float64]:
    """torch-harmonics `legpoly` at one node x_k (module note), float64: vdm[m, l] at word m lmax + l for m < mmax,
    l < lmax, the Schmidt scaling and the Condon-Shortley phase applied (0 above the diagonal, l < m). The scalar
    table's recurrence, shared with the vector table (lane ref-gaps-2)."""
    var vals = List[Float64](length=mmax * lmax, fill=Float64(0))
    var diag = p00  # vdm[m, m] for the current m
    for m in range(mmax):  # driver-loop: over the orders (diagonal recurrence, serial by nature)
        if m > 0:
            var t = _m(Float64(2 * m + 1), _m(Float64(1) + xk, Float64(1) - xk)) / Float64(2 * m)
            diag = _m(sqrt(t), diag)
        var prev2 = Float64(0)  # vdm[m, l - 2]
        var prev1 = Float64(0)  # vdm[m, l - 1]
        for l in range(lmax):  # driver-loop: over the degrees of order m (three-term recurrence, serial)
            var v = Float64(0)
            if l == m:
                v = diag
            elif l == m + 1:
                v = _m(_m(sqrt(Float64(2 * l + 1)), xk), prev1)
            elif l > m + 1:
                var a = _m(Float64(2 * l - 1) / Float64(l - m), Float64(2 * l + 1) / Float64(l + m))
                var b = _m(_m(Float64(l + m - 1) / Float64(l - m), Float64(2 * l + 1) / Float64(2 * l - 3)),
                           Float64(l - m - 1) / Float64(l + m))
                v = _m(_m(xk, sqrt(a)), prev1) - _m(sqrt(b), prev2)
            if l >= m:
                prev2 = prev1
                prev1 = v
            var out = v
            if norm == SHT_NORM_SCHMIDT:
                var s = sqrt(Float64(2 * l + 1))
                out = _m(out, s) if inverse else out / s
            if csphase and m % 2 == 1:
                out = -out
            vals[m * lmax + l] = out
    return vals^


def vsht_table(nlat: Int, lmax: Int, mmax: Int, grid: Int, norm: Int, csphase: Bool,
               inverse: Bool) raises -> List[Float32]:
    """The vector transforms' table (lane ref-gaps-2; torch-harmonics `_precompute_dlegpoly`,
    torch_harmonics/legendre.py:152-215, and `RealVectorSHT.__init__`, sht.py:315-323), 2 x mmax x lmax x nlat
    float32, word ((d mmax + m) lmax + l) nlat + k, from P = legpoly(mmax + 1, lmax + 1) without the phase:
      d = 0, dP/dtheta:  m = 0: -sqrt(l (l + 1)) P[1, l];  0 < m < l: (sqrt((l + m)(l - m + 1)) P[m - 1, l]
                         - sqrt((l - m)(l + m + 1)) P[m + 1, l]) / 2;  m = l (< mmax): sqrt(l / 2) P[l - 1, l]
      d = 1, m P / sin:  0 < m <= l: sqrt((2 l + 1) / (2 l + 3)) (sqrt((l - m + 1)(l - m + 2)) P[m - 1, l + 1]
                         + sqrt((l + m + 1)(l + m + 2)) P[m + 1, l + 1]) / 2  (m = 0: 0)
    then the Condon-Shortley phase on the odd orders of both. The forward table multiplies each node's words by its
    quadrature weight and by 1 / (l (l + 1)) (1 at l = 0), and negates d = 1 (the conjugate of the imaginary
    component). Each node is independent: the nodes run across the host's cores."""
    var x = List[Float64]()
    var w = List[Float64]()
    sht_nodes(nlat, grid, x, w)
    var plane = mmax * lmax * nlat
    var table = List[Float32](length=2 * plane, fill=Float32(0))
    var tp = table.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var xp = x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var wp = w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var p00 = sht_p00(norm, inverse)

    def node(k: Int) {imm tp, imm xp, imm wp, imm nlat, imm lmax, imm mmax, imm norm, imm csphase, imm inverse,
                       imm p00, imm plane}:
        var xk = xp[k]
        var wk = wp[k]
        var lp = lmax + 1
        var p = sht_legpoly_node(xk, lp, mmax + 1, norm, False, inverse, p00)  # word m (lmax + 1) + l
        for l in range(lmax):  # driver-loop: over the degrees
            var fl = Float64(l)
            for m in range(mmax):  # driver-loop: over the orders
                var d0 = Float64(0)
                if m == 0:
                    d0 = -_m(sqrt(_m(fl, fl + Float64(1))), p[1 * lp + l])
                elif m < l:
                    d0 = _m(Float64(0.5), _m(sqrt(Float64((l + m) * (l - m + 1))), p[(m - 1) * lp + l])
                            - _m(sqrt(Float64((l - m) * (l + m + 1))), p[(m + 1) * lp + l]))
                elif m == l:
                    d0 = _m(sqrt(fl / Float64(2)), p[(l - 1) * lp + l])
                var d1 = Float64(0)
                if m >= 1 and m <= l:
                    var c = _m(Float64(0.5), sqrt(Float64(2 * l + 1) / Float64(2 * l + 3)))
                    d1 = _m(c, _m(sqrt(Float64((l - m + 1) * (l - m + 2))), p[(m - 1) * lp + l + 1])
                            + _m(sqrt(Float64((l + m + 1) * (l + m + 2))), p[(m + 1) * lp + l + 1]))
                if csphase and m % 2 == 1:
                    d0 = -d0
                    d1 = -d1
                if not inverse:
                    var nf = Float64(1) if l == 0 else Float64(1) / _m(fl, fl + Float64(1))
                    d0 = _m(_m(d0, wk), nf)
                    d1 = -_m(_m(d1, wk), nf)
                var at = (m * lmax + l) * nlat + k
                tp.unsafe_store(at, Float32(d0))
                tp.unsafe_store(plane + at, Float32(d1))

    host_parallelize(node, nlat)
    _ = len(x)  # read by every task above
    _ = len(w)
    return table^
