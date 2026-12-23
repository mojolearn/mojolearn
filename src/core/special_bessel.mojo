# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MODIFIED BESSEL FUNCTION OF THE SECOND KIND AT A REAL ORDER, K_nu(z), z > 0 (lane w737, 2026-12-23), in float32
with one arithmetic on every vendor and the host. Beside core/special_scalar.mojo because the names of scipy.special
(kv, kve, k0, k1, kn) would be served from it; its first caller is the general Matern covariance
(gaussian_process/gp_leaf_cells.mojo).

THE PAIR. Every order is reached upward from two starting ones, mu and mu + 1 with mu in [-1/2, 1/2]
(K_{p+1} = K_{p-1} + (2 p / z) K_p, all terms positive for p >= 1/2: stable, nothing cancels). `bessel_k_pair` answers
them scaled so that neither overflows nor vanishes where the answer is ordinary:

    Q = (z/2)^mu     K_mu(z)     / Gamma(1 + mu)
    P = 2 (z/2)^(mu+1) K_{mu+1}(z) / Gamma(1 + mu)          (P -> 1 as z -> 0)

times exp(e), e the third word (0 below BESSEL_K_SPLIT, z above it: the exponential decay is the caller's to apply).

THE METHOD is Temme's (N. M. Temme, On the numerical evaluation of the modified Bessel function of the third kind,
J. Comput. Phys. 19 (1975) 324).
  z < 1   the series  K_mu = sum c_k f_k,  K_{mu+1} = (2 / z) sum c_k (p_k - k f_k),  c_k = (z^2 / 4)^k / k!,
          f_k = (k f_{k-1} + p_{k-1} + q_{k-1}) / (k^2 - mu^2),  p_k = p_{k-1} / (k - mu),  q_k = q_{k-1} / (k + mu),
          p_0 = (z/2)^-mu Gamma(1+mu) / 2,  q_0 = (z/2)^mu Gamma(1-mu) / 2,
          f_0 = Gamma(1+mu) Gamma(1-mu) [cosh(s) G1 + (sinh(s) / s) L G2],  L = ln(2 / z),  s = mu L,
          every term carried times exp(-s) here, so a tiny z overflows nothing. Six terms: the seventh is below
          float32's last place at z = 1.
  z >= 1  Steed's evaluation of the second continued fraction, to the first term that no longer moves the sum. Its
          sum S = 1 + sum_i q_i h_i has positive terms only; r_i = C_i Q_i (Temme's names) steps by
          r_{i+1} = (i b_i r_i - |a_i| r_{i-1}) / (i (i + 1)), one quotient and no factorial: C_i alone passes float32's
          range at the thirty-fifth term, which z near 1 can reach.
G1 = (1/Gamma(1-mu) - 1/Gamma(1+mu)) / (2 mu) and G2 = (1/Gamma(1-mu) + 1/Gamma(1+mu)) / 2 are the odd and the even
part of 1/Gamma(1 + mu)'s power series (Abramowitz and Stegun 6.1.34), read off its coefficients: no difference is taken
at a small mu. They depend on the order alone: `bessel_k_order` makes them once, on the host, in float64.

THE SWITCH is at z = 1, not at the double-precision codes' 2. The series' first term is e^-z's partial sum: at
mu = +-1/2 it is 1 - z times the scale of an answer e^-z, so near z = 2 the terms cancel to a seventh of the largest
and the answer loses three bits whatever the term count, while below 1 no term exceeds about twice the answer. The
fraction loses nothing at any z (S is 1 plus a sum of positive terms below 0.1 from z = 1 on, kept apart from the 1);
it takes some thirty-five steps at z = 1, twenty at 2 and fewer above.

ACCURACY (float32), by construction: a few units in the last place, 3e-7 relative at worst, near z = 1 on the series'
side at mu = +-1/2. Products `identical_mul`, quotients `identical_div`, one rounding a multiply-add; no vendor math
call. No GPU import."""
from checks.numerics import (
    ftz, identical_div, identical_exp, identical_log, identical_mul, identical_mul64, identical_mul_add, identical_sqrt,
)

#: the series below, the continued fraction from here
comptime BESSEL_K_SPLIT = Float32(1.0)
comptime _SERIES_TERMS = 6
#: the fraction stops by itself (module note THE SWITCH); this only bounds the loop
comptime _FRACTION_STEPS = 64
comptime _HALF_PI = Float32(1.5707963267948966)
#: 2^-27: the terms fall by about a quarter a step or faster where they reach it, so all that follow add less than half
#: a unit in the last place of a sum that is at least 1
comptime _FRACTION_EPS = Float32(7.450580596923828e-09)


@fieldwise_init
struct BesselKOrder(ImplicitlyCopyable, Movable):
    """What the starting order mu fixes (`bessel_k_order`), rounded once to float32."""
    var mu: Float32
    var g1: Float32
    var g2: Float32
    var gamma_plus: Float32  # Gamma(1 + mu)
    var gamma_minus: Float32  # Gamma(1 - mu)


def rgamma1p_parts(mu: Float64) -> SIMD[DType.float64, 2]:
    """(even, odd) with 1 / Gamma(1 + mu) = even + mu odd and 1 / Gamma(1 - mu) = even - mu odd, |mu| <= 1/2. Host,
    once per order; every product is pinned, so x86-64 and Arm give the same words."""
    var a: List[Float64] = [
        1.0, 0.5772156649015329, -0.6558780715202538, -0.0420026350340952, 0.1665386113822915, -0.0421977345555443,
        -0.0096219715278770, 0.0072189432466630, -0.0011651675918591, -0.0002152416741149, 0.0001280502823882,
        -0.0000201348547807, -0.0000012504934821, 0.0000011330272320, -0.0000002056338417, 0.0000000061160950,
        0.0000000050020075, -0.0000000011812746, 0.0000000001043427, 0.0000000000077823, -0.0000000000036968,
        0.0000000000005100,
    ]
    var square = identical_mul64(mu, mu)
    var even = 0.0
    var odd = 0.0
    for k in range(len(a) // 2 - 1, -1, -1):  # small-loop(the series' coefficients, once per order)
        even = identical_mul64(even, square) + a[2 * k]
        odd = identical_mul64(odd, square) + a[2 * k + 1]
    return SIMD[DType.float64, 2](even, odd)


def bessel_k_order(mu: Float64) -> BesselKOrder:
    """The starting order's constants, |mu| <= 1/2."""
    var parts = rgamma1p_parts(mu)
    var slope = identical_mul64(mu, parts[1])
    return BesselKOrder(Float32(mu), Float32(-parts[1]), Float32(parts[0]), Float32(1.0 / (parts[0] + slope)),
                        Float32(1.0 / (parts[0] - slope)))


@always_inline
def _series(z: Float32, o: BesselKOrder) -> SIMD[DType.float32, 4]:
    var mu = o.mu
    var level = ftz(identical_log(ftz(identical_div(Float32(2.0), z))))
    var twice = ftz(identical_mul(ftz(identical_mul(Float32(2.0), mu)), level))
    var fall = ftz(identical_exp(-twice))  # exp(-2 s)
    # exp(-s) sinh(s) / s = (1 - exp(-u)) / u at u = 2 s; near 0 its series, where the difference would cancel
    var ratio: Float32
    if abs(twice) < Float32(0.5):
        ratio = Float32(-2.4801587301587302e-05)
        ratio = ftz(identical_mul_add(ratio, twice, Float32(1.9841269841269841e-04)))
        ratio = ftz(identical_mul_add(ratio, twice, Float32(-1.3888888888888889e-03)))
        ratio = ftz(identical_mul_add(ratio, twice, Float32(8.3333333333333333e-03)))
        ratio = ftz(identical_mul_add(ratio, twice, Float32(-4.1666666666666664e-02)))
        ratio = ftz(identical_mul_add(ratio, twice, Float32(1.6666666666666666e-01)))
        ratio = ftz(identical_mul_add(ratio, twice, Float32(-0.5)))
        ratio = ftz(identical_mul_add(ratio, twice, Float32(1.0)))
    else:
        ratio = ftz(identical_div(ftz(Float32(1.0) - fall), twice))
    var cosh = ftz(identical_mul(Float32(0.5), ftz(Float32(1.0) + fall)))
    var reflect = ftz(identical_mul(o.gamma_plus, o.gamma_minus))
    var tail = ftz(identical_mul(ftz(identical_mul(ratio, level)), o.g2))
    var f = ftz(identical_mul(reflect, ftz(identical_mul_add(o.g1, cosh, tail))))
    var p = ftz(identical_mul(Float32(0.5), o.gamma_plus))
    var q = ftz(identical_mul(ftz(identical_mul(Float32(0.5), o.gamma_minus)), fall))
    var quarter = ftz(identical_mul(Float32(0.25), ftz(identical_mul(z, z))))
    var square = ftz(identical_mul(mu, mu))
    var c = Float32(1.0)
    var low = f
    var high = p
    for k in range(1, _SERIES_TERMS + 1):  # small-loop(the series' terms)
        var at = Float32(k)
        f = ftz(identical_div(ftz(identical_mul_add(at, f, ftz(p + q))), ftz(Float32(k * k) - square)))
        p = ftz(identical_div(p, ftz(at - mu)))
        q = ftz(identical_div(q, ftz(at + mu)))
        c = ftz(identical_mul(c, ftz(identical_div(quarter, at))))
        low = ftz(identical_mul_add(c, f, low))
        high = ftz(identical_mul_add(c, ftz(identical_mul_add(-at, f, p)), high))
    return SIMD[DType.float32, 4](
        ftz(identical_div(low, o.gamma_plus)),
        ftz(identical_div(ftz(identical_mul(Float32(2.0), high)), o.gamma_plus)), Float32(0.0), Float32(0.0),
    )


@always_inline
def _fraction(z: Float32, o: BesselKOrder) -> SIMD[DType.float32, 4]:
    var mu = o.mu
    var first = ftz(Float32(0.25) - ftz(identical_mul(mu, mu)))
    var b = ftz(Float32(2.0) + ftz(identical_mul(Float32(2.0), z)))
    var d = ftz(identical_div(Float32(1.0), b))
    var h = d
    var step = d
    var before = Float32(0.0)  # r_{i-2} and r_{i-1} of the module note
    var last = first
    var q = first
    var a = -first
    var rest = ftz(identical_mul(q, step))  # S - 1
    for i in range(2, _FRACTION_STEPS):  # small-loop(the continued fraction's steps)
        var at = Float32(i - 1)
        var fresh = ftz(identical_mul_add(ftz(identical_mul(at, b)), last, ftz(identical_mul(a, before))))
        fresh = ftz(identical_div(fresh, Float32(i * (i - 1))))
        before = last
        last = fresh
        a = ftz(a - ftz(at + at))
        q = ftz(q + fresh)
        b = ftz(b + Float32(2.0))
        d = ftz(identical_div(Float32(1.0), ftz(identical_mul_add(a, d, b))))
        step = ftz(identical_mul(ftz(identical_mul_add(b, d, Float32(-1.0))), step))
        h = ftz(h + step)
        var term = ftz(identical_mul(q, step))
        rest = ftz(rest + term)
        if term <= _FRACTION_EPS:
            break
    var s = ftz(Float32(1.0) + rest)
    var power = ftz(identical_exp(ftz(identical_mul(mu, ftz(identical_log(ftz(identical_mul(Float32(0.5), z))))))))
    var root = ftz(identical_sqrt(ftz(identical_div(_HALF_PI, z))))
    var low = ftz(identical_div(ftz(identical_mul(power, root)), ftz(identical_mul(o.gamma_plus, s))))
    var rise = ftz(ftz(ftz(mu + Float32(0.5)) + z) - ftz(identical_mul(first, h)))
    return SIMD[DType.float32, 4](low, ftz(identical_mul(low, rise)), z, Float32(0.0))


@always_inline
def bessel_k_pair(z: Float32, o: BesselKOrder) -> SIMD[DType.float32, 4]:
    """(Q, P, e, 0) of the module note for a finite, flushed z > 0: Q and P already times exp(e)."""
    if z < BESSEL_K_SPLIT:
        return _series(z, o)
    return _fraction(z, o)
