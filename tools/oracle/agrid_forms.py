# SPDX-License-Identifier: Apache-2.0
"""CLOSED FORMS AT EXTREME PARAMETERS for tools/oracle/fill_accuracy_grid.py (lane w832c): the forms that answer in
seconds where a quadrature of the density per value did not come back in five minutes. Each states its error bound;
each is worked at the tool's two precisions like every other form, and each is held against the definition where one
can be formed (the tool test holds every one of them against mpmath's own function at a moderate parameter).

  norm_start    a start for a root in a normal-like tail (never an answer)
  temme_tail    P(a, x) and Q(a, x) at a shape past 1e4: Temme's uniform expansion (DLMF 8.12.7), its coefficients
                c_k(eta) as power series in exact rationals
  beta_cf       I_x(a, b) by its continued fraction (DLMF 8.17.22), below the law's mean
  lbk           log K_v(z): orders 0 and 1 by their series and their descending series, an order past 500 by the
                uniform expansion (DLMF 10.41.4), its polynomials U_k in exact rationals
  lbk_const     the same for a law's constant, kept, and at a large order held once against the integral
  ks2_matrix    Marsaglia, Tsang and Wang's matrix for the two-sided Kolmogorov statistic in scaled whole numbers
  nct_density   the noncentral t law's density as one sum (lane w832d: for the integral of its entropy)
  stable_sym_density   the symmetric stable law's density past alpha = 1 by its two series (the same)

Nothing here is run by a lane."""
from fractions import Fraction
from operator import mul

from mpmath import mp, mpf
from mpmath.libmp import NoConvergence

from agrid_core import NotReached, agree, auto_quad, level_digits

log, sqrt, exp = mp.log, mp.sqrt, mp.exp


def _as_mp(value):
    return mpf(value.numerator) / value.denominator


def norm_start(p):
    """About the z >= 0 whose standard normal upper tail is p (p <= 1/2), in 20 digits: where a root's bracket
    starts. Above 1/100 the inverse error function; below, z^2 = -2 log p - 2 log z - log(2 pi) taken four times."""
    p = mpf(p)
    if 2 * p >= 1:
        return mpf(0)
    with mp.workdps(20):
        if 100 * p > 1:
            return +(sqrt(2) * mp.erfinv(1 - 2 * p))
        size = -2 * log(p)
        z = sqrt(size)
        for _ in range(4):
            z = sqrt(size - 2 * log(z) - log(2 * mp.pi))
        return +z


# ---- the incomplete gamma function at a large shape: Temme's uniform expansion ---------------------------------------
#: c_0 .. c_TEMME_K, the last of them to the power TEMME_N of eta (each earlier one two powers longer). The c_k grow
#: like (2k)! / (2 pi)^(2k): at a = 1e4 the terms fall below 1e-92 of the sum at k = 35
TEMME_K, TEMME_N = 40, 120
#: |eta| up to which the power series are used (their radius is 2 sqrt(pi) = 3.54: (0.3 / 3.54)^90 is 1e-96)
TEMME_ETA = mpf(3) / 10
_TEMME = {}


def _temme_series():
    """The coefficients of c_k(eta) = sum_n d[k][n] eta^n, exact. With mu = lambda - 1 and eta^2 / 2 = mu - log(1 + mu):
      mu = eta + eta^2 / 3 + eta^3 / 36 - ..      from mu mu' = eta (1 + mu): (m + 1) a_m = a_(m-1) - sum_(i=2..m-1)
                                                  (m + 1 - i) a_i a_(m+1-i)
      1 / mu = 1 / eta + r_1 + r_2 eta + ..       the reciprocal series of mu / eta
      c_0 = 1 / mu - 1 / eta                      (DLMF 8.12.9)
      c_k = c_(k-1)' / eta + gamma_k / mu         (DLMF 8.12.10); c_k has no pole at 0, which gives gamma_k: it is
                                                  minus the coefficient of eta in c_(k-1) (-1/12, 1/288, ..: the
                                                  coefficients of 1 / Gamma*(a))
    so d[k][n] = (n + 2) d[k-1][n+2] - d[k-1][1] r_(n+1). (c_0 = -1/3 + eta/12 - 2 eta^2/135 .., c_1(0) = -1/540.)"""
    if "d" not in _TEMME:
        top = TEMME_N + 2 * TEMME_K + 2
        a = [Fraction(0), Fraction(1)]
        for m in range(2, top + 1):
            cross = sum((m + 1 - i) * a[i] * a[m + 1 - i] for i in range(2, m))
            a.append((a[m - 1] - cross) / (m + 1))
        g = a[1:]  # mu / eta
        r = [Fraction(1)]
        for n in range(1, top):
            r.append(-sum(g[i] * r[n - i] for i in range(1, n + 1)))
        rows = [r[1:TEMME_N + 2 * TEMME_K + 1]]
        for k in range(1, TEMME_K + 1):
            last = rows[-1]
            rows.append([(n + 2) * last[n + 2] - last[1] * r[n + 1] for n in range(len(last) - 2)])
        _TEMME["d"] = rows
    return _TEMME["d"]


def _temme_rows():
    key = ("mp", mp.prec)
    if key not in _TEMME:
        if len(_TEMME) > 6:  # a few precisions' tables at a time (`stable` goes between two of them)
            for old in [k for k in _TEMME if k != "d"]:
                del _TEMME[old]
        _TEMME[key] = [[_as_mp(v) for v in row] for row in _temme_series()]
    return _TEMME[key]


def temme_tail(a, x, upper, erfc=None):
    """P(a, x), or Q(a, x) with `upper`, at a large a (DLMF 8.12.7):
        Q = erfc(eta sqrt(a/2)) / 2 + R,   P = erfc(-eta sqrt(a/2)) / 2 - R,
        R = exp(-a eta^2 / 2) / sqrt(2 pi a) sum_k c_k(eta) a^-k,   eta^2 / 2 = mu - log(1 + mu), mu = x / a - 1,
    eta with the sign of mu. Neither tail is a difference of near numbers on its small side. THE ERROR BOUND: the
    sum over k is asymptotic in a, its error below the first term left out; it is ended at two successive terms
    below 10^-(the working's digits + 12) of it (at a = 1e4 that is k = 35). Each c_k(eta) is its power series,
    ended the same way inside |eta| <= 0.3. None: eta is beyond that, or a sum did not end in its table (the
    caller integrates the density there)."""
    erfc = erfc or mp.erfc
    digits = level_digits() + 12
    with mp.workdps(mp.dps + 15 + int(max(mp.mag(a), 0) * mpf("0.30103"))):
        mu = (x - a) / a
        if mu == 0:
            half = eta = mpf(0)
        else:
            lost = max(0, -int(mp.mag(mu) * mpf("0.30103")))  # mu - log1p(mu) is of the size mu^2
            with mp.workdps(mp.dps + 2 * lost + 10):
                half = mu - mp.log1p(mu)
                eta = sqrt(2 * half) * mp.sign(mu)
            half, eta = +half, +eta
        if abs(eta) > TEMME_ETA:
            return None
        floor_ = mpf(10) ** -digits
        total, quiet, scale = mpf(0), 0, mpf(1)
        for row in _temme_rows():
            ck, power, calm = mpf(0), mpf(1), 0
            for coefficient in row:
                piece = coefficient * power
                ck += piece
                calm = calm + 1 if abs(piece) <= floor_ * abs(ck) else 0
                if calm >= 2 or power == 0:
                    break
                power *= eta
            else:
                return None  # a coefficient's power series did not end in its table: the caller integrates
            term = ck * scale
            total += term
            quiet = quiet + 1 if abs(term) <= floor_ * abs(total) else 0
            if quiet >= 2:
                break
            scale /= a
        else:
            return None  # the digits asked are beyond the expansion at this a: the caller integrates
        rest = exp(-a * half) / sqrt(2 * mp.pi * a) * total
        arg = eta * sqrt(a / 2)
        return +(erfc(arg) / 2 + rest if upper else erfc(-arg) / 2 - rest)


# ---- the incomplete beta function by its continued fraction ---------------------------------------------------------
CF_CAP = 4_000_000


def beta_cf(a, b, x, xc):
    """I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) 1 / (1 + d_1 / (1 + d_2 / (1 + ..))) (DLMF 8.17.22),
    d_2m = m (b - m) x / ((a + 2m - 1) (a + 2m)), d_(2m+1) = -(a + m) (a + b + m) x / ((a + 2m) (a + 2m + 1)), by
    Lentz' products, xc = 1 - x given in a form of its own. For x <= (a + 1) / (a + b + 2) (the caller's side of the
    law's mean), where it converges fast: some sqrt(max(a, b)) steps at worst, a few where one shape is small. It is
    ended at a factor within 2^-(prec + 8) of 1; a convergent fraction's error is then of that size."""
    floor_ = mpf(2) ** -(mp.prec + 8)
    tiny = mpf(2) ** -(8 * mp.prec)
    qab, qap, qam = a + b, a + 1, a - 1
    c = mpf(1)
    d = 1 - qab * x / qap
    d = 1 / (d if d else tiny)
    h = d
    for m in range(1, CF_CAP):
        m2 = 2 * m
        step = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + step * d
        c = 1 + step / c
        d = 1 / (d if d else tiny)
        c = c if c else tiny
        h *= d * c
        step = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + step * d
        c = 1 + step / c
        d = 1 / (d if d else tiny)
        c = c if c else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1) <= floor_:
            break
    else:
        raise NotReached("the incomplete beta function's continued fraction did not end")
    lbeta = mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)
    return exp(a * log(x) + b * log(xc) - lbeta) * h / a


def beta_big(a, b, z, zc):
    """I_z(a, b) at a large shape, zc = 1 - z: the continued fraction on the side of the mean z is on, the other
    side 1 less it (a caller who wants the small upper tail asks I_zc(b, a) and gets the fraction itself)."""
    if z <= 0:
        return mpf(0)
    if zc <= 0:
        return mpf(1)
    with mp.workdps(mp.dps + 12 + int(max(mp.mag(a), mp.mag(b), 0) * mpf("0.30103"))):
        if z * (a + b + 2) <= a + 1:
            return +beta_cf(a, b, z, zc)
        return +(1 - beta_cf(b, a, zc, z))


# ---- log K_v(z) -----------------------------------------------------------------------------------------------------
#: an order from here on takes the uniform expansion
BK_BIG = 500
_UK, _BK = {}, {}


def _uk_polys(count):
    """U_0 .. U_(count-1) of DLMF 10.41.9 as coefficient lists in p, exact: U_0 = 1,
    U_(k+1)(p) = p^2 (1 - p^2) U_k'(p) / 2 + (1/8) int_0^p (1 - 5 t^2) U_k(t) dt   (U_1 = (3p - 5p^3) / 24)."""
    polys = _UK.setdefault("exact", [[Fraction(1)]])
    while len(polys) < count:
        u = polys[-1]
        new = [Fraction(0)] * (len(u) + 3)
        for i, coefficient in enumerate(u):
            if i:  # p^2 (1 - p^2) i c p^(i-1) / 2
                new[i + 1] += coefficient * i / 2
                new[i + 3] -= coefficient * i / 2
            new[i + 1] += coefficient / (8 * (i + 1))  # int c t^i
            new[i + 3] -= 5 * coefficient / (8 * (i + 3))  # int -5 c t^(i+2)
        polys.append(new)
    return polys


def _uk_mp(k):
    """U_k's coefficients as mp numbers of the context's precision, kept (a law's tail asks for them at every
    point of an integral)."""
    key = ("mp", mp.prec)
    if key not in _UK:
        if len(_UK) > 6:
            for old in [name for name in _UK if name != "exact"]:
                del _UK[old]
        _UK[key] = {}
    table = _UK[key]
    if k not in table:
        table[k] = [_as_mp(v) for v in _uk_polys(k + 1)[k]]
    return table[k]


def _lbk_uniform(v, z, scaled=False):
    """log K_v(z) at a large order v, any z > 0 (DLMF 10.41.4, uniform in z / v):
        K_v(v t) ~ sqrt(pi / (2v)) e^(-v eta) (1 + t^2)^(-1/4) sum_k (-1)^k U_k(p) / v^k,
        p = (1 + t^2)^(-1/2), eta = sqrt(1 + t^2) + log(t / (1 + sqrt(1 + t^2))).
    THE ERROR BOUND: asymptotic in v, the error below the first term left out; ended at two successive terms below
    10^-(the working's digits + 12) of the sum (v = 1000: some forty terms), not reached where the terms rise first.
    `scaled`: log(K_v(z) e^z), the exponent z - v sqrt(1 + t^2) formed as -v^2 / (v sqrt(1 + t^2) + z)."""
    digits = level_digits() + 12
    with mp.workdps(mp.dps + 15 + int(max(mp.mag(v), 0) * mpf("0.30103"))):
        t = z / v
        root = sqrt(1 + t * t)
        p = 1 / root
        bend = v * log(t / (1 + root))
        exponent = -v * v / (v * root + z) - bend if scaled else -v * root - bend
        floor_ = mpf(10) ** -digits
        total, scale, quiet, last, before = mpf(0), mpf(1), 0, None, None
        for k in range(120):
            value = mpf(0)
            for coefficient in reversed(_uk_mp(k)):
                value = value * p + coefficient
            term = (-1) ** k * value * scale
            # The terms rise when one is above BOTH of the two before it. Above the one before alone is not a
            # rise: U_k has zeros in p (U_1 at p^2 = 3/5, which is z = 0.8165 v), the term beside one is as small
            # as it likes and the next is its ordinary size (genhyperbolic at p = 1e6: every quantile's root
            # walked through z = 0.8165 v and ended 'its terms rise before they are small', lane w832d).
            if last is not None and abs(term) > last and abs(term) > floor_ * abs(total) and (
                    before is None or abs(term) > before):
                raise NotReached("the uniform expansion of K_v: its terms rise before they are small (order %s)"
                                 % mp.nstr(v, 8))
            total += term
            quiet = quiet + 1 if abs(term) <= floor_ * abs(total) else 0
            if quiet >= 2:
                break
            if term:
                before, last = last, abs(term)
            scale /= v
        else:
            raise NotReached("the uniform expansion of K_v did not end")
        return +(log(mp.pi / (2 * v)) / 2 + exponent - log(root) / 2 + log(total))


def _lbk_far(v, z, scaled=False):
    """log K_v(z) by the descending series sqrt(pi / (2z)) e^-z sum_k a_k(v) / z^k, a_k = a_(k-1) (4 v^2 - (2k-1)^2)
    / (8k) (DLMF 10.40.2): its error is below the first term left out; the caller gives a z past 1.3 times the
    digits wanted and past 2 v^2, where the smallest term (near k = 2z, of the size e^(-2z)) is below them. None:
    the terms rose first. `scaled`: log(K_v(z) e^z), without the -z."""
    floor_ = mpf(10) ** -(level_digits() + 12)
    total = term = mpf(1)
    for k in range(1, 100000):
        new = term * (4 * v * v - (2 * k - 1) ** 2) / (8 * k * z)
        if abs(new) > abs(term) and abs(new) > floor_:
            return None
        term = new
        total += term
        if abs(term) <= floor_ * abs(total):
            return log(mp.pi / (2 * z)) / 2 + log(total) - (0 if scaled else z)
    return None


def _bk01(order, z):
    """K_0(z) and K_1(z) by their ascending series (DLMF 10.31.1, 10.31.2), H_k the harmonic numbers:
        K_0 = -(log(z/2) + gamma) I_0 + sum_(k>=1) H_k (z^2/4)^k / k!^2,
        K_1 = 1/z + log(z/2) I_1 - (z/4) sum_(k>=0) (H_k + H_(k+1) - 2 gamma) (z^2/4)^k / (k! (k+1)!).
    The terms rise to about e^z and the value is about e^-z: the working is 2 z / log 2 bits wider, so nothing of the
    answer is lost (mpmath's own K at a whole order is a limit in the order, some milliseconds a value; a tail of a
    law of this family asks for ten thousand of them)."""
    with mp.workprec(mp.prec + int(mpf("2.89") * z) + 40):
        floor_ = mpf(2) ** -(mp.prec + 8)
        q = z * z / 4
        if order == 0:
            term, harmonic, plain, weighted = mpf(1), mpf(0), mpf(1), mpf(0)
            for k in range(1, 1000000):
                term = term * q / (k * k)
                harmonic += mpf(1) / k
                plain += term
                weighted += term * harmonic
                if k > z and term * (harmonic + 2) <= floor_ * plain:
                    break
            return +(-(log(z / 2) + mp.euler) * plain + weighted)
        term, harmonic, plain = mpf(1), mpf(0), mpf(1)
        weighted = term * (1 - 2 * mp.euler)  # k = 0: H_0 + H_1 - 2 gamma
        for k in range(1, 1000000):
            term = term * q / (k * (k + 1))
            harmonic += mpf(1) / k
            plain += term
            weighted += term * (2 * harmonic + mpf(1) / (k + 1) - 2 * mp.euler)
            if k > z and term * (2 * harmonic + 4) <= floor_ * plain:
                break
        return +(1 / z + log(z / 2) * (z / 2) * plain - z / 4 * weighted)


def lbk_integral(v, z):
    """log K_v(z) from K_v(z) = int_0^inf exp(-z cosh t) cosh(v t) dt (DLMF 10.32.9), an integral of one sign with one
    peak (at sinh t = v / z), taken over its own peak: the definition the expansions are held against."""
    v = abs(v)
    peak = mp.asinh(v / z)
    top = -z * mp.cosh(peak) + v * peak

    def h(t):
        if mp.mag(t) > 20:
            return mpf(0)
        size = -z * mp.cosh(t) + v * t - top
        if size < -mpf(2) ** 3000:
            return mpf(0)
        return exp(size) * (1 + exp(-2 * v * t)) / 2

    return top + log(auto_quad(h, 0, mp.inf, hints=[peak] if peak else []))


def lbk(v, z, scaled=False):
    """log K_v(z), z > 0: the order's own form (the module's note); a general small order by mpmath's function, or
    by the integral where that gives up. `scaled`: log(K_v(z) e^z), for a density that multiplies K by an
    exponential of nearly +z (genhyperbolic's e^(b x) K(a sqrt(1 + x^2)) at b = a: the two exponents are joined by
    the caller without a difference, and the forms of a large z never form the -z)."""
    v = abs(v)
    if v >= BK_BIG:
        return _lbk_uniform(v, z, scaled)
    if z >= mpf("1.3") * (level_digits() + 12) + 5 + 2 * v * v:
        far = _lbk_far(v, z, scaled)
        if far is not None:
            return far
    back = z if scaled else 0  # below that z the value is no smaller than e^-z of an ordinary size: nothing is lost
    if v == 0 or v == 1:
        return log(_bk01(int(v), z)) + back
    if 2 * v == 1:
        return log(mp.pi / (2 * z)) / 2 - (0 if scaled else z)
    try:
        return log(mp.besselk(v, z)) + back
    except (NoConvergence, ValueError):
        return lbk_integral(v, z) + back


def lbk_const(v, z):
    """log K_v(z) for a law's constant: kept for the precision it was formed at, and at an order of the uniform
    expansion held ONCE, at 30 digits, against the integral (a wrong polynomial would move every value of the law)."""
    key = (mpf(v), mpf(z), mp.prec)
    if key not in _BK:
        if abs(v) >= BK_BIG:
            held = ("held", mpf(v), mpf(z))
            if held not in _BK:
                with mp.workdps(30):
                    first, second = _lbk_uniform(abs(v), z), lbk_integral(v, z)
                    if not agree(first, second, 1e-20, scale=1):
                        raise NotReached("the uniform expansion of log K_v(z) (%s) misses its integral (%s) at "
                                         "v = %s, z = %s" % (mp.nstr(first, 25), mp.nstr(second, 25),
                                                             mp.nstr(v, 10), mp.nstr(z, 10)))
                _BK[held] = True
        _BK[key] = lbk(v, z)
    return _BK[key]


# ---- the two-sided Kolmogorov statistic ------------------------------------------------------------------------------
def ks2_matrix(d, n, want):
    """Marsaglia, Tsang and Wang's form of Durbin's matrix: P(D_n < d) = n! / n^n (H^n)[k-1][k-1], k = floor(n d) + 1,
    H of m = 2k - 1 rows in h = k - n d; (P, dP/dd) (the slope 0 without `want`). H^n e is n products of the matrix
    and a vector, never a matrix power. THE ARITHMETIC (lane w832c: n m^2 / 2 products of mp numbers were 300 s at
    n = 1000, d = 0.2): H's entries are not negative, so the products are of whole numbers scaled by 2^B,
    B = the context's bits + 64 + 3 bits(m) + bits(n), the vector brought back to that scale after each step with
    its power of 2 kept aside. Each entry is rounded down by less than 2^-B of the vector's largest, so the answer
    by less than n m 2^-B of the vector's largest entries along the way: the guard bits are for that, and the two
    workings (two values of B) must agree. The slope's vector (of both signs) rides in the same scale."""
    n = int(n)
    nd = n * d
    k = int(mp.floor(nd)) + 1
    m = 2 * k - 1
    bits = mp.prec + 64 + 3 * m.bit_length() + n.bit_length()
    with mp.workprec(bits + 40):
        h = k - nd
        plus = max(mpf(0), 2 * h - 1)

        def scaled(t):
            return int(mp.floor(mp.ldexp(t, bits)))

        one = 1 << bits
        inv, hp, pp = [one], [one], [one]  # 1 / s!, h^s / s!, plus^s / s!, each times 2^B
        power_h, power_p, fact = mpf(1), mpf(1), mpf(1)
        for s in range(1, m + 1):
            fact *= s
            power_h *= h
            power_p *= plus
            inv.append(scaled(1 / fact))
            hp.append(scaled(power_h / fact))
            pp.append(scaled(power_p / fact))
        rows = []
        for i in range(m):
            row = [inv[i - j + 1] for j in range(min(i + 2, m))]
            row[0] -= hp[i + 1]
            rows.append(row)
        for j in range(m):
            rows[m - 1][j] -= hp[m - j]
        rows[m - 1][0] += pp[m]
        first_d = [-hp[i] for i in range(m)]
        last_d = [-hp[m - j - 1] for j in range(m)]
        corner_d = first_d[m - 1] + last_d[0] + (2 * pp[m - 1] if (m > 1 or plus > 0) else 0)
        v = [0] * m
        v[k - 1] = one
        dv = [0] * m
        shift = 0  # the vectors stand for v 2^(shift - B)
        for _ in range(n):
            new = [sum(map(mul, row, v)) >> bits for row in rows]
            if want:
                newd = [(sum(map(mul, row, dv)) + first_d[i] * v[0]) >> bits for i, row in enumerate(rows)]
                newd[m - 1] += (sum(map(mul, last_d[1:], v[1:])) + (corner_d - first_d[m - 1]) * v[0]) >> bits
                dv = newd
            v = new
            size = max(v).bit_length()
            if size == 0:
                raise NotReached("the Kolmogorov matrix's vector fell below its scale")
            move = size - bits
            if move > 16:
                v = [value >> move for value in v]
                dv = [value >> move for value in dv]
                shift += move
            elif move < -16:
                v = [value << -move for value in v]
                dv = [value << -move for value in dv]
                shift += move
        scale = exp(mp.loggamma(n + 1) - n * log(n))
        value = mp.ldexp(mpf(v[k - 1]), shift - bits) * scale
        slope = -n * mp.ldexp(mpf(dv[k - 1]), shift - bits) * scale
        return +value, +slope


# ---- densities as sums, for the integrals of an entropy (lane w832d) --------------------------------------------------
# A law whose density is itself an integral (nct's mean over the chi law, a stable law's inversion integral) had its
# entropy as an integral of integrals: some 3000 densities, each a quadrature, and no unit came back in five minutes.
# Each density below is ONE sum, held against the law's own integral by the tool test.
def nct_density(x, df, nc):
    """The noncentral t law's density. X = (Y + c) / s, s = sqrt(V / k) with the density 2 (k/2)^(k/2) / Gamma(k/2)
    s^(k-1) exp(-k s^2 / 2), so f(x) = int_0^inf s phi(x s - c) p(s) ds; with r^2 = k + x^2, t = r s and
    z = -x c / r the exponent is -(t + z)^2 / 2 - c^2 k / (2 r^2):
        f(x) = 2 (k/2)^(k/2) / (Gamma(k/2) sqrt(2 pi)) r^(-k-1) exp(-c^2 k / (2 r^2) - z^2 / 2)
               sum_(j>=0) (-z)^j / j! 2^((k+j-1)/2) Gamma((k+j+1)/2),
    the sum of exp(-z t) term by term (it converges for every z; T_(j+2) = T_j z^2 (k+j+1) / ((j+1)(j+2))). THE
    REGIME: every x, df > 0 and nc. For z > 0 (x and c of opposite signs) the terms alternate and the sum is
    e^(-z^2) of its largest partial sums: the working is z^2 / log 2 bits wider, so nothing of the answer is lost
    (|z| <= |c|). The sum is ended past j = z^2 at a pair of terms below 2^-prec of it. At c = 0 it is Student's
    density; at x = 0 it is Student's density at 0 times exp(-c^2 / 2) (the tool test's two closed values)."""
    r2 = df + x * x
    z = -x * nc / sqrt(r2)
    lost = int(mpf("1.4427") * z * z) if z > 0 else 0
    with mp.workprec(mp.prec + lost + 40):
        z2 = z * z
        even_term = exp((df - 1) / 2 * log(2) + mp.loggamma((df + 1) / 2))
        odd_term = -z * exp(df / 2 * log(2) + mp.loggamma((df + 2) / 2))
        even, odd = even_term, odd_term
        floor_ = mpf(2) ** -mp.prec
        for j in range(0, 4_000_000, 2):
            even_term = even_term * z2 * (df + j + 1) / ((j + 1) * (j + 2))
            odd_term = odd_term * z2 * (df + j + 2) / ((j + 2) * (j + 3))
            even += even_term
            odd += odd_term
            if j > z2 and even_term + abs(odd_term) <= floor_ * even:
                break
        else:
            raise NotReached("the noncentral t density's sum did not end")
        lead = (log(2) + df / 2 * log(df / 2) - mp.loggamma(df / 2) - log(2 * mp.pi) / 2 - (df + 1) / 2 * log(r2)
                - nc * nc * df / (2 * r2) - z2 / 2)
        return +(exp(lead) * (even + odd))


def stable_sym_density(x, alpha):
    """The symmetric stable law's density, characteristic function exp(-|t|^alpha), 1 <= alpha <= 2:
        f(x) = (1 / pi) int_0^inf exp(-t^alpha) cos(x t) dt.
    Far out (Bergstrom's series, asymptotic for alpha > 1; at alpha = 1 it converges to Cauchy's law for |x| > 1):
        f(x) ~ (1 / pi) sum_(k>=1) (-1)^(k+1) Gamma(alpha k + 1) / k! sin(pi alpha k / 2) |x|^(-alpha k - 1),
    its error below the first term left out; it is ended at a term whose size (without the sine, which has zeros)
    is below 10^-(the working's digits + 12) of the sum, and given up where the sizes rise first: at alpha = 3/2 it
    serves from |x| = 12 on. Nearer (the cosine's series term by term, convergent for every x at alpha > 1):
        f(x) = 1 / (pi alpha) sum_(k>=0) (-1)^k Gamma((2k+1) / alpha) / (2k)! x^(2k),
    whose terms rise to e^M before they fall; M is found beforehand in binary64 and the working is M / log 2 bits
    wider (and by the bits of 1 / f), so the sum keeps the working's digits. At alpha = 2 it is the normal law of
    variance 2, exp(-x^2 / 4) / (2 sqrt(pi)); at alpha = 1 the far series is 1 / (pi (1 + x^2)) (the tool test's two
    closed values)."""
    import math
    x = abs(x)
    floor_ = mpf(10) ** -(level_digits() + 12)
    if x > 1 and alpha < 2:
        with mp.workdps(mp.dps + 20):
            total, last, lx = mpf(0), None, log(x)
            for k in range(1, 4000):
                size = exp(mp.loggamma(alpha * k + 1) - mp.loggamma(k + 1) - (alpha * k + 1) * lx)
                if last is not None and size > last and size > floor_ * abs(total):
                    break  # the sizes rise before they are small: the convergent series below
                total += (-1) ** (k + 1) * size * mp.sinpi(alpha * k / 2)
                if total and size <= floor_ * abs(total):
                    return +(total / mp.pi)
                last = size
    if not alpha > 1:
        raise NotReached("the symmetric stable law's density near 0 is written for alpha > 1")
    fa, fx = float(alpha), float(x)
    top, k = -math.inf, 0
    drop = 2.31 * (mp.dps + 40)
    while x:  # the largest term's logarithm, in binary64 (a size for the working, not a value)
        size = math.lgamma((2 * k + 1) / fa) - math.lgamma(2 * k + 1) + 2 * k * math.log(fx)
        top = max(top, size)
        if k > 8 and size < top - drop:
            break
        k += 1
        if k > 2_000_000:
            raise NotReached("the symmetric stable law's convergent series is too long at this x")
    top = max(top, 0.0)
    lost = int((top + fx * fx / 4 + (fa + 1) * math.log(max(fx, 1.0)) + 3) / math.log(2))
    if lost > 200_000:
        raise NotReached("the symmetric stable law's convergent series loses %d bits at this x" % lost)
    with mp.workprec(mp.prec + lost + 40):
        total, x2, power, small = mpf(0), x * x, mpf(1), mpf(2) ** -(mp.prec - 8)
        for j in range(0, 2_000_000):
            term = exp(mp.loggamma((2 * j + 1) / alpha) - mp.loggamma(2 * j + 1)) * power
            total += -term if j % 2 else term
            if j > 8 and term <= small * abs(total) and j >= k:
                break
            if j >= k and term <= small:
                break
            power *= x2
        return +(total / (mp.pi * alpha))
