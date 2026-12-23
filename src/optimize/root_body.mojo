# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The roots of a function of ONE variable (lane w730), written ONCE: scipy.optimize's bracketing methods (bisect,
brentq, brenth, ridder: scipy/optimize/Zeros/*.c) and its open ones (newton, halley, secant: `_zeros_py.py` `newton`),
statement for statement. optimize.root_scalar, brentq, bisect and newton (optimize/scalar_fn_entry.mojo) run them.

THE FUNCTION is any `OptScalarFn` (optimize/scalar_body.mojo); the open methods take an `OptSlopeFn`, whose `eval`
gives the value, the slope and (Halley's) the second derivative of one point.

THE PINNED DECISIONS:
  R1 every product `_nd_mul`, every sum and difference one flushed IEEE operation, in the order written here.
  R2 a sign test reads the sign of the value, as scipy's signbit; an exactly zero value has returned before.
  R3 FLOAT32'S RESOLUTION: a relative tolerance under ROOT_RTOL_MIN (four spacings, 2^-21) is that: scipy's own
     smallest allowed rtol is the same multiple of float64's epsilon. A smaller one asks for a bracket narrower than
     two neighbouring float32 values.
  R4 ridder's quotient fm dm / sqrt(fm^2 - fa fb) is formed on the three values divided by the largest of them, so
     that small values do not underflow; the tolerance's |xn| is an absolute value (scipy's `rtol * xn` is negative
     for a negative root).
No allocation, no module state: the caller's words r (RR_*) hold the result.
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_nan
from optimize.linalg_body import PF, opt_abs, opt_is_nan, opt_max, opt_min, opt_sqrt
from optimize.scalar_body import OptScalarFn

# ---- the result words
comptime RR_X = 0
comptime RR_IT = 1
comptime RR_CALLS = 2
comptime RR_FLAG = 3
comptime RR_NOTE = 4  # why a method stopped without converging (RN_*)
comptime RR_AUX = 5   # RN_SECANT: the points' distance
comptime RR_LEN = 6

# ---- the flags (scipy's _ECONVERGED, _ESIGNERR, _ECONVERR, _EVALUEERR)
comptime RF_CONVERGED = 0
comptime RF_SIGN = -1
comptime RF_LIMIT = -2
comptime RF_VALUE = -3

comptime RN_NONE = 0
comptime RN_ZERO_SLOPE = 1
comptime RN_SECANT = 2

# ---- the bracketing methods
comptime ROOT_BISECT = 0
comptime ROOT_BRENTQ = 1
comptime ROOT_BRENTH = 2
comptime ROOT_RIDDER = 3
# ---- the open methods
comptime ROOT_NEWTON = 4
comptime ROOT_SECANT = 5
comptime ROOT_HALLEY = 6

comptime ROOT_RTOL_MIN = Float32(4.76837158203125e-07)  # 2^-21 (R3)
comptime _SECANT_EPS = Float32(1.0e-4)  # scipy's offset of the second start


trait OptSlopeFn(OptScalarFn):
    """A function of one float32 variable with its derivatives."""

    def eval(self, t: Float32, dst: PF): ...


@always_inline
def _put(r: PF, x: Float32, it: Int, calls: Int, flag: Int):
    r[RR_X] = x
    r[RR_IT] = Float32(it)
    r[RR_CALLS] = Float32(calls)
    r[RR_FLAG] = Float32(flag)


@always_inline
def _negative(x: Float32) -> Bool:
    return x < Float32(0)


@always_inline
def _start[F: OptScalarFn](fun: F, a: Float32, b: Float32, r: PF, mut fa: Float32, mut fb: Float32) -> Bool:
    """f at both ends; True when the call is over: an end is a root, a value is NaN, or the signs agree."""
    r[RR_NOTE] = Float32(RN_NONE)
    r[RR_AUX] = Float32(0)
    fa = fun.at(a)
    if opt_is_nan(fa):
        _put(r, a, 0, 1, RF_VALUE)
        return True
    fb = fun.at(b)
    if opt_is_nan(fb):
        _put(r, b, 0, 2, RF_VALUE)
        return True
    if fa == Float32(0):
        _put(r, a, 0, 2, RF_CONVERGED)
        return True
    if fb == Float32(0):
        _put(r, b, 0, 2, RF_CONVERGED)
        return True
    if _negative(fa) == _negative(fb):
        _put(r, Float32(0), 0, 2, RF_SIGN)
        return True
    return False


def root_bisect[F: OptScalarFn](fun: F, a: Float32, b: Float32, xtol: Float32, rtol_in: Float32, maxiter: Int, r: PF):
    """Zeros/bisect.c."""
    var fa = Float32(0)
    var fb = Float32(0)
    if _start(fun, a, b, r, fa, fb):
        return
    var rtol = opt_max(rtol_in, ROOT_RTOL_MIN)
    var xa = a
    var dm = _nd_sub(b, a)
    var calls = 2
    for k in range(maxiter):  # small-loop(over the iterations: a setting)
        dm = _nd_mul(dm, Float32(0.5))
        var xm = _nd_add(xa, dm)
        var fm = fun.at(xm)
        calls += 1
        if opt_is_nan(fm):
            _put(r, xm, k + 1, calls, RF_VALUE)
            return
        if _negative(fm) == _negative(fa) and fm != Float32(0):
            xa = xm
        if fm == Float32(0) or opt_abs(dm) < _nd_add(xtol, _nd_mul(rtol, opt_abs(xm))):
            _put(r, xm, k + 1, calls, RF_CONVERGED)
            return
    _put(r, xa, maxiter, calls, RF_LIMIT)


def root_brent[F: OptScalarFn, HYPERBOLIC: Bool](fun: F, a: Float32, b: Float32, xtol: Float32, rtol_in: Float32,
                                                 maxiter: Int, r: PF):
    """Zeros/brentq.c, and with HYPERBOLIC Zeros/brenth.c (the extrapolation's formula is their one difference)."""
    var fpre = Float32(0)
    var fcur = Float32(0)
    if _start(fun, a, b, r, fpre, fcur):
        return
    var rtol = opt_max(rtol_in, ROOT_RTOL_MIN)
    var xpre = a
    var xcur = b
    var xblk = Float32(0)
    var fblk = Float32(0)
    var spre = Float32(0)
    var scur = Float32(0)
    var calls = 2
    for k in range(maxiter):  # small-loop(over the iterations: a setting)
        if fpre != Float32(0) and fcur != Float32(0) and _negative(fpre) != _negative(fcur):
            xblk = xpre
            fblk = fpre
            spre = _nd_sub(xcur, xpre)
            scur = spre
        if opt_abs(fblk) < opt_abs(fcur):
            xpre = xcur
            xcur = xblk
            xblk = xpre
            fpre = fcur
            fcur = fblk
            fblk = fpre
        var delta = _nd_mul(Float32(0.5), _nd_add(xtol, _nd_mul(rtol, opt_abs(xcur))))
        var sbis = _nd_mul(Float32(0.5), _nd_sub(xblk, xcur))
        if fcur == Float32(0) or opt_abs(sbis) < delta:
            _put(r, xcur, k + 1, calls, RF_CONVERGED)
            return
        if opt_abs(spre) > delta and opt_abs(fcur) < opt_abs(fpre):
            var stry = Float32(0)
            if xpre == xblk:  # the secant through the bracket
                stry = _nd_div(_nd_mul(-fcur, _nd_sub(xcur, xpre)), _nd_sub(fcur, fpre))
            else:  # extrapolate through three points
                var dpre = _nd_div(_nd_sub(fpre, fcur), _nd_sub(xpre, xcur))
                var dblk = _nd_div(_nd_sub(fblk, fcur), _nd_sub(xblk, xcur))
                comptime if HYPERBOLIC:
                    stry = _nd_div(_nd_mul(-fcur, _nd_sub(fblk, fpre)),
                                   _nd_sub(_nd_mul(fblk, dpre), _nd_mul(fpre, dblk)))
                else:
                    stry = _nd_div(_nd_mul(-fcur, _nd_sub(_nd_mul(fblk, dblk), _nd_mul(fpre, dpre))),
                                   _nd_mul(_nd_mul(dblk, dpre), _nd_sub(fblk, fpre)))
            if _nd_mul(Float32(2), opt_abs(stry)) < opt_min(opt_abs(spre),
                                                            _nd_sub(_nd_mul(Float32(3), opt_abs(sbis)), delta)):
                spre = scur
                scur = stry
            else:
                spre = sbis
                scur = sbis
        else:
            spre = sbis
            scur = sbis
        xpre = xcur
        fpre = fcur
        if opt_abs(scur) > delta:
            xcur = _nd_add(xcur, scur)
        else:
            xcur = _nd_add(xcur, delta if sbis > Float32(0) else -delta)
        fcur = fun.at(xcur)
        calls += 1
        if opt_is_nan(fcur):
            _put(r, xcur, k + 1, calls, RF_VALUE)
            return
    _put(r, xcur, maxiter, calls, RF_LIMIT)


def root_ridder[F: OptScalarFn](fun: F, a: Float32, b: Float32, xtol: Float32, rtol_in: Float32, maxiter: Int, r: PF):
    """Zeros/ridder.c (R4)."""
    var fa = Float32(0)
    var fb = Float32(0)
    if _start(fun, a, b, r, fa, fb):
        return
    var rtol = opt_max(rtol_in, ROOT_RTOL_MIN)
    var xa = a
    var xb = b
    var xn = Float32(0)
    var tol = _nd_add(xtol, _nd_mul(rtol, opt_min(opt_abs(xa), opt_abs(xb))))
    var calls = 2
    for k in range(maxiter):  # small-loop(over the iterations: a setting)
        var dm = _nd_mul(Float32(0.5), _nd_sub(xb, xa))
        var xm = _nd_add(xa, dm)
        var fm = fun.at(xm)
        calls += 1
        if opt_is_nan(fm):
            _put(r, xm, k + 1, calls, RF_VALUE)
            return
        var big = opt_max(opt_max(opt_abs(fa), opt_abs(fb)), opt_abs(fm))
        var ma = _nd_div(fa, big)
        var mb = _nd_div(fb, big)
        var mm = _nd_div(fm, big)
        var root = opt_sqrt(_nd_sub(_nd_mul(mm, mm), _nd_mul(ma, mb)))
        # fa and fb differ in sign, so the root is 0 only by underflow: the midpoint then
        var dn = _nd_div(_nd_mul(dm, mm), root) if root > Float32(0) else Float32(0)
        if fb < fa:
            dn = -dn
        var cap = opt_min(opt_abs(dn), _nd_sub(opt_abs(dm), _nd_mul(Float32(0.5), tol)))
        xn = _nd_sub(xm, cap if dn >= Float32(0) else -cap)
        var fn_ = fun.at(xn)
        calls += 1
        if opt_is_nan(fn_):
            _put(r, xn, k + 1, calls, RF_VALUE)
            return
        if fn_ == Float32(0):
            _put(r, xn, k + 1, calls, RF_CONVERGED)
            return
        if fm == Float32(0):
            _put(r, xm, k + 1, calls, RF_CONVERGED)
            return
        if _negative(fn_) != _negative(fm):
            xa = xn
            fa = fn_
            xb = xm
            fb = fm
        elif _negative(fn_) != _negative(fa):
            xb = xn
            fb = fn_
        else:
            xa = xn
            fa = fn_
        tol = _nd_add(xtol, _nd_mul(rtol, opt_abs(xn)))
        if opt_abs(_nd_sub(xb, xa)) < tol:
            _put(r, xn, k + 1, calls, RF_CONVERGED)
            return
    _put(r, xn, maxiter, calls, RF_LIMIT)


@always_inline
def _close(p: Float32, q: Float32, tol: Float32, rtol: Float32) -> Bool:
    """numpy's isclose(p, q, rtol, atol=tol) with R3's floor on the relative part."""
    return opt_abs(_nd_sub(p, q)) <= opt_max(_nd_add(tol, _nd_mul(rtol, opt_abs(q))),
                                             _nd_mul(ROOT_RTOL_MIN, opt_abs(q)))


def root_newton[F: OptSlopeFn, HALLEY: Bool](fun: F, x0: Float32, tol: Float32, rtol: Float32, maxiter: Int, d: PF,
                                             r: PF):
    """`newton` with fprime (and with HALLEY fprime2): d three words of the caller's (value, slope, second
    derivative). RR_CALLS counts scipy's calls: one for the value, one per derivative used."""
    r[RR_NOTE] = Float32(RN_NONE)
    r[RR_AUX] = Float32(0)
    var p0 = x0
    var calls = 0
    for k in range(maxiter):  # small-loop(over the iterations: a setting)
        fun.eval(p0, d)
        calls += 1
        if d[0] == Float32(0):
            _put(r, p0, k, calls, RF_CONVERGED)
            return
        calls += 1
        if d[1] == Float32(0):
            _put(r, p0, k + 1, calls, RF_LIMIT)
            r[RR_NOTE] = Float32(RN_ZERO_SLOPE)
            return
        var step = _nd_div(d[0], d[1])
        comptime if HALLEY:
            calls += 1
            var adj = _nd_mul(Float32(0.5), _nd_div(_nd_mul(step, d[2]), d[1]))
            if opt_abs(adj) < Float32(1):
                step = _nd_div(step, _nd_sub(Float32(1), adj))
        var p = _nd_sub(p0, step)
        if _close(p, p0, tol, rtol):
            _put(r, p, k + 1, calls, RF_CONVERGED)
            return
        p0 = p
    _put(r, p0, maxiter, calls, RF_LIMIT)


def root_secant[F: OptScalarFn](fun: F, x0: Float32, x1: Float32, has_x1: Bool, tol: Float32, rtol: Float32,
                                maxiter: Int, r: PF):
    """`newton` without fprime: the secant method from x0 and x1 (scipy's x0 (1 + 1e-4) +- 1e-4 without one)."""
    r[RR_NOTE] = Float32(RN_NONE)
    r[RR_AUX] = Float32(0)
    var p0 = x0
    var p1 = x1
    if not has_x1:
        p1 = _nd_mul(x0, Float32(1.0001))
        p1 = _nd_add(p1, _SECANT_EPS if p1 >= Float32(0) else -_SECANT_EPS)
    var q0 = fun.at(p0)
    var q1 = fun.at(p1)
    var calls = 2
    if opt_abs(q1) < opt_abs(q0):
        var tp = p0
        p0 = p1
        p1 = tp
        var tq = q0
        q0 = q1
        q1 = tq
    var p = p1
    for k in range(maxiter):  # small-loop(over the iterations: a setting)
        if q1 == q0:
            p = _nd_mul(Float32(0.5), _nd_add(p1, p0))
            _put(r, p, k + 1, calls, RF_LIMIT)
            if p1 != p0:
                r[RR_NOTE] = Float32(RN_SECANT)
                r[RR_AUX] = _nd_sub(p1, p0)
                # two points a tolerance apart with one value: float32 separates them no further (R3)
                if _close(p1, p0, tol, rtol):
                    r[RR_FLAG] = Float32(RF_CONVERGED)
                    r[RR_NOTE] = Float32(RN_NONE)
            elif q1 == Float32(0):
                r[RR_FLAG] = Float32(RF_CONVERGED)
            return
        if opt_abs(q1) > opt_abs(q0):
            var c = _nd_div(q0, q1)
            p = _nd_div(_nd_add(_nd_mul(-c, p1), p0), _nd_sub(Float32(1), c))
        else:
            var c = _nd_div(q1, q0)
            p = _nd_div(_nd_add(_nd_mul(-c, p0), p1), _nd_sub(Float32(1), c))
        if _close(p, p1, tol, rtol):
            _put(r, p, k + 1, calls, RF_CONVERGED)
            return
        p0 = p1
        q0 = q1
        p1 = p
        q1 = fun.at(p1)
        calls += 1
    _put(r, p, maxiter, calls, RF_LIMIT)


def root_bracketed[F: OptScalarFn](fun: F, method: Int, a: Float32, b: Float32, xtol: Float32, rtol: Float32,
                                   maxiter: Int, r: PF):
    """The bracketing method `method` (ROOT_BISECT .. ROOT_RIDDER)."""
    if method == ROOT_BISECT:
        root_bisect(fun, a, b, xtol, rtol, maxiter, r)
    elif method == ROOT_BRENTQ:
        root_brent[F, False](fun, a, b, xtol, rtol, maxiter, r)
    elif method == ROOT_BRENTH:
        root_brent[F, True](fun, a, b, xtol, rtol, maxiter, r)
    else:
        root_ridder(fun, a, b, xtol, rtol, maxiter, r)
