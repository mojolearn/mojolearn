# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MINPACK-2's `dcsrch`, More and Thuente's line search (ACM Trans. Math. Softw. 20 (1994) 286), as scipy runs it
(scipy/optimize/_dcsrch.py, statement for statement; `scalar_search_wolfe1`), float32, one body for both columns (lane
w750a, 2026-12-23): root(line_search='wolfe') of the Jacobian approximations. minimize's own search
(optimize/min_methods_body.mojo `opt_wolfe`) is another algorithm.

Every product, sum and quotient is a seam of checks/numerics.mojo. No launch, no allocation, no state."""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from optimize.linalg_body import opt_abs, opt_clamp, opt_max, opt_min, opt_sqrt


trait OptPhiFn:
    """phi along a line, with its slope."""

    def eval(self, t: Float32, mut value: Float32, mut slope: Float32): ...


@always_inline
def _gamma(theta: Float32, d1: Float32, d2: Float32, clipped: Bool) -> Float32:
    """s sqrt((theta / s)^2 - (d1 / s) (d2 / s)), s the largest of the three magnitudes."""
    var s = opt_max(opt_max(opt_abs(theta), opt_abs(d1)), opt_abs(d2))
    var u = _nd_div(theta, s)
    var rad = _nd_sub(_nd_mul(u, u), _nd_mul(_nd_div(d1, s), _nd_div(d2, s)))
    if clipped and not (rad > Float32(0)):
        rad = Float32(0)
    return _nd_mul(s, opt_sqrt(rad))


@always_inline
def _theta(fa: Float32, fb: Float32, h: Float32, da: Float32, db: Float32) -> Float32:
    """3 (fa - fb) / h + da + db."""
    return _nd_add(_nd_add(_nd_div(_nd_mul(Float32(3), _nd_sub(fa, fb)), h), da), db)


@always_inline
def _dcstep(mut stx: Float32, mut fx: Float32, mut dx: Float32, mut sty: Float32, mut fy: Float32, mut dy: Float32,
            mut stp: Float32, fp: Float32, dp: Float32, mut brackt: Bool, stpmin: Float32, stpmax: Float32):
    """scipy's `dcstep`: the interval updated with the trial (stp, fp, dp), and the next trial in stp."""
    var opposed = (dp > Float32(0) and dx < Float32(0)) or (dp < Float32(0) and dx > Float32(0))
    var h = _nd_sub(stp, stx)
    var stpf = stp
    if fp > fx:
        # a higher value: the minimum is bracketed
        var theta = _theta(fx, fp, h, dx, dp)
        var gamma = _gamma(theta, dx, dp, False)
        if stp < stx:
            gamma = -gamma
        var p = _nd_add(_nd_sub(gamma, dx), theta)
        var q = _nd_add(_nd_add(_nd_sub(gamma, dx), gamma), dp)
        var cubic = _nd_add(stx, _nd_mul(_nd_div(p, q), h))
        var fall = _nd_add(_nd_div(_nd_sub(fx, fp), h), dx)
        var square = _nd_add(stx, _nd_mul(_nd_div(_nd_div(dx, fall), Float32(2)), h))
        if opt_abs(_nd_sub(cubic, stx)) <= opt_abs(_nd_sub(square, stx)):
            stpf = cubic
        else:
            stpf = _nd_add(cubic, _nd_div(_nd_sub(square, cubic), Float32(2)))
        brackt = True
    elif opposed:
        # a lower value, the slopes of opposite signs: bracketed too
        var theta = _theta(fx, fp, h, dx, dp)
        var gamma = _gamma(theta, dx, dp, False)
        if stp > stx:
            gamma = -gamma
        var p = _nd_add(_nd_sub(gamma, dp), theta)
        var q = _nd_add(_nd_add(_nd_sub(gamma, dp), gamma), dx)
        var cubic = _nd_sub(stp, _nd_mul(_nd_div(p, q), h))
        var secant = _nd_sub(stp, _nd_mul(_nd_div(dp, _nd_sub(dp, dx)), h))
        stpf = cubic if opt_abs(_nd_sub(cubic, stp)) > opt_abs(_nd_sub(secant, stp)) else secant
        brackt = True
    elif opt_abs(dp) < opt_abs(dx):
        # a lower value, the slope smaller: the cubic may have no minimum in the step's direction
        var theta = _theta(fx, fp, h, dx, dp)
        var gamma = _gamma(theta, dx, dp, True)
        if stp > stx:
            gamma = -gamma
        var p = _nd_add(_nd_sub(gamma, dp), theta)
        var q = _nd_add(_nd_add(gamma, _nd_sub(dx, dp)), gamma)
        var r = _nd_div(p, q)
        var cubic = stpmax if stp > stx else stpmin
        if r < Float32(0) and gamma != Float32(0):
            cubic = _nd_sub(stp, _nd_mul(r, h))
        var secant = _nd_sub(stp, _nd_mul(_nd_div(dp, _nd_sub(dp, dx)), h))
        var nearer = opt_abs(_nd_sub(cubic, stp)) < opt_abs(_nd_sub(secant, stp))
        if brackt:
            stpf = cubic if nearer else secant
            var most = _nd_add(stp, _nd_mul(Float32(0.66), _nd_sub(sty, stp)))
            stpf = opt_min(most, stpf) if stp > stx else opt_max(most, stpf)
        else:
            stpf = cubic if opt_abs(_nd_sub(cubic, stp)) > opt_abs(_nd_sub(secant, stp)) else secant
            stpf = opt_clamp(stpf, stpmin, stpmax)
    elif brackt:
        var back = _nd_sub(sty, stp)
        var theta = _theta(fp, fy, back, dy, dp)
        var gamma = _gamma(theta, dy, dp, False)
        if stp > sty:
            gamma = -gamma
        var p = _nd_add(_nd_sub(gamma, dp), theta)
        var q = _nd_add(_nd_add(_nd_sub(gamma, dp), gamma), dy)
        stpf = _nd_add(stp, _nd_mul(_nd_div(p, q), back))
    else:
        stpf = stpmax if stp > stx else stpmin
    if fp > fx:
        sty = stp
        fy = fp
        dy = dp
    else:
        if opposed:
            sty = stx
            fy = fx
            dy = dx
        stx = stp
        fx = fp
        dx = dp
    stp = stpf


@always_inline
def opt_dcsrch[F: OptPhiFn](fun: F, first: Float32, f0: Float32, g0: Float32, ftol: Float32, gtol: Float32,
                            xtol: Float32, stpmin: Float32, stpmax: Float32, maxiter: Int, mut value: Float32,
                            mut calls: Int) -> Bool:
    """A step with phi(t) <= f0 + ftol t g0 and |phi'(t)| <= gtol |g0|: the last point `fun` was evaluated at, its value
    in `value`. False where scipy answers None (no descent, a warning, or maxiter trials)."""
    var stp = first
    if stp < stpmin or stp > stpmax or not (g0 < Float32(0)):
        return False
    var gtest = _nd_mul(ftol, g0)
    var brackt = False
    var late = False  # stage 2: a point with a decrease and a rising slope was seen
    var width = _nd_sub(stpmax, stpmin)
    var width1 = _nd_mul(Float32(2), width)
    var stx = Float32(0)
    var fx = f0
    var gx = g0
    var sty = Float32(0)
    var fy = f0
    var gy = g0
    var stmin = Float32(0)
    var stmax = _nd_add(stp, _nd_mul(Float32(4), stp))
    for _ in range(maxiter - 1):  # small-loop(over the trials, at most maxiter: scipy's first call only sets up)
        if not (opt_abs(stp) < _nd_inf()):
            return False
        var f = Float32(0)
        var g = Float32(0)
        fun.eval(stp, f, g)
        calls += 1
        var ftest = _nd_add(f0, _nd_mul(stp, gtest))
        if not late and f <= ftest and g >= Float32(0):
            late = True
        if f <= ftest and opt_abs(g) <= _nd_mul(gtol, -g0):
            value = f
            return True
        if brackt and (stp <= stmin or stp >= stmax or _nd_sub(stmax, stmin) <= _nd_mul(xtol, stmax)):
            return False
        if stp == stpmax and f <= ftest and g <= gtest:
            return False
        if stp == stpmin and (f > ftest or g >= gtest):
            return False
        if not late and f <= fx and f > ftest:
            # the modified function psi(t) = phi(t) - ftol t g0
            var fxm = _nd_sub(fx, _nd_mul(stx, gtest))
            var fym = _nd_sub(fy, _nd_mul(sty, gtest))
            var gxm = _nd_sub(gx, gtest)
            var gym = _nd_sub(gy, gtest)
            _dcstep(stx, fxm, gxm, sty, fym, gym, stp, _nd_sub(f, _nd_mul(stp, gtest)), _nd_sub(g, gtest), brackt,
                    stmin, stmax)
            fx = _nd_add(fxm, _nd_mul(stx, gtest))
            fy = _nd_add(fym, _nd_mul(sty, gtest))
            gx = _nd_add(gxm, gtest)
            gy = _nd_add(gym, gtest)
        else:
            _dcstep(stx, fx, gx, sty, fy, gy, stp, f, g, brackt, stmin, stmax)
        if brackt:
            if opt_abs(_nd_sub(sty, stx)) >= _nd_mul(Float32(0.66), width1):
                stp = _nd_add(stx, _nd_mul(Float32(0.5), _nd_sub(sty, stx)))
            width1 = width
            width = opt_abs(_nd_sub(sty, stx))
            stmin = opt_min(stx, sty)
            stmax = opt_max(stx, sty)
        else:
            var ahead = _nd_sub(stp, stx)
            stmin = _nd_add(stp, _nd_mul(Float32(1.1), ahead))
            stmax = _nd_add(stp, _nd_mul(Float32(4), ahead))
        stp = opt_clamp(stp, stpmin, stpmax)
        if brackt and (stp <= stmin or stp >= stmax or _nd_sub(stmax, stmin) <= _nd_mul(xtol, stmax)):
            stp = stx
    return False
