# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MINPACK-2's `dcsrch`, More and Thuente's line search (ACM Trans. Math. Softw. 20 (1994) 286), as scipy runs it
(scipy/optimize/_dcsrch.py, statement for statement; `scalar_search_wolfe1`), float32, one body for both columns (lane
w750a, 2026-12-23): root(line_search='wolfe') of the Jacobian approximations, and Newton-CG (lane w835), which falls back
on minimize's own search (optimize/min_methods_body.mojo `opt_wolfe`, another algorithm) where this one finds no step, as
scipy does. One state between the trials (`DcSearch`), so that a caller evaluates its own way.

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


# ---- what `DcSearch.take` says of a trial
comptime DC_NEXT = 0
comptime DC_FOUND = 1
comptime DC_FAILED = 2


struct DcSearch(Movable):
    """The search between its trials (scipy's DCSRCH object): `stp` is the step to try, `take` reads phi and its slope
    there and moves `stp` on. The caller evaluates (`opt_dcsrch`, min_methods_body.mojo `_newton_search`)."""

    var stp: Float32
    var f0: Float32
    var g0: Float32
    var gtest: Float32
    var gtol: Float32
    var xtol: Float32
    var stpmin: Float32
    var stpmax: Float32
    var brackt: Bool
    var late: Bool  # stage 2: a point with a decrease and a rising slope was seen
    var width: Float32
    var width1: Float32
    var stx: Float32
    var fx: Float32
    var gx: Float32
    var sty: Float32
    var fy: Float32
    var gy: Float32
    var stmin: Float32
    var stmax: Float32

    @always_inline
    def __init__(out self, first: Float32, f0: Float32, g0: Float32, ftol: Float32, gtol: Float32, xtol: Float32,
                 stpmin: Float32, stpmax: Float32):
        self.stp = first
        self.f0 = f0
        self.g0 = g0
        self.gtest = _nd_mul(ftol, g0)
        self.gtol = gtol
        self.xtol = xtol
        self.stpmin = stpmin
        self.stpmax = stpmax
        self.brackt = False
        self.late = False
        self.width = _nd_sub(stpmax, stpmin)
        self.width1 = _nd_mul(Float32(2), self.width)
        self.stx = Float32(0)
        self.fx = f0
        self.gx = g0
        self.sty = Float32(0)
        self.fy = f0
        self.gy = g0
        self.stmin = Float32(0)
        self.stmax = _nd_add(first, _nd_mul(Float32(4), first))

    @always_inline
    def begins(self) -> Bool:
        """Whether the first step is one it takes: inside its limits, along a descent."""
        return not (self.stp < self.stpmin or self.stp > self.stpmax) and self.g0 < Float32(0)

    @always_inline
    def _narrow(self) -> Bool:
        return self.brackt and (self.stp <= self.stmin or self.stp >= self.stmax
                                or _nd_sub(self.stmax, self.stmin) <= _nd_mul(self.xtol, self.stmax))

    @always_inline
    def take[NOISY: Bool](mut self, f: Float32, g: Float32, noise: Float32) -> Int:
        """The trial at `stp`: phi is f there and its slope g. NOISY: f may lie `noise` above the decrease asked for and be
        taken (min_methods_body.mojo N2); without it the test is scipy's."""
        var ftest = _nd_add(self.f0, _nd_mul(self.stp, self.gtest))
        if not self.late and f <= ftest and g >= Float32(0):
            self.late = True
        var most = ftest
        comptime if NOISY:
            most = _nd_add(ftest, noise)
        if f <= most and opt_abs(g) <= _nd_mul(self.gtol, -self.g0):
            return DC_FOUND
        if self._narrow():
            return DC_FAILED
        if self.stp == self.stpmax and f <= ftest and g <= self.gtest:
            return DC_FAILED
        if self.stp == self.stpmin and (f > ftest or g >= self.gtest):
            return DC_FAILED
        if not self.late and f <= self.fx and f > ftest:
            # the modified function psi(t) = phi(t) - ftol t g0
            var fxm = _nd_sub(self.fx, _nd_mul(self.stx, self.gtest))
            var fym = _nd_sub(self.fy, _nd_mul(self.sty, self.gtest))
            var gxm = _nd_sub(self.gx, self.gtest)
            var gym = _nd_sub(self.gy, self.gtest)
            _dcstep(self.stx, fxm, gxm, self.sty, fym, gym, self.stp, _nd_sub(f, _nd_mul(self.stp, self.gtest)),
                    _nd_sub(g, self.gtest), self.brackt, self.stmin, self.stmax)
            self.fx = _nd_add(fxm, _nd_mul(self.stx, self.gtest))
            self.fy = _nd_add(fym, _nd_mul(self.sty, self.gtest))
            self.gx = _nd_add(gxm, self.gtest)
            self.gy = _nd_add(gym, self.gtest)
        else:
            _dcstep(self.stx, self.fx, self.gx, self.sty, self.fy, self.gy, self.stp, f, g, self.brackt, self.stmin,
                    self.stmax)
        if self.brackt:
            if opt_abs(_nd_sub(self.sty, self.stx)) >= _nd_mul(Float32(0.66), self.width1):
                self.stp = _nd_add(self.stx, _nd_mul(Float32(0.5), _nd_sub(self.sty, self.stx)))
            self.width1 = self.width
            self.width = opt_abs(_nd_sub(self.sty, self.stx))
            self.stmin = opt_min(self.stx, self.sty)
            self.stmax = opt_max(self.stx, self.sty)
        else:
            var ahead = _nd_sub(self.stp, self.stx)
            self.stmin = _nd_add(self.stp, _nd_mul(Float32(1.1), ahead))
            self.stmax = _nd_add(self.stp, _nd_mul(Float32(4), ahead))
        self.stp = opt_clamp(self.stp, self.stpmin, self.stpmax)
        if self._narrow():
            self.stp = self.stx
        return DC_NEXT


@always_inline
def opt_dcsrch[F: OptPhiFn](fun: F, first: Float32, f0: Float32, g0: Float32, ftol: Float32, gtol: Float32,
                            xtol: Float32, stpmin: Float32, stpmax: Float32, maxiter: Int, mut value: Float32,
                            mut calls: Int) -> Bool:
    """A step with phi(t) <= f0 + ftol t g0 and |phi'(t)| <= gtol |g0|: the last point `fun` was evaluated at, its value
    in `value`. False where scipy answers None (no descent, a warning, or maxiter trials)."""
    var s = DcSearch(first, f0, g0, ftol, gtol, xtol, stpmin, stpmax)
    if not s.begins():
        return False
    for _ in range(maxiter - 1):  # small-loop(over the trials, at most maxiter: scipy's first call only sets up)
        if not (opt_abs(s.stp) < _nd_inf()):
            return False
        var f = Float32(0)
        var g = Float32(0)
        fun.eval(s.stp, f, g)
        calls += 1
        var said = s.take[False](f, g, Float32(0))
        if said == DC_FOUND:
            value = f
            return True
        if said == DC_FAILED:
            return False
    return False
