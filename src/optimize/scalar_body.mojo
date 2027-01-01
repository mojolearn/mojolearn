# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The minimizers of a function of ONE variable (lane w730), written ONCE: scipy.optimize's bracket, Brent, golden
section and bounded (fminbound) methods, statement for statement (scipy/optimize/_optimize.py `bracket`, `Brent`,
`_minimize_scalar_golden`, `_minimize_scalar_bounded`). Two callers: optimize.minimize_scalar (over a program,
optimize/scalar_fn_entry.mojo) and Powell's line searches (over a line of the objective, optimize/min_methods_body.mojo), so
both columns of minimize and the scalar function run one arithmetic.

THE FUNCTION is any `OptScalarFn` (one evaluation of a float32 variable), chosen at compile time.

THE PINNED DECISIONS:
  B1 every product `_nd_mul`, every sum and difference one flushed IEEE operation, in the order written here.
  B2 the bracket's order tests are comparisons of the points ("w strictly between xc and xb"), where scipy tests the
     sign of a product of two differences: the same truth, without the product's underflow in float32.
  B3 FLOAT32'S RESOLUTION: a relative tolerance on x under SCALAR_XTOL_MIN (2^-22, two spacings of a float32) is
     taken as that: a smaller one asks for a step that does not change x. scipy's defaults (1.48e-8) lie below it.
Every result is written to the caller's words r (SR_*): no allocation, no module state.
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf, _nd_nan
from optimize.linalg_body import PF, opt_abs, opt_is_nan, opt_max

# ---- the result words
comptime SR_X = 0
comptime SR_F = 1
comptime SR_NIT = 2
comptime SR_NFEV = 3
comptime SR_FLAG = 4
comptime SR_XA = 5   # the bracket: xa, xb, xc, fa, fb, fc
comptime SR_XB = 6
comptime SR_XC = 7
comptime SR_FA = 8
comptime SR_FB = 9
comptime SR_FC = 10
comptime SR_LEN = 11

# ---- the flags
comptime SF_OK = 0
comptime SF_MAXITER = 1
comptime SF_NAN = 2
comptime SF_BRACKET = 3        # no valid bracket (scipy's BracketError)
comptime SF_BRACKET_LIMIT = 4  # the bracket search's iteration limit (scipy's RuntimeError)
comptime SF_BRACKET_VALUES = 5  # a caller's three points without f(xb) < f(xa) and f(xb) < f(xc)

# 2^-22 (B3): reasoned, not measured; it changes where a solve stops, the same way on every column
comptime SCALAR_XTOL_MIN = Float32(2.384185791015625e-07)
comptime _GOLD = Float32(1.618034)
comptime _CG = Float32(0.3819660)
comptime _GOLDEN_R = Float32(0.61803399)
comptime _GOLDEN_C = Float32(0.38196601)
comptime _TINY = Float32(1.0e-21)
comptime _MINTOL = Float32(1.0e-11)
comptime _GROW = Float32(110.0)
comptime _BRACKET_MAXITER = 1000


trait OptScalarFn:
    """A function of one float32 variable."""

    def at(self, t: Float32) -> Float32: ...

    @always_inline
    def at_in[W: DType](self, t: Scalar[W]) -> Scalar[W]:
        """`at` over the word W of its caller (optimize/root_body.mojo `root_brent`): of a float32 function, `at`. A function
        of float64 writes its own (optimize/ivp_body.mojo `_EventFn`)."""
        comptime assert W == DType.float32, "this function is float32's alone"
        return rebind[Scalar[W]](self.at(rebind[Float32](t)))


@always_inline
def _between(w: Float32, p: Float32, q: Float32) -> Bool:
    """w strictly between p and q (B2); False with a NaN."""
    return (w > p and w < q) or (w > q and w < p)


@always_inline
def _finite(x: Float32) -> Bool:
    return opt_abs(x) < _nd_inf()


@always_inline
def opt_bracket[F: OptScalarFn](fun: F, xa_in: Float32, xb_in: Float32, r: PF, grow: Float32 = _GROW,
                                maxiter: Int = _BRACKET_MAXITER) -> Int:
    """scipy's `bracket` from two points: r[SR_XA ..] the three points and their values, r[SR_NFEV] the evaluations.
    SF_OK, SF_BRACKET (no valid bracket) or SF_BRACKET_LIMIT. `grow` and `maxiter`: its grow_limit and maxiter, their
    defaults for the minimizers."""
    var xa = xa_in
    var xb = xb_in
    var fa = fun.at(xa)
    var fb = fun.at(xb)
    if fa < fb:  # so that fa > fb
        var tx = xa
        xa = xb
        xb = tx
        var tf = fa
        fa = fb
        fb = tf
    var xc = _nd_add(xb, _nd_mul(_GOLD, _nd_sub(xb, xa)))
    var fc = fun.at(xc)
    var calls = 3
    var it = 0
    var code = SF_OK
    while fc < fb:  # small-loop(over the bracket's steps, at most _BRACKET_MAXITER)
        var tmp1 = _nd_mul(_nd_sub(xb, xa), _nd_sub(fb, fc))
        var tmp2 = _nd_mul(_nd_sub(xb, xc), _nd_sub(fb, fa))
        var val = _nd_sub(tmp2, tmp1)
        var denom = _nd_mul(Float32(2), _TINY if opt_abs(val) < _TINY else val)
        var num = _nd_sub(_nd_mul(_nd_sub(xb, xc), tmp2), _nd_mul(_nd_sub(xb, xa), tmp1))
        var w = _nd_sub(xb, _nd_div(num, denom))
        var wlim = _nd_add(xb, _nd_mul(grow, _nd_sub(xc, xb)))
        if it > maxiter:
            code = SF_BRACKET_LIMIT
            break
        it += 1
        var fw = Float32(0)
        if _between(w, xc, xb):
            fw = fun.at(w)
            calls += 1
            if fw < fc:
                xa = xb
                xb = w
                fa = fb
                fb = fw
                break
            if fw > fb:
                xc = w
                fc = fw
                break
            w = _nd_add(xc, _nd_mul(_GOLD, _nd_sub(xc, xb)))
            fw = fun.at(w)
            calls += 1
        elif (w >= wlim and wlim >= xc) or (w <= wlim and wlim <= xc):
            w = wlim
            fw = fun.at(w)
            calls += 1
        elif _between(w, wlim, xc):
            fw = fun.at(w)
            calls += 1
            if fw < fc:
                xb = xc
                xc = w
                w = _nd_add(xc, _nd_mul(_GOLD, _nd_sub(xc, xb)))
                fb = fc
                fc = fw
                fw = fun.at(w)
                calls += 1
        else:
            w = _nd_add(xc, _nd_mul(_GOLD, _nd_sub(xc, xb)))
            fw = fun.at(w)
            calls += 1
        xa = xb
        xb = xc
        xc = w
        fa = fb
        fb = fc
        fc = fw
    r[unsafe_offset=SR_XA] = xa
    r[unsafe_offset=SR_XB] = xb
    r[unsafe_offset=SR_XC] = xc
    r[unsafe_offset=SR_FA] = fa
    r[unsafe_offset=SR_FB] = fb
    r[unsafe_offset=SR_FC] = fc
    r[unsafe_offset=SR_NFEV] = Float32(calls)
    if code != SF_OK:
        return code
    var cond1 = (fb < fc and fb <= fa) or (fb < fa and fb <= fc)
    var cond2 = _between(xb, xa, xc)
    var cond3 = _finite(xa) and _finite(xb) and _finite(xc)
    return SF_OK if (cond1 and cond2 and cond3) else SF_BRACKET


@always_inline
def _brent[F: OptScalarFn](fun: F, tol_in: Float32, maxiter: Int, r: PF):
    """scipy's Brent from the bracket in r[SR_XA ..] (its `optimize`); r[SR_NFEV] counts on."""
    var tol = opt_max(tol_in, SCALAR_XTOL_MIN)
    var x = r[unsafe_offset=SR_XB]
    var w = x
    var v = x
    var fx = r[unsafe_offset=SR_FB]
    var fw = fx
    var fv = fx
    var a = r[unsafe_offset=SR_XA]
    var b = r[unsafe_offset=SR_XC]
    if not (a < b):
        var t = a
        a = b
        b = t
    var deltax = Float32(0)
    var rat = Float32(0)
    var calls = Int(r[unsafe_offset=SR_NFEV])
    var it = 0
    while it < maxiter:  # small-loop(over the iterations, at most maxiter: a setting)
        var tol1 = _nd_add(_nd_mul(tol, opt_abs(x)), _MINTOL)
        var tol2 = _nd_mul(Float32(2), tol1)
        var xmid = _nd_mul(Float32(0.5), _nd_add(a, b))
        if opt_abs(_nd_sub(x, xmid)) < _nd_sub(tol2, _nd_mul(Float32(0.5), _nd_sub(b, a))):
            break
        var golden = True
        if opt_abs(deltax) > tol1:
            # a parabolic step through x, w and v
            var tmp1 = _nd_mul(_nd_sub(x, w), _nd_sub(fx, fv))
            var tmp2 = _nd_mul(_nd_sub(x, v), _nd_sub(fx, fw))
            var p = _nd_sub(_nd_mul(_nd_sub(x, v), tmp2), _nd_mul(_nd_sub(x, w), tmp1))
            tmp2 = _nd_mul(Float32(2), _nd_sub(tmp2, tmp1))
            if tmp2 > Float32(0):
                p = -p
            tmp2 = opt_abs(tmp2)
            var dx_temp = deltax
            deltax = rat
            if (p > _nd_mul(tmp2, _nd_sub(a, x)) and p < _nd_mul(tmp2, _nd_sub(b, x))
                    and opt_abs(p) < opt_abs(_nd_mul(_nd_mul(Float32(0.5), tmp2), dx_temp))):
                rat = _nd_div(p, tmp2)
                var u0 = _nd_add(x, rat)
                if _nd_sub(u0, a) < tol2 or _nd_sub(b, u0) < tol2:
                    rat = tol1 if _nd_sub(xmid, x) >= Float32(0) else -tol1
                golden = False
        if golden:
            deltax = _nd_sub(a, x) if x >= xmid else _nd_sub(b, x)
            rat = _nd_mul(_CG, deltax)
        var step = rat
        if opt_abs(rat) < tol1:  # at least tol1
            step = tol1 if rat >= Float32(0) else -tol1
        var u = _nd_add(x, step)
        var fu = fun.at(u)
        calls += 1
        if fu > fx:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v = w
                w = u
                fv = fw
                fw = fu
            elif fu <= fv or v == x or v == w:
                v = u
                fv = fu
        else:
            if u >= x:
                a = x
            else:
                b = x
            v = w
            w = x
            x = u
            fv = fw
            fw = fx
            fx = fu
        it += 1
    r[unsafe_offset=SR_X] = x
    r[unsafe_offset=SR_F] = fx
    r[unsafe_offset=SR_NIT] = Float32(it)
    r[unsafe_offset=SR_NFEV] = Float32(calls)


@always_inline
def _golden[F: OptScalarFn](fun: F, tol_in: Float32, maxiter: Int, r: PF):
    """scipy's golden section search from the bracket in r[SR_XA ..]; r[SR_NFEV] counts on."""
    var tol = opt_max(tol_in, SCALAR_XTOL_MIN)
    var xb = r[unsafe_offset=SR_XB]
    var x3 = r[unsafe_offset=SR_XC]
    var x0 = r[unsafe_offset=SR_XA]
    var x1 = Float32(0)
    var x2 = Float32(0)
    if opt_abs(_nd_sub(x3, xb)) > opt_abs(_nd_sub(xb, x0)):
        x1 = xb
        x2 = _nd_add(xb, _nd_mul(_GOLDEN_C, _nd_sub(x3, xb)))
    else:
        x2 = xb
        x1 = _nd_sub(xb, _nd_mul(_GOLDEN_C, _nd_sub(xb, x0)))
    var f1 = fun.at(x1)
    var f2 = fun.at(x2)
    var calls = Int(r[unsafe_offset=SR_NFEV]) + 2
    var it = 0
    while it < maxiter:  # small-loop(over the iterations, at most maxiter: a setting)
        if opt_abs(_nd_sub(x3, x0)) <= _nd_mul(tol, _nd_add(opt_abs(x1), opt_abs(x2))):
            break
        if f2 < f1:
            x0 = x1
            x1 = x2
            x2 = _nd_add(_nd_mul(_GOLDEN_R, x1), _nd_mul(_GOLDEN_C, x3))
            f1 = f2
            f2 = fun.at(x2)
        else:
            x3 = x2
            x2 = x1
            x1 = _nd_add(_nd_mul(_GOLDEN_R, x2), _nd_mul(_GOLDEN_C, x0))
            f2 = f1
            f1 = fun.at(x1)
        calls += 1
        it += 1
    if f1 < f2:
        r[unsafe_offset=SR_X] = x1
        r[unsafe_offset=SR_F] = f1
    else:
        r[unsafe_offset=SR_X] = x2
        r[unsafe_offset=SR_F] = f2
    r[unsafe_offset=SR_NIT] = Float32(it)
    r[unsafe_offset=SR_NFEV] = Float32(calls)


@always_inline
def opt_scalar_min[F: OptScalarFn, GOLDEN: Bool](fun: F, points: Int, p0: Float32, p1: Float32, p2: Float32,
                                                 tol: Float32, maxiter: Int, r: PF):
    """scipy's `_minimize_scalar_brent` (or `_golden` with GOLDEN) with its bracket: `points` 2 starts the bracket
    search at p0, p1 (scipy's None is 0, 1); 3 takes p0 < p1 < p2 as the bracket. No valid bracket: scipy's
    `_recover_from_bracket_error`, the best of the three points, 0 iterations, SF_BRACKET (NaN values: NaN)."""
    var code = SF_OK
    if points == 3:
        r[unsafe_offset=SR_XA] = p0
        r[unsafe_offset=SR_XB] = p1
        r[unsafe_offset=SR_XC] = p2
        r[unsafe_offset=SR_FA] = fun.at(p0)
        r[unsafe_offset=SR_FB] = fun.at(p1)
        r[unsafe_offset=SR_FC] = fun.at(p2)
        r[unsafe_offset=SR_NFEV] = Float32(3)
        if not (r[unsafe_offset=SR_FB] < r[unsafe_offset=SR_FA] and r[unsafe_offset=SR_FB] < r[unsafe_offset=SR_FC]):
            code = SF_BRACKET_VALUES
    else:
        code = opt_bracket(fun, p0, p1, r)
    if code != SF_OK:
        var x = r[unsafe_offset=SR_XA]
        var f = r[unsafe_offset=SR_FA]
        var bad = opt_is_nan(x) or opt_is_nan(f)
        for k in range(1, 3):  # small-loop(the bracket's other two points)
            bad = bad or opt_is_nan(r[unsafe_offset=SR_XA + k]) or opt_is_nan(r[unsafe_offset=SR_FA + k])
            if r[unsafe_offset=SR_FA + k] < f:
                x = r[unsafe_offset=SR_XA + k]
                f = r[unsafe_offset=SR_FA + k]
        r[unsafe_offset=SR_X] = _nd_nan() if bad else x
        r[unsafe_offset=SR_F] = _nd_nan() if bad else f
        r[unsafe_offset=SR_NIT] = Float32(0)
        r[unsafe_offset=SR_FLAG] = Float32(code)
        return
    comptime if GOLDEN:
        _golden(fun, tol, maxiter, r)
    else:
        _brent(fun, tol, maxiter, r)
    if opt_is_nan(r[unsafe_offset=SR_X]) or opt_is_nan(r[unsafe_offset=SR_F]):
        r[unsafe_offset=SR_FLAG] = Float32(SF_NAN)
    elif Int(r[unsafe_offset=SR_NIT]) >= maxiter:
        r[unsafe_offset=SR_FLAG] = Float32(SF_MAXITER)
    else:
        r[unsafe_offset=SR_FLAG] = Float32(SF_OK)


@always_inline
def opt_scalar_bounded[F: OptScalarFn](fun: F, x1: Float32, x2: Float32, xatol: Float32, maxiter: Int, r: PF):
    """scipy's `_minimize_scalar_bounded` (fminbound) on [x1, x2], both finite, x1 <= x2; at most maxiter
    evaluations. scipy's sqrt(2.2e-16) (the relative resolution of x) is SCALAR_XTOL_MIN here (B3)."""
    var a = x1
    var b = x2
    var fulc = _nd_add(a, _nd_mul(_CG, _nd_sub(b, a)))
    var nfc = fulc
    var xf = fulc
    var rat = Float32(0)
    var e = Float32(0)
    var fx = fun.at(xf)
    var num = 1
    var fu = _nd_inf()
    var ffulc = fx
    var fnfc = fx
    var third = _nd_div(xatol, Float32(3))
    var xm = _nd_mul(Float32(0.5), _nd_add(a, b))
    var tol1 = _nd_add(_nd_mul(SCALAR_XTOL_MIN, opt_abs(xf)), third)
    var tol2 = _nd_mul(Float32(2), tol1)
    var flag = SF_OK
    # small-loop(over the evaluations, at most maxiter: a setting)
    while opt_abs(_nd_sub(xf, xm)) > _nd_sub(tol2, _nd_mul(Float32(0.5), _nd_sub(b, a))):
        var golden = True
        if opt_abs(e) > tol1:
            # a parabolic step through xf, nfc and fulc
            var rr = _nd_mul(_nd_sub(xf, nfc), _nd_sub(fx, ffulc))
            var q = _nd_mul(_nd_sub(xf, fulc), _nd_sub(fx, fnfc))
            var p = _nd_sub(_nd_mul(_nd_sub(xf, fulc), q), _nd_mul(_nd_sub(xf, nfc), rr))
            q = _nd_mul(Float32(2), _nd_sub(q, rr))
            if q > Float32(0):
                p = -p
            q = opt_abs(q)
            rr = e
            e = rat
            if (opt_abs(p) < opt_abs(_nd_mul(_nd_mul(Float32(0.5), q), rr)) and p > _nd_mul(q, _nd_sub(a, xf))
                    and p < _nd_mul(q, _nd_sub(b, xf))):
                rat = _nd_div(p, q)
                var xt = _nd_add(xf, rat)
                if _nd_sub(xt, a) < tol2 or _nd_sub(b, xt) < tol2:
                    rat = tol1 if xm >= xf else -tol1
                golden = False
        if golden:
            e = _nd_sub(a, xf) if xf >= xm else _nd_sub(b, xf)
            rat = _nd_mul(_CG, e)
        var size = opt_max(opt_abs(rat), tol1)
        var x = _nd_add(xf, size if rat >= Float32(0) else -size)
        fu = fun.at(x)
        num += 1
        if fu <= fx:
            if x >= xf:
                a = xf
            else:
                b = xf
            fulc = nfc
            ffulc = fnfc
            nfc = xf
            fnfc = fx
            xf = x
            fx = fu
        else:
            if x < xf:
                a = x
            else:
                b = x
            if fu <= fnfc or nfc == xf:
                fulc = nfc
                ffulc = fnfc
                nfc = x
                fnfc = fu
            elif fu <= ffulc or fulc == xf or fulc == nfc:
                fulc = x
                ffulc = fu
        xm = _nd_mul(Float32(0.5), _nd_add(a, b))
        tol1 = _nd_add(_nd_mul(SCALAR_XTOL_MIN, opt_abs(xf)), third)
        tol2 = _nd_mul(Float32(2), tol1)
        if num >= maxiter:
            flag = SF_MAXITER
            break
    if opt_is_nan(xf) or opt_is_nan(fx) or opt_is_nan(fu):
        flag = SF_NAN
    r[unsafe_offset=SR_X] = xf
    r[unsafe_offset=SR_F] = fx
    r[unsafe_offset=SR_NIT] = Float32(num)
    r[unsafe_offset=SR_NFEV] = Float32(num)
    r[unsafe_offset=SR_FLAG] = Float32(flag)
