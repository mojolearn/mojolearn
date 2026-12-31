# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The other minimizers of `mojolearn.optimize.minimize` (lane w730), written ONCE: BFGS, CG, Newton-CG, Powell and TNC
(scipy.optimize's methods of these names) of one problem. The device kernels (optimize/device_methods.mojo, one thread
per problem) and the host task (optimize/host/host_methods.mojo) both reach them through optimize/method_problem.mojo
`opt_min_method_problem`, so the host column and every vendor write the same words. The method is a compile-time
parameter, one kernel a method: a problem of L-BFGS-B, Nelder-Mead or SLSQP (optimize/min_body.mojo) compiles and pays
for nothing of it. The objective is any of minimize's (optimize/objective_body.mojo): a built-in family or a program,
never a Python callable, always with its analytic gradient.

THE STRONG WOLFE SEARCH (`opt_wolfe`; Nocedal and Wright, algorithms 3.5 and 3.6, as scipy's `scalar_search_wolfe2` and
`_zoom`) is a second line search beside min_body.mojo's halving one because scipy's options c1 and c2 of these methods
ARE its two conditions, and CG and TNC need the curvature condition, which a halving search does not give.

BFGS       _minimize_bfgs: the inverse Hessian kept dense, updated by optimize/slsqp_body.mojo `_bfgs`.
CG         _minimize_cg: Polak-Ribiere with beta >= 0 and Gilbert and Nocedal's descent condition in the search.
Newton-CG  _minimize_newtoncg: the Newton system by conjugate gradients, the Hessian's products from differences of
           the gradient, stopped at |r|_1 <= min(1/2, sqrt |g|_1) |g|_1 or at a direction of negative curvature; the
           step by scipy's two searches in their order (`_newton_search`), so that a kept Hessian, which learns at every
           trial, learns at scipy's points.
TNC        the truncated Newton method with bounds (Nash 1984; scipy's `_moduleTNC`): the same conjugate gradients
           over the variables not held at a bound, in variables (x - offset) / scale (scipy's defaults: up - low and
           the middle where both are finite, else 1 + |x0| and x0), a Wolfe search up to the nearest bound; a variable
           whose step reaches a bound stops there. scipy's preconditioner is not used.
Powell     _minimize_powell: line searches along a set of directions (optimize/scalar_body.mojo: Brent's without
           bounds, the bounded one inside them, through the tangent where a line has one finite end).

THE PINNED DECISIONS:
  N1 every product `_nd_mul`, every sum an ascending fold from +0.0 (`opt_dot`).
  N2 FLOAT32'S NOISE: a trial value passes the decrease test when f_new <= f + c1 t g'd + 2^-22 |f| (Hager and Zhang's
     approximate condition): near a minimum with f != 0 the decrease itself is below float32's resolution of f, and
     the gradient still tells the step. Without it every such solve would end in "precision loss".
  N3 the first trial step is scipy's min(1, 2.02 (f - f_old) / g'd), or 1 where f - f_old is inside N2's noise.
  N4 the pair (s, y) updates the inverse Hessian when s'y > 1e-10 y'y (M2 of optimize/min_body.mojo).
  N5 a Hessian product is (g(x + h v) - g(x)) / h with h = 2^-11.5 (1 + |x|_2) / |v|_2 (the square root of float32's
     epsilon), or scipy's option where the caller gives one (Newton-CG's eps, TNC's accuracy); TNC steps the other way
     when the point would leave the box. Curvature v'Hv <= 3e-7 |v| |Hv| counts as none.
  N6 a Newton direction that is zero or no descent direction is replaced by the steepest descent one.
  N7 a search that finds no better point is a success when the gradient has fallen to 2^-20 of the largest one of the
     solve: its terms cancel to float32's rounding there, so scipy's gtol 1e-5 can be out of reach. Above that it is
     scipy's "precision loss".
  N8 no loop runs to maxiter on a tolerance float32 cannot meet: BFGS, CG and Newton-CG stop, by N7's rule, after
     STALLS iterations in a row that lowered neither the smallest f nor the smallest gradient norm so far (the
     smallest, not the last: N2 lets f rise by its noise, so the last alone could fall and rise for ever); Newton-CG
     also when a step moves x by at most 2^-22 of it (two spacings), whatever xtol asks; TNC when f did not fall by
     more than ftol (a rise inside N2's noise is no fall). STALLS changes where a stalled solve stops, so its answer's
     last bits, the same way on every column.
  N9 TNC's rescale: the reduced problem's right-hand side and Hessian products are multiplied by a power of two near
     1 / |g| when |g| leaves [10^-rescale, 10^rescale] (scipy multiplies f and g by 1 / |g| itself), so the conjugate
     gradients neither overflow nor flush; a power of two rounds nothing. f, its gradient and every tolerance stay
     in the caller's units.
"""
from std.memory import bitcast
from astro.math import as_atan
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf, _nd_nan
from optimize.dcsrch_body import DC_FAILED, DC_FOUND, DcSearch
from optimize.difference_body import (
    HOW_DIFFERENCE, HOW_EXACT, HOW_KEPT, difference_gradients, hessian_along,
)
from optimize.kept_body import kept_learn, kept_point, kept_times, kept_unit
from optimize.linalg_body import PF, opt_abs, opt_sqrt, opt_max, opt_min, opt_norm_inf, opt_dot, opt_clamp, opt_is_nan
from optimize.min_body import opt_min_bounds
from optimize.objective_body import opt_objective
from optimize.scalar_body import (
    OptScalarFn, opt_scalar_min, opt_scalar_bounded, SR_X, SR_F, SR_LEN,
)
from optimize.slsqp_body import _bfgs, _set_identity
from optimize.words import (
    XF_GTOL, XF_FTOL, XF_XTOL, XF_XRTOL, XF_NORM, XF_C1, XF_C2, XF_EPS, XF_STEPMX, XF_FMIN, XF_RESCALE,
    XI_STATUS, XI_ITER, XI_NFEV, XI_NJEV, XI_FUN, XI_NHEV, XI_LEN,
    MM_SUCCESS, MM_MAXFEV, MM_MAXITER, MM_PRECISION, MM_NAN, MM_CURVATURE, MM_OUTSIDE,
    TNC_LOCAL, TNC_F, TNC_X, TNC_MAXFUN, TNC_SEARCH, TNC_NO_PROGRESS,
)
from usermodel.arith import int_word, upow, usin, ucos, word_int
from usermodel.asked import (  # lane w1254: the asking instances
    ASK_RUNNING, ask_boundary, ask_keep, ask_kept, ask_load, ask_pending, ask_resumes, ask_store,
)

comptime UPF = MutPointer[Float32, MutUntrackedOrigin]

# (WOLFE_NOISE, GRAD_NOISE, CURV_EPS and STALLS are reasoned, not measured: they change where a solve near float32's
# resolution stops, the same way on every column; docs/plans/OPEN_WORK_0.9.2.md section G names their A/B)
comptime WOLFE_NOISE = Float32(2.384185791015625e-07)   # 2^-22 (N2)
comptime GRAD_NOISE = Float32(9.5367431640625e-07)      # 2^-20 (N7)
comptime WOLFE_BRACKETS = 20
comptime WOLFE_ZOOMS = 20
comptime WOLFE_AMAX = Float32(1.0e30)
comptime CG_DESCENT = Float32(0.01)                      # scipy's sigma_3
comptime PAIR_EPS = Float32(1.0e-10)                     # N4
comptime FD_STEP = Float32(3.4526698300124393e-04)       # 2^-11.5 (N5)
comptime CURV_EPS = Float32(3.0e-07)                     # N5
comptime LINE_MAXITER = 500                              # scipy's default maxiter of both scalar minimizers
comptime STALLS = 10                                     # N8
comptime DCSRCH_TRIALS = 99                              # scipy's maxiter 100, whose first call only sets up

# the search's words (the end of the problem's scratch)
comptime ST_STEP = 0
comptime ST_F = 1
comptime ST_EVALS = 2
comptime ST_SLOPE = 3
comptime ST_COUNT = 4  # Powell: the evaluations so far
comptime ST_OVER = 5   # Powell: 1 when maxfev stopped an evaluation
comptime ST_SR = 6     # Powell: the scalar minimizer's result words (SR_LEN)
comptime ST_LEN = ST_SR + SR_LEN
# CG (it runs no scalar minimizer: two of those words): g'g at the accepted point and the next direction's beta
comptime ST_GG = ST_SR
comptime ST_BETA = ST_SR + 1

comptime _VECTORS = 12  # the most n-vectors a method keeps (TNC)


@always_inline
def opt_line_scratch(n: Int, m: Int) -> Int:
    """Float32 words of one problem's scratch: the methods' n-vectors, the search's words, the objective's m."""
    return _VECTORS * n + ST_LEN + max(m, 1)


def _fg[ASKS: Bool = False](kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, g: PF, tmp: PF) -> Float32:
    """The objective at x, its gradient into g."""
    return opt_objective[ASKS](kind, x, n, A, b, m, alpha, g, True, tmp)


def _fv[ASKS: Bool = False](kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, tmp: PF) -> Float32:
    """The objective at x."""
    return opt_objective[ASKS](kind, x, n, A, b, m, alpha, tmp, False, tmp)


# ---- ASKS (lane w1254; usermodel/asked.mojo THE ASKING EVALUATOR and THE SAVED ITERATION): the instances of these bodies for
# an objective whose program calls the library. A holds the problem's tape and b its ask state. A run begins at the step the
# state saved, answers each evaluation from the tape, and leaves at the first one the tape cannot answer, before anything of
# that step is kept. A step is an iteration, and for Powell one line. The mark of a step is the count of the evaluations made
# before it. False, the default, everywhere: an instance without it holds none of these statements.


@always_inline
def _waits(b: PF) -> Bool:
    """Whether an evaluation of this run is pending (ASKS)."""
    return ask_pending(b) != ASK_RUNNING


@always_inline
def _whole(b: PF, k: Int) -> Int:
    """Kept number k of the saved step, a whole number (ASKS)."""
    return word_int(ask_kept(b, k))


@always_inline
def opt_method_saved_words(n: Int, matrix: Bool) -> Int:
    """The words a body of operation 5 saves of a step at most: four n-vectors, the search's words and, with `matrix`, an n x
    n matrix (BFGS's, Powell's directions, a formed or a kept Hessian)."""
    return 4 * n + ST_LEN + (n * n if matrix else 0)


@always_inline
def _axpy(dst: PF, x: PF, t: Float32, p: PF, n: Int):
    """dst = x + t p."""
    for j in range(n):  # small-loop(over the variables)
        dst[unsafe_offset=j] = _nd_add(x[unsafe_offset=j], _nd_mul(t, p[unsafe_offset=j]))


from optimize.linalg_body import opt_copy as _copy


@always_inline
def _sum_abs(v: PF, n: Int) -> Float32:
    var r = Float32(0)
    for j in range(n):  # small-loop(over the variables, ascending)
        r = _nd_add(r, opt_abs(v[unsafe_offset=j]))
    return r


def _vecnorm(v: PF, n: Int, ord: Float32) -> Float32:
    """scipy's `vecnorm`: the largest |v_i| for inf, the smallest for -inf, else (sum |v_i|^ord)^(1/ord)."""
    if ord == _nd_inf():
        return opt_norm_inf(v, n)
    if ord == Float32(2):
        return opt_sqrt(opt_dot(v, v, n))
    if ord == Float32(1):
        return _sum_abs(v, n)
    if ord == -_nd_inf():
        var lowest = opt_abs(v[unsafe_offset=0])
        for j in range(1, n):  # small-loop(over the variables)
            lowest = opt_min(lowest, opt_abs(v[unsafe_offset=j]))
        return lowest
    var acc = Float32(0)
    for j in range(n):  # small-loop(over the variables, ascending)
        acc = _nd_add(acc, upow(opt_abs(v[unsafe_offset=j]), ord))
    return upow(acc, _nd_div(Float32(1), ord))


@always_inline
def _first_step(f: Float32, f_old: Float32, gd: Float32) -> Float32:
    """N3."""
    if opt_abs(_nd_sub(f, f_old)) <= _nd_mul(WOLFE_NOISE, opt_abs(f)):
        return Float32(1)
    var a = opt_min(Float32(1), _nd_div(_nd_mul(Float32(2.02), _nd_sub(f, f_old)), gd))
    return a if a > Float32(0) else Float32(1)


@always_inline
def _interpolate(a: Float32, fa: Float32, da: Float32, b: Float32, fb: Float32, c: Float32, fc: Float32,
                 cubic: Bool) -> Float32:
    """scipy's `_cubicmin` (through a with its slope, b and c) or, without `cubic` or where the cubic has no minimum
    well inside, `_quadmin` (a with its slope, b), else the midpoint. In units of b - a, so that a short interval's
    powers do not underflow. A minimum within 0.2 (cubic) or 0.1 (quadratic) of the interval's ends is not taken."""
    var h = _nd_sub(b, a)
    var s = _nd_mul(da, h)
    var f1 = _nd_sub(_nd_sub(fb, fa), s)
    if cubic:
        var u = _nd_div(_nd_sub(c, a), h)
        var f2 = _nd_sub(_nd_sub(fc, fa), _nd_mul(s, u))
        var uu = _nd_mul(u, u)
        var den = _nd_mul(uu, _nd_sub(Float32(1), u))
        var ca = _nd_div(_nd_sub(_nd_mul(uu, f1), f2), den)
        var cb = _nd_div(_nd_sub(f2, _nd_mul(_nd_mul(uu, u), f1)), den)
        var rad = _nd_sub(_nd_mul(cb, cb), _nd_mul(_nd_mul(Float32(3), ca), s))
        if rad >= Float32(0):
            var t = _nd_div(_nd_sub(opt_sqrt(rad), cb), _nd_mul(Float32(3), ca))
            if t >= Float32(0.2) and t <= Float32(0.8):
                return _nd_add(a, _nd_mul(t, h))
    var q = _nd_div(-s, _nd_mul(Float32(2), f1))
    if q >= Float32(0.1) and q <= Float32(0.9):
        return _nd_add(a, _nd_mul(q, h))
    return _nd_add(a, _nd_mul(Float32(0.5), h))


@always_inline
def _next_beta(g: PF, gt: PF, gg: Float32, n: Int, st: PF):
    """Polak-Ribiere at the trial point: g'g there into st[ST_GG], beta >= 0 into st[ST_BETA]."""
    var g1 = opt_dot(gt, gt, n)
    st[unsafe_offset=ST_GG] = g1
    st[unsafe_offset=ST_BETA] = opt_max(Float32(0), _nd_div(_nd_sub(g1, opt_dot(g, gt, n)), gg))


@always_inline
def opt_wolfe[CG: Bool, ASKS: Bool = False](
    kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, p: PF, f0: Float32, gd0: Float32, first: Float32,
    amax: Float32, c1: Float32, c2: Float32, g: PF, gg: Float32, gtol: Float32, ord: Float32, xt: PF, gt: PF, tmp: PF,
    st: PF, brackets: Int = WOLFE_BRACKETS) -> Bool:
    """`opt_wolfe_kept` without a kept Hessian: the last five words are compiled out."""
    var never = False
    return opt_wolfe_kept[CG, False, ASKS](kind, x, n, A, b, m, alpha, p, f0, gd0, first, amax, c1, c2, g, gg, gtol, ord, xt,
                                           gt, tmp, st, brackets, A, A, A, A, never)


def opt_wolfe_kept[CG: Bool, KEPT: Bool, ASKS: Bool = False](
    kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, p: PF, f0: Float32, gd0: Float32, first: Float32,
    amax: Float32, c1: Float32, c2: Float32, g: PF, gg: Float32, gtol: Float32, ord: Float32, xt: PF, gt: PF, tmp: PF,
    st: PF, brackets: Int, B: PF, last: PF, qs: PF, mw: PF, mut fresh: Bool) -> Bool:
    """A step t along p with f(x + t p) <= f0 + c1 t gd0 (N2) and |g'p| <= c2 |gd0|, or with the first alone at t = amax
    (a bound was reached) or after `brackets` doublings (line_search's maxiter; every method's is WOLFE_BRACKETS).
    True: st[ST_STEP], st[ST_F], and xt, gt the point and its gradient. st[ST_EVALS] counts the evaluations. CG: also
    Gilbert and Nocedal's condition on the next Polak-Ribiere direction, or convergence; st[ST_GG] and st[ST_BETA] are
    that direction's, which the caller takes. KEPT: every trial point teaches the matrix B (kept_body.mojo `kept_learn`:
    `last`, `qs`, `mw`, `fresh`). ASKS: False too where a trial is pending; the caller reads which (`_waits`)."""
    var noise = _nd_mul(WOLFE_NOISE, opt_abs(f0))
    var curv = _nd_mul(-c2, gd0)
    var a_lo = Float32(0)
    var f_lo = f0
    var d_lo = gd0
    var a_hi = Float32(0)
    var f_hi = f0
    var a_rec = Float32(0)
    var f_rec = f0
    var zooming = False
    var zooms = 0
    var steps = 0
    var a = opt_min(first, amax)
    st[unsafe_offset=ST_EVALS] = Float32(0)
    while True:  # small-loop(over the trials, at most WOLFE_BRACKETS + WOLFE_ZOOMS)
        _axpy(xt, x, a, p, n)
        var fa = _fg[ASKS](kind, xt, n, A, b, m, alpha, gt, tmp)
        comptime if ASKS:
            if _waits(b):
                return False
        st[unsafe_offset=ST_EVALS] = st[unsafe_offset=ST_EVALS] + Float32(1)
        comptime if KEPT:
            kept_learn(B, n, last, xt, gt, qs, mw, fresh)
        var da = opt_dot(gt, p, n)
        var decreased = fa <= _nd_add(_nd_add(f0, _nd_mul(_nd_mul(c1, a), gd0)), noise)
        if decreased:
            var good = opt_abs(da) <= curv or a >= amax
            comptime if CG:
                if good:
                    _next_beta(g, gt, gg, n, st)
                    var next = _nd_sub(_nd_mul(st[unsafe_offset=ST_BETA], da), st[unsafe_offset=ST_GG])
                    if not (next <= _nd_mul(-CG_DESCENT, st[unsafe_offset=ST_GG])):
                        good = _vecnorm(gt, n, ord) <= gtol
            if good:
                st[unsafe_offset=ST_STEP] = a
                st[unsafe_offset=ST_F] = fa
                st[unsafe_offset=ST_SLOPE] = da
                return True
        if zooming:
            if not decreased or fa >= f_lo:
                a_rec = a_hi
                f_rec = f_hi
                a_hi = a
                f_hi = fa
            else:
                if _nd_mul(da, _nd_sub(a_hi, a_lo)) >= Float32(0):
                    a_rec = a_hi
                    f_rec = f_hi
                    a_hi = a_lo
                    f_hi = f_lo
                else:
                    a_rec = a_lo
                    f_rec = f_lo
                a_lo = a
                f_lo = fa
                d_lo = da
            zooms += 1
        else:
            if not decreased or (steps > 0 and fa >= f_lo):
                a_hi = a
                f_hi = fa
                zooming = True
            elif da >= Float32(0):
                a_hi = a_lo
                f_hi = f_lo
                a_lo = a
                f_lo = fa
                d_lo = da
                zooming = True
            else:
                steps += 1
                if steps >= brackets:
                    # f still falls after every doubling: the longest step is taken, as scipy's bracketing does
                    comptime if CG:
                        _next_beta(g, gt, gg, n, st)
                    st[unsafe_offset=ST_STEP] = a
                    st[unsafe_offset=ST_F] = fa
                    st[unsafe_offset=ST_SLOPE] = da
                    return True
                a_lo = a
                f_lo = fa
                d_lo = da
                a = opt_min(_nd_mul(Float32(2), a), amax)
                continue
        if zooms >= WOLFE_ZOOMS:
            return False
        a = _interpolate(a_lo, f_lo, d_lo, a_hi, f_hi, a_rec, f_rec, zooms > 0)
        if a == a_lo or a == a_hi:
            return False  # the interval holds no other float32


@always_inline
def _finish(info: PF, status: Int, it: Int, nfev: Int, njev: Int, f: Float32):
    info[unsafe_offset=XI_STATUS] = Float32(status)
    info[unsafe_offset=XI_ITER] = Float32(it)
    info[unsafe_offset=XI_NFEV] = Float32(nfev)
    info[unsafe_offset=XI_NJEV] = Float32(njev)
    info[unsafe_offset=XI_FUN] = f
    for k in range(XI_NHEV, XI_LEN):  # small-loop(the trust-region methods' words: written by them after this call)
        info[unsafe_offset=k] = Float32(0)


@always_inline
def _has_nan(x: PF, n: Int) -> Bool:
    for j in range(n):  # small-loop(over the variables)
        if opt_is_nan(x[unsafe_offset=j]):
            return True
    return False


def _opt_bfgs[ASKS: Bool = False](
    x: PF, n: Int, kind: Int, A: PF, b: PF, m: Int, alpha: Float32, maxiter: Int, pf: PF, ws: PF, jac: PF, H: PF,
    started: Bool, info: PF):
    """scipy's `_minimize_bfgs` from x (in place); the gradient at the result in jac, the inverse Hessian in H, which
    holds hess_inv0 when `started`. ASKS saves x, g and H at every iteration: a round asks one line search again."""
    var p = ws
    var xt = ws.unsafe_offset(n)
    var gt = ws.unsafe_offset(2 * n)
    var s = ws.unsafe_offset(3 * n)
    var y = ws.unsafe_offset(4 * n)
    var hy = ws.unsafe_offset(5 * n)
    var st = ws.unsafe_offset(_VECTORS * n)
    var tmp = st.unsafe_offset(ST_LEN)
    var g = jac
    var gtol = pf[unsafe_offset=XF_GTOL]
    var ord = pf[unsafe_offset=XF_NORM]
    var xrtol = pf[unsafe_offset=XF_XRTOL]
    if not started:
        _set_identity(H, n)
    var f = Float32(0)
    comptime if ASKS:
        if not ask_resumes(b):
            f = _fg[True](kind, x, n, A, b, m, alpha, g, tmp)
            if _waits(b):
                return
    else:
        f = _fg(kind, x, n, A, b, m, alpha, g, tmp)
    var nfev = 1
    var f_old = _nd_add(f, _nd_mul(Float32(0.5), opt_sqrt(opt_dot(g, g, n))))
    var gnorm = _vecnorm(g, n, ord)
    var steepest = gnorm
    var lowest = f
    var least = gnorm
    var stalls = 0
    var it = 0
    var status = MM_SUCCESS
    comptime if ASKS:
        if ask_resumes(b):
            ask_load(b, n, 0, x, n)
            ask_load(b, n, n, g, n)
            ask_load(b, n, 2 * n, H, n * n)
            f = ask_kept(b, 0)
            f_old = ask_kept(b, 1)
            steepest = ask_kept(b, 2)
            lowest = ask_kept(b, 3)
            least = ask_kept(b, 4)
            nfev = _whole(b, 5)
            it = _whole(b, 6)
            stalls = _whole(b, 7)
            gnorm = _vecnorm(g, n, ord)
    while gnorm > gtol and it < maxiter:  # small-loop(over the iterations, at most maxiter: a setting)
        comptime if ASKS:
            if ask_boundary(b, nfev):
                ask_store(b, n, 0, x, n)
                ask_store(b, n, n, g, n)
                ask_store(b, n, 2 * n, H, n * n)
                ask_keep(b, 0, f)
                ask_keep(b, 1, f_old)
                ask_keep(b, 2, steepest)
                ask_keep(b, 3, lowest)
                ask_keep(b, 4, least)
                ask_keep(b, 5, int_word(nfev))
                ask_keep(b, 6, int_word(it))
                ask_keep(b, 7, int_word(stalls))
        for i in range(n):  # small-loop(over the rows of H)
            p[unsafe_offset=i] = -opt_dot(H.unsafe_offset(i * n), g, n)
        var gd = opt_dot(g, p, n)
        if not (gd < Float32(0)) or not opt_wolfe[False, ASKS](
                kind, x, n, A, b, m, alpha, p, f, gd, _first_step(f, f_old, gd), WOLFE_AMAX, pf[unsafe_offset=XF_C1], pf[unsafe_offset=XF_C2], g,
                Float32(0), gtol, ord, xt, gt, tmp, st):
            comptime if ASKS:
                if _waits(b):
                    return
            if gd < Float32(0):
                nfev += Int(st[unsafe_offset=ST_EVALS])
            if not (gnorm <= _nd_mul(GRAD_NOISE, steepest)):  # N7
                status = MM_PRECISION
            break
        nfev += Int(st[unsafe_offset=ST_EVALS])
        var t = st[unsafe_offset=ST_STEP]
        for j in range(n):  # small-loop(over the variables)
            s[unsafe_offset=j] = _nd_sub(xt[unsafe_offset=j], x[unsafe_offset=j])
            y[unsafe_offset=j] = _nd_sub(gt[unsafe_offset=j], g[unsafe_offset=j])
        _copy(x, xt, n)
        _copy(g, gt, n)
        f_old = f
        f = st[unsafe_offset=ST_F]
        it += 1
        gnorm = _vecnorm(g, n, ord)
        steepest = opt_max(steepest, gnorm)
        if gnorm <= gtol:
            break
        stalls = stalls + 1 if (f >= lowest and gnorm >= least) else 0
        lowest = opt_min(lowest, f)
        least = opt_min(least, gnorm)
        if stalls >= STALLS:  # N8
            if not (gnorm <= _nd_mul(GRAD_NOISE, steepest)):
                status = MM_PRECISION
            break
        # scipy's |t p| <= xrtol (xrtol + |x|); with xrtol 0, its default, only a step of length 0 is that short, which
        # N8 ends: neither norm is formed
        if xrtol != Float32(0) and _nd_mul(t, opt_sqrt(opt_dot(p, p, n))) <= _nd_mul(
                xrtol, _nd_add(xrtol, opt_sqrt(opt_dot(x, x, n)))):
            break
        if not (opt_abs(f) < _nd_inf()):
            status = MM_PRECISION
            break
        if opt_dot(s, y, n) > _nd_mul(PAIR_EPS, opt_dot(y, y, n)):  # N4
            _bfgs(H, n, s, y, hy)
    if status == MM_SUCCESS:
        if it >= maxiter:
            status = MM_MAXITER
        elif opt_is_nan(gnorm) or opt_is_nan(f) or _has_nan(x, n):
            status = MM_NAN
    _finish(info, status, it, nfev, nfev, f)


def _opt_cg[ASKS: Bool = False](x: PF, n: Int, kind: Int, A: PF, b: PF, m: Int, alpha: Float32, maxiter: Int, pf: PF, ws: PF,
                                jac: PF, info: PF):
    """scipy's `_minimize_cg` from x (in place); the gradient at the result in jac. ASKS saves x, g and the direction at
    every iteration: a round asks one line search again."""
    var p = ws
    var xt = ws.unsafe_offset(n)
    var gt = ws.unsafe_offset(2 * n)
    var st = ws.unsafe_offset(_VECTORS * n)
    var tmp = st.unsafe_offset(ST_LEN)
    var g = jac
    var gtol = pf[unsafe_offset=XF_GTOL]
    var ord = pf[unsafe_offset=XF_NORM]
    var f = Float32(0)
    comptime if ASKS:
        if not ask_resumes(b):
            f = _fg[True](kind, x, n, A, b, m, alpha, g, tmp)
            if _waits(b):
                return
    else:
        f = _fg(kind, x, n, A, b, m, alpha, g, tmp)
    var nfev = 1
    var gg = opt_dot(g, g, n)
    var f_old = _nd_add(f, _nd_mul(Float32(0.5), opt_sqrt(gg)))
    var gnorm = _vecnorm(g, n, ord)
    var steepest = gnorm
    for j in range(n):  # small-loop(over the variables)
        p[unsafe_offset=j] = -g[unsafe_offset=j]
    var lowest = f
    var least = gnorm
    var stalls = 0
    var it = 0
    var status = MM_SUCCESS
    comptime if ASKS:
        if ask_resumes(b):
            ask_load(b, n, 0, x, n)
            ask_load(b, n, n, g, n)
            ask_load(b, n, 2 * n, p, n)
            f = ask_kept(b, 0)
            f_old = ask_kept(b, 1)
            steepest = ask_kept(b, 2)
            lowest = ask_kept(b, 3)
            least = ask_kept(b, 4)
            nfev = _whole(b, 5)
            it = _whole(b, 6)
            stalls = _whole(b, 7)
            gg = opt_dot(g, g, n)  # (the search formed the same fold of the same words)
            gnorm = _vecnorm(g, n, ord)
    while gnorm > gtol and it < maxiter:  # small-loop(over the iterations, at most maxiter: a setting)
        comptime if ASKS:
            if ask_boundary(b, nfev):
                ask_store(b, n, 0, x, n)
                ask_store(b, n, n, g, n)
                ask_store(b, n, 2 * n, p, n)
                ask_keep(b, 0, f)
                ask_keep(b, 1, f_old)
                ask_keep(b, 2, steepest)
                ask_keep(b, 3, lowest)
                ask_keep(b, 4, least)
                ask_keep(b, 5, int_word(nfev))
                ask_keep(b, 6, int_word(it))
                ask_keep(b, 7, int_word(stalls))
        var gd = opt_dot(g, p, n)
        if not (gd < Float32(0)) or not opt_wolfe[True, ASKS](
                kind, x, n, A, b, m, alpha, p, f, gd, _first_step(f, f_old, gd), WOLFE_AMAX, pf[unsafe_offset=XF_C1], pf[unsafe_offset=XF_C2], g,
                gg, gtol, ord, xt, gt, tmp, st):
            comptime if ASKS:
                if _waits(b):
                    return
            if gd < Float32(0):
                nfev += Int(st[unsafe_offset=ST_EVALS])
            if not (gnorm <= _nd_mul(GRAD_NOISE, steepest)):  # N7
                status = MM_PRECISION
            break
        nfev += Int(st[unsafe_offset=ST_EVALS])
        var beta = st[unsafe_offset=ST_BETA]  # the search formed it, and g'g, at the point it took
        for j in range(n):  # small-loop(over the variables)
            p[unsafe_offset=j] = _nd_sub(_nd_mul(beta, p[unsafe_offset=j]), gt[unsafe_offset=j])
        _copy(x, xt, n)
        _copy(g, gt, n)
        gg = st[unsafe_offset=ST_GG]
        f_old = f
        f = st[unsafe_offset=ST_F]
        gnorm = _vecnorm(g, n, ord)
        steepest = opt_max(steepest, gnorm)
        it += 1
        stalls = stalls + 1 if (f >= lowest and gnorm >= least) else 0
        lowest = opt_min(lowest, f)
        least = opt_min(least, gnorm)
        if stalls >= STALLS and gnorm > gtol:  # N8
            if not (gnorm <= _nd_mul(GRAD_NOISE, steepest)):
                status = MM_PRECISION
            break
    if status == MM_SUCCESS:
        if it >= maxiter:
            status = MM_MAXITER
        elif opt_is_nan(gnorm) or opt_is_nan(f) or _has_nan(x, n):
            status = MM_NAN
    _finish(info, status, it, nfev, nfev, f)


@always_inline
def _scaled_point(dst: PF, x: PF, h: Float32, sc: PF, v: PF, lo: PF, hi: PF, n: Int) -> Bool:
    """dst = x + h S v; True when it is outside the box."""
    var outside = False
    for j in range(n):  # small-loop(over the variables)
        var t = _nd_add(x[unsafe_offset=j], _nd_mul(h, _nd_mul(sc[unsafe_offset=j], v[unsafe_offset=j])))
        dst[unsafe_offset=j] = t
        outside = outside or t < lo[unsafe_offset=j] or t > hi[unsafe_offset=j]
    return outside


def _newton_direction[TNC: Bool, HOW: Int = HOW_EXACT, ASKS: Bool = False](
    kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, g: PF, gz: PF, sc: PF, free: PF, lo: PF, hi: PF,
    size: Float32, rel: Float32, absolute: Float32, fs: Float32, cap: Int, p: PF, ri: PF, ps: PF, ap: PF, xt: PF, gt: PF,
    tmp: PF, st: PF, scheme: Int = 0) -> Bool:
    """p, the conjugate gradients' answer to H p = -gz (scipy's `_minimize_newtoncg` inner loop); False when `cap`
    products were not enough (Newton-CG's stop; TNC truncates there). st[ST_EVALS] counts the gradients, st[ST_F] the
    products. With TNC in the scaled variables over the free ones (gz = fs S g there, 0 elsewhere; fs N9). `size` is |x|_2
    (TNC: of the scaled variables). `absolute` > 0: scipy's eps (N5). HOW_DIFFERENCE (Newton-CG): the products by `scheme`,
    hess='2-point', '3-point' or 'cs' (optimize/difference_body.mojo); `tmp` then holds 2 max(m, 1) words. HOW_KEPT: by the
    matrix BFGS or SR1 keeps, which `tmp` then is; no gradient is evaluated. ASKS: it ends where a gradient is pending."""
    var mag = _sum_abs(gz, n)
    var stop = _nd_mul(opt_min(Float32(0.5), opt_sqrt(mag)), mag)
    for j in range(n):  # small-loop(over the variables)
        p[unsafe_offset=j] = Float32(0)
        ri[unsafe_offset=j] = gz[unsafe_offset=j]
        ps[unsafe_offset=j] = -gz[unsafe_offset=j]
    var d0 = opt_dot(ri, ri, n)
    var reach = _nd_mul(rel, _nd_add(Float32(1), size))
    var evals = 0
    var made = 0
    var done = False
    for k in range(cap):  # small-loop(over the products, at most cap)
        if _sum_abs(ri, n) <= stop:
            done = True
            break
        var pn = opt_sqrt(opt_dot(ps, ps, n))
        made += 1
        comptime if HOW == HOW_KEPT:
            kept_times(tmp, ps, n, ap)
        elif HOW == HOW_DIFFERENCE:  # the caller's scheme (gt is xt + n: `difference_product`'s spare words)
            # 'cs' reads the gradient's words at x: the evaluation that found x, the start's or the search's last trial, left
            # them in `tmp`, and its products write only the words after them; a difference writes over those alone
            hessian_along[HOW, ASKS](scheme, kind, x, n, A, b, m, alpha, tmp, g, ps, ap, tmp.unsafe_offset(max(m, 1)), xt)
            comptime if ASKS:
                if _waits(b):
                    return False
            evals += difference_gradients(scheme)
        else:
            var h = absolute if absolute > Float32(0) else _nd_div(reach, pn)
            comptime if TNC:
                if _scaled_point(xt, x, h, sc, ps, lo, hi, n):  # outside: the other way, unless that leaves too
                    if _scaled_point(xt, x, -h, sc, ps, lo, hi, n):
                        _ = _scaled_point(xt, x, h, sc, ps, lo, hi, n)
                    else:
                        h = -h
            else:
                _axpy(xt, x, h, ps, n)
            _ = _fg[ASKS](kind, xt, n, A, b, m, alpha, gt, tmp)
            comptime if ASKS:
                if _waits(b):
                    return False
            evals += 1
            for j in range(n):  # small-loop(over the variables)
                var v = _nd_div(_nd_sub(gt[unsafe_offset=j], g[unsafe_offset=j]), h)
                comptime if TNC:
                    v = _nd_mul(_nd_mul(fs, sc[unsafe_offset=j]), v) if free[unsafe_offset=j] != Float32(0) else Float32(0)
                ap[unsafe_offset=j] = v
        var curv = opt_dot(ps, ap, n)
        var none = _nd_mul(_nd_mul(CURV_EPS, pn), opt_sqrt(opt_dot(ap, ap, n)))
        if not (curv > none):
            done = True
            if curv < -none and k == 0:
                var t = _nd_div(d0, -curv)
                for j in range(n):  # small-loop(over the variables): scipy's steepest descent fallback
                    p[unsafe_offset=j] = _nd_mul(-t, gz[unsafe_offset=j])
            break
        var a = _nd_div(d0, curv)
        _axpy(p, p, a, ps, n)
        _axpy(ri, ri, a, ap, n)
        var d1 = opt_dot(ri, ri, n)
        var beta = _nd_div(d1, d0)
        for j in range(n):  # small-loop(over the variables)
            ps[unsafe_offset=j] = _nd_sub(_nd_mul(beta, ps[unsafe_offset=j]), ri[unsafe_offset=j])
        d0 = d1
    if not done:
        done = _sum_abs(ri, n) <= stop
    st[unsafe_offset=ST_EVALS] = Float32(evals)
    st[unsafe_offset=ST_F] = Float32(made)
    if not (opt_dot(gz, p, n) < Float32(0)):  # N6
        for j in range(n):  # small-loop(over the variables)
            p[unsafe_offset=j] = -gz[unsafe_offset=j]
    return done


@always_inline
def opt_newton_kept_scratch(n: Int, m: Int) -> Int:
    """`opt_line_scratch`, then the matrix HOW_KEPT keeps."""
    return opt_line_scratch(n, m) + n * n


def _newton_search[KEPT: Bool, ASKS: Bool = False](
    kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, p: PF, f: Float32, gd: Float32, first: Float32,
    c1: Float32, c2: Float32, g: PF, xt: PF, gt: PF, tmp: PF, st: PF, B: PF, last: PF, qs: PF, mut fresh: Bool) -> Bool:
    """scipy's `_line_search_wolfe12`: More and Thuente's search (optimize/dcsrch_body.mojo; scipy's limits of a step 1e-8
    and 50, 100 trials), and where it finds no step `opt_wolfe_kept`. Answers as that one does (st[ST_F], st[ST_EVALS],
    xt, gt; tmp: the gradient's words at the point taken); N2's noise in both tests of the decrease. ASKS: False too where a
    trial is pending."""
    var search = DcSearch(first, f, gd, c1, c2, Float32(1.0e-14), Float32(1.0e-8), Float32(50))
    var noise = _nd_mul(WOLFE_NOISE, opt_abs(f))
    var calls = 0
    if search.begins():
        for _ in range(DCSRCH_TRIALS):  # small-loop(over the trials)
            if not (opt_abs(search.stp) < _nd_inf()):
                break
            _axpy(xt, x, search.stp, p, n)
            var ft = _fg[ASKS](kind, xt, n, A, b, m, alpha, gt, tmp)
            comptime if ASKS:
                if _waits(b):
                    return False
            calls += 1
            comptime if KEPT:
                kept_learn(B, n, last, xt, gt, qs, last.unsafe_offset(2 * n), fresh)
            var said = search.take[True](ft, opt_dot(gt, p, n), noise)
            if said == DC_FOUND:
                st[unsafe_offset=ST_F] = ft
                st[unsafe_offset=ST_EVALS] = Float32(calls)
                return True
            if said == DC_FAILED:
                break
    var ok = opt_wolfe_kept[False, KEPT, ASKS](kind, x, n, A, b, m, alpha, p, f, gd, first, WOLFE_AMAX, c1, c2, g, Float32(0),
                                               Float32(0), _nd_inf(), xt, gt, tmp, st, WOLFE_BRACKETS, B, last, qs,
                                               last.unsafe_offset(2 * n), fresh)
    st[unsafe_offset=ST_EVALS] = _nd_add(st[unsafe_offset=ST_EVALS], Float32(calls))
    return ok


def _opt_newton_cg[HOW: Int, ASKS: Bool = False](
    x: PF, n: Int, kind: Int, A: PF, b: PF, m: Int, alpha: Float32, maxiter: Int, pf: PF, ws: PF, jac: PF, info: PF,
    scheme: Int, qs: PF):
    """scipy's `_minimize_newtoncg` from x (in place) with neither hess nor hessp (HOW_EXACT), with hess the difference
    `scheme` (HOW_DIFFERENCE), or a matrix kept by BFGS or SR1 by the settings `qs` (HOW_KEPT: words.mojo KF_*; the unit
    matrix until its first update, one at every trial point of the line search, scipy's rule: the search forms the gradient
    there anyway); the gradient at the result in jac. info[XI_NHEV]: scipy's hcalls, the products of a difference, an
    iteration of a kept matrix, else 0. ASKS saves x, g and the kept matrix at every iteration: a round asks one iteration's
    products and searches again."""
    var p = ws
    var xt = ws.unsafe_offset(n)
    var gt = ws.unsafe_offset(2 * n)
    var ri = ws.unsafe_offset(3 * n)
    var ps = ws.unsafe_offset(4 * n)
    var ap = ws.unsafe_offset(5 * n)
    var st = ws.unsafe_offset(_VECTORS * n)
    var tmp = st.unsafe_offset(ST_LEN)
    var B = tmp             # HOW_KEPT: the matrix, which its products read in the place of the objective's words
    var last = ws.unsafe_offset(6 * n)   # HOW_KEPT: the point evaluated last, its gradient, and a product (TNC's vectors)
    var fresh = True        # HOW_KEPT: no update yet
    var nhev = 0
    comptime if HOW == HOW_KEPT:
        B = ws.unsafe_offset(opt_line_scratch(n, m))
        kept_unit(B, n, Float32(1))
    var g = jac
    var f = Float32(0)
    comptime if ASKS:
        if not ask_resumes(b):
            f = _fg[True](kind, x, n, A, b, m, alpha, g, tmp)
            if _waits(b):
                return
    else:
        f = _fg(kind, x, n, A, b, m, alpha, g, tmp)
    comptime if HOW == HOW_KEPT:
        kept_point(last, x, g, n)
    var nfev = 1
    var njev = 1
    var f_old = f
    var xtol = _nd_mul(Float32(n), pf[unsafe_offset=XF_XTOL])
    var update = _nd_inf()
    var gnorm = opt_norm_inf(g, n)
    var steepest = gnorm
    var lowest = f
    var least = gnorm
    var stalls = 0
    var it = 0
    var status = MM_SUCCESS
    comptime if ASKS:
        if ask_resumes(b):
            ask_load(b, n, 0, x, n)
            ask_load(b, n, n, g, n)
            ask_load(b, n, 2 * n, st, 5)
            comptime if HOW == HOW_KEPT:
                ask_load(b, n, 2 * n + ST_LEN, last, 2 * n)
                ask_load(b, n, 4 * n + ST_LEN, B, n * n)
            f = ask_kept(b, 0)
            f_old = ask_kept(b, 1)
            steepest = ask_kept(b, 2)
            lowest = ask_kept(b, 3)
            least = ask_kept(b, 4)
            nfev = _whole(b, 5)
            njev = _whole(b, 6)
            it = _whole(b, 7)
            update = st[unsafe_offset=0]
            stalls = Int(st[unsafe_offset=1])
            nhev = Int(st[unsafe_offset=2])
            fresh = st[unsafe_offset=3] != Float32(0)
            gnorm = opt_norm_inf(g, n)
    # small-loop(over the iterations, at most maxiter: a setting); N8
    while update > xtol and (it == 0 or update > _nd_mul(WOLFE_NOISE, _sum_abs(x, n))):
        comptime if ASKS:
            if ask_boundary(b, njev):
                st[unsafe_offset=0] = update
                st[unsafe_offset=1] = Float32(stalls)
                st[unsafe_offset=2] = Float32(nhev)
                st[unsafe_offset=3] = Float32(1) if fresh else Float32(0)
                ask_store(b, n, 0, x, n)
                ask_store(b, n, n, g, n)
                ask_store(b, n, 2 * n, st, 5)
                comptime if HOW == HOW_KEPT:
                    ask_store(b, n, 2 * n + ST_LEN, last, 2 * n)
                    ask_store(b, n, 4 * n + ST_LEN, B, n * n)
                ask_keep(b, 0, f)
                ask_keep(b, 1, f_old)
                ask_keep(b, 2, steepest)
                ask_keep(b, 3, lowest)
                ask_keep(b, 4, least)
                ask_keep(b, 5, int_word(nfev))
                ask_keep(b, 6, int_word(njev))
                ask_keep(b, 7, int_word(it))
        if it >= maxiter:
            status = MM_MAXITER
            break
        if gnorm == Float32(0):
            # a stationary point: no direction, and a step of length 0, which scipy takes and counts before it ends
            it += 1
            comptime if HOW == HOW_KEPT:
                nhev += 1
            break
        var solved = _newton_direction[False, HOW, ASKS](kind, x, n, A, b, m, alpha, g, g, g, g, g, g,
                                                         opt_sqrt(opt_dot(x, x, n)), FD_STEP, pf[unsafe_offset=XF_EPS], Float32(1), 20 * n,
                                                         p, ri, ps, ap, xt, gt, B, st, scheme)
        comptime if ASKS:
            if _waits(b):
                return
        njev += Int(st[unsafe_offset=ST_EVALS])
        comptime if HOW == HOW_DIFFERENCE:
            nhev += Int(st[unsafe_offset=ST_F])
        elif HOW == HOW_KEPT:
            nhev += 1
        if not solved:
            status = MM_CURVATURE
            break
        var gd = opt_dot(g, p, n)
        var first = _first_step(f, f_old, gd) if it > 0 else Float32(1)
        var ok = gd < Float32(0) and _newton_search[HOW == HOW_KEPT, ASKS](
            kind, x, n, A, b, m, alpha, p, f, gd, first, pf[unsafe_offset=XF_C1], pf[unsafe_offset=XF_C2], g, xt, gt, tmp, st, B, last, qs, fresh)
        comptime if ASKS:
            if _waits(b):
                return
        if gd < Float32(0):
            nfev += Int(st[unsafe_offset=ST_EVALS])
            njev += Int(st[unsafe_offset=ST_EVALS])
        if not ok:
            if not (gnorm <= _nd_mul(GRAD_NOISE, steepest)):  # N7
                status = MM_PRECISION
            break
        update = Float32(0)
        for j in range(n):  # small-loop(over the variables)
            update = _nd_add(update, opt_abs(_nd_sub(xt[unsafe_offset=j], x[unsafe_offset=j])))
        _copy(x, xt, n)
        _copy(g, gt, n)
        gnorm = opt_norm_inf(g, n)
        steepest = opt_max(steepest, gnorm)
        f_old = f
        f = st[unsafe_offset=ST_F]
        it += 1
        stalls = stalls + 1 if (f >= lowest and gnorm >= least) else 0
        lowest = opt_min(lowest, f)
        least = opt_min(least, gnorm)
        if stalls >= STALLS and update > xtol:  # N8
            if not (gnorm <= _nd_mul(GRAD_NOISE, steepest)):
                status = MM_PRECISION
            break
    if status == MM_SUCCESS and (opt_is_nan(f) or opt_is_nan(update)):
        status = MM_NAN
    _finish(info, status, it, nfev, njev, f)
    info[unsafe_offset=XI_NHEV] = Float32(nhev)


@always_inline
def _room(x: Float32, step: Float32, lo: Float32, hi: Float32) -> Float32:
    """The multiple of `step` at which x reaches its bound (inf: it never does)."""
    if step > Float32(0):
        return _nd_div(_nd_sub(hi, x), step)
    if step < Float32(0):
        return _nd_div(_nd_sub(lo, x), step)
    return _nd_inf()


@always_inline
def _scaled_direction(x: PF, p: PF, sc: PF, px: PF, lo: PF, hi: PF, stepmx: Float32, n: Int) -> Float32:
    """px = S p, and the largest step along it: scipy's stepmx over |p|_2, or the nearest bound."""
    var most = _nd_div(stepmx, opt_sqrt(opt_dot(p, p, n)))
    for j in range(n):  # small-loop(over the variables)
        px[unsafe_offset=j] = _nd_mul(sc[unsafe_offset=j], p[unsafe_offset=j])
        most = opt_min(most, _room(x[unsafe_offset=j], px[unsafe_offset=j], lo[unsafe_offset=j], hi[unsafe_offset=j]))
    return most


@always_inline
def _power_of_two(x: Float32) -> Float32:
    """The largest power of two not above a positive finite x."""
    return bitcast[DType.float32](bitcast[DType.uint32](x) & UInt32(0x7F800000))


def _opt_tnc[ASKS: Bool = False](
    x: PF, n: Int, kind: Int, A: PF, b: PF, m: Int, alpha: Float32, maxfun: Int, maxcg_in: Int, pf: PF, bounded: Bool,
    scaled: Bool, Cb: PF, ws: PF, jac: PF, info: PF):
    """The truncated Newton method with bounds from x (in place; module note); the gradient at the result in jac. The
    status is scipy's return code (TNC_*). `scaled`: the block holds scale and offset after the bounds (MW_SCALED). ASKS
    saves x and g at every iteration (the box and the scale come from x0, which a run is given again): a round asks one
    iteration's products and search again."""
    var p = ws
    var xt = ws.unsafe_offset(n)
    var gt = ws.unsafe_offset(2 * n)
    var ri = ws.unsafe_offset(3 * n)
    var ps = ws.unsafe_offset(4 * n)
    var ap = ws.unsafe_offset(5 * n)
    var gz = ws.unsafe_offset(6 * n)
    var sc = ws.unsafe_offset(7 * n)
    var free = ws.unsafe_offset(8 * n)
    var lo = ws.unsafe_offset(9 * n)
    var hi = ws.unsafe_offset(10 * n)
    var off = ws.unsafe_offset(11 * n)
    var st = ws.unsafe_offset(_VECTORS * n)
    var tmp = st.unsafe_offset(ST_LEN)
    var g = jac
    var inf = _nd_inf()
    if bounded or scaled:
        opt_min_bounds(Cb, 0, n, lo, hi)
    else:
        for j in range(n):  # small-loop(over the variables, once per problem)
            lo[unsafe_offset=j] = -inf
            hi[unsafe_offset=j] = inf
    for j in range(n):  # small-loop(over the variables, once per problem): x0 into the box, scipy's default scale
        x[unsafe_offset=j] = opt_clamp(x[unsafe_offset=j], lo[unsafe_offset=j], hi[unsafe_offset=j])
        var width = _nd_sub(hi[unsafe_offset=j], lo[unsafe_offset=j])
        var between = width < inf and width > Float32(0)
        sc[unsafe_offset=j] = width if between else _nd_add(Float32(1), opt_abs(x[unsafe_offset=j]))
        off[unsafe_offset=j] = _nd_mul(Float32(0.5), _nd_add(lo[unsafe_offset=j], hi[unsafe_offset=j])) if between else x[unsafe_offset=j]
        if scaled:
            var s = Cb[unsafe_offset=2 * n + j]
            var o = Cb[unsafe_offset=3 * n + j]
            if not opt_is_nan(s):
                sc[unsafe_offset=j] = opt_abs(s)
                if s == Float32(0):  # scipy: a zero scale holds the variable
                    lo[unsafe_offset=j] = x[unsafe_offset=j]
                    hi[unsafe_offset=j] = x[unsafe_offset=j]
                    sc[unsafe_offset=j] = Float32(1)
            if not opt_is_nan(o):
                off[unsafe_offset=j] = o
    var fs = Float32(1)  # N9
    var wide = pf[unsafe_offset=XF_RESCALE]
    var narrow = _nd_div(Float32(1), wide)
    var cap = maxcg_in if maxcg_in >= 0 else max(1, min(50, n // 2))
    var gtol = pf[unsafe_offset=XF_GTOL]
    var f = Float32(0)
    comptime if ASKS:
        if not ask_resumes(b):
            f = _fg[True](kind, x, n, A, b, m, alpha, g, tmp)
            if _waits(b):
                return
    else:
        f = _fg(kind, x, n, A, b, m, alpha, g, tmp)
    var nfev = 1
    var it = 0
    var status = TNC_LOCAL
    comptime if ASKS:
        if ask_resumes(b):
            ask_load(b, n, 0, x, n)
            ask_load(b, n, n, g, n)
            f = ask_kept(b, 0)
            fs = ask_kept(b, 1)
            nfev = _whole(b, 2)
            it = _whole(b, 3)
    while True:  # small-loop(over the iterations: every one evaluates the objective, at most maxfun times)
        comptime if ASKS:
            if ask_boundary(b, nfev):
                ask_store(b, n, 0, x, n)
                ask_store(b, n, n, g, n)
                ask_keep(b, 0, f)
                ask_keep(b, 1, fs)
                ask_keep(b, 2, int_word(nfev))
                ask_keep(b, 3, int_word(it))
        for j in range(n):  # small-loop(over the variables): held at a bound the gradient pushes into, or free
            var held = lo[unsafe_offset=j] == hi[unsafe_offset=j] or (x[unsafe_offset=j] <= lo[unsafe_offset=j] and g[unsafe_offset=j] > Float32(0)) or (x[unsafe_offset=j] >= hi[unsafe_offset=j] and g[unsafe_offset=j] < Float32(0))
            free[unsafe_offset=j] = Float32(0) if held else Float32(1)
            gz[unsafe_offset=j] = Float32(0) if held else _nd_mul(_nd_mul(fs, sc[unsafe_offset=j]), g[unsafe_offset=j])
        var pg = opt_sqrt(opt_dot(gz, gz, n))
        if pg > Float32(0) and pg < inf and (pg > wide or pg < narrow):  # N9
            var by = _power_of_two(opt_clamp(_nd_div(Float32(1), pg), Float32(1.0e-30), Float32(1.0e30)))
            fs = _nd_mul(fs, by)
            pg = _nd_mul(pg, by)
            for j in range(n):  # small-loop(over the variables)
                gz[unsafe_offset=j] = _nd_mul(by, gz[unsafe_offset=j])
        if pg <= _nd_mul(gtol, fs):
            status = TNC_LOCAL
            break
        if nfev >= maxfun:
            status = TNC_MAXFUN
            break
        var size = Float32(0)  # of the scaled variables (x - offset) / scale: scipy's xnorm
        for j in range(n):  # small-loop(over the variables)
            var u = _nd_div(_nd_sub(x[unsafe_offset=j], off[unsafe_offset=j]), sc[unsafe_offset=j])
            size = _nd_add(size, _nd_mul(u, u))
        _ = _newton_direction[True, HOW_EXACT, ASKS](kind, x, n, A, b, m, alpha, g, gz, sc, free, lo, hi, opt_sqrt(size),
                                                     pf[unsafe_offset=XF_EPS], Float32(0), fs, min(cap, maxfun - nfev), p, ri, ps, ap, xt,
                                                     gt, tmp, st)
        comptime if ASKS:
            if _waits(b):
                return
        nfev += Int(st[unsafe_offset=ST_EVALS])
        var most = _scaled_direction(x, p, sc, ap, lo, hi, pf[unsafe_offset=XF_STEPMX], n)
        if not (most > Float32(0)):
            # a free variable at its bound whose Newton step leaves the box: the steepest descent step does not
            for j in range(n):  # small-loop(over the variables)
                p[unsafe_offset=j] = -gz[unsafe_offset=j]
            most = _scaled_direction(x, p, sc, ap, lo, hi, pf[unsafe_offset=XF_STEPMX], n)
            if not (most > Float32(0)):
                status = TNC_NO_PROGRESS
                break
        var gd = _nd_div(opt_dot(gz, p, n), fs)  # the slope of f itself
        # scipy's `initialStep`: the step to the estimate of the minimum value, at most 1
        var first = Float32(1)
        var fall = opt_abs(_nd_sub(f, pf[unsafe_offset=XF_FMIN]))
        if _nd_mul(Float32(2), fall) <= -gd and fall >= WOLFE_NOISE:
            first = _nd_div(_nd_mul(Float32(-2), fall), gd)
        var ok = gd < Float32(0) and opt_wolfe[False, ASKS](kind, x, n, A, b, m, alpha, ap, f, gd, first, most, pf[unsafe_offset=XF_C1],
                                                            pf[unsafe_offset=XF_C2], g, Float32(0), Float32(0), inf, xt, gt, tmp, st)
        comptime if ASKS:
            if _waits(b):
                return
        if gd < Float32(0):
            nfev += Int(st[unsafe_offset=ST_EVALS])
        if not ok:
            status = TNC_MAXFUN if nfev >= maxfun else TNC_SEARCH
            break
        var t = st[unsafe_offset=ST_STEP]
        for j in range(n):  # small-loop(over the variables): the ones whose room was the step stop at their bound
            var v = opt_clamp(xt[unsafe_offset=j], lo[unsafe_offset=j], hi[unsafe_offset=j])
            if t >= most and _room(x[unsafe_offset=j], ap[unsafe_offset=j], lo[unsafe_offset=j], hi[unsafe_offset=j]) == most:
                v = hi[unsafe_offset=j] if ap[unsafe_offset=j] > Float32(0) else lo[unsafe_offset=j]
            x[unsafe_offset=j] = v
        _copy(g, gt, n)
        var fallen = _nd_sub(f, st[unsafe_offset=ST_F])  # N8: a rise inside the noise is no fall
        f = st[unsafe_offset=ST_F]
        it += 1
        if fallen <= pf[unsafe_offset=XF_FTOL]:
            status = TNC_F
            break
        if _nd_mul(t, opt_sqrt(opt_dot(p, p, n))) <= pf[unsafe_offset=XF_XTOL]:
            status = TNC_X
            break
    _finish(info, status, it, nfev, nfev, f)


# -------------------------------------------------------------------------------------------------------- Powell


@fieldwise_init
struct _LineFn[ASKS: Bool = False](Copyable, Movable, OptScalarFn):
    """f(x + t xi), counted: scipy's `myfunc` over `_wrap_scalar_function_maxfun_validation`. Past maxfev it answers
    NaN and marks st[ST_OVER] (scipy raises there): the caller drops the line. (A struct field cannot expose
    AnyOrigin: the pointers are held untracked, as optimize/min_methods_body.mojo's callers own their words.) ASKS: a
    pending value is 0, and so is every one after it: a flat line, which the scalar minimizers leave at their tolerance."""

    var kind: Int
    var x: UPF
    var n: Int
    var A: UPF
    var b: UPF
    var m: Int
    var alpha: Float32
    var xi: UPF
    var xt: UPF
    var tmp: UPF
    var st: UPF
    var maxfev: Int

    @always_inline
    def at(self, t: Float32) -> Float32:
        if Int(self.st[unsafe_offset=ST_COUNT]) >= self.maxfev:
            self.st[unsafe_offset=ST_OVER] = Float32(1)
            return _nd_nan()
        self.st[unsafe_offset=ST_COUNT] = self.st[unsafe_offset=ST_COUNT] + Float32(1)
        for j in range(self.n):  # small-loop(over the variables)
            self.xt[unsafe_offset=j] = _nd_add(self.x[unsafe_offset=j], _nd_mul(t, self.xi[unsafe_offset=j]))
        return _fv[Self.ASKS](self.kind, self.xt.unsafe_origin_cast[MutAnyOrigin](), self.n,
                              self.A.unsafe_origin_cast[MutAnyOrigin](), self.b.unsafe_origin_cast[MutAnyOrigin](), self.m,
                              self.alpha, self.tmp.unsafe_origin_cast[MutAnyOrigin]())


@always_inline
def _tan(t: Float32) -> Float32:
    return _nd_div(usin(t), ucos(t))


@fieldwise_init
struct _TanLineFn[ASKS: Bool = False](Copyable, Movable, OptScalarFn):
    """f(x + tan(u) xi): a line with one finite end, on a finite interval."""

    var line: _LineFn[Self.ASKS]

    @always_inline
    def at(self, t: Float32) -> Float32:
        return self.line.at(_tan(t))


def _line_room(x: PF, xi: PF, lo: PF, hi: PF, n: Int, span: PF):
    """scipy's `_line_for_search`: span[0], span[1] the steps between which x + t xi stays in the box (0, 0 when
    there is none)."""
    var least = -_nd_inf()
    var most = _nd_inf()
    for j in range(n):  # small-loop(over the variables)
        var d = xi[unsafe_offset=j]
        if d == Float32(0):
            continue
        var to_lo = _nd_div(_nd_sub(lo[unsafe_offset=j], x[unsafe_offset=j]), d)
        var to_hi = _nd_div(_nd_sub(hi[unsafe_offset=j], x[unsafe_offset=j]), d)
        least = opt_max(least, to_lo if d > Float32(0) else to_hi)
        most = opt_min(most, to_hi if d > Float32(0) else to_lo)
    if most < least:
        least = Float32(0)
        most = Float32(0)
    span[unsafe_offset=0] = least
    span[unsafe_offset=1] = most


def _powell_line[ASKS: Bool = False](
    kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, xi: PF, bounded: Bool, lo: PF, hi: PF, xtol: Float32,
    maxfev: Int, f: Float32, xt: PF, tmp: PF, st: PF) -> Float32:
    """scipy's `_linesearch_powell`: x moves to the least value along xi, xi becomes the move; the value there.
    Nothing moves when xi is zero or maxfev stopped the line (st[ST_OVER]). ASKS: nor where a value is pending."""
    if opt_norm_inf(xi, n) == Float32(0):
        return f
    var line = _LineFn[ASKS](kind, x.unsafe_origin_cast[MutUntrackedOrigin](), n, A.unsafe_origin_cast[MutUntrackedOrigin](),
                             b.unsafe_origin_cast[MutUntrackedOrigin](), m, alpha,
                             xi.unsafe_origin_cast[MutUntrackedOrigin](), xt.unsafe_origin_cast[MutUntrackedOrigin](),
                             tmp.unsafe_origin_cast[MutUntrackedOrigin](), st.unsafe_origin_cast[MutUntrackedOrigin](),
                             maxfev)
    var r = st.unsafe_offset(ST_SR)
    var least = -_nd_inf()
    var most = _nd_inf()
    if bounded:
        _line_room(x, xi, lo, hi, n, r)
        least = r[unsafe_offset=0]
        most = r[unsafe_offset=1]
    var t = Float32(0)
    if least == -_nd_inf() and most == _nd_inf():
        opt_scalar_min[_LineFn[ASKS], False](line, 2, Float32(0), Float32(1), Float32(0), _nd_mul(Float32(100), xtol),
                                             LINE_MAXITER, r)
        t = r[unsafe_offset=SR_X]
    elif least == -_nd_inf() or most == _nd_inf():
        var folded = _TanLineFn[ASKS](line^)
        opt_scalar_bounded(folded, as_atan(least), as_atan(most), xtol, LINE_MAXITER, r)
        t = _tan(r[unsafe_offset=SR_X])
    else:
        opt_scalar_bounded(line, least, most, xtol, LINE_MAXITER, r)
        t = r[unsafe_offset=SR_X]
    comptime if ASKS:
        if _waits(b):
            return f
    if st[unsafe_offset=ST_OVER] != Float32(0):
        return f
    for j in range(n):  # small-loop(over the variables)
        xi[unsafe_offset=j] = _nd_mul(t, xi[unsafe_offset=j])
        x[unsafe_offset=j] = _nd_add(x[unsafe_offset=j], xi[unsafe_offset=j])
    return r[unsafe_offset=SR_F]


def _powell_save(b: PF, n: Int, x: PF, x1: PF, D: PF, st: PF, f: Float32, fx: Float32, delta: Float32, big: Int, it: Int,
                 i: Int):
    """ASKS: a step of Powell's begins, the line along direction i, or (i = n) what follows an iteration's lines. Saved
    where an evaluation was made since the last step that was."""
    if ask_boundary(b, Int(st[unsafe_offset=ST_COUNT])):
        ask_store(b, n, 0, x, n)
        ask_store(b, n, n, x1, n)
        ask_store(b, n, 2 * n, D, n * n)
        ask_keep(b, 0, f)
        ask_keep(b, 1, fx)
        ask_keep(b, 2, delta)
        ask_keep(b, 3, int_word(big))
        ask_keep(b, 4, int_word(it))
        ask_keep(b, 5, int_word(i))
        ask_keep(b, 6, int_word(Int(st[unsafe_offset=ST_COUNT])))


def _opt_powell[ASKS: Bool = False](
    x: PF, n: Int, kind: Int, A: PF, b: PF, m: Int, alpha: Float32, maxiter: Int, maxfev: Int, pf: PF, bounded: Bool,
    Cb: PF, ws: PF, jac: PF, D: PF, started: Bool, info: PF):
    """scipy's `_minimize_powell` from x (in place); the directions in D (rows), which holds direc when `started`;
    jac is zero (no gradient is formed). ASKS saves x, the iteration's start and D before every line (`_powell_save`): a
    round asks one line again, the last with the extrapolated point before it."""
    var xi = ws
    var xt = ws.unsafe_offset(n)
    var x1 = ws.unsafe_offset(2 * n)
    var x2 = ws.unsafe_offset(3 * n)
    var lo = ws.unsafe_offset(4 * n)
    var hi = ws.unsafe_offset(5 * n)
    var st = ws.unsafe_offset(_VECTORS * n)
    var tmp = st.unsafe_offset(ST_LEN)
    var xtol = pf[unsafe_offset=XF_XTOL]
    if bounded:
        opt_min_bounds(Cb, 0, n, lo, hi)
    if not started:
        _set_identity(D, n)
    _copy(x1, x, n)
    var f = Float32(0)
    comptime if ASKS:
        if not ask_resumes(b):
            f = _fv[True](kind, x, n, A, b, m, alpha, tmp)
            if _waits(b):
                return
    else:
        f = _fv(kind, x, n, A, b, m, alpha, tmp)
    st[unsafe_offset=ST_COUNT] = Float32(1)
    st[unsafe_offset=ST_OVER] = Float32(0)
    var it = 0
    var begun = -1  # ASKS: the line this run begins at, in its first iteration
    comptime if ASKS:
        if ask_resumes(b):
            ask_load(b, n, 0, x, n)
            ask_load(b, n, n, x1, n)
            ask_load(b, n, 2 * n, D, n * n)
            f = ask_kept(b, 0)
            it = _whole(b, 4)
            begun = _whole(b, 5)
            st[unsafe_offset=ST_COUNT] = Float32(_whole(b, 6))
    while True:  # small-loop(over the iterations, at most maxiter: a setting)
        var fx = f
        var big = 0
        var delta = Float32(0)
        comptime if ASKS:
            if begun >= 0:
                fx = ask_kept(b, 1)
                delta = ask_kept(b, 2)
                big = _whole(b, 3)
        for i in range(n):  # small-loop(over the directions)
            comptime if ASKS:
                if i < begun:
                    continue
                _powell_save(b, n, x, x1, D, st, f, fx, delta, big, it, i)
            _copy(xi, D.unsafe_offset(i * n), n)
            var before = f
            f = _powell_line[ASKS](kind, x, n, A, b, m, alpha, xi, bounded, lo, hi, xtol, maxfev, f, xt, tmp, st)
            comptime if ASKS:
                if _waits(b):
                    return
            if st[unsafe_offset=ST_OVER] != Float32(0):
                break
            if _nd_sub(before, f) > delta:
                delta = _nd_sub(before, f)
                big = i
        if st[unsafe_offset=ST_OVER] != Float32(0):
            break
        comptime if ASKS:
            begun = -1
            _powell_save(b, n, x, x1, D, st, f, fx, delta, big, it, n)
        it += 1
        var bnd = _nd_add(_nd_mul(pf[unsafe_offset=XF_FTOL], _nd_add(opt_abs(fx), opt_abs(f))), Float32(1.0e-20))
        if _nd_mul(Float32(2), _nd_sub(fx, f)) <= bnd or Int(st[unsafe_offset=ST_COUNT]) >= maxfev or it >= maxiter:
            break
        if opt_is_nan(fx) and opt_is_nan(f):
            break
        # the extrapolated point
        for j in range(n):  # small-loop(over the variables)
            xi[unsafe_offset=j] = _nd_sub(x[unsafe_offset=j], x1[unsafe_offset=j])
        _copy(x1, x, n)
        var reach = Float32(1)
        if bounded:
            _line_room(x, xi, lo, hi, n, st.unsafe_offset(ST_SR))
            reach = opt_min(st[unsafe_offset=ST_SR + 1], Float32(1))
        _axpy(x2, x, reach, xi, n)
        var f2 = _fv[ASKS](kind, x2, n, A, b, m, alpha, tmp)
        comptime if ASKS:
            if _waits(b):
                return
        st[unsafe_offset=ST_COUNT] = st[unsafe_offset=ST_COUNT] + Float32(1)
        if fx > f2:
            var t = _nd_mul(Float32(2), _nd_sub(_nd_add(fx, f2), _nd_mul(Float32(2), f)))
            var a = _nd_sub(_nd_sub(fx, f), delta)
            t = _nd_mul(t, _nd_mul(a, a))
            var c = _nd_sub(fx, f2)
            t = _nd_sub(t, _nd_mul(delta, _nd_mul(c, c)))
            if t < Float32(0):
                f = _powell_line[ASKS](kind, x, n, A, b, m, alpha, xi, bounded, lo, hi, xtol, maxfev, f, xt, tmp, st)
                comptime if ASKS:
                    if _waits(b):
                        return
                if st[unsafe_offset=ST_OVER] != Float32(0):
                    break
                if opt_norm_inf(xi, n) != Float32(0):
                    _copy(D.unsafe_offset(big * n), D.unsafe_offset((n - 1) * n), n)
                    _copy(D.unsafe_offset((n - 1) * n), xi, n)
    var status = MM_SUCCESS
    var outside = False
    if bounded:
        for j in range(n):  # small-loop(over the variables)
            if x[unsafe_offset=j] < lo[unsafe_offset=j] or x[unsafe_offset=j] > hi[unsafe_offset=j]:
                outside = True
    if outside:
        status = MM_OUTSIDE
    elif Int(st[unsafe_offset=ST_COUNT]) >= maxfev:
        status = MM_MAXFEV
    elif it >= maxiter:
        status = MM_MAXITER
    elif opt_is_nan(f) or _has_nan(x, n):
        status = MM_NAN
    for j in range(n):  # small-loop(over the variables): no gradient is formed
        jac[unsafe_offset=j] = Float32(0)
    _finish(info, status, it, Int(st[unsafe_offset=ST_COUNT]), 0, f)
