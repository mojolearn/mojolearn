# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The trust-region minimizers of `mojolearn.optimize.minimize` (lane w730a), written ONCE: dogleg, trust-ncg,
trust-krylov and trust-exact (scipy.optimize's methods of these names) of one problem, called through
optimize/method_problem.mojo by the device kernels and the host task alike. The method is a compile-time parameter. The
Hessian is the objective's own, analytic (optimize/objective_body.mojo `opt_hessian_product`; a program's by forward
over reverse sweeps), or by a second compile-time word (HOW, lane w829), for trust-ncg and trust-krylov, whose Hessian
scipy lets a caller approximate, scipy's finite difference of its gradient (HOW_DIFFERENCE: optimize/difference_body.mojo)
or a matrix kept by BFGS or SR1 (HOW_KEPT: optimize/kept_body.mojo): no caller's function.

THE KEPT MATRIX is the unit matrix until its first update, and learns at every point tried, a step that is not taken too:
scipy's objective updates it wherever it is evaluated, and once more, by the same pair turned round, when it goes back to
the point it stayed at. (That one changes a matrix whose first update of the pair was damped: exception_strategy
'damp_update'.)

THE LOOP is scipy's `_minimize_trust_region`: a step of the quadratic model inside the radius, the ratio of the fall to
the predicted one, the radius a quarter below 1/4 and twice above 3/4 on the boundary, the step taken above eta. The
step's four rules, each scipy's:
    dogleg        _trustregion_dogleg.py: the Newton point by Cholesky, else the path through the Cauchy point
    trust-ncg     _trustregion_ncg.py: Steihaug's conjugate gradients
    trust-krylov  _trustregion_krylov.py (trlib's GLTR): the model's minimum over the Lanczos basis of the gradient,
                  a tridiagonal trust-region problem per basis size
    trust-exact   _trustregion_exact.py: More and Sorensen's iteration on the multiplier, by Cholesky
dogleg and trust-exact hold the Hessian whole (n products a point), the other two only its products.

THE PINNED DECISIONS:
  T1 every product `_nd_mul`, every sum an ascending fold from +0.0; the factor and its solves are linalg_body's.
  T2 FLOAT32'S NOISE: where the predicted fall is at most 2^-22 |f| the values cannot judge the step; it is taken when
     it lowers the gradient's norm, else the solve ends: a success when the gradient is at most 2^-20 of the largest one
     of the solve (N7 of optimize/min_methods_body.mojo), scipy's "bad approximation" above that. So no solve runs to
     maxiter on a gtol float32 cannot meet.
  T3 trust-krylov: one basis vector per product, each made orthogonal to all the earlier ones (trlib does not; float32
     loses them sooner); it ends when the residual beta_k |h_k| is at most eta |g|, eta min(1/2, |g|) inside the region
     and min(1/2, sqrt |g|) on its boundary (scipy's inexact=True: tol_rel -2 and -3), or 1e-6 for both
     (inexact=False: scipy's 1e-8 and 1e-6, the first below float32's resolution); at most n vectors.
  T4 trust-exact: scipy's k_easy 0.1, k_hard 0.2 and theta 0.01; "close to zero" is n 2^-23 |H|_inf. When no factor
     exists within subproblem_maxiter the step is the steepest descent one of the radius' length.
  T5 trust-ncg and trust-krylov: a step that is not taken leaves the point where it was, and neither the directions nor the
     basis depend on the radius: the next step takes them as they stand. nhev, and njev by differences, keep scipy's meaning:
     every product a step reads is counted at that step, one taken as it stands too. Not with HOW_KEPT, whose matrix the
     trial changed, nor over a replay's rounds.
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from optimize.linalg_body import (
    PF, opt_abs, opt_sqrt, opt_max, opt_min, opt_norm_inf, opt_dot, opt_matvec, opt_is_nan, opt_cholesky_upto,
    opt_backward_solve_ld, opt_cholesky_solve,
)
from optimize.linalg_body import opt_copy as _copy, opt_norm2 as _norm
from optimize.min_methods_body import _fg, _axpy, _finish, _has_nan, _waits, WOLFE_NOISE, GRAD_NOISE
from optimize.difference_body import DIFF_ASKED, HOW_DIFFERENCE, HOW_EXACT, HOW_KEPT, difference_gradients, hessian_along
from optimize.given_product import given_hessian  # lane w1432
from usermodel.asked import ask_exact  # lane w1401: whether an asked objective's products are the replay's own
from optimize.usermodel_objective import OBJ_ASKED
from optimize.kept_body import kept_learn, kept_point, kept_unit
from optimize.objective_body import opt_hessian_product
from optimize.words import (
    XF_GTOL, XF_RADIUS, XF_MAX_RADIUS, XF_ETA, XI_NHEV, MIN_DOGLEG, MIN_TRUST_NCG, MIN_TRUST_EXACT,
    MM_SUCCESS, MM_MAXITER, MM_NAN, MM_NO_MODEL, MM_NOT_PSD,
)
from pmx.words import pmx_forward_solve
from usermodel.arith import int_word, word_int
from usermodel.asked import ask_boundary, ask_keep, ask_kept, ask_load, ask_resumes, ask_store  # lane w1254: ASKS

comptime EPS32 = Float32(1.1920928955078125e-07)
comptime K_EASY = Float32(0.1)
comptime K_HARD = Float32(0.2)
comptime UPDATE_COEFF = Float32(0.01)
comptime TRI_TRIALS = 60       # values of the multiplier for one tridiagonal problem
comptime TRI_EASY = Float32(1.0e-3)
comptime _VECTORS = 10


@always_inline
def opt_trust_scratch(n: Int, m: Int) -> Int:
    """Float32 words of one problem's scratch: ten n-vectors, one n x n matrix (the factor, or the Lanczos basis), and
    three blocks of the objective's m words (the state at x, at the trial point, a product's own)."""
    return _VECTORS * n + n * n + 3 * max(m, 1)


@always_inline
def opt_trust_kept_scratch(n: Int, m: Int) -> Int:
    """`opt_trust_scratch`, then what HOW_KEPT holds: the matrix and three n-vectors."""
    return opt_trust_scratch(n, m) + n * n + 3 * n


@always_inline
def _boundary(z: PF, d: PF, n: Int, radius: Float32, mut ta: Float32, mut tb: Float32):
    """scipy's `get_boundaries_intersections`: the two t with |z + t d| = radius, ta <= tb."""
    var a = opt_dot(d, d, n)
    var b = _nd_mul(Float32(2), opt_dot(z, d, n))
    var c = _nd_sub(opt_dot(z, z, n), _nd_mul(radius, radius))
    var disc = _nd_sub(_nd_mul(b, b), _nd_mul(Float32(4), _nd_mul(a, c)))
    var root = opt_sqrt(opt_max(Float32(0), disc))
    var aux = _nd_add(b, root if b >= Float32(0) else -root)
    var t1 = _nd_div(-aux, _nd_mul(Float32(2), a))
    var t2 = _nd_div(_nd_mul(Float32(-2), c), aux) if aux != Float32(0) else -t1
    ta = opt_min(t1, t2)
    tb = opt_max(t1, t2)


@always_inline
def _steepest(g: PF, n: Int, gnorm: Float32, radius: Float32, p: PF):
    """p = -radius g / |g|."""
    var t = _nd_div(-radius, gnorm)
    for j in range(n):  # small-loop(over the variables)
        p[unsafe_offset=j] = _nd_mul(t, g[unsafe_offset=j])


def _dogleg_step(H: PF, L: PF, factored: Bool, n: Int, g: PF, radius: Float32, p: PF, u: PF, w: PF,
                 mut hits: Bool) -> Bool:
    """`DoglegSubproblem.solve`; False when the Hessian has no Cholesky factor. `factored`: L holds this Hessian's
    factor already (the last step was not taken: only the radius changed)."""
    if not factored:
        _copy(L, H, n * n)
        var pivot = Float32(0)
        if opt_cholesky_upto(L, n, pivot) < n:
            return False
    for j in range(n):  # small-loop(over the variables)
        p[unsafe_offset=j] = -g[unsafe_offset=j]
    opt_cholesky_solve(L, n, p)
    hits = False
    if _norm(p, n) < radius:
        return True
    hits = True
    opt_matvec(H, n, n, g, w)
    var t = _nd_div(-opt_dot(g, g, n), opt_dot(g, w, n))
    for j in range(n):  # small-loop(over the variables): the Cauchy point
        u[unsafe_offset=j] = _nd_mul(t, g[unsafe_offset=j])
    var size = _norm(u, n)
    if size >= radius:
        var cut = _nd_div(radius, size)
        for j in range(n):  # small-loop(over the variables)
            p[unsafe_offset=j] = _nd_mul(cut, u[unsafe_offset=j])
        return True
    for j in range(n):  # small-loop(over the variables)
        w[unsafe_offset=j] = _nd_sub(p[unsafe_offset=j], u[unsafe_offset=j])
    var ta = Float32(0)
    var tb = Float32(0)
    _boundary(u, w, n, radius, ta, tb)
    _axpy(p, u, tb, w, n)
    return True


comptime NCG_NONE = 0    # how the last run of `_ncg_step` ended: its directions are not kept,
comptime NCG_INSIDE = 1  # by its tolerance,
comptime NCG_EDGE = 2    # on the boundary,
comptime NCG_BENT = 3    # along a direction without positive curvature


def _ncg_end(x0: PF, d: PF, n: Int, radius: Float32, curv: Float32, slope: Float32, p: PF):
    """p = the better end of the line from x0 along d through the ball: the model along x0 + t d is its value at x0 plus
    t (g + H x0)'d + 1/2 t^2 curv, and g + H x0 is the residual, whose product with d is `slope`."""
    var ta = Float32(0)
    var tb = Float32(0)
    _boundary(x0, d, n, radius, ta, tb)
    var half = _nd_mul(Float32(0.5), curv)
    var fa = _nd_mul(ta, _nd_add(slope, _nd_mul(ta, half)))
    var fb = _nd_mul(tb, _nd_add(slope, _nd_mul(tb, half)))
    _axpy(p, x0, ta if fa < fb else tb, d, n)


def _ncg_again(n: Int, radius: Float32, p: PF, D: PF, ts: PF, steps: Int, end: Int, curv: Float32, slope: Float32, zn: PF,
               mut hits: Bool) -> Int:
    """`_ncg_step` at the same point under another radius: its directions do not depend on the radius, so they are walked as
    they were kept and no product is made. The directions walked, which is the count of products `_ncg_step` would answer
    (T5); 0 where the walk would go on past the last of them."""
    hits = True
    for j in range(n):  # small-loop(over the variables)
        p[unsafe_offset=j] = Float32(0)
    for k in range(steps):  # small-loop(over the directions kept, at most n)
        var d = D.unsafe_offset(k * n)
        if end == NCG_BENT and k == steps - 1:
            _ncg_end(p, d, n, radius, curv, slope, p)
            return steps
        _axpy(zn, p, ts[unsafe_offset=k], d, n)
        if _norm(zn, n) >= radius:
            var ta = Float32(0)
            var tb = Float32(0)
            _boundary(p, d, n, radius, ta, tb)
            _axpy(p, p, tb, d, n)
            return k + 1
        _copy(p, zn, n)
    hits = False
    return steps if end == NCG_INSIDE else 0


def _ncg_step[HOW: Int, ASKS: Bool = False](
    kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, state: PF, work: PF, g: PF, gnorm: Float32,
    radius: Float32, p: PF, r: PF, D: PF, ts: PF, bd: PF, zn: PF, scheme: Int, spare: PF, mut hits: Bool, mut steps: Int,
    mut end: Int, mut curv: Float32, mut slope: Float32) -> Int:
    """`CGSteihaugSubproblem.solve`: the step in p; returns the Hessian products used. Exact arithmetic ends it within
    n products; 20 n (Newton-CG's cap) bounds the rounding. ASKS: it ends where a product is pending. D holds the directions, a
    row a product, and ts how far each went, for `_ncg_again`; `steps` of them, and `end`, `curv`, `slope` of the last. Past n
    products the last row is written over, and nothing is kept."""
    var tolerance = _nd_mul(opt_min(Float32(0.5), opt_sqrt(gnorm)), gnorm)
    hits = False
    end = NCG_NONE
    var d = D
    for j in range(n):  # small-loop(over the variables)
        p[unsafe_offset=j] = Float32(0)
        r[unsafe_offset=j] = g[unsafe_offset=j]
        d[unsafe_offset=j] = -g[unsafe_offset=j]
    var rr = opt_dot(r, r, n)
    var calls = 0
    for _ in range(20 * n):  # small-loop(over the products)
        hessian_along[HOW, ASKS](scheme, kind, x, n, A, b, m, alpha, state, g, d, bd, work, spare)
        comptime if ASKS:
            if _waits(b):
                return calls
        calls += 1
        steps = calls
        curv = opt_dot(d, bd, n)
        if not (curv > Float32(0)):
            slope = opt_dot(r, d, n)
            _ncg_end(p, d, n, radius, curv, slope, p)
            hits = True
            end = NCG_BENT if calls <= n else NCG_NONE
            return calls
        var t = _nd_div(rr, curv)
        ts[unsafe_offset=min(calls, n) - 1] = t
        _axpy(zn, p, t, d, n)
        if _norm(zn, n) >= radius:
            var ta = Float32(0)
            var tb = Float32(0)
            _boundary(p, d, n, radius, ta, tb)
            _axpy(p, p, tb, d, n)
            hits = True
            end = NCG_EDGE if calls <= n else NCG_NONE
            return calls
        _copy(p, zn, n)
        _axpy(r, r, t, bd, n)
        var next = opt_dot(r, r, n)
        if opt_sqrt(next) < tolerance:
            end = NCG_INSIDE if calls <= n else NCG_NONE
            return calls
        var beta = _nd_div(next, rr)
        var then = D.unsafe_offset(min(calls, n - 1) * n)
        for j in range(n):  # small-loop(over the variables)
            then[unsafe_offset=j] = _nd_sub(_nd_mul(beta, d[unsafe_offset=j]), r[unsafe_offset=j])
        d = then
        rr = next
    return calls


@always_inline
def _tri_solve(dg: PF, of: PF, k: Int, lam: Float32, first: Float32, h: PF, piv: PF, mut size: Float32,
               mut energy: Float32) -> Bool:
    """(T + lam I) h = first e_1 for the k x k tridiagonal T (dg, of) by its L D L^T; |h| in `size`, h'(T + lam I)^-1 h
    in `energy`. False when a pivot is not positive."""
    piv[unsafe_offset=0] = _nd_add(dg[unsafe_offset=0], lam)
    if not (piv[unsafe_offset=0] > Float32(0)):
        return False
    h[unsafe_offset=0] = first
    for i in range(1, k):  # small-loop(over the rows)
        var l = _nd_div(of[unsafe_offset=i - 1], piv[unsafe_offset=i - 1])
        piv[unsafe_offset=i] = _nd_sub(_nd_add(dg[unsafe_offset=i], lam), _nd_mul(l, of[unsafe_offset=i - 1]))
        if not (piv[unsafe_offset=i] > Float32(0)):
            return False
        h[unsafe_offset=i] = _nd_mul(-l, h[unsafe_offset=i - 1])
    h[unsafe_offset=k - 1] = _nd_div(h[unsafe_offset=k - 1], piv[unsafe_offset=k - 1])
    var i = k - 2
    while i >= 0:  # small-loop(over the rows, last first)
        h[unsafe_offset=i] = _nd_div(_nd_sub(h[unsafe_offset=i], _nd_mul(of[unsafe_offset=i], h[unsafe_offset=i + 1])), piv[unsafe_offset=i])
        i -= 1
    size = _norm(h, k)
    var y = h[unsafe_offset=0]
    energy = _nd_div(_nd_mul(y, y), piv[unsafe_offset=0])
    for j in range(1, k):  # small-loop(over the rows): L y = h
        y = _nd_sub(h[unsafe_offset=j], _nd_mul(_nd_div(of[unsafe_offset=j - 1], piv[unsafe_offset=j - 1]), y))
        energy = _nd_add(energy, _nd_div(_nd_mul(y, y), piv[unsafe_offset=j]))
    return True


def _tri_region(dg: PF, of: PF, k: Int, gnorm: Float32, radius: Float32, h: PF, piv: PF) -> Bool:
    """The least of |g| h_1 + 1/2 h'T h over |h| <= radius; True when it lies on the boundary. Newton's iteration on
    1 / |h(lam)| between a multiplier known too small and one known large enough (More and Sorensen)."""
    var size = Float32(0)
    var energy = Float32(0)
    if _tri_solve(dg, of, k, Float32(0), -gnorm, h, piv, size, energy) and size <= radius:
        return False
    var wide = Float32(0)
    for i in range(k):  # small-loop(over the rows): Gershgorin's bound of |T|
        var row = opt_abs(dg[unsafe_offset=i])
        if i > 0:
            row = _nd_add(row, opt_abs(of[unsafe_offset=i - 1]))
        if i + 1 < k:
            row = _nd_add(row, opt_abs(of[unsafe_offset=i]))
        wide = opt_max(wide, row)
    var lo = Float32(0)
    var hi = _nd_add(_nd_div(gnorm, radius), wide)
    var lam = _nd_mul(UPDATE_COEFF, hi)
    var solved = False
    for _ in range(TRI_TRIALS):  # small-loop(over the multipliers)
        var next = Float32(-1)
        solved = _tri_solve(dg, of, k, lam, -gnorm, h, piv, size, energy)
        if not solved:
            lo = opt_max(lo, lam)
        else:
            var excess = _nd_sub(size, radius)
            if opt_abs(excess) <= _nd_mul(TRI_EASY, radius):
                break
            if excess > Float32(0):
                lo = opt_max(lo, lam)
            else:
                hi = opt_min(hi, lam)
            next = _nd_add(lam, _nd_mul(_nd_div(_nd_mul(size, size), energy), _nd_div(excess, radius)))
        if not (next > lo and next < hi):
            next = opt_max(opt_sqrt(_nd_mul(lo, hi)), _nd_add(lo, _nd_mul(UPDATE_COEFF, _nd_sub(hi, lo))))
        if next == lam:
            break
        lam = next
    if not solved and not _tri_solve(dg, of, k, hi, -gnorm, h, piv, size, energy):
        h[unsafe_offset=0] = -radius
        for i in range(1, k):  # small-loop(over the rows)
            h[unsafe_offset=i] = Float32(0)
        return True
    if size > radius:
        var cut = _nd_div(radius, size)
        for i in range(k):  # small-loop(over the rows)
            h[unsafe_offset=i] = _nd_mul(cut, h[unsafe_offset=i])
    return True


def _krylov_step[HOW: Int, ASKS: Bool = False](
    kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, state: PF, work: PF, g: PF, gnorm: Float32,
    radius: Float32, inexact: Bool, Q: PF, p: PF, dg: PF, of: PF, h: PF, piv: PF, hv: PF, scheme: Int, spare: PF,
    mut hits: Bool, mut built: Int, mut reach: Float32) -> Int:
    """trust-krylov's step (T3) in p; returns the Hessian products read (T5). Q holds the basis, a row a vector. ASKS: it ends
    where a product is pending. `built`: the products made at this point already, 0 at a new one. The basis does not depend
    on the radius: Q, dg and of hold it, hv what the last product left over and `reach` that product's size."""
    var inner = Float32(1.0e-6)
    var outer = Float32(1.0e-6)
    if inexact:
        inner = opt_min(Float32(0.5), gnorm)
        outer = opt_min(Float32(0.5), opt_sqrt(gnorm))
    var held = built
    if held == 0:
        for j in range(n):  # small-loop(over the variables)
            Q[unsafe_offset=j] = _nd_div(g[unsafe_offset=j], gnorm)
    var k = 0
    while True:  # small-loop(over the basis vectors, at most n)
        if k >= held:
            var q = Q.unsafe_offset(k * n)
            hessian_along[HOW, ASKS](scheme, kind, x, n, A, b, m, alpha, state, g, q, hv, work, spare)
            comptime if ASKS:
                if _waits(b):
                    return k
            var curv = opt_dot(q, hv, n)
            dg[unsafe_offset=k] = curv
            reach = opt_max(opt_abs(curv), _norm(hv, n))
            built = k + 1
        k += 1
        hits = _tri_region(dg, of, k, gnorm, radius, h, piv)
        if k == n:
            break
        if k > held:
            for i in range(k):  # small-loop(over the basis): hv less its part in the basis
                var c = opt_dot(Q.unsafe_offset(i * n), hv, n)
                _axpy(hv, hv, -c, Q.unsafe_offset(i * n), n)
        var beta = of[unsafe_offset=k - 1] if k < held else _norm(hv, n)
        if _nd_mul(beta, opt_abs(h[unsafe_offset=k - 1])) <= _nd_mul(outer if hits else inner, gnorm):
            break
        if k < held:
            continue  # (the vector after this one stands)
        if not (beta > _nd_mul(_nd_mul(Float32(n), EPS32), reach)):
            break  # the basis spans an invariant space: the answer is exact in it
        of[unsafe_offset=k - 1] = beta
        for j in range(n):  # small-loop(over the variables)
            Q[unsafe_offset=k * n + j] = _nd_div(hv[unsafe_offset=j], beta)
    for j in range(n):  # small-loop(over the variables): p = Q'h
        var acc = Float32(0)
        for i in range(k):  # small-loop(over the basis, ascending)
            acc = _nd_add(acc, _nd_mul(h[unsafe_offset=i], Q[unsafe_offset=i * n + j]))
        p[unsafe_offset=j] = acc
    return k


@always_inline
def _damped(H: PF, n: Int, lam: Float32, L: PF, mut pivot: Float32) -> Int:
    """The Cholesky factor of H + lam I into L (linalg_body `opt_cholesky_upto`)."""
    _copy(L, H, n * n)
    for j in range(n):  # small-loop(over the diagonal)
        L[unsafe_offset=j * n + j] = _nd_add(L[unsafe_offset=j * n + j], lam)
    return opt_cholesky_upto(L, n, pivot)


def _smallest_singular(L: PF, n: Int, z: PF, w: PF, t: PF) -> Float32:
    """scipy's `estimate_smallest_singular_value` of U = L^T: U'w = e with the signs of e chosen to make w large, then
    U z = w; the value |w| / |z|, z made a unit vector."""
    for j in range(n):  # small-loop(over the unknowns)
        t[unsafe_offset=j] = Float32(0)
    for k in range(n):  # small-loop(over the unknowns)
        var d = L[unsafe_offset=k * n + k]
        var wp = _nd_div(_nd_sub(Float32(1), t[unsafe_offset=k]), d)
        var wm = _nd_div(_nd_sub(Float32(-1), t[unsafe_offset=k]), d)
        var sp = opt_abs(wp)
        var sm = opt_abs(wm)
        for i in range(k + 1, n):  # small-loop(over the later rows)
            sp = _nd_add(sp, opt_abs(_nd_add(t[unsafe_offset=i], _nd_mul(L[unsafe_offset=i * n + k], wp))))
            sm = _nd_add(sm, opt_abs(_nd_add(t[unsafe_offset=i], _nd_mul(L[unsafe_offset=i * n + k], wm))))
        w[unsafe_offset=k] = wp if sp >= sm else wm
        for i in range(k + 1, n):  # small-loop(over the later rows)
            t[unsafe_offset=i] = _nd_add(t[unsafe_offset=i], _nd_mul(L[unsafe_offset=i * n + k], w[unsafe_offset=k]))
    _copy(z, w, n)
    opt_backward_solve_ld(L, n, n, z)
    var size = _norm(z, n)
    var value = _nd_div(_norm(w, n), size)
    for j in range(n):  # small-loop(over the unknowns)
        z[unsafe_offset=j] = _nd_div(z[unsafe_offset=j], size)
    return value


@always_inline
def _between(lo: Float32, hi: Float32) -> Float32:
    """scipy's next multiplier inside an uncertainty interval."""
    return opt_max(opt_sqrt(opt_abs(_nd_mul(lo, hi))), _nd_add(lo, _nd_mul(UPDATE_COEFF, _nd_sub(hi, lo))))


def _exact_step(H: PF, L: PF, n: Int, g: PF, gnorm: Float32, radius: Float32, maxiter: Int, p: PF, w: PF, z: PF,
                t: PF, mut lower: Float32, mut before: Float32) -> Bool:
    """`IterativeSubproblem.solve` in p; True when it lies on the boundary. `lower` and `before`: the last solve's
    lower bound of the multiplier and radius at this point (`before` < 0: none)."""
    var g_lo = _nd_inf()
    var g_hi = -_nd_inf()
    var h_inf = Float32(0)
    var fro = Float32(0)
    var least = _nd_inf()
    for i in range(n):  # small-loop(over the rows of H): Gershgorin's bounds and the norms
        var row = Float32(0)
        for j in range(n):  # small-loop(over one row)
            var v = H[unsafe_offset=i * n + j]
            row = _nd_add(row, opt_abs(v))
            fro = _nd_add(fro, _nd_mul(v, v))
        var d = H[unsafe_offset=i * n + i]
        g_lo = opt_min(g_lo, _nd_sub(_nd_add(d, opt_abs(d)), row))
        g_hi = opt_max(g_hi, _nd_add(_nd_sub(d, opt_abs(d)), row))
        h_inf = opt_max(h_inf, row)
        least = opt_min(least, d)
    fro = opt_sqrt(fro)
    var ratio = _nd_div(gnorm, radius)
    var hi = opt_max(Float32(0), _nd_add(ratio, opt_min(-g_lo, opt_min(fro, h_inf))))
    var lo = opt_max(opt_max(Float32(0), -least), _nd_sub(ratio, opt_min(g_hi, opt_min(fro, h_inf))))
    if radius < before:
        lo = opt_max(lower, lo)
    var lam = Float32(0) if lo == Float32(0) else _between(lo, hi)
    var tiny = _nd_mul(_nd_mul(Float32(n), EPS32), h_inf)
    var hits = True
    var ready = False
    var have = False
    var pivot = Float32(0)
    var column = n
    for _ in range(maxiter):  # small-loop(over the multipliers, at most subproblem_maxiter)
        if not ready:
            column = _damped(H, n, lam, L, pivot)
        ready = False
        if column == n and gnorm > tiny:
            for j in range(n):  # small-loop(over the variables)
                p[unsafe_offset=j] = -g[unsafe_offset=j]
            opt_cholesky_solve(L, n, p)
            have = True
            var size = _norm(p, n)
            if size <= radius and lam == Float32(0):
                hits = False
                break
            _copy(w, p, n)
            pmx_forward_solve(L, n, n, w)
            var turn = _nd_div(size, _norm(w, n))
            var next = _nd_add(lam, _nd_mul(_nd_mul(turn, turn), _nd_div(_nd_sub(size, radius), radius)))
            if size < radius:
                var s_min = _smallest_singular(L, n, z, w, t)
                var ta = Float32(0)
                var tb = Float32(0)
                _boundary(p, z, n, radius, ta, tb)
                var step = ta if opt_abs(ta) <= opt_abs(tb) else tb
                opt_matvec(H, n, n, p, w)
                var quad = _nd_add(opt_dot(p, w, n), _nd_mul(lam, _nd_mul(size, size)))  # p'(H + lam I)p
                var bent = _nd_mul(_nd_mul(step, step), _nd_mul(s_min, s_min))
                if _nd_div(bent, _nd_add(quad, _nd_mul(lam, _nd_mul(radius, radius)))) <= K_HARD:
                    _axpy(p, p, step, z, n)
                    break
                hi = lam
                lo = opt_max(lo, _nd_sub(lam, _nd_mul(s_min, s_min)))
                column = _damped(H, n, next, L, pivot)
                if column == n:
                    lam = next
                    ready = True
                else:
                    lo = opt_max(lo, next)
                    lam = _between(lo, hi)
            else:
                if _nd_div(_nd_sub(size, radius), radius) <= K_EASY:
                    break
                lo = lam
                lam = next
        elif column == n:
            if lam == Float32(0):
                for j in range(n):  # small-loop(over the variables)
                    p[unsafe_offset=j] = Float32(0)
                have = True
                hits = False
                break
            var s_min = _smallest_singular(L, n, z, w, t)
            for j in range(n):  # small-loop(over the variables)
                p[unsafe_offset=j] = _nd_mul(radius, z[unsafe_offset=j])
            have = True
            if _nd_mul(s_min, s_min) <= _nd_mul(K_HARD, lam):
                break
            hi = lam
            lo = opt_max(lo, _nd_sub(lam, _nd_mul(s_min, s_min)))
            lam = _between(lo, hi)
        else:
            # `singular_leading_submatrix`: what makes the leading block singular, and its null vector
            for j in range(column):  # small-loop(over the finished columns)
                w[unsafe_offset=j] = -L[unsafe_offset=column * n + j]
            opt_backward_solve_ld(L, column, n, w)
            var size2 = _nd_add(Float32(1), opt_dot(w, w, column))
            lo = opt_max(lo, _nd_sub(lam, _nd_div(pivot, size2)))
            lam = _between(lo, hi)
    lower = lo
    before = radius
    if not have:
        _steepest(g, n, gnorm, radius, p)  # T4
    return hits


def _form_hessian[GIVEN: Bool](kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, state: PF, work: PF, unit: PF, H: PF):
    """The Hessian at x, a row a product with a unit vector. GIVEN (lane w1432): by the caller's program of it, one evaluation."""
    comptime if GIVEN:
        given_hessian(A, x, n, H, work)
        return
    for j in range(n):  # small-loop(over the variables)
        unit[unsafe_offset=j] = Float32(0)
    for i in range(n):  # small-loop(over the unit vectors)
        unit[unsafe_offset=i] = Float32(1)
        opt_hessian_product(kind, x, n, A, b, m, alpha, state, unit, H.unsafe_offset(i * n), work)
        unit[unsafe_offset=i] = Float32(0)


def _form_hessian_asked(kind: Int, x: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, state: PF, work: PF, unit: PF, H: PF,
                        g: PF, spare: PF):
    """`_form_hessian` of an objective whose program calls the library: a row the product asked along a unit
    vector (difference_body.mojo `asked_scheme`), then (H + H') / 2, which a difference is not to the bit. It ends where a
    gradient is pending. spare: 2 n words."""
    for j in range(n):  # small-loop(over the variables)
        unit[unsafe_offset=j] = Float32(0)
    for i in range(n):  # small-loop(over the unit vectors)
        unit[unsafe_offset=i] = Float32(1)
        hessian_along[HOW_DIFFERENCE, True](DIFF_ASKED, kind, x, n, A, b, m, alpha, state, g, unit, H.unsafe_offset(i * n),
                                            work, spare)
        if _waits(b):
            return
        unit[unsafe_offset=i] = Float32(0)
    for i in range(n):  # small-loop(over the rows)
        for j in range(i):  # small-loop(over the entries before the diagonal)
            var v = _nd_mul(Float32(0.5), _nd_add(H[unsafe_offset=i * n + j], H[unsafe_offset=j * n + i]))
            H[unsafe_offset=i * n + j] = v
            H[unsafe_offset=j * n + i] = v


def _trust_save[WHOLE: Bool, KEPT: Bool](
    b: PF, n: Int, mark: Int, x: PF, g: PF, H: PF, B: PF, last: PF, word: PF, f: Float32, radius: Float32,
    steepest: Float32, lower: Float32, before: Float32, nfev: Int, nhev: Int, it: Int, formed: Bool, fresh: Bool,
    exact: Int):
    """ASKS: an iteration begins (or, behind the last one, the answer's Hessian): x, g, the Hessian where it is formed or
    kept, and the loop's numbers, saved where an evaluation was made since the last time. word: a word of scratch.
    `exact` (lane w1418): the Hessian evaluations counted while the replay answered them itself, packed behind the two
    flags of the one saved word (4 times it: a whole number float32 holds while it is below 2^22, which it is capped at;
    a count past that is njev's alone to be off by)."""
    if not ask_boundary(b, mark):
        return
    word[unsafe_offset=0] = Float32((1 if formed else 0) + (2 if fresh else 0) + 4 * min(exact, 4194303))
    ask_store(b, n, 0, x, n)
    ask_store(b, n, n, g, n)
    ask_store(b, n, 2 * n, word, 1)
    comptime if WHOLE:
        if formed:
            ask_store(b, n, 4 * n + 1, H, n * n)
    comptime if KEPT:
        ask_store(b, n, 2 * n + 1, last, 2 * n)
        ask_store(b, n, 4 * n + 1, B, n * n)
    ask_keep(b, 0, f)
    ask_keep(b, 1, radius)
    ask_keep(b, 2, steepest)
    ask_keep(b, 3, lower)
    ask_keep(b, 4, before)
    ask_keep(b, 5, int_word(nfev))
    ask_keep(b, 6, int_word(nhev))
    ask_keep(b, 7, int_word(it))


def opt_trust_region[METHOD: Int, HOW: Int, ASKS: Bool = False](
    x: PF, n: Int, kind: Int, A: PF, b: PF, m: Int, alpha: Float32, maxiter: Int, submax: Int, inexact: Bool, pf: PF,
    ws: PF, jac: PF, H: PF, info: PF, scheme: Int, qs: PF):
    """scipy's `_minimize_trust_region` with METHOD's step from x (in place); the gradient at the result in jac, and
    for dogleg and trust-exact, which take HOW_EXACT, or HOW_DIFFERENCE for the caller's program of the Hessian (given_product.mojo
    `given_hessian`), the Hessian there in H. HOW_DIFFERENCE: the products by the
    difference `scheme`, whose two spare vectors are the trial point's (xt, then gt: free until a step is tried). HOW_KEPT:
    by the matrix that the formula of the settings `qs` (words.mojo KF_*) keeps. ASKS (min_methods_body.mojo): the exact
    Hessian's products are `asked_scheme`'s (difference_body.mojo); njev counts the gradients of the ones differenced; x, g and
    the Hessian held are saved at every iteration: a round asks one iteration's products and its trial point again."""
    comptime WHOLE = METHOD == MIN_DOGLEG or METHOD == MIN_TRUST_EXACT
    comptime assert not WHOLE or HOW == HOW_EXACT or (HOW == HOW_DIFFERENCE and not ASKS), "dogleg and trust-exact take the objective's own Hessian, or the caller's program of it"
    comptime ALONG = HOW_DIFFERENCE if ASKS and HOW == HOW_EXACT else HOW
    var by = scheme
    comptime if ASKS and HOW == HOW_EXACT:
        by = DIFF_ASKED  # (lane w1401: the replay's own second derivative where its rounds answer one, else two gradients)
    var p = ws
    var xt = ws.unsafe_offset(n)
    var gt = ws.unsafe_offset(2 * n)
    var hp = ws.unsafe_offset(3 * n)
    var w1 = ws.unsafe_offset(4 * n)
    var w2 = ws.unsafe_offset(5 * n)
    var w3 = ws.unsafe_offset(6 * n)
    var w4 = ws.unsafe_offset(7 * n)
    var w5 = ws.unsafe_offset(8 * n)
    var L = ws.unsafe_offset(_VECTORS * n)
    var words = max(m, 1)
    var state = L.unsafe_offset(n * n)
    var other = state.unsafe_offset(words)
    var work = state.unsafe_offset(2 * words)
    var last = work.unsafe_offset(words).unsafe_offset(n * n)  # HOW_KEPT: the point evaluated last, its gradient, and a product, after the matrix
    var fresh = True               # HOW_KEPT: no update yet
    comptime if HOW == HOW_KEPT:
        work = state.unsafe_offset(3 * words)   # `hessian_along`: the matrix (the exact products' words are not read)
        kept_unit(work, n, Float32(1))
    var g = jac
    var gtol = pf[unsafe_offset=XF_GTOL]
    var radius = pf[unsafe_offset=XF_RADIUS]
    var f = Float32(0)
    # lane w1418 (audit w1408's task T6: njev after a fall back in the middle of a solve). `exact_now`: this run's products
    # of the exact Hessian are the replay's own second derivative (the tape's word, which the rounds clear BETWEEN two runs
    # where the replay refuses one: read once a run, here, where it was read once a solve behind the loop). `exact_nhev`:
    # the Hessian evaluations counted while they were: every one so far while the word stands, else the count saved with
    # the last iteration that began before the rounds cleared it (`_trust_save` packs it beside the two flags). Behind the
    # loop njev takes two gradients a product for the others alone, where it took them for every product of such a solve
    var exact_now = False
    var exact_nhev = 0
    comptime if ASKS and HOW == HOW_EXACT:
        exact_now = kind == OBJ_ASKED and ask_exact(A)
    comptime if ASKS:
        if not ask_resumes(b):
            f = _fg[True](kind, x, n, A, b, m, alpha, g, state)
            if _waits(b):
                return
    else:
        f = _fg(kind, x, n, A, b, m, alpha, g, state)
    comptime if HOW == HOW_KEPT:
        kept_point(last, x, g, n)
    var nfev = 1
    var njev = 1
    var nhev = 0
    var gnorm = _norm(g, n)
    var steepest = gnorm
    var formed = False
    var lower = Float32(0)
    var before = Float32(-1)
    var it = 0
    var status = MM_SUCCESS
    # T5: what the last step's products left, for the next one at the same point: how many, and the last one's numbers
    var built = 0
    var end = NCG_NONE
    var curv = Float32(0)
    var slope = Float32(0)
    var reach = Float32(0)
    var again = False  # ASKS: this run began here: the factor of the last iteration is not in L
    comptime if ASKS:
        if ask_resumes(b):
            ask_load(b, n, 0, x, n)
            ask_load(b, n, n, g, n)
            ask_load(b, n, 2 * n, w1, 1)
            var flags = Int(w1[unsafe_offset=0])
            formed = flags % 2 == 1
            fresh = (flags // 2) % 2 == 1
            exact_nhev = flags // 4  # (lane w1418: the count `_trust_save` packed behind the two flags)
            comptime if WHOLE:
                if formed:
                    ask_load(b, n, 4 * n + 1, H, n * n)
            comptime if HOW == HOW_KEPT:
                ask_load(b, n, 2 * n + 1, last, 2 * n)
                ask_load(b, n, 4 * n + 1, work, n * n)
            f = ask_kept(b, 0)
            radius = ask_kept(b, 1)
            steepest = ask_kept(b, 2)
            lower = ask_kept(b, 3)
            before = ask_kept(b, 4)
            nfev = word_int(ask_kept(b, 5))
            njev = nfev
            nhev = word_int(ask_kept(b, 6))
            it = word_int(ask_kept(b, 7))
            gnorm = _norm(g, n)
            again = True
    while gnorm >= gtol:  # small-loop(over the iterations, at most maxiter: a setting)
        comptime if ASKS:
            _trust_save[WHOLE, HOW == HOW_KEPT](b, n, nfev + nhev, x, g, H, work, last, w1, f, radius, steepest, lower, before,
                                                nfev, nhev, it, formed, fresh, nhev if exact_now else exact_nhev)
        if it >= maxiter:
            status = MM_MAXITER
            break
        if gnorm == Float32(0):
            break
        var hits = False
        var kept = formed  # the Hessian here, and dogleg's factor of it, are the last iteration's
        comptime if ASKS:
            kept = kept and not again
            again = False
        comptime if WHOLE:
            if not formed:
                comptime if ASKS:
                    _form_hessian_asked(kind, x, n, A, b, m, alpha, state, work, w1, H, g, xt)
                    if _waits(b):
                        return
                else:
                    _form_hessian[HOW == HOW_DIFFERENCE](kind, x, n, A, b, m, alpha, state, work, w1, H)
                formed = True
                nhev += 1
        comptime if METHOD == MIN_DOGLEG:
            if not _dogleg_step(H, L, kept, n, g, radius, p, w1, w2, hits):
                status = MM_NOT_PSD
                break
        elif METHOD == MIN_TRUST_EXACT:
            hits = _exact_step(H, L, n, g, gnorm, radius, submax, p, w1, w2, w3, lower, before)
        elif METHOD == MIN_TRUST_NCG:
            var used = 0
            if built != 0:
                used = _ncg_again(n, radius, p, L, w5, built, end, curv, slope, w4, hits)
            if used == 0:
                used = _ncg_step[ALONG, ASKS](kind, x, n, A, b, m, alpha, state, work, g, gnorm, radius, p, w1, L, w5, w3, w4,
                                              by, xt, hits, built, end, curv, slope)
                if end == NCG_NONE:
                    built = 0
            nhev += used
        else:
            nhev += _krylov_step[ALONG, ASKS](kind, x, n, A, b, m, alpha, state, work, g, gnorm, radius, inexact, L, p, w1, w2,
                                              w3, w4, w5, by, xt, hits, built, reach)
        comptime if ASKS:
            if _waits(b):
                return
        comptime if WHOLE:
            opt_matvec(H, n, n, p, hp)
        else:
            hessian_along[ALONG, ASKS](by, kind, x, n, A, b, m, alpha, state, g, p, hp, work, xt)
            nhev += 1
            comptime if ASKS:
                if _waits(b):
                    return
        var predicted = -_nd_add(opt_dot(g, p, n), _nd_mul(Float32(0.5), opt_dot(p, hp, n)))
        if not (predicted > Float32(0)):
            status = MM_SUCCESS if gnorm <= _nd_mul(GRAD_NOISE, steepest) else MM_NO_MODEL
            break
        var moved = False
        for j in range(n):  # small-loop(over the variables)
            xt[unsafe_offset=j] = _nd_add(x[unsafe_offset=j], p[unsafe_offset=j])
            moved = moved or xt[unsafe_offset=j] != x[unsafe_offset=j]
        if not moved:  # T2: the region holds no other float32 point
            status = MM_SUCCESS if gnorm <= _nd_mul(GRAD_NOISE, steepest) else MM_NO_MODEL
            break
        var ft = _fg[ASKS](kind, xt, n, A, b, m, alpha, gt, other)
        comptime if ASKS:
            if _waits(b):
                return
        nfev += 1
        njev += 1
        comptime if HOW == HOW_KEPT:  # (the prediction above was the matrix's before this point)
            kept_learn(work, n, last, xt, gt, qs, last.unsafe_offset(2 * n), fresh)
        var size = _norm(gt, n)
        var rho = Float32(1)
        if predicted <= _nd_mul(WOLFE_NOISE, opt_abs(f)):  # T2
            if not (size < gnorm):
                status = MM_SUCCESS if gnorm <= _nd_mul(GRAD_NOISE, steepest) else MM_NO_MODEL
                break
        else:
            rho = _nd_div(_nd_sub(f, ft), predicted)
            if not (rho >= Float32(0.25)):
                radius = _nd_mul(Float32(0.25), radius)
            elif rho > Float32(0.75) and hits:
                radius = opt_min(_nd_mul(Float32(2), radius), pf[unsafe_offset=XF_MAX_RADIUS])
        it += 1
        if rho > pf[unsafe_offset=XF_ETA]:
            _copy(x, xt, n)
            _copy(g, gt, n)
            f = ft
            gnorm = size
            steepest = opt_max(steepest, gnorm)
            formed = False
            built = 0
            before = Float32(-1)
            var swap = state
            state = other
            other = swap
        else:
            comptime if HOW == HOW_KEPT:  # back at x (module note)
                kept_learn(work, n, last, x, g, qs, last.unsafe_offset(2 * n), fresh)
                built = 0  # (another matrix)
        comptime if ASKS:
            built = 0  # (a run that resumes holds no basis: one that goes on asks as it will)
    comptime if HOW == HOW_DIFFERENCE:
        njev += nhev * difference_gradients(scheme)
    comptime if WHOLE:
        if not formed:
            comptime if ASKS:
                _trust_save[WHOLE, False](b, n, nfev + nhev, x, g, H, work, last, w1, f, radius, steepest, lower, before, nfev,
                                          nhev, it, False, fresh, nhev if exact_now else exact_nhev)
                _form_hessian_asked(kind, x, n, A, b, m, alpha, state, work, w1, H, g, xt)
                if _waits(b):
                    return
            else:
                _form_hessian[HOW == HOW_DIFFERENCE](kind, x, n, A, b, m, alpha, state, work, w1, H)
            nhev += 1
    comptime if ASKS and HOW == HOW_EXACT:  # a product is two gradients, a Hessian n products
        # (lane w1401: none where the objective's products are asked of the replay itself. Lane w1418: the ones made while
        # they were are left out, and no other: a solve whose rounds fell back on differences in its middle counted every
        # product as two gradients, the exact ones before the fall back too)
        var differenced = 0 if exact_now else nhev - exact_nhev
        njev += 2 * differenced * (n if WHOLE else 1)
    if status == MM_SUCCESS and (opt_is_nan(gnorm) or opt_is_nan(f) or _has_nan(x, n)):
        status = MM_NAN
    _finish(info, status, it, nfev, njev, f)
    info[unsafe_offset=XI_NHEV] = Float32(nhev)
