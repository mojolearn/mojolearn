# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The general minimizers of one problem (lane nf-lpqp, 2026-12-01), written ONCE: the device kernel
(optimize/device.mojo, one thread per problem: many starts or many problems at once) and the host task
(optimize/host/host.mojo) both call `opt_min_problem`, so the host column and every vendor write the same words.
The objective is a built-in family over the caller's data (optimize/objective_body.mojo), never a Python callable.

L-BFGS (Nocedal, "Updating quasi-Newton matrices with limited storage", 1980; Liu and Nocedal 1989): the two-loop
recursion over the last `maxcor` pairs (s, y), gamma = s'y / y'y of the newest pair as the initial inverse Hessian,
the step 1 (the first iteration: 1 / |g|_2, capped at 1), and a PINNED BACKTRACKING ARMIJO LINE SEARCH: the step
halves until f(x + t d) <= f(x) + 1e-4 t g'd, at most `maxls` trials (scipy's L-BFGS-B uses the More-Thuente
search of MINPACK-2, whose bracketing reads interpolated trial points: not reproduced). With BOUNDS (lane w641, task
T1 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md: L-BFGS-B as Byrd, Lu, Nocedal and Zhu 1995 and Morales and
Nocedal 2011 define it, scipy's): x0 clipped into the box, the generalized Cauchy point along the projected steepest
descent path on the compact form of the same pairs, the subspace minimization over the free variables, the same
pinned search along x_bar - x from at most 1 (every trial inside the box), and the stop on the projected gradient
(M3 with |P(x - g) - x|_inf); `_opt_lbfgs[True]`, a compile-time variant of the one body chosen once per problem.
`maxfun` (scipy's, from the evaluation cap word MW_MAXFEV) stops L-BFGS after an iteration whose evaluations exceed it.

NELDER-MEAD (scipy.optimize._optimize._minimize_neldermead, adaptive False): reflection 1, expansion 2, contraction
1/2, shrink 1/2; the initial simplex x0 with each nonzero coordinate times 1.05 and each zero one 0.00025; the stop
when max |sim[1:] - sim[0]| <= xatol and max |fsim[0] - fsim[1:]| <= fatol; at most maxiter iterations and maxfev
evaluations.

THE PINNED DECISIONS (the family's hazard rows; docs/families/optimize.md):
  M1 Armijo: accept when f_new <= f + c1 t g'd (`<=`); a direction with g'd >= 0 resets the history to -g.
  M2 the pair (s, y) is kept when s'y > 1e-10 y'y (strict); the oldest pair leaves a full history.
  M3 L-BFGS stops when |g|_inf <= gtol, or when (f - f_new) / max(|f|, |f_new|, 1) <= ftol (scipy's two tests).
  M4 the Nelder-Mead ORDER: the vertices sorted by f with a STABLE insertion sort, so equal values keep their
     previous order (scipy's numpy.argsort is quicksort, not stable: its order of equal values is the
     implementation's); the comparisons of the steps are scipy's (`<`, and `<=` for the outside contraction).
  M5 Nelder-Mead's centroid is the sum of the first n vertices (ascending) times 1/n.
Every product is `_nd_mul`, every sum an ascending fold from +0.0.
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf, _nd_nan
from optimize.linalg_body import PF, PI, opt_abs, opt_sqrt, opt_max, opt_min, opt_norm_inf, opt_dot, opt_clamp, opt_is_nan
from optimize.objective_body import opt_objective
# lane w774: Nelder-Mead's arithmetic and decisions, shared with the distributions' fits (x_prep/stats_fit.mojo)
from optimize.nelder_mead_cells import NM_EXPAND, NM_OUTSIDE, NM_REFLECT, nm_asks, nm_point, nm_shrunk, nm_takes
# lane nf-leftovers-2 (2026-12-02): the constrained method (SLSQP's class)
from optimize.slsqp_body import opt_slsqp, opt_slsqp_rows, opt_slsqp_scratch
from optimize.words import (
    MW_N, MW_M, MW_METHOD, MW_OBJECTIVE, MW_MAXITER, MW_MAXFEV, MW_MAXCOR, MW_MAXLS, MW_SX0, MW_SA, MW_SB,
    MF_GTOL, MF_FTOL, MF_XATOL, MF_FATOL, MF_ALPHA, MI_STATUS, MI_ITER, MI_NFEV, MI_FUN, MI_GNORM, MI_LEN,
    MIN_LBFGS, MIN_SUCCESS, MIN_MAXFEV, MIN_MAXITER, MIN_LINE_SEARCH,
)
from optimize.words import MIN_SLSQP, MW_MEQ, MW_MINEQ  # lane nf-leftovers-2
from optimize.words import MW_BOUNDED  # lane w641 (T1): the problem's bounds honoured by L-BFGS-B and Nelder-Mead
from optimize.words import MW_ADAPTIVE  # lane w641a: scipy's adaptive Nelder-Mead

comptime LBFGS_C1 = Float32(1.0e-4)
comptime LBFGS_PAIR_EPS = Float32(1.0e-10)


@always_inline
def _lbfgsb_extra(n: Int, maxcor: Int) -> Int:
    """lane w641 (T1): the words L-BFGS-B with bounds adds to L-BFGS's scratch (a problem with bounds only): lo,
    hi, the Cauchy point and the breakpoints (4 n), the compact form's 2k x 2k matrix and the subspace system (two of
    4 maxcor^2), their pivots (two of 2 maxcor) and six 2k vectors (p, c, u, w_b, v, M c)."""
    return 4 * n + 8 * maxcor * maxcor + 16 * maxcor


@always_inline
def opt_min_scratch(n: Int, m: Int, maxcor: Int, sqp_rows: Int = 0, bounded: Bool = False) -> Int:
    """Float32 words of one problem's scratch: the largest of the methods' needs, plus m for the objective.
    `sqp_rows` (lane nf-leftovers-2): SLSQP's row capacity (opt_slsqp_rows), 0 for the other methods. `bounded`
    (lane w641, T1): the problem's bounds are honoured by L-BFGS-B (`_lbfgsb_extra`) and Nelder-Mead (lo and hi,
    2 n); a problem without bounds needs the words it always did."""
    var lbfgs = 5 * n + 2 * maxcor * n + 2 * maxcor + (_lbfgsb_extra(n, maxcor) if bounded else 0)
    var nm = (n + 1) * n + (n + 1) + 4 * n + (2 * n if bounded else 0)
    var sqp = opt_slsqp_scratch(n, sqp_rows) if sqp_rows > 0 else 0
    return max(max(lbfgs, nm), sqp) + max(m, 1)


@always_inline
def opt_min_sqp_rows(method: Int, n: Int, meq: Int, mineq: Int) -> Int:
    """lane nf-leftovers-2: the scratch's SLSQP row capacity of a problem (0 unless method is SLSQP)."""
    return opt_slsqp_rows(n, meq, mineq) if method == MIN_SLSQP else 0


@always_inline
def _copy(dst: PF, src: PF, n: Int):
    for j in range(n):  # small-loop(over the words of one small vector)
        dst[j] = src[j]


#: lane w641 (T1): a bound word of magnitude 1e30 or more, or a NaN, is no bound (optimize/slsqp_body.mojo's rule,
#: the door's -1e30 / +1e30 fill of a None side)
comptime LBFGSB_NONE = Float32(1.0e30)


@always_inline
def _bound_lo(v: Float32) -> Float32:
    """A lower bound's word: no bound is -inf."""
    if opt_is_nan(v) or opt_abs(v) >= LBFGSB_NONE:
        return -_nd_inf()
    return v


@always_inline
def _bound_hi(v: Float32) -> Float32:
    """An upper bound's word: no bound is +inf."""
    if opt_is_nan(v) or opt_abs(v) >= LBFGSB_NONE:
        return _nd_inf()
    return v


@always_inline
def opt_min_bounds(Cb: PF, at: Int, n: Int, lo: PF, hi: PF):
    """lane w641 (T1): the problem's bounds into lo and hi (the block's lb then ub at `at`, optimize/words.mojo
    MW_BOUNDED; no bound: -inf / +inf). Once per problem."""
    for j in range(n):  # small-loop(over the variables, once per problem)
        lo[j] = _bound_lo(Cb[at + j])
        hi[j] = _bound_hi(Cb[at + n + j])


@always_inline
def _clip_to(v: PF, lo: PF, hi: PF, n: Int):
    """v projected on the box, in place (scipy's np.clip)."""
    for j in range(n):  # small-loop(over the variables)
        v[j] = opt_clamp(v[j], lo[j], hi[j])


@always_inline
def _proj_grad_norm(x: PF, g: PF, lo: PF, hi: PF, n: Int) -> Float32:
    """max_i |P(x - g)_i - x_i|, scipy's L-BFGS-B stopping norm (P the projection on the box); NaN with a NaN."""
    var r = Float32(0)
    for j in range(n):  # small-loop(over the variables)
        var a = opt_abs(_nd_sub(opt_clamp(_nd_sub(x[j], g[j]), lo[j], hi[j]), x[j]))
        if opt_is_nan(a):
            return _nd_nan()
        if a > r:
            r = a
    return r


@always_inline
def _slot_of(head: Int, hist: Int, i: Int, maxcor: Int) -> Int:
    """The history slot of pair i, oldest first (i = 0 .. hist - 1)."""
    return (head - hist + i + maxcor) % maxcor


@always_inline
def _w_row(S: PF, Y: PF, n: Int, head: Int, hist: Int, maxcor: Int, theta: Float32, j: Int, w: PF):
    """Row j of the compact form's W = [Y, theta S] (2 hist words, the pairs oldest first)."""
    for i in range(hist):  # small-loop(over the kept pairs)
        var slot = _slot_of(head, hist, i, maxcor)
        w[i] = Y[slot * n + j]
        w[hist + i] = _nd_mul(theta, S[slot * n + j])


def _lu_small(a: PF, piv: PF, r: Int) -> Bool:
    """The r x r matrix at a (row-major) factored in place, partial pivoting (the first largest |pivot| of the column,
    rows swapped, their indices kept as words in piv). False for an exactly zero pivot. r is at most 2 maxcor."""
    for c in range(r):  # small-loop(over the columns of a 2k x 2k matrix)
        var p = c
        var best = opt_abs(a[c * r + c])
        for i in range(c + 1, r):  # small-loop(over the rows below)
            var v = opt_abs(a[i * r + c])
            if v > best:
                best = v
                p = i
        piv[c] = Float32(p)
        if not (best > Float32(0)):
            return False
        if p != c:
            for j in range(r):  # small-loop(over the columns)
                var t = a[c * r + j]
                a[c * r + j] = a[p * r + j]
                a[p * r + j] = t
        var inv = _nd_div(Float32(1), a[c * r + c])
        for i in range(c + 1, r):  # small-loop(over the rows below)
            var l = _nd_mul(a[i * r + c], inv)
            a[i * r + c] = l
            for j in range(c + 1, r):  # small-loop(over the columns to the right)
                a[i * r + j] = _nd_sub(a[i * r + j], _nd_mul(l, a[c * r + j]))
    return True


def _lu_small_solve(a: PF, piv: PF, r: Int, v: PF):
    """v = A^-1 v in place, A's factor from `_lu_small`."""
    for c in range(r):  # small-loop(over the pivots, in order)
        var p = Int(piv[c])
        if p != c:
            var t = v[c]
            v[c] = v[p]
            v[p] = t
    for i in range(r):  # small-loop(forward: the unit lower factor)
        var acc = v[i]
        for j in range(i):  # small-loop(over the solved words)
            acc = _nd_sub(acc, _nd_mul(a[i * r + j], v[j]))
        v[i] = acc
    for k in range(r):  # small-loop(backward: the upper factor, last row first)
        var i = r - 1 - k
        var acc = v[i]
        for j in range(i + 1, r):  # small-loop(over the solved words)
            acc = _nd_sub(acc, _nd_mul(a[i * r + j], v[j]))
        v[i] = _nd_div(acc, a[i * r + i])


def _lbfgsb_direction(x: PF, g: PF, n: Int, lo: PF, hi: PF, S: PF, Y: PF, rho: PF, head: Int, hist: Int,
                      maxcor: Int, xc: PF, tb: PF, K: PF, kp: PF, N: PF, np_: PF, p: PF, c: PF, u: PF, w: PF,
                      v: PF, mc: PF, d: PF) -> Bool:
    """lane w641 (T1): L-BFGS-B's search direction d = x_bar - x at x inside the box (Byrd, Lu, Nocedal and Zhu 1995,
    "A limited memory algorithm for bound constrained optimization", sections 3-5; scipy's _lbfgsb.setulb, its
    2011 subspace projection, Morales and Nocedal): the compact form B = theta I - W M W' (W = [Y, theta S], M the
    inverse of [[-D, L'], [L, theta S'S]], theta = y'y / s'y of the newest pair, 1 with no pair); the generalized
    Cauchy point x_c along the projected steepest descent path, its breakpoints taken smallest first (ties to the
    lowest index); the subspace minimization of the model over the variables free at x_c (the direct primal method,
    the 2k x 2k system I - (1/theta) M W' Z Z' W); x_bar = P(x_c + Z du), or x_c + alpha* Z du (alpha* the largest step
    at most 1 inside the box) when the projected point is not a descent direction. False when a 2k x 2k system is
    singular (the caller drops the history). Every product `_nd_mul`, every sum an ascending fold."""
    var k2 = 2 * hist
    var theta = Float32(1)
    if hist > 0:
        var newest = (head - 1 + maxcor) % maxcor
        var yy = opt_dot(Y + newest * n, Y + newest * n, n)
        theta = _nd_mul(yy, rho[newest])  # y'y / s'y (rho = 1 / s'y)
        # K = [[-D, L'], [L, theta S'S]] (row-major, 2k x 2k), factored once per iteration
        for i in range(hist):  # small-loop(over the kept pairs)
            var si = _slot_of(head, hist, i, maxcor)
            for j in range(hist):  # small-loop(over the kept pairs)
                var sj = _slot_of(head, hist, j, maxcor)
                var top = Float32(0)
                if i == j:
                    top = -opt_dot(S + si * n, Y + si * n, n)
                K[i * k2 + j] = top
                # L' (i, j) = L (j, i) = s_j' y_i for j > i
                K[i * k2 + hist + j] = opt_dot(S + sj * n, Y + si * n, n) if j > i else Float32(0)
                # L (i, j) = s_i' y_j for i > j
                K[(hist + i) * k2 + j] = opt_dot(S + si * n, Y + sj * n, n) if i > j else Float32(0)
                K[(hist + i) * k2 + hist + j] = _nd_mul(theta, opt_dot(S + si * n, S + sj * n, n))
        if not _lu_small(K, kp, k2):
            return False
    # the generalized Cauchy point: breakpoints, the path's direction (d_i = -g_i where t_i > 0)
    var fp = Float32(0)
    for j in range(n):  # small-loop(over the variables)
        xc[j] = x[j]
        var gj = g[j]
        var t = _nd_inf()
        if gj < Float32(0):
            t = _nd_div(_nd_sub(x[j], hi[j]), gj)
        elif gj > Float32(0):
            t = _nd_div(_nd_sub(x[j], lo[j]), gj)
        tb[j] = t
        d[j] = -gj if t > Float32(0) else Float32(0)
        fp = _nd_sub(fp, _nd_mul(d[j], d[j]))
    for i in range(k2):  # small-loop(over the compact form's 2k words)
        c[i] = Float32(0)
        p[i] = Float32(0)
    if hist > 0:
        for i in range(hist):  # small-loop(over the kept pairs): p = W' d
            var slot = _slot_of(head, hist, i, maxcor)
            p[i] = opt_dot(Y + slot * n, d, n)
            p[hist + i] = _nd_mul(theta, opt_dot(S + slot * n, d, n))
        for i in range(k2):  # small-loop(over the 2k words)
            u[i] = p[i]
        _lu_small_solve(K, kp, k2, u)
    var fpp = _nd_sub(_nd_mul(-theta, fp), opt_dot(p, u, k2) if hist > 0 else Float32(0))
    var dtmin = _nd_div(-fp, fpp) if fpp > Float32(0) else _nd_inf()
    var told = Float32(0)
    var bsel = -1
    var tsel = _nd_inf()
    for j in range(n):  # small-loop(over the variables): the smallest breakpoint, the first on a tie
        if d[j] != Float32(0) and tb[j] < tsel:
            tsel = tb[j]
            bsel = j
    var dt = tsel
    while bsel >= 0 and dtmin >= dt:  # small-loop(over the breakpoints passed, at most n)
        var bj = bsel
        var bound = hi[bj] if d[bj] > Float32(0) else lo[bj]
        var zb = _nd_sub(bound, x[bj])
        xc[bj] = bound
        for i in range(k2):  # small-loop(over the 2k words): c = c + dt p
            c[i] = _nd_add(c[i], _nd_mul(dt, p[i]))
        var gb = g[bj]
        var wmc = Float32(0)
        var wmp = Float32(0)
        var wmw = Float32(0)
        if hist > 0:
            _w_row(S, Y, n, head, hist, maxcor, theta, bj, w)
            for i in range(k2):  # small-loop(over the 2k words)
                u[i] = w[i]
            _lu_small_solve(K, kp, k2, u)  # u = M w_b (M symmetric: w_b' M c = u' c)
            wmc = opt_dot(u, c, k2)
            wmp = opt_dot(u, p, k2)
            wmw = opt_dot(u, w, k2)
        var gb2 = _nd_mul(gb, gb)
        fp = _nd_add(_nd_add(_nd_add(fp, _nd_mul(dt, fpp)), gb2), _nd_sub(_nd_mul(_nd_mul(theta, gb), zb),
                                                                           _nd_mul(gb, wmc)))
        fpp = _nd_sub(_nd_sub(_nd_sub(fpp, _nd_mul(theta, gb2)), _nd_mul(Float32(2), _nd_mul(gb, wmp))),
                      _nd_mul(gb2, wmw))
        if hist > 0:
            for i in range(k2):  # small-loop(over the 2k words): p = p + g_b w_b
                p[i] = _nd_add(p[i], _nd_mul(gb, w[i]))
        d[bj] = Float32(0)
        dtmin = _nd_div(-fp, fpp) if fpp > Float32(0) else _nd_inf()
        told = tsel
        bsel = -1
        tsel = _nd_inf()
        for j in range(n):  # small-loop(over the variables): the next breakpoint
            if d[j] != Float32(0) and tb[j] < tsel:
                tsel = tb[j]
                bsel = j
        dt = _nd_sub(tsel, told)
    if not (dtmin > Float32(0)):
        dtmin = Float32(0)
    if bsel < 0 and dtmin == _nd_inf():
        dtmin = Float32(0)  # no curvature along the path and no breakpoint left: the path's start
    told = _nd_add(told, dtmin)
    for j in range(n):  # small-loop(over the variables still moving): x_c
        if d[j] != Float32(0):
            xc[j] = opt_clamp(_nd_add(x[j], _nd_mul(told, d[j])), lo[j], hi[j])
    for i in range(k2):  # small-loop(over the 2k words): c = c + dtmin p
        c[i] = _nd_add(c[i], _nd_mul(dtmin, p[i]))
    # the subspace minimization over the free variables (strictly inside the box at x_c)
    # r = Z' (g + theta (x_c - x) - W M c), kept in d (0 for a fixed variable)
    if hist > 0:
        for i in range(k2):  # small-loop(over the 2k words)
            mc[i] = c[i]
        _lu_small_solve(K, kp, k2, mc)
    var free = 0
    for j in range(n):  # small-loop(over the variables)
        if xc[j] > lo[j] and xc[j] < hi[j]:
            free += 1
            var r = _nd_add(g[j], _nd_mul(theta, _nd_sub(xc[j], x[j])))
            if hist > 0:
                _w_row(S, Y, n, head, hist, maxcor, theta, j, w)
                r = _nd_sub(r, opt_dot(w, mc, k2))
            d[j] = r
        else:
            d[j] = Float32(0)
    var inv_theta = _nd_div(Float32(1), theta)
    if free > 0 and hist > 0:
        # v = M W' Z r; N = I - (1/theta) M W' Z Z' W; v = N^-1 v
        for i in range(k2):  # small-loop(over the 2k words)
            v[i] = Float32(0)
        for j in range(n):  # small-loop(over the variables, the free ones)
            if xc[j] > lo[j] and xc[j] < hi[j]:
                _w_row(S, Y, n, head, hist, maxcor, theta, j, w)
                for i in range(k2):  # small-loop(over the 2k words)
                    v[i] = _nd_add(v[i], _nd_mul(w[i], d[j]))
        _lu_small_solve(K, kp, k2, v)
        for col in range(k2):  # small-loop(over the 2k columns of N)
            for i in range(k2):  # small-loop(over the 2k words): column col of W' Z Z' W
                u[i] = Float32(0)
            for j in range(n):  # small-loop(over the variables, the free ones)
                if xc[j] > lo[j] and xc[j] < hi[j]:
                    _w_row(S, Y, n, head, hist, maxcor, theta, j, w)
                    var wc = w[col]
                    for i in range(k2):  # small-loop(over the 2k words)
                        u[i] = _nd_add(u[i], _nd_mul(w[i], wc))
            _lu_small_solve(K, kp, k2, u)  # M times the column
            for i in range(k2):  # small-loop(over the 2k words)
                var e = Float32(1) if i == col else Float32(0)
                N[i * k2 + col] = _nd_sub(e, _nd_mul(inv_theta, u[i]))
        if not _lu_small(N, np_, k2):
            return False
        _lu_small_solve(N, np_, k2, v)
    # du = -(1/theta) r - (1/theta^2) Z' W v, then x_bar
    var descent = Float32(0)
    for j in range(n):  # small-loop(over the variables)
        if xc[j] > lo[j] and xc[j] < hi[j]:
            var du = _nd_mul(-inv_theta, d[j])
            if hist > 0:
                _w_row(S, Y, n, head, hist, maxcor, theta, j, w)
                du = _nd_sub(du, _nd_mul(_nd_mul(inv_theta, inv_theta), opt_dot(w, v, k2)))
            tb[j] = du  # the free variable's subspace step (the breakpoints are spent)
            var xb = opt_clamp(_nd_add(xc[j], du), lo[j], hi[j])
            descent = _nd_add(descent, _nd_mul(g[j], _nd_sub(xb, x[j])))
        else:
            tb[j] = Float32(0)
            descent = _nd_add(descent, _nd_mul(g[j], _nd_sub(xc[j], x[j])))
    if descent < Float32(0):
        # the 2011 variant: x_bar = P(x_c + Z du)
        for j in range(n):  # small-loop(over the variables)
            d[j] = _nd_sub(opt_clamp(_nd_add(xc[j], tb[j]), lo[j], hi[j]), x[j])
        return True
    # else the 1995 form: the largest alpha <= 1 keeping x_c + alpha Z du in the box
    var astar = Float32(1)
    for j in range(n):  # small-loop(over the variables)
        var du = tb[j]
        if du > Float32(0):
            astar = opt_min(astar, _nd_div(_nd_sub(hi[j], xc[j]), du))
        elif du < Float32(0):
            astar = opt_min(astar, _nd_div(_nd_sub(lo[j], xc[j]), du))
    for j in range(n):  # small-loop(over the variables)
        d[j] = _nd_sub(opt_clamp(_nd_add(xc[j], _nd_mul(astar, tb[j])), lo[j], hi[j]), x[j])
    return True


def _opt_lbfgs[BOUNDED: Bool](x: PF, n: Int, kind: Int, A: PF, b: PF, m: Int, alpha: Float32, maxiter: Int,
                              maxcor: Int, maxls: Int, maxfun: Int, gtol: Float32, ftol: Float32, ws: PF, jac: PF,
                              info: PF, Cb: PF, bounds_at: Int):
    """L-BFGS from x (in place); the gradient at the result into jac. BOUNDED (lane w641, T1: scipy's L-BFGS-B
    with bounds, the plan's "L-BFGS-B with bounds"): x0 clipped into the box, the direction `_lbfgsb_direction`'s
    (the generalized Cauchy point and the subspace step), the line search along it from at most 1 (so every trial
    stays in the box; each trial clipped against rounding), the stop on the projected gradient; a compile-time
    variant chosen once per problem, so a problem without bounds runs the two-loop recursion as before and pays for
    nothing of it. `maxfun` (scipy's): the solve stops after an iteration whose evaluations exceed it."""
    var g = ws
    var d = ws + n
    var xn = ws + 2 * n
    var gn = ws + 3 * n
    var q = ws + 4 * n
    var S = ws + 5 * n
    var Y = S + maxcor * n
    var rho = Y + maxcor * n
    var al = rho + maxcor
    var tmp = al + maxcor
    # lane w641: the bounded variant's words, between L-BFGS's and the objective's (`_lbfgsb_extra`)
    var lo = al + maxcor
    var hi = lo + n
    var xc = hi + n
    var tb = xc + n
    var K = tb + n
    var N = K + 4 * maxcor * maxcor
    var kp = N + 4 * maxcor * maxcor
    var np_ = kp + 2 * maxcor
    var pv = np_ + 2 * maxcor
    var cv = pv + 2 * maxcor
    var uv = cv + 2 * maxcor
    var wv = uv + 2 * maxcor
    var vv = wv + 2 * maxcor
    var mcv = vv + 2 * maxcor
    comptime if BOUNDED:
        tmp = mcv + 2 * maxcor
        opt_min_bounds(Cb, bounds_at, n, lo, hi)
        _clip_to(x, lo, hi, n)  # scipy: x0 = np.clip(x0, lb, ub)
    var f = opt_objective(kind, x, n, A, b, m, alpha, g, True, tmp)
    var nfev = 1
    var status = MIN_MAXITER
    var hist = 0
    var head = 0   # the slot the next pair writes
    var it = 0
    comptime if BOUNDED:
        if _proj_grad_norm(x, g, lo, hi, n) <= gtol:
            status = MIN_SUCCESS
    else:
        if opt_norm_inf(g, n) <= gtol:
            status = MIN_SUCCESS
    while status == MIN_MAXITER and it < maxiter:  # small-loop(over the iterations, at most maxiter: a setting)
        it += 1
        var step0 = Float32(1)
        var gd = Float32(0)
        comptime if BOUNDED:
            # the bounded direction x_bar - x (the Cauchy point and the subspace step)
            if not _lbfgsb_direction(x, g, n, lo, hi, S, Y, rho, head, hist, maxcor, xc, tb, K, kp, N, np_, pv, cv,
                                     uv, wv, vv, mcv, d):
                if hist == 0:
                    status = MIN_LINE_SEARCH
                    break
                hist = 0  # a singular compact system: the history is dropped, the iteration taken again
                head = 0
                it -= 1
                continue
            gd = opt_dot(g, d, n)
            if not (gd < Float32(0)):
                # M1 for the bounded step: not a descent direction: the history is dropped (scipy's L-BFGS-B refreshes
                # its memory and restarts the iteration); none to drop: the stop of a failed line search
                if hist == 0:
                    status = MIN_LINE_SEARCH
                    break
                hist = 0
                head = 0
                it -= 1
                continue
            if hist == 0:
                # the first step (scipy's L-BFGS-B: 1 / |d|_2 capped at 1); then 1 (x_bar is inside the box)
                var dn = opt_sqrt(opt_dot(d, d, n))
                if dn > Float32(1):
                    step0 = _nd_div(Float32(1), dn)
        else:
            # the two-loop recursion: newest pair first, then oldest first
            _copy(q, g, n)
            for k in range(hist):  # small-loop(over the kept pairs, newest first)
                var slot = (head - 1 - k + maxcor) % maxcor
                var a = _nd_mul(rho[slot], opt_dot(S + slot * n, q, n))
                al[slot] = a
                for j in range(n):  # small-loop(over the variables)
                    q[j] = _nd_sub(q[j], _nd_mul(a, Y[slot * n + j]))
            if hist > 0:
                var newest = (head - 1 + maxcor) % maxcor
                var yy = opt_dot(Y + newest * n, Y + newest * n, n)
                var gamma = _nd_div(Float32(1), _nd_mul(rho[newest], yy))
                for j in range(n):  # small-loop(over the variables)
                    q[j] = _nd_mul(gamma, q[j])
                for k in range(hist):  # small-loop(over the kept pairs, oldest first)
                    var slot = (head - hist + k + maxcor) % maxcor
                    var bb = _nd_mul(rho[slot], opt_dot(Y + slot * n, q, n))
                    var c = _nd_sub(al[slot], bb)
                    for j in range(n):  # small-loop(over the variables)
                        q[j] = _nd_add(q[j], _nd_mul(c, S[slot * n + j]))
            else:
                var gn2 = opt_sqrt(opt_dot(g, g, n))
                if gn2 > Float32(1):
                    step0 = _nd_div(Float32(1), gn2)
            for j in range(n):  # small-loop(over the variables)
                d[j] = -q[j]
            gd = opt_dot(g, d, n)
            if not (gd < Float32(0)):
                # M1: not a descent direction: the history is dropped and the step is the steepest descent
                hist = 0
                head = 0
                for j in range(n):  # small-loop(over the variables)
                    d[j] = -g[j]
                gd = -opt_dot(g, g, n)
                var gn2 = opt_sqrt(-gd)
                step0 = _nd_div(Float32(1), gn2) if gn2 > Float32(1) else Float32(1)
        # the pinned search, the pair and the stop: one code for both variants
        var t = step0
        var accepted = False
        var fnew = f
        for _ in range(maxls):  # small-loop(over the line search trials, at most maxls: a setting)
            for j in range(n):  # small-loop(over the variables)
                comptime if BOUNDED:
                    # inside the box for t <= 1 (x and x_bar are); clipped against rounding
                    xn[j] = opt_clamp(_nd_add(x[j], _nd_mul(t, d[j])), lo[j], hi[j])
                else:
                    xn[j] = _nd_add(x[j], _nd_mul(t, d[j]))
            fnew = opt_objective(kind, xn, n, A, b, m, alpha, gn, True, tmp)
            nfev += 1
            if fnew <= _nd_add(f, _nd_mul(_nd_mul(LBFGS_C1, t), gd)):
                accepted = True
                break
            t = _nd_mul(Float32(0.5), t)
        if not accepted:
            status = MIN_LINE_SEARCH
            break
        # M2: the pair (s, y) into the history
        var slot = head
        for j in range(n):  # small-loop(over the variables)
            S[slot * n + j] = _nd_sub(xn[j], x[j])
            Y[slot * n + j] = _nd_sub(gn[j], g[j])
        var sy = opt_dot(S + slot * n, Y + slot * n, n)
        var yy = opt_dot(Y + slot * n, Y + slot * n, n)
        if sy > _nd_mul(LBFGS_PAIR_EPS, yy):
            rho[slot] = _nd_div(Float32(1), sy)
            head = (head + 1) % maxcor
            hist = min(hist + 1, maxcor)
        # M3: scipy's tests
        var scale = opt_max(opt_max(opt_abs(f), opt_abs(fnew)), Float32(1))
        var rel = _nd_div(_nd_sub(f, fnew), scale)
        _copy(x, xn, n)
        _copy(g, gn, n)
        f = fnew
        var gnorm = Float32(0)
        comptime if BOUNDED:
            gnorm = _proj_grad_norm(x, g, lo, hi, n)  # scipy's L-BFGS-B: the projected gradient
        else:
            gnorm = opt_norm_inf(g, n)
        if rel <= ftol or gnorm <= gtol:
            status = MIN_SUCCESS
        elif nfev > maxfun:
            # lane w641 (T1): scipy's maxfun (default 15000), one integer compare per iteration
            status = MIN_MAXFEV
    _copy(jac, g, n)
    info[MI_STATUS] = Float32(status)
    info[MI_ITER] = Float32(it)
    info[MI_NFEV] = Float32(nfev)
    info[MI_FUN] = f
    comptime if BOUNDED:
        info[MI_GNORM] = _proj_grad_norm(x, g, lo, hi, n)
    else:
        info[MI_GNORM] = opt_norm_inf(g, n)


@always_inline
def _nm_eval(kind: Int, v: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, tmp: PF) -> Float32:
    return opt_objective(kind, v, n, A, b, m, alpha, tmp, False, tmp)


def _nm_sort(sim: PF, fsim: PF, n: Int, row: PF):
    """M4: the n + 1 vertices by f ascending, a stable insertion sort (rows moved through `row`)."""
    for i in range(1, n + 1):  # small-loop(over the vertices)
        var fi = fsim[i]
        _copy(row, sim + i * n, n)
        var j = i - 1
        while j >= 0 and fsim[j] > fi:  # small-loop(over the sorted prefix): strict, so ties keep their order
            fsim[j + 1] = fsim[j]
            _copy(sim + (j + 1) * n, sim + j * n, n)
            j -= 1
        fsim[j + 1] = fi
        _copy(sim + (j + 1) * n, row, n)


@always_inline
def _nm_point(dst: PF, xbar: PF, last: PF, a: Float32, c: Float32, n: Int):
    """dst = a xbar - c last (each coordinate: two pinned products, one subtraction)."""
    for j in range(n):  # small-loop(over the variables)
        dst[j] = nm_point[DType.float32](a, xbar[j], c, last[j])


def _opt_nelder_mead[BOUNDED: Bool, ADAPTIVE: Bool](x: PF, n: Int, kind: Int, A: PF, b: PF, m: Int, alpha: Float32,
                                                    maxiter: Int, maxfev: Int, xatol: Float32, fatol: Float32, ws: PF,
                                                    jac: PF, info: PF, Cb: PF, bounds_at: Int):
    """scipy's Nelder-Mead from x (in place); jac is NaN-free zero (no gradient is formed). BOUNDED (lane w641, T1:
    scipy/optimize/_optimize.py _minimize_neldermead with bounds): x0 clipped into the box, each initial vertex above
    its upper bound reflected below it (2 ub - v) then clipped, and every trial point (reflection, expansion, both
    contractions, each shrunk vertex) clipped, as scipy's; a compile-time variant chosen once per problem, so a
    problem without bounds runs the method as before. ADAPTIVE (lane w641a: scipy's options['adaptive'],
    _optimize.py:763-772, Gao and Han 2012): chi = 1 + 2/n, psi = 0.75 - 1/(2n), sigma = 1 - 1/n, computed once per
    problem; without it the coefficients are the literals 2, 1/2, 1/2 they always were (rho is 1 in both)."""
    # the expansion, contraction and shrink coefficients (scipy's chi, psi, sigma; rho = 1)
    var chi = Float32(2)
    var psi = Float32(0.5)
    var sigma = Float32(0.5)
    comptime if ADAPTIVE:
        var dim = Float32(n)
        chi = _nd_add(Float32(1), _nd_div(Float32(2), dim))
        psi = _nd_sub(Float32(0.75), _nd_div(Float32(1), _nd_mul(Float32(2), dim)))
        sigma = _nd_sub(Float32(1), _nd_div(Float32(1), dim))
    # the trial points' two coefficients each, once per problem (literals 3, 2 / 1.5, 0.5 / 0.5, -0.5 without ADAPTIVE)
    var exp_a = _nd_add(Float32(1), chi)
    var out_a = _nd_add(Float32(1), psi)
    var in_a = _nd_sub(Float32(1), psi)
    var in_c = -psi
    var sim = ws
    var fsim = sim + (n + 1) * n
    var xbar = fsim + (n + 1)
    var xr = xbar + n
    var xe = xr + n
    var row = xe + n
    var tmp = row + n
    var lo = row + n
    var hi = lo + n
    comptime if BOUNDED:
        tmp = hi + n
        opt_min_bounds(Cb, bounds_at, n, lo, hi)
        _clip_to(x, lo, hi, n)  # scipy: x0 = np.clip(x0, lower_bound, upper_bound)
    _copy(sim, x, n)
    for k in range(n):  # small-loop(over the initial simplex's vertices)
        var v = sim + (k + 1) * n
        _copy(v, x, n)
        if v[k] != Float32(0):
            v[k] = _nd_mul(Float32(1.05), v[k])
        else:
            v[k] = Float32(0.00025)
        comptime if BOUNDED:
            # scipy: sim = np.where(sim > ub, 2 ub - sim, sim), then np.clip
            for j in range(n):  # small-loop(over the variables)
                if v[j] > hi[j]:
                    v[j] = _nd_sub(_nd_mul(Float32(2), hi[j]), v[j])
            _clip_to(v, lo, hi, n)
    comptime if BOUNDED:
        if bounds_at > 0:  # lane w795: the caller's first simplex stands before the bounds (scipy's initial_simplex)
            for k in range(n + 1):  # small-loop(over the vertices)
                var v = sim + k * n
                for j in range(n):  # small-loop(over the variables: reflected and clipped as the one above)
                    v[j] = Cb[k * (n + 1) + j]
                    if v[j] > hi[j]:
                        v[j] = _nd_sub(_nd_mul(Float32(2), hi[j]), v[j])
                _clip_to(v, lo, hi, n)
    for k in range(n + 1):  # small-loop(over the vertices)
        fsim[k] = _nm_eval(kind, sim + k * n, n, A, b, m, alpha, tmp)
    var nfev = n + 1
    _nm_sort(sim, fsim, n, row)
    var it = 0
    var status = MIN_SUCCESS
    var inv_n = _nd_div(Float32(1), Float32(n))
    var last = sim + n * n
    while True:  # small-loop(over the iterations, at most maxiter: a setting)
        if nfev >= maxfev:
            status = MIN_MAXFEV
            break
        if it >= maxiter:
            status = MIN_MAXITER
            break
        var xs = Float32(0)
        var fs = Float32(0)
        for k in range(1, n + 1):  # small-loop(over the vertices but the best)
            fs = opt_max(fs, opt_abs(_nd_sub(fsim[0], fsim[k])))
            for j in range(n):  # small-loop(over the variables)
                xs = opt_max(xs, opt_abs(_nd_sub(sim[k * n + j], sim[j])))
        if xs <= xatol and fs <= fatol:
            break
        # M5: the centroid of the n best vertices
        for j in range(n):  # small-loop(over the variables)
            var acc = Float32(0)
            for k in range(n):  # small-loop(over the n best vertices, ascending)
                acc = _nd_add(acc, sim[k * n + j])
            xbar[j] = _nd_mul(acc, inv_n)
        _nm_point(xr, xbar, last, Float32(2), Float32(1), n)  # reflection: (1 + rho) xbar - rho x_last
        comptime if BOUNDED:
            _clip_to(xr, lo, hi, n)
        var fxr = _nm_eval(kind, xr, n, A, b, m, alpha, tmp)
        nfev += 1
        var shrink = False
        var asked = nm_asks[DType.float32](fxr, fsim[0], fsim[n - 1], fsim[n])
        if asked == NM_EXPAND:
            _nm_point(xe, xbar, last, exp_a, chi, n)  # expansion: (1 + rho chi) xbar - rho chi x_last
            comptime if BOUNDED:
                _clip_to(xe, lo, hi, n)
            var fxe = _nm_eval(kind, xe, n, A, b, m, alpha, tmp)
            nfev += 1
            if nm_takes[DType.float32](asked, fxe, fxr, fsim[n]):
                _copy(last, xe, n)
                fsim[n] = fxe
            else:
                _copy(last, xr, n)
                fsim[n] = fxr
        elif asked == NM_REFLECT:
            _copy(last, xr, n)
            fsim[n] = fxr
        elif asked == NM_OUTSIDE:
            _nm_point(xe, xbar, last, out_a, psi, n)  # outside contraction: (1 + psi) xbar - psi x
            comptime if BOUNDED:
                _clip_to(xe, lo, hi, n)
            var fxc = _nm_eval(kind, xe, n, A, b, m, alpha, tmp)
            nfev += 1
            if nm_takes[DType.float32](asked, fxc, fxr, fsim[n]):
                _copy(last, xe, n)
                fsim[n] = fxc
            else:
                shrink = True
        else:
            _nm_point(xe, xbar, last, in_a, in_c, n)  # inside contraction: (1 - psi) xbar + psi x
            comptime if BOUNDED:
                _clip_to(xe, lo, hi, n)
            var fxcc = _nm_eval(kind, xe, n, A, b, m, alpha, tmp)
            nfev += 1
            if nm_takes[DType.float32](asked, fxcc, fxr, fsim[n]):
                _copy(last, xe, n)
                fsim[n] = fxcc
            else:
                shrink = True
        if shrink:
            for k in range(1, n + 1):  # small-loop(over the vertices but the best)
                for j in range(n):  # small-loop(over the variables)
                    sim[k * n + j] = nm_shrunk[DType.float32](sim[j], sim[k * n + j], sigma)
                comptime if BOUNDED:
                    _clip_to(sim + k * n, lo, hi, n)
                fsim[k] = _nm_eval(kind, sim + k * n, n, A, b, m, alpha, tmp)
                nfev += 1
        it += 1
        _nm_sort(sim, fsim, n, row)
    _copy(x, sim, n)
    for j in range(n):  # small-loop(over the variables): no gradient is formed
        jac[j] = Float32(0)
    info[MI_STATUS] = Float32(status)
    info[MI_ITER] = Float32(it)
    info[MI_NFEV] = Float32(nfev)
    info[MI_FUN] = fsim[0]
    info[MI_GNORM] = Float32(0)


@always_inline
def opt_min_problem(bidx: Int, x0: PF, A: PF, b: PF, xo: PF, jac: PF, info: PF, pi: PI, pf: PF, ws: PF, Cb: PF):
    """Problem `bidx` of the batch: x0 / A / b at bidx times their strides, scratch `ws` (`opt_min_scratch`
    words), outputs x_out[bidx], jac_out[bidx], info[bidx]."""
    var n = Int(pi[MW_N])
    var m = Int(pi[MW_M])
    var kind = Int(pi[MW_OBJECTIVE])
    var xb = xo + bidx * n
    var x0b = x0 + bidx * Int(pi[MW_SX0])
    var Ab = A + bidx * Int(pi[MW_SA])
    var bb = b + bidx * Int(pi[MW_SB])
    _copy(xb, x0b, n)
    # lane w641 (T1): the bounds of L-BFGS-B and Nelder-Mead are the block's 2 n words (lb, ub) after its constraint
    # rows (none for these methods: offset 0), honoured when MW_BOUNDED; the variant is chosen once per problem
    var bounded = Int(pi[MW_BOUNDED]) != 0
    var bounds_at = (Int(pi[MW_MEQ]) + Int(pi[MW_MINEQ])) * (n + 1)
    if Int(pi[MW_METHOD]) == MIN_SLSQP:  # lane nf-leftovers-2: Cb the constraint block, shared by the batch
        opt_slsqp(xb, n, kind, Ab, bb, m, pf[MF_ALPHA], Cb, Int(pi[MW_MEQ]), Int(pi[MW_MINEQ]), Int(pi[MW_MAXITER]),
                  Int(pi[MW_MAXLS]), pf[MF_FTOL], ws, jac + bidx * n, info + bidx * MI_LEN)
    elif Int(pi[MW_METHOD]) == MIN_LBFGS:
        if bounded:
            _opt_lbfgs[True](xb, n, kind, Ab, bb, m, pf[MF_ALPHA], Int(pi[MW_MAXITER]), Int(pi[MW_MAXCOR]),
                             Int(pi[MW_MAXLS]), Int(pi[MW_MAXFEV]), pf[MF_GTOL], pf[MF_FTOL], ws, jac + bidx * n,
                             info + bidx * MI_LEN, Cb, bounds_at)
        else:
            _opt_lbfgs[False](xb, n, kind, Ab, bb, m, pf[MF_ALPHA], Int(pi[MW_MAXITER]), Int(pi[MW_MAXCOR]),
                              Int(pi[MW_MAXLS]), Int(pi[MW_MAXFEV]), pf[MF_GTOL], pf[MF_FTOL], ws, jac + bidx * n,
                              info + bidx * MI_LEN, Cb, bounds_at)
    elif Int(pi[MW_ADAPTIVE]) != 0:
        # lane w641a: scipy's adaptive Nelder-Mead (MW_ADAPTIVE), its own compile-time variant chosen once per problem
        if bounded:
            _opt_nelder_mead[True, True](xb, n, kind, Ab, bb, m, pf[MF_ALPHA], Int(pi[MW_MAXITER]),
                                         Int(pi[MW_MAXFEV]), pf[MF_XATOL], pf[MF_FATOL], ws, jac + bidx * n,
                                         info + bidx * MI_LEN, Cb, bounds_at)
        else:
            _opt_nelder_mead[False, True](xb, n, kind, Ab, bb, m, pf[MF_ALPHA], Int(pi[MW_MAXITER]),
                                          Int(pi[MW_MAXFEV]), pf[MF_XATOL], pf[MF_FATOL], ws, jac + bidx * n,
                                          info + bidx * MI_LEN, Cb, bounds_at)
    elif bounded:
        _opt_nelder_mead[True, False](xb, n, kind, Ab, bb, m, pf[MF_ALPHA], Int(pi[MW_MAXITER]), Int(pi[MW_MAXFEV]),
                                      pf[MF_XATOL], pf[MF_FATOL], ws, jac + bidx * n, info + bidx * MI_LEN, Cb,
                                      bounds_at)
    else:
        _opt_nelder_mead[False, False](xb, n, kind, Ab, bb, m, pf[MF_ALPHA], Int(pi[MW_MAXITER]), Int(pi[MW_MAXFEV]),
                                       pf[MF_XATOL], pf[MF_FATOL], ws, jac + bidx * n, info + bidx * MI_LEN, Cb,
                                       bounds_at)
