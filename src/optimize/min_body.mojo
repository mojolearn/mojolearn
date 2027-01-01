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
when max |sim[1:] - sim[0]| <= xatol and max |fsim[0] - fsim[1:]| <= fatol, or at maxiter or maxfev. The iterations are
counted from 1, as scipy's (`iterations = 1` before its loop): maxiter = nit = 5 is the first simplex and four steps.

THE PINNED DECISIONS (the family's hazard rows; docs/families/optimize.md):
  M1 Armijo: accept when f_new <= f + c1 t g'd (`<=`); a direction with g'd >= 0 resets the history to -g.
  M2 the pair (s, y) is kept when s'y > 1e-10 y'y (strict); the oldest pair then leaves a full history. A pair not
     kept changes no word of the history (`opt_lbfgs_pair`).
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
from optimize.usermodel_objective import MIN_STATUS_ASKED, MIN_STATUS_DIVERGED  # lane w1245: `opt_min_problem[True]`
from usermodel.asked import (
    ASK_PENDING, ASK_RUNNING, ask_boundary, ask_ended, ask_ends, ask_hand_out, ask_keep, ask_kept, ask_load, ask_pending, ask_pending_row,
    ask_resumes, ask_run_begins, ask_skip, ask_store,
)
from usermodel.arith import int_word, word_int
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
from optimize.words import BOUNDED_EACH, MW_BOUNDED  # lane w641 (T1): the problem's bounds honoured by L-BFGS-B and Nelder-Mead
from optimize.words import MW_ADAPTIVE, MW_EACH  # lane w641a: scipy's adaptive Nelder-Mead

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


from optimize.linalg_body import opt_copy as _copy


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
        lo[unsafe_offset=j] = _bound_lo(Cb[unsafe_offset=at + j])
        hi[unsafe_offset=j] = _bound_hi(Cb[unsafe_offset=at + n + j])


@always_inline
def _clip_to(v: PF, lo: PF, hi: PF, n: Int):
    """v projected on the box, in place (scipy's np.clip)."""
    for j in range(n):  # small-loop(over the variables)
        v[unsafe_offset=j] = opt_clamp(v[unsafe_offset=j], lo[unsafe_offset=j], hi[unsafe_offset=j])


@always_inline
def _proj_grad_norm(x: PF, g: PF, lo: PF, hi: PF, n: Int) -> Float32:
    """max_i |P(x - g)_i - x_i|, scipy's L-BFGS-B stopping norm (P the projection on the box); NaN with a NaN."""
    var r = Float32(0)
    for j in range(n):  # small-loop(over the variables)
        var a = opt_abs(_nd_sub(opt_clamp(_nd_sub(x[unsafe_offset=j], g[unsafe_offset=j]), lo[unsafe_offset=j], hi[unsafe_offset=j]), x[unsafe_offset=j]))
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
        w[unsafe_offset=i] = Y[unsafe_offset=slot * n + j]
        w[unsafe_offset=hist + i] = _nd_mul(theta, S[unsafe_offset=slot * n + j])


def _lu_small(a: PF, piv: PF, r: Int) -> Bool:
    """The r x r matrix at a (row-major) factored in place, partial pivoting (the first largest |pivot| of the column,
    rows swapped, their indices kept as words in piv). False for an exactly zero pivot. r is at most 2 maxcor."""
    for c in range(r):  # small-loop(over the columns of a 2k x 2k matrix)
        var p = c
        var best = opt_abs(a[unsafe_offset=c * r + c])
        for i in range(c + 1, r):  # small-loop(over the rows below)
            var v = opt_abs(a[unsafe_offset=i * r + c])
            if v > best:
                best = v
                p = i
        piv[unsafe_offset=c] = Float32(p)
        if not (best > Float32(0)):
            return False
        if p != c:
            for j in range(r):  # small-loop(over the columns)
                var t = a[unsafe_offset=c * r + j]
                a[unsafe_offset=c * r + j] = a[unsafe_offset=p * r + j]
                a[unsafe_offset=p * r + j] = t
        var inv = _nd_div(Float32(1), a[unsafe_offset=c * r + c])
        for i in range(c + 1, r):  # small-loop(over the rows below)
            var l = _nd_mul(a[unsafe_offset=i * r + c], inv)
            a[unsafe_offset=i * r + c] = l
            for j in range(c + 1, r):  # small-loop(over the columns to the right)
                a[unsafe_offset=i * r + j] = _nd_sub(a[unsafe_offset=i * r + j], _nd_mul(l, a[unsafe_offset=c * r + j]))
    return True


def _lu_small_solve(a: PF, piv: PF, r: Int, v: PF):
    """v = A^-1 v in place, A's factor from `_lu_small`."""
    for c in range(r):  # small-loop(over the pivots, in order)
        var p = Int(piv[unsafe_offset=c])
        if p != c:
            var t = v[unsafe_offset=c]
            v[unsafe_offset=c] = v[unsafe_offset=p]
            v[unsafe_offset=p] = t
    for i in range(r):  # small-loop(forward: the unit lower factor)
        var acc = v[unsafe_offset=i]
        for j in range(i):  # small-loop(over the solved words)
            acc = _nd_sub(acc, _nd_mul(a[unsafe_offset=i * r + j], v[unsafe_offset=j]))
        v[unsafe_offset=i] = acc
    for k in range(r):  # small-loop(backward: the upper factor, last row first)
        var i = r - 1 - k
        var acc = v[unsafe_offset=i]
        for j in range(i + 1, r):  # small-loop(over the solved words)
            acc = _nd_sub(acc, _nd_mul(a[unsafe_offset=i * r + j], v[unsafe_offset=j]))
        v[unsafe_offset=i] = _nd_div(acc, a[unsafe_offset=i * r + i])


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
        var yy = opt_dot(Y.unsafe_offset(newest * n), Y.unsafe_offset(newest * n), n)
        theta = _nd_mul(yy, rho[unsafe_offset=newest])  # y'y / s'y (rho = 1 / s'y)
        # K = [[-D, L'], [L, theta S'S]] (row-major, 2k x 2k), factored once per iteration
        for i in range(hist):  # small-loop(over the kept pairs)
            var si = _slot_of(head, hist, i, maxcor)
            for j in range(hist):  # small-loop(over the kept pairs)
                var sj = _slot_of(head, hist, j, maxcor)
                var top = Float32(0)
                if i == j:
                    top = -opt_dot(S.unsafe_offset(si * n), Y.unsafe_offset(si * n), n)
                K[unsafe_offset=i * k2 + j] = top
                # L' (i, j) = L (j, i) = s_j' y_i for j > i
                K[unsafe_offset=i * k2 + hist + j] = opt_dot(S.unsafe_offset(sj * n), Y.unsafe_offset(si * n), n) if j > i else Float32(0)
                # L (i, j) = s_i' y_j for i > j, and S'S below its diagonal: the same products of the same words as row j's
                # (K is symmetric to the bit), read from there and not folded again
                if i > j:
                    K[unsafe_offset=(hist + i) * k2 + j] = K[unsafe_offset=j * k2 + hist + i]
                    K[unsafe_offset=(hist + i) * k2 + hist + j] = K[unsafe_offset=(hist + j) * k2 + hist + i]
                else:
                    K[unsafe_offset=(hist + i) * k2 + j] = Float32(0)
                    K[unsafe_offset=(hist + i) * k2 + hist + j] = _nd_mul(theta, opt_dot(S.unsafe_offset(si * n), S.unsafe_offset(sj * n), n))
        if not _lu_small(K, kp, k2):
            return False
    # the generalized Cauchy point: breakpoints, the path's direction (d_i = -g_i where t_i > 0)
    var fp = Float32(0)
    for j in range(n):  # small-loop(over the variables)
        xc[unsafe_offset=j] = x[unsafe_offset=j]
        var gj = g[unsafe_offset=j]
        var t = _nd_inf()
        if gj < Float32(0):
            t = _nd_div(_nd_sub(x[unsafe_offset=j], hi[unsafe_offset=j]), gj)
        elif gj > Float32(0):
            t = _nd_div(_nd_sub(x[unsafe_offset=j], lo[unsafe_offset=j]), gj)
        tb[unsafe_offset=j] = t
        d[unsafe_offset=j] = -gj if t > Float32(0) else Float32(0)
        fp = _nd_sub(fp, _nd_mul(d[unsafe_offset=j], d[unsafe_offset=j]))
    for i in range(k2):  # small-loop(over the compact form's 2k words)
        c[unsafe_offset=i] = Float32(0)
        p[unsafe_offset=i] = Float32(0)
    if hist > 0:
        for i in range(hist):  # small-loop(over the kept pairs): p = W' d
            var slot = _slot_of(head, hist, i, maxcor)
            p[unsafe_offset=i] = opt_dot(Y.unsafe_offset(slot * n), d, n)
            p[unsafe_offset=hist + i] = _nd_mul(theta, opt_dot(S.unsafe_offset(slot * n), d, n))
        for i in range(k2):  # small-loop(over the 2k words)
            u[unsafe_offset=i] = p[unsafe_offset=i]
        _lu_small_solve(K, kp, k2, u)
    var fpp = _nd_sub(_nd_mul(-theta, fp), opt_dot(p, u, k2) if hist > 0 else Float32(0))
    var dtmin = _nd_div(-fp, fpp) if fpp > Float32(0) else _nd_inf()
    var told = Float32(0)
    var bsel = -1
    var tsel = _nd_inf()
    for j in range(n):  # small-loop(over the variables): the smallest breakpoint, the first on a tie
        if d[unsafe_offset=j] != Float32(0) and tb[unsafe_offset=j] < tsel:
            tsel = tb[unsafe_offset=j]
            bsel = j
    var dt = tsel
    while bsel >= 0 and dtmin >= dt:  # small-loop(over the breakpoints passed, at most n)
        var bj = bsel
        var bound = hi[unsafe_offset=bj] if d[unsafe_offset=bj] > Float32(0) else lo[unsafe_offset=bj]
        var zb = _nd_sub(bound, x[unsafe_offset=bj])
        xc[unsafe_offset=bj] = bound
        for i in range(k2):  # small-loop(over the 2k words): c = c + dt p
            c[unsafe_offset=i] = _nd_add(c[unsafe_offset=i], _nd_mul(dt, p[unsafe_offset=i]))
        var gb = g[unsafe_offset=bj]
        var wmc = Float32(0)
        var wmp = Float32(0)
        var wmw = Float32(0)
        if hist > 0:
            _w_row(S, Y, n, head, hist, maxcor, theta, bj, w)
            for i in range(k2):  # small-loop(over the 2k words)
                u[unsafe_offset=i] = w[unsafe_offset=i]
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
                p[unsafe_offset=i] = _nd_add(p[unsafe_offset=i], _nd_mul(gb, w[unsafe_offset=i]))
        d[unsafe_offset=bj] = Float32(0)
        dtmin = _nd_div(-fp, fpp) if fpp > Float32(0) else _nd_inf()
        told = tsel
        bsel = -1
        tsel = _nd_inf()
        for j in range(n):  # small-loop(over the variables): the next breakpoint
            if d[unsafe_offset=j] != Float32(0) and tb[unsafe_offset=j] < tsel:
                tsel = tb[unsafe_offset=j]
                bsel = j
        dt = _nd_sub(tsel, told)
    if not (dtmin > Float32(0)):
        dtmin = Float32(0)
    if bsel < 0 and dtmin == _nd_inf():
        dtmin = Float32(0)  # no curvature along the path and no breakpoint left: the path's start
    told = _nd_add(told, dtmin)
    for j in range(n):  # small-loop(over the variables still moving): x_c
        if d[unsafe_offset=j] != Float32(0):
            xc[unsafe_offset=j] = opt_clamp(_nd_add(x[unsafe_offset=j], _nd_mul(told, d[unsafe_offset=j])), lo[unsafe_offset=j], hi[unsafe_offset=j])
    for i in range(k2):  # small-loop(over the 2k words): c = c + dtmin p
        c[unsafe_offset=i] = _nd_add(c[unsafe_offset=i], _nd_mul(dtmin, p[unsafe_offset=i]))
    # the subspace minimization over the free variables (strictly inside the box at x_c)
    # r = Z' (g + theta (x_c - x) - W M c), kept in d (0 for a fixed variable)
    if hist > 0:
        for i in range(k2):  # small-loop(over the 2k words)
            mc[unsafe_offset=i] = c[unsafe_offset=i]
        _lu_small_solve(K, kp, k2, mc)
    var free = 0
    for j in range(n):  # small-loop(over the variables)
        if xc[unsafe_offset=j] > lo[unsafe_offset=j] and xc[unsafe_offset=j] < hi[unsafe_offset=j]:
            free += 1
            var r = _nd_add(g[unsafe_offset=j], _nd_mul(theta, _nd_sub(xc[unsafe_offset=j], x[unsafe_offset=j])))
            if hist > 0:
                _w_row(S, Y, n, head, hist, maxcor, theta, j, w)
                r = _nd_sub(r, opt_dot(w, mc, k2))
            d[unsafe_offset=j] = r
        else:
            d[unsafe_offset=j] = Float32(0)
    var inv_theta = _nd_div(Float32(1), theta)
    if free > 0 and hist > 0:
        # v = M W' Z r; N = I - (1/theta) M W' Z Z' W; v = N^-1 v
        for i in range(k2):  # small-loop(over the 2k words)
            v[unsafe_offset=i] = Float32(0)
        for j in range(n):  # small-loop(over the variables, the free ones)
            if xc[unsafe_offset=j] > lo[unsafe_offset=j] and xc[unsafe_offset=j] < hi[unsafe_offset=j]:
                _w_row(S, Y, n, head, hist, maxcor, theta, j, w)
                for i in range(k2):  # small-loop(over the 2k words)
                    v[unsafe_offset=i] = _nd_add(v[unsafe_offset=i], _nd_mul(w[unsafe_offset=i], d[unsafe_offset=j]))
        _lu_small_solve(K, kp, k2, v)
        # W' Z Z' W into N, one pass over the variables (each row of W is made once, not once a column of N), every word its
        # fold over the free variables ascending
        for i in range(k2 * k2):  # small-loop(over the 2k x 2k words)
            N[unsafe_offset=i] = Float32(0)
        for j in range(n):  # small-loop(over the variables, the free ones)
            if xc[unsafe_offset=j] > lo[unsafe_offset=j] and xc[unsafe_offset=j] < hi[unsafe_offset=j]:
                _w_row(S, Y, n, head, hist, maxcor, theta, j, w)
                for i in range(k2):  # small-loop(over the 2k rows)
                    var wi = w[unsafe_offset=i]
                    for col in range(k2):  # small-loop(over the 2k columns)
                        N[unsafe_offset=i * k2 + col] = _nd_add(N[unsafe_offset=i * k2 + col], _nd_mul(wi, w[unsafe_offset=col]))
        for col in range(k2):  # small-loop(over the 2k columns of N)
            for i in range(k2):  # small-loop(over the 2k words): column col of W' Z Z' W
                u[unsafe_offset=i] = N[unsafe_offset=i * k2 + col]
            _lu_small_solve(K, kp, k2, u)  # M times the column
            for i in range(k2):  # small-loop(over the 2k words)
                var e = Float32(1) if i == col else Float32(0)
                N[unsafe_offset=i * k2 + col] = _nd_sub(e, _nd_mul(inv_theta, u[unsafe_offset=i]))
        if not _lu_small(N, np_, k2):
            return False
        _lu_small_solve(N, np_, k2, v)
    # du = -(1/theta) r - (1/theta^2) Z' W v, then x_bar
    var descent = Float32(0)
    for j in range(n):  # small-loop(over the variables)
        if xc[unsafe_offset=j] > lo[unsafe_offset=j] and xc[unsafe_offset=j] < hi[unsafe_offset=j]:
            var du = _nd_mul(-inv_theta, d[unsafe_offset=j])
            if hist > 0:
                _w_row(S, Y, n, head, hist, maxcor, theta, j, w)
                du = _nd_sub(du, _nd_mul(_nd_mul(inv_theta, inv_theta), opt_dot(w, v, k2)))
            tb[unsafe_offset=j] = du  # the free variable's subspace step (the breakpoints are spent)
            var xb = opt_clamp(_nd_add(xc[unsafe_offset=j], du), lo[unsafe_offset=j], hi[unsafe_offset=j])
            descent = _nd_add(descent, _nd_mul(g[unsafe_offset=j], _nd_sub(xb, x[unsafe_offset=j])))
        else:
            tb[unsafe_offset=j] = Float32(0)
            descent = _nd_add(descent, _nd_mul(g[unsafe_offset=j], _nd_sub(xc[unsafe_offset=j], x[unsafe_offset=j])))
    if descent < Float32(0):
        # the 2011 variant: x_bar = P(x_c + Z du)
        for j in range(n):  # small-loop(over the variables)
            d[unsafe_offset=j] = _nd_sub(opt_clamp(_nd_add(xc[unsafe_offset=j], tb[unsafe_offset=j]), lo[unsafe_offset=j], hi[unsafe_offset=j]), x[unsafe_offset=j])
        return True
    # else the 1995 form: the largest alpha <= 1 keeping x_c + alpha Z du in the box
    var astar = Float32(1)
    for j in range(n):  # small-loop(over the variables)
        var du = tb[unsafe_offset=j]
        if du > Float32(0):
            astar = opt_min(astar, _nd_div(_nd_sub(hi[unsafe_offset=j], xc[unsafe_offset=j]), du))
        elif du < Float32(0):
            astar = opt_min(astar, _nd_div(_nd_sub(lo[unsafe_offset=j], xc[unsafe_offset=j]), du))
    for j in range(n):  # small-loop(over the variables)
        d[unsafe_offset=j] = _nd_sub(opt_clamp(_nd_add(xc[unsafe_offset=j], _nd_mul(astar, tb[unsafe_offset=j])), lo[unsafe_offset=j], hi[unsafe_offset=j]), x[unsafe_offset=j])
    return True


@always_inline
def opt_lbfgs_pair(xn: PF, x: PF, gn: PF, g: PF, n: Int, maxcor: Int, S: PF, Y: PF, rho: PF, mut head: Int,
                   mut hist: Int, mut newest_yy: Float32) -> Bool:
    """M2: the pair s = xn - x, y = gn - g, taken into the ring's slot `head` when s'y > 1e-10 y'y (the oldest pair of a
    full history leaves it there); True when taken. A pair that is not taken leaves the history as it stood, every word
    of it: with a full history slot `head` is the oldest pair's, so nothing is written before the pair is judged
    (scipy's L-BFGS-B skips the update, its matrices unchanged). Both sums are folds over the differences, ascending."""
    var sy = Float32(0)
    var yy = Float32(0)
    for j in range(n):  # small-loop(over the variables)
        var s = _nd_sub(xn[unsafe_offset=j], x[unsafe_offset=j])
        var y = _nd_sub(gn[unsafe_offset=j], g[unsafe_offset=j])
        sy = _nd_add(sy, _nd_mul(s, y))
        yy = _nd_add(yy, _nd_mul(y, y))
    if not (sy > _nd_mul(LBFGS_PAIR_EPS, yy)):
        return False
    for j in range(n):  # small-loop(over the variables)
        S[unsafe_offset=head * n + j] = _nd_sub(xn[unsafe_offset=j], x[unsafe_offset=j])
        Y[unsafe_offset=head * n + j] = _nd_sub(gn[unsafe_offset=j], g[unsafe_offset=j])
    rho[unsafe_offset=head] = _nd_div(Float32(1), sy)
    newest_yy = yy
    head = (head + 1) % maxcor
    hist = min(hist + 1, maxcor)
    return True


def _opt_lbfgs[BOUNDED: Bool, ASKS: Bool = False](
        x: PF, n: Int, kind: Int, A: PF, b: PF, m: Int, alpha: Float32, maxiter: Int, maxcor: Int, maxls: Int,
        maxfun: Int, gtol: Float32, ftol: Float32, ws: PF, jac: PF, info: PF, Cb: PF, bounds_at: Int):
    """L-BFGS from x (in place); the gradient at the result into jac. BOUNDED (lane w641, T1: scipy's L-BFGS-B
    with bounds, the plan's "L-BFGS-B with bounds"): x0 clipped into the box, the direction `_lbfgsb_direction`'s
    (the generalized Cauchy point and the subspace step), the line search along it from at most 1 (so every trial
    stays in the box; each trial clipped against rounding), the stop on the projected gradient; a compile-time
    variant chosen once per problem, so a problem without bounds runs the two-loop recursion as before and pays for
    nothing of it. `maxfun` (scipy's): the solve stops after an iteration whose evaluations exceed it."""
    var g = ws
    var d = ws.unsafe_offset(n)
    var xn = ws.unsafe_offset(2 * n)
    var gn = ws.unsafe_offset(3 * n)
    var q = ws.unsafe_offset(4 * n)
    var S = ws.unsafe_offset(5 * n)
    var Y = S.unsafe_offset(maxcor * n)
    var rho = Y.unsafe_offset(maxcor * n)
    var al = rho.unsafe_offset(maxcor)
    var tmp = al.unsafe_offset(maxcor)
    # lane w641: the bounded variant's words, between L-BFGS's and the objective's (`_lbfgsb_extra`)
    var lo = al.unsafe_offset(maxcor)
    var hi = lo.unsafe_offset(n)
    var xc = hi.unsafe_offset(n)
    var tb = xc.unsafe_offset(n)
    var K = tb.unsafe_offset(n)
    var N = K.unsafe_offset(4 * maxcor * maxcor)
    var kp = N.unsafe_offset(4 * maxcor * maxcor)
    var np_ = kp.unsafe_offset(2 * maxcor)
    var pv = np_.unsafe_offset(2 * maxcor)
    var cv = pv.unsafe_offset(2 * maxcor)
    var uv = cv.unsafe_offset(2 * maxcor)
    var wv = uv.unsafe_offset(2 * maxcor)
    var vv = wv.unsafe_offset(2 * maxcor)
    var mcv = vv.unsafe_offset(2 * maxcor)
    comptime if BOUNDED:
        tmp = mcv.unsafe_offset(2 * maxcor)
        opt_min_bounds(Cb, bounds_at, n, lo, hi)
        _clip_to(x, lo, hi, n)  # scipy: x0 = np.clip(x0, lb, ub)
    var f = Float32(0)
    comptime if ASKS:
        # lane w1245: a run that begins at a saved iteration does not evaluate the start again (b: the ask state)
        if not ask_resumes(b):
            f = opt_objective[True](kind, x, n, A, b, m, alpha, g, True, tmp)
    else:
        f = opt_objective(kind, x, n, A, b, m, alpha, g, True, tmp)
    var nfev = 1
    var status = MIN_MAXITER
    var hist = 0
    var head = 0   # the slot the next pair writes
    var newest_yy = Float32(0)  # y'y of the newest pair, folded where the pair was taken (and not again at every iteration)
    var it = 0
    comptime if BOUNDED:
        if _proj_grad_norm(x, g, lo, hi, n) <= gtol:
            status = MIN_SUCCESS
    else:
        if opt_norm_inf(g, n) <= gtol:
            status = MIN_SUCCESS
    comptime if ASKS:
        # lane w1245 (usermodel/asked.mojo THE SAVED ITERATION): the run goes on from the iteration it saved: its
        # numbers and x, g and the pairs, which only an accepted step changes. Or the start itself is pending.
        if ask_resumes(b):
            f = ask_kept(b, 0)
            nfev = word_int(ask_kept(b, 1))
            hist = word_int(ask_kept(b, 2))
            head = word_int(ask_kept(b, 3))
            it = word_int(ask_kept(b, 4))
            status = MIN_MAXITER
            ask_load(b, n, 0, x, n)
            ask_load(b, n, n, g, n)
            ask_load(b, n, 2 * n, S, 2 * maxcor * n + maxcor)
            if hist > 0:
                var newest = (head - 1 + maxcor) % maxcor
                newest_yy = opt_dot(Y.unsafe_offset(newest * n), Y.unsafe_offset(newest * n), n)
        elif ask_pending(b) != ASK_RUNNING:
            return
    while status == MIN_MAXITER and it < maxiter:  # small-loop(over the iterations, at most maxiter: a setting)
        comptime if ASKS:
            if ask_boundary(b, it):  # a new iteration: saved once, where no evaluation of it has been asked
                ask_keep(b, 0, f)
                ask_keep(b, 1, int_word(nfev))
                ask_keep(b, 2, int_word(hist))
                ask_keep(b, 3, int_word(head))
                ask_keep(b, 4, int_word(it))
                ask_store(b, n, 0, x, n)
                ask_store(b, n, n, g, n)
                ask_store(b, n, 2 * n, S, 2 * maxcor * n + maxcor)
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
                var a = _nd_mul(rho[unsafe_offset=slot], opt_dot(S.unsafe_offset(slot * n), q, n))
                al[unsafe_offset=slot] = a
                for j in range(n):  # small-loop(over the variables)
                    q[unsafe_offset=j] = _nd_sub(q[unsafe_offset=j], _nd_mul(a, Y[unsafe_offset=slot * n + j]))
            if hist > 0:
                var newest = (head - 1 + maxcor) % maxcor
                var gamma = _nd_div(Float32(1), _nd_mul(rho[unsafe_offset=newest], newest_yy))
                for j in range(n):  # small-loop(over the variables)
                    q[unsafe_offset=j] = _nd_mul(gamma, q[unsafe_offset=j])
                for k in range(hist):  # small-loop(over the kept pairs, oldest first)
                    var slot = (head - hist + k + maxcor) % maxcor
                    var bb = _nd_mul(rho[unsafe_offset=slot], opt_dot(Y.unsafe_offset(slot * n), q, n))
                    var c = _nd_sub(al[unsafe_offset=slot], bb)
                    for j in range(n):  # small-loop(over the variables)
                        q[unsafe_offset=j] = _nd_add(q[unsafe_offset=j], _nd_mul(c, S[unsafe_offset=slot * n + j]))
            else:
                var gn2 = opt_sqrt(opt_dot(g, g, n))
                if gn2 > Float32(1):
                    step0 = _nd_div(Float32(1), gn2)
            for j in range(n):  # small-loop(over the variables)
                d[unsafe_offset=j] = -q[unsafe_offset=j]
            gd = opt_dot(g, d, n)
            if not (gd < Float32(0)):
                # M1: not a descent direction: the history is dropped and the step is the steepest descent
                hist = 0
                head = 0
                for j in range(n):  # small-loop(over the variables)
                    d[unsafe_offset=j] = -g[unsafe_offset=j]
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
                    xn[unsafe_offset=j] = opt_clamp(_nd_add(x[unsafe_offset=j], _nd_mul(t, d[unsafe_offset=j])), lo[unsafe_offset=j], hi[unsafe_offset=j])
                else:
                    xn[unsafe_offset=j] = _nd_add(x[unsafe_offset=j], _nd_mul(t, d[unsafe_offset=j]))
            fnew = opt_objective[ASKS](kind, xn, n, A, b, m, alpha, gn, True, tmp)
            nfev += 1
            if fnew <= _nd_add(f, _nd_mul(_nd_mul(LBFGS_C1, t), gd)):
                accepted = True
                break
            t = _nd_mul(Float32(0.5), t)
        comptime if ASKS:
            # lane w1245: a trial the tape had no answer for was answered zeros: nothing of this iteration is kept
            if ask_pending(b) != ASK_RUNNING:
                return
        if not accepted:
            status = MIN_LINE_SEARCH
            break
        # M2: the pair (s, y) into the history
        _ = opt_lbfgs_pair(xn, x, gn, g, n, maxcor, S, Y, rho, head, hist, newest_yy)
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
    info[unsafe_offset=MI_STATUS] = Float32(status)
    info[unsafe_offset=MI_ITER] = Float32(it)
    info[unsafe_offset=MI_NFEV] = Float32(nfev)
    info[unsafe_offset=MI_FUN] = f
    comptime if BOUNDED:
        info[unsafe_offset=MI_GNORM] = _proj_grad_norm(x, g, lo, hi, n)
    else:
        info[unsafe_offset=MI_GNORM] = opt_norm_inf(g, n)


@always_inline
def _nm_eval[ASKS: Bool = False](kind: Int, v: PF, n: Int, A: PF, b: PF, m: Int, alpha: Float32, tmp: PF) -> Float32:
    return opt_objective[ASKS](kind, v, n, A, b, m, alpha, tmp, False, tmp)


def _nm_sort(sim: PF, fsim: PF, n: Int, row: PF):
    """M4: the n + 1 vertices by f ascending, a stable insertion sort (rows moved through `row`)."""
    for i in range(1, n + 1):  # small-loop(over the vertices)
        var fi = fsim[unsafe_offset=i]
        _copy(row, sim.unsafe_offset(i * n), n)
        var j = i - 1
        while j >= 0 and fsim[unsafe_offset=j] > fi:  # small-loop(over the sorted prefix): strict, so ties keep their order
            fsim[unsafe_offset=j + 1] = fsim[unsafe_offset=j]
            _copy(sim.unsafe_offset((j + 1) * n), sim.unsafe_offset(j * n), n)
            j -= 1
        fsim[unsafe_offset=j + 1] = fi
        _copy(sim.unsafe_offset((j + 1) * n), row, n)


@always_inline
def _nm_point(dst: PF, xbar: PF, last: PF, a: Float32, c: Float32, n: Int):
    """dst = a xbar - c last (each coordinate: two pinned products, one subtraction)."""
    for j in range(n):  # small-loop(over the variables)
        dst[unsafe_offset=j] = nm_point[DType.float32](a, xbar[unsafe_offset=j], c, last[unsafe_offset=j])


def _opt_nelder_mead[BOUNDED: Bool, ADAPTIVE: Bool, ASKS: Bool = False](
        x: PF, n: Int, kind: Int, A: PF, b: PF, m: Int, alpha: Float32, maxiter: Int, maxfev: Int, xatol: Float32,
        fatol: Float32, ws: PF, jac: PF, info: PF, Cb: PF, bounds_at: Int):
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
    var fsim = sim.unsafe_offset((n + 1) * n)
    var xbar = fsim.unsafe_offset(n + 1)
    var xr = xbar.unsafe_offset(n)
    var xe = xr.unsafe_offset(n)
    var row = xe.unsafe_offset(n)
    var tmp = row.unsafe_offset(n)
    var lo = row.unsafe_offset(n)
    var hi = lo.unsafe_offset(n)
    comptime if BOUNDED:
        tmp = hi.unsafe_offset(n)
        opt_min_bounds(Cb, bounds_at, n, lo, hi)
        _clip_to(x, lo, hi, n)  # scipy: x0 = np.clip(x0, lower_bound, upper_bound)
    _copy(sim, x, n)
    for k in range(n):  # small-loop(over the initial simplex's vertices)
        var v = sim.unsafe_offset((k + 1) * n)
        _copy(v, x, n)
        if v[unsafe_offset=k] != Float32(0):
            v[unsafe_offset=k] = _nd_mul(Float32(1.05), v[unsafe_offset=k])
        else:
            v[unsafe_offset=k] = Float32(0.00025)
        comptime if BOUNDED:
            # scipy: sim = np.where(sim > ub, 2 ub - sim, sim), then np.clip
            for j in range(n):  # small-loop(over the variables)
                if v[unsafe_offset=j] > hi[unsafe_offset=j]:
                    v[unsafe_offset=j] = _nd_sub(_nd_mul(Float32(2), hi[unsafe_offset=j]), v[unsafe_offset=j])
            _clip_to(v, lo, hi, n)
    comptime if BOUNDED:
        if bounds_at > 0:  # lane w795: the caller's first simplex stands before the bounds (scipy's initial_simplex)
            for k in range(n + 1):  # small-loop(over the vertices)
                var v = sim.unsafe_offset(k * n)
                for j in range(n):  # small-loop(over the variables: reflected and clipped as the one above)
                    v[unsafe_offset=j] = Cb[unsafe_offset=k * (n + 1) + j]
                    if v[unsafe_offset=j] > hi[unsafe_offset=j]:
                        v[unsafe_offset=j] = _nd_sub(_nd_mul(Float32(2), hi[unsafe_offset=j]), v[unsafe_offset=j])
                _clip_to(v, lo, hi, n)
    comptime if ASKS:
        # lane w1245: a run that begins at a saved iteration passes the first simplex's statements again; its n + 1
        # evaluations are not asked (zeros, not counted), and the simplex is loaded below
        if ask_resumes(b):
            ask_skip(b, n + 1)
    for k in range(n + 1):  # small-loop(over the vertices)
        fsim[unsafe_offset=k] = _nm_eval[ASKS](kind, sim.unsafe_offset(k * n), n, A, b, m, alpha, tmp)
    var nfev = n + 1
    _nm_sort(sim, fsim, n, row)
    var it = 1  # (scipy's count: the first simplex is the first iteration)
    var status = MIN_SUCCESS
    var inv_n = _nd_div(Float32(1), Float32(n))
    var last = sim.unsafe_offset(n * n)
    comptime if ASKS:
        # lane w1245 (usermodel/asked.mojo THE SAVED ITERATION): the simplex and its values as the saved iteration had
        # them (an iteration writes them between its evaluations, so they are saved whole); or the first simplex itself
        # is pending
        if ask_resumes(b):
            nfev = word_int(ask_kept(b, 0))
            it = word_int(ask_kept(b, 1))
            ask_load(b, n, 0, sim, (n + 1) * (n + 1))
        elif ask_pending(b) != ASK_RUNNING:
            return
    while True:  # small-loop(over the iterations, at most maxiter: a setting)
        comptime if ASKS:
            # an iteration that asked what the tape could not answer went on with zeros: it is left here, unsaved
            if ask_pending(b) != ASK_RUNNING:
                return
            if ask_boundary(b, it):
                ask_keep(b, 0, int_word(nfev))
                ask_keep(b, 1, int_word(it))
                ask_store(b, n, 0, sim, (n + 1) * (n + 1))
        if nfev >= maxfev:
            status = MIN_MAXFEV
            break
        if it >= maxiter:
            status = MIN_MAXITER
            break
        var xs = Float32(0)
        var fs = Float32(0)
        for k in range(1, n + 1):  # small-loop(over the vertices but the best)
            fs = opt_max(fs, opt_abs(_nd_sub(fsim[unsafe_offset=0], fsim[unsafe_offset=k])))
            for j in range(n):  # small-loop(over the variables)
                xs = opt_max(xs, opt_abs(_nd_sub(sim[unsafe_offset=k * n + j], sim[unsafe_offset=j])))
        if xs <= xatol and fs <= fatol:
            break
        # M5: the centroid of the n best vertices
        for j in range(n):  # small-loop(over the variables)
            var acc = Float32(0)
            for k in range(n):  # small-loop(over the n best vertices, ascending)
                acc = _nd_add(acc, sim[unsafe_offset=k * n + j])
            xbar[unsafe_offset=j] = _nd_mul(acc, inv_n)
        _nm_point(xr, xbar, last, Float32(2), Float32(1), n)  # reflection: (1 + rho) xbar - rho x_last
        comptime if BOUNDED:
            _clip_to(xr, lo, hi, n)
        var fxr = _nm_eval[ASKS](kind, xr, n, A, b, m, alpha, tmp)
        nfev += 1
        var shrink = False
        var asked = nm_asks[DType.float32](fxr, fsim[unsafe_offset=0], fsim[unsafe_offset=n - 1], fsim[unsafe_offset=n])
        if asked == NM_EXPAND:
            _nm_point(xe, xbar, last, exp_a, chi, n)  # expansion: (1 + rho chi) xbar - rho chi x_last
            comptime if BOUNDED:
                _clip_to(xe, lo, hi, n)
            var fxe = _nm_eval[ASKS](kind, xe, n, A, b, m, alpha, tmp)
            nfev += 1
            if nm_takes[DType.float32](asked, fxe, fxr, fsim[unsafe_offset=n]):
                _copy(last, xe, n)
                fsim[unsafe_offset=n] = fxe
            else:
                _copy(last, xr, n)
                fsim[unsafe_offset=n] = fxr
        elif asked == NM_REFLECT:
            _copy(last, xr, n)
            fsim[unsafe_offset=n] = fxr
        elif asked == NM_OUTSIDE:
            _nm_point(xe, xbar, last, out_a, psi, n)  # outside contraction: (1 + psi) xbar - psi x
            comptime if BOUNDED:
                _clip_to(xe, lo, hi, n)
            var fxc = _nm_eval[ASKS](kind, xe, n, A, b, m, alpha, tmp)
            nfev += 1
            if nm_takes[DType.float32](asked, fxc, fxr, fsim[unsafe_offset=n]):
                _copy(last, xe, n)
                fsim[unsafe_offset=n] = fxc
            else:
                shrink = True
        else:
            _nm_point(xe, xbar, last, in_a, in_c, n)  # inside contraction: (1 - psi) xbar + psi x
            comptime if BOUNDED:
                _clip_to(xe, lo, hi, n)
            var fxcc = _nm_eval[ASKS](kind, xe, n, A, b, m, alpha, tmp)
            nfev += 1
            if nm_takes[DType.float32](asked, fxcc, fxr, fsim[unsafe_offset=n]):
                _copy(last, xe, n)
                fsim[unsafe_offset=n] = fxcc
            else:
                shrink = True
        if shrink:
            for k in range(1, n + 1):  # small-loop(over the vertices but the best)
                for j in range(n):  # small-loop(over the variables)
                    sim[unsafe_offset=k * n + j] = nm_shrunk[DType.float32](sim[unsafe_offset=j], sim[unsafe_offset=k * n + j], sigma)
                comptime if BOUNDED:
                    _clip_to(sim.unsafe_offset(k * n), lo, hi, n)
                fsim[unsafe_offset=k] = _nm_eval[ASKS](kind, sim.unsafe_offset(k * n), n, A, b, m, alpha, tmp)
                nfev += 1
        it += 1
        _nm_sort(sim, fsim, n, row)
    _copy(x, sim, n)
    for j in range(n):  # small-loop(over the variables): no gradient is formed
        jac[unsafe_offset=j] = Float32(0)
    info[unsafe_offset=MI_STATUS] = Float32(status)
    info[unsafe_offset=MI_ITER] = Float32(it)
    info[unsafe_offset=MI_NFEV] = Float32(nfev)
    info[unsafe_offset=MI_FUN] = fsim[unsafe_offset=0]
    info[unsafe_offset=MI_GNORM] = Float32(0)


@always_inline
def opt_min_problem[ASKS: Bool = False](bidx: Int, x0: PF, A: PF, b: PF, xo: PF, jac: PF, info: PF, pi: PI, pf: PF,
                                        ws: PF, Cb: PF):
    """Problem `bidx` of the batch: x0 / A / b at bidx times their strides, scratch `ws` (`opt_min_scratch`
    words), outputs x_out[bidx], jac_out[bidx], info[bidx].

    ASKS (lane w1245; usermodel/asked.mojo): the instance for an objective whose program calls the library (OBJ_ASKED):
    A holds the problems' tapes and b their ask states. L-BFGS and Nelder-Mead run as they are, from the iteration they
    last saved in the state, each evaluation answered from the tape; a run that met one the tape has no answer for hands
    its point out in the row's own outputs (jac, and the info row's status MIN_STATUS_ASKED with the ask's kind in its
    iteration word and its row in its evaluation word), which the rounds read (optimize/asked_run.mojo). SLSQP is not instantiated with it here: its asking
    instance is optimize/rules_body.mojo's `rules_asked_unit` (lane w1254). A compile-time parameter, False by default: the instance every other caller runs is the statements it was."""
    var n = Int(pi[unsafe_offset=MW_N])
    var m = Int(pi[unsafe_offset=MW_M])
    var kind = Int(pi[unsafe_offset=MW_OBJECTIVE])
    var xb = xo.unsafe_offset(bidx * n)
    var x0b = x0.unsafe_offset(bidx * Int(pi[unsafe_offset=MW_SX0]))
    var Ab = A.unsafe_offset(bidx * Int(pi[unsafe_offset=MW_SA]))
    var bb = b.unsafe_offset(bidx * Int(pi[unsafe_offset=MW_SB]))
    comptime if ASKS:
        if ask_ended(bb):
            return
    _copy(xb, x0b, n)
    comptime if ASKS:
        ask_run_begins(bb)  # lane w1245: once a run of a problem (a body that saved an iteration loads its own x)
    # lane w641 (T1): the bounds of L-BFGS-B and Nelder-Mead are the block's 2 n words (lb, ub) after its constraint
    # rows (none for these methods: offset 0), honoured when MW_BOUNDED; the variant is chosen once per problem
    var bounded = Int(pi[unsafe_offset=MW_BOUNDED]) != 0
    var bounds_at = (Int(pi[unsafe_offset=MW_MEQ]) + Int(pi[unsafe_offset=MW_MINEQ])) * (n + 1)
    if Int(pi[unsafe_offset=MW_BOUNDED]) == BOUNDED_EACH:
        bounds_at += bidx * 2 * n
    var steps = Int(pi[unsafe_offset=MW_MAXITER]) + bidx * Int(pi[unsafe_offset=MW_EACH])  # Nelder-Mead's maxiter
    if Int(pi[unsafe_offset=MW_METHOD]) == MIN_SLSQP:  # lane nf-leftovers-2: Cb the constraint block, shared by the batch
        opt_slsqp(xb, n, kind, Ab, bb, m, pf[unsafe_offset=MF_ALPHA], Cb, Int(pi[unsafe_offset=MW_MEQ]), Int(pi[unsafe_offset=MW_MINEQ]), Int(pi[unsafe_offset=MW_MAXITER]),
                  Int(pi[unsafe_offset=MW_MAXLS]), pf[unsafe_offset=MF_FTOL], ws, jac.unsafe_offset(bidx * n), info.unsafe_offset(bidx * MI_LEN))
    elif Int(pi[unsafe_offset=MW_METHOD]) == MIN_LBFGS:
        if bounded:
            _opt_lbfgs[True, ASKS](xb, n, kind, Ab, bb, m, pf[unsafe_offset=MF_ALPHA], Int(pi[unsafe_offset=MW_MAXITER]), Int(pi[unsafe_offset=MW_MAXCOR]),
                             Int(pi[unsafe_offset=MW_MAXLS]), Int(pi[unsafe_offset=MW_MAXFEV]), pf[unsafe_offset=MF_GTOL], pf[unsafe_offset=MF_FTOL], ws, jac.unsafe_offset(bidx * n),
                             info.unsafe_offset(bidx * MI_LEN), Cb, bounds_at)
        else:
            _opt_lbfgs[False, ASKS](xb, n, kind, Ab, bb, m, pf[unsafe_offset=MF_ALPHA], Int(pi[unsafe_offset=MW_MAXITER]), Int(pi[unsafe_offset=MW_MAXCOR]),
                              Int(pi[unsafe_offset=MW_MAXLS]), Int(pi[unsafe_offset=MW_MAXFEV]), pf[unsafe_offset=MF_GTOL], pf[unsafe_offset=MF_FTOL], ws, jac.unsafe_offset(bidx * n),
                              info.unsafe_offset(bidx * MI_LEN), Cb, bounds_at)
    elif Int(pi[unsafe_offset=MW_ADAPTIVE]) != 0:
        # lane w641a: scipy's adaptive Nelder-Mead (MW_ADAPTIVE), its own compile-time variant chosen once per problem
        if bounded:
            _opt_nelder_mead[True, True, ASKS](xb, n, kind, Ab, bb, m, pf[unsafe_offset=MF_ALPHA], steps,
                                         Int(pi[unsafe_offset=MW_MAXFEV]), pf[unsafe_offset=MF_XATOL], pf[unsafe_offset=MF_FATOL], ws, jac.unsafe_offset(bidx * n),
                                         info.unsafe_offset(bidx * MI_LEN), Cb, bounds_at)
        else:
            _opt_nelder_mead[False, True, ASKS](xb, n, kind, Ab, bb, m, pf[unsafe_offset=MF_ALPHA], steps,
                                          Int(pi[unsafe_offset=MW_MAXFEV]), pf[unsafe_offset=MF_XATOL], pf[unsafe_offset=MF_FATOL], ws, jac.unsafe_offset(bidx * n),
                                          info.unsafe_offset(bidx * MI_LEN), Cb, bounds_at)
    elif bounded:
        _opt_nelder_mead[True, False, ASKS](xb, n, kind, Ab, bb, m, pf[unsafe_offset=MF_ALPHA], steps, Int(pi[unsafe_offset=MW_MAXFEV]),
                                      pf[unsafe_offset=MF_XATOL], pf[unsafe_offset=MF_FATOL], ws, jac.unsafe_offset(bidx * n), info.unsafe_offset(bidx * MI_LEN), Cb,
                                      bounds_at)
    else:
        _opt_nelder_mead[False, False, ASKS](xb, n, kind, Ab, bb, m, pf[unsafe_offset=MF_ALPHA], steps, Int(pi[unsafe_offset=MW_MAXFEV]),
                                       pf[unsafe_offset=MF_XATOL], pf[unsafe_offset=MF_FATOL], ws, jac.unsafe_offset(bidx * n), info.unsafe_offset(bidx * MI_LEN), Cb,
                                       bounds_at)
    comptime if ASKS:
        # lane w1245: once a run of a problem, after its body. A run that met an evaluation its tape could not answer
        # left before it wrote its outputs: the info row says so, with the ask's kind and row, and jac carries the point
        var asked = ask_pending(bb)
        if asked != ASK_RUNNING:
            var row = info.unsafe_offset(bidx * MI_LEN)
            row[unsafe_offset=MI_STATUS] = Float32(MIN_STATUS_ASKED) if asked == ASK_PENDING else Float32(MIN_STATUS_DIVERGED)
            row[unsafe_offset=MI_ITER] = Float32(ask_hand_out(bb, n, jac.unsafe_offset(bidx * n)))
            row[unsafe_offset=MI_NFEV] = Float32(ask_pending_row(bb))
        else:
            ask_ends(bb)
