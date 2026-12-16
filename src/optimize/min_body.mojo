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
search of MINPACK-2, whose bracketing reads interpolated trial points: not reproduced).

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
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div
from optimize.linalg_body import PF, PI, opt_abs, opt_sqrt, opt_max, opt_norm_inf, opt_dot
from optimize.objective_body import opt_objective
# lane nf-leftovers-2 (2026-12-02): the constrained method (SLSQP's class)
from optimize.slsqp_body import opt_slsqp, opt_slsqp_rows, opt_slsqp_scratch
from optimize.words import (
    MW_N, MW_M, MW_METHOD, MW_OBJECTIVE, MW_MAXITER, MW_MAXFEV, MW_MAXCOR, MW_MAXLS, MW_SX0, MW_SA, MW_SB,
    MF_GTOL, MF_FTOL, MF_XATOL, MF_FATOL, MF_ALPHA, MI_STATUS, MI_ITER, MI_NFEV, MI_FUN, MI_GNORM, MI_LEN,
    MIN_LBFGS, MIN_SUCCESS, MIN_MAXFEV, MIN_MAXITER, MIN_LINE_SEARCH,
)
from optimize.words import MIN_SLSQP, MW_MEQ, MW_MINEQ  # lane nf-leftovers-2

comptime LBFGS_C1 = Float32(1.0e-4)
comptime LBFGS_PAIR_EPS = Float32(1.0e-10)


@always_inline
def opt_min_scratch(n: Int, m: Int, maxcor: Int, sqp_rows: Int = 0) -> Int:
    """Float32 words of one problem's scratch: the largest of the methods' needs, plus m for the objective.
    `sqp_rows` (lane nf-leftovers-2): SLSQP's row capacity (opt_slsqp_rows), 0 for the other methods."""
    var lbfgs = 5 * n + 2 * maxcor * n + 2 * maxcor
    var nm = (n + 1) * n + (n + 1) + 4 * n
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


def _opt_lbfgs(x: PF, n: Int, kind: Int, A: PF, b: PF, m: Int, alpha: Float32, maxiter: Int, maxcor: Int,
               maxls: Int, gtol: Float32, ftol: Float32, ws: PF, jac: PF, info: PF):
    """L-BFGS from x (in place); the gradient at the result into jac."""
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
    var f = opt_objective(kind, x, n, A, b, m, alpha, g, True, tmp)
    var nfev = 1
    var status = MIN_MAXITER
    var hist = 0
    var head = 0   # the slot the next pair writes
    var it = 0
    if opt_norm_inf(g, n) <= gtol:
        status = MIN_SUCCESS
    while status == MIN_MAXITER and it < maxiter:  # small-loop(over the iterations, at most maxiter: a setting)
        it += 1
        # the two-loop recursion: newest pair first, then oldest first
        _copy(q, g, n)
        for k in range(hist):  # small-loop(over the kept pairs, newest first)
            var slot = (head - 1 - k + maxcor) % maxcor
            var a = _nd_mul(rho[slot], opt_dot(S + slot * n, q, n))
            al[slot] = a
            for j in range(n):  # small-loop(over the variables)
                q[j] = _nd_sub(q[j], _nd_mul(a, Y[slot * n + j]))
        var step0 = Float32(1)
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
        var gd = opt_dot(g, d, n)
        if not (gd < Float32(0)):
            # M1: not a descent direction: the history is dropped and the step is the steepest descent
            hist = 0
            head = 0
            for j in range(n):  # small-loop(over the variables)
                d[j] = -g[j]
            gd = -opt_dot(g, g, n)
            var gn2 = opt_sqrt(-gd)
            step0 = _nd_div(Float32(1), gn2) if gn2 > Float32(1) else Float32(1)
        var t = step0
        var accepted = False
        var fnew = f
        for _ in range(maxls):  # small-loop(over the line search trials, at most maxls: a setting)
            for j in range(n):  # small-loop(over the variables)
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
        if rel <= ftol or opt_norm_inf(g, n) <= gtol:
            status = MIN_SUCCESS
    _copy(jac, g, n)
    info[MI_STATUS] = Float32(status)
    info[MI_ITER] = Float32(it)
    info[MI_NFEV] = Float32(nfev)
    info[MI_FUN] = f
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
        dst[j] = _nd_sub(_nd_mul(a, xbar[j]), _nd_mul(c, last[j]))


def _opt_nelder_mead(x: PF, n: Int, kind: Int, A: PF, b: PF, m: Int, alpha: Float32, maxiter: Int, maxfev: Int,
                     xatol: Float32, fatol: Float32, ws: PF, jac: PF, info: PF):
    """scipy's Nelder-Mead from x (in place); jac is NaN-free zero (no gradient is formed)."""
    var sim = ws
    var fsim = sim + (n + 1) * n
    var xbar = fsim + (n + 1)
    var xr = xbar + n
    var xe = xr + n
    var row = xe + n
    var tmp = row + n
    _copy(sim, x, n)
    for k in range(n):  # small-loop(over the initial simplex's vertices)
        var v = sim + (k + 1) * n
        _copy(v, x, n)
        if v[k] != Float32(0):
            v[k] = _nd_mul(Float32(1.05), v[k])
        else:
            v[k] = Float32(0.00025)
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
        var fxr = _nm_eval(kind, xr, n, A, b, m, alpha, tmp)
        nfev += 1
        var shrink = False
        if fxr < fsim[0]:
            _nm_point(xe, xbar, last, Float32(3), Float32(2), n)  # expansion: (1 + rho chi) xbar - rho chi x_last
            var fxe = _nm_eval(kind, xe, n, A, b, m, alpha, tmp)
            nfev += 1
            if fxe < fxr:
                _copy(last, xe, n)
                fsim[n] = fxe
            else:
                _copy(last, xr, n)
                fsim[n] = fxr
        elif fxr < fsim[n - 1]:
            _copy(last, xr, n)
            fsim[n] = fxr
        elif fxr < fsim[n]:
            _nm_point(xe, xbar, last, Float32(1.5), Float32(0.5), n)  # outside contraction
            var fxc = _nm_eval(kind, xe, n, A, b, m, alpha, tmp)
            nfev += 1
            if fxc <= fxr:
                _copy(last, xe, n)
                fsim[n] = fxc
            else:
                shrink = True
        else:
            _nm_point(xe, xbar, last, Float32(0.5), Float32(-0.5), n)  # inside contraction: (1 - psi) xbar + psi x
            var fxcc = _nm_eval(kind, xe, n, A, b, m, alpha, tmp)
            nfev += 1
            if fxcc < fsim[n]:
                _copy(last, xe, n)
                fsim[n] = fxcc
            else:
                shrink = True
        if shrink:
            for k in range(1, n + 1):  # small-loop(over the vertices but the best)
                for j in range(n):  # small-loop(over the variables)
                    var v = sim[k * n + j]
                    sim[k * n + j] = _nd_add(sim[j], _nd_mul(Float32(0.5), _nd_sub(v, sim[j])))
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
    if Int(pi[MW_METHOD]) == MIN_SLSQP:  # lane nf-leftovers-2: Cb the constraint block, shared by the batch
        opt_slsqp(xb, n, kind, Ab, bb, m, pf[MF_ALPHA], Cb, Int(pi[MW_MEQ]), Int(pi[MW_MINEQ]), Int(pi[MW_MAXITER]),
                  Int(pi[MW_MAXLS]), pf[MF_FTOL], ws, jac + bidx * n, info + bidx * MI_LEN)
    elif Int(pi[MW_METHOD]) == MIN_LBFGS:
        _opt_lbfgs(xb, n, kind, Ab, bb, m, pf[MF_ALPHA], Int(pi[MW_MAXITER]), Int(pi[MW_MAXCOR]), Int(pi[MW_MAXLS]),
                   pf[MF_GTOL], pf[MF_FTOL], ws, jac + bidx * n, info + bidx * MI_LEN)
    else:
        _opt_nelder_mead(xb, n, kind, Ab, bb, m, pf[MF_ALPHA], Int(pi[MW_MAXITER]), Int(pi[MW_MAXFEV]),
                         pf[MF_XATOL], pf[MF_FATOL], ws, jac + bidx * n, info + bidx * MI_LEN)
