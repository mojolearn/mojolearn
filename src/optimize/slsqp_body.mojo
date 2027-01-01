# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The constrained minimizer of one problem (lane nf-leftovers-2, 2026-12-02): `minimize(method="SLSQP")`, a
sequential quadratic programming method of SLSQP's class (Kraft, "A software package for sequential quadratic
programming", DFVLR-FB 88-28, 1988), written ONCE: the device kernel (optimize/device.mojo, one thread per problem)
and the host task (optimize/host/host.mojo) both reach it through optimize/min_body.mojo `opt_min_problem`, so the
host column and every vendor write the same words. The objective is any minimize objective (a built-in family or a
UserObjective program, optimize/objective_body.mojo), never a Python callable.

THE CONSTRAINTS are linear, as scipy's dict form states them with fun(x) = A x - b: `meq` equalities A_e x - b_e = 0,
`mineq` inequalities A_i x - b_i >= 0, and the bounds lb <= x <= ub (a bound of magnitude >= 1e30, or NaN, is none).
Their block (optimize/words.mojo MW_MEQ, MW_MINEQ; the problem's seventh address, shared by every problem of a
batch) holds the meq then mineq rows of (n + 1) words [a | b], then lb (n), then ub (n). Here every row is one row
of C d <= -c or C d = -c with c the row's value at x: an equality a'x - b = 0 as it is, an inequality as
(-a)'x + b <= 0, a finite upper bound e_j'x - ub_j <= 0, a finite lower bound -e_j'x + lb_j <= 0.

ONE ITERATION (k):
  1. f, g = the objective and its gradient at x.
  2. The search direction d: the QP min 1/2 d'B d + g'd s.t. C d (=, <=) -c, B^-1 = H kept by BFGS, solved in its
     dual by Hildreth's procedure: K = C H C', h = C H g - c; per sweep, rows i = 0, 1, .. in order:
     w = (K lam)_i + h_i, lam_i <- lam_i - w / K_ii, an inequality's lam_i clamped at 0 (a row with K_ii <= 1e-20 is
     skipped); at most QP_SWEEPS (rows) sweeps, stopping after a sweep whose largest change is <= 1e-7 (1 + max
     |lam|). Then d = -H (g + C' lam). No row: d = -H g.
  3. The merit phi(z) = f(z) + mu viol(z), viol the sum of |c_i| over the equalities and max(0, c_i) over the rest;
     mu = max(mu, 2 max |lam_i|) (Powell's monotone weight). A PINNED BACKTRACKING ARMIJO SEARCH on phi: t = 1,
     halving until phi(x + t d) <= phi(x) + 1e-4 t D with D = g'd - mu viol(x), at most maxls trials. D >= 0 resets
     H to the identity once (the next iteration starts from steepest descent); a second failure is MIN_LINE_SEARCH.
  4. s = t d, y = g(x + s) - g(x) (the constraints are linear: the Lagrangian's gradient difference is y); the pair
     updates H by the inverse BFGS formula when s'y > 1e-10 y'y (M2 of optimize/min_body.mojo), else H is kept.
  2a. Stop before the search (Kraft's first test, scipy's too): |g'd| + sum |lam_i c_i| < acc and viol(x) < acc ->
     MIN_SUCCESS, x as it is: at a solution d is 0, or what rounding leaves of it, and no search along it can succeed. The
     second failure of 3 is MIN_SUCCESS too when both are below 10 acc (scipy's relaxed test: float32 resolves no
     smaller decrease of the merit).
  5. Stop (scipy's SLSQP test): |f - f_new| < acc and viol(x_new) < acc -> MIN_SUCCESS; k = maxiter ->
     MIN_MAXITER; the last iterate infeasible (viol >= acc) at a stop of any kind but the line search ->
     MIN_INFEASIBLE.
  6. FLOAT32'S RESOLUTION: an accepted step that moves no word of x repeats itself for ever (the pair is zero, so H
     is kept); the solve ends there with the status and the point maxiter would have given (an acc below what
     float32 resolves of the constraints' values ends so).
THE PINNED DECISIONS: every product `_nd_mul`, every sum an ascending fold from +0.0 (opt_dot), every comparison as
written above (`<=` for Armijo and the sweep stop, `<` for acc, `>` for the pair test), the rows in the block's
order then the bounds by ascending j (upper before lower). The direction, the merit and every update are one
thread's sequential statements, so a problem's words do not depend on the column.
"""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div
from optimize.linalg_body import PF, opt_abs, opt_max, opt_norm_inf, opt_dot, opt_is_nan
from optimize.objective_body import opt_objective
from optimize.words import MI_STATUS, MI_ITER, MI_NFEV, MI_FUN, MI_GNORM, MIN_SUCCESS, MIN_MAXITER, MIN_LINE_SEARCH
from optimize.words import MIN_INFEASIBLE
from usermodel.eval import um_jacobian_column, um_outputs  # lane w750: constraints that are programs
from checks.numerics import _nd_inf  # lane w774: a value that is no number promises without end
from optimize.difference_body import DIFF_EXACT, difference_column  # lane w829: a constraint's jac='2-point' or '3-point'
from optimize.difference_body import difference_column_of
from optimize.asked_rules import (  # lane w1254: programs that call the library
    ASKED_EQ, ASKED_IQ, ASKED_OBJECTIVE, AskedPrograms, ask_rule_slopes, ask_rule_values, rules_objective,
)
from usermodel.arith import int_word, word_int
from usermodel.asked import ASK_RUNNING, ask_keep, ask_kept, ask_load, ask_pending, ask_store

comptime SQP_C1 = Float32(1.0e-4)
# (SQP_PAIR_EPS and SQP_LAM_TOL are reasoned, not measured: they change the iterates, the same way on every column)
comptime SQP_PAIR_EPS = Float32(1.0e-10)
comptime SQP_NO_BOUND = Float32(1.0e30)
comptime SQP_KII_MIN = Float32(1.0e-20)
comptime SQP_LAM_TOL = Float32(1.0e-7)
comptime SQP_RELAXED = Float32(10.0)  # of acc, once the search has failed twice (scipy's `tol = 10 * acc`)
#: Hildreth sweeps per QP: QP_SWEEP_BASE + QP_SWEEP_PER_ROW rows
comptime QP_SWEEP_BASE = 100
comptime QP_SWEEP_PER_ROW = 50


@always_inline
def opt_slsqp_rows(n: Int, meq: Int, mineq: Int) -> Int:
    """The most rows one problem can hold: its linear rows and two bounds per variable."""
    return meq + mineq + 2 * n


@always_inline
def opt_slsqp_scratch(n: Int, rows: Int) -> Int:
    """Float32 words of one problem's scratch (the objective's own words are added by opt_min_scratch)."""
    return 8 * n + n * n + 2 * rows * n + 6 * rows + rows * rows


@always_inline
def _no_bound(v: Float32) -> Bool:
    return opt_is_nan(v) or opt_abs(v) >= SQP_NO_BOUND


def _rows[PINNED: Bool = False](Cb: PF, n: Int, meq: Int, mineq: Int, C: PF, rb: PF, kind: PF) -> Int:
    """The rows of C d (=, <=) -c as coefficient rows C (n words each), their b words rb (row value a'x - rb) and
    their kinds (0 equality, 1 inequality); returns the row count. PINNED (trust-constr, whose inequalities need an
    interior): a variable with lb = ub is one equality row, not two inequalities."""
    var k = 0
    var w = n + 1
    for i in range(meq + mineq):  # native data loop (the problem's linear rows, in the block's order)
        var neg = i >= meq
        for j in range(n):  # native data loop (one row's coefficients)
            var v = Cb[unsafe_offset=i * w + j]
            C[unsafe_offset=k * n + j] = _nd_sub(Float32(0), v) if neg else v
        var bv = Cb[unsafe_offset=i * w + n]
        rb[unsafe_offset=k] = _nd_sub(Float32(0), bv) if neg else bv
        kind[unsafe_offset=k] = Float32(1) if neg else Float32(0)
        k += 1
    var lb = Cb.unsafe_offset((meq + mineq) * w)
    var ub = lb.unsafe_offset(n)
    for j in range(n):  # native data loop (the bounds by ascending variable: upper, then lower)
        comptime if PINNED:
            if not _no_bound(ub[unsafe_offset=j]) and lb[unsafe_offset=j] == ub[unsafe_offset=j]:
                for t in range(n):  # native data loop (one bound row)
                    C[unsafe_offset=k * n + t] = Float32(1) if t == j else Float32(0)
                rb[unsafe_offset=k] = ub[unsafe_offset=j]
                kind[unsafe_offset=k] = Float32(0)
                k += 1
                continue
        if not _no_bound(ub[unsafe_offset=j]):
            for t in range(n):  # native data loop (one bound row)
                C[unsafe_offset=k * n + t] = Float32(1) if t == j else Float32(0)
            rb[unsafe_offset=k] = ub[unsafe_offset=j]
            kind[unsafe_offset=k] = Float32(1)
            k += 1
        if not _no_bound(lb[unsafe_offset=j]):
            for t in range(n):  # native data loop (one bound row)
                C[unsafe_offset=k * n + t] = Float32(-1) if t == j else Float32(0)
            rb[unsafe_offset=k] = _nd_sub(Float32(0), lb[unsafe_offset=j])
            kind[unsafe_offset=k] = Float32(1)
            k += 1
    return k


def _values(C: PF, rb: PF, x: PF, n: Int, rows: Int, c: PF):
    """c_i = C_i x - rb_i."""
    for i in range(rows):  # native data loop (the rows)
        c[unsafe_offset=i] = _nd_sub(opt_dot(C.unsafe_offset(i * n), x, n), rb[unsafe_offset=i])


def _viol(c: PF, kind: PF, rows: Int) -> Float32:
    var v = Float32(0)
    for i in range(rows):  # native data loop (the rows, ascending)
        if kind[unsafe_offset=i] == Float32(0):
            v = _nd_add(v, opt_abs(c[unsafe_offset=i]))
        elif c[unsafe_offset=i] > Float32(0):
            v = _nd_add(v, c[unsafe_offset=i])
    return v


def _set_identity(H: PF, n: Int):
    for i in range(n):  # native data loop (the matrix rows)
        for j in range(n):  # native data loop (one row)
            H[unsafe_offset=i * n + j] = Float32(1) if i == j else Float32(0)


def _direction(H: PF, g: PF, n: Int, C: PF, kind: PF, c: PF, rows: Int, CH: PF, K: PF, hv: PF, lam: PF, u: PF,
               d: PF):
    """Step 2: lam by Hildreth's sweeps, then d = -H (g + C' lam). u is n words of scratch."""
    for i in range(rows):  # native data loop (CH = C H, row by row)
        for j in range(n):  # native data loop (one row of C H)
            # H starts as the identity and `_bfgs` writes H_ij and H_ji the same word: its row j is its column j
            CH[unsafe_offset=i * n + j] = opt_dot(C.unsafe_offset(i * n), H.unsafe_offset(j * n), n)
    for i in range(rows):  # native data loop (K = CH C', h = CH g - c)
        for k in range(rows):  # native data loop (one row of K)
            K[unsafe_offset=i * rows + k] = opt_dot(CH.unsafe_offset(i * n), C.unsafe_offset(k * n), n)
        hv[unsafe_offset=i] = _nd_sub(opt_dot(CH.unsafe_offset(i * n), g, n), c[unsafe_offset=i])
        lam[unsafe_offset=i] = Float32(0)
    var sweeps = QP_SWEEP_BASE + QP_SWEEP_PER_ROW * rows
    for _ in range(sweeps):  # native data loop (Hildreth's sweeps, bounded)
        var change = Float32(0)
        var big = Float32(0)
        for i in range(rows):  # native data loop (the rows in order: each reads the newest lam)
            var kii = K[unsafe_offset=i * rows + i]
            if kii <= SQP_KII_MIN:
                continue
            var w = _nd_add(opt_dot(K.unsafe_offset(i * rows), lam, rows), hv[unsafe_offset=i])
            var nl = _nd_sub(lam[unsafe_offset=i], _nd_div(w, kii))
            if kind[unsafe_offset=i] != Float32(0) and nl < Float32(0):
                nl = Float32(0)
            change = opt_max(change, opt_abs(_nd_sub(nl, lam[unsafe_offset=i])))
            lam[unsafe_offset=i] = nl
            big = opt_max(big, opt_abs(nl))
        if change <= _nd_mul(SQP_LAM_TOL, _nd_add(Float32(1), big)):
            break
    for j in range(n):  # native data loop (u = g + C' lam, each word a fold over the rows, ascending)
        var acc = g[unsafe_offset=j]
        for i in range(rows):  # native data loop (the rows)
            acc = _nd_add(acc, _nd_mul(C[unsafe_offset=i * n + j], lam[unsafe_offset=i]))
        u[unsafe_offset=j] = acc
    for i in range(n):  # native data loop (d = -H u)
        d[unsafe_offset=i] = _nd_sub(Float32(0), opt_dot(H.unsafe_offset(i * n), u, n))


def _bfgs(H: PF, n: Int, s: PF, y: PF, hy: PF):
    """The inverse BFGS update of H by the pair (s, y) (the caller tested s'y > eps y'y)."""
    var sy = opt_dot(s, y, n)
    var rho = _nd_div(Float32(1), sy)
    for i in range(n):  # native data loop (hy = H y)
        hy[unsafe_offset=i] = opt_dot(H.unsafe_offset(i * n), y, n)
    var yhy = opt_dot(y, hy, n)
    var coef = _nd_add(_nd_mul(_nd_mul(rho, rho), yhy), rho)
    for i in range(n):  # native data loop (the matrix rows)
        for j in range(n):  # native data loop (one row)
            var cross = _nd_add(_nd_mul(hy[unsafe_offset=i], s[unsafe_offset=j]), _nd_mul(s[unsafe_offset=i], hy[unsafe_offset=j]))
            var v = _nd_sub(H[unsafe_offset=i * n + j], _nd_mul(rho, cross))
            H[unsafe_offset=i * n + j] = _nd_add(v, _nd_mul(coef, _nd_mul(s[unsafe_offset=i], s[unsafe_offset=j])))


@always_inline
def opt_slsqp(x: PF, n: Int, kind: Int, A: PF, b: PF, m: Int, alpha: Float32, Cb: PF, meq: Int, mineq: Int,
              maxiter: Int, maxls: Int, acc: Float32, ws: PF, jac: PF, info: PF):
    """`opt_slsqp_ruled` with linear constraints alone (minimize's problems): the program rows are compiled out."""
    opt_slsqp_ruled[False](x, n, kind, A, b, m, alpha, Cb, meq, mineq, maxiter, maxls, acc, ws, jac, info, A, 0, A, 0,
                           A, 0, 0, 0, AskedPrograms(), A)


# ---- constraints that are programs (lane w750, 2026-12-23): eq(x) = 0 and lb <= iq(x) <= ub, each a program of the
# variables that answers any number of values; `limits` is lb then ub, an infinity a side that does not bind. Every value
# is a row after the linear ones, linearized at x: eq_i as it is, then lb_i - iq_i <= 0 for every i, then iq_i - ub_i <= 0
# (a row of value -inf never enters the quadratic program: its multiplier is clamped at 0). The coefficients are the
# program's exact Jacobian (n forward sweeps). The rows' curvature reaches B through the pair's y, the Lagrangian's
# gradient difference: y + sum_i lam_i (C_i(x_new) - C_i(x)).


@always_inline
def _rule_sides(low: PF, niq: Int, limits: PF):
    """The rows of both sides of the second program's values, which stand in the first niq words of `low`."""
    for i in range(niq):  # native data loop (the two sides of a value)
        low[unsafe_offset=niq + i] = _nd_sub(low[unsafe_offset=i], limits[unsafe_offset=niq + i])
        low[unsafe_offset=i] = _nd_sub(limits[unsafe_offset=i], low[unsafe_offset=i])


@always_inline
def _tape_at(part: Int, slots: Int) -> Int:
    """Where in `scr` the program `part` (0 the equalities', 1 the inequalities') was evaluated last: its Jacobian at that
    point reads the words there, and no evaluation is made again."""
    return slots if part == 0 else 0


@always_inline
def _rule_values(eq: PF, neq: Int, iq: PF, niq: Int, limits: PF, x: PF, scr: PF, slots: Int, c: PF):
    """The program rows' values at x; each program's words stay in `scr` (`_tape_at`)."""
    if neq > 0:
        um_outputs(eq, scr.unsafe_offset(_tape_at(0, slots)), x, c)
    if niq > 0:
        var low = c.unsafe_offset(neq)
        um_outputs(iq, scr, x, low)
        _rule_sides(low, niq, limits)


@always_inline
def _rule_store(part: Int, neq: Int, niq: Int, n: Int, k: Int, col: PF, count: Int, C: PF):
    """Column k of a program's Jacobian into the program rows' coefficients."""
    for i in range(count):  # native data loop (one column)
        if part == 0:
            C[unsafe_offset=i * n + k] = col[unsafe_offset=i]
        else:
            C[unsafe_offset=(neq + i) * n + k] = _nd_sub(Float32(0), col[unsafe_offset=i])
            C[unsafe_offset=(neq + niq + i) * n + k] = col[unsafe_offset=i]


# ---- ASKS (lane w1254; usermodel/asked.mojo): the instance where the objective or a constraint's program calls the library.
# A program that does stands as its row table where its plan would (optimize/asked_rules.mojo), is evaluated from its tape
# and differentiated by differences of its values (`scheme`), or, of one value and with DIFF_EXACT, by its gradient; one that
# does not runs in the kernel beside it. `raw`: the programs' values at the point evaluated last (neq + niq words), then as
# many of scratch.


@always_inline
def _rule_values_asked(eq: PF, neq: Int, iq: PF, niq: Int, limits: PF, x: PF, n: Int, scr: PF, slots: Int, c: PF, raw: PF,
                       asks: AskedPrograms, s: PF):
    """`_rule_values` with programs that are asked; zeros where one is pending. Both are asked: the points are one."""
    if neq > 0:
        if asks.asks(ASKED_EQ):
            ask_rule_values(asks.tape_of(s, ASKED_EQ), asks.state_of(s, ASKED_EQ), eq, neq, x, n, c)
        else:
            um_outputs(eq, scr.unsafe_offset(_tape_at(0, slots)), x, c)
    if niq > 0:
        if asks.asks(ASKED_IQ):
            ask_rule_values(asks.tape_of(s, ASKED_IQ), asks.state_of(s, ASKED_IQ), iq, niq, x, n, c.unsafe_offset(neq))
        else:
            um_outputs(iq, scr, x, c.unsafe_offset(neq))
    for i in range(neq + niq):  # native data loop (the programs' values)
        raw[unsafe_offset=i] = c[unsafe_offset=i]
    if niq > 0:
        _rule_sides(c.unsafe_offset(neq), niq, limits)


@always_inline
def _rule_rows_asked(eq: PF, neq: Int, iq: PF, niq: Int, x: PF, n: Int, slots: Int, scr: PF, col: PF, C: PF, eq_scheme: Int,
                     iq_scheme: Int, spare: PF, sides: PF, raw: PF, asks: AskedPrograms, s: PF):
    """`_rule_rows` with programs that are asked, at x, where `raw` holds their values and `scr` the words of one that is not. A program ends at its first pending
    evaluation, the other goes on: its points depend on x alone."""
    for part in range(2):  # small-loop(the equalities' program, then the inequalities')
        var count = neq if part == 0 else niq
        if count == 0:
            continue
        var which = ASKED_EQ + part
        var plan = eq
        if part != 0:
            plan = iq
        var scheme = eq_scheme if part == 0 else iq_scheme
        var on = asks.asks(which)
        var tape = asks.tape_of(s, which)
        var state = asks.state_of(s, which)
        if on and scheme == DIFF_EXACT:  # (one value: optimize/value_objects.mojo `differ`)
            var rows = C.unsafe_offset(part * (neq + niq) * n)
            ask_rule_slopes(tape, state, plan, count, x, n, rows)
            if part == 1:
                for e in range(niq * n):  # native data loop (the lower side's rows)
                    C[unsafe_offset=neq * n + e] = _nd_sub(Float32(0), rows[unsafe_offset=e])
            continue
        var held = scr.unsafe_offset(_tape_at(part, slots))
        for k in range(n):  # native data loop (the Jacobian's columns)
            if on:
                difference_column_of[True](scheme, tape, x, n, k, raw.unsafe_offset(part * neq), raw.unsafe_offset(neq + niq),
                                           spare, col, count, Float32(0), sides[unsafe_offset=k], sides[unsafe_offset=n + k], state,
                                           plan)
                if ask_pending(state) != ASK_RUNNING:
                    break
            elif scheme != DIFF_EXACT:
                difference_column(scheme, plan, x, n, k, held, scr.unsafe_offset(2 * slots), spare, col, count, Float32(0),
                                  sides[unsafe_offset=k], sides[unsafe_offset=n + k])
            else:
                um_jacobian_column(plan, held, scr.unsafe_offset(2 * slots), k, col)
            _rule_store(part, neq, niq, n, k, col, count, C)


@always_inline
def _rule_rows[DIFF: Bool](eq: PF, neq: Int, iq: PF, niq: Int, x: PF, n: Int, slots: Int, scr: PF, col: PF, C: PF,
                           eq_scheme: Int, iq_scheme: Int, spare: PF, sides: PF):
    """The program rows' coefficients at x, where the programs were evaluated last (`_rule_values`: their words stand in `scr`,
    3 slots: the two programs', then a column's). `col`: max(neq, niq) words. DIFF: a program whose scheme is not
    DIFF_EXACT gives its Jacobian by that finite difference (optimize/difference_body.mojo; `spare`: n words), its steps
    inside the bounds `sides` (n lower ones, then n upper), as scipy's `_minimize_slsqp`."""
    for part in range(2):  # small-loop(the equalities' program, then the inequalities')
        var count = neq if part == 0 else niq
        if count == 0:
            continue
        var plan = eq if part == 0 else iq
        var held = scr.unsafe_offset(_tape_at(part, slots))
        for k in range(n):  # native data loop (the Jacobian's columns)
            comptime if DIFF:
                var scheme = eq_scheme if part == 0 else iq_scheme
                if scheme != DIFF_EXACT:
                    difference_column(scheme, plan, x, n, k, held, scr.unsafe_offset(2 * slots), spare, col, count, Float32(0), sides[unsafe_offset=k],
                                      sides[unsafe_offset=n + k])
                else:
                    um_jacobian_column(plan, held, scr.unsafe_offset(2 * slots), k, col)
            else:
                um_jacobian_column(plan, held, scr.unsafe_offset(2 * slots), k, col)
            _rule_store(part, neq, niq, n, k, col, count, C)


@always_inline
def _rule_pull(C: PF, lam: PF, rules: Int, n: Int, sign: Bool, dst: PF):
    """dst + or - sum_i lam_i C_i over the program rows, ascending."""
    for i in range(rules):  # native data loop (the program rows)
        for j in range(n):  # native data loop (one row)
            var v = _nd_mul(lam[unsafe_offset=i], C[unsafe_offset=i * n + j])
            dst[unsafe_offset=j] = _nd_add(dst[unsafe_offset=j], v) if sign else _nd_sub(dst[unsafe_offset=j], v)


@always_inline
def opt_slsqp_ruled_scratch(n: Int, rows: Int, rules: Int, slots: Int) -> Int:
    """`opt_slsqp_scratch` of the rows (program rows counted), the programs' words after it (the objective's own words
    are added by the caller)."""
    return opt_slsqp_scratch(n, rows) + rules + 3 * slots


@always_inline
def opt_slsqp_asked_scratch(n: Int, rows: Int, rules: Int, slots: Int) -> Int:
    """`opt_slsqp_ruled_scratch` of an asking instance: the programs' values and as many words again behind it."""
    return opt_slsqp_ruled_scratch(n, rows, rules, slots) + 2 * rules


@always_inline
def opt_slsqp_saved_words(n: Int, rows: Int, rules: Int) -> Int:
    """The words an asking instance saves of an iteration: x, the gradient, H, the program rows' coefficients, the rows'
    values."""
    return 2 * n + n * n + rules * n + rows


def _sqp_save(b: PF, n: Int, x: PF, g: PF, H: PF, C: PF, rules: Int, c: PF, rows: Int, f: Float32, v0: Float32, mu: Float32,
              nfev: Int, it: Int, reset: Bool):
    """ASKS: a new iteration, into program 0's state `b`."""
    ask_store(b, n, 0, x, n)
    ask_store(b, n, n, g, n)
    ask_store(b, n, 2 * n, H, n * n)
    ask_store(b, n, 2 * n + n * n, C, rules * n)
    ask_store(b, n, 2 * n + n * n + rules * n, c, rows)
    ask_keep(b, 0, f)
    ask_keep(b, 1, v0)
    ask_keep(b, 2, mu)
    ask_keep(b, 3, int_word(nfev))
    ask_keep(b, 4, int_word(it))
    ask_keep(b, 5, int_word(1 if reset else 0))


def opt_slsqp_ruled[RULES: Bool, DIFF: Bool = False, ASKS: Bool = False](
    x: PF, n: Int, kind: Int, A: PF, b: PF, m: Int, alpha: Float32, Cb: PF, meq: Int, mineq: Int, maxiter: Int, maxls: Int,
    acc: Float32, ws: PF, jac: PF, info: PF, eq: PF, neq: Int, iq: PF, niq: Int, limits: PF, slots: Int,
    eq_scheme: Int, iq_scheme: Int, asks: AskedPrograms, words: PF):
    """The SLSQP-class method from x (in place; module note); the objective's gradient at the result into jac. RULES:
    the programs eq (neq values) and iq (niq, between `limits`) are constraints too; `slots` the larger program's. DIFF:
    their Jacobians by `eq_scheme` and `iq_scheme` (`_rule_rows`; hy is free wherever it forms them). ASKS (with RULES; the
    comment above `_rule_values_asked`): `asks`, the programs' states and tapes among `words`, read by no other instance.
    Saved at every iteration, so a round asks again one line search (at most maxls trials, each the programs at one point)
    and the Jacobian's differences at the point it took (2 n a program)."""
    var g = ws
    var gn = g.unsafe_offset(n)
    var d = gn.unsafe_offset(n)
    var xn = d.unsafe_offset(n)
    var s = xn.unsafe_offset(n)
    var y = s.unsafe_offset(n)
    var hy = y.unsafe_offset(n)
    var u = hy.unsafe_offset(n)
    var H = u.unsafe_offset(n)
    var rules = neq + 2 * niq if RULES else 0
    var cap = opt_slsqp_rows(n, meq, mineq) + rules
    var C = H.unsafe_offset(n * n)
    var rb = C.unsafe_offset(cap * n)
    var rk = rb.unsafe_offset(cap)
    var c = rk.unsafe_offset(cap)
    var cn = c.unsafe_offset(cap)
    var hv = cn.unsafe_offset(cap)
    var lam = hv.unsafe_offset(cap)
    var CH = lam.unsafe_offset(cap)
    var K = CH.unsafe_offset(cap * n)
    var tmp = K.unsafe_offset(cap * cap)
    # the layout: 8 n-vectors, H (n x n), C (rows x n), six rows-vectors (rb, rk, c, cn, hv, lam), CH (rows x n),
    # K (rows x rows), then the objective's words: opt_slsqp_scratch + max(m, 1)
    var rows = _rows(Cb, n, meq, mineq, C, rb, rk)
    var fixed = rows                       # the linear rows; the program rows come after them
    var col = tmp.unsafe_offset(max(m, 1))              # RULES: the programs' words
    var scr = col.unsafe_offset(rules)
    comptime if RULES:
        for i in range(rules):  # native data loop (the program rows' kinds)
            rk[unsafe_offset=rows + i] = Float32(0) if i < neq else Float32(1)
        rows += rules
    _set_identity(H, n)
    var f = Float32(0)
    comptime if not ASKS:
        f = opt_objective(kind, x, n, A, b, m, alpha, g, True, tmp)
    var nfev = 1
    _values(C, rb, x, n, fixed, c)
    comptime if RULES and not ASKS:
        _rule_values(eq, neq, iq, niq, limits, x, scr, slots, c.unsafe_offset(fixed))
        _rule_rows[DIFF](eq, neq, iq, niq, x, n, slots, scr, col, C.unsafe_offset(fixed * n), eq_scheme, iq_scheme, hy,
                         Cb.unsafe_offset((meq + mineq) * (n + 1)))
    comptime if ASKS:
        if not asks.resumes(words):
            f = rules_objective[True](kind, x, n, A, b, m, alpha, g, True, tmp)
            _rule_values_asked(eq, neq, iq, niq, limits, x, n, scr, slots, c.unsafe_offset(fixed), scr.unsafe_offset(3 * slots), asks,
                               words)
            if asks.ended(words):
                return
            _rule_rows_asked(eq, neq, iq, niq, x, n, slots, scr, col, C.unsafe_offset(fixed * n), eq_scheme, iq_scheme, hy,
                             Cb.unsafe_offset((meq + mineq) * (n + 1)), scr.unsafe_offset(3 * slots), asks, words)
            if asks.ended(words):
                return
    var v0 = _viol(c, rk, rows)            # the violation at x
    var mu = Float32(0)
    var status = MIN_MAXITER
    var reset = False
    var it = 0
    comptime if ASKS:
        if asks.resumes(words):
            var held = asks.state_of(words, ASKED_OBJECTIVE)
            ask_load(held, n, 0, x, n)
            ask_load(held, n, n, g, n)
            ask_load(held, n, 2 * n, H, n * n)
            ask_load(held, n, 2 * n + n * n, C.unsafe_offset(fixed * n), rules * n)
            ask_load(held, n, 2 * n + n * n + rules * n, c, rows)
            f = ask_kept(held, 0)
            v0 = ask_kept(held, 1)
            mu = ask_kept(held, 2)
            nfev = word_int(ask_kept(held, 3))
            it = word_int(ask_kept(held, 4))
            reset = word_int(ask_kept(held, 5)) != 0
    while it < maxiter:  # native data loop (the SQP iterations of one problem)
        comptime if ASKS:
            if asks.boundary(words, nfev):
                _sqp_save(asks.state_of(words, ASKED_OBJECTIVE), n, x, g, H, C.unsafe_offset(fixed * n), rules, c, rows, f, v0,
                          mu, nfev, it, reset)
        _direction(H, g, n, C, rk, c, rows, CH, K, hv, lam, u, d)
        var gd = opt_dot(g, d, n)
        # what the quadratic program still promises; without end where f is no number: such a point is no solution, before the
        # search or after its second failure (scipy's `f == f` in both tests)
        var gain = opt_abs(gd) if f == f else _nd_inf()
        var lmax = Float32(0)
        for i in range(rows):  # native data loop (the multipliers)
            lmax = opt_max(lmax, opt_abs(lam[unsafe_offset=i]))
            if lam[unsafe_offset=i] != Float32(0):  # (a side that does not bind has the value -inf and the multiplier 0)
                gain = _nd_add(gain, opt_abs(_nd_mul(lam[unsafe_offset=i], c[unsafe_offset=i])))
        if gain < acc and v0 < acc:
            status = MIN_SUCCESS
            it += 1
            break
        mu = opt_max(mu, _nd_mul(Float32(2), lmax))
        var phi0 = _nd_add(f, _nd_mul(mu, v0))
        var D = _nd_sub(gd, _nd_mul(mu, v0))
        var relaxed = _nd_mul(SQP_RELAXED, acc)
        if not (D < Float32(0)):
            if reset:
                status = MIN_SUCCESS if gain < relaxed and v0 < relaxed else MIN_LINE_SEARCH
                break
            _set_identity(H, n)
            reset = True
            it += 1
            continue
        var t = Float32(1)
        var ok = False
        var f_trial = f
        var v_trial = v0
        for _ in range(max(maxls, 1)):  # native data loop (the pinned backtracking trials)
            for j in range(n):  # native data loop (the trial point)
                xn[unsafe_offset=j] = _nd_add(x[unsafe_offset=j], _nd_mul(t, d[unsafe_offset=j]))
            f_trial = rules_objective[ASKS](kind, xn, n, A, b, m, alpha, gn, True, tmp)
            nfev += 1
            _values(C, rb, xn, n, fixed, cn)
            comptime if ASKS:
                _rule_values_asked(eq, neq, iq, niq, limits, xn, n, scr, slots, cn.unsafe_offset(fixed), scr.unsafe_offset(3 * slots),
                                   asks, words)
                if asks.ended(words):
                    return
            comptime if RULES and not ASKS:
                _rule_values(eq, neq, iq, niq, limits, xn, scr, slots, cn.unsafe_offset(fixed))
            v_trial = _viol(cn, rk, rows)
            var phi = _nd_add(f_trial, _nd_mul(mu, v_trial))
            if phi <= _nd_add(phi0, _nd_mul(SQP_C1, _nd_mul(t, D))):
                ok = True
                break
            t = _nd_mul(t, Float32(0.5))
        if not ok:
            if reset:
                status = MIN_SUCCESS if gain < relaxed and v0 < relaxed else MIN_LINE_SEARCH
                break
            _set_identity(H, n)
            reset = True
            it += 1
            continue
        reset = False
        var moved = False
        for j in range(n):  # native data loop (the pair)
            moved = moved or xn[unsafe_offset=j] != x[unsafe_offset=j]
            s[unsafe_offset=j] = _nd_sub(xn[unsafe_offset=j], x[unsafe_offset=j])
            y[unsafe_offset=j] = _nd_sub(gn[unsafe_offset=j], g[unsafe_offset=j])
        comptime if RULES:
            _rule_pull(C.unsafe_offset(fixed * n), lam.unsafe_offset(fixed), rules, n, False, y)
            comptime if ASKS:
                _rule_rows_asked(eq, neq, iq, niq, xn, n, slots, scr, col, C.unsafe_offset(fixed * n), eq_scheme, iq_scheme, hy,
                                 Cb.unsafe_offset((meq + mineq) * (n + 1)), scr.unsafe_offset(3 * slots), asks, words)
                if asks.ended(words):
                    return
            else:
                _rule_rows[DIFF](eq, neq, iq, niq, xn, n, slots, scr, col, C.unsafe_offset(fixed * n), eq_scheme, iq_scheme, hy,
                                 Cb.unsafe_offset((meq + mineq) * (n + 1)))
            _rule_pull(C.unsafe_offset(fixed * n), lam.unsafe_offset(fixed), rules, n, True, y)
        if opt_dot(s, y, n) > _nd_mul(SQP_PAIR_EPS, opt_dot(y, y, n)):
            _bfgs(H, n, s, y, hy)
        var df = opt_abs(_nd_sub(f, f_trial))
        for j in range(n):  # native data loop (accept the step)
            x[unsafe_offset=j] = xn[unsafe_offset=j]
            g[unsafe_offset=j] = gn[unsafe_offset=j]
        for i in range(rows):  # native data loop (the rows' values at the new x)
            c[unsafe_offset=i] = cn[unsafe_offset=i]
        f = f_trial
        v0 = v_trial
        it += 1
        if df < acc and v0 < acc:
            status = MIN_SUCCESS
            break
        if not moved:
            break  # 6: x, H and so every later iteration are this one's words: maxiter's answer, reached now
    if status != MIN_LINE_SEARCH and status != MIN_SUCCESS and not (v0 < acc):
        status = MIN_INFEASIBLE
    for j in range(n):  # native data loop (the gradient out)
        jac[unsafe_offset=j] = g[unsafe_offset=j]
    info[unsafe_offset=MI_STATUS] = Float32(status)
    info[unsafe_offset=MI_ITER] = Float32(it)
    info[unsafe_offset=MI_NFEV] = Float32(nfev)
    info[unsafe_offset=MI_FUN] = f
    info[unsafe_offset=MI_GNORM] = opt_norm_inf(g, n)
