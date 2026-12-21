# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""QuantileRegressor by ADMM (lane/algos-linear, 2026-09-27).

Reference problem: scikit-learn `sklearn/linear_model/_quantile.py`,
min (1/n) sum_i rho_q(y_i - x_i'w - b) + alpha ||w||_1 (intercept
unpenalized), which they solve as a linear program (HiGHS). THIS IS NOT
THEIR SOLVER: it is the scaled-form ADMM of Boyd, Parikh, Chu, Peleato &
Eckstein, "Distributed Optimization and Statistical Learning via the
Alternating Direction Method of Multipliers" (2011), with the splitting
r = y - A beta (A = [X, 1]) and z = w:
    beta <- (A'A + E)^-1 (A'(y - r - u) + E'(z - v))   (one Cholesky, reused)
    r    <- prox of (1/(n rho)) rho_q at y - A beta - u  (section 6.4's pinball prox)
    z    <- soft(w + v, alpha / rho)                    (section 6.4 / 4.4.3)
    u    <- u + A beta + r - y ;  v <- v + w - z
with residual balancing every 10 iterations (section 3.4.1, mu = 10,
tau = 2) and the stopping rule of section 3.3.1 (eps_abs, eps_rel). Every
iteration runs in the same fixed order; the answer is w = z (exact zeros)
and b from beta. It reaches the LP's optimum to ADMM precision, not to a
vertex; the vertex polish below (lane sk-weq-linear) then moves it onto the
vertex when that does not raise the objective.

COLUMN EQUILIBRATION (lane/gap-board-refusals, 2026-10-02): the w = z
split is D w = D z with D = diag(||x_j||) (1 for a zero column), the
ADMM above on the column-scaled problem A D^-1 mapped back: E = D^2 in the
beta system, rhs gets D^2 (z - v), z <- soft(w + v, alpha / (rho d_j^2)),
and the residuals and norms are the scaled problem's (D (w - z), D w, D z,
D v, D dz and the d feature rows of A' dr divided by d_j). With E = I the
float32 system A'A + I lost the 1 on large or collinear columns (Istella:
a non-positive Cholesky pivot, NaN through every iteration); A'A + D^2 is
A'A + diag(A'A) on the weights: column-scaled, the columns' cosine matrix
plus I, every eigenvalue at least 1 there.

THE BLOCKED SCHEDULE (cgr-linear, 2026-10-03): every fold over the rows is
FOLD_BLOCK rows from zero, rows ascending, then the block partials folded
ascending (x_linear/tops.mojo's order), so the device runs every row pass on
the grid (x_linear/quantile_grid.mojo: a thread per (cell, row block), then a
thread per cell) and the host column runs the same folds one block at a
time. The triangular solves are column oriented (`chol_solve_cols`: the
forward solve is the row form's words, the back solve subtracts the solved
entries in descending order), so one block solves them with a barrier per
column. The one-block team schedule is gone.
"""
from x_decomp.ops import (
    FP, IP, fa, fs, fm, fd, fmad, fsqrt, fabs, fmax, ld, st, ldi, i2f, fill, copy,
    cholesky, axpy_acc, add_acc, row_dots, row_dot, fz,
)
# lane w530-t6: the one substitution cell (`chol_solve_cols`, `t_chol_solve_cols`)
from cholesky.trsm_cell import trsm_step, trsm_div
from std.sys.info import is_gpu
from x_linear.team import Team, solo, team_work
from x_linear.tops import fold_sq, fold_fa, fold_fa_blocked, FOLD_BLOCK


def _soft(a: Float32, t: Float32) -> Float32:
    if a > t:
        return fs(a, t)
    if a < -t:
        return fa(a, t)
    return Float32(0)


@always_inline
def _balance(prim_n: Float32, dual_n: Float32, eps_p: Float32, eps_d: Float32) -> Float32:
    """The residual balancing's rho factor (2, 1/2 or 0 = keep): the
    residuals RELATIVE to their stopping tolerances, prim/eps_p against
    dual/eps_d (OSQP's rule)."""
    # TOMBSTONE: MOJOLEARN_XQ_ABS_BALANCE (env arm, DECIDED by quality: the absolute rule compared two norms in
    # different units; on standardized Istella-S and taxi it doubled rho to ~4000x its start, float32 ADMM drifted
    # off the LP optimum (Istella-S r2 -1.7e11) and never met the tolerance in 5000 iterations) deleted 2026-11-18
    # by lane/fx-env-dead; code recoverable at 0c65d61fed. The request word fp[4] is no longer read.
    # Restore: git apply experiments/removed/MOJOLEARN_XQ_ABS_BALANCE.patch
    var p = fm(prim_n, eps_d)
    var dl = fm(dual_n, eps_p)
    if p > fm(Float32(10), dl):
        return Float32(2)
    if dl > fm(Float32(10), p):
        return Float32(0.5)
    return Float32(0)


# ------------------------------------------------ shared by both columns
@always_inline
def q_lower_cell(c: Int) -> Tuple[Int, Int]:
    """The c-th cell (j, k), k <= j, of an m x m lower triangle, row by row."""
    var j = 0
    var qq = c
    while qq >= j + 1:
        qq -= j + 1
        j += 1
    return (j, qq)


@always_inline
def q_a(x: FP, i: Int, d: Int, j: Int) -> Float32:
    """Entry (i, j) of A = [X, 1]."""
    return ld(x, i * d + j) if j < d else Float32(1)


@always_inline
def q_gram_part(x: FP, d: Int, j: Int, k: Int, lo: Int, cnt: Int) -> Float32:
    """(A'A)_jk over rows [lo, lo + cnt) from zero, rows ascending."""
    var acc = Float32(0)
    for i in range(lo, lo + cnt):
        acc = fmad(q_a(x, i, d, j), q_a(x, i, d, k), acc)
    return acc


@always_inline
def q_gram_cell(fw: FP, mm: Int, m: Int, d: Int, dq: Int, j: Int, k: Int, sum: Float32):
    """Store the folded cell (j, k), k <= j, of M = A'A + D^2 (both halves);
    a weight's diagonal also records d_j^2 (1 for a zero column)."""
    var acc = sum
    if j == k and j < d:
        var dj = acc if acc > Float32(0) else Float32(1)
        st(fw, dq + j, dj)
        acc = fa(acc, dj)
    st(fw, mm + j * m + k, acc)
    st(fw, mm + k * m + j, acc)


@always_inline
def q_spread_part(y: FP, ym: Float32, lo: Int, cnt: Int) -> Float32:
    """sum |y_i - ym| over rows [lo, lo + cnt) from zero, rows ascending."""
    var acc = Float32(0)
    for i in range(lo, lo + cnt):
        acc = fa(acc, fabs(fs(ld(y, i), ym)))
    return acc


@always_inline
def q_resid(y: FP, fw: FP, r: Int, u: Int, i: Int) -> Float32:
    """y_i - r_i - u_i, the beta-update's right-hand row."""
    return fs(fs(ld(y, i), ld(fw, r + i)), ld(fw, u + i))


@always_inline
def q_prox(vv: Float32, up: Float32, lo: Float32) -> Float32:
    """The pinball prox of one row."""
    if vv > up:
        return fs(vv, up)
    if vv < -lo:
        return fa(vv, lo)
    return Float32(0)


def chol_solve_cols(l: FP, loff: Int, m: Int, b: FP, boff: Int, w: FP, woff: Int):
    """Solve L L' x = b, column oriented; x lands in b, w is scratch (m).
    Forward: y_k = b_k / L_kk, then b_i -= L_ik y_k for i > k (each b_i
    sees k ascending: the row form's words). Back: x_k = y_k / L_kk, then
    y_i -= L_ki x_k for i < k, k descending. `t_chol_solve_cols` runs the
    same statements with the i of a column across a block.

    Each update and each pivot is the one substitution cell (cholesky/trsm_cell.mojo `trsm_step` / `trsm_div`;
    lane w530-t6: was `fs(b_i, fm(L, y))`, a rounded product then a rounded subtraction: bits change, the same on
    every column), the flushes in this family's `fz` spelling. The back sweep's order (k descending for each y_i)
    is the column sweep a team splits, the one departure from the cell's row order (k ascending), kept because the
    team updates every row of a column at once."""
    for k in range(m):
        var yk = fz(trsm_div[False](fz(ld(b, boff + k)), fz(ld(l, loff + k * m + k))))
        st(w, woff + k, yk)
        for i in range(k + 1, m):
            st(b, boff + i, fz(trsm_step[False](fz(ld(l, loff + i * m + k)), yk, fz(ld(b, boff + i)))))
    var k = m - 1
    while k >= 0:
        var xk = fz(trsm_div[False](fz(ld(w, woff + k)), fz(ld(l, loff + k * m + k))))
        st(b, boff + k, xk)
        for i in range(k):
            st(w, woff + i, fz(trsm_step[False](fz(ld(l, loff + k * m + i)), xk, fz(ld(w, woff + i)))))
        k -= 1


def t_chol_solve_cols(t: Team, l: FP, loff: Int, m: Int, b: FP, boff: Int, w: FP, woff: Int):
    """`chol_solve_cols` on a team: column k's updates across the team, one
    barrier per column; every thread computes the pivot quotient from the
    same words (the cell's, as `chol_solve_cols`)."""
    for k in range(m):
        var yk = fz(trsm_div[False](fz(ld(b, boff + k)), fz(ld(l, loff + k * m + k))))
        if t.lead():
            st(w, woff + k, yk)
        for i in range(k + 1 + t.tid, m, t.nt):
            st(b, boff + i, fz(trsm_step[False](fz(ld(l, loff + i * m + k)), yk, fz(ld(b, boff + i)))))
        t.sync()
    var k = m - 1
    while k >= 0:
        var xk = fz(trsm_div[False](fz(ld(w, woff + k)), fz(ld(l, loff + k * m + k))))
        if t.lead():
            st(b, boff + k, xk)
        for i in range(t.tid, k, t.nt):
            st(w, woff + i, fz(trsm_step[False](fz(ld(l, loff + k * m + i)), xk, fz(ld(w, woff + i)))))
        t.sync()
        k -= 1


@always_inline
def q_layout(n: Int, d: Int, m: Int) -> Array[Int, 12]:
    """fw offsets: M m*m | beta m | rhs m | r n | u n | ab n | tmp n | z d |
    v d | next rhs m | dsq d; [11] the total."""
    var o = Array[Int, 12](fill=0)
    o[0] = 0
    o[1] = m * m
    o[2] = o[1] + m
    o[3] = o[2] + m
    o[4] = o[3] + n
    o[5] = o[4] + n
    o[6] = o[5] + n
    o[7] = o[6] + n
    o[8] = o[7] + d
    o[9] = o[8] + d
    o[10] = o[9] + m
    o[11] = o[10] + d
    return o^


def q_start(nf: Float32, sw: Bool, den_sum: Float32, spread_sum: Float32, ysq: Float32) -> Array[Float32, 3]:
    """(den, rho, ||y||) from the folded sums (nf = the row count as a
    float): den = n or sum(w), rho = 1 / (n * max(mean |y - ym|, 1e-6)),
    the target norm."""
    var r = Array[Float32, 3](fill=Float32(0))
    r[0] = den_sum if sw else nf
    var spread = fmax(fd(spread_sum, nf), Float32(1e-6))
    r[1] = fd(Float32(1), fm(nf, spread))
    r[2] = fsqrt(ysq)
    return r^


def q_tail(fw: FP, nd: Int, d: Int, m: Int, beta: Int, rhs: Int, z: Int, v: Int, dq: Int,
           abn: Float32, rn: Float32, prim_rows: Float32, un_rows: Float32, ynorm: Float32, rho: Float32,
           alpha: Float32, eps_abs: Float32, eps_rel: Float32, it: Int) -> Tuple[Int, Float32]:
    """One iteration after its row folds (A' dr folded into rhs): the z- and
    v-updates, the residuals, the stop rule and the balancing. Returns
    (0 go on | 1 converged | 2 rescaled, the rho factor); a rescale has
    already scaled v by 1 / factor (the caller scales u and rho). nd = n + d."""
    var zdiff = Float32(0)
    var wn = Float32(0)
    var zn = Float32(0)
    # the column-equilibrated split: threshold alpha / (rho d_j^2), norms of D w, D z, D dz
    for j in range(d):
        var dj = ld(fw, dq + j)
        var wj = ld(fw, beta + j)
        wn = fmad(fm(dj, wj), wj, wn)
        var nz = _soft(fa(wj, ld(fw, v + j)), fd(alpha, fm(rho, dj)))
        var dzv = fs(nz, ld(fw, z + j))
        zdiff = fmad(fm(dj, dzv), dzv, zdiff)
        st(fw, z + j, nz)
        zn = fmad(fm(dj, nz), nz, zn)
    # dual updates and the primal residual (the row parts folded already)
    var prim = prim_rows
    for j in range(d):
        var pr = fs(ld(fw, beta + j), ld(fw, z + j))
        prim = fmad(fm(ld(fw, dq + j), pr), pr, prim)
        st(fw, v + j, fa(ld(fw, v + j), pr))
    # dual residual rho * || [D^-1 A' dr ; D dz] ||
    var dual = zdiff
    for j in range(m):
        var acc = ld(fw, rhs + j)
        if j < d:
            dual = fa(dual, fd(fm(acc, acc), ld(fw, dq + j)))
        else:
            dual = fmad(acc, acc, dual)
    var prim_n = fsqrt(prim)
    var dual_n = fm(rho, fsqrt(dual))
    var scale_p = fmax(fmax(fsqrt(abn), fsqrt(rn)), fmax(ynorm, fmax(fsqrt(wn), fsqrt(zn))))
    var eps_p = fa(fm(eps_abs, fsqrt(i2f(nd))), fm(eps_rel, scale_p))
    var un = un_rows
    for j in range(d):
        un = fmad(fm(ld(fw, dq + j), ld(fw, v + j)), ld(fw, v + j), un)
    var eps_d = fa(fm(eps_abs, fsqrt(i2f(m))), fm(fm(eps_rel, rho), fsqrt(un)))
    if prim_n <= eps_p and dual_n <= eps_d:
        return (1, Float32(1))
    if (it + 1) % 10 == 0:
        var factor = _balance(prim_n, dual_n, eps_p, eps_d)
        if factor != 0:
            var inv = fd(Float32(1), factor)
            for j in range(d):
                st(fw, v + j, fm(ld(fw, v + j), inv))
            return (2, factor)
    return (0, Float32(1))


# ------------------------------------------------ the vertex polish (lane sk-weq-linear, 2026-10-15)
# The LP's optimum is a vertex: with k columns in the support (the nonzero
# coefficients, plus the intercept) k rows sit exactly on the fitted plane.
# ADMM stops within its tolerance of that point (about 1e-4 relative), so a
# fit with integer sample weights and the same fit on repeated rows land at
# two different nearby points (scikit-learn's weight-equivalence check: an
# intercept-only fit gave 1.99979 weighted against 2.00032 repeated, where
# HiGHS returns the vertex 2.0 for both). The polish moves the ADMM answer
# onto a vertex:
#   1. the support S from z (exact zeros from the soft threshold);
#   2. every row's residual r_i under the ADMM answer; a row with zero weight
#      is never a candidate (a weight-0 row is a removed row);
#   3. rows taken in order of |r_i| (ties: the lower row index), each kept
#      when its restricted row A[i, S] keeps QP_INDEP of its norm after the
#      kept rows are projected out (classical Gram-Schmidt, twice), until k
#      rows are kept: A_R = L Q, L lower triangular, Q orthonormal rows;
#   4. the vertex A_R beta_S = y_R: beta_S = Q' L^-1 y_R;
#   5. kept only when its objective (1/den) sum w_i rho_q(r_i) + alpha |w|_1
#      is not above the ADMM answer's, so the polish never makes a fit worse.
# A repeated row projects to zero and is skipped, so a weight-w row and w
# copies of it reach the same vertex. The pick is exact (comparisons only)
# and every fold is the blocked order, so the host column below and
# x_linear/quantile_grid.mojo produce the same words.

#: A kept row keeps at least this fraction of its norm after projection. It
#: bounds the vertex system's condition near 1e3 * sqrt(k), where float32
#: keeps about four digits, as many as the ADMM tolerance (1e-4) it refines;
#: a smaller remainder is a (near) duplicate of a kept row.
comptime QP_INDEP = Float32(1e-3)
#: The key of a row that is not (or no longer) a candidate.
comptime QP_GONE = Float32(3.0e38)
#: Each round costs one pass over the row keys, about one ADMM iteration;
#: the cap bounds a fit whose candidates are mostly duplicates (16 copies of
#: every vertex row) to 16 k + 64 rounds, after which the ADMM answer stands.
comptime QP_ROUNDS_PER_COL = 16
comptime QP_ROUNDS_EXTRA = 64
# polish state words
comptime QP_K = 0
comptime QP_ACC = 1
comptime QP_DONE = 2
comptime QP_OK = 3
comptime QP_FADMM = 4
comptime QP_ROUNDS = 5
comptime QP_WORDS = 8


@always_inline
def qp_rounds(k: Int) -> Int:
    return QP_ROUNDS_PER_COL * k + QP_ROUNDS_EXTRA


@always_inline
def qp_layout(d: Int, m: Int) -> Array[Int, 10]:
    """Polish words: Q m*m | L m*m | y_R m | a m | v m | c m | t m | S m |
    coef d, intercept 1; [9] the total."""
    var o = Array[Int, 10](fill=0)
    o[0] = 0
    o[1] = m * m
    o[2] = 2 * m * m
    o[3] = o[2] + m
    o[4] = o[3] + m
    o[5] = o[4] + m
    o[6] = o[5] + m
    o[7] = o[6] + m
    o[8] = o[7] + m
    o[9] = o[8] + d + 1
    return o^


@always_inline
def qp_pin(r: Float32, q: Float32) -> Float32:
    """The pinball loss rho_q(r): q r for r >= 0, (q - 1) r below."""
    if r >= Float32(0):
        return fm(q, r)
    return fm(fs(q, Float32(1)), r)


@always_inline
def qp_row(x: FP, y: FP, n: Int, d: Int, sw: Bool, q: Float32, cz: FP, czo: Int, b: Float32, i: Int,
           keys: FP, terms: FP, want_keys: Bool):
    """Row i under the coefficients cz[czo, czo + d) and intercept b: its loss
    term w_i rho_q(r_i) (rho_q(r_i) unweighted) into terms[i]; with want_keys
    its key |r_i| into keys[i] (QP_GONE for a zero weight or a non-finite r)."""
    var r = fs(ld(y, i), fa(row_dot(x, i, d, cz, czo), b))
    var l = qp_pin(r, q)
    var live = True
    if sw:
        var wi = ld(y, n + i)
        l = fm(wi, l)
        live = wi > Float32(0)
    st(terms, i, l)
    if want_keys:
        var ar = fabs(r)
        st(keys, i, ar if (live and ar < QP_GONE) else QP_GONE)


def qp_objective(sum_terms: Float32, den: Float32, alpha: Float32, cz: FP, czo: Int, d: Int) -> Float32:
    """(1/den) sum_terms + alpha |coef|_1, |coef|_1 folded j ascending."""
    var l1 = Float32(0)
    for j in range(d):
        l1 = fa(l1, fabs(ld(cz, czo + j)))
    return fa(fd(sum_terms, den), fm(alpha, l1))


def qp_support(z: FP, zo: Int, d: Int, fi: Bool, pw: FP, so: Int) -> Int:
    """S (column indices as float32; d is the intercept) into pw[so, so + k); returns k."""
    var k = 0
    for j in range(d):
        if ld(z, zo + j) != Float32(0):
            st(pw, so + k, i2f(j))
            k += 1
    if fi:
        st(pw, so + k, i2f(d))
        k += 1
    return k


def qp_try_row(t: Team, x: FP, y: FP, d: Int, m: Int, i: Int, pw: FP, k: Int, acc: Int) -> Bool:
    """Row i of A restricted to S against the acc kept rows: classical
    Gram-Schmidt twice (each coefficient one thread's fold over S, each
    component one thread's fold over the kept rows), kept when the remainder
    keeps QP_INDEP of the row's norm; then L's row acc, y_R[acc] and Q's row
    acc are written. Every thread of the team calls it."""
    var o = qp_layout(d, m)
    var qo = o[0]
    var lo = o[1]
    var yo = o[2]
    var ao = o[3]
    var vo = o[4]
    var co = o[5]
    var so = o[7]
    for c in range(t.tid, k, t.nt):
        var a = q_a(x, i, d, Int(ld(pw, so + c)))
        st(pw, ao + c, a)
        st(pw, vo + c, a)
    for l in range(t.tid, acc, t.nt):
        st(pw, lo + acc * m + l, Float32(0))
    t.sync()
    for _p in range(2):
        for l in range(t.tid, acc, t.nt):
            var s = Float32(0)
            for c in range(k):
                s = fmad(ld(pw, qo + l * m + c), ld(pw, vo + c), s)
            st(pw, co + l, s)
            st(pw, lo + acc * m + l, fa(ld(pw, lo + acc * m + l), s))
        t.sync()
        for c in range(t.tid, k, t.nt):
            var s = ld(pw, vo + c)
            for l in range(acc):
                s = fmad(-ld(pw, co + l), ld(pw, qo + l * m + c), s)
            st(pw, vo + c, s)
        t.sync()
    var keep = 0
    if t.lead():
        var nv = Float32(0)
        var na = Float32(0)
        for c in range(k):
            nv = fmad(ld(pw, vo + c), ld(pw, vo + c), nv)
            na = fmad(ld(pw, ao + c), ld(pw, ao + c), na)
        nv = fsqrt(nv)
        na = fsqrt(na)
        if nv > fm(QP_INDEP, na):
            keep = 1
            st(pw, lo + acc * m + acc, nv)
            st(pw, yo + acc, ld(y, i))
    keep = t.bcast_int(keep, 1)
    if keep == 1:
        for c in range(t.tid, k, t.nt):
            st(pw, qo + acc * m + c, fd(ld(pw, vo + c), ld(pw, lo + acc * m + acc)))
        t.sync()
        return True
    return False


def qp_take(t: Team, x: FP, y: FP, d: Int, m: Int, pw: FP, ps: FP, keys: FP, best: Float32, ci: Int):
    """One round after the pick (the smallest key `best`, its row ci). Every
    thread enters with QP_DONE read as 0 and the same pick; the lead marks the
    row taken and moves the state words."""
    var k = Int(ld(ps, QP_K))
    var acc = Int(ld(ps, QP_ACC))
    var rounds = Int(ld(ps, QP_ROUNDS))
    t.sync()
    if best >= QP_GONE:
        if t.lead():
            st(ps, QP_DONE, Float32(1))
        return
    var kept = qp_try_row(t, x, y, d, m, ci, pw, k, acc)
    if t.lead():
        st(keys, ci, QP_GONE)
        var a2 = acc + 1 if kept else acc
        st(ps, QP_ACC, i2f(a2))
        st(ps, QP_ROUNDS, i2f(rounds + 1))
        if a2 == k:
            st(ps, QP_OK, Float32(1))
            st(ps, QP_DONE, Float32(1))
        elif rounds + 1 >= qp_rounds(k):
            st(ps, QP_DONE, Float32(1))


def qp_vertex(t: Team, pw: FP, d: Int, m: Int, k: Int):
    """beta_S = Q' L^-1 y_R into the polish coefficients (zero off S; the
    intercept at d): the forward solve on the lead, a component a thread."""
    var o = qp_layout(d, m)
    if t.lead():
        for r in range(k):
            var s = ld(pw, o[2] + r)
            for l in range(r):
                s = fmad(-ld(pw, o[1] + r * m + l), ld(pw, o[6] + l), s)
            st(pw, o[6] + r, fd(s, ld(pw, o[1] + r * m + r)))
        fill(pw, o[8], d + 1, Float32(0))
    t.sync()
    for c in range(t.tid, k, t.nt):
        var s = Float32(0)
        for l in range(k):
            s = fmad(ld(pw, o[0] + l * m + c), ld(pw, o[6] + l), s)
        st(pw, o[8] + Int(ld(pw, o[7] + c)), s)
    t.sync()


def _quantile_polish_host(x: FP, y: FP, n: Int, d: Int, fi: Bool, sw: Bool, q: Float32, alpha: Float32,
                          den: Float32, res: FP):
    """The vertex polish (above) on the host column: res holds the ADMM answer
    (coef d, intercept) and takes the vertex when its objective is not above."""
    var m = d + 1 if fi else d
    var o = qp_layout(d, m)
    var pwl = List[Float32](length=max(o[9], 1), fill=Float32(0))
    var keyl = List[Float32](length=max(n, 1), fill=Float32(0))
    var terml = List[Float32](length=max(n, 1), fill=Float32(0))
    var psl = List[Float32](length=QP_WORDS, fill=Float32(0))
    var twl = List[Float32](length=team_work(0, 3, 0), fill=Float32(0))
    var pw = FP(unsafe_from_address=Int(pwl.unsafe_ptr()))
    var keys = FP(unsafe_from_address=Int(keyl.unsafe_ptr()))
    var terms = FP(unsafe_from_address=Int(terml.unsafe_ptr()))
    var ps = FP(unsafe_from_address=Int(psl.unsafe_ptr()))
    var t = solo(FP(unsafe_from_address=Int(twl.unsafe_ptr())), 0, 3, 0)
    var k = qp_support(res, 0, d, fi, pw, o[7])
    if k > 0:
        var b = ld(res, d) if fi else Float32(0)
        for i in range(n):
            qp_row(x, y, n, d, sw, q, res, 0, b, i, keys, terms, True)
        var f_admm = qp_objective(fold_fa_blocked(terms, 0, 1, n), den, alpha, res, 0, d)
        st(ps, QP_K, i2f(k))
        while ld(ps, QP_DONE) == Float32(0):
            var best = QP_GONE
            var ci = 0
            for i in range(n):
                var kv = ld(keys, i)
                if kv < best:
                    best = kv
                    ci = i
            qp_take(t, x, y, d, m, pw, ps, keys, best, ci)
        if ld(ps, QP_OK) != Float32(0):
            qp_vertex(t, pw, d, m, k)
            var bp = ld(pw, o[8] + d) if fi else Float32(0)
            for i in range(n):
                qp_row(x, y, n, d, sw, q, pw, o[8], bp, i, keys, terms, False)
            var f_pol = qp_objective(fold_fa_blocked(terms, 0, 1, n), den, alpha, pw, o[8], d)
            if f_pol <= f_admm:
                copy(res, 0, pw, o[8], d)
                st(res, d, bp)
    _ = pwl^
    _ = keyl^
    _ = terml^
    _ = psl^
    _ = twl^
