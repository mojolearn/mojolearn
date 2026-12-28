# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GRAPHICAL LASSO, WRITTEN ONCE ON A TEAM (lane w734, 2026-12-23): scikit-learn 1.9.1
`sklearn/covariance/_graph_lasso.py` `_graphical_lasso` for one alpha, the body of GraphicalLasso, GraphicalLassoCV and
covariance.graphical_lasso.

WHAT RUNS IT. x_prep op 149 (covariance/words.mojo COV_OP_GLASSO), one UNIT A PROBLEM (a fold of the cross-validation,
or the one fit): the host column runs a problem per worker with a team of one (x_prep/host/program.mojo), a device runs
one BLOCK of threads per problem (x_prep/device.mojo `glasso_kernel`, x_linear/team.mojo's team). The same statements,
every stored word written by exactly one thread, so the same words on every column.

WHAT IS CALLED, never copied: the Lasso of each column is the one Gram coordinate descent
(solver/impl/cd_gram_rows.mojo `gram_cd_team[1]`: scikit-learn's enet_coordinate_descent_gram with beta 0, warm started
from the precision's column) or, with mode='lars', the one LARS path on a given Gram (x_linear/lars.mojo `lars_fit` with
LARS_GRAM, its least pivot scikit-learn's eps), the products of the sub-matrix its `mt_init_qw_cell`, the Cholesky under
the log-determinant x_linear/tops.mojo `t_cholesky` and, for a precision that is not positive definite, the one LU's
cells (x_decomp/cells.mojo `lu_pivot` .. `lu_update_elem`), the log-likelihood covariance/body.mojo `gauss_loglik`. The
starting precision (scikit-learn's pinvh of the scaled covariance) is made by the program before this stage: ops 18 and
83.

ONE SWEEP (scikit-learn's loop): for each column idx, with W the covariance less row and column idx, s the empirical
covariance's row idx: coef = argmin 1/2 w'W w - s'w + alpha |w|_1; the precision's pivot 1 / (C_ii - C_{.,i}'coef),
its column -pivot coef, the covariance's column W coef. W is kept contiguous and one row and one column of it change
from idx - 1 to idx, as theirs. After the sweep the dual gap and the objective; the loop ends when |gap| < tol.

NAMED DIFFERENCES from scikit-learn:
  * float32 throughout; every sum ascending;
  * the dual gap is summed as sum_i (S_i . P_i + alpha sum_{j != i} |P_ij| - 1), the same quantity: at the solution
    every row's term is 0, so float32 keeps it where sum(S P) - d would lose it; the objective is formed from it;
  * the log-determinant is the Cholesky's while the precision is positive definite, else the LU's, as their slogdet: a
    sweep whose precision has an even count of negative eigenvalues has a positive determinant and goes on, an odd count
    makes the objective infinite;
  * mode='lars' takes the LARS path WITH the Lasso modification (a coefficient that crosses zero leaves the active
    set), which is the Lasso's solution; scikit-learn passes method='lars', the same path until a coefficient crosses.

No allocation, no launch. Imports the floor and leaves only."""
from std.memory import bitcast
from x_decomp.ops import FP, IP, fa, fs, fm, fd, fmad, flog, fabs, ld, st, i2f
from x_linear.team import Team, team_at, TEAM_SLOTS, TEAM_ROW_BUFS
from x_linear.tops import t_cholesky
from x_linear.lars import lars_fit
from x_decomp.cells import lu_pivot, lu_swap_elem, lu_diag, lu_l_elem, lu_update_elem
from solver.impl.cd_gram_rows import gram_cd_team, mt_init_qw_cell
from x_prep.common import p, ldi
from covariance.body import gauss_loglik, COV_LOG_2PI

#: scikit-learn's scale of the starting covariance's off-diagonal words
comptime GLASSO_START_SCALE = Float32(0.95)
#: INFO words of one problem: the sweeps this stage ran (scikit-learn's i + 1), the status, the last dual gap, 1.0 when
#: the gap passed tol
comptime GLASSO_INFO = 4
comptime GLASSO_OK = 0
#: a precision word that is not finite (their "The system is too ill-conditioned for this solver")
comptime GLASSO_ILL = 1
#: an objective that is not finite after the first sweep (their "Non SPD result: ...")
comptime GLASSO_NOT_SPD = 2
#: OPT's ints: the sweeps this stage may run, the inner solver's max_iter, mode (0 cd, 1 lars), the sweeps earlier stages
#: ran (covariance/glasso_run.mojo cuts a long fit), then `lars_fit`'s ip words
comptime GLASSO_OPT_LARS = 4
#: the LU step's words: `lu_diag`'s pivot and flag, then its info word
comptime GLASSO_LU_STEP = 3
#: the most steps of one LARS path (scikit-learn's lars_path_gram max_iter)
comptime GLASSO_LARS_STEPS = 500


@always_inline
def cov_glasso_words(d: Int, lars: Bool) -> Int:
    """Workspace words of one problem of d >= 2 features: the team's slots | W (d-1)^2 | s, Qw, coef, W coef (d-1
    each) | two row sums (d each; the second also the LU's pivot rows) | the factorization's copy d^2 | GLASSO_LU_STEP |
    ||s||^2 of each column (d) | with `lars` its res 2 (d-1) + 4, fw 2 (d-1)^2 + 7 (d-1) and iw 2 (d-1)."""
    var m = d - 1
    var words = TEAM_SLOTS + m * m + 4 * m + 2 * d + d * d + GLASSO_LU_STEP + d
    if lars:
        words += 2 * m + 4 + 2 * m * m + 7 * m + 2 * m
    return words


@always_inline
def _finite(v: Float32) -> Bool:
    return (bitcast[DType.uint32](v) & UInt32(0x7F800000)) != UInt32(0x7F800000)


@always_inline
def _other(b: Int, idx: Int) -> Int:
    """The feature the b-th word of a column without feature idx belongs to."""
    return b if b < idx else b + 1


def _glasso_lu_logdet(t: Team, f: FP, src: Int, work: Int, rows: Int, step: Int, d: Int) -> Tuple[Float32, Bool]:
    """numpy's slogdet of the d x d matrix at src, read only when its Cholesky failed: (log |det|, True) when the
    determinant is positive, (0, False) when it is negative or zero; uniform on the team. The one LU (x_decomp/cells.mojo
    `lu_serial`'s steps on its cells) in `work`: the lead picks the pivot row (`rows`, d int words) and tests the pivot
    (`step`, GLASSO_LU_STEP words); the swap is split over the columns, the elimination over the rows. The sum of
    log |U_kk|, k ascending."""
    var a = f.unsafe_offset(work)
    var piv = f.unsafe_bitcast[Int32]().unsafe_offset(rows)
    var word = f.unsafe_offset(step)
    for c in range(t.tid, d * d, t.nt):
        st(f, work + c, ld(f, src + c))
    if t.lead():
        st(f, step + 2, Float32(0))
    t.sync()
    for k in range(d):  # driver-loop: over the elimination's steps
        if t.lead():
            lu_pivot(a, piv, k, d)
        t.sync()
        for j in range(t.tid, d, t.nt):
            lu_swap_elem(a, piv, k, j, d)
        t.sync()
        if t.lead():
            lu_diag(a, word.unsafe_offset(2), word, k, d)
        t.sync()
        for i in range(k + 1 + t.tid, d, t.nt):
            lu_l_elem(a, word, k, i, d)
            for j in range(k + 1, d):
                lu_update_elem(a, word, k, i, j, d)
        t.sync()
    var v = Float32(0)
    var positive = 0
    if t.lead() and ld(f, step + 2) == Float32(0):
        var negative = False
        for k in range(d):
            var u = ld(f, work + k * d + k)
            if u < 0:
                negative = not negative
            if ldi(f, rows + k) != k:
                negative = not negative
            v = fa(v, flog(fabs(u)))
        if negative:
            v = Float32(0)
        else:
            positive = 1
    return (t.bcast(v, 0), t.bcast_int(positive, 1) == 1)


def _glasso_logdet(t: Team, f: FP, src: Int, work: Int, rows: Int, step: Int, d: Int) -> Tuple[Float32, Bool]:
    """(log det, True) of the d x d matrix at src when its determinant is positive, else (0, False); uniform on the
    team: from its Cholesky in `work` (2 sum_j log L_jj, j ascending) or, when a pivot is not positive, its LU."""
    for c in range(t.tid, d * d, t.nt):
        st(f, work + c, ld(f, src + c))
    t.sync()
    if not t_cholesky(t, f, work, d):
        return _glasso_lu_logdet(t, f, src, work, rows, step, d)
    var v = Float32(0)
    if t.lead():
        for j in range(d):
            v = fa(v, flog(ld(f, work + j * d + j)))
        v = fm(Float32(2), v)
    return (t.bcast(v, 0), True)


def cov_glasso_problem(k: Int, tid: Int, nt: Int, f: FP, q: IP):
    """q = [S, SSTRIDE, TEST, KEEP, C, P, WS, d, ALPHA, TOLS, OPT, COSTS, INFO, SCORE]; k = problem.
      S + k SSTRIDE       its empirical covariance (d x d); TEST + k SSTRIDE a held-out covariance (-1: none)
      KEEP + k d^2        the covariance the start was scaled from, put back into C when the solve fails (-1: not)
      C, P + k d^2        in: the scaled start and its pseudo-inverse (`cov_glasso_start_unit`, ops 18 and 83); out:
                          covariance_ and precision_
      WS + k words        `cov_glasso_words` words
      ALPHA               four words: alpha, then `lars_fit`'s fp: alpha / (d - 1) (its sample count is d - 1), 0, eps
      TOLS                three words: tol, enet_tol, 1000 eps
      OPT                 ints: max_iter, the inner max_iter, mode, the sweeps run before this stage (C and P are then
                          that stage's answers, not a start), `lars_fit`'s ip
      COSTS + k 2 max_iter  (objective, dual gap) of each sweep (-1: not kept)
      INFO + 4 k          GLASSO_INFO words
      SCORE + k           log_likelihood(TEST, P), -inf when it is not finite or the solve failed (-1: none)"""
    var d = p(q, 7)
    var m = d - 1
    var dd = d * d
    var emp = p(q, 0) + k * p(q, 1)
    var c = p(q, 4) + k * dd
    var pr = p(q, 5) + k * dd
    var opt = p(q, 10)
    var max_iter = ldi(f, opt)
    var inner = ldi(f, opt + 1)
    var lars = ldi(f, opt + 2) != 0
    var before = ldi(f, opt + 3)
    var alpha = ld(f, p(q, 8))
    var tol = ld(f, p(q, 9))
    var enet_tol = ld(f, p(q, 9) + 1)
    var eps1000 = ld(f, p(q, 9) + 2)
    var ws = p(q, 6) + k * cov_glasso_words(d, lars)
    var t = team_at(tid, nt, f.unsafe_offset(ws), 0, TEAM_ROW_BUFS, 0)
    var sub = ws + TEAM_SLOTS
    var row = sub + m * m
    var qw = row + m
    var coef = qw + m
    var column = coef + m
    var rsum = column + m
    var tsum = rsum + d
    var chol = tsum + d
    var step = chol + dd
    var norms = step + GLASSO_LU_STEP
    var lres = norms + d
    var lfw = lres + 2 * m + 4
    var liw = lfw + 2 * m * m + 7 * m
    # the column's coefficients: the descent's warm words, or the head of the LARS result
    var w = lres if lars else coef
    var costs = p(q, 11)
    if costs >= 0:
        costs += k * 2 * max_iter
    var status = GLASSO_OK
    var passed = False
    var n_iter = 1  # scikit-learn's i + 1, also for max_iter = 0
    var gap = bitcast[DType.float32](UInt32(0x7F800000))
    var logdet = Float32(0)
    var positive = False  # the precision's determinant
    if not lars:
        # ||s||^2 of every column, the descent's gap scale: the empirical covariance does not change over the sweeps, so
        # it is folded once, a column a thread (audit w761: every thread folded it at every column of every sweep). Read
        # past the barrier before the first descent
        for idx in range(t.tid, d, t.nt):
            var norm2 = Float32(0)
            for b in range(m):
                var v = ld(f, emp + idx * d + _other(b, idx))
                norm2 = fmad(v, v, norm2)
            st(f, norms + idx, norm2)
    for it in range(max_iter):  # driver-loop: over the sweeps
        n_iter = it + 1
        for idx in range(d):  # driver-loop: over the features (each column's Lasso reads the last one's answer)
            if idx == 0:
                for cell in range(t.tid, m * m, t.nt):
                    var a = cell // m
                    st(f, sub + cell, ld(f, c + (a + 1) * d + (cell - a * m) + 1))
            else:
                # W differs from the last column's in the row and the column of feature idx - 1 only
                var di = idx - 1
                for b in range(t.tid, m, t.nt):
                    var j = _other(b, idx)
                    st(f, sub + di * m + b, ld(f, c + di * d + j))
                    st(f, sub + b * m + di, ld(f, c + j * d + di))
            if lars:
                for b in range(t.tid, m, t.nt):
                    st(f, row + b, ld(f, emp + idx * d + _other(b, idx)))
                t.sync()
                lars_fit[True](t, f.unsafe_offset(sub), f.unsafe_offset(row), m, m, f.unsafe_bitcast[Int32]().unsafe_offset(opt + GLASSO_OPT_LARS),
                               f.unsafe_offset(p(q, 8) + 1), f.unsafe_offset(lres), f.unsafe_offset(lfw), f.unsafe_bitcast[Int32]().unsafe_offset(liw))
            else:
                var den = fa(ld(f, pr + idx * d + idx), eps1000)
                for b in range(t.tid, m, t.nt):
                    var j = _other(b, idx)
                    st(f, row + b, ld(f, emp + idx * d + j))
                    st(f, coef + b, fs(Float32(0), fd(ld(f, pr + j * d + idx), den)))
                t.sync()
                _ = gram_cd_team[1](t, f, sub, row, qw, coef, 0, m, 1, ld(f, norms + idx), alpha, Float32(0), inner,
                                    enet_tol, False, 0)
            t.sync()
            for b in range(t.tid, m, t.nt):
                mt_init_qw_cell(f, sub, w, column, m, 1, b)
            var dotted = Float32(0)
            for b in range(m):
                dotted = fmad(ld(f, c + _other(b, idx) * d + idx), ld(f, w + b), dotted)
            var pivot = fd(Float32(1), fs(ld(f, c + idx * d + idx), dotted))
            t.sync()
            if t.lead():
                st(f, pr + idx * d + idx, pivot)
            for b in range(t.tid, m, t.nt):
                var j = _other(b, idx)
                var v = fs(Float32(0), fm(pivot, ld(f, w + b)))
                st(f, pr + j * d + idx, v)
                st(f, pr + idx * d + j, v)
                var u = ld(f, column + b)
                st(f, c + idx * d + j, u)
                st(f, c + j * d + idx, u)
            t.sync()
        for i in range(t.tid, d, t.nt):
            var acc = fmad(ld(f, emp + i * d + i), ld(f, pr + i * d + i), Float32(-1))
            for j in range(d):
                if j != i:
                    var v = ld(f, pr + i * d + j)
                    acc = fmad(ld(f, emp + i * d + j), v, acc)
                    acc = fmad(alpha, fabs(v), acc)
            st(f, rsum + i, acc)
        t.sync()
        gap = Float32(0)
        for i in range(d):
            gap = fa(gap, ld(f, rsum + i))
        if not _finite(gap):
            # their first test reads the precision's words alone: a gap that is not finite over finite words (alpha inf
            # times 0) goes on to the objective's test. Reached by a failing fit only
            var whole = True
            for cell in range(dd):
                if not _finite(ld(f, pr + cell)):
                    whole = False
            if not whole:
                status = GLASSO_ILL
                break
            if gap != gap:
                gap = bitcast[DType.float32](UInt32(0x7FC00000))  # one quiet NaN on every column
        var det = _glasso_logdet(t, f, pr, chol, tsum, step, d)
        logdet = det[0]
        positive = det[1]
        var cost = bitcast[DType.float32](UInt32(0x7F800000))
        if not _finite(gap):
            cost = gap
        elif positive:
            # -2 log_likelihood + d log(2 pi) + alpha |P|_1 (off-diagonal), sum(S P) + alpha |P|_1 being gap + d
            cost = fa(fs(fa(gap, i2f(d)), logdet), fm(fm(Float32(2), i2f(d)), COV_LOG_2PI))
        if costs >= 0 and t.lead():
            st(f, costs + 2 * it, cost)
            st(f, costs + 2 * it + 1, gap)
        if fabs(gap) < tol:
            passed = True
            break
        if not _finite(cost) and before + it > 0:
            status = GLASSO_NOT_SPD
            break
    var keep = p(q, 3)
    if status != GLASSO_OK and keep >= 0:
        for cell in range(t.tid, dd, t.nt):
            st(f, c + cell, ld(f, keep + k * dd + cell))
    var score = p(q, 13)
    if score >= 0:
        var value = bitcast[DType.float32](UInt32(0xFF800000))
        if status == GLASSO_OK:
            if max_iter <= 0:  # no sweep ran: the start's precision
                var det = _glasso_logdet(t, f, pr, chol, tsum, step, d)
                logdet = det[0]
                positive = det[1]
            var test = p(q, 2) + k * p(q, 1)
            for i in range(t.tid, d, t.nt):
                var acc = Float32(0)
                for j in range(d):
                    acc = fmad(ld(f, test + i * d + j), ld(f, pr + i * d + j), acc)
                st(f, tsum + i, acc)
            t.sync()
            if positive and t.lead():
                var term = Float32(0)
                for i in range(d):
                    term = fa(term, ld(f, tsum + i))
                var ll = gauss_loglik(logdet, term, d)
                if _finite(ll):
                    value = ll
        if t.lead():
            st(f, score + k, value)
    if t.lead():
        var info = p(q, 12) + GLASSO_INFO * k
        st(f, info, i2f(n_iter))
        st(f, info + 1, i2f(status))
        st(f, info + 2, gap)
        st(f, info + 3, Float32(1) if passed else Float32(0))


def cov_glasso_unit(t: Int, f: FP, q: IP):
    """Problem t on a team of one: the host column's unit (a device launches `cov_glasso_problem` on a block)."""
    cov_glasso_problem(t, 0, 1, f, q)


def cov_glasso_start_unit(t: Int, f: FP, q: IP):
    """q = [S, SSTRIDE, FROM, FSTRIDE, d, C, COPY, KEEP]; t = (k d + a) d + b: scikit-learn's start of problem k,
    0.95 times the covariance FROM off the diagonal and the empirical covariance's own diagonal, into C and into COPY
    (the eigendecomposition destroys it); FROM's word into KEEP when given (>= 0). FROM may be C itself: a unit reads
    and writes its own cell."""
    var d = p(q, 4)
    var dd = d * d
    var k = t // dd
    var cell = t - k * dd
    var given = ld(f, p(q, 2) + k * p(q, 3) + cell)
    if p(q, 7) >= 0:
        st(f, p(q, 7) + t, given)
    var v: Float32
    if cell // d == cell % d:
        v = ld(f, p(q, 0) + k * p(q, 1) + cell)
    else:
        v = fm(GLASSO_START_SCALE, given)
    st(f, p(q, 5) + t, v)
    st(f, p(q, 6) + t, v)


def cov_absmax_unit(t: Int, f: FP, q: IP):
    """q = [M, cols, SKIP, OUT]; t = row: OUT[t] = max_b |M[t cols + b]|, leaving b = t out when SKIP is not 0 (the
    diagonal): `alpha_max`'s max |S_ab|, a != b, in two stages (the rows, then the row of their answers)."""
    var cols = p(q, 1)
    var skip = p(q, 2) != 0
    var top = Float32(0)
    for b in range(cols):
        if skip and b == t:
            continue
        var v = fabs(ld(f, p(q, 0) + t * cols + b))
        if v > top:
            top = v
    st(f, p(q, 3) + t, top)
