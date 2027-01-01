# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of the revised PRIMAL simplex method of one linear program, two phases, with BLAND'S RULE or, asked
for (scipy's bland=False), the rule of the most negative reduced cost (lane
nf-lpqp, 2026-12-01; scipy.optimize.linprog's methods 'simplex' and 'revised simplex'; audit w996a, 2026-12-28:
written again IN STAGES, moved here from optimize/simplex_body.mojo, which keeps the layout and what every float64
method publishes).

    minimize c'x   subject to   A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub          (scipy.optimize.linprog)

STAGES, as the dual simplex body's (optimize/dual_simplex_body.mojo's note, which states why the words are the same
however a stage's cells are run). The pivots are a chain, each decided by the last; WITHIN a pivot the prices, the
reduced costs, the entering column, the ratios and the rows of B^-1 are independent cells and folds over chunks. This
file runs on that body's layout and takes the stages the two methods share from it (DS_*: the blocked products, the
pivot row, the factorization); its own are PS_*. One problem in one device thread or one host task of a batch
(`opt_simplex_problem`), one large problem across the host's workers (`opt_simplex_one[True]`), and one large
problem on every device thread (optimize/lp_drive.mojo `drive_ps_solve`) write the same words.

NUMBERS. binary64 words (core/d64_words.mojo), as the dual simplex body.

THE STANDARD FORM. Each variable becomes nonnegative columns: x = lb + s (lb finite; a finite ub adds the row
s <= ub - lb), x = ub - s (only ub finite), x = s+ - s- (free). Inequality and bound rows take a slack; a row whose
right-hand side is negative is multiplied by -1 (its sign word records it). Every row takes an ARTIFICIAL column,
which is the layout's logical column (column cols + r is the identity's r), and the artificials are the first basis
(B^-1 = I).

THE METHOD:
  phase 1 minimizes the sum of the artificials; a sum above the feasibility limit is infeasible (status 2). The
  artificials still basic are pivoted out, a row at a time, on the smallest nonbasic column whose entry of that row
  is above tol in size (a row with none is redundant and keeps its artificial). Phase 2 minimizes c with the
  artificials barred from entering. Unbounded (status 3): an entering column with no entry above tol. Iteration
  limit (status 1): maxiter pivots over both phases.

THE PINNED DECISIONS (the family's hazard rows; docs/families/optimize.md):
  S1 entering (BLAND'S RULE): the SMALLEST column index j with reduced cost d_j = c_j - pi' S_j < -tol; pi and
     pi' S_j are blocked folds over the rows. A stage finds each chunk's first such column and one thread the first
     chunk that has one; a problem in one thread walks the columns in order and stops at the first (`_ps_scan`): the
     same column, and no reduced cost formed behind it.
  S2 leaving (BLAND'S RULE): among rows with (B^-1 S_q)_r > tol, the smallest ratio x_B,r / a_r by an exact `<`; an
     exactly equal ratio goes to the row whose basic COLUMN index is smallest.
  S1', S2' THE LARGEST COEFFICIENT (SF_RULE 1; G. B. Dantzig, Linear Programming and Extensions, 1963; the published
     rule scipy's 'simplex' takes with bland=False): the column of the most negative d_j < -tol enters, the smallest
     index among exactly equal ones; the smallest ratio leaves, the smallest ROW among exactly equal ones. A stage
     finds each chunk's least and one thread the least of the chunks', both in ascending order by an exact `<`: the
     same column however the chunks are run. Pivoting the artificials out is the same under both rules.
  S3 the phase 1 verdict: infeasible when the artificials' sum is above tol_p max(1, sum |rhs|), tol_p a word of its
     own (HiGHS's primal_feasibility_tolerance; tol its dual one).
  S5 the basis is factored again by the dual simplex body's rule and stages (its D5: after every m pivots of a
     phase, and after ceil(m / 2) of them when the residual asks).
WHY IT ENDS: under Bland's rule no basis comes back (R. G. Bland, Mathematics of Operations Research 2, 1977); the
pivot limit ends a run that rounding would keep going. Under the largest coefficient a degenerate program can return
to a basis it left (E. M. L. Beale's example): the pivot limit ends that run (status 1).
Bland's rule is not the fastest pricing: this method is the family's exact-vertex reference; for a large problem the
dual simplex method ('highs-ds', 'highs') takes far fewer pivots.
BITS: every answer changes in its last bits against the one-thread form (the folds are blocked), on every column.

THE WORKSPACE. One problem's words: a UInt64 slice and an Int32 slice sized by `opt_simplex_scratch` /
`opt_simplex_iscratch` for the largest standard form (rows <= mub + meq + n, columns <= 3 n + mub). The Int32 slice
begins with each variable's kind, first column and bound row, each bound row's variable, and the shape's two counts
(`ps_shape`); the dual simplex body's Int32 words follow. No allocation, no launch, no Python.
"""
from std.sys import is_defined
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, dadd, dsub, dmul, ddiv, dlt, dgt, deq, dneg, dabs, dmax, dcanon,
)
from optimize.dual_simplex_body import (
    DC_TARGET, DC_TOL, DC_TOLP, DC_XBP, DC_XQ, DG_ALWAYS, DS_BLOCK, DS_CLEAR, DS_COL_FIN, DS_COL_PART, DS_D_PART, DS_MARK,
    DS_MAXITER, DS_NIT, DS_P, DS_PI_FIN, DS_PIVOT_ROW, DS_Q, DS_REFAC, DS_REFAC_END, DS_RES_FIN, DS_RES_MAX,
    DS_RES_PART, DS_ROW_PART, DS_RUN, DS_RUN_BEGIN, DS_STATUS, DsLayout, _dput, _ds_fold, _ds_part_words,
    _dst, ds_add_row, ds_count_pivot, ds_factor, ds_go, ds_layout, ds_row_operation, ds_tolerances, opt_dual_simplex_iscratch,
    opt_dual_simplex_scratch,
)
from optimize.simplex_body import VI, VW, SxLayout, _finite, _layout_at, lp64_publish, lp_slice, lp_width
from optimize.words import (
    LI_LEN, LP_INFEASIBLE, LP_ITERATION_LIMIT, LP_NUMERICAL, LP_SOLVER_PRIMAL_SIMPLEX, LP_UNBOUNDED, SF_PRIMAL, SF_RULE,
    SF_TOL, SW_BATCH, SW_MAX_ITER, SW_MEQ, SW_MUB, SW_N, SW_SAEQ, SW_SAUB, SW_SBEQ, SW_SBUB, SW_SC, SW_SL, SW_SU,
)

# the kinds of a variable
comptime SX_LOWER = 0
comptime SX_UPPER = 1
comptime SX_FREE = 2

# this body's own state words, in the places the dual simplex body leaves free: Int32 (D.ist + this) ...
comptime PS_CURSOR = 18   # the row from which the next basic artificial is looked for
# ... and float64 (D.sc + these)
comptime PC_SUM = 14      # phase 1's sum of the artificials
comptime PC_LIMIT = 15    # S3's limit

# the rules of S1 and S2 (SF_RULE)
comptime PS_BLAND = 0
comptime PS_LARGEST = 1

# ---- THE STAGES (`ps_cell[S]`); (count) and what `arg` is
comptime PS_BEGIN = 0       # (1) S3's limit from the right-hand sides
comptime PS_PI_PART = 1     # (cr m) the prices' chunks (then DS_PI_FIN); arg: the phase
comptime PS_SCAN_PART = 2   # (cn) a chunk's column; arg: the phase, + PS_SCAN_LEAST S1', or 0: an artificial's row (PS_NEXT)
comptime PS_ENTER_FIN = 3   # (1) S1; arg: the rule
comptime PS_LEAVE_PART = 4  # (cr) S2, a chunk of rows; arg: the rule
comptime PS_LEAVE_FIN = 5   # (1); arg: the rule
comptime PS_PIVOT_REST = 6  # (m) every row's update and basic value
comptime PS_PIVOT_FIN = 7   # (1) the basis; arg 1: a pivot of a phase, counted
comptime PS_VERDICT = 8     # (1) S3
comptime PS_NEXT = 9        # (1) the next row whose artificial is basic; arg 1: from the first row
comptime PS_OUT_FIN = 10    # (1) the column it leaves for, or none

#: PS_SCAN_PART's argument: this and the phase, the least reduced cost of the chunk (S1'), its value in the reduced
#: costs' word of the chunk (the dual simplex body's, free here; a chunk is never more than there are columns)
comptime PS_SCAN_LEAST = 4

#: OWED A/B (lane w1441; w1356 16): -D MOJOLEARN_OPTIMIZE_FAST_PRIMAL_SCAN_ROWS, default off, a problem in one thread of the CPU
#: library alone. By the largest coefficient every column is priced, so the scan reads the rows' block a row at a time, as
#: the large problem's two stages do, where the default walks down each column of it: the same column and the same words.
#: Nothing was run
comptime PS_SCAN_ROWS = is_defined["MOJOLEARN_OPTIMIZE_FAST_PRIMAL_SCAN_ROWS"]() and MEMBER_ROUTE_COLUMN_HOST


@always_inline
def opt_simplex_scratch(n: Int, mub: Int, meq: Int) -> Int:
    """UInt64 words of one problem for the largest standard form. The partial sums are counted by `lp_width`, which
    never falls as the sizes grow (the count of a sum's chunks can: 65 terms take fewer chunks than 64)."""
    var r = mub + meq + n
    var c = 3 * n + mub
    var wr = lp_width(r)
    var wc = lp_width(c)
    return (opt_dual_simplex_scratch(c, 0, r) - _ds_part_words(c, r) + max(max(c, r) * wr, r * wc)
            + 2 * max(lp_width(c + r), wr))


@always_inline
def opt_simplex_iscratch(n: Int, mub: Int, meq: Int) -> Int:
    """Int32 words of one problem: the shape's (4 n + 2), then the dual simplex body's for the largest standard form."""
    return 4 * n + 2 + opt_dual_simplex_iscratch(3 * n + mub, 0, mub + meq + n)


@fieldwise_init
struct PsShape(ImplicitlyCopyable, Movable):
    """The caller's sizes and the standard form's: `nb` bound rows, `ncol` columns of the variables themselves."""
    var n: Int
    var mub: Int
    var meq: Int
    var nb: Int
    var ncol: Int

    @always_inline
    def rows(self) -> Int:
        return self.mub + self.nb + self.meq

    @always_inline
    def cols(self) -> Int:
        return self.ncol + self.mub + self.nb


@always_inline
def ps_shape(n: Int, mub: Int, meq: Int, wi: VI) -> PsShape:
    """The shape `ps_shape_cell` counted."""
    return PsShape(n, mub, meq, Int(wi[4 * n]), Int(wi[4 * n + 1]))


@always_inline
def ps_sx(H: PsShape) -> SxLayout:
    return _layout_at(0, H.rows(), H.cols())


@always_inline
def ps_ds(H: PsShape, L: SxLayout) -> DsLayout:
    """The dual simplex body's layout over the standard form: no inequality row of its own (the slacks are columns)."""
    return ds_layout(L, 4 * H.n + 2, H.cols(), 0, H.rows())


@always_inline
def ps_shape_cell(n: Int, lbb: VW, ubb: VW, wi: VI):
    """One thread, n steps, once a problem: each variable's kind, its first column and its bound row (a running count:
    each reads the last), each bound row's variable, and the two counts."""
    var ncol = 0
    var nb = 0
    for j in range(n):  # native data loop (over the variables, a running count)
        var lf = _finite(lbb[j])
        var uf = _finite(ubb[j])
        wi[n + j] = Int32(ncol)
        wi[2 * n + j] = Int32(-1)
        var kind = SX_FREE
        if lf:
            kind = SX_LOWER
            if uf:
                wi[2 * n + j] = Int32(nb)
                wi[3 * n + nb] = Int32(j)
                nb += 1
        elif uf:
            kind = SX_UPPER
        wi[j] = Int32(kind)
        ncol += 2 if kind == SX_FREE else 1
    wi[4 * n] = Int32(nb)
    wi[4 * n + 1] = Int32(ncol)


@always_inline
def ps_clear_cell(L: SxLayout, D: DsLayout, ws: VW, wi: VI, t: Int):
    """Column t of the n + m: cost 0, value 0; the artificial of row r basic in it."""
    if t < D.n:
        ws[L.cost + t] = D64_ZERO
        wi[D.ipos + t] = Int32(-1)
    else:
        wi[D.ipos + t] = Int32(t - D.n)
        wi[D.ib + t - D.n] = Int32(t)
    ws[D.xv + t] = D64_ZERO


@always_inline
def ps_cost_cell(L: SxLayout, ws: VW, wi: VI, n: Int, j: Int, cb: VW):
    """Variable j's cost on its column or its two, after every column's `ps_clear_cell`."""
    var cj = cb[j]
    var at = L.cost + Int(wi[n + j])
    var kind = Int(wi[j])
    ws[at] = dneg(cj) if kind == SX_UPPER else cj
    if kind == SX_FREE:
        ws[at + 1] = dneg(cj)


@always_inline
def ps_row_cell(H: PsShape, L: SxLayout, D: DsLayout, ws: VW, wi: VI, r: Int, aubb: VW, bubb: VW, aeqb: VW, beqb: VW,
                lbb: VW, ubb: VW):
    """Row r of the standard form (inequality rows, bound rows, equality rows), its right-hand side made nonnegative,
    its sign (in the weights' word of the row: this method has no weights), row r of B^-1 = I and x_B,r."""
    var n = H.n
    var cols = D.n
    var row = L.s + r * cols
    for j in range(cols):  # native data loop (over row r)
        ws[row + j] = D64_ZERO
    for k in range(D.m):  # native data loop (over row r of B^-1)
        ws[L.binv + r * D.m + k] = D64_ZERO
    ws[L.binv + r * D.m + r] = D64_ONE
    var b = D64_ZERO
    if r >= H.mub and r < H.mub + H.nb:
        var j = Int(wi[3 * n + r - H.mub])
        ws[row + Int(wi[n + j])] = D64_ONE
        b = dsub(ubb[j], lbb[j])
    else:
        var i = r - H.mub - H.nb
        var src = aeqb.words_from(i * n)  # no conditional expression between two pointers (nf-integrate-1 trap 1)
        if r < H.mub:
            src = aubb.words_from(r * n)
            b = bubb[r]
        else:
            b = beqb[i]
        for j in range(n):  # native data loop (over the caller's row, ascending)
            var a = src[j]
            var at = row + Int(wi[n + j])
            var kind = Int(wi[j])
            if kind == SX_LOWER:
                ws[at] = a
                b = dsub(b, dmul(a, lbb[j]))
            elif kind == SX_UPPER:
                ws[at] = dneg(a)
                b = dsub(b, dmul(a, ubb[j]))
            else:
                ws[at] = a
                ws[at + 1] = dneg(a)
    if r < H.mub + H.nb:
        ws[row + H.ncol + r] = D64_ONE  # the slack
    var sign = D64_ONE
    if dlt(b, D64_ZERO):
        sign = dneg(D64_ONE)
        b = dneg(b)
        for j in range(cols):  # native data loop (over row r)
            ws[row + j] = dneg(ws[row + j])
    ws[D.dse + r] = sign
    ws[L.rhs + r] = b
    ws[L.xb + r] = b


@always_inline
def ps_count[S: Int](D: DsLayout) -> Int:
    """The cells of stage S."""
    comptime if S == PS_PI_PART:
        return D.m * D.cr
    elif S == PS_SCAN_PART:
        return D.cn
    elif S == PS_LEAVE_PART:
        return D.cr
    elif S == PS_PIVOT_REST:
        return D.m
    else:
        return 1


@always_inline
def ps_span[S: Int](D: DsLayout) -> Int:
    """About the words one cell of stage S reads."""
    comptime if S == PS_PI_PART or S == PS_LEAVE_PART:
        return D.wr
    elif S == PS_SCAN_PART:
        return D.wn * D.cr
    else:
        return max(D.m, D.cn)


@always_inline
def ps_leaves(D: DsLayout, wi: VI, p: Int, best: D64, r: Int, ratio: D64) -> Bool:
    """S2: whether row r, of ratio `ratio`, leaves before row p, of ratio `best` (p < 0: none yet)."""
    if p < 0:
        return True
    return dlt(ratio, best) or (deq(ratio, best) and wi[D.ib + r] < wi[D.ib + p])


@always_inline
def _ps_before(D: DsLayout, wi: VI, rule: Int, p: Int, best: D64, r: Int, ratio: D64) -> Bool:
    """S2 or, by the largest coefficient, S2': the rows are met in ascending order, so an equal ratio stays behind."""
    if rule == PS_BLAND:
        return ps_leaves(D, wi, p, best, r, ratio)
    return p < 0 or dlt(ratio, best)


@always_inline
def _ps_reduced(L: SxLayout, ws: VW, j: Int, phase: Int, against: D64) -> D64:
    """d_j of the phase, `against` pi' S_j."""
    return dsub(ws[L.cost + j] if phase == 2 else D64_ZERO, against)


@always_inline
def _ps_wanted(L: SxLayout, D: DsLayout, ws: VW, j: Int, arg: Int, against: D64) -> Bool:
    """Whether nonbasic column j is what the scan looks for, `against` the row vector of the scan against it. A phase
    (`arg`): S1's reduced cost is below -tol. 0: its entry of the artificial's row is above tol in size."""
    var tol = ws[D.sc + DC_TOL]
    if arg == 0:
        return dgt(dabs(against), tol)
    var cost = ws[L.cost + j] if arg == 2 else D64_ZERO
    return dlt(dsub(cost, against), dneg(tol))


@always_inline
def _ps_basic_cost(L: SxLayout, D: DsLayout, ws: VW, wi: VI, r: Int, phase: Int) -> D64:
    """The phase's cost of basic row r's column: phase 1 an artificial's 1, phase 2 the program's own."""
    var jb = Int(wi[D.ib + r])
    if jb >= D.n:
        return D64_ONE if phase == 1 else D64_ZERO
    return ws[L.cost + jb] if phase == 2 else D64_ZERO


@always_inline
def ps_cell[S: Int](L: SxLayout, D: DsLayout, ws: VW, wi: VI, arg: Int, t: Int):
    """Cell t of stage S (module note; the stages' list says what `arg` is)."""
    var n = D.n
    var m = D.m
    comptime if S == PS_BEGIN:
        var total = D64_ZERO
        for r in range(m):  # native data loop (over the rows, ascending, once a problem)
            total = dadd(total, ws[L.rhs + r])
        ws[D.sc + PC_LIMIT] = dmul(ws[D.sc + DC_TOLP], dmax(D64_ONE, total))
        ws[D.sc + PC_SUM] = D64_ZERO
    elif S == PS_PI_PART:
        var c = t // m  # (chunk c of price u at c m + u, as DS_PI_PART's)
        var u = t - c * m
        var acc = D64_ZERO
        for r in range(c * D.wr, min(m, (c + 1) * D.wr)):  # native data loop (over one chunk of the basis rows)
            var cost = _ps_basic_cost(L, D, ws, wi, r, arg)
            if not deq(cost, D64_ZERO):  # (a zero adds only zeros to a fold that began at +0)
                acc = dadd(acc, dmul(cost, ws[L.binv + r * m + u]))
        ws[D.part + t] = acc
    elif S == PS_SCAN_PART:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var first = -1
        if arg >= PS_SCAN_LEAST:
            var least = dneg(ws[D.sc + DC_TOL])
            for j in range(t * D.wn, min(n, (t + 1) * D.wn)):  # native data loop (over one chunk of the columns, in order)
                if Int(wi[D.ipos + j]) >= 0:
                    continue
                var dj = _ps_reduced(L, ws, j, arg - PS_SCAN_LEAST, _ds_fold(ws, D.part + j, D.cr, n))
                if dlt(dj, least):
                    first = j
                    least = dj
            ws[D.d + t] = least
            wi[D.ipart + t] = Int32(first)
            return
        for j in range(t * D.wn, min(n, (t + 1) * D.wn)):  # native data loop (over one chunk of the columns, in order)
            if Int(wi[D.ipos + j]) >= 0:
                continue
            if _ps_wanted(L, D, ws, j, arg, _ds_fold(ws, D.part + j, D.cr, n)):
                first = j
                break
        wi[D.ipart + t] = Int32(first)
    elif S == PS_ENTER_FIN or S == PS_OUT_FIN:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var q = -1
        for c in range(D.cn):  # native data loop (over the chunks, ascending: the smallest index)
            if q < 0 and wi[D.ipart + c] >= Int32(0):
                q = Int(wi[D.ipart + c])
        comptime if S == PS_ENTER_FIN:
            if arg == PS_LARGEST and q >= 0:
                var least = dneg(ws[D.sc + DC_TOL])  # (above every candidate's reduced cost)
                for c in range(D.cn):  # native data loop (over the chunks, ascending: the least, the smallest index)
                    if wi[D.ipart + c] >= Int32(0) and dlt(ws[D.d + c], least):
                        q = Int(wi[D.ipart + c])
                        least = ws[D.d + c]
            if q < 0:
                _dput(D, wi, DS_RUN, 0)  # optimal: DS_STATUS is 0 since the run began
                return
            if _dst(D, wi, DS_NIT) >= _dst(D, wi, DS_MAXITER):
                _dput(D, wi, DS_RUN, 0)
                _dput(D, wi, DS_STATUS, LP_ITERATION_LIMIT)
                return
        else:
            if q < 0:
                _dput(D, wi, DS_RUN, 0)  # a redundant row: it keeps its artificial
                return
        _dput(D, wi, DS_Q, q)
        ws[D.sc + DC_TARGET] = D64_ZERO  # every leaving column goes to 0, every entering one comes from it
        ws[D.sc + DC_XQ] = D64_ZERO
    elif S == PS_LEAVE_PART:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var tol = ws[D.sc + DC_TOL]
        var p = -1
        var best = D64_ZERO
        for r in range(t * D.wr, min(m, (t + 1) * D.wr)):  # native data loop (over one chunk of the rows)
            var a = ws[L.col + r]
            if not dgt(a, tol):
                continue
            var ratio = ddiv(ws[L.xb + r], a)
            if _ps_before(D, wi, arg, p, best, r, ratio):
                p = r
                best = ratio
        ws[D.part + t] = best
        wi[D.ipart + t] = Int32(p)
    elif S == PS_LEAVE_FIN:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var p = -1
        var best = D64_ZERO
        for c in range(D.cr):  # native data loop (over the chunks, ascending)
            var r = Int(wi[D.ipart + c])
            if r >= 0 and _ps_before(D, wi, arg, p, best, r, ws[D.part + c]):
                p = r
                best = ws[D.part + c]
        if p < 0:
            _dput(D, wi, DS_RUN, 0)
            _dput(D, wi, DS_STATUS, LP_UNBOUNDED)
            return
        _dput(D, wi, DS_P, p)
    elif S == PS_PIVOT_REST:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var step = ws[D.sc + DC_XBP]
        if t == _dst(D, wi, DS_P):
            ws[L.xb + t] = dadd(ws[D.sc + DC_XQ], step)
        else:
            _ = ds_row_operation(L, D, ws, t, step)
    elif S == PS_PIVOT_FIN:
        if _dst(D, wi, DS_RUN) == 0:
            return
        var p = _dst(D, wi, DS_P)
        var q = _dst(D, wi, DS_Q)
        wi[D.ipos + Int(wi[D.ib + p])] = Int32(-1)  # (its value stands at 0)
        wi[D.ib + p] = Int32(q)
        wi[D.ipos + q] = Int32(p)
        if arg != 0:
            ds_count_pivot(D, wi)
    elif S == PS_VERDICT:
        var ended = _dst(D, wi, DS_STATUS)
        var total = D64_ZERO
        for r in range(m):  # native data loop (over the basis, ascending, once a problem)
            if Int(wi[D.ib + r]) >= n:
                total = dadd(total, ws[L.xb + r])
        ws[D.sc + PC_SUM] = total
        if ended == 0 and dgt(total, ws[D.sc + PC_LIMIT]):
            _dput(D, wi, DS_STATUS, LP_INFEASIBLE)
        elif ended == LP_UNBOUNDED:
            # (the artificials' sum is never below 0: a phase 1 without an end is rounding, not an answer)
            _dput(D, wi, DS_STATUS, LP_NUMERICAL)
    else:
        # PS_NEXT
        var r = 0 if arg != 0 else _dst(D, wi, PS_CURSOR)
        while r < m and Int(wi[D.ib + r]) < n:  # native data loop (over the rows, to the next artificial)
            r += 1
        var found = r < m
        _dput(D, wi, DS_MARK, 1 if found else 0)
        _dput(D, wi, DS_RUN, 1 if found else 0)
        if found:
            _dput(D, wi, DS_P, r)
            _dput(D, wi, PS_CURSOR, r + 1)
        else:
            _dput(D, wi, PS_CURSOR, m)


@always_inline
def _ps_price_block(L: SxLayout, D: DsLayout, ws: VW, wi: VI, phase: Int, c: Int, lo: Int, hi: Int):
    """Prices lo to hi of PS_PI_PART's chunk c, for a thread that owns them all: the words its cells write, formed a row
    of B^-1 at a time (optimize/dual_simplex_body.mojo `ds_block`)."""
    var dst = D.part + c * D.m
    for u in range(lo, hi):  # native data loop (over the prices)
        ws[dst + u] = D64_ZERO
    for r in range(c * D.wr, min(D.m, (c + 1) * D.wr)):  # native data loop (over one chunk of the basis rows)
        var cost = _ps_basic_cost(L, D, ws, wi, r, phase)
        if not deq(cost, D64_ZERO):  # (a zero adds only zeros to a fold that began at +0)
            ds_add_row(ws, dst, L.binv + r * D.m, cost, lo, hi)


@always_inline
def ps_go[S: Int, PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI, arg: Int):
    """Stage S: its cells one after another, or (`PAR`: on the host, one large problem) across the host's workers. The
    prices run by blocks, a row of B^-1 at a time (`_ps_price_block`: the cells' words)."""
    var count = ps_count[S](D)
    comptime if PAR:
        from core.host_parallel import host_parallelize

        comptime if S == PS_PI_PART:
            var across = (D.m + DS_BLOCK - 1) // DS_BLOCK

            def block(t: Int) {imm L, imm D, imm ws, imm wi, imm arg, imm across}:
                var c = t // across
                var lo = (t - c * across) * DS_BLOCK
                _ps_price_block(L, D, ws, wi, arg, c, lo, min(D.m, lo + DS_BLOCK))

            host_parallelize(block, D.cr * across, count * ps_span[S](D))
        else:
            def unit(t: Int) {imm L, imm D, imm ws, imm wi, imm arg}:
                ps_cell[S](L, D, ws, wi, arg, t)

            host_parallelize(unit, count, count * ps_span[S](D))
    elif S == PS_PI_PART:
        for c in range(D.cr):  # native data loop (over the chunks of the basis rows)
            _ps_price_block(L, D, ws, wi, arg, c, 0, D.m)
    else:
        for t in range(count):  # native data loop (over the cells of one stage)
            ps_cell[S](L, D, ws, wi, arg, t)


@always_inline
def _ps_against(L: SxLayout, D: DsLayout, ws: VW, at: Int, j: Int) -> D64:
    """The row vector at ws[at ..] against column j: DS_D_PART's cells of the column and their fold, in one thread."""
    var acc = D64_ZERO
    for c in range(D.cr):  # native data loop (over the chunks, ascending)
        var part = D64_ZERO
        for k in range(c * D.wr, min(D.m, (c + 1) * D.wr)):  # native data loop (over one chunk of the rows, ascending)
            var v = ws[at + k]
            if not deq(v, D64_ZERO):
                part = dadd(part, dmul(v, ws[L.s + k * D.n + j]))
        acc = dadd(acc, part)
    return acc


@always_inline
def _ps_scan[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI, arg: Int):
    """The first wanted column (`_ps_wanted`), or the one of the least reduced cost, into the chunks' words, which the next
    stage reads. In one thread the columns are walked in order and the one found stands as chunk 0's: the same column
    (the first wanted one ends the walk: less work)."""
    comptime if PAR:
        if arg == 0:
            ds_go[DS_ROW_PART, True](L, D, ws, wi, 0)
        else:
            ds_go[DS_D_PART, True](L, D, ws, wi, DG_ALWAYS)
        ps_go[PS_SCAN_PART, True](L, D, ws, wi, arg)
    else:
        if _dst(D, wi, DS_RUN) == 0:
            return
        comptime if PS_SCAN_ROWS:
            if arg >= PS_SCAN_LEAST:
                ds_go[DS_D_PART, False](L, D, ws, wi, DG_ALWAYS)
                ps_go[PS_SCAN_PART, False](L, D, ws, wi, arg)
                return
        var at = L.pi if arg != 0 else L.binv + _dst(D, wi, DS_P) * D.m
        var first = -1
        if arg >= PS_SCAN_LEAST:
            var least = dneg(ws[D.sc + DC_TOL])
            for j in range(D.n):  # native data loop (over the columns, in index order: the least, the first of equals)
                if Int(wi[D.ipos + j]) >= 0:
                    continue
                var dj = _ps_reduced(L, ws, j, arg - PS_SCAN_LEAST, _ps_against(L, D, ws, at, j))
                if dlt(dj, least):
                    first = j
                    least = dj
            ws[D.d] = least
        else:
            for j in range(D.n):  # native data loop (over the columns, in index order: Bland)
                if Int(wi[D.ipos + j]) < 0 and _ps_wanted(L, D, ws, j, arg, _ps_against(L, D, ws, at, j)):
                    first = j
                    break
        wi[D.ipart] = Int32(first)
        for c in range(1, D.cn):  # native data loop (over the other chunks)
            wi[D.ipart + c] = Int32(-1)


@always_inline
def _ps_prices[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI, phase: Int):
    """pi = c_B' B^-1 of the phase's costs, the blocked fold over the basis rows."""
    ps_go[PS_PI_PART, PAR](L, D, ws, wi, phase)
    ds_go[DS_PI_FIN, PAR](L, D, ws, wi, DG_ALWAYS)


@always_inline
def _ps_run[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI, phase: Int, rule: Int):
    """One phase's pivots by `rule` (PS_BLAND, PS_LARGEST) until none is wanted (0), a column has no end (LP_UNBOUNDED) or
    the iteration limit (LP_ITERATION_LIMIT), in DS_STATUS. optimize/lp_drive.mojo `drive_ps_run` queues these stages in
    this order."""
    ds_go[DS_RUN_BEGIN, PAR](L, D, ws, wi, 0)
    var scan = phase + rule * PS_SCAN_LEAST
    while True:  # native data loop (over the pivots, at most maxiter in all)
        _ps_prices[PAR](L, D, ws, wi, phase)
        _ps_scan[PAR](L, D, ws, wi, scan)
        ps_go[PS_ENTER_FIN, PAR](L, D, ws, wi, rule)
        if _dst(D, wi, DS_RUN) == 0:
            break
        ds_go[DS_COL_PART, PAR](L, D, ws, wi, 0)
        ds_go[DS_COL_FIN, PAR](L, D, ws, wi, 0)
        ps_go[PS_LEAVE_PART, PAR](L, D, ws, wi, rule)
        ps_go[PS_LEAVE_FIN, PAR](L, D, ws, wi, rule)
        if _dst(D, wi, DS_RUN) == 0:
            break
        ds_go[DS_PIVOT_ROW, PAR](L, D, ws, wi, 0)
        ps_go[PS_PIVOT_REST, PAR](L, D, ws, wi, 0)
        ps_go[PS_PIVOT_FIN, PAR](L, D, ws, wi, 1)
        # S5
        if _dst(D, wi, DS_REFAC) == 2:
            ds_go[DS_RES_PART, PAR](L, D, ws, wi, 0)
            ds_go[DS_RES_FIN, PAR](L, D, ws, wi, 0)
            ds_go[DS_RES_MAX, PAR](L, D, ws, wi, 0)
        if _dst(D, wi, DS_REFAC) == 1:
            ds_factor[PAR](L, D, ws, wi)
            ds_go[DS_REFAC_END, PAR](L, D, ws, wi, 0)


@always_inline
def _ps_artificials_out[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI):
    """Between the phases: each row whose artificial is still basic, ascending, pivots it out (module note)."""
    ps_go[PS_NEXT, PAR](L, D, ws, wi, 1)
    while _dst(D, wi, DS_MARK) != 0:  # native data loop (over the rows with a basic artificial)
        _ps_scan[PAR](L, D, ws, wi, 0)
        ps_go[PS_OUT_FIN, PAR](L, D, ws, wi, 0)
        if _dst(D, wi, DS_RUN) != 0:
            ds_go[DS_COL_PART, PAR](L, D, ws, wi, 0)
            ds_go[DS_COL_FIN, PAR](L, D, ws, wi, 0)
            ds_go[DS_PIVOT_ROW, PAR](L, D, ws, wi, 0)
            ps_go[PS_PIVOT_REST, PAR](L, D, ws, wi, 0)
            ps_go[PS_PIVOT_FIN, PAR](L, D, ws, wi, 0)
        ps_go[PS_NEXT, PAR](L, D, ws, wi, 0)


@always_inline
def ps_solve[PAR: Bool](L: SxLayout, D: DsLayout, ws: VW, wi: VI, maxiter: Int, rule: Int) -> Int:
    """The two phases on the loaded standard form; how the solve ended (0: L.pi then holds the prices of the optimal
    basis). optimize/lp_drive.mojo `drive_ps_solve` queues these stages in this order."""
    ds_go[DS_CLEAR, PAR](L, D, ws, wi, maxiter)
    ps_go[PS_BEGIN, PAR](L, D, ws, wi, 0)
    var phase = 1
    while phase <= 2:  # small-loop(the two phases; one loop holds the one run)
        _ps_run[PAR](L, D, ws, wi, phase, rule)
        if phase == 1:
            ps_go[PS_VERDICT, PAR](L, D, ws, wi, 0)
            if _dst(D, wi, DS_STATUS) != 0:
                break
            _ps_artificials_out[PAR](L, D, ws, wi)
        phase += 1
    var status = _dst(D, wi, DS_STATUS)
    if status == 0:
        _ps_prices[PAR](L, D, ws, wi, 2)
    return status


@always_inline
def _ps_value(L: SxLayout, D: DsLayout, ws: VW, wi: VI, j: Int) -> D64:
    """Column j of the standard form: its basic value, or 0."""
    var r = Int(wi[D.ipos + j])
    return ws[L.xb + r] if r >= 0 else D64_ZERO


@always_inline
def ps_x_cell(H: PsShape, L: SxLayout, D: DsLayout, ws: VW, wi: VI, j: Int, lbb: VW, ubb: VW) -> D64:
    """x_j after the solve."""
    var f = Int(wi[H.n + j])
    var kind = Int(wi[j])
    var v = _ps_value(L, D, ws, wi, f)
    if kind == SX_LOWER:
        return dcanon(dadd(lbb[j], v))
    if kind == SX_UPPER:
        return dcanon(dsub(ubb[j], v))
    return dcanon(dsub(v, _ps_value(L, D, ws, wi, f + 1)))


@always_inline
def ps_dual_cell(H: PsShape, L: SxLayout, D: DsLayout, ws: VW, status: Int, i: Int) -> D64:
    """Constraint row i's marginal: d fun / d b_i = sign_i pi_i (NaN unless solved)."""
    if status != 0:
        return D64_NAN
    var row = i if i < H.mub else i + H.nb
    return dcanon(dmul(ws[D.dse + row], ws[L.pi + row]))


@always_inline
def opt_simplex_one[PAR: Bool](bidx: Int, c_in: VW, aub: VW, bub: VW, aeq: VW, beq: VW, lb: VW, ub: VW, xo: VW, dual: VW,
                               info: VW, pw: VI, pf: VW, ws: VW, wi: VI):
    """Problem `bidx` of the batch (the plan words `pw`: sizes, maxiter and the input strides in elements; `pf` the two
    tolerance words and the pivot rule, SF_*); writes x_out[bidx], dual_out[bidx] (marginals d fun / d b, scipy's sign, then the
    residuals and the bounds' blocks) and info[bidx]. `ws` / `wi` are this problem's own workspace slices. `PAR`: the
    stages across the host's workers (one large problem on the host)."""
    var n = Int(pw[SW_N])
    var mub = Int(pw[SW_MUB])
    var meq = Int(pw[SW_MEQ])
    var m = mub + meq
    var cb = lp_slice(c_in, pw, bidx, SW_SC)
    var aubb = lp_slice(aub, pw, bidx, SW_SAUB)
    var bubb = lp_slice(bub, pw, bidx, SW_SBUB)
    var aeqb = lp_slice(aeq, pw, bidx, SW_SAEQ)
    var beqb = lp_slice(beq, pw, bidx, SW_SBEQ)
    var lbb = lp_slice(lb, pw, bidx, SW_SL)
    var ubb = lp_slice(ub, pw, bidx, SW_SU)
    var xob = xo.words_from(bidx * n)
    var db = dual.words_from(bidx * 2 * m)
    var ib = info.words_from(bidx * LI_LEN)
    ps_shape_cell(n, lbb, ubb, wi)
    var H = ps_shape(n, mub, meq, wi)
    var L = ps_sx(H)
    var D = ps_ds(H, L)
    for t in range(D.cols):  # native data loop (over the standard form's columns and the artificials)
        ps_clear_cell(L, D, ws, wi, t)
    for j in range(n):  # native data loop (over the variables)
        ps_cost_cell(L, ws, wi, n, j, cb)
    for r in range(D.m):  # native data loop (over the standard form's rows)
        ps_row_cell(H, L, D, ws, wi, r, aubb, bubb, aeqb, beqb, lbb, ubb)
    ds_tolerances(D, ws, pf[SF_TOL], pf[SF_PRIMAL])
    var rule = PS_BLAND if deq(pf[SF_RULE], D64_ZERO) else PS_LARGEST
    var status = ps_solve[PAR](L, D, ws, wi, Int(pw[SW_MAX_ITER]), rule)
    for j in range(n):  # native data loop (over the variables)
        xob[j] = ps_x_cell(H, L, D, ws, wi, j, lbb, ubb)
    for i in range(m):  # native data loop (over the constraint rows)
        db[i] = ps_dual_cell(H, L, D, ws, status, i)
    lp64_publish(status, _dst(D, wi, DS_NIT), ws[D.sc + PC_SUM], D64_ZERO, D64_ZERO, LP_SOLVER_PRIMAL_SIMPLEX,
                 n, mub, meq, cb, aubb, bubb, aeqb, beqb, lbb, ubb, xob, db,
                 dual.words_from(Int(pw[SW_BATCH]) * 2 * m).words_from(bidx * 4 * n), ib)


@always_inline
def opt_simplex_problem(bidx: Int, c_in: VW, aub: VW, bub: VW, aeq: VW, beq: VW, lb: VW, ub: VW, xo: VW, dual: VW,
                        info: VW, pw: VI, pf: VW, ws: VW, wi: VI):
    """`opt_simplex_one`, every stage in the calling thread: what a device thread and a host task of a batch run."""
    opt_simplex_one[False](bidx, c_in, aub, bub, aeq, beq, lb, ub, xo, dual, info, pw, pf, ws, wi)
