# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE LARGE LINEAR PROGRAM ON MANY DEVICE THREADS (lane w996, 2026-12-28; docs/plans/OPEN_WORK_0.9.2.md E3): the
driver of linprog's simplex methods, interior-point method and integer programs for a problem above THE COST RULE
(optimize/words.mojo `opt_lp_spread`). Below it optimize/lp_spread.mojo's kernels hold a problem whole in one device
thread; here every STAGE of the method's body (optimize/primal_simplex_body.mojo, dual_simplex_body.mojo,
ipm_body.mojo, milp_body.mojo) is one launch with a thread a cell, so one problem uses the whole device. The cells are the bodies' own, queued in
the order the bodies run them (each function below names the body function it mirrors), so the words are the ones
the one-thread kernels and the host column write: the same statements in the same fold order.

NO STEP ON THE HOST. The host queues launches and reads STOP WORDS: a few Int32 words of the problem's state (whether
a run ended and how, whether the basis is to be factored again, whether a test over the columns failed). Every
value of the solve stays on the device; every decision of the method is made by a cell.

NO LAUNCH WITHOUT A BOUND. A cell's loops are over a chunk of a fold, a row or a column: at most `ds_span` /
`ip_span` words, a bound from the problem's sizes. A stage whose cells together read more than OPT_WS_WORDS words
(the family's limit on the words one launch holds, the same number) is cut into consecutive launches over ranges of
its cells: the range decides which launch runs a cell, never what it computes. A rule of sizes; a long launch is
what macOS cuts on a shared GPU.

HOW FAR AHEAD THE HOST QUEUES. A cell does nothing once its run has ended, so the host queues LP_POLL pivots
between two reads of the state (x_linear/quantile_grid.mojo queues as many iterations between reads of its stop
word), and never past the next pivot at which the body tests or factors the basis (D5), which it knows from the
pivots it queued. A dual pivot whose bounds hold a boxed column is the exception: its search for the step (D2) takes 1
evaluation or up to 65, two launches each, so the host reads the state after the first (one wait for the up to 128
launches it saves) and then every LP_POLL. An interior-point iteration is thousands of launches: its state is read
every iteration.

WAS EVERY LAUNCH RUN. macOS can cut the work of a shared GPU without a word (x_linear/witness.mojo): the launches
behind the cut are dropped and the wait returns. The family's other launches are waited for and read, no more
(optimize/device.mojo, search_run.mojo); a chain of thousands of launches is where a cut is likeliest, and the bodies
count: while a run goes on, the state's count of pivots, iterations or nodes, which the last cell of each writes, is the
number the host queued. The host compares the two at every read (one compare, no launch, no word more) and raises
where they differ (`_lost`). A solve is a chain, so it is not run again from its middle: the call says so.

A LEAF. This file imports the four bodies, the family's words and the floor, and nothing else of the optimize
family, so another family runs the driver on its own context and buffers (QuantileRegressor's linear program,
x_linear/quantile_lp_device.mojo); the family's own operation, with its uploads and downloads, is
optimize/lp_spread.mojo.

UNSAFE MEMORY OPERATIONS: the kernels' arguments only (each device buffer's pointer, taken at its launch)."""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.d64_words import D64_NAN, D64_ZERO, dcanon, dfrom_int
from optimize.dual_simplex_body import (
    DG_ALWAYS, DG_FLIP, DG_REFAC, DS_BF, DS_BF_FIN, DS_BF_PART, DS_BOUNDS, DS_BOXED, DS_BV_FIN, DS_BV_PART, DS_CLEAR,
    DS_COL_FIN, DS_COL_PART, DS_D_FIN, DS_D_PART, DS_D_UPDATE, DS_DSE, DS_ENTER_FIN, DS_ENTER_PART, DS_FEAS,
    DS_FLIP_FIN, DS_FLIP_PART, DS_FLIP_SET, DS_FLIP_XB, DS_INIT, DS_INV_BACK, DS_INV_FWD, DS_INV_INIT, DS_LEAVE_FIN,
    DS_LEAVE_PART, DS_LU_ELIM, DS_LU_LOAD, DS_LU_PIV_FIN, DS_LU_PIV_PART, DS_LU_SWAP, DS_MARK, DS_NIT, DS_PI_FIN,
    DS_PI_PART, DS_PIVOT_FIN, DS_PIVOT_REST, DS_PIVOT_ROW, DS_PLACE, DS_RATIO_FIN, DS_RATIO_PART, DS_REFAC,
    DS_REFAC_END, DS_RES_FIN, DS_RES_MAX, DS_RES_PART, DS_ROW_FIN, DS_ROW_PART, DS_RUN, DS_RUN_BEGIN, DS_ST_LEN,
    DS_STATUS, DS_SUIT, DS_XB_FIN, DS_XB_PART, DS_ZERO_COST, DsLayout, _dst, ds_cell, ds_count, ds_layout,
    ds_load_column, ds_load_row, ds_point_cell, ds_span, ds_tolerances, opt_dual_simplex_iscratch,
    opt_dual_simplex_scratch,
)
from optimize.ipm_body import (
    IC_DRES, IC_GAPN, IC_PRES, IC_TOLD, IC_TOLP, II_LEN, II_NIT, II_RUN, II_STATUS, IP_ATY, IP_AX, IP_BACK_PIV,
    IP_BACK_UPD, IP_BEGIN, IP_CH_COL, IP_CH_PIVOT, IP_CH_TRAIL, IP_CORR, IP_CROSS_ROW, IP_DEN_Q, IP_DEN_T, IP_DIAG,
    IP_DIR_FIN, IP_DIR_H, IP_DIR_TAU, IP_DIR_X, IP_FACE, IP_FWD_PIV, IP_FWD_UPD, IP_M, IP_OWN, IP_RED, IP_RES_COL,
    IP_RES_ROW, IP_ROW_TERM, IP_SETUP_RED, IP_STEP, IP_TEST, IP_THETA, IP_UPDATE, IP_XQ, IpLayout, _ipm_iwords,
    _ipm_layout, _ipm_words, _isc, _ist, ip_cell, ip_count, ip_cross_layout, ip_load_column, ip_load_row, ip_span,
    ip_tolerances, ip_x_cell, ip_y_cell, opt_ipm_iscratch, opt_ipm_scratch,
)
from optimize.milp_body import (
    MI_NIT, MI_NODES, MI_ST_LEN, MI_STATUS, MiLayout, mi_begin_cell, mi_figures, mi_layout, mi_load_column,
    mi_node_cell, mi_open_cell, mi_root_cell, mi_x_cell, opt_milp_iscratch, opt_milp_scratch,
)
from optimize.primal_simplex_body import (
    PC_SUM, PS_BEGIN, PS_ENTER_FIN, PS_LEAVE_FIN, PS_LEAVE_PART, PS_NEXT, PS_OUT_FIN, PS_PI_PART, PS_PIVOT_FIN,
    PS_PIVOT_REST, PS_SCAN_PART, PS_VERDICT, PsShape, opt_simplex_iscratch, opt_simplex_scratch, ps_cell, ps_clear_cell,
    ps_cost_cell, ps_count, ps_ds, ps_dual_cell, ps_row_cell, ps_shape, ps_shape_cell, ps_span, ps_sx, ps_x_cell,
)
from optimize.simplex_body import PI, PW, SxLayout, _layout_at, lp64_info_cell, lp64_row_cell, lp64_var_cell
from optimize.words import (
    GF_INT_TOL, GF_REL_GAP, IF_DUAL, IF_GAP, IF_PRIMAL, LI_LEN, LI_RESTARTS, LP_INFEASIBLE, LP_NUMERICAL,
    LP_SOLVER_DUAL_SIMPLEX, LP_SOLVER_IPM, LP_SOLVER_MILP, LP_SOLVER_PRIMAL_SIMPLEX, LP_UNBOUNDED, OPT_OP_IPM,
    OPT_OP_MILP, OPT_OP_SIMPLEX, OPT_WS_WORDS, SF_PRIMAL, SF_TOL, SW_BATCH, SW_MEQ, SW_MUB, SW_N, SW_SAEQ, SW_SAUB,
    SW_SBEQ, SW_SBUB, SW_SC, SW_SL, SW_SU, WW_DEPTH, WW_NODES,
)

#: threads a block of a launch
comptime OPT_TPB = 64


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), OPT_TPB)


#: the pivots queued between two reads of the state (module note)
comptime LP_POLL = 16
#: which method's words a kernel of the caller's arrays reads and writes
comptime LK_DUAL = 0
comptime LK_IPM = 1
comptime LK_VERTEX = 2   # the interior-point method's crossover: the vertex and its prices
comptime LK_MILP = 3
comptime LK_PRIMAL = 4
# the parts of the primal simplex method's load, each after the last
comptime PL_SHAPE = 0    # (1) the standard form's sizes, read home once
comptime PL_CLEAR = 1    # (its columns and artificials, and 1) the first basis; the tolerances
comptime PL_FILL = 2     # (its rows, then the variables) a row of the standard form; a variable's cost
# the integer program's stages
comptime MS_ROOT = 0     # (n) B1
comptime MS_BEGIN = 1    # (1)
comptime MS_NODE = 2     # (1) arg: how the node's solve ended


# ---------------------------------------------------------------------------------------------------- kernels


def lp_ds_kernel[S: Int](ws: PW, wi: PI, n: Int32, mub: Int32, meq: Int32, base: Int64, ibase: Int64, arg: Int64,
                         first_in: Int64, count_in: Int64):
    """Cell first + t of the dual simplex body's stage S on thread t."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var m = Int(mub) + Int(meq)
    var L = _layout_at(Int(base), m, Int(n))
    var D = ds_layout(L, Int(ibase), Int(n), Int(mub), m)
    ds_cell[S](L, D, ws, wi, Int(arg), Int(first_in) + t)


def lp_ip_kernel[S: Int](ws: PW, wi: PI, n: Int32, mub: Int32, meq: Int32, arg: Int64, first_in: Int64,
                         count_in: Int64):
    """Cell first + t of the interior-point body's stage S on thread t."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var m = Int(mub) + Int(meq)
    var P = _ipm_layout(Int(n), m, Int(mub))
    var L = ip_cross_layout(Int(n), Int(mub), Int(meq))
    var D = ds_layout(L, _ipm_iwords(Int(n), Int(mub), Int(meq)), Int(n), Int(mub), m)
    ip_cell[S](P, L, D, ws, wi, Int(arg), Int(first_in) + t)


def lp_mi_kernel[S: Int](ws: PW, wi: PI, n: Int32, mub: Int32, meq: Int32, depth: Int32, arg: Int64, count_in: Int64):
    """Cell t of the integer program's stage S on thread t."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var m = Int(mub) + Int(meq)
    var L = _layout_at(0, m, Int(n))
    var D = ds_layout(L, 0, Int(n), Int(mub), m)
    var M = mi_layout(Int(n), Int(mub), Int(meq), Int(depth))
    comptime if S == MS_ROOT:
        mi_root_cell(D, M, ws, wi, t)
    elif S == MS_BEGIN:
        mi_begin_cell(M, wi)
    else:
        mi_node_cell(L, D, M, ws, wi, Int(arg))


def lp_ps_kernel[S: Int](ws: PW, wi: PI, n: Int32, mub: Int32, meq: Int32, arg: Int64, first_in: Int64,
                         count_in: Int64):
    """Cell first + t of the primal simplex body's stage S on thread t; `n`, `mub`, `meq` the caller's sizes, the
    standard form's read from the problem's own words."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var H = ps_shape(Int(n), Int(mub), Int(meq), wi)
    var L = ps_sx(H)
    ps_cell[S](L, ps_ds(H, L), ws, wi, Int(arg), Int(first_in) + t)


def lp_ps_load_kernel[PART: Int](c: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, pw: PI, pf: PW, ws: PW,
                                 wi: PI, bidx_in: Int64, count_in: Int64):
    """Problem bidx's arrays into the primal simplex method's standard form, the body's own cells (PL_*)."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var bidx = Int(bidx_in)
    var n = Int(pw[unsafe_offset=SW_N])
    var mub = Int(pw[unsafe_offset=SW_MUB])
    var meq = Int(pw[unsafe_offset=SW_MEQ])
    var lbb = lb.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SL]))
    var ubb = ub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SU]))
    comptime if PART == PL_SHAPE:
        ps_shape_cell(n, lbb, ubb, wi)
    else:
        var H = ps_shape(n, mub, meq, wi)
        var L = ps_sx(H)
        var D = ps_ds(H, L)
        comptime if PART == PL_CLEAR:
            if t < D.cols:
                ps_clear_cell(L, D, ws, wi, t)
            else:
                ds_tolerances(D, ws, pf[unsafe_offset=SF_TOL], pf[unsafe_offset=SF_PRIMAL])
        else:
            if t < D.m:
                ps_row_cell(H, L, D, ws, wi, t, aub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SAUB])),
                            bub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SBUB])),
                            aeq.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SAEQ])),
                            beq.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SBEQ])), lbb, ubb)
            else:
                ps_cost_cell(L, ws, wi, n, t - D.m, c.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SC])))


def lp_ps_out_kernel(lb: PW, ub: PW, xo: PW, dual: PW, pw: PI, ws: PW, wi: PI, bidx_in: Int64, status: Int32,
                     count_in: Int64):
    """`lp_out_kernel` of the primal simplex method, whose x reads the caller's bounds."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var bidx = Int(bidx_in)
    var n = Int(pw[unsafe_offset=SW_N])
    var mub = Int(pw[unsafe_offset=SW_MUB])
    var meq = Int(pw[unsafe_offset=SW_MEQ])
    var H = ps_shape(n, mub, meq, wi)
    var L = ps_sx(H)
    var D = ps_ds(H, L)
    if t < n:
        xo[unsafe_offset=bidx * n + t] = ps_x_cell(H, L, D, ws, wi, t, lb.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SL])),
                                                   ub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SU])))
    else:
        dual[unsafe_offset=bidx * 2 * (mub + meq) + t - n] = ps_dual_cell(H, L, D, ws, Int(status), t - n)


def lp_load_kernel[KIND: Int](c: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, ig: PW, pw: PI, pf: PW,
                              ws: PW, wi: PI, bidx_in: Int64, part: Int32, count_in: Int64):
    """Problem bidx's arrays into its words, the bodies' own cells. LK_DUAL, LK_MILP: thread t < m a row, the next n a
    variable, the last the tolerances (and the search's first words). LK_IPM: part 0 a thread a column (variables,
    then slacks) and one for the tolerances; part 1, after it, a thread a row."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var bidx = Int(bidx_in)
    var n = Int(pw[unsafe_offset=SW_N])
    var mub = Int(pw[unsafe_offset=SW_MUB])
    var meq = Int(pw[unsafe_offset=SW_MEQ])
    var m = mub + meq
    var cb = c.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SC]))
    var aubb = aub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SAUB]))
    var bubb = bub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SBUB]))
    var aeqb = aeq.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SAEQ]))
    var beqb = beq.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SBEQ]))
    var lbb = lb.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SL]))
    var ubb = ub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SU]))
    comptime if KIND == LK_IPM:
        var P = _ipm_layout(n, m, mub)
        if part != Int32(0):
            ip_load_row(P, ws, wi, t, aubb, bubb, aeqb, beqb)
        elif t < P.cols:
            ip_load_column(P, ws, wi, t, cb, lbb, ubb)
        else:
            ip_tolerances(P, ws, pf[unsafe_offset=IF_PRIMAL], pf[unsafe_offset=IF_DUAL], pf[unsafe_offset=IF_GAP])
    else:
        var L = _layout_at(0, m, n)
        var D = ds_layout(L, 0, n, mub, m)
        if t < m:
            ds_load_row(L, ws, n, mub, t, aubb, bubb, aeqb, beqb)
        elif t < m + n:
            comptime if KIND == LK_MILP:
                mi_load_column(D, mi_layout(n, mub, meq, Int(pw[unsafe_offset=WW_DEPTH])), ws, t - m, cb, lbb, ubb, ig)
            else:
                ds_load_column(D, ws, t - m, cb, lbb, ubb)
        else:
            ds_tolerances(D, ws, pf[unsafe_offset=SF_TOL], pf[unsafe_offset=SF_PRIMAL])
            comptime if KIND == LK_MILP:
                mi_open_cell(mi_layout(n, mub, meq, Int(pw[unsafe_offset=WW_DEPTH])), ws, wi, Int(pw[unsafe_offset=WW_NODES]),
                             Int(pw[unsafe_offset=WW_DEPTH]), pf[unsafe_offset=GF_REL_GAP], pf[unsafe_offset=GF_INT_TOL])


def lp_out_kernel[KIND: Int](xo: PW, dual: PW, pw: PI, ws: PW, wi: PI, bidx_in: Int64, status: Int32, count_in: Int64):
    """Problem bidx's x (thread t < n: variable t) and its rows' marginals (the next m threads), from its words: the
    lines the bodies' `opt_*_one` write them by."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var bidx = Int(bidx_in)
    var n = Int(pw[unsafe_offset=SW_N])
    var mub = Int(pw[unsafe_offset=SW_MUB])
    var meq = Int(pw[unsafe_offset=SW_MEQ])
    var m = mub + meq
    var xob = xo.unsafe_offset(bidx * n)
    var db = dual.unsafe_offset(bidx * 2 * m)
    comptime if KIND == LK_IPM:
        var P = _ipm_layout(n, m, mub)
        if t < n:
            xob[unsafe_offset=t] = ip_x_cell(P, ws, wi, t)
        else:
            db[unsafe_offset=t - n] = ip_y_cell(P, ws, wi, t - n)
    elif KIND == LK_VERTEX:
        var L = ip_cross_layout(n, mub, meq)
        var D = ds_layout(L, _ipm_iwords(n, mub, meq), n, mub, m)
        if t < n:
            xob[unsafe_offset=t] = ds_point_cell(L, D, ws, wi, t)
        else:
            db[unsafe_offset=t - n] = dcanon(ws[unsafe_offset=L.pi + t - n])
    elif KIND == LK_MILP:
        var L = _layout_at(0, m, n)
        var D = ds_layout(L, 0, n, mub, m)
        if t < n:
            xob[unsafe_offset=t] = mi_x_cell(L, D, mi_layout(n, mub, meq, Int(pw[unsafe_offset=WW_DEPTH])), ws, wi, t)
        else:
            db[unsafe_offset=t - n] = D64_NAN  # an integer program has no marginals
    else:
        var L = _layout_at(0, m, n)
        var D = ds_layout(L, 0, n, mub, m)
        if t < n:
            xob[unsafe_offset=t] = ds_point_cell(L, D, ws, wi, t)
        elif status == Int32(0):
            db[unsafe_offset=t - n] = dcanon(ws[unsafe_offset=L.pi + t - n])  # d fun / d b_i = pi_i
        else:
            db[unsafe_offset=t - n] = D64_NAN


def lp_publish_kernel[KIND: Int](c: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, xo: PW, dual: PW, info: PW,
                                 pw: PI, ws: PW, wi: PI, bidx_in: Int64, status_in: Int32, count_in: Int64):
    """What every float64 method publishes after its solve (optimize/simplex_body.mojo `lp64_publish`, its own cells):
    thread t < m row t's residual, the next n a variable's four words of the bounds' block, the last fun and the
    info row. After `lp_out_kernel` (the cells read x and the marginals)."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var bidx = Int(bidx_in)
    var status = Int(status_in)
    var n = Int(pw[unsafe_offset=SW_N])
    var mub = Int(pw[unsafe_offset=SW_MUB])
    var meq = Int(pw[unsafe_offset=SW_MEQ])
    var m = mub + meq
    var cb = c.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SC]))
    var aubb = aub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SAUB]))
    var bubb = bub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SBUB]))
    var aeqb = aeq.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SAEQ]))
    var beqb = beq.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SBEQ]))
    var lbb = lb.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SL]))
    var ubb = ub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SU]))
    var xob = xo.unsafe_offset(bidx * n)
    var db = dual.unsafe_offset(bidx * 2 * m)
    var bnd = dual.unsafe_offset(Int(pw[unsafe_offset=SW_BATCH]) * 2 * m).unsafe_offset(bidx * 4 * n)
    var ib = info.unsafe_offset(bidx * LI_LEN)
    if t < m:
        lp64_row_cell(t, n, mub, meq, aubb, bubb, aeqb, beqb, xob, db)
        return
    if t < m + n:
        lp64_var_cell(t - m, status == 0, n, mub, meq, cb, aubb, aeqb, lbb, ubb, xob, db, bnd)
        comptime if KIND == LK_MILP:
            bnd[unsafe_offset=2 * n + t - m] = D64_NAN  # no bound marginals either
            bnd[unsafe_offset=3 * n + t - m] = D64_NAN
        return
    comptime if KIND == LK_IPM:
        var P = _ipm_layout(n, m, mub)
        lp64_info_cell(status, _ist(P, wi, II_NIT), _isc(P, ws, IC_PRES), _isc(P, ws, IC_DRES), _isc(P, ws, IC_GAPN),
                       LP_SOLVER_IPM, n, cb, xob, ib)
    elif KIND == LK_MILP:
        var M = mi_layout(n, mub, meq, Int(pw[unsafe_offset=WW_DEPTH]))
        var bound = D64_NAN
        var gap = D64_NAN
        mi_figures(M, ws, wi, bound, gap)
        lp64_info_cell(Int(wi[unsafe_offset=M.ist + MI_STATUS]), Int(wi[unsafe_offset=M.ist + MI_NIT]), D64_ZERO, bound, gap,
                       LP_SOLVER_MILP, n, cb, xob, ib)
        ib[unsafe_offset=LI_RESTARTS] = dfrom_int(Int(wi[unsafe_offset=M.ist + MI_NODES]))
    elif KIND == LK_PRIMAL:
        var H = ps_shape(n, mub, meq, wi)
        var D = ps_ds(H, ps_sx(H))
        lp64_info_cell(status, _dst(D, wi, DS_NIT), ws[unsafe_offset=D.sc + PC_SUM], D64_ZERO, D64_ZERO,
                       LP_SOLVER_PRIMAL_SIMPLEX, n, cb, xob, ib)
    else:
        var L = _layout_at(0, m, n)
        var D = ds_layout(L, 0, n, mub, m)
        lp64_info_cell(status, _dst(D, wi, DS_NIT), D64_ZERO, D64_ZERO, D64_ZERO, LP_SOLVER_DUAL_SIMPLEX, n, cb, xob, ib)


# ---------------------------------------------------------------------------------------------------- the driver


struct LpDrive(Movable):
    """One problem's words on the device and the launches of its stages (module note). `base`, `ibase`: where the dual
    simplex body's words begin in the two slices (0 and 0; behind the interior-point method's for its crossover, and
    behind the shape's for the primal simplex method). `n`, `mub`, `meq`: the sizes of the program that body's stages
    see (the primal simplex method's standard form); `shape`: the caller's and the standard form's, its own stages'.
    `queued`: the pivots of the solve queued so far (module note, WAS EVERY LAUNCH RUN)."""

    var ctx: List[DeviceContext]
    var ws: DeviceBuffer[DType.uint64]
    var wi: DeviceBuffer[DType.int32]
    var home: List[Int32]
    var n: Int
    var mub: Int
    var meq: Int
    var base: Int
    var ibase: Int
    var depth: Int
    var shape: PsShape
    var queued: Int

    def __init__(out self, ctx: DeviceContext, n: Int, mub: Int, meq: Int, words: Int, ints: Int, base: Int, ibase: Int,
                 depth: Int) raises:
        self.ctx = List[DeviceContext]()
        self.ctx.append(ctx.copy())
        self.ws = self.ctx[0].enqueue_create_buffer[DType.uint64](max(words, 1))
        self.wi = self.ctx[0].enqueue_create_buffer[DType.int32](max(ints, 1))
        self.home = List[Int32](length=max(DS_ST_LEN, max(II_LEN, MI_ST_LEN)), fill=Int32(0))
        self.n = n
        self.mub = mub
        self.meq = meq
        self.base = base
        self.ibase = ibase
        self.depth = depth
        self.shape = PsShape(n, mub, meq, 0, 0)
        self.queued = 0

    def sx(self) -> SxLayout:
        return _layout_at(self.base, self.mub + self.meq, self.n)

    def at(self) -> DsLayout:
        return ds_layout(self.sx(), self.ibase, self.n, self.mub, self.mub + self.meq)

    def ds[S: Int](mut self, arg: Int = 0) raises:
        """Stage S of the dual simplex body: one launch, a thread a cell (cut by the module note's rule)."""
        var D = self.at()
        var count = ds_count[S](D)
        var each = max(1, OPT_WS_WORDS // max(ds_span[S](D), 1))
        var first = 0
        while first < count:  # driver-loop: over the launch ranges of one stage (one unless the stage is huge)
            var now = min(each, count - first)
            self.ctx[0].enqueue_function[lp_ds_kernel[S]](
                self.ws.unsafe_ptr(), self.wi.unsafe_ptr(), Int32(self.n), Int32(self.mub), Int32(self.meq),
                Int64(self.base), Int64(self.ibase), Int64(arg), Int64(first), Int64(now),
                grid_dim=(_grid(now), 1, 1), block_dim=(OPT_TPB, 1, 1))
            first += now

    def ip[S: Int](mut self, arg: Int = 0) raises:
        """Stage S of the interior-point body."""
        var P = _ipm_layout(self.n, self.mub + self.meq, self.mub)
        var count = ip_count[S](P)
        var each = max(1, OPT_WS_WORDS // max(ip_span[S](P), 1))
        var first = 0
        while first < count:  # driver-loop: over the launch ranges of one stage (one unless the stage is huge)
            var now = min(each, count - first)
            self.ctx[0].enqueue_function[lp_ip_kernel[S]](
                self.ws.unsafe_ptr(), self.wi.unsafe_ptr(), Int32(self.n), Int32(self.mub), Int32(self.meq), Int64(arg),
                Int64(first), Int64(now), grid_dim=(_grid(now), 1, 1), block_dim=(OPT_TPB, 1, 1))
            first += now

    def ps[S: Int](mut self, arg: Int = 0) raises:
        """Stage S of the primal simplex body, over the standard form."""
        var D = self.at()
        var count = ps_count[S](D)
        var each = max(1, OPT_WS_WORDS // max(ps_span[S](D), 1))
        var first = 0
        while first < count:  # driver-loop: over the launch ranges of one stage (one unless the stage is huge)
            var now = min(each, count - first)
            self.ctx[0].enqueue_function[lp_ps_kernel[S]](
                self.ws.unsafe_ptr(), self.wi.unsafe_ptr(), Int32(self.shape.n), Int32(self.shape.mub),
                Int32(self.shape.meq), Int64(arg), Int64(first), Int64(now), grid_dim=(_grid(now), 1, 1),
                block_dim=(OPT_TPB, 1, 1))
            first += now

    def mi[S: Int](mut self, count: Int, arg: Int = 0) raises:
        """Stage S of the integer program's search."""
        self.ctx[0].enqueue_function[lp_mi_kernel[S]](
            self.ws.unsafe_ptr(), self.wi.unsafe_ptr(), Int32(self.n), Int32(self.mub), Int32(self.meq),
            Int32(self.depth), Int64(arg), Int64(count), grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))

    def read(mut self, at: Int, count: Int) raises:
        """THE STOP WORDS: `count` Int32 state words from word `at` of the Int32 slice into `home`, after every queued
        launch. The one thing that comes home during a solve."""
        var part = self.wi.create_sub_buffer[DType.int32](at, count)
        self.ctx[0].enqueue_copy(dst_ptr=self.home.unsafe_ptr(), src_buf=part)
        self.ctx[0].synchronize()
        _ = part^

    def state(mut self) raises:
        """The dual simplex body's state words into `home` (DS_*)."""
        self.read(self.at().ist, DS_ST_LEN)

    def settle(mut self, since: Int) raises -> Bool:
        """After the pivots queued so far, `since` of them behind the last factorization: the residual test where the
        body makes one, the state words, and D5's factorization where the body asks for it (the simplex methods' one
        rule: `ds_count_pivot`). Whether the basis is factored again; the run may have ended (DS_RUN in `home`)."""
        var m = self.mub + self.meq
        var half = (m + (m & 1)) // 2
        if since == half and half < m:
            self.ds[DS_RES_PART](0)
            self.ds[DS_RES_FIN](0)
            self.ds[DS_RES_MAX](0)
        self.state()
        if self.home[DS_RUN] == Int32(0):
            self.queued = Int(self.home[DS_NIT])  # (the pivots queued behind the run's end did nothing)
            return False
        _lost(Int(self.home[DS_NIT]), self.queued)
        if self.home[DS_REFAC] != Int32(1):
            return False
        drive_ds_factor(self)
        return True

    def ahead(self, since: Int) -> Int:
        """The pivots to queue before the next `settle`: up to LP_POLL, and never past the next pivot at which the body
        tests the residual (ceil(m / 2)) or factors again (m)."""
        var m = self.mub + self.meq
        var half = (m + (m & 1)) // 2
        var until = (half - since) if since < half else (m - since)
        return max(1, min(until, LP_POLL))


def _lost(counted: Int, queued: Int) raises:
    """WAS EVERY LAUNCH RUN (module note): the count the problem's own cells kept is the one the host queued."""
    if counted != queued:
        raise Error("RuntimeError: mojolearn.optimize: the GPU ended the work of a linear program before it was done ("
                    + String(counted) + " steps of " + String(queued) + "); no result was returned. Solve it again when "
                    + "fewer GPU jobs are running")


def drive_ds_reduced(mut d: LpDrive, gate: Int) raises:
    """optimize/dual_simplex_body.mojo `_ds_reduced`."""
    d.ds[DS_PI_PART](gate)
    d.ds[DS_PI_FIN](gate)
    d.ds[DS_D_PART](gate)
    d.ds[DS_D_FIN](gate)


def drive_ds_basic_values(mut d: LpDrive, gate: Int) raises:
    """`_ds_basic_values`."""
    d.ds[DS_BV_PART](gate)
    d.ds[DS_BV_FIN](gate)
    d.ds[DS_XB_PART](gate)
    d.ds[DS_XB_FIN](gate)


def drive_ds_factor(mut d: LpDrive) raises:
    """`ds_factor`: every stage tests for itself whether the factorization is due and stands."""
    var m = d.mub + d.meq
    d.ds[DS_LU_LOAD](0)
    for j in range(m):  # driver-loop: over the columns of the factors
        d.ds[DS_LU_PIV_PART](j)
        d.ds[DS_LU_PIV_FIN](j)
        d.ds[DS_LU_SWAP](j)
        d.ds[DS_LU_ELIM](j)
    d.ds[DS_INV_INIT](0)
    for i in range(1, m):  # driver-loop: over the rows of the forward substitution
        d.ds[DS_INV_FWD](i)
    for back in range(m):  # driver-loop: over the rows of the back substitution, the last first
        d.ds[DS_INV_BACK](m - 1 - back)
    drive_ds_basic_values(d, DG_REFAC)


def drive_ds_pivot(mut d: LpDrive, boxed: Bool) raises:
    """One pass of `_ds_run`'s loop: a stage whose run has ended does nothing. `boxed`: the run's bounds hold a boxed
    column, so D2's search may need up to 64 further evaluations of F and a pivot may flip: the state is read after
    the first evaluation (module note, HOW FAR AHEAD). Without one the first evaluation ends the search (every
    candidate's amount is infinite) and the pass is queued whole. Nothing flips when the first evaluation ends the
    search: the step is then the least breakpoint."""
    d.ds[DS_LEAVE_PART](0)
    d.ds[DS_LEAVE_FIN](0)
    d.ds[DS_ROW_PART](0)
    d.ds[DS_ROW_FIN](0)
    d.ds[DS_RATIO_PART](0)
    d.ds[DS_RATIO_FIN](0)
    d.ds[DS_BF_PART](0)
    d.ds[DS_BF_FIN](0)
    var searched = False
    if boxed:
        d.state()
        while d.home[DS_RUN] != Int32(0) and d.home[DS_BF] != Int32(0):  # driver-loop: over the evaluations of F (D2: at most 64 more)
            searched = True
            for _ in range(LP_POLL):  # driver-loop: over the evaluations queued before the next read
                d.ds[DS_BF_PART](0)
                d.ds[DS_BF_FIN](0)
            d.state()
    d.ds[DS_ENTER_PART](0)
    d.ds[DS_ENTER_FIN](0)
    if searched:
        d.ds[DS_FLIP_PART](0)
        d.ds[DS_FLIP_FIN](0)
        d.ds[DS_XB_PART](DG_FLIP)
        d.ds[DS_FLIP_XB](0)
        d.ds[DS_FLIP_SET](0)
    d.ds[DS_COL_PART](0)
    d.ds[DS_COL_FIN](0)
    d.ds[DS_D_UPDATE](0)
    d.ds[DS_PIVOT_ROW](0)
    d.ds[DS_PIVOT_REST](0)
    d.ds[DS_PIVOT_FIN](0)


def drive_ds_run(mut d: LpDrive, zero_rhs: Bool, boxed: Bool) raises -> Int:
    """`_ds_run`: pivots until the run ends; how it ended. While the run goes on each queued pass is one pivot, so the
    host knows how many stand behind the last factorization (`LpDrive.ahead`, `LpDrive.settle`)."""
    d.ds[DS_RUN_BEGIN](1 if zero_rhs else 0)
    var since = 0
    while True:  # driver-loop: over the batches of queued pivots
        var now = d.ahead(since)
        for _ in range(now):  # driver-loop: over the pivots queued before the next read
            drive_ds_pivot(d, boxed)
            if boxed and d.home[DS_RUN] == Int32(0):  # (read inside the pass: the run is over)
                break
        since += now
        d.queued += now
        if d.settle(since):
            d.ds[DS_DSE](DG_REFAC)
            drive_ds_reduced(d, DG_REFAC)
            d.ds[DS_REFAC_END](0)
            since = 0
        elif d.home[DS_RUN] == Int32(0):
            return Int(d.home[DS_STATUS])


def drive_ds_start(mut d: LpDrive, box: Bool) raises -> Bool:
    """`_ds_start`; whether the phase's bounds hold a boxed column (a stop word, read once a phase)."""
    d.ds[DS_CLEAR](-1)
    d.ds[DS_BOUNDS](1 if box else 0)
    d.ds[DS_PLACE](0)
    drive_ds_basic_values(d, DG_ALWAYS)
    d.state()
    return d.home[DS_BOXED] != Int32(0)


def drive_ds_dual_feasible(mut d: LpDrive) raises -> Bool:
    """`_ds_dual_feasible`."""
    d.ds[DS_CLEAR](-1)
    d.ds[DS_FEAS](0)
    d.state()
    return d.home[DS_MARK] == Int32(0)


def drive_ds_solve(mut d: LpDrive, maxiter: Int) raises -> Int:
    """`ds_solve`, line for line: the same stages in the same order, the same decisions read from the state."""
    d.queued = 0
    d.ds[DS_CLEAR](maxiter)
    d.ds[DS_INIT](0)
    drive_ds_reduced(d, DG_ALWAYS)
    var status = 0
    var certain = True
    var phase = 2 if drive_ds_dual_feasible(d) else 1
    while phase <= 2:  # driver-loop: over the two phases
        var boxed = drive_ds_start(d, phase == 1)
        if phase == 2 and status != 0:
            break
        var ended = drive_ds_run(d, phase == 1, boxed)
        if phase == 1:
            status = LP_NUMERICAL if ended == LP_INFEASIBLE else ended
            if status == 0:
                drive_ds_reduced(d, DG_ALWAYS)
                if not drive_ds_dual_feasible(d):
                    certain = False
                    d.ds[DS_ZERO_COST](0)
        else:
            status = ended
            if status == 0 and not certain:
                status = LP_UNBOUNDED
        phase += 1
    return status


def drive_ds_prices(mut d: LpDrive) raises:
    """`ds_prices`."""
    d.ds[DS_PI_PART](DG_ALWAYS)
    d.ds[DS_PI_FIN](DG_ALWAYS)


def drive_ps_prices(mut d: LpDrive, phase: Int) raises:
    """optimize/primal_simplex_body.mojo `_ps_prices`."""
    d.ps[PS_PI_PART](phase)
    d.ds[DS_PI_FIN](DG_ALWAYS)


def drive_ps_row(mut d: LpDrive) raises:
    """A pivot's row operations."""
    d.ds[DS_PIVOT_ROW](0)
    d.ps[PS_PIVOT_REST](0)


def drive_ps_run(mut d: LpDrive, phase: Int) raises:
    """`_ps_run`: one phase's pivots, queued and settled as the dual simplex method's; how it ended is in the state."""
    d.ds[DS_RUN_BEGIN](0)
    var since = 0
    while True:  # driver-loop: over the batches of queued pivots
        var now = d.ahead(since)
        for _ in range(now):  # driver-loop: over the pivots queued before the next read
            drive_ps_prices(d, phase)
            d.ds[DS_D_PART](DG_ALWAYS)
            d.ps[PS_SCAN_PART](phase)
            d.ps[PS_ENTER_FIN](0)
            d.ds[DS_COL_PART](0)
            d.ds[DS_COL_FIN](0)
            d.ps[PS_LEAVE_PART](0)
            d.ps[PS_LEAVE_FIN](0)
            drive_ps_row(d)
            d.ps[PS_PIVOT_FIN](1)
        since += now
        d.queued += now
        if d.settle(since):
            d.ds[DS_REFAC_END](0)
            since = 0
        elif d.home[DS_RUN] == Int32(0):
            return


def drive_ps_artificials_out(mut d: LpDrive) raises:
    """`_ps_artificials_out`: a pass whose search for a row found none does nothing, so passes are queued ahead."""
    var first = 1
    while True:  # driver-loop: over the batches of queued passes
        for _ in range(LP_POLL):  # driver-loop: over the passes queued before the next read
            d.ps[PS_NEXT](first)
            first = 0
            d.ds[DS_ROW_PART](0)
            d.ps[PS_SCAN_PART](0)
            d.ps[PS_OUT_FIN](0)
            d.ds[DS_COL_PART](0)
            d.ds[DS_COL_FIN](0)
            drive_ps_row(d)
            d.ps[PS_PIVOT_FIN](0)
        d.state()
        if d.home[DS_MARK] == Int32(0):
            return


def drive_ps_solve(mut d: LpDrive, maxiter: Int) raises -> Int:
    """`ps_solve`, line for line."""
    d.queued = 0
    d.ds[DS_CLEAR](maxiter)
    d.ps[PS_BEGIN](0)
    drive_ps_run(d, 1)
    d.ps[PS_VERDICT](0)
    d.state()
    if d.home[DS_STATUS] != Int32(0):
        return Int(d.home[DS_STATUS])
    drive_ps_artificials_out(d)
    drive_ps_run(d, 2)
    var status = Int(d.home[DS_STATUS])
    if status == 0:
        drive_ps_prices(d, 2)
    return status


def drive_ipm_solve(mut d: LpDrive, which: Int) raises:
    """optimize/ipm_body.mojo `_ip_solve`."""
    var m = d.mub + d.meq
    for k in range(m):  # driver-loop: over the factor's columns, forward
        d.ip[IP_FWD_PIV](which * m + k)
        d.ip[IP_FWD_UPD](which * m + k)
    for back in range(m):  # driver-loop: over the factor's columns, the last first
        d.ip[IP_BACK_PIV](which * m + m - 1 - back)
        d.ip[IP_BACK_UPD](which * m + m - 1 - back)


def drive_ipm_direction(mut d: LpDrive) raises:
    """`_ip_direction`."""
    d.ip[IP_DIR_H](0)
    d.ip[IP_AX](1)
    drive_ipm_solve(d, 1)
    d.ip[IP_ROW_TERM](1)
    d.ip[IP_ATY](2)
    d.ip[IP_DIR_X](0)
    d.ip[IP_RED](0)
    d.ip[IP_DIR_TAU](0)
    d.ip[IP_DIR_FIN](0)
    d.ip[IP_RED](1)


def drive_ipm_iterate(mut d: LpDrive) raises:
    """`ip_iterate`, queued whole: once the test ends the run every later stage does nothing."""
    var m = d.mub + d.meq
    d.ip[IP_RES_ROW](0)
    d.ip[IP_ATY](0)
    d.ip[IP_RES_COL](0)
    d.ip[IP_RED](0)
    d.ip[IP_TEST](0)
    d.ip[IP_THETA](0)
    d.ip[IP_RED](0)
    d.ip[IP_DEN_T](0)
    d.ip[IP_AX](0)
    d.ip[IP_M](0)
    d.ip[IP_DIAG](0)
    for j in range(m):  # driver-loop: over the columns of the factor
        d.ip[IP_CH_PIVOT](j)
        d.ip[IP_CH_COL](j)
        d.ip[IP_CH_TRAIL](j)
    drive_ipm_solve(d, 0)
    d.ip[IP_ROW_TERM](0)
    d.ip[IP_ATY](1)
    d.ip[IP_XQ](0)
    d.ip[IP_RED](0)
    d.ip[IP_DEN_Q](0)
    for part in range(2):  # driver-loop: the predictor, then the corrector
        drive_ipm_direction(d)
        d.ip[IP_STEP](part)
        if part == 0:
            d.ip[IP_CORR](0)
    d.ip[IP_UPDATE](0)


def drive_ipm_crossover(mut d: LpDrive) raises -> Bool:
    """`ip_crossover`. The tolerances of the crossover's solve are written by the cell `ds_tolerances` in the body;
    here by the launch of the face's bounds (`lp_ip_kernel[IP_FACE]` does not write them), so one more launch
    writes them: see `lp_cross_begin_kernel`."""
    var n = d.n
    d.ip[IP_CROSS_ROW](0)
    d.ip[IP_FACE](0)
    d.ctx[0].enqueue_function[lp_cross_begin_kernel](
        d.ws.unsafe_ptr(), Int32(n), Int32(d.mub), Int32(d.meq), grid_dim=(1, 1, 1), block_dim=(OPT_TPB, 1, 1))
    var limit = 5000 + 50 * (n + d.mub + d.meq)
    var good = False
    var attempt = 0
    while attempt < 2 and not good:  # driver-loop: the face, then the problem itself
        var st = drive_ds_solve(d, limit)
        if st == 0:
            if attempt == 0:
                drive_ds_reduced(d, DG_ALWAYS)
                d.ds[DS_CLEAR](-1)
                d.ds[DS_SUIT](_ipm_layout(n, d.mub + d.meq, d.mub).ulo)
                d.state()
                good = d.home[DS_MARK] == Int32(0)
            else:
                drive_ds_prices(d)
                good = True
        if not good and attempt == 0:
            d.ip[IP_OWN](0)
        attempt += 1
    return good


def lp_cross_begin_kernel(ws: PW, n: Int32, mub: Int32, meq: Int32):
    """One thread: the crossover's two tolerances, the interior-point method's dual and primal ones
    (optimize/ipm_body.mojo `ip_crossover`'s `ds_tolerances`)."""
    if _gid() != 0:
        return
    var m = Int(mub) + Int(meq)
    var P = _ipm_layout(Int(n), m, Int(mub))
    var L = ip_cross_layout(Int(n), Int(mub), Int(meq))
    var D = ds_layout(L, _ipm_iwords(Int(n), Int(mub), Int(meq)), Int(n), Int(mub), m)
    ds_tolerances(D, ws, _isc(P, ws, IC_TOLD), _isc(P, ws, IC_TOLP))


# ---------------------------------------------------------------------------------------------------- the operation


def _lp_load[KIND: Int](mut d: LpDrive, mut dc: DeviceBuffer[DType.uint64], mut daub: DeviceBuffer[DType.uint64],
                        mut dbub: DeviceBuffer[DType.uint64], mut daeq: DeviceBuffer[DType.uint64],
                        mut dbeq: DeviceBuffer[DType.uint64], mut dlb: DeviceBuffer[DType.uint64],
                        mut dub: DeviceBuffer[DType.uint64], mut dig: DeviceBuffer[DType.uint64],
                        mut pib: DeviceBuffer[DType.int32], mut pfb: DeviceBuffer[DType.uint64], b: Int, part: Int,
                        count: Int) raises:
    d.ctx[0].enqueue_function[lp_load_kernel[KIND]](
        dc.unsafe_ptr(), daub.unsafe_ptr(), dbub.unsafe_ptr(), daeq.unsafe_ptr(), dbeq.unsafe_ptr(), dlb.unsafe_ptr(),
        dub.unsafe_ptr(), dig.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), d.ws.unsafe_ptr(), d.wi.unsafe_ptr(),
        Int64(b), Int32(part), Int64(count), grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))


def _lp_load_primal[PART: Int](mut d: LpDrive, mut dc: DeviceBuffer[DType.uint64], mut daub: DeviceBuffer[DType.uint64],
                               mut dbub: DeviceBuffer[DType.uint64], mut daeq: DeviceBuffer[DType.uint64],
                               mut dbeq: DeviceBuffer[DType.uint64], mut dlb: DeviceBuffer[DType.uint64],
                               mut dub: DeviceBuffer[DType.uint64], mut pib: DeviceBuffer[DType.int32],
                               mut pfb: DeviceBuffer[DType.uint64], b: Int, count: Int) raises:
    d.ctx[0].enqueue_function[lp_ps_load_kernel[PART]](
        dc.unsafe_ptr(), daub.unsafe_ptr(), dbub.unsafe_ptr(), daeq.unsafe_ptr(), dbeq.unsafe_ptr(), dlb.unsafe_ptr(),
        dub.unsafe_ptr(), pib.unsafe_ptr(), pfb.unsafe_ptr(), d.ws.unsafe_ptr(), d.wi.unsafe_ptr(), Int64(b), Int64(count),
        grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))


def _lp_answer[KIND: Int, PUBLISH: Int](mut d: LpDrive, mut dc: DeviceBuffer[DType.uint64],
                                        mut daub: DeviceBuffer[DType.uint64], mut dbub: DeviceBuffer[DType.uint64],
                                        mut daeq: DeviceBuffer[DType.uint64], mut dbeq: DeviceBuffer[DType.uint64],
                                        mut dlb: DeviceBuffer[DType.uint64], mut dub: DeviceBuffer[DType.uint64],
                                        mut dx: DeviceBuffer[DType.uint64], mut dd: DeviceBuffer[DType.uint64],
                                        mut dinfo: DeviceBuffer[DType.uint64], mut pib: DeviceBuffer[DType.int32],
                                        b: Int, status: Int) raises:
    """Problem b's x and marginals from its words (`lp_out_kernel[KIND]`, the primal simplex method's
    `lp_ps_out_kernel`), then its residuals, bounds' block and info row (`lp_publish_kernel[PUBLISH]`)."""
    var n = d.shape.n
    var rows = d.shape.mub + d.shape.meq
    comptime if KIND == LK_PRIMAL:
        d.ctx[0].enqueue_function[lp_ps_out_kernel](
            dlb.unsafe_ptr(), dub.unsafe_ptr(), dx.unsafe_ptr(), dd.unsafe_ptr(), pib.unsafe_ptr(), d.ws.unsafe_ptr(),
            d.wi.unsafe_ptr(), Int64(b), Int32(status), Int64(n + rows), grid_dim=(_grid(n + rows), 1, 1),
            block_dim=(OPT_TPB, 1, 1))
    else:
        d.ctx[0].enqueue_function[lp_out_kernel[KIND]](
            dx.unsafe_ptr(), dd.unsafe_ptr(), pib.unsafe_ptr(), d.ws.unsafe_ptr(), d.wi.unsafe_ptr(), Int64(b),
            Int32(status), Int64(n + rows), grid_dim=(_grid(n + rows), 1, 1), block_dim=(OPT_TPB, 1, 1))
    d.ctx[0].enqueue_function[lp_publish_kernel[PUBLISH]](
        dc.unsafe_ptr(), daub.unsafe_ptr(), dbub.unsafe_ptr(), daeq.unsafe_ptr(), dbeq.unsafe_ptr(), dlb.unsafe_ptr(),
        dub.unsafe_ptr(), dx.unsafe_ptr(), dd.unsafe_ptr(), dinfo.unsafe_ptr(), pib.unsafe_ptr(), d.ws.unsafe_ptr(),
        d.wi.unsafe_ptr(), Int64(b), Int32(status), Int64(rows + n + 1),
        grid_dim=(_grid(rows + n + 1), 1, 1), block_dim=(OPT_TPB, 1, 1))


def lp_drive_buffers(op: Int, ctx: DeviceContext, mut dc: DeviceBuffer[DType.uint64],
                     mut daub: DeviceBuffer[DType.uint64], mut dbub: DeviceBuffer[DType.uint64],
                     mut daeq: DeviceBuffer[DType.uint64], mut dbeq: DeviceBuffer[DType.uint64],
                     mut dlb: DeviceBuffer[DType.uint64], mut dub: DeviceBuffer[DType.uint64],
                     mut dig: DeviceBuffer[DType.uint64], mut dx: DeviceBuffer[DType.uint64],
                     mut dd: DeviceBuffer[DType.uint64], mut dinfo: DeviceBuffer[DType.uint64],
                     mut pib: DeviceBuffer[DType.int32], mut pfb: DeviceBuffer[DType.uint64], n: Int, mub: Int, meq: Int,
                     batch: Int, maxiter: Int, depth: Int, crossover: Bool) raises:
    """Operations 3, 7, 8 and 9 (`op`: optimize/words.mojo OPT_OP_SIMPLEX, _DUAL_SIMPLEX, _IPM, _MILP) for problems above
    the cost rule, over buffers of `ctx`'s device: each problem of the batch on the whole device, one after another (module
    note). The inputs (c, A_ub, b_ub, A_eq, b_eq, lb, ub, integrality), the plan words `pib` and the tolerance words
    `pfb` are the operation's own, as the one-thread kernels read them; x, the dual block and the info rows are
    written in full. Eleven distinct buffers: a block the problem has no rows of is a stand-in of its own, never a
    second pointer to another. Waits once, after the last problem."""
    var m = mub + meq
    if op == OPT_OP_IPM:
        var d = LpDrive(ctx, n, mub, meq, opt_ipm_scratch(n, mub, meq), opt_ipm_iscratch(n, mub, meq),
                        _ipm_words(n, mub, meq), _ipm_iwords(n, mub, meq), 0)
        var st_at = _ipm_layout(n, m, mub).ist
        for b in range(batch):  # driver-loop: over the problems of the batch, one after another
            _lp_load[LK_IPM](d, dc, daub, dbub, daeq, dbeq, dlb, dub, dig, pib, pfb, b, 0, n + mub + 1)
            _lp_load[LK_IPM](d, dc, daub, dbub, daeq, dbeq, dlb, dub, dig, pib, pfb, b, 1, m)
            d.ip[IP_SETUP_RED](0)
            d.ip[IP_BEGIN](maxiter)
            var steps = 0
            while True:  # driver-loop: over the iterations (the stop words read after each)
                drive_ipm_iterate(d)
                d.read(st_at, II_LEN)
                if d.home[II_RUN] == Int32(0):
                    break
                steps += 1
                _lost(Int(d.home[II_NIT]), steps)
            var status = Int(d.home[II_STATUS])
            if status == 0 and crossover and drive_ipm_crossover(d):
                _lp_answer[LK_VERTEX, LK_IPM](d, dc, daub, dbub, daeq, dbeq, dlb, dub, dx, dd, dinfo, pib, b, status)
            else:
                _lp_answer[LK_IPM, LK_IPM](d, dc, daub, dbub, daeq, dbeq, dlb, dub, dx, dd, dinfo, pib, b, status)
        ctx.synchronize()
        _ = d^
    elif op == OPT_OP_MILP:
        var d = LpDrive(ctx, n, mub, meq, opt_milp_scratch(n, mub, meq, depth), opt_milp_iscratch(n, mub, meq, depth), 0,
                        0, depth)
        var st_at = mi_layout(n, mub, meq, depth).ist
        for b in range(batch):  # driver-loop: over the problems of the batch, one after another
            _lp_load[LK_MILP](d, dc, daub, dbub, daeq, dbeq, dlb, dub, dig, pib, pfb, b, 0, m + n + 1)
            d.mi[MS_ROOT](n)
            d.mi[MS_BEGIN](1)
            d.read(st_at, MI_ST_LEN)
            var nodes = 0
            while d.home[MI_STATUS] < Int32(0):  # driver-loop: over the nodes of the search
                var st = drive_ds_solve(d, maxiter)
                d.mi[MS_NODE](1, st)
                d.read(st_at, MI_ST_LEN)
                nodes += 1
                _lost(Int(d.home[MI_NODES]), nodes)
            _lp_answer[LK_MILP, LK_MILP](d, dc, daub, dbub, daeq, dbeq, dlb, dub, dx, dd, dinfo, pib, b,
                                         Int(d.home[MI_STATUS]))
        ctx.synchronize()
        _ = d^
    elif op == OPT_OP_SIMPLEX:
        # the words are sized for the largest standard form; the form's own sizes are counted on the device, a problem
        # at a time, and read home: the stages' cells and the launches are counted by them
        var d = LpDrive(ctx, n, mub, meq, opt_simplex_scratch(n, mub, meq), opt_simplex_iscratch(n, mub, meq), 0,
                        4 * n + 2, 0)
        for b in range(batch):  # driver-loop: over the problems of the batch, one after another
            _lp_load_primal[PL_SHAPE](d, dc, daub, dbub, daeq, dbeq, dlb, dub, pib, pfb, b, 1)
            d.read(4 * n, 2)
            d.shape = PsShape(n, mub, meq, Int(d.home[0]), Int(d.home[1]))
            d.n = d.shape.cols()
            d.mub = 0
            d.meq = d.shape.rows()
            _lp_load_primal[PL_CLEAR](d, dc, daub, dbub, daeq, dbeq, dlb, dub, pib, pfb, b, d.n + d.meq + 1)
            _lp_load_primal[PL_FILL](d, dc, daub, dbub, daeq, dbeq, dlb, dub, pib, pfb, b, d.meq + n)
            var status = drive_ps_solve(d, maxiter)
            _lp_answer[LK_PRIMAL, LK_PRIMAL](d, dc, daub, dbub, daeq, dbeq, dlb, dub, dx, dd, dinfo, pib, b, status)
        ctx.synchronize()
        _ = d^
    else:
        var d = LpDrive(ctx, n, mub, meq, opt_dual_simplex_scratch(n, mub, meq), opt_dual_simplex_iscratch(n, mub, meq),
                        0, 0, 0)
        for b in range(batch):  # driver-loop: over the problems of the batch, one after another
            _lp_load[LK_DUAL](d, dc, daub, dbub, daeq, dbeq, dlb, dub, dig, pib, pfb, b, 0, m + n + 1)
            var status = drive_ds_solve(d, maxiter)
            if status == 0:
                drive_ds_prices(d)
            _lp_answer[LK_DUAL, LK_DUAL](d, dc, daub, dbub, daeq, dbeq, dlb, dub, dx, dd, dinfo, pib, b, status)
        ctx.synchronize()
        _ = d^
