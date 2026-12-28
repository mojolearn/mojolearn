# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of an INTEGER linear program (lane w747, 2026-12-23: scipy.optimize.linprog's `integrality` with
method='highs'): BRANCH AND BOUND over the dual simplex body (optimize/dual_simplex_body.mojo `ds_solve`, called, not
copied). The device kernel (optimize/lp_spread.mojo `opt_milp_kernel`, one thread per problem of a batch) and the host
column (optimize/host/host.mojo) both call `opt_milp_problem`, so the two columns compute the same words. A search
tree is walked one node after another, each decided by the last: the nodes of the one depth-first path are a chain.

Lane w996 (docs/plans/OPEN_WORK_0.9.2.md E3): the search is CELLS over the problem's own words (`mi_root_cell` a
variable, `mi_node_cell` what follows a node's solve, `mi_x_cell` a variable of the answer), and its decisions are
kept in the problem's state words (MI_*), so one large problem's nodes are solved by the dual simplex method's
stages on many device threads (optimize/lp_drive.mojo `lp_drive_buffers`) and walked by the same cells: the same words. (A
breadth of independent subtrees on several threads would change the node order and so the incumbent: not taken.)

    minimize c'x   subject to   A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub,  and by integrality_j (scipy's):
    1 x_j an integer;  2 x_j semi-continuous (0, or within its bounds);  3 x_j semi-integer (0, or an integer
    within its bounds)

NUMBERS. binary64 words (core/d64_words.mojo), as the simplex bodies.

THE SEARCH (the pinned decisions; docs/families/optimize.md):
  B1 the root: an integer variable's finite bounds are rounded inward (ceil of the lower, floor of the upper); a
     variable left with no integer between them makes the problem infeasible. A semi-continuous or semi-integer
     variable with a positive lower bound l (lane w747a) starts on [0, ub]: its allowed values are 0 and [l, ub],
     and the gap between them is closed by branching (B3); with no value at or above l it is fixed at 0. With a
     lower bound of 0 it is an ordinary variable.
  B2 a node is the rows with the node's bounds, solved by the dual simplex method from the logical basis (every
     node the same start: no state of one node's arithmetic reaches another's).
  B3 BRANCHING (FARTHEST FROM AN ALLOWED VALUE): for an integer variable the two allowed neighbours are floor(x)
     and floor(x) + 1; for a semi variable whose value is inside its gap, 0 and l. The variable whose value is
     farthest from the nearer of its two, by an exact `>` above the integrality tolerance, so a tie keeps the
     smaller index (for integer variables: most fractional). A node with none is a solution.
  B4 ORDER (DEPTH FIRST, THE NEARER SIDE FIRST): the child x_j <= (the lower neighbour) is taken first when the
     value is at least as near to it as to the upper one, else the child x_j >= (the upper neighbour); the other
     child waits on the path's stack and is taken when the search returns. (Not a best-bound order between the two
     children: that would solve both before entering either.)
  B5 PRUNING: an infeasible node; a node whose value is not below the incumbent's by more than mip_rel_gap times
     the incumbent's size (its value then only lowers the reported dual bound).
  B6 a solution node becomes the incumbent, its integer variables at the nearest integers and a semi variable
     inside its gap (by no more than the tolerance) at the nearer of 0 and l.
  B7 LIMITS (status 1): mip_max_nodes nodes; a path of more branchings than the workspace holds (WW_DEPTH); the
     simplex's pivot limit in ONE node (lane w747a: was one budget for every node of the search together, which
     stopped a search of many small nodes long before its node limit). The incumbent found so far, if any, is the
     answer.
Status 0: the search ended with an incumbent (optimal within mip_rel_gap). Status 2: it ended with none. Status 3:
a node's relaxation is unbounded. Status 4: a node's solve was lost to rounding.

WHAT IS PUBLISHED: x, the residuals, fun and the info row (LI_RESTARTS the nodes solved, LI_DUA the dual bound: the
least of the incumbent's value and the values B5 pruned, or the root's value under a limit; LI_GAP |fun - bound| /
|fun|; LI_ITER the pivots of every node). An integer program has no marginals: every marginal is NaN.

THE WORKSPACE. The dual simplex body's two slices (whose solve's bounds are the node's), then the caller's lower
bounds, the integrality words and the incumbent (n words each), the path's stack (four words and two ints a
branching) and the search's state words. No allocation, no launch, no Python.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, dadd, dsub, dmul, ddiv, dlt, dle, dgt, deq, dneg,
    dabs, dmin, dfloor, dcanon, dfrom_int,
)
from optimize.simplex_body import PI
from optimize.simplex_body import PW, SxLayout, _layout_at, _finite, lp64_publish
from optimize.dual_simplex_body import (
    DS_NIT, DsLayout, _dst, opt_dual_simplex_scratch, opt_dual_simplex_iscratch, ds_layout, ds_load, ds_load_column,
    ds_solve, ds_point_cell, ds_tolerances,
)
from optimize.words import LI_LEN, LI_RESTARTS, LP_ITERATION_LIMIT, LP_INFEASIBLE, LP_NUMERICAL, LP_UNBOUNDED, LP_SOLVER_MILP
from optimize.words import SW_N, SW_MUB, SW_MEQ, SW_BATCH, SW_MAX_ITER, SW_SC, SW_SAUB, SW_SBUB, SW_SAEQ, SW_SBEQ
from optimize.words import SW_SL, SW_SU, SF_TOL, SF_PRIMAL, WW_NODES, WW_DEPTH, GF_REL_GAP, GF_INT_TOL


#: integrality's values as the float64 words the entry writes (scipy's 1, 2, 3; 0 is the zero word): compared as words
comptime MI_INTEGER = D64_ONE
comptime MI_SEMI = D64_TWO
comptime MI_SEMI_INTEGER = UInt64(0x4008000000000000)

# ---- the search's Int32 state words (M.ist + these)
comptime MI_STATUS = 0     # -1 while the search goes on
comptime MI_HAVE = 1       # 1: there is an incumbent
comptime MI_NODES = 2
comptime MI_DEPTH = 3
comptime MI_NIT = 4
comptime MI_NODES_MAX = 5
comptime MI_DEPTH_MAX = 6
comptime MI_ROOT_BAD = 7   # 1: B1 left a variable no integer
comptime MI_ST_LEN = 8
# ---- its float64 state words (M.fl + these)
comptime MF_BEST = 0
comptime MF_LOWER = 1
comptime MF_ROOT = 2
comptime MF_REL_GAP = 3
comptime MF_INT_TOL = 4
comptime MF_LEN = 5


@always_inline
def _mi_integer(g: D64) -> Bool:
    """Whether integrality word `g` asks for an integer value (1 and 3)."""
    return g == MI_INTEGER or g == MI_SEMI_INTEGER


@always_inline
def _mi_semi_low(g: D64, lb: D64) -> D64:
    """The positive lower bound l of a semi-continuous (2) or semi-integer (3, rounded up) variable, whose allowed
    values are 0 and [l, ub]; 0 for every other variable (no gap to branch on)."""
    if g != MI_SEMI and g != MI_SEMI_INTEGER:
        return D64_ZERO
    if not _finite(lb):
        return D64_ZERO
    var low = lb
    if g == MI_SEMI_INTEGER:
        low = dneg(dfloor(dneg(low)))
    if dgt(low, D64_ZERO):
        return low
    return D64_ZERO


@always_inline
def opt_milp_scratch(n: Int, mub: Int, meq: Int, depth: Int) -> Int:
    """UInt64 words of one problem: the dual simplex body's, the caller's lower bounds, the integrality words and the
    incumbent (3 n), the stack's saved bounds and the two children's bounds (4 a branching), the state's words."""
    return opt_dual_simplex_scratch(n, mub, meq) + 3 * n + 4 * depth + MF_LEN


@always_inline
def opt_milp_iscratch(n: Int, mub: Int, meq: Int, depth: Int) -> Int:
    """Int32 words of one problem: the dual simplex body's, the stack's variable and state (2 a branching), the
    state's words."""
    return opt_dual_simplex_iscratch(n, mub, meq) + 2 * depth + MI_ST_LEN


@fieldwise_init
struct MiLayout(ImplicitlyCopyable, Movable):
    """The offsets of the search's words behind the dual simplex body's (Int words only)."""
    var glb: Int    # the caller's lower bounds (B1 and B3 read a semi variable's)
    var gig: Int    # the integrality words
    var inc: Int    # the incumbent
    var slo: Int    # the stack: the bounds saved, the lower child's upper bound, the upper child's lower bound
    var shi: Int
    var sdn: Int
    var sup: Int
    var fl: Int
    var isvar: Int
    var isstate: Int
    var ist: Int


@always_inline
def mi_layout(n: Int, mub: Int, meq: Int, depth: Int) -> MiLayout:
    var glb = opt_dual_simplex_scratch(n, mub, meq)
    var slo = glb + 3 * n
    var isvar = opt_dual_simplex_iscratch(n, mub, meq)
    return MiLayout(glb, glb + n, glb + 2 * n, slo, slo + depth, slo + 2 * depth, slo + 3 * depth, slo + 4 * depth,
                    isvar, isvar + depth, isvar + 2 * depth)


@always_inline
def mi_load_column(D: DsLayout, M: MiLayout, ws: PW, j: Int, cb: PW, lbb: PW, ubb: PW, ig: PW):
    """Variable j's cost, bounds and integrality into the problem's words (the node's bounds begin as the caller's)."""
    ds_load_column(D, ws, j, cb, lbb, ubb)
    ws[unsafe_offset=M.glb + j] = lbb[unsafe_offset=j]
    ws[unsafe_offset=M.gig + j] = ig[unsafe_offset=j]


@always_inline
def mi_open_cell(M: MiLayout, ws: PW, wi: PI, nodes_max: Int, depth_max: Int, relgap: D64, itol: D64):
    """Before the root's bounds: the search's limits and tolerances, nothing found yet."""
    wi[unsafe_offset=M.ist + MI_STATUS] = Int32(-1)
    wi[unsafe_offset=M.ist + MI_HAVE] = Int32(0)
    wi[unsafe_offset=M.ist + MI_NODES] = Int32(0)
    wi[unsafe_offset=M.ist + MI_DEPTH] = Int32(0)
    wi[unsafe_offset=M.ist + MI_NIT] = Int32(0)
    wi[unsafe_offset=M.ist + MI_NODES_MAX] = Int32(nodes_max)
    wi[unsafe_offset=M.ist + MI_DEPTH_MAX] = Int32(depth_max)
    wi[unsafe_offset=M.ist + MI_ROOT_BAD] = Int32(0)
    ws[unsafe_offset=M.fl + MF_BEST] = D64_INF
    ws[unsafe_offset=M.fl + MF_LOWER] = D64_INF
    ws[unsafe_offset=M.fl + MF_ROOT] = D64_NAN
    ws[unsafe_offset=M.fl + MF_REL_GAP] = relgap
    ws[unsafe_offset=M.fl + MF_INT_TOL] = itol


@always_inline
def mi_root_cell(D: DsLayout, M: MiLayout, ws: PW, wi: PI, j: Int):
    """B1: variable j's bounds at the root, in the solve's words."""
    var lo = ws[unsafe_offset=D.clo + j]
    var hi = ws[unsafe_offset=D.chi + j]
    var g = ws[unsafe_offset=M.gig + j]
    if _mi_integer(g):
        if _finite(lo):
            lo = dneg(dfloor(dneg(lo)))
        if _finite(hi):
            hi = dfloor(hi)
    var gap_low = _mi_semi_low(g, ws[unsafe_offset=M.glb + j])
    if dgt(gap_low, D64_ZERO):
        # 0 or [gap_low, hi]: the relaxation is [0, hi]; with no value at or above gap_low only 0 is left
        lo = D64_ZERO
        if dgt(gap_low, hi):
            hi = D64_ZERO
    elif _mi_integer(g) and dgt(lo, hi):
        wi[unsafe_offset=M.ist + MI_ROOT_BAD] = Int32(1)  # (only 1 is ever stored)
    ws[unsafe_offset=D.clo + j] = lo
    ws[unsafe_offset=D.chi + j] = hi


@always_inline
def mi_begin_cell(M: MiLayout, wi: PI):
    """After the root's bounds: a variable with no integer between its bounds ends the search before its first node."""
    if wi[unsafe_offset=M.ist + MI_ROOT_BAD] != Int32(0):
        wi[unsafe_offset=M.ist + MI_STATUS] = Int32(LP_INFEASIBLE)


@always_inline
def _mi_x(L: SxLayout, D: DsLayout, ws: PW, wi: PI, j: Int) -> D64:
    """Variable j's value at the node just solved (not canonical: the search's own arithmetic reads it)."""
    var r = Int(wi[unsafe_offset=D.ipos + j])
    if r >= 0:
        return ws[unsafe_offset=L.xb + r]
    return ws[unsafe_offset=D.xv + j]


@always_inline
def mi_node_cell(L: SxLayout, D: DsLayout, M: MiLayout, ws: PW, wi: PI, st: Int):
    """What follows a node's solve, which ended `st` (`ds_solve`'s answer): B3 to B7, and the next node's bounds in
    the solve's words. One cell: the walk over the path is a chain, and its passes over the variables are folds in
    their own order."""
    var n = D.n
    var st_at = M.ist
    var depth_max = Int(wi[unsafe_offset=st_at + MI_DEPTH_MAX])
    var itol = ws[unsafe_offset=M.fl + MF_INT_TOL]
    var relgap = ws[unsafe_offset=M.fl + MF_REL_GAP]
    var status = -1
    var have = wi[unsafe_offset=st_at + MI_HAVE] != Int32(0)
    var best = ws[unsafe_offset=M.fl + MF_BEST]
    var depth = Int(wi[unsafe_offset=st_at + MI_DEPTH])
    var nodes = Int(wi[unsafe_offset=st_at + MI_NODES]) + 1
    wi[unsafe_offset=st_at + MI_NIT] = Int32(Int(wi[unsafe_offset=st_at + MI_NIT]) + _dst(D, wi, DS_NIT))
    if True:  # (one level in: these lines keep the form the fault arm w747_milp_no_branching.patch names)
        var prune = True
        if st == LP_ITERATION_LIMIT or st == LP_UNBOUNDED or st == LP_NUMERICAL:
            status = st  # (a node lost to rounding is not an infeasible one: the search says so and ends)
        elif st == 0:
            # the node's value and B3's variable, one pass
            var obj = D64_ZERO
            var bj = -1
            var bdist = itol
            var bdown = D64_ZERO
            var bup = D64_ZERO
            var bnear = True
            for j in range(n):  # native data loop (over the variables, ascending)
                var x = _mi_x(L, D, ws, wi, j)
                obj = dadd(obj, dmul(ws[unsafe_offset=D.cc0 + j], x))
                var g = ws[unsafe_offset=M.gig + j]
                if g != D64_ZERO:
                    # the two allowed neighbours of x: 0 and the gap's top inside a semi variable's gap, else the
                    # integers around it
                    var down = D64_ZERO
                    var up = D64_ZERO
                    var two_sided = False
                    var gap_low = _mi_semi_low(g, ws[unsafe_offset=M.glb + j])
                    if dgt(gap_low, D64_ZERO) and dlt(x, gap_low):
                        up = gap_low
                        two_sided = True
                    elif _mi_integer(g):
                        down = dfloor(x)
                        up = dadd(down, D64_ONE)
                        two_sided = True
                    if two_sided:
                        var below = dsub(x, down)
                        var above = dsub(up, x)
                        var dist = dmin(below, above)
                        if dgt(dist, bdist):
                            bj = j
                            bdist = dist
                            bdown = down
                            bup = up
                            bnear = dle(below, above)
            if nodes == 1:
                ws[unsafe_offset=M.fl + MF_ROOT] = obj
            if have and not dlt(obj, dsub(best, dmul(relgap, dabs(best)))):
                ws[unsafe_offset=M.fl + MF_LOWER] = dmin(ws[unsafe_offset=M.fl + MF_LOWER], obj)  # B5
            elif bj < 0:
                # B6: the incumbent
                for j in range(n):  # native data loop (over the variables)
                    var x = _mi_x(L, D, ws, wi, j)
                    var g = ws[unsafe_offset=M.gig + j]
                    if g != D64_ZERO:
                        var gap_low = _mi_semi_low(g, ws[unsafe_offset=M.glb + j])
                        if dgt(gap_low, D64_ZERO) and dlt(x, gap_low):
                            if dle(x, dsub(gap_low, x)):
                                x = D64_ZERO
                            else:
                                x = gap_low
                        elif _mi_integer(g):
                            x = dfloor(dadd(x, D64_HALF))
                    ws[unsafe_offset=M.inc + j] = x
                ws[unsafe_offset=M.fl + MF_BEST] = obj
                have = True
            elif depth >= depth_max:
                status = LP_ITERATION_LIMIT
            else:
                # B4: the nearer child now, the other on the stack
                wi[unsafe_offset=M.isvar + depth] = Int32(bj)
                ws[unsafe_offset=M.slo + depth] = ws[unsafe_offset=D.clo + bj]
                ws[unsafe_offset=M.shi + depth] = ws[unsafe_offset=D.chi + bj]
                ws[unsafe_offset=M.sdn + depth] = bdown
                ws[unsafe_offset=M.sup + depth] = bup
                if bnear:
                    wi[unsafe_offset=M.isstate + depth] = Int32(0)
                    ws[unsafe_offset=D.chi + bj] = bdown
                else:
                    wi[unsafe_offset=M.isstate + depth] = Int32(1)
                    ws[unsafe_offset=D.clo + bj] = bup
                depth += 1
                prune = False
        if status < 0 and prune:
            # back to the deepest branching whose other child is not yet taken
            var found = False
            while depth > 0 and not found:  # native data loop (over the path, deepest first)
                var t = depth - 1
                var j = Int(wi[unsafe_offset=M.isvar + t])
                var side = Int(wi[unsafe_offset=M.isstate + t])
                ws[unsafe_offset=D.clo + j] = ws[unsafe_offset=M.slo + t]
                ws[unsafe_offset=D.chi + j] = ws[unsafe_offset=M.shi + t]
                if side == 0:
                    ws[unsafe_offset=D.clo + j] = ws[unsafe_offset=M.sup + t]
                    wi[unsafe_offset=M.isstate + t] = Int32(2)
                    found = True
                elif side == 1:
                    ws[unsafe_offset=D.chi + j] = ws[unsafe_offset=M.sdn + t]
                    wi[unsafe_offset=M.isstate + t] = Int32(2)
                    found = True
                else:
                    depth -= 1
            if not found:
                status = 0 if have else LP_INFEASIBLE
        if status < 0 and nodes >= Int(wi[unsafe_offset=st_at + MI_NODES_MAX]):
            status = LP_ITERATION_LIMIT
    wi[unsafe_offset=st_at + MI_STATUS] = Int32(status)
    wi[unsafe_offset=st_at + MI_HAVE] = Int32(1) if have else Int32(0)
    wi[unsafe_offset=st_at + MI_NODES] = Int32(nodes)
    wi[unsafe_offset=st_at + MI_DEPTH] = Int32(depth)


@always_inline
def mi_x_cell(L: SxLayout, D: DsLayout, M: MiLayout, ws: PW, wi: PI, j: Int) -> D64:
    """x_j of the answer: the incumbent's, else the last node's point (NaN when no node was solved)."""
    if wi[unsafe_offset=M.ist + MI_HAVE] != Int32(0):
        return dcanon(ws[unsafe_offset=M.inc + j])
    if wi[unsafe_offset=M.ist + MI_NODES] == Int32(0):
        return D64_NAN
    return ds_point_cell(L, D, ws, wi, j)


@always_inline
def mi_figures(M: MiLayout, ws: PW, wi: PI, mut bound: D64, mut gap: D64):
    """The dual bound and the relative gap the info row reports (module note)."""
    bound = D64_NAN
    gap = D64_NAN
    if wi[unsafe_offset=M.ist + MI_HAVE] != Int32(0):
        var best = ws[unsafe_offset=M.fl + MF_BEST]
        bound = ws[unsafe_offset=M.fl + MF_ROOT]
        if wi[unsafe_offset=M.ist + MI_STATUS] == Int32(0):
            bound = dmin(best, ws[unsafe_offset=M.fl + MF_LOWER])
        gap = D64_ZERO
        if not deq(best, bound):
            gap = ddiv(dabs(dsub(best, bound)), dabs(best))


@always_inline
def mi_publish(M: MiLayout, ws: PW, wi: PI, n: Int, mub: Int, meq: Int, cb: PW, aubb: PW, bubb: PW, aeqb: PW,
               beqb: PW, lbb: PW, ubb: PW, xob: PW, db: PW, bnd: PW, ib: PW):
    """The answer's rows and info row from x (`mi_x_cell` wrote it): no marginals (every one NaN)."""
    var m = mub + meq
    for i in range(m):  # native data loop (over the constraint rows): no marginals
        db[unsafe_offset=i] = D64_NAN
    var bound = D64_NAN
    var gap = D64_NAN
    mi_figures(M, ws, wi, bound, gap)
    lp64_publish(Int(wi[unsafe_offset=M.ist + MI_STATUS]), Int(wi[unsafe_offset=M.ist + MI_NIT]), D64_ZERO, bound, gap,
                 LP_SOLVER_MILP, n, mub, meq, cb, aubb, bubb, aeqb, beqb, lbb, ubb, xob, db, bnd, ib)
    ib[unsafe_offset=LI_RESTARTS] = dfrom_int(Int(wi[unsafe_offset=M.ist + MI_NODES]))
    for j in range(n):  # native data loop (over the variables): no bound marginals either
        bnd[unsafe_offset=2 * n + j] = D64_NAN
        bnd[unsafe_offset=3 * n + j] = D64_NAN


@always_inline
def opt_milp_one[PAR: Bool](bidx: Int, c_in: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, ig: PW, xo: PW,
                            dual: PW, info: PW, pw: PI, pf: PW, ws: PW, wi: PI):
    """Problem `bidx` of the batch (the plan words `pw`, WW_LEN of them; `pf` the four float words, GF_LEN; `ig`
    the n integrality words every problem shares: scipy's 0 to 3 as float64 words); writes x_out[bidx], dual_out[bidx]
    and info[bidx]. `ws` / `wi` are this problem's own workspace slices. `PAR`: a node's stages across the host's
    workers (one large problem on the host)."""
    var n = Int(pw[unsafe_offset=SW_N])
    var mub = Int(pw[unsafe_offset=SW_MUB])
    var meq = Int(pw[unsafe_offset=SW_MEQ])
    var maxiter = Int(pw[unsafe_offset=SW_MAX_ITER])
    var depth_max = Int(pw[unsafe_offset=WW_DEPTH])
    var cb = c_in.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SC]))
    var aubb = aub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SAUB]))
    var bubb = bub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SBUB]))
    var aeqb = aeq.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SAEQ]))
    var beqb = beq.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SBEQ]))
    var lbb = lb.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SL]))
    var ubb = ub.unsafe_offset(bidx * Int(pw[unsafe_offset=SW_SU]))
    var xob = xo.unsafe_offset(bidx * n)
    var m = mub + meq
    var db = dual.unsafe_offset(bidx * 2 * m)
    var ib = info.unsafe_offset(bidx * LI_LEN)
    var L = _layout_at(0, m, n)
    var D = ds_layout(L, 0, n, mub, m)
    var M = mi_layout(n, mub, meq, depth_max)
    ds_load(L, ws, n, mub, m, aubb, bubb, aeqb, beqb)
    for j in range(n):  # native data loop (over the variables)
        mi_load_column(D, M, ws, j, cb, lbb, ubb, ig)
    ds_tolerances(D, ws, pf[unsafe_offset=SF_TOL], pf[unsafe_offset=SF_PRIMAL])
    mi_open_cell(M, ws, wi, Int(pw[unsafe_offset=WW_NODES]), depth_max, pf[unsafe_offset=GF_REL_GAP], pf[unsafe_offset=GF_INT_TOL])
    for j in range(n):  # native data loop (over the variables): B1
        mi_root_cell(D, M, ws, wi, j)
    mi_begin_cell(M, wi)
    while wi[unsafe_offset=M.ist + MI_STATUS] < Int32(0):  # native data loop (over the nodes of the search, at most nodes_max)
        var pivots = 0  # B7: the pivot limit is a node's own
        var st = ds_solve[PAR](L, D, ws, wi, maxiter, pivots)
        mi_node_cell(L, D, M, ws, wi, st)
    for j in range(n):  # native data loop (over the variables)
        xob[unsafe_offset=j] = mi_x_cell(L, D, M, ws, wi, j)
    mi_publish(M, ws, wi, n, mub, meq, cb, aubb, bubb, aeqb, beqb, lbb, ubb, xob, db,
               dual.unsafe_offset(Int(pw[unsafe_offset=SW_BATCH]) * 2 * m).unsafe_offset(bidx * 4 * n), ib)


@always_inline
def opt_milp_problem(bidx: Int, c_in: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, ig: PW, xo: PW,
                     dual: PW, info: PW, pw: PI, pf: PW, ws: PW, wi: PI):
    """`opt_milp_one`, every stage in the calling thread: what a device thread and a host task of a batch run."""
    opt_milp_one[False](bidx, c_in, aub, bub, aeq, beq, lb, ub, ig, xo, dual, info, pw, pf, ws, wi)
