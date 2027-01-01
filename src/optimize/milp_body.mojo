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
from std.sys import is_defined
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, dadd, dsub, dmul, ddiv, dlt, dle, dgt, deq, dneg,
    dabs, dmin, dfloor, dcanon, dfrom_int,
)
from optimize.simplex_body import VI, VW, SxLayout, _layout_at, _finite, lp64_publish, lp_slice
from optimize.dual_simplex_body import (
    DS_KEPT, DS_NIT, DsLayout, _dst, opt_dual_simplex_scratch, opt_dual_simplex_iscratch, ds_layout, ds_load, ds_load_column,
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
#: OWED A/B (lane w1441; w1356 9): -D MOJOLEARN_OPTIMIZE_FAST_MILP_BASIS_KEPT, default off. B2 otherwise: a node begins with the basis
#: the node before it ended with, whose reduced costs the changed bound leaves as they are, so a child takes the few pivots that
#: bound asks for. BITS CHANGE, on every column alike: among equally good vertices another may be found, and the nodes' order with
#: it; a node then carries the rounding of the ones before it, which D5's count, going on from node to node, bounds. Nothing was run
comptime MILP_BASIS_KEPT = is_defined["MOJOLEARN_OPTIMIZE_FAST_MILP_BASIS_KEPT"]()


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
def mi_load_column(D: DsLayout, M: MiLayout, ws: VW, j: Int, cb: VW, lbb: VW, ubb: VW, ig: VW):
    """Variable j's cost, bounds and integrality into the problem's words (the node's bounds begin as the caller's)."""
    ds_load_column(D, ws, j, cb, lbb, ubb)
    ws[M.glb + j] = lbb[j]
    ws[M.gig + j] = ig[j]


@always_inline
def mi_open_cell(M: MiLayout, ws: VW, wi: VI, nodes_max: Int, depth_max: Int, relgap: D64, itol: D64):
    """Before the root's bounds: the search's limits and tolerances, nothing found yet."""
    wi[M.ist + MI_STATUS] = Int32(-1)
    wi[M.ist + MI_HAVE] = Int32(0)
    wi[M.ist + MI_NODES] = Int32(0)
    wi[M.ist + MI_DEPTH] = Int32(0)
    wi[M.ist + MI_NIT] = Int32(0)
    wi[M.ist + MI_NODES_MAX] = Int32(nodes_max)
    wi[M.ist + MI_DEPTH_MAX] = Int32(depth_max)
    wi[M.ist + MI_ROOT_BAD] = Int32(0)
    ws[M.fl + MF_BEST] = D64_INF
    ws[M.fl + MF_LOWER] = D64_INF
    ws[M.fl + MF_ROOT] = D64_NAN
    ws[M.fl + MF_REL_GAP] = relgap
    ws[M.fl + MF_INT_TOL] = itol


@always_inline
def mi_root_cell(D: DsLayout, M: MiLayout, ws: VW, wi: VI, j: Int):
    """B1: variable j's bounds at the root, in the solve's words."""
    var lo = ws[D.clo + j]
    var hi = ws[D.chi + j]
    var g = ws[M.gig + j]
    if _mi_integer(g):
        if _finite(lo):
            lo = dneg(dfloor(dneg(lo)))
        if _finite(hi):
            hi = dfloor(hi)
    var gap_low = _mi_semi_low(g, ws[M.glb + j])
    if dgt(gap_low, D64_ZERO):
        # 0 or [gap_low, hi]: the relaxation is [0, hi]; with no value at or above gap_low only 0 is left
        lo = D64_ZERO
        if dgt(gap_low, hi):
            hi = D64_ZERO
    elif _mi_integer(g) and dgt(lo, hi):
        wi[M.ist + MI_ROOT_BAD] = Int32(1)  # (only 1 is ever stored)
    ws[D.clo + j] = lo
    ws[D.chi + j] = hi


@always_inline
def mi_kept(nodes: Int) -> Int:
    """`ds_solve`'s `kept` for the node after `nodes` solved ones."""
    comptime if MILP_BASIS_KEPT:
        return DS_KEPT if nodes > 0 else 0
    else:
        return 0


@always_inline
def mi_begin_cell(M: MiLayout, wi: VI):
    """After the root's bounds: a variable with no integer between its bounds ends the search before its first node."""
    if wi[M.ist + MI_ROOT_BAD] != Int32(0):
        wi[M.ist + MI_STATUS] = Int32(LP_INFEASIBLE)


@always_inline
def _mi_x(L: SxLayout, D: DsLayout, ws: VW, wi: VI, j: Int) -> D64:
    """Variable j's value at the node just solved (not canonical: the search's own arithmetic reads it)."""
    var r = Int(wi[D.ipos + j])
    if r >= 0:
        return ws[L.xb + r]
    return ws[D.xv + j]


@always_inline
def mi_node_cell(L: SxLayout, D: DsLayout, M: MiLayout, ws: VW, wi: VI, st: Int):
    """What follows a node's solve, which ended `st` (`ds_solve`'s answer): B3 to B7, and the next node's bounds in
    the solve's words. One cell: the walk over the path is a chain, and its passes over the variables are folds in
    their own order."""
    var n = D.n
    var st_at = M.ist
    var depth_max = Int(wi[st_at + MI_DEPTH_MAX])
    var itol = ws[M.fl + MF_INT_TOL]
    var relgap = ws[M.fl + MF_REL_GAP]
    var status = -1
    var have = wi[st_at + MI_HAVE] != Int32(0)
    var best = ws[M.fl + MF_BEST]
    var depth = Int(wi[st_at + MI_DEPTH])
    var nodes = Int(wi[st_at + MI_NODES]) + 1
    wi[st_at + MI_NIT] = Int32(Int(wi[st_at + MI_NIT]) + _dst(D, wi, DS_NIT))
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
                obj = dadd(obj, dmul(ws[D.cc0 + j], x))
                var g = ws[M.gig + j]
                if g != D64_ZERO:
                    # the two allowed neighbours of x: 0 and the gap's top inside a semi variable's gap, else the
                    # integers around it
                    var down = D64_ZERO
                    var up = D64_ZERO
                    var two_sided = False
                    var gap_low = _mi_semi_low(g, ws[M.glb + j])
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
                ws[M.fl + MF_ROOT] = obj
            if have and not dlt(obj, dsub(best, dmul(relgap, dabs(best)))):
                ws[M.fl + MF_LOWER] = dmin(ws[M.fl + MF_LOWER], obj)  # B5
            elif bj < 0:
                # B6: the incumbent
                for j in range(n):  # native data loop (over the variables)
                    var x = _mi_x(L, D, ws, wi, j)
                    var g = ws[M.gig + j]
                    if g != D64_ZERO:
                        var gap_low = _mi_semi_low(g, ws[M.glb + j])
                        if dgt(gap_low, D64_ZERO) and dlt(x, gap_low):
                            if dle(x, dsub(gap_low, x)):
                                x = D64_ZERO
                            else:
                                x = gap_low
                        elif _mi_integer(g):
                            x = dfloor(dadd(x, D64_HALF))
                    ws[M.inc + j] = x
                ws[M.fl + MF_BEST] = obj
                have = True
            elif depth >= depth_max:
                status = LP_ITERATION_LIMIT
            else:
                # B4: the nearer child now, the other on the stack
                wi[M.isvar + depth] = Int32(bj)
                ws[M.slo + depth] = ws[D.clo + bj]
                ws[M.shi + depth] = ws[D.chi + bj]
                ws[M.sdn + depth] = bdown
                ws[M.sup + depth] = bup
                if bnear:
                    wi[M.isstate + depth] = Int32(0)
                    ws[D.chi + bj] = bdown
                else:
                    wi[M.isstate + depth] = Int32(1)
                    ws[D.clo + bj] = bup
                depth += 1
                prune = False
        if status < 0 and prune:
            # back to the deepest branching whose other child is not yet taken
            var found = False
            while depth > 0 and not found:  # native data loop (over the path, deepest first)
                var t = depth - 1
                var j = Int(wi[M.isvar + t])
                var side = Int(wi[M.isstate + t])
                ws[D.clo + j] = ws[M.slo + t]
                ws[D.chi + j] = ws[M.shi + t]
                if side == 0:
                    ws[D.clo + j] = ws[M.sup + t]
                    wi[M.isstate + t] = Int32(2)
                    found = True
                elif side == 1:
                    ws[D.chi + j] = ws[M.sdn + t]
                    wi[M.isstate + t] = Int32(2)
                    found = True
                else:
                    depth -= 1
            if not found:
                status = 0 if have else LP_INFEASIBLE
        if status < 0 and nodes >= Int(wi[st_at + MI_NODES_MAX]):
            status = LP_ITERATION_LIMIT
    wi[st_at + MI_STATUS] = Int32(status)
    wi[st_at + MI_HAVE] = Int32(1) if have else Int32(0)
    wi[st_at + MI_NODES] = Int32(nodes)
    wi[st_at + MI_DEPTH] = Int32(depth)


@always_inline
def mi_x_cell(L: SxLayout, D: DsLayout, M: MiLayout, ws: VW, wi: VI, j: Int) -> D64:
    """x_j of the answer: the incumbent's, else the last node's point (NaN when no node was solved)."""
    if wi[M.ist + MI_HAVE] != Int32(0):
        return dcanon(ws[M.inc + j])
    if wi[M.ist + MI_NODES] == Int32(0):
        return D64_NAN
    return ds_point_cell(L, D, ws, wi, j)


@always_inline
def mi_figures(M: MiLayout, ws: VW, wi: VI, mut bound: D64, mut gap: D64):
    """The dual bound and the relative gap the info row reports (module note)."""
    bound = D64_NAN
    gap = D64_NAN
    if wi[M.ist + MI_HAVE] != Int32(0):
        var best = ws[M.fl + MF_BEST]
        bound = ws[M.fl + MF_ROOT]
        if wi[M.ist + MI_STATUS] == Int32(0):
            bound = dmin(best, ws[M.fl + MF_LOWER])
        gap = D64_ZERO
        if not deq(best, bound):
            gap = ddiv(dabs(dsub(best, bound)), dabs(best))


@always_inline
def mi_publish(M: MiLayout, ws: VW, wi: VI, n: Int, mub: Int, meq: Int, cb: VW, aubb: VW, bubb: VW, aeqb: VW,
               beqb: VW, lbb: VW, ubb: VW, xob: VW, db: VW, bnd: VW, ib: VW):
    """The answer's rows and info row from x (`mi_x_cell` wrote it): no marginals (every one NaN)."""
    var m = mub + meq
    for i in range(m):  # native data loop (over the constraint rows): no marginals
        db[i] = D64_NAN
    var bound = D64_NAN
    var gap = D64_NAN
    mi_figures(M, ws, wi, bound, gap)
    lp64_publish(Int(wi[M.ist + MI_STATUS]), Int(wi[M.ist + MI_NIT]), D64_ZERO, bound, gap,
                 LP_SOLVER_MILP, n, mub, meq, cb, aubb, bubb, aeqb, beqb, lbb, ubb, xob, db, bnd, ib)
    ib[LI_RESTARTS] = dfrom_int(Int(wi[M.ist + MI_NODES]))
    for j in range(n):  # native data loop (over the variables): no bound marginals either
        bnd[2 * n + j] = D64_NAN
        bnd[3 * n + j] = D64_NAN


@always_inline
def opt_milp_one[PAR: Bool](bidx: Int, c_in: VW, aub: VW, bub: VW, aeq: VW, beq: VW, lb: VW, ub: VW, ig: VW, xo: VW,
                            dual: VW, info: VW, pw: VI, pf: VW, ws: VW, wi: VI):
    """Problem `bidx` of the batch (the plan words `pw`, WW_LEN of them; `pf` the four float words, GF_LEN; `ig`
    the n integrality words every problem shares: scipy's 0 to 3 as float64 words); writes x_out[bidx], dual_out[bidx]
    and info[bidx]. `ws` / `wi` are this problem's own workspace slices. `PAR`: a node's stages across the host's
    workers (one large problem on the host)."""
    var n = Int(pw[SW_N])
    var mub = Int(pw[SW_MUB])
    var meq = Int(pw[SW_MEQ])
    var maxiter = Int(pw[SW_MAX_ITER])
    var depth_max = Int(pw[WW_DEPTH])
    var cb = lp_slice(c_in, pw, bidx, SW_SC)
    var aubb = lp_slice(aub, pw, bidx, SW_SAUB)
    var bubb = lp_slice(bub, pw, bidx, SW_SBUB)
    var aeqb = lp_slice(aeq, pw, bidx, SW_SAEQ)
    var beqb = lp_slice(beq, pw, bidx, SW_SBEQ)
    var lbb = lp_slice(lb, pw, bidx, SW_SL)
    var ubb = lp_slice(ub, pw, bidx, SW_SU)
    var xob = xo.words_from(bidx * n)
    var m = mub + meq
    var db = dual.words_from(bidx * 2 * m)
    var ib = info.words_from(bidx * LI_LEN)
    var L = _layout_at(0, m, n)
    var D = ds_layout(L, 0, n, mub, m)
    var M = mi_layout(n, mub, meq, depth_max)
    ds_load(L, ws, n, mub, m, aubb, bubb, aeqb, beqb)
    for j in range(n):  # native data loop (over the variables)
        mi_load_column(D, M, ws, j, cb, lbb, ubb, ig)
    ds_tolerances(D, ws, pf[SF_TOL], pf[SF_PRIMAL])
    mi_open_cell(M, ws, wi, Int(pw[WW_NODES]), depth_max, pf[GF_REL_GAP], pf[GF_INT_TOL])
    for j in range(n):  # native data loop (over the variables): B1
        mi_root_cell(D, M, ws, wi, j)
    mi_begin_cell(M, wi)
    while wi[M.ist + MI_STATUS] < Int32(0):  # native data loop (over the nodes of the search, at most nodes_max)
        var pivots = 0  # B7: the pivot limit is a node's own
        var st = ds_solve[PAR](L, D, ws, wi, maxiter, pivots, mi_kept(Int(wi[M.ist + MI_NODES])))
        mi_node_cell(L, D, M, ws, wi, st)
    for j in range(n):  # native data loop (over the variables)
        xob[j] = mi_x_cell(L, D, M, ws, wi, j)
    mi_publish(M, ws, wi, n, mub, meq, cb, aubb, bubb, aeqb, beqb, lbb, ubb, xob, db,
               dual.words_from(Int(pw[SW_BATCH]) * 2 * m).words_from(bidx * 4 * n), ib)


@always_inline
def opt_milp_problem(bidx: Int, c_in: VW, aub: VW, bub: VW, aeq: VW, beq: VW, lb: VW, ub: VW, ig: VW, xo: VW,
                     dual: VW, info: VW, pw: VI, pf: VW, ws: VW, wi: VI):
    """`opt_milp_one`, every stage in the calling thread: what a device thread and a host task of a batch run."""
    opt_milp_one[False](bidx, c_in, aub, bub, aeq, beq, lb, ub, ig, xo, dual, info, pw, pf, ws, wi)
