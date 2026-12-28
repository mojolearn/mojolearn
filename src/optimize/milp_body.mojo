# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of an INTEGER linear program (lane w747, 2026-12-23: scipy.optimize.linprog's `integrality` with
method='highs'): BRANCH AND BOUND over the dual simplex body (optimize/dual_simplex_body.mojo `ds_solve`, called, not
copied). The device kernel (optimize/device.mojo `opt_milp_kernel`, one thread per problem of a batch) and the host
column (optimize/host/host.mojo) both call `opt_milp_problem`, so the two columns compute the same words. A search
tree is walked one node after another, each decided by the last: the parallel unit is the PROBLEM.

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
a node's relaxation is unbounded.

WHAT IS PUBLISHED: x, the residuals, fun and the info row (LI_RESTARTS the nodes solved, LI_DUA the dual bound: the
least of the incumbent's value and the values B5 pruned, or the root's value under a limit; LI_GAP |fun - bound| /
|fun|; LI_ITER the pivots of every node). An integer program has no marginals: every marginal is NaN.

THE WORKSPACE. The dual simplex body's two slices, then the node's bounds and the incumbent (n words each) and the
path's stack (four words and two ints a branching). No allocation, no launch, no Python.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, dadd, dsub, dmul, ddiv, dlt, dle, dgt, deq, dneg,
    dabs, dmin, dfloor, dcanon, dfrom_int,
)
from optimize.simplex_body import PI
from optimize.simplex_body import PW, _layout, _finite, lp64_publish
from optimize.dual_simplex_body import (
    opt_dual_simplex_scratch, opt_dual_simplex_iscratch, ds_layout_extra, ds_load, ds_solve, ds_point,
)
from optimize.words import LI_LEN, LI_RESTARTS, LP_ITERATION_LIMIT, LP_INFEASIBLE, LP_UNBOUNDED, LP_SOLVER_MILP
from optimize.words import SW_N, SW_MUB, SW_MEQ, SW_BATCH, SW_MAX_ITER, SW_SC, SW_SAUB, SW_SBUB, SW_SAEQ, SW_SBEQ
from optimize.words import SW_SL, SW_SU, SF_TOL, SF_PRIMAL, WW_NODES, WW_DEPTH, GF_REL_GAP, GF_INT_TOL


#: integrality's values as the float64 words the entry writes (scipy's 1, 2, 3; 0 is the zero word): compared as words
comptime MI_INTEGER = D64_ONE
comptime MI_SEMI = D64_TWO
comptime MI_SEMI_INTEGER = UInt64(0x4008000000000000)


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
    """UInt64 words of one problem: the dual simplex body's, the node's bounds and the incumbent (3 n), the stack's
    saved bounds and the two children's bounds (4 a branching)."""
    return opt_dual_simplex_scratch(n, mub, meq) + 3 * n + 4 * depth


@always_inline
def opt_milp_iscratch(n: Int, mub: Int, meq: Int, depth: Int) -> Int:
    """Int32 words of one problem: the dual simplex body's, the stack's variable and state (2 a branching)."""
    return opt_dual_simplex_iscratch(n, mub, meq) + 2 * depth


@always_inline
def opt_milp_problem(bidx: Int, c_in: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, ig: PW, xo: PW,
                     dual: PW, info: PW, pw: PI, pf: PW, ws: PW, wi: PI):
    """Problem `bidx` of the batch (the plan words `pw`, WW_LEN of them; `pf` the four float words, GF_LEN; `ig`
    the n integrality words every problem shares: scipy's 0 to 3 as float64 words); writes x_out[bidx], dual_out[bidx]
    and info[bidx]. `ws` / `wi` are this problem's own workspace slices."""
    var n = Int(pw[unsafe_offset=SW_N])
    var mub = Int(pw[unsafe_offset=SW_MUB])
    var meq = Int(pw[unsafe_offset=SW_MEQ])
    var maxiter = Int(pw[unsafe_offset=SW_MAX_ITER])
    var nodes_max = Int(pw[unsafe_offset=WW_NODES])
    var depth_max = Int(pw[unsafe_offset=WW_DEPTH])
    var tol = pf[unsafe_offset=SF_TOL]
    var tolp = pf[unsafe_offset=SF_PRIMAL]
    var relgap = pf[unsafe_offset=GF_REL_GAP]
    var itol = pf[unsafe_offset=GF_INT_TOL]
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
    var L = _layout(m, n)
    var D = ds_layout_extra(L, n, m)
    var basis = wi
    var pos = wi.unsafe_offset(m)
    var nlo = ws.unsafe_offset(opt_dual_simplex_scratch(n, mub, meq))
    var nhi = nlo.unsafe_offset(n)
    var inc = nhi.unsafe_offset(n)
    var slo = inc.unsafe_offset(n)
    var shi = slo.unsafe_offset(depth_max)
    var sdn = shi.unsafe_offset(depth_max)  # the lower child's upper bound
    var sup = sdn.unsafe_offset(depth_max)  # the upper child's lower bound
    var svar = wi.unsafe_offset(opt_dual_simplex_iscratch(n, mub, meq))
    var sstate = svar.unsafe_offset(depth_max)
    ds_load(L, ws, n, mub, m, aubb, bubb, aeqb, beqb)
    # B1: the root's bounds
    var status = -1
    for j in range(n):  # native data loop (over the variables)
        var lo = lbb[unsafe_offset=j]
        var hi = ubb[unsafe_offset=j]
        var g = ig[unsafe_offset=j]
        if _mi_integer(g):
            if _finite(lo):
                lo = dneg(dfloor(dneg(lo)))
            if _finite(hi):
                hi = dfloor(hi)
        var gap_low = _mi_semi_low(g, lbb[unsafe_offset=j])
        if dgt(gap_low, D64_ZERO):
            # 0 or [gap_low, hi]: the relaxation is [0, hi]; with no value at or above gap_low only 0 is left
            lo = D64_ZERO
            if dgt(gap_low, hi):
                hi = D64_ZERO
        elif _mi_integer(g) and dgt(lo, hi):
            status = LP_INFEASIBLE
        nlo[unsafe_offset=j] = lo
        nhi[unsafe_offset=j] = hi
    var have = False
    var best = D64_INF
    var lower = D64_INF
    var root = D64_NAN
    var nodes = 0
    var depth = 0
    var nit = 0
    while status < 0:  # native data loop (over the nodes of the search, at most nodes_max)
        var pivots = 0  # B7: the pivot limit is a node's own
        var st = ds_solve(L, D, ws, basis, pos, mub, cb, nlo, nhi, tol, tolp, maxiter, pivots)
        nit += pivots
        nodes += 1
        var prune = True
        if st == LP_ITERATION_LIMIT or st == LP_UNBOUNDED:
            status = st
        elif st == 0:
            # the node's value and B3's variable, one pass
            var obj = D64_ZERO
            var bj = -1
            var bdist = itol
            var bdown = D64_ZERO
            var bup = D64_ZERO
            var bnear = True
            for j in range(n):  # native data loop (over the variables, ascending)
                var r = Int(pos[unsafe_offset=j])
                var x = ws[unsafe_offset=D.xv + j]
                if r >= 0:
                    x = ws[unsafe_offset=L.xb + r]
                obj = dadd(obj, dmul(cb[unsafe_offset=j], x))
                var g = ig[unsafe_offset=j]
                if g != D64_ZERO:
                    # the two allowed neighbours of x: 0 and the gap's top inside a semi variable's gap, else the
                    # integers around it
                    var down = D64_ZERO
                    var up = D64_ZERO
                    var two_sided = False
                    var gap_low = _mi_semi_low(g, lbb[unsafe_offset=j])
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
                root = obj
            if have and not dlt(obj, dsub(best, dmul(relgap, dabs(best)))):
                lower = dmin(lower, obj)  # B5
            elif bj < 0:
                # B6: the incumbent
                for j in range(n):  # native data loop (over the variables)
                    var r = Int(pos[unsafe_offset=j])
                    var x = ws[unsafe_offset=D.xv + j]
                    if r >= 0:
                        x = ws[unsafe_offset=L.xb + r]
                    var g = ig[unsafe_offset=j]
                    if g != D64_ZERO:
                        var gap_low = _mi_semi_low(g, lbb[unsafe_offset=j])
                        if dgt(gap_low, D64_ZERO) and dlt(x, gap_low):
                            if dle(x, dsub(gap_low, x)):
                                x = D64_ZERO
                            else:
                                x = gap_low
                        elif _mi_integer(g):
                            x = dfloor(dadd(x, D64_HALF))
                    inc[unsafe_offset=j] = x
                best = obj
                have = True
            elif depth >= depth_max:
                status = LP_ITERATION_LIMIT
            else:
                # B4: the nearer child now, the other on the stack
                svar[unsafe_offset=depth] = Int32(bj)
                slo[unsafe_offset=depth] = nlo[unsafe_offset=bj]
                shi[unsafe_offset=depth] = nhi[unsafe_offset=bj]
                sdn[unsafe_offset=depth] = bdown
                sup[unsafe_offset=depth] = bup
                if bnear:
                    sstate[unsafe_offset=depth] = Int32(0)
                    nhi[unsafe_offset=bj] = bdown
                else:
                    sstate[unsafe_offset=depth] = Int32(1)
                    nlo[unsafe_offset=bj] = bup
                depth += 1
                prune = False
        if status < 0 and prune:
            # back to the deepest branching whose other child is not yet taken
            var found = False
            while depth > 0 and not found:  # native data loop (over the path, deepest first)
                var t = depth - 1
                var j = Int(svar[unsafe_offset=t])
                var side = Int(sstate[unsafe_offset=t])
                nlo[unsafe_offset=j] = slo[unsafe_offset=t]
                nhi[unsafe_offset=j] = shi[unsafe_offset=t]
                if side == 0:
                    nlo[unsafe_offset=j] = sup[unsafe_offset=t]
                    sstate[unsafe_offset=t] = Int32(2)
                    found = True
                elif side == 1:
                    nhi[unsafe_offset=j] = sdn[unsafe_offset=t]
                    sstate[unsafe_offset=t] = Int32(2)
                    found = True
                else:
                    depth -= 1
            if not found:
                status = 0 if have else LP_INFEASIBLE
        if status < 0 and nodes >= nodes_max:
            status = LP_ITERATION_LIMIT
    # x: the incumbent, else the last node's point (NaN when no node was solved)
    for j in range(n):  # native data loop (over the variables)
        if have:
            xob[unsafe_offset=j] = dcanon(inc[unsafe_offset=j])
        elif nodes == 0:
            xob[unsafe_offset=j] = D64_NAN
    if not have and nodes > 0:
        ds_point(L, D, ws, pos, xob)
    for i in range(m):  # native data loop (over the constraint rows): no marginals
        db[unsafe_offset=i] = D64_NAN
    var bound = D64_NAN
    var gap = D64_NAN
    if have:
        bound = dmin(best, lower) if status == 0 else root
        gap = D64_ZERO
        if not deq(best, bound):
            gap = ddiv(dabs(dsub(best, bound)), dabs(best))
    var bnd = dual.unsafe_offset(Int(pw[unsafe_offset=SW_BATCH]) * 2 * m).unsafe_offset(bidx * 4 * n)
    lp64_publish(status, nit, D64_ZERO, bound, gap, LP_SOLVER_MILP, n, mub, meq, cb, aubb, bubb, aeqb, beqb, lbb,
                 ubb, xob, db, bnd, ib)
    ib[unsafe_offset=LI_RESTARTS] = dfrom_int(nodes)
    for j in range(n):  # native data loop (over the variables): no bound marginals either
        bnd[unsafe_offset=2 * n + j] = D64_NAN
        bnd[unsafe_offset=3 * n + j] = D64_NAN
