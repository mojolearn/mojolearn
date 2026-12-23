# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of an INTEGER linear program (lane w747, 2026-12-23: scipy.optimize.linprog's `integrality` with
method='highs'): BRANCH AND BOUND over the dual simplex body (optimize/dual_simplex_body.mojo `ds_solve`, called, not
copied). The device kernel (optimize/device.mojo `opt_milp_kernel`, one thread per problem of a batch) and the host
column (optimize/host/host.mojo) both call `opt_milp_problem`, so the two columns compute the same words. A search
tree is walked one node after another, each decided by the last: the parallel unit is the PROBLEM.

    minimize c'x   subject to   A_ub x <= b_ub,  A_eq x = b_eq,  lb <= x <= ub,  x_j an integer where integrality_j = 1

NUMBERS. binary64 words (core/d64_words.mojo), as the simplex bodies.

THE SEARCH (the pinned decisions; docs/families/optimize.md):
  B1 the root: an integer variable's finite bounds are rounded inward (ceil of the lower, floor of the upper); a
     variable left with no integer between them makes the problem infeasible.
  B2 a node is the rows with the node's bounds, solved by the dual simplex method from the logical basis (every
     node the same start: no state of one node's arithmetic reaches another's).
  B3 BRANCHING (MOST FRACTIONAL): the integer variable whose value is farthest from an integer, by an exact `>`
     above the integrality tolerance, so a tie keeps the smaller index. A node with none is integral.
  B4 ORDER (DEPTH FIRST, THE NEARER SIDE FIRST): the child x_j <= floor(x_j) is taken first when the fraction is at
     most 1/2, else the child x_j >= floor(x_j) + 1; the other child waits on the path's stack and is taken when the
     search returns. (Not a best-bound order between the two children: that would solve both before entering
     either.)
  B5 PRUNING: an infeasible node; a node whose value is not below the incumbent's by more than mip_rel_gap times
     the incumbent's size (its value then only lowers the reported dual bound).
  B6 an integral node becomes the incumbent, its integer variables at the nearest integers.
  B7 LIMITS (status 1): mip_max_nodes nodes; a path of more branchings than the workspace holds (WW_DEPTH); the
     simplex's pivot limit. The incumbent found so far, if any, is the answer.
Status 0: the search ended with an incumbent (optimal within mip_rel_gap). Status 2: it ended with none. Status 3:
a node's relaxation is unbounded.

WHAT IS PUBLISHED: x, the residuals, fun and the info row (LI_RESTARTS the nodes solved, LI_DUA the dual bound: the
least of the incumbent's value and the values B5 pruned, or the root's value under a limit; LI_GAP |fun - bound| /
|fun|; LI_ITER the pivots of every node). An integer program has no marginals: every marginal is NaN.

THE WORKSPACE. The dual simplex body's two slices, then the node's bounds and the incumbent (n words each) and the
path's stack (three words and two ints a branching). No allocation, no launch, no Python.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_NAN, D64_INF, dadd, dsub, dmul, ddiv, dlt, dle, dgt, deq, dneg, dabs, dmin,
    dfloor, dcanon, dfrom_int,
)
from optimize.linalg_body import PI
from optimize.simplex_body import PW, _layout, _finite, lp64_publish
from optimize.dual_simplex_body import (
    opt_dual_simplex_scratch, opt_dual_simplex_iscratch, ds_layout_extra, ds_load, ds_solve, ds_point,
)
from optimize.words import LI_LEN, LI_RESTARTS, LP_ITERATION_LIMIT, LP_INFEASIBLE, LP_UNBOUNDED, LP_SOLVER_MILP
from optimize.words import SW_N, SW_MUB, SW_MEQ, SW_BATCH, SW_MAX_ITER, SW_SC, SW_SAUB, SW_SBUB, SW_SAEQ, SW_SBEQ
from optimize.words import SW_SL, SW_SU, SF_TOL, SF_PRIMAL, WW_NODES, WW_DEPTH, GF_REL_GAP, GF_INT_TOL


@always_inline
def opt_milp_scratch(n: Int, mub: Int, meq: Int, depth: Int) -> Int:
    """UInt64 words of one problem: the dual simplex body's, the node's bounds and the incumbent (3 n), the stack's
    saved bounds and floors (3 a branching)."""
    return opt_dual_simplex_scratch(n, mub, meq) + 3 * n + 3 * depth


@always_inline
def opt_milp_iscratch(n: Int, mub: Int, meq: Int, depth: Int) -> Int:
    """Int32 words of one problem: the dual simplex body's, the stack's variable and state (2 a branching)."""
    return opt_dual_simplex_iscratch(n, mub, meq) + 2 * depth


@always_inline
def opt_milp_problem(bidx: Int, c_in: PW, aub: PW, bub: PW, aeq: PW, beq: PW, lb: PW, ub: PW, ig: PW, xo: PW,
                     dual: PW, info: PW, pw: PI, pf: PW, ws: PW, wi: PI):
    """Problem `bidx` of the batch (the plan words `pw`, WW_LEN of them; `pf` the four float words, GF_LEN; `ig`
    the n integrality words every problem shares, nonzero an integer variable); writes x_out[bidx], dual_out[bidx]
    and info[bidx]. `ws` / `wi` are this problem's own workspace slices."""
    var n = Int(pw[SW_N])
    var mub = Int(pw[SW_MUB])
    var meq = Int(pw[SW_MEQ])
    var maxiter = Int(pw[SW_MAX_ITER])
    var nodes_max = Int(pw[WW_NODES])
    var depth_max = Int(pw[WW_DEPTH])
    var tol = pf[SF_TOL]
    var tolp = pf[SF_PRIMAL]
    var relgap = pf[GF_REL_GAP]
    var itol = pf[GF_INT_TOL]
    var cb = c_in + bidx * Int(pw[SW_SC])
    var aubb = aub + bidx * Int(pw[SW_SAUB])
    var bubb = bub + bidx * Int(pw[SW_SBUB])
    var aeqb = aeq + bidx * Int(pw[SW_SAEQ])
    var beqb = beq + bidx * Int(pw[SW_SBEQ])
    var lbb = lb + bidx * Int(pw[SW_SL])
    var ubb = ub + bidx * Int(pw[SW_SU])
    var xob = xo + bidx * n
    var m = mub + meq
    var db = dual + bidx * 2 * m
    var ib = info + bidx * LI_LEN
    var L = _layout(m, n)
    var D = ds_layout_extra(L, n, m)
    var basis = wi
    var pos = wi + m
    var nlo = ws + opt_dual_simplex_scratch(n, mub, meq)
    var nhi = nlo + n
    var inc = nhi + n
    var slo = inc + n
    var shi = slo + depth_max
    var sfl = shi + depth_max
    var svar = wi + opt_dual_simplex_iscratch(n, mub, meq)
    var sstate = svar + depth_max
    ds_load(L, ws, n, mub, m, aubb, bubb, aeqb, beqb)
    # B1: the root's bounds
    var status = -1
    for j in range(n):  # native data loop (over the variables)
        var lo = lbb[j]
        var hi = ubb[j]
        if not deq(ig[j], D64_ZERO):
            if _finite(lo):
                lo = dneg(dfloor(dneg(lo)))
            if _finite(hi):
                hi = dfloor(hi)
            if dgt(lo, hi):
                status = LP_INFEASIBLE
        nlo[j] = lo
        nhi[j] = hi
    var have = False
    var best = D64_INF
    var lower = D64_INF
    var root = D64_NAN
    var nodes = 0
    var depth = 0
    var nit = 0
    while status < 0:  # native data loop (over the nodes of the search, at most nodes_max)
        var st = ds_solve(L, D, ws, basis, pos, mub, cb, nlo, nhi, tol, tolp, maxiter, nit)
        nodes += 1
        var prune = True
        if st == LP_ITERATION_LIMIT or st == LP_UNBOUNDED:
            status = st
        elif st == 0:
            # the node's value and B3's variable, one pass
            var obj = D64_ZERO
            var bj = -1
            var bdist = itol
            var bfloor = D64_ZERO
            var bfrac = D64_ZERO
            for j in range(n):  # native data loop (over the variables, ascending)
                var r = Int(pos[j])
                var x = ws[D.xv + j]
                if r >= 0:
                    x = ws[L.xb + r]
                obj = dadd(obj, dmul(cb[j], x))
                if not deq(ig[j], D64_ZERO):
                    var fl = dfloor(x)
                    var frac = dsub(x, fl)
                    var dist = dmin(frac, dsub(D64_ONE, frac))
                    if dgt(dist, bdist):
                        bj = j
                        bdist = dist
                        bfloor = fl
                        bfrac = frac
            if nodes == 1:
                root = obj
            if have and not dlt(obj, dsub(best, dmul(relgap, dabs(best)))):
                lower = dmin(lower, obj)  # B5
            elif bj < 0:
                # B6: the incumbent
                for j in range(n):  # native data loop (over the variables)
                    var r = Int(pos[j])
                    var x = ws[D.xv + j]
                    if r >= 0:
                        x = ws[L.xb + r]
                    if not deq(ig[j], D64_ZERO):
                        x = dfloor(dadd(x, D64_HALF))
                    inc[j] = x
                best = obj
                have = True
            elif depth >= depth_max:
                status = LP_ITERATION_LIMIT
            else:
                # B4: the nearer child now, the other on the stack
                svar[depth] = Int32(bj)
                slo[depth] = nlo[bj]
                shi[depth] = nhi[bj]
                sfl[depth] = bfloor
                if dle(bfrac, D64_HALF):
                    sstate[depth] = Int32(0)
                    nhi[bj] = bfloor
                else:
                    sstate[depth] = Int32(1)
                    nlo[bj] = dadd(bfloor, D64_ONE)
                depth += 1
                prune = False
        if status < 0 and prune:
            # back to the deepest branching whose other child is not yet taken
            var found = False
            while depth > 0 and not found:  # native data loop (over the path, deepest first)
                var t = depth - 1
                var j = Int(svar[t])
                var side = Int(sstate[t])
                nlo[j] = slo[t]
                nhi[j] = shi[t]
                if side == 0:
                    nlo[j] = dadd(sfl[t], D64_ONE)
                    sstate[t] = Int32(2)
                    found = True
                elif side == 1:
                    nhi[j] = sfl[t]
                    sstate[t] = Int32(2)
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
            xob[j] = dcanon(inc[j])
        elif nodes == 0:
            xob[j] = D64_NAN
    if not have and nodes > 0:
        ds_point(L, D, ws, pos, xob)
    for i in range(m):  # native data loop (over the constraint rows): no marginals
        db[i] = D64_NAN
    var bound = D64_NAN
    var gap = D64_NAN
    if have:
        bound = dmin(best, lower) if status == 0 else root
        gap = D64_ZERO
        if not deq(best, bound):
            gap = ddiv(dabs(dsub(best, bound)), dabs(best))
    var bnd = dual + Int(pw[SW_BATCH]) * 2 * m + bidx * 4 * n
    lp64_publish(status, nit, D64_ZERO, bound, gap, LP_SOLVER_MILP, n, mub, meq, cb, aubb, bubb, aeqb, beqb, lbb,
                 ubb, xob, db, bnd, ib)
    ib[LI_RESTARTS] = dfrom_int(nodes)
    for j in range(n):  # native data loop (over the variables): no bound marginals either
        bnd[2 * n + j] = D64_NAN
        bnd[3 * n + j] = D64_NAN
