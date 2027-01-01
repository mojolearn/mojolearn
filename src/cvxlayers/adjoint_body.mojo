# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of the gradient of a convex program's solution in its data: the implicit function rule at the solution (x, y, s) of
cvxlayers/cone_body.mojo's problem, given a number's gradients gx, gy, gs in it.

THE DERIVATIVE OF THE SOLUTION. y is the nearest point of the cone to v = y - s; let D be that projection's derivative at v. Then D ds = -(I - D) dy
and
    P dx + A'dy = -(dP x + dc + dA'y),    D A dx - (I - D) dy = D (db - dA x),    ds = db - dA x - A dx.
D on an equation is 1; on a nonnegative row 1 where v > 0 (active) and 0 where v < 0: THE ACTIVE SET, read off the solver's own exact zeros. On
a second-order cone with v = (t, r e), |e| = 1: the identity where r < t, 0 where r < -t, and between them
    D = 1/2 [1, e'; e, (1 + t/r) I - (t/r) e e'].

THE SYSTEM, symmetric: with Q the projector on what D does not send to 0 and H = pinv(D) - Q + (I - Q),
    [P, (Q A)'; Q A, -H] (l, m') = (gx - A'gs, Q gy),    m = m' + gs,
    grad c = -l,    grad b = m,    grad A = -(y l' + m x'),    grad P = -(l x' + x l') / 2   (the symmetric part).
Between the cones Q = I - a a'/2 with a = (1, -e), and H = a a'/2 + h (0, I - e e') with h = (r - t) / (r + t): pinv(D) - Q is 0 on (1, e) and h
across. The factor and its refinements are the solve's (cvxlayers/system_cells.mojo): the system's entries are of the size of 1, so what 2^-30
leaves is gone after three.

NO DERIVATIVE. Where v lies on the edge between two forms of D (an active row whose multiplier is 0), or the system is singular (a solution that is
not unique, active rows that depend on each other with a gradient that tells them apart), the refined solution leaves a residual, or no number:
every gradient is NaN and the status 1. A problem that was not solved (NaN) ends so too.

THE SCALING is the solve's, from P and A as given here. x, D and Q stay as they are; the gradients in the scaled data are turned back:
grad A = rho grad A', grad b = rho grad b', grad P = kappa grad P', grad c = kappa grad c'."""
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_NAN, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_f32, dle, dlt, dmax, dmul, dneg, dsqrt, dsub, dto_f32,
)
from checks.numerics import _nd_nan
from cvxlayers.system_cells import (
    CV_SHIFT, CvProgram, SY_ADD, SY_COPY, program_quadratic, row_loaded, row_scaled, scales_set, sy_factor, sy_go, sy_solve,
)
from cvxlayers.words import (
    CV_ADJOINT_REFINE, CvLayout, CvShape, PW_GIVEN, PW_SGS, PW_SGX, PW_SGY, PW_SS, PW_SX, PW_SY, SC_KAPPA, SC_STATUS, cv_shape,
)
from optimize.simplex_body import VF, VI, VW

#: 2^-20: a residual above this part of the right side is a system without a solution, below it the rounding of one with. WHY: a singular system's
#: residual is what the right side has along the directions it does not reach, which no refinement lessens; a right side made of float32
#: gradients (each right to 2^-24) that should have nothing there has 2^-24 for each number of it, and 2^-20 allows sixteen of those at once.
#: A regular system's falls by about 2^-30 times its condition at each of the three refinements, far below
comptime _SINGULAR = UInt64(0x3EB0000000000000)

# ---- the stages; (cells)
comptime AD_COST = 0       # (n) a row of P, x and the gradient in it
comptime AD_ROW = 1        # (m)
comptime AD_SCALES = 2     # (1)
comptime AD_APPLY = 3      # (n + m)
comptime AD_PROJECT = 4    # (z + blocks) Q A, H and Q gy
comptime AD_RIGHT = 5      # (n)
comptime AD_SYSTEM = 6     # (nr)
comptime AD_DOTS = 7       # (blocks) H's two vectors against the solution
comptime AD_RESIDUAL = 8   # (nr)
comptime AD_ENDED = 9      # (1)
comptime AD_ROWS = 10      # (m) the gradients in A's row and in b
comptime AD_COLUMNS = 11   # (n) in P's row and in c


@fieldwise_init
struct CvPulled(ImplicitlyCopyable, Movable):
    """The solution, the gradients given in it, and the answers."""
    var x: VF
    var y: VF
    var s: VF
    var gx: VF
    var gy: VF
    var gs: VF
    var grad_a: VF
    var grad_b: VF
    var grad_c: VF
    var grad_p: VF
    var status: VI


@always_inline
def ad_count[S: Int](L: CvLayout, g: CvShape) -> Int:
    """The stage's cells."""
    comptime if S == AD_COST or S == AD_RIGHT or S == AD_COLUMNS:
        return g.n
    elif S == AD_ROW or S == AD_ROWS:
        return g.m
    elif S == AD_APPLY or S == AD_SYSTEM or S == AD_RESIDUAL:
        return g.n + g.m
    elif S == AD_PROJECT:
        return g.z + g.blocks()
    elif S == AD_DOTS:
        return g.blocks()
    else:
        return 1


@always_inline
def ad_span[S: Int](L: CvLayout, g: CvShape) -> Int:
    """About how many numbers a cell works."""
    comptime if S == AD_PROJECT:
        return max(1, (g.m // max(g.blocks(), 1) + 1) * g.n)
    elif S == AD_DOTS:
        return g.m // max(g.blocks(), 1) + 1
    else:
        return g.n + g.m


@always_inline
def _given(R: CvPulled, pi: VI, bit: Int, at: VF, k: Int) -> D64:
    return dfrom_f32(at[k]) if (Int(pi[PW_GIVEN]) >> bit) & 1 != 0 else D64_ZERO


@always_inline
def adjoint_cell[S: Int](L: CvLayout, g: CvShape, C: CvProgram, R: CvPulled, pi: VI, ws: VW, which: Int, t: Int):
    """Cell t of stage S on problem `which`."""
    var n = g.n
    var m = g.m
    comptime if S == AD_COST:
        var most = D64_ZERO
        for j in range(n):  # native data loop (over the variables)
            var v = program_quadratic(C, pi, which, n, t, j)
            ws[L.p + t * n + j] = v
            most = dmax(most, dabs(v))
        ws[L.rx + t] = most
        ws[L.x + t] = dfrom_f32(R.x[which * Int(pi[PW_SX]) + t])
        ws[L.c + t] = _given(R, pi, 0, R.gx, which * Int(pi[PW_SGX]) + t)
    elif S == AD_ROW:
        row_loaded(L, g, C, pi, ws, which, t)
        ws[L.y + t] = dfrom_f32(R.y[which * Int(pi[PW_SY]) + t])
        ws[L.b + t] = _given(R, pi, 1, R.gy, which * Int(pi[PW_SGY]) + t)
        # (an equation's slack is 0 whatever the data are)
        ws[L.s + t] = dfrom_f32(R.s[which * Int(pi[PW_SS]) + t]) if t >= g.z else D64_ZERO
        ws[L.wr + t] = _given(R, pi, 2, R.gs, which * Int(pi[PW_SGS]) + t) if t >= g.z else D64_ZERO
    elif S == AD_SCALES:
        scales_set(L, g, pi, ws)
    elif S == AD_APPLY:
        var kappa = ws[L.sc + SC_KAPPA]
        if t < n:
            for j in range(n):  # native data loop (over the variables)
                ws[L.p + t * n + j] = dmul(kappa, ws[L.p + t * n + j])
        else:
            var i = t - n
            var rho = ws[L.rho + i]
            row_scaled(L, g, ws, i)
            ws[L.y + i] = ddiv(dmul(kappa, ws[L.y + i]), rho)
            ws[L.b + i] = ddiv(dmul(rho, ws[L.b + i]), kappa)
            ws[L.s + i] = dmul(rho, ws[L.s + i])
            ws[L.wr + i] = ddiv(ws[L.wr + i], rho)
    elif S == AD_PROJECT:
        _projected(L, g, pi, ws, t)
    elif S == AD_RIGHT:
        var acc = ws[L.c + t]
        for i in range(g.z, m):  # native data loop (over the cones' rows)
            acc = dsub(acc, dmul(ws[L.a + i * n + t], ws[L.wr + i]))
        ws[L.rhs + t] = acc
    elif S == AD_SYSTEM:
        var nr = L.nr
        if t < n:
            for k in range(t + 1):  # native data loop (over the variables)
                var v = ws[L.p + t * n + k]
                ws[L.kk + t * nr + k] = dadd(v, CV_SHIFT) if k == t else v
            return
        var i = t - n
        for k in range(n):  # native data loop (over the variables)
            ws[L.kk + t * nr + k] = ws[L.bt + k * m + i]
        var u = g.block(pi, i)
        var cone = u >= g.l
        var first = g.first(pi, u) if cone else i
        # (the row's own numbers, once: its stores are words of the same run)
        var along = ws[L.u + i]
        var across = ws[L.q + i]
        var h = ws[L.rat + g.blocks() + u] if cone else D64_ZERO
        for k in range(i + 1):  # native data loop (over the rows before it)
            var v = D64_ZERO
            if k >= first:
                v = dmul(D64_HALF, dmul(along, ws[L.u + k]))
                if cone:
                    v = dsub(v, dmul(h, dmul(across, ws[L.q + k])))
                if k == i:
                    v = dadd(dadd(v, ws[L.w + i]), CV_SHIFT)
            ws[L.kk + t * nr + n + k] = dneg(v)
    elif S == AD_DOTS:
        var first = g.first(pi, t)
        var end = g.end(pi, t)
        var one = D64_ZERO
        var two = D64_ZERO
        for i in range(first, end):  # native data loop (over the block's rows)
            one = dadd(one, dmul(ws[L.u + i], ws[L.sol + n + i]))
            two = dadd(two, dmul(ws[L.q + i], ws[L.sol + n + i]))
        ws[L.eta + t] = dmul(D64_HALF, one)
        ws[L.rat + t] = dmul(ws[L.rat + g.blocks() + t], two)
    elif S == AD_RESIDUAL:
        var acc = ws[L.rhs + t]
        if t < n:
            for j in range(n):  # native data loop (over the variables)
                acc = dsub(acc, dmul(ws[L.p + t * n + j], ws[L.sol + j]))
            for i in range(m):  # native data loop (over the rows)
                acc = dsub(acc, dmul(ws[L.bt + t * m + i], ws[L.sol + n + i]))
        else:
            var i = t - n
            for j in range(n):  # native data loop (over the variables)
                acc = dsub(acc, dmul(ws[L.bt + j * m + i], ws[L.sol + j]))
            acc = dadd(acc, dmul(ws[L.w + i], ws[L.sol + t]))
            var u = g.block(pi, i)
            if u >= 0:
                acc = dadd(acc, dmul(ws[L.u + i], ws[L.eta + u]))
                acc = dsub(acc, dmul(ws[L.q + i], ws[L.rat + u]))
        ws[L.res + t] = acc
    elif S == AD_ENDED:
        var most = D64_ZERO
        var left = D64_ZERO
        var sum = D64_ZERO
        for k in range(L.nr):  # native data loop (over the system's rows)
            most = dmax(most, dabs(ws[L.rhs + k]))
            left = dmax(left, dabs(ws[L.res + k]))
            sum = dadd(sum, dadd(dabs(ws[L.res + k]), dabs(ws[L.sol + k])))
        var finite = deq(dsub(sum, sum), D64_ZERO)
        var fine = finite and dle(left, dmul(_SINGULAR, most))
        ws[L.sc + SC_STATUS] = UInt64(0) if fine else UInt64(1)
        R.status[which] = Int32(0) if fine else Int32(1)
    elif S == AD_ROWS:
        var fine = ws[L.sc + SC_STATUS] == 0
        var rho = ws[L.rho + t]
        var y = ws[L.y + t]
        var held = dadd(ws[L.sol + n + t], ws[L.wr + t])
        for j in range(n):  # native data loop (over the variables)
            var v = dneg(dadd(dmul(y, ws[L.sol + j]), dmul(held, ws[L.x + j])))
            R.grad_a[(which * m + t) * n + j] = dto_f32(dmul(rho, v)) if fine else _nd_nan()
        R.grad_b[which * m + t] = dto_f32(dmul(rho, held)) if fine else _nd_nan()
    else:
        var fine = ws[L.sc + SC_STATUS] == 0
        var kappa = ws[L.sc + SC_KAPPA]
        var l = ws[L.sol + t]
        if (Int(pi[PW_GIVEN]) >> 3) & 1 != 0:
            for j in range(n):  # native data loop (over the variables)
                var v = dneg(dmul(D64_HALF, dadd(dmul(l, ws[L.x + j]), dmul(ws[L.x + t], ws[L.sol + j]))))
                R.grad_p[(which * n + t) * n + j] = dto_f32(dmul(kappa, v)) if fine else _nd_nan()
        R.grad_c[which * n + t] = dto_f32(dneg(dmul(kappa, l))) if fine else _nd_nan()


@always_inline
def _projected(L: CvLayout, g: CvShape, pi: VI, ws: VW, t: Int):
    """An equation (t < z) or block t - z: its rows of Q A in the lines of `bt`, H's diagonal in `w`, its vectors in `u` (whose part is 1/2)
    and `q` (whose number, h, is taken away), and Q gy."""
    var n = g.n
    var m = g.m
    if t < g.z:
        ws[L.w + t] = D64_ZERO
        ws[L.u + t] = D64_ZERO
        ws[L.q + t] = D64_ZERO
        ws[L.rhs + n + t] = ws[L.b + t]
        for j in range(n):  # native data loop (over the variables)
            ws[L.bt + j * m + t] = ws[L.a + t * n + j]
        return
    var u = t - g.z
    var first = g.first(pi, u)
    var end = g.end(pi, u)
    var head = dsub(ws[L.y + first], ws[L.s + first])
    var acc = D64_ZERO
    for i in range(first + 1, end):  # native data loop (over the block's rows)
        var v = dsub(ws[L.y + i], ws[L.s + i])
        ws[L.tmp + i] = v
        acc = dadd(acc, dmul(v, v))
    var r = dsqrt(acc)
    ws[L.rat + g.blocks() + u] = D64_ZERO
    var active = dlt(r, head)
    var between = dlt(dabs(head), r)
    if active or not between:
        # the identity, 0, or (on the edge, where v is neither) no number
        var part = D64_ONE if active else (D64_ZERO if dlt(r, dneg(head)) else D64_NAN)
        for i in range(first, end):  # native data loop (as above)
            ws[L.w + i] = dsub(D64_ONE, part)
            ws[L.u + i] = D64_ZERO
            ws[L.q + i] = D64_ZERO
            ws[L.rhs + n + i] = dmul(part, ws[L.b + i])
        for j in range(n):  # native data loop (over the variables)
            for i in range(first, end):  # native data loop (as above)
                ws[L.bt + j * m + i] = dmul(part, ws[L.a + i * n + j])
        return
    var h = ddiv(dsub(r, head), dadd(r, head))
    ws[L.rat + g.blocks() + u] = h
    ws[L.w + first] = D64_ZERO
    ws[L.u + first] = D64_ONE
    ws[L.q + first] = D64_ZERO
    var dot = ws[L.b + first]
    for i in range(first + 1, end):  # native data loop (as above)
        var e = ddiv(ws[L.tmp + i], r)
        ws[L.w + i] = h
        ws[L.u + i] = dneg(e)
        ws[L.q + i] = e
        dot = dsub(dot, dmul(e, ws[L.b + i]))
    dot = dmul(D64_HALF, dot)
    for i in range(first, end):  # native data loop (as above): b less a (a'b) / 2
        ws[L.rhs + n + i] = dsub(ws[L.b + i], dmul(ws[L.u + i], dot))
    for j in range(n):  # native data loop (over the variables)
        var across = D64_ZERO
        for i in range(first, end):  # native data loop (as above)
            across = dadd(across, dmul(ws[L.u + i], ws[L.a + i * n + j]))
        across = dmul(D64_HALF, across)
        for i in range(first, end):  # native data loop (as above)
            var v = dsub(ws[L.a + i * n + j], dmul(ws[L.u + i], across))
            ws[L.bt + j * m + i] = v


@always_inline
def ad_go[S: Int, PAR: Bool](L: CvLayout, g: CvShape, C: CvProgram, R: CvPulled, pi: VI, ws: VW, which: Int):
    """Stage S, its cells one after another, or (`PAR`: one large problem on the host) across the host's cores."""
    var count = ad_count[S](L, g)
    comptime if PAR:
        from core.host_parallel import host_parallelize

        def unit(t: Int) {imm L, imm g, imm C, imm R, imm pi, imm ws, imm which}:
            adjoint_cell[S](L, g, C, R, pi, ws, which, t)

        host_parallelize(unit, count, count * ad_span[S](L, g))
    else:
        for t in range(count):  # native data loop (over the cells of one stage)
            adjoint_cell[S](L, g, C, R, pi, ws, which, t)


@always_inline
def adjoint_problem[PAR: Bool](which: Int, C: CvProgram, R: CvPulled, pi: VI, ws: VW):
    """Problem `which` of a batch, its stages one after another; `ws` its own `CvLayout.total` words. cvxlayers/device.mojo `_adjoint_spread`
    queues the same stages in the same order."""
    var g = cv_shape(pi)
    var L = CvLayout(g, True)
    ad_go[AD_COST, PAR](L, g, C, R, pi, ws, which)
    ad_go[AD_ROW, PAR](L, g, C, R, pi, ws, which)
    ad_go[AD_SCALES, PAR](L, g, C, R, pi, ws, which)
    ad_go[AD_APPLY, PAR](L, g, C, R, pi, ws, which)
    ad_go[AD_PROJECT, PAR](L, g, C, R, pi, ws, which)
    ad_go[AD_RIGHT, PAR](L, g, C, R, pi, ws, which)
    ad_go[AD_SYSTEM, PAR](L, g, C, R, pi, ws, which)
    sy_factor[PAR](L, ws)
    sy_go[SY_COPY, PAR](L, ws, 0)
    for turn in range(1 + CV_ADJOINT_REFINE):  # small-loop(the solve, then its refinements)
        sy_solve[PAR](L, ws, 0 if turn == 0 else 1)
        if turn > 0:
            sy_go[SY_ADD, PAR](L, ws, 0)
        ad_go[AD_DOTS, PAR](L, g, C, R, pi, ws, which)
        ad_go[AD_RESIDUAL, PAR](L, g, C, R, pi, ws, which)
    ad_go[AD_ENDED, PAR](L, g, C, R, pi, ws, which)
    ad_go[AD_ROWS, PAR](L, g, C, R, pi, ws, which)
    ad_go[AD_COLUMNS, PAR](L, g, C, R, pi, ws, which)
