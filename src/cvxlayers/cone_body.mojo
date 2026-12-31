# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY of the interior-point method of a convex program over a product of cones:

    minimize 1/2 x'P x + c'x   subject to   A x + s = b,   s in {0}^z x R+^l x SOC(q1) x SOC(q2) ...

with y the multipliers, free on the equations and in the cone elsewhere: P x + A'y + c = 0, s'y = 0. A second-order cone of q rows is
s0 >= |(s1, ..)|, its first row the bound.

THE METHOD: Mehrotra's predictor-corrector with Nesterov and Todd's scaling, on 64-bit words (core/d64_words.mojo: the same word on every
column). The scaling W is the symmetric map with W y = W^-1 s = u: on a nonnegative row sqrt(s / y); on a second-order cone, with s and y
over their hyperbolic norms, w = (s + J y) / (2 g), g = sqrt((1 + s'y) / 2), e = sqrt(|s| / |y|),
    W = e [w0, w1'; w1, I + w1 w1' / (1 + w0)],    W^-1 = [w0, -w1'; -w1, I + w1 w1' / (1 + w0)] / e.
In its coordinates (B = W^-1 A over the cones' rows, dy~ = W dy, ds~ = W^-1 ds) Newton's step for the products' target q is
    ds~ + dy~ = q,   dy~ = B dx - t,   t = -W^-1 (A x + s - b) - q,
    [P + B'B, E'; E, 0] (dx, dy_E) = (-(P x + A'y + c) + B't, b_E - E x),    E the equations.
The predictor's q is -u; with alpha its step to the boundary and sigma = (1 - alpha)^3 the corrector's is
-u + u \\ (sigma mu e - ds~ o dy~). The step is 0.99 of the way to the boundary, at most 1.

THE START solves the same system with W = I for the least |s| (Andersen, Dahl and Vandenberghe's), then moves s and y into the cone.

THE STOP, on the scaled problem: the measure is the greatest of |A x + s - b| / (1 + |b|), |P x + A'y + c| / (1 + |c|) (greatest entries) and
s'y / max(1, |objective|). Below 2^-40 the run ends; it ends too where the measure no longer halves after it met `eps`. The best iterate is the
answer. CV_STALLS iterations without a better iterate, or a number that is not finite: ended as numerical.

THE CERTIFICATES, with d = 2^-24, looked for at every iterate before one meets `eps`; |b|, |c|, |P| the greatest entries.
  No point meets the rows: y in the cone with |b| |A'y| <= d (-b'y). For any x that met them -b'y = -x'A'y - s'y <= |x|_1 |A'y|, so |x|_1 >= |b| / d.
  No least value: x with |c| |A x + s| <= d (-c'x) and |c| |P x| <= d |P| (-c'x): along x the cost falls, the rows hold and the curvature is 0.
WHY d = 2^-24: the rows are float32 numbers, each right to 2^-24 of itself, so at an x that is 1 / d times their right sides A x is not known
to within b: the rows as given do not say whether such a point meets them. Measured in |b|, |c| and |P| each test is the same for a program and for
that program with its right sides, its cost or its matrix in another unit; without them a program whose one point is 10^9 would be called
infeasible.
WHY AN ITERATE GETS THERE before CV_STALLS: where no point meets the rows |A x + s - b| cannot fall below a positive number, so in each iteration
some row blocks the step: its slack goes from s to s / 100. Newton's row s dy + y ds = -s y + sigma mu gives there dy >= -y ds / s - y, and with
alpha ds = -0.99 s its multiplier grows to at least y (1.99 - alpha), about twice y, alpha going to 0. P x + A'y + c is multiplied by 1 - alpha, so
A'y stays of the size of P x + c while -b'y doubles: from a start of the size of 1, 2^24 is 25 iterations. (The corrector's term makes it fewer.)
Without a least value x and s change places with y in the same argument.

THE ANSWER is made exact in its zeros: with v = y - s on a block, y is v's nearest point of the cone and s = y - v (Moreau), so a row that is
not active has the multiplier 0 and an active one the slack 0, and the backward (cvxlayers/adjoint_body.mojo) reads the active set off them.
Where an eigenvalue of v (v itself on a nonnegative row, v0 +- |v1| on a cone) is within 32 sqrt(mu) of 0, a row is active with a multiplier
of 0, and the solution has no derivative. WHY 32: near the end s y = mu on every row. A row active with a multiplier of 0 has y = k s near it, k
the curvature of the cost per unit of slack, so y = sqrt(k mu), s = sqrt(mu / k) and |y - s| = sqrt(mu) |k - 1| / sqrt(k), which is below 32 sqrt(mu)
for every k from 2^-10 to 2^10: the scaled cost has entries of the size of 1, and a row whose k is outside has a condition of a thousand of its own.
Any other row has one of the two at its limit and the other at mu over it: it is misread only where that limit is below 32 sqrt(mu), 2^-15 or less
of the scaled cost or rows, for mu <= 2^-40 at the stop.

A STAGE is a range of independent cells (cvxlayers/system_cells.mojo's note): one thread runs a problem's stages one after another
(`cone_problem`), or a launch runs one (cvxlayers/device.mojo): the words are the same.

SOURCES: J. Nocedal and S. Wright, Numerical Optimization (2006), ch. 14 and 16; Y. Nesterov and M. Todd, SIAM J. Optim. 8 (1998);
L. Vandenberghe, The CVXOPT linear and quadratic cone program solvers (2010), the published derivation of the scaling and of the step."""
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dfrom_int, dle, dlt, dmax, dmin, dmul, dneg, dsqrt, dsub, dto_f32,
)
from checks.numerics import _nd_nan
from cvxlayers.system_cells import (
    CV_SHIFT, CvProgram, SY_ADD, SY_COPY, program_constant, program_linear, program_quadratic, program_side, row_loaded, row_scaled, scales_set,
    sy_factor, sy_go, sy_solve,
)
from cvxlayers.words import (
    CV_REFINE, CvLayout, CvShape, FORM_MATRIX, PW_FORM, PW_JOIN, PW_MAXIT, SC_ALPHA, SC_BEST, SC_BEST_MU, SC_BNORM, SC_CNORM, SC_KAPPA, SC_MU,
    SC_NIT, SC_OBJ, SC_RUN, SC_SHIFT_S, SC_SHIFT_Y, SC_SMU, SC_STALLS, SC_STATUS, ST_INFEASIBLE, ST_LIMIT, ST_NOT_CONVEX, ST_NUMERICAL, ST_SOLVED,
    SC_BMAX, SC_CMAX, SC_PMAX, ST_UNBOUNDED, cv_shape,
)
from optimize.simplex_body import VF, VI, VW

#: 2^-40, solved to the last: the float32 answers need 2^-24, which leaves 2^16 for the program's own condition, and the residuals are made
#: with 2^-53 a term, so programs of a few thousand variables and rows still reach it
comptime _TIGHT = UInt64(0x3D70000000000000)
#: 2^-24, what a float32 number is right to: THE CERTIFICATES' d (module note), and a start this near the cone's edge is moved off it
comptime _CERTAIN = UInt64(0x3E70000000000000)
comptime _FRACTION = UInt64(0x3FEFAE147AE147AE)   # 0.99
comptime _THIRTY_TWO = UInt64(0x4040000000000000)
comptime _FLOOR = UInt64(0x3E50000000000000)      # 2^-26: a float32 answer tells no smaller number from 0 beside 1
#: P's least eigenvalue over its greatest entry that counts as 0 is -max(2^-20, n 2^-24): entries rounded to float32 are each off by at most 2^-24 of
#: the greatest, which moves an eigenvalue by at most n times that; 2^-20 is the same for entries that are float32 sums of 16 products
comptime _CURVED = UInt64(0x3EB0000000000000)     # 2^-20
#: iterations without a better iterate: as many as a multiplier that doubles needs to show a certificate (module note WHY AN ITERATE GETS THERE)
comptime CV_STALLS = 25

# ---- the stages; (cells) and `arg`
comptime CS_COST = 0      # (n) a row of P, and c
comptime CS_ROW = 1       # (m)
comptime CS_SCALES = 2    # (1)
comptime CS_APPLY = 3     # (n + m)
comptime CS_CURVED = 4    # (nr) P + 2^-20 alone in the system's place
comptime CS_CONVEX = 5    # (1) its pivots' signs, and the run's first words
comptime CS_SCALING = 6   # (blocks) arg 0: the identity, 1: Nesterov and Todd's; u, W^-1 rp and B
comptime CS_SYSTEM = 7    # (nr)
comptime CS_TARGET = 8    # (blocks) q and t; arg 0: the predictor's, 1: the corrector's, 2: the start's
comptime CS_RIGHT = 9     # (nr) arg 0: a step's, 1: the start's
comptime CS_TIMES = 10    # (m) B times the solution's x, or the equations' rows
comptime CS_RESIDUAL = 11 # (nr)
comptime CS_DIRECTION = 12 # (blocks) dy~, ds~ and the greatest inverse step
comptime CS_STEP = 13     # (1) arg 0: sigma mu, 1: alpha
comptime CS_MOVE = 14     # (nr + blocks)
comptime CS_LEFT = 15     # (n + m) the residuals
comptime CS_TEST = 16     # (1)
comptime CS_KEEP = 17     # (n + m) the best iterate, where the last one is
comptime CS_BEGIN = 18    # (blocks) s and y of the start, and how far each is outside
comptime CS_SHIFT = 19    # (1)
comptime CS_INSIDE = 20   # (nr + blocks)
comptime CS_ANSWER = 21   # (n + z + blocks)
comptime CS_ENDED = 22    # (1) the objective, the counts and whether the solution has a derivative

#: `CS_KEEP`'s word: 1 where the last test found the best iterate so far
comptime _SC_KEEP = SC_ALPHA


@fieldwise_init
struct CvAnswer(ImplicitlyCopyable, Movable):
    """The answers' arrays, a problem's part after another's. PW_JOIN: `y` and `s` hold every row; else `y` the equations' multipliers,
    `y_rows` and `s` the other rows'."""
    var x: VF
    var y: VF
    var y_rows: VF
    var s: VF
    var objective: VF
    var status: VI
    var iterations: VI
    var differentiable: VI


# ================================================================================================ a cone's algebra


@always_inline
def _tail(ws: VW, at: Int, first: Int, end: Int) -> D64:
    """The length of a cone's vector without its first number."""
    var acc = D64_ZERO
    for i in range(first + 1, end):  # native data loop (over the cone's rows)
        acc = dadd(acc, dmul(ws[at + i], ws[at + i]))
    return dsqrt(acc)


@always_inline
def _hyperbolic(ws: VW, at: Int, first: Int, end: Int) -> D64:
    """v0^2 - |v1|^2 as (v0 - |v1|) (v0 + |v1|), which keeps the digits of a vector near the cone's edge."""
    var r = _tail(ws, at, first, end)
    return dmul(dsub(ws[at + first], r), dadd(ws[at + first], r))


@always_inline
def _scaled(L: CvLayout, ws: VW, first: Int, end: Int, eta: D64, src: Int, dst: Int, inverse: Bool):
    """dst = W src, or W^-1 src, on a second-order cone."""
    var w0 = ws[L.w + first]
    var v0 = ws[src + first]
    var d = D64_ZERO
    for i in range(first + 1, end):  # native data loop (over the cone's rows)
        d = dadd(d, dmul(ws[L.w + i], ws[src + i]))
    var head = dsub(dmul(w0, v0), d) if inverse else dadd(dmul(w0, v0), d)
    var part = ddiv(d, dadd(D64_ONE, w0))
    part = dsub(part, v0) if inverse else dadd(part, v0)
    for i in range(first + 1, end):  # native data loop (as above)
        var v = dadd(ws[src + i], dmul(ws[L.w + i], part))
        ws[dst + i] = ddiv(v, eta) if inverse else dmul(eta, v)
    ws[dst + first] = ddiv(head, eta) if inverse else dmul(eta, head)


@always_inline
def _inverse_step(L: CvLayout, ws: VW, first: Int, end: Int, size: D64, d: Int) -> D64:
    """1 over the greatest step for which u + step d stays in the cone (0 or less: any), `size` the hyperbolic norm of u."""
    if end == first + 1:
        return dneg(ddiv(ws[d + first], ws[L.u + first]))
    var along = dmul(ws[L.u + first], ws[d + first])
    for i in range(first + 1, end):  # native data loop (over the cone's rows)
        along = dsub(along, dmul(ws[L.u + i], ws[d + i]))
    along = ddiv(along, size)  # (u over its norm, against d)
    var part = ddiv(dadd(along, ws[d + first]), dadd(ddiv(ws[L.u + first], size), D64_ONE))
    var acc = D64_ZERO
    for i in range(first + 1, end):  # native data loop (as above)
        var v = dsub(ws[d + i], dmul(part, ddiv(ws[L.u + i], size)))
        acc = dadd(acc, dmul(v, v))
    return ddiv(dsub(dsqrt(acc), along), size)


@always_inline
def _outside(ws: VW, at: Int, first: Int, end: Int) -> D64:
    """Minus a cone's vector's least eigenvalue."""
    return dsub(_tail(ws, at, first, end), ws[at + first])


# ================================================================================================ the stages


@always_inline
def cs_count[S: Int](L: CvLayout, g: CvShape) -> Int:
    """The stage's cells."""
    comptime if S == CS_COST:
        return g.n
    elif S == CS_ROW or S == CS_TIMES:
        return g.m
    elif S == CS_APPLY or S == CS_LEFT or S == CS_KEEP:
        return g.n + g.m
    elif S == CS_SCALING or S == CS_TARGET or S == CS_DIRECTION or S == CS_BEGIN:
        return g.blocks()
    elif S == CS_CURVED or S == CS_SYSTEM or S == CS_RIGHT or S == CS_RESIDUAL:
        return L.nr
    elif S == CS_MOVE or S == CS_INSIDE or S == CS_ANSWER:
        return L.nr + g.blocks()
    else:
        return 1


@always_inline
def cs_span[S: Int](L: CvLayout, g: CvShape) -> Int:
    """About how many numbers a cell works: what cuts a stage into launches and sizes the host's tasks."""
    comptime if S == CS_SYSTEM:
        return max(1, g.n * g.m)
    elif S == CS_SCALING or S == CS_DIRECTION:
        return max(1, (g.m // max(g.blocks(), 1) + 1) * g.n)
    elif S == CS_COST or S == CS_CURVED:
        return L.nr
    elif S == CS_RIGHT or S == CS_RESIDUAL or S == CS_LEFT:
        return g.n + g.m
    elif S == CS_ROW or S == CS_APPLY or S == CS_TIMES:
        return g.n
    elif S == CS_SCALES or S == CS_TEST or S == CS_SHIFT or S == CS_CONVEX or S == CS_ENDED:
        return g.n + g.m
    else:
        return g.m // max(g.blocks(), 1) + 1


@always_inline
def cone_cell[S: Int](L: CvLayout, g: CvShape, C: CvProgram, R: CvAnswer, pi: VI, ws: VW, which: Int, eps: D64, arg: Int, t: Int):
    """Cell t of stage S on problem `which`. After the run has ended the stages of an iteration do nothing."""
    var n = g.n
    var m = g.m
    comptime if S >= CS_SCALING and S <= CS_KEEP:
        if ws[L.sc + SC_RUN] == 0:
            return
    comptime if S == CS_COST:
        var most = D64_ZERO
        for j in range(n):  # native data loop (over the variables)
            var v = program_quadratic(C, pi, which, n, t, j)
            ws[L.p + t * n + j] = v
            most = dmax(most, dabs(v))
        var c = program_linear(C, pi, which, n, t)
        ws[L.c + t] = c
        ws[L.res + t] = most  # (P's alone, for `CS_SCALES`)
        ws[L.rx + t] = dmax(most, dabs(c))
    elif S == CS_ROW:
        row_loaded(L, g, C, pi, ws, which, t)
        ws[L.b + t] = program_side(C, pi, which, g, t)
    elif S == CS_SCALES:
        scales_set(L, g, pi, ws)
        var most = D64_ZERO
        for j in range(n):  # native data loop (over the variables)
            most = dmax(most, ws[L.res + j])
        ws[L.sc + SC_PMAX] = dmul(ws[L.sc + SC_KAPPA], most)
    elif S == CS_APPLY:
        if t < n:
            var kappa = ws[L.sc + SC_KAPPA]
            for j in range(n):  # native data loop (over the variables)
                ws[L.p + t * n + j] = dmul(kappa, ws[L.p + t * n + j])
            ws[L.c + t] = dmul(kappa, ws[L.c + t])
        else:
            row_scaled(L, g, ws, t - n)
            ws[L.b + t - n] = dmul(ws[L.rho + t - n], ws[L.b + t - n])
    elif S == CS_CURVED:
        # (measured in P's own greatest entry: beside a cost of 1 a P of -1e-7 is as little convex as one of -1)
        var size = ws[L.sc + SC_PMAX]
        var shift = dmul(dmax(_CURVED, dmul(dfrom_int(n), _CERTAIN)), size if dlt(D64_ZERO, size) else D64_ONE)
        for k in range(t + 1):  # native data loop (along the row)
            var v = ws[L.p + t * n + k] if t < n else D64_ZERO
            if k == t:
                v = dadd(v, shift) if t < n else D64_ONE
            ws[L.kk + t * L.nr + k] = v
    elif S == CS_CONVEX:
        # (a pivot that is no number is not below 0 here: the first test ends such a run)
        var curved = True
        if pi[PW_FORM] == Int32(FORM_MATRIX):
            for j in range(n):  # native data loop (over the pivots)
                if dle(ws[L.kk + j * L.nr + j], D64_ZERO):
                    curved = False
        var bnorm = D64_ZERO
        for i in range(m):  # native data loop (over the rows)
            bnorm = dmax(bnorm, dabs(ws[L.b + i]))
        var cnorm = D64_ZERO
        for j in range(n):  # native data loop (over the variables)
            cnorm = dmax(cnorm, dabs(ws[L.c + j]))
            ws[L.kept_x + j] = D64_ZERO
        for i in range(m):  # native data loop (over the rows)
            ws[L.kept_y + i] = D64_ZERO
            ws[L.kept_s + i] = D64_ZERO
        ws[L.sc + SC_BNORM] = dadd(D64_ONE, bnorm)
        ws[L.sc + SC_CNORM] = dadd(D64_ONE, cnorm)
        ws[L.sc + SC_BMAX] = bnorm
        ws[L.sc + SC_CMAX] = cnorm
        ws[L.sc + SC_RUN] = UInt64(1) if curved else UInt64(0)
        ws[L.sc + SC_STATUS] = UInt64(ST_LIMIT if curved else ST_NOT_CONVEX)
        ws[L.sc + SC_NIT] = 0
        ws[L.sc + SC_STALLS] = 0
        ws[L.sc + SC_BEST] = D64_INF
        ws[L.sc + SC_BEST_MU] = D64_ZERO
        ws[L.sc + SC_OBJ] = D64_ZERO
        ws[L.sc + SC_MU] = D64_ZERO
    elif S == CS_SCALING:
        _scaling(L, g, pi, ws, arg, t)
    elif S == CS_SYSTEM:
        var nr = L.nr
        if t < n:
            for k in range(t + 1):  # native data loop (over the variables)
                var acc = ws[L.p + t * n + k]
                for i in range(g.z, m):  # native data loop (over the cones' rows)
                    acc = dadd(acc, dmul(ws[L.bt + t * m + i], ws[L.bt + k * m + i]))
                ws[L.kk + t * nr + k] = dadd(acc, CV_SHIFT) if k == t else acc
        else:
            for k in range(n):  # native data loop (over the variables)
                ws[L.kk + t * nr + k] = ws[L.a + (t - n) * n + k]
            for k in range(n, t):  # native data loop (over the equations before it)
                ws[L.kk + t * nr + k] = D64_ZERO
            ws[L.kk + t * nr + t] = dneg(CV_SHIFT)
    elif S == CS_TARGET:
        _target(L, g, pi, ws, arg, t)
    elif S == CS_RIGHT:
        if t < n:
            var acc = dneg(ws[L.c + t]) if arg == 1 else dneg(ws[L.rx + t])
            for i in range(g.z, m):  # native data loop (over the cones' rows)
                acc = dadd(acc, dmul(ws[L.bt + t * m + i], ws[L.t + i]))
            ws[L.rhs + t] = acc
        else:
            ws[L.rhs + t] = ws[L.b + t - n] if arg == 1 else dneg(ws[L.rp + t - n])
    elif S == CS_TIMES:
        var acc = D64_ZERO
        for j in range(n):  # native data loop (over the variables)
            acc = dadd(acc, dmul(ws[L.a + t * n + j] if t < g.z else ws[L.bt + j * m + t], ws[L.sol + j]))
        ws[L.tmp + t] = acc
    elif S == CS_RESIDUAL:
        if t < n:
            var acc = ws[L.rhs + t]
            for j in range(n):  # native data loop (over the variables)
                acc = dsub(acc, dmul(ws[L.p + t * n + j], ws[L.sol + j]))
            for i in range(g.z):  # native data loop (over the equations)
                acc = dsub(acc, dmul(ws[L.a + i * n + t], ws[L.sol + n + i]))
            for i in range(g.z, m):  # native data loop (over the cones' rows)
                acc = dsub(acc, dmul(ws[L.bt + t * m + i], ws[L.tmp + i]))
            ws[L.res + t] = acc
        else:
            ws[L.res + t] = dsub(ws[L.rhs + t], ws[L.tmp + t - n])
    elif S == CS_DIRECTION:
        var first = g.first(pi, t)
        var end = g.end(pi, t)
        for i in range(first, end):  # native data loop (over the block's rows)
            var acc = dneg(ws[L.t + i])
            for j in range(n):  # native data loop (over the variables)
                acc = dadd(acc, dmul(ws[L.bt + j * m + i], ws[L.sol + j]))
            ws[L.dy + i] = acc
            ws[L.ds + i] = dsub(ws[L.q + i], acc)
        var size = dsqrt(_hyperbolic(ws, L.u, first, end))
        ws[L.rat + t] = dmax(_inverse_step(L, ws, first, end, size, L.ds), _inverse_step(L, ws, first, end, size, L.dy))
    elif S == CS_STEP:
        var most = D64_ZERO
        for u in range(g.blocks()):  # native data loop (over the blocks)
            most = dmax(most, ws[L.rat + u])
        if arg == 0:
            var left = dsub(D64_ONE, ddiv(D64_ONE, dmax(D64_ONE, most)))
            ws[L.sc + SC_SMU] = dmul(dmul(dmul(left, left), left), ws[L.sc + SC_MU])
        else:
            ws[L.sc + SC_ALPHA] = D64_ONE if dle(most, _FRACTION) else ddiv(_FRACTION, most)
    elif S == CS_MOVE:
        var alpha = ws[L.sc + SC_ALPHA]
        if t < n:
            ws[L.x + t] = dadd(ws[L.x + t], dmul(alpha, ws[L.sol + t]))
        elif t < L.nr:
            ws[L.y + t - n] = dadd(ws[L.y + t - n], dmul(alpha, ws[L.sol + t]))
        else:
            _moved(L, g, pi, ws, alpha, t - L.nr)
    elif S == CS_LEFT:
        if t < n:
            # (P x and A'y stand in the solve's rhs and res until the next direction: `CS_TEST`'s certificates read them)
            var acc = D64_ZERO
            for j in range(n):  # native data loop (over the variables)
                acc = dadd(acc, dmul(ws[L.p + t * n + j], ws[L.x + j]))
            ws[L.rhs + t] = acc
            var pull = D64_ZERO
            for i in range(m):  # native data loop (over the rows)
                pull = dadd(pull, dmul(ws[L.a + i * n + t], ws[L.y + i]))
            ws[L.res + t] = pull
            ws[L.rx + t] = dadd(dadd(ws[L.c + t], acc), pull)
        else:
            var i = t - n
            var acc = dsub(ws[L.s + i], ws[L.b + i])
            for j in range(n):  # native data loop (over the variables)
                acc = dadd(acc, dmul(ws[L.a + i * n + j], ws[L.x + j]))
            ws[L.rp + i] = acc
    elif S == CS_TEST:
        _test(L, g, pi, ws, eps)
    elif S == CS_KEEP:
        if ws[L.sc + _SC_KEEP] != 0:
            if t < n:
                ws[L.kept_x + t] = ws[L.x + t]
            else:
                ws[L.kept_y + t - n] = ws[L.y + t - n]
                ws[L.kept_s + t - n] = ws[L.s + t - n]
    elif S == CS_BEGIN:
        # the start: B x - b is y and its opposite s
        var first = g.first(pi, t)
        var end = g.end(pi, t)
        for i in range(first, end):  # native data loop (over the block's rows)
            var acc = dneg(ws[L.b + i])
            for j in range(n):  # native data loop (over the variables)
                acc = dadd(acc, dmul(ws[L.bt + j * m + i], ws[L.sol + j]))
            ws[L.y + i] = acc
            ws[L.s + i] = dneg(acc)
        ws[L.eta + t] = _outside(ws, L.s, first, end)
        ws[L.rat + t] = _outside(ws, L.y, first, end)
    elif S == CS_SHIFT:
        var far_s = dneg(D64_INF)
        var far_y = dneg(D64_INF)
        for u in range(g.blocks()):  # native data loop (over the blocks)
            far_s = dmax(far_s, ws[L.eta + u])
            far_y = dmax(far_y, ws[L.rat + u])
        # (a point well inside stays; one on the edge or outside is moved 1 past it)
        ws[L.sc + SC_SHIFT_S] = D64_ZERO if dlt(far_s, dneg(_CERTAIN)) else dadd(D64_ONE, far_s)
        ws[L.sc + SC_SHIFT_Y] = D64_ZERO if dlt(far_y, dneg(_CERTAIN)) else dadd(D64_ONE, far_y)
    elif S == CS_INSIDE:
        if t < n:
            ws[L.x + t] = ws[L.sol + t]
        elif t < L.nr:
            ws[L.y + t - n] = ws[L.sol + t]
            ws[L.s + t - n] = D64_ZERO
        else:
            var u = t - L.nr
            var first = g.first(pi, u)
            ws[L.s + first] = dadd(ws[L.s + first], ws[L.sc + SC_SHIFT_S])
            ws[L.y + first] = dadd(ws[L.y + first], ws[L.sc + SC_SHIFT_Y])
    elif S == CS_ANSWER:
        _answer(L, g, R, pi, ws, which, t)
    else:
        _ended(L, g, C, R, pi, ws, which)


@always_inline
def _scaling(L: CvLayout, g: CvShape, pi: VI, ws: VW, arg: Int, t: Int):
    """W of block t from its s and y, u = W y, W^-1 of the block's residual, and the block's rows of B (`arg` 0: W = I, B = A)."""
    var n = g.n
    var m = g.m
    var first = g.first(pi, t)
    var end = g.end(pi, t)
    if arg == 0:
        for j in range(n):  # native data loop (over the variables)
            for i in range(first, end):  # native data loop (over the block's rows)
                ws[L.bt + j * m + i] = ws[L.a + i * n + j]
        return
    if t < g.l:
        var w = dsqrt(ddiv(ws[L.s + first], ws[L.y + first]))
        ws[L.w + first] = w
        ws[L.eta + t] = D64_ONE
        ws[L.u + first] = dmul(w, ws[L.y + first])
        ws[L.wr + first] = ddiv(ws[L.rp + first], w)
        for j in range(n):  # native data loop (over the variables)
            ws[L.bt + j * m + first] = ddiv(ws[L.a + first * n + j], w)
        return
    var size_s = dsqrt(_hyperbolic(ws, L.s, first, end))
    var size_y = dsqrt(_hyperbolic(ws, L.y, first, end))
    var dot = D64_ZERO
    for i in range(first, end):  # native data loop (over the cone's rows)
        dot = dadd(dot, dmul(ddiv(ws[L.s + i], size_s), ddiv(ws[L.y + i], size_y)))
    var twice = dmul(D64_TWO, dsqrt(dmul(D64_HALF, dadd(D64_ONE, dot))))
    var acc = D64_ZERO
    for i in range(first + 1, end):  # native data loop (as above)
        var v = ddiv(dsub(ddiv(ws[L.s + i], size_s), ddiv(ws[L.y + i], size_y)), twice)
        ws[L.w + i] = v
        acc = dadd(acc, dmul(v, v))
    var w0 = dsqrt(dadd(D64_ONE, acc))
    ws[L.w + first] = w0
    var eta = dsqrt(ddiv(size_s, size_y))
    ws[L.eta + t] = eta
    _scaled(L, ws, first, end, eta, L.y, L.u, False)
    _scaled(L, ws, first, end, eta, L.rp, L.wr, True)
    for j in range(n):  # native data loop (over the variables)
        var head = ws[L.a + first * n + j]
        var d = D64_ZERO
        for i in range(first + 1, end):  # native data loop (over the cone's rows)
            d = dadd(d, dmul(ws[L.w + i], ws[L.a + i * n + j]))
        var part = dsub(ddiv(d, dadd(D64_ONE, w0)), head)
        ws[L.bt + j * m + first] = ddiv(dsub(dmul(w0, head), d), eta)
        for i in range(first + 1, end):  # native data loop (as above)
            ws[L.bt + j * m + i] = ddiv(dadd(ws[L.a + i * n + j], dmul(ws[L.w + i], part)), eta)


@always_inline
def _target(L: CvLayout, g: CvShape, pi: VI, ws: VW, arg: Int, t: Int):
    """q and t of block t."""
    var first = g.first(pi, t)
    var end = g.end(pi, t)
    if arg == 2:
        for i in range(first, end):  # native data loop (over the block's rows)
            ws[L.t + i] = ws[L.b + i]
        return
    if arg == 0:
        for i in range(first, end):  # native data loop (as above)
            ws[L.q + i] = dneg(ws[L.u + i])
            ws[L.t + i] = dsub(ws[L.u + i], ws[L.wr + i])
        return
    # d = sigma mu e - ds~ o dy~, then u \ d
    var smu = ws[L.sc + SC_SMU]
    var u0 = ws[L.u + first]
    if end == first + 1:
        var d = dsub(smu, dmul(ws[L.ds + first], ws[L.dy + first]))
        var q = dsub(ddiv(d, u0), u0)
        ws[L.q + first] = q
        ws[L.t + first] = dsub(dneg(ws[L.wr + first]), q)
        return
    var ds0 = ws[L.ds + first]
    var dy0 = ws[L.dy + first]
    var dot = D64_ZERO
    for i in range(first, end):  # native data loop (over the cone's rows)
        dot = dadd(dot, dmul(ws[L.ds + i], ws[L.dy + i]))
    var d0 = dsub(smu, dot)
    var against = dmul(u0, d0)
    for i in range(first + 1, end):  # native data loop (as above)
        var d = dneg(dadd(dmul(ds0, ws[L.dy + i]), dmul(dy0, ws[L.ds + i])))
        ws[L.tmp + i] = d
        against = dsub(against, dmul(ws[L.u + i], d))
    var v0 = ddiv(against, _hyperbolic(ws, L.u, first, end))
    for i in range(first, end):  # native data loop (as above)
        var v = v0 if i == first else ddiv(dsub(ws[L.tmp + i], dmul(v0, ws[L.u + i])), u0)
        var q = dsub(v, ws[L.u + i])
        ws[L.q + i] = q
        ws[L.t + i] = dsub(dneg(ws[L.wr + i]), q)


@always_inline
def _moved(L: CvLayout, g: CvShape, pi: VI, ws: VW, alpha: D64, u: Int):
    """s and y of block u after the step: W ds~ and W^-1 dy~."""
    var first = g.first(pi, u)
    var end = g.end(pi, u)
    if u < g.l:
        ws[L.s + first] = dadd(ws[L.s + first], dmul(alpha, dmul(ws[L.w + first], ws[L.ds + first])))
        ws[L.y + first] = dadd(ws[L.y + first], dmul(alpha, ddiv(ws[L.dy + first], ws[L.w + first])))
        return
    _scaled(L, ws, first, end, ws[L.eta + u], L.ds, L.ds, False)
    _scaled(L, ws, first, end, ws[L.eta + u], L.dy, L.dy, True)
    for i in range(first, end):  # native data loop (over the cone's rows)
        ws[L.s + i] = dadd(ws[L.s + i], dmul(alpha, ws[L.ds + i]))
        ws[L.y + i] = dadd(ws[L.y + i], dmul(alpha, ws[L.dy + i]))


@always_inline
def _test(L: CvLayout, g: CvShape, pi: VI, ws: VW, eps: D64):
    """THE STOP and THE CERTIFICATES (module note). The residuals hold P x + A'y + c and A x + s - b, `rhs` P x and `res` A'y."""
    var n = g.n
    var bent = D64_ZERO    # |P x|
    var pulled = D64_ZERO  # |A'y|
    var sum = D64_ZERO     # every size added: not finite where a number is not
    var left_x = D64_ZERO
    var along = D64_ZERO   # x'(P x + A'y + c)
    var cx = D64_ZERO
    for j in range(n):  # native data loop (over the variables)
        var r = ws[L.rx + j]
        sum = dadd(sum, dabs(r))
        left_x = dmax(left_x, dabs(r))
        along = dadd(along, dmul(r, ws[L.x + j]))
        cx = dadd(cx, dmul(ws[L.c + j], ws[L.x + j]))
        bent = dmax(bent, dabs(ws[L.rhs + j]))
        pulled = dmax(pulled, dabs(ws[L.res + j]))
    var left_p = D64_ZERO
    var meets = D64_ZERO   # |A x + s|
    var by = D64_ZERO
    var gap = D64_ZERO
    var across = D64_ZERO  # y'A x
    for i in range(g.m):  # native data loop (over the rows)
        var r = ws[L.rp + i]
        var y = ws[L.y + i]
        var whole = dadd(r, ws[L.b + i])
        sum = dadd(sum, dabs(r))
        left_p = dmax(left_p, dabs(r))
        meets = dmax(meets, dabs(whole))
        by = dadd(by, dmul(ws[L.b + i], y))
        gap = dadd(gap, dmul(ws[L.s + i], y))
        across = dadd(across, dmul(y, dsub(whole, ws[L.s + i])))
    # x'P x = x'(P x + A'y + c) - y'A x - c'x
    var curve = dsub(dsub(along, across), cx)
    var objective = dadd(dmul(D64_HALF, curve), cx)
    var mu = ddiv(gap, dfrom_int(max(g.blocks(), 1)))
    var measure = dmax(dmax(ddiv(left_p, ws[L.sc + SC_BNORM]), ddiv(left_x, ws[L.sc + SC_CNORM])),
                       ddiv(dabs(gap), dmax(D64_ONE, dabs(objective))))
    var best = ws[L.sc + SC_BEST]
    var finite = dlt(dadd(sum, dadd(dabs(gap), dabs(objective))), D64_INF)
    var better = finite and dlt(measure, best)
    ws[L.sc + _SC_KEEP] = UInt64(1) if better else UInt64(0)
    ws[L.sc + SC_MU] = mu
    var nit = Int(ws[L.sc + SC_NIT])
    var status = -1
    if better:
        ws[L.sc + SC_BEST] = measure
        ws[L.sc + SC_BEST_MU] = mu
        ws[L.sc + SC_OBJ] = objective
        ws[L.sc + SC_STALLS] = 0
    else:
        ws[L.sc + SC_STALLS] = ws[L.sc + SC_STALLS] + 1
    var met = dle(best, eps)  # (an iterate before this one)
    if better and dle(measure, _TIGHT):
        status = ST_SOLVED
    elif met and not (finite and dle(measure, dmul(D64_HALF, best))):
        status = ST_SOLVED
    elif not finite:
        status = ST_NUMERICAL
    elif not dle(ws[L.sc + SC_BEST], eps):
        var falls = dmul(_CERTAIN, dneg(cx))
        var cmax = ws[L.sc + SC_CMAX]
        if dlt(by, D64_ZERO) and dle(dmul(ws[L.sc + SC_BMAX], pulled), dmul(_CERTAIN, dneg(by))):
            status = ST_INFEASIBLE
        elif dlt(cx, D64_ZERO) and dle(dmul(cmax, meets), falls) and dle(dmul(cmax, bent), dmul(ws[L.sc + SC_PMAX], falls)):
            status = ST_UNBOUNDED
    if status < 0 and nit >= Int(pi[PW_MAXIT]):
        status = ST_SOLVED if dle(ws[L.sc + SC_BEST], eps) else ST_LIMIT
    if status < 0 and Int(ws[L.sc + SC_STALLS]) >= CV_STALLS:
        status = ST_NUMERICAL
    if status < 0:
        ws[L.sc + SC_NIT] = UInt64(nit + 1)
        return
    ws[L.sc + SC_STATUS] = UInt64(status)
    ws[L.sc + SC_RUN] = 0
    if better:  # (the run is over, and `CS_KEEP` with it: the last iterate is kept here)
        for j in range(n):  # native data loop (over the variables)
            ws[L.kept_x + j] = ws[L.x + j]
        for i in range(g.m):  # native data loop (over the rows)
            ws[L.kept_y + i] = ws[L.y + i]
            ws[L.kept_s + i] = ws[L.s + i]


@always_inline
def _published(holds: Bool, v: D64) -> Float32:
    return dto_f32(v) if holds else _nd_nan()


@always_inline
def _answer(L: CvLayout, g: CvShape, R: CvAnswer, pi: VI, ws: VW, which: Int, t: Int):
    """x; an equation's multiplier; a block's y and s, made complementary (module note, THE ANSWER). NaN where there is no answer; at the
    iteration limit the best iterate."""
    var n = g.n
    var status = Int(ws[L.sc + SC_STATUS])
    var holds = status == ST_SOLVED or status == ST_LIMIT
    if t < n:
        R.x[which * n + t] = _published(holds, ws[L.kept_x + t])
        return
    var kappa = ws[L.sc + SC_KAPPA]
    var join = pi[PW_JOIN] != 0
    if t < L.nr:
        var i = t - n
        var v = ddiv(dmul(ws[L.rho + i], ws[L.kept_y + i]), kappa)
        R.y[which * (g.m if join else g.z) + i] = _published(holds, v)
        if join:
            R.s[which * g.m + i] = _published(holds, D64_ZERO)
        return
    var u = t - L.nr
    var first = g.first(pi, u)
    var end = g.end(pi, u)
    # y - s in kept_s' place, then its two eigenvalues: y is the part above 0
    for i in range(first, end):  # native data loop (over the block's rows)
        ws[L.tmp + i] = dsub(ws[L.kept_y + i], ws[L.kept_s + i])
    var head = ws[L.tmp + first]
    var r = _tail(ws, L.tmp, first, end)
    var above = dmax(D64_ZERO, dadd(head, r))
    var below = dmax(D64_ZERO, dsub(head, r))
    var mean = dmul(D64_HALF, dadd(above, below))
    var slope = ddiv(dmul(D64_HALF, dsub(above, below)), r) if dlt(D64_ZERO, r) else D64_ZERO
    for i in range(first, end):  # native data loop (as above)
        var v = ws[L.tmp + i]
        var y = mean if i == first else dmul(slope, v)
        if dle(r, head):  # (v is in the cone: itself, with no rounding)
            y = v
        elif dle(r, dneg(head)):
            y = D64_ZERO
        var s = dsub(y, v)
        var rho = ws[L.rho + i]
        var out_y = _published(holds, ddiv(dmul(rho, y), kappa))
        var out_s = _published(holds, ddiv(s, rho))
        if join:
            R.y[which * g.m + i] = out_y
            R.s[which * g.m + i] = out_s
        else:
            R.y_rows[which * (g.m - g.z) + i - g.z] = out_y
            R.s[which * (g.m - g.z) + i - g.z] = out_s


@always_inline
def _ended(L: CvLayout, g: CvShape, C: CvProgram, R: CvAnswer, pi: VI, ws: VW, which: Int):
    """The objective, the counts, and whether every block is strictly complementary."""
    var status = Int(ws[L.sc + SC_STATUS])
    var strict = status == ST_SOLVED
    var near = dmax(_FLOOR, dmul(_THIRTY_TWO, dsqrt(dabs(ws[L.sc + SC_BEST_MU]))))
    for u in range(g.blocks()):  # native data loop (over the blocks)
        var first = g.first(pi, u)
        var end = g.end(pi, u)
        var acc = D64_ZERO
        for i in range(first + 1, end):  # native data loop (over the block's rows)
            var v = dsub(ws[L.kept_y + i], ws[L.kept_s + i])
            acc = dadd(acc, dmul(v, v))
        var r = dsqrt(acc)
        var head = dsub(ws[L.kept_y + first], ws[L.kept_s + first])
        if dle(dmin(dabs(dadd(head, r)), dabs(dsub(head, r))), near):
            strict = False
    var objective = dadd(ddiv(ws[L.sc + SC_OBJ], ws[L.sc + SC_KAPPA]), program_constant(C, pi, which, g.n))
    R.objective[which] = _published(status == ST_SOLVED or status == ST_LIMIT, objective)
    R.status[which] = Int32(status)
    R.iterations[which] = Int32(Int(ws[L.sc + SC_NIT]))
    R.differentiable[which] = Int32(1) if strict else Int32(0)


# ================================================================================================ one problem in one thread


@fieldwise_init
struct ConeRun(ImplicitlyCopyable, Movable):
    """What every stage of one problem reads: its places, its sizes, the caller's arrays and its own words."""
    var L: CvLayout
    var g: CvShape
    var C: CvProgram
    var R: CvAnswer
    var pi: VI
    var ws: VW
    var which: Int
    var eps: D64


@always_inline
def cs_go[S: Int, PAR: Bool](r: ConeRun, arg: Int = 0):
    """Stage S, its cells one after another, or (`PAR`: one large problem on the host) across the host's cores."""
    var count = cs_count[S](r.L, r.g)
    comptime if PAR:
        from core.host_parallel import host_parallelize

        def unit(t: Int) {imm r, imm arg}:
            cone_cell[S](r.L, r.g, r.C, r.R, r.pi, r.ws, r.which, r.eps, arg, t)

        host_parallelize(unit, count, count * cs_span[S](r.L, r.g))
    else:
        for t in range(count):  # native data loop (over the cells of one stage)
            cone_cell[S](r.L, r.g, r.C, r.R, r.pi, r.ws, r.which, r.eps, arg, t)


@always_inline
def cone_problem[PAR: Bool](which: Int, C: CvProgram, R: CvAnswer, pi: VI, ws: VW, eps: D64):
    """Problem `which` of a batch, its stages one after another; `ws` its own `CvLayout.total` words. cvxlayers/device.mojo
    `_cone_spread` queues the same stages in the same order."""
    var g = cv_shape(pi)
    var L = CvLayout(g, False)
    var r = ConeRun(L, g, C, R, pi, ws, which, eps)
    cs_go[CS_COST, PAR](r)
    cs_go[CS_ROW, PAR](r)
    cs_go[CS_SCALES, PAR](r)
    cs_go[CS_APPLY, PAR](r)
    # one loop holds the one factor and the one solve (a kernel on Apple holds a function as often as it is called): `part` 3 the test of
    # P's curvature, 2 the start, 0 the predictor, 1 the corrector
    var part = 3 if pi[PW_FORM] == Int32(FORM_MATRIX) else 2
    if part == 2:
        cs_go[CS_CONVEX, PAR](r)
    while part == 3 or ws[L.sc + SC_RUN] != 0:  # native data loop (over the directions: two an iteration, at most `max_iter` iterations)
        if part == 3:
            cs_go[CS_CURVED, PAR](r)
        elif part != 1:
            cs_go[CS_SCALING, PAR](r, 0 if part == 2 else 1)
            cs_go[CS_SYSTEM, PAR](r)
        if part != 1:
            sy_factor[PAR](L, ws)
        if part == 3:
            cs_go[CS_CONVEX, PAR](r)
            part = 2
            continue
        cs_go[CS_TARGET, PAR](r, part)
        cs_go[CS_RIGHT, PAR](r, 1 if part == 2 else 0)
        sy_go[SY_COPY, PAR](L, ws, 0)
        for turn in range(1 + CV_REFINE):  # small-loop(the solve, then its refinements)
            if turn > 0:
                cs_go[CS_TIMES, PAR](r)
                cs_go[CS_RESIDUAL, PAR](r)
            sy_solve[PAR](L, ws, 0 if turn == 0 else 1)
            if turn > 0:
                sy_go[SY_ADD, PAR](L, ws, 0)
        if part == 2:
            cs_go[CS_BEGIN, PAR](r)
            cs_go[CS_SHIFT, PAR](r)
            cs_go[CS_INSIDE, PAR](r)
        else:
            cs_go[CS_DIRECTION, PAR](r)
            cs_go[CS_STEP, PAR](r, part)
        if part == 0:
            part = 1
            continue
        if part == 1:
            cs_go[CS_MOVE, PAR](r)
        cs_go[CS_LEFT, PAR](r)
        cs_go[CS_TEST, PAR](r)
        cs_go[CS_KEEP, PAR](r)
        part = 0
    cs_go[CS_ANSWER, PAR](r)
    cs_go[CS_ENDED, PAR](r)

