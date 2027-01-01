# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ARITHMETIC OF scipy.integrate.solve_bvp (lane w751), one function a launch, a node, an interval or a pair of
blocks a unit: `quad_cell` (optimize/quad_cells.mojo) calls `bvp_cell` for the launches from BV_FIRST on, so the host
column and the device kernel share it. The driver: optimize/bvp.mojo.

THE COLLOCATION SYSTEM (J. Kierzenka, L. F. Shampine, ACM TOMS 27, 2001, 299-316; scipy's `_bvp.py`) has m nodes of n
values and k parameters: for each interval i one block of n rows  A_i v_i + C_i v_(i+1) + P_i p = r_i,  then n + k rows
of the boundary conditions in v_0, v_(m-1) and p.

ITS SOLUTION is by pairs of neighbouring blocks (S. J. Wright, "Stable parallel algorithms for two-point boundary value
problems", SIAM J. Sci. Stat. Comput. 13, 1992, 742-764): the node between two blocks appears in them alone; the
Householder reflections that make [C_i; A_(i+1)] triangular leave n rows that give that node from its two neighbours,
and n rows that no longer hold it, a block of the next level. Every pair of a level is a unit; after log2 of the
intervals one block is left, which with the boundary conditions is a dense system of 2 n + k unknowns, solved with
partial pivoting. The factors are kept: a Newton step with the same Jacobian passes only a right-hand side.

float64 words (core/d64_words.mojo), the programs' values too (usermodel/eval.mojo over 64-bit words). No allocation, no
module state.

THE WORDS: the first BVH_LEN words of the column hold the sizes and the places of the parts (integers, BVH_*); a node's
values stand together (node q's from q n on). A block is n rows of W = 2 n + k words: the left node's columns, the right
one's, the parameters'. An eliminated pair is its 2 n x n reflections and triangle, n factors, and its n x W first
rows. The core is its W x W factors, W exchanges, W row scales, W words of work and whether it is singular."""
from cholesky.trsm_cell import trsm_term_d64
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_TWO, D64_HALF, D64_NAN, dabs, dadd, ddiv, deq, dfrom_int, dgt, dlt, dmul, dneg, dsqrt,
    dsub,
)
from optimize.points_asked_cells import EV_ASK, EV_PLAN, EV_TAKE, pa_forward, pa_gradient
from optimize.quad_words import QUAD_RUN, QuadArgs
from usermodel.eval import um_jacobian_column

comptime _W = MutPointer[UInt64, MutAnyOrigin]

# ---- the places (integers) at the head of the column's words
comptime BVH_N = 0       # n, k, m, whether there is a singular term
comptime BVH_K = 1
comptime BVH_M = 2
comptime BVH_SINGULAR = 4
comptime BVH_S = 5       # S, B = I - S+ S, D = (I - S)+ (n x n each)
comptime BVH_B = 6
comptime BVH_D = 7
comptime BVH_NUMBERS = 8  # BVN_*
comptime BVH_WORK = 9    # n (n + k + 1) words of the one node at x = a
comptime BVH_X = 10      # the nodes, their intervals, the middles
comptime BVH_H = 11
comptime BVH_XM = 12
comptime BVH_F = 13      # f at the nodes, y and f at the middles, the collocation residuals
comptime BVH_YM = 14
comptime BVH_FM = 15
comptime BVH_R = 16
comptime BVH_LEN = 24
# ---- BVN_*: the first node, the step's length, the tolerance, sqrt(3 / 7)
comptime BVN_A = 0
comptime BVN_ALPHA = 1
comptime BVN_TOL = 2
comptime BVN_LOBATTO = 3
comptime BVN_LEN = 4

# ---- the launches
comptime BV_FIRST = 21
comptime BV_ROWS = 21      # one node's inputs of the program
comptime BV_RHS = 22       # the singular term into f at one node
comptime BV_MIDDLE = 23    # y at one middle
comptime BV_RESIDUAL = 24  # one interval's residual
comptime BV_ENDS = 25      # the inputs of the boundary conditions' program
comptime BV_JAC = 26       # one point's Jacobian of a program
comptime BV_JAC_RHS = 27   # the singular term into it
comptime BV_BLOCK = 28     # one interval's block
comptime BV_FACTOR = 29    # one pair of blocks into one
comptime BV_FORWARD = 30   # the pair's right-hand sides
comptime BV_CORE = 31      # the last block and the boundary conditions, factored
comptime BV_CORE_SOLVE = 32
comptime BV_BACK = 33      # the node between a pair
comptime BV_TRIAL = 34     # one node of y - alpha step
comptime BV_COST = 35      # one run of the step's squares
comptime BV_UNMET = 36     # one run of the residuals above the tolerance
comptime BV_POINTS = 37    # the spline and its slope at a Lobatto point
comptime BV_RMS = 38       # one interval's residual norm
comptime BV_MESH = 39      # the spline at one node of the next mesh
comptime BV_SPLINE = 40    # one interval's coefficients

comptime _FOUR = UInt64(0x4010000000000000)
comptime _SIX = UInt64(0x4018000000000000)
comptime _TWELVE = UInt64(0x4028000000000000)
comptime _EIGHTH = UInt64(0x3FC0000000000000)
#: below it a pivot of the scaled core counts as 0
comptime _TINY_PIVOT = UInt64(0x3CD0000000000000)  # 2^-50


@always_inline
def bvp_block_words(n: Int, k: Int) -> Int:
    return n * (2 * n + k)


@always_inline
def bvp_pair_words(n: Int, k: Int) -> Int:
    return n * (2 * n + 1 + 2 * n + k)


@always_inline
def bvp_core_words(n: Int, k: Int) -> Int:
    var width = 2 * n + k
    return width * (width + 3) + 1


@always_inline
def _at(w: _W, field: Int) -> _W:
    """A part's first word."""
    return w.unsafe_offset(Int(w[unsafe_offset=field]))


@always_inline
def _dot_row(m: _W, x: _W, n: Int) -> D64:
    var s = D64_ZERO
    for j in range(n):  # the row
        s = dadd(s, dmul(m[unsafe_offset=j], x[unsafe_offset=j]))
    return s


# ---------------------------------------------------------------- the residuals


@always_inline
def _rows(u: Int, a: QuadArgs, w: _W):
    """BV_ROWS. i1 the points' x, i2 their y, i3 p, i4 the inputs (1 + n + k words a point)."""
    var n = Int(w[unsafe_offset=BVH_N])
    var k = Int(w[unsafe_offset=BVH_K])
    var dst = w.unsafe_offset(a.i4 + u * (1 + n + k))
    dst[unsafe_offset=0] = w[unsafe_offset=a.i1 + u]
    for e in range(n):  # the values
        dst[unsafe_offset=1 + e] = w[unsafe_offset=a.i2 + u * n + e]
    for e in range(k):  # the parameters
        dst[unsafe_offset=1 + n + e] = w[unsafe_offset=a.i3 + e]


@always_inline
def _rhs(u: Int, a: QuadArgs, w: _W):
    """BV_RHS. i1 the points' x and i4 its stride, i2 their y and i5 its stride, i3 their f: f + S y / (x - a), or D f at
    x = a."""
    var n = Int(w[unsafe_offset=BVH_N])
    var start = _at(w, BVH_NUMBERS)[unsafe_offset=BVN_A]
    var x = w[unsafe_offset=a.i1 + u * a.i4]
    var f = w.unsafe_offset(a.i3 + u * n)
    if deq(x, start):
        var kept = _at(w, BVH_WORK)
        for e in range(n):  # the values
            kept[unsafe_offset=e] = f[unsafe_offset=e]
        var d = _at(w, BVH_D)
        for e in range(n):  # the values
            f[unsafe_offset=e] = _dot_row(d.unsafe_offset(e * n), kept, n)
        return
    var s = _at(w, BVH_S)
    for e in range(n):  # the values
        f[unsafe_offset=e] = dadd(f[unsafe_offset=e], ddiv(_dot_row(s.unsafe_offset(e * n), w.unsafe_offset(a.i2 + u * a.i5), n), dsub(x, start)))


@always_inline
def _middle(u: Int, a: QuadArgs, w: _W):
    """BV_MIDDLE. i2 the nodes' y."""
    var n = Int(w[unsafe_offset=BVH_N])
    var h = _at(w, BVH_H)[unsafe_offset=u]
    var y = w.unsafe_offset(a.i2 + u * n)
    var f = _at(w, BVH_F).unsafe_offset(u * n)
    var dst = _at(w, BVH_YM).unsafe_offset(u * n)
    for e in range(n):  # the values
        dst[unsafe_offset=e] = dsub(dmul(D64_HALF, dadd(y[unsafe_offset=n + e], y[unsafe_offset=e])), dmul(dmul(_EIGHTH, h), dsub(f[unsafe_offset=n + e], f[unsafe_offset=e])))


@always_inline
def _residual(u: Int, a: QuadArgs, w: _W):
    """BV_RESIDUAL. i2 the nodes' y."""
    var n = Int(w[unsafe_offset=BVH_N])
    var h = ddiv(_at(w, BVH_H)[unsafe_offset=u], _SIX)
    var y = w.unsafe_offset(a.i2 + u * n)
    var f = _at(w, BVH_F).unsafe_offset(u * n)
    var fm = _at(w, BVH_FM).unsafe_offset(u * n)
    var dst = _at(w, BVH_R).unsafe_offset(u * n)
    for e in range(n):  # the values
        dst[unsafe_offset=e] = dsub(dsub(y[unsafe_offset=n + e], y[unsafe_offset=e]), dmul(h, dadd(dadd(f[unsafe_offset=e], f[unsafe_offset=n + e]), dmul(_FOUR, fm[unsafe_offset=e]))))


@always_inline
def _ends(a: QuadArgs, w: _W):
    """BV_ENDS. i2 the nodes' y, i3 p, i4 the inputs: y(a), y(b), p."""
    var n = Int(w[unsafe_offset=BVH_N])
    var last = a.i2 + (Int(w[unsafe_offset=BVH_M]) - 1) * n
    for e in range(n):  # the values
        w[unsafe_offset=a.i4 + e] = w[unsafe_offset=a.i2 + e]
        w[unsafe_offset=a.i4 + n + e] = w[unsafe_offset=last + e]
    for e in range(Int(w[unsafe_offset=BVH_K])):  # the parameters
        w[unsafe_offset=a.i4 + 2 * n + e] = w[unsafe_offset=a.i3 + e]


# ---------------------------------------------------------------- the Jacobian


@always_inline
def _jacobian[EV: Int](u: Int, a: QuadArgs, plan: _W, w: _W, scr: _W):
    """BV_JAC. i1 the inputs (i3 words a point), i2 the Jacobians, i4 the inputs left out at the front, i5 the outputs,
    i6 a forward pass's words, i9 the plan's place: d output e / d input i4 + c at [e][c], exact derivatives of the
    program, a tangent pass a column. EV_ASK, EV_TAKE (optimize/points_asked_cells.mojo): of a program that calls functions of
    the library the replay's own derivative, a pull a row."""
    var pl = plan.unsafe_offset(a.i9)
    var width = a.i3 - a.i4
    var dst = w.unsafe_offset(a.i2 + u * a.i5 * width)
    comptime if EV == EV_TAKE:
        var rows = pa_gradient[DType.uint64](pl, scr, 0)
        for e in range(a.i5):  # the outputs
            for c in range(width):  # the columns
                dst[unsafe_offset=e * width + c] = rows[unsafe_offset=e * a.i3 + a.i4 + c]
        return
    var src = w.unsafe_offset(a.i1 + u * a.i3)
    for e in range(a.i3):  # the program's inputs: its first scratch words, in order
        scr[unsafe_offset=e] = src[unsafe_offset=e]
    pa_forward[EV, DType.uint64](pl, scr, 0)
    comptime if EV == EV_ASK:
        return
    var tan = scr.unsafe_offset(a.i6)
    var col = tan.unsafe_offset(a.i6)
    for c in range(width):  # the columns
        um_jacobian_column[DType.uint64](pl, scr, tan, a.i4 + c, col)
        for e in range(a.i5):  # the outputs
            dst[unsafe_offset=e * width + c] = col[unsafe_offset=e]


@always_inline
def _jacobian_rhs(u: Int, a: QuadArgs, w: _W):
    """BV_JAC_RHS. i1 the points' x, i2 their Jacobians: + S / (x - a) in y's columns, or D times all at x = a."""
    var n = Int(w[unsafe_offset=BVH_N])
    var width = n + Int(w[unsafe_offset=BVH_K])
    var start = _at(w, BVH_NUMBERS)[unsafe_offset=BVN_A]
    var x = w[unsafe_offset=a.i1 + u]
    var g = w.unsafe_offset(a.i2 + u * n * width)
    if deq(x, start):
        var kept = _at(w, BVH_WORK)
        for e in range(n * width):  # the Jacobian
            kept[unsafe_offset=e] = g[unsafe_offset=e]
        var d = _at(w, BVH_D)
        for e in range(n):  # the rows
            for c in range(width):  # the columns
                var s = D64_ZERO
                for j in range(n):  # the row of D
                    s = dadd(s, dmul(d[unsafe_offset=e * n + j], kept[unsafe_offset=j * width + c]))
                g[unsafe_offset=e * width + c] = s
        return
    var s = _at(w, BVH_S)
    for e in range(n):  # the rows
        for c in range(n):  # y's columns
            g[unsafe_offset=e * width + c] = dadd(g[unsafe_offset=e * width + c], ddiv(s[unsafe_offset=e * n + c], dsub(x, start)))


@always_inline
def _block(u: Int, a: QuadArgs, w: _W):
    """BV_BLOCK. i1 the nodes' Jacobians, i2 the middles', i3 the blocks. scipy's `construct_global_jac`."""
    var n = Int(w[unsafe_offset=BVH_N])
    var k = Int(w[unsafe_offset=BVH_K])
    var width = n + k
    var h = _at(w, BVH_H)[unsafe_offset=u]
    var h6 = ddiv(h, _SIX)
    var h12 = ddiv(dmul(h, h), _TWELVE)
    var g0 = w.unsafe_offset(a.i1 + u * n * width)
    var g1 = g0.unsafe_offset(n * width)
    var gm = w.unsafe_offset(a.i2 + u * n * width)
    var dst = w.unsafe_offset(a.i3 + u * bvp_block_words(n, k))
    var cols = 2 * n + k
    for e in range(n):  # the rows
        var own = dst.unsafe_offset(e * cols)
        for c in range(n):  # the nodes' columns
            var t0 = D64_ZERO
            var t1 = D64_ZERO
            for j in range(n):  # the middle's row
                t0 = dadd(t0, dmul(gm[unsafe_offset=e * width + j], g0[unsafe_offset=j * width + c]))
                t1 = dadd(t1, dmul(gm[unsafe_offset=e * width + j], g1[unsafe_offset=j * width + c]))
            var one = D64_ONE if e == c else D64_ZERO
            var twice = dmul(D64_TWO, gm[unsafe_offset=e * width + c])
            own[unsafe_offset=c] = dsub(dsub(dneg(one), dmul(h6, dadd(g0[unsafe_offset=e * width + c], twice))), dmul(h12, t0))
            own[unsafe_offset=n + c] = dadd(dsub(one, dmul(h6, dadd(g1[unsafe_offset=e * width + c], twice))), dmul(h12, t1))
        for c in range(n, width):  # the parameters' columns
            var t = D64_ZERO
            for j in range(n):  # the middle's row
                t = dadd(t, dmul(gm[unsafe_offset=e * width + j], dsub(g0[unsafe_offset=j * width + c], g1[unsafe_offset=j * width + c])))
            var middle = dadd(gm[unsafe_offset=e * width + c], dmul(dmul(_EIGHTH, h), t))
            own[unsafe_offset=n + c] = dneg(dmul(h6, dadd(dadd(g0[unsafe_offset=e * width + c], g1[unsafe_offset=e * width + c]), dmul(_FOUR, middle))))


# ---------------------------------------------------------------- the linear system


@always_inline
def _factor(u: Int, a: QuadArgs, w: _W):
    """BV_FACTOR. i1 a level's blocks, i2 the next level's, i3 the level's count, i4 its pairs. A last block without a
    neighbour goes on as it is."""
    var n = Int(w[unsafe_offset=BVH_N])
    var k = Int(w[unsafe_offset=BVH_K])
    var cols = 2 * n + k
    var size = bvp_block_words(n, k)
    var first = w.unsafe_offset(a.i1 + 2 * u * size)
    var low = w.unsafe_offset(a.i2 + u * size)
    if 2 * u + 1 >= a.i3:
        for e in range(size):  # the block
            low[unsafe_offset=e] = first[unsafe_offset=e]
        return
    var second = first.unsafe_offset(size)
    var q = w.unsafe_offset(a.i4 + u * bvp_pair_words(n, k))
    var tau = q.unsafe_offset(2 * n * n)
    var top = tau.unsafe_offset(n)
    for r in range(n):  # the rows
        for c in range(n):  # the columns of the node between, then of the outer ones
            q[unsafe_offset=r * n + c] = first[unsafe_offset=r * cols + n + c]
            q[unsafe_offset=(n + r) * n + c] = second[unsafe_offset=r * cols + c]
            top[unsafe_offset=r * cols + c] = first[unsafe_offset=r * cols + c]
            top[unsafe_offset=r * cols + n + c] = D64_ZERO
            low[unsafe_offset=r * cols + c] = D64_ZERO
            low[unsafe_offset=r * cols + n + c] = second[unsafe_offset=r * cols + n + c]
        for c in range(2 * n, cols):  # the parameters' columns
            top[unsafe_offset=r * cols + c] = first[unsafe_offset=r * cols + c]
            low[unsafe_offset=r * cols + c] = second[unsafe_offset=r * cols + c]
    var broken = False
    for c in range(n):  # the reflections
        var x0 = q[unsafe_offset=c * n + c]
        var rest = D64_ZERO
        for r in range(c + 1, 2 * n):  # the column below the diagonal
            rest = dadd(rest, dmul(q[unsafe_offset=r * n + c], q[unsafe_offset=r * n + c]))
        tau[unsafe_offset=c] = D64_ZERO
        if rest == D64_ZERO:
            broken = broken or deq(x0, D64_ZERO)
            continue
        var beta = dsqrt(dadd(dmul(x0, x0), rest))
        if dgt(x0, D64_ZERO):
            beta = dneg(beta)
        var scale = ddiv(D64_ONE, dsub(x0, beta))
        var t = ddiv(dsub(beta, x0), beta)
        for r in range(c + 1, 2 * n):  # the reflection's vector
            q[unsafe_offset=r * n + c] = dmul(q[unsafe_offset=r * n + c], scale)
        q[unsafe_offset=c * n + c] = beta
        tau[unsafe_offset=c] = t
        for j in range(c + 1, n):  # the node's other columns
            var s = q[unsafe_offset=c * n + j]
            for r in range(c + 1, 2 * n):  # the rows
                s = dadd(s, dmul(q[unsafe_offset=r * n + c], q[unsafe_offset=r * n + j]))
            s = dmul(s, t)
            q[unsafe_offset=c * n + j] = dsub(q[unsafe_offset=c * n + j], s)
            for r in range(c + 1, 2 * n):  # the rows
                q[unsafe_offset=r * n + j] = dsub(q[unsafe_offset=r * n + j], dmul(q[unsafe_offset=r * n + c], s))
        for j in range(cols):  # the outer columns
            _reflect(q, c, t, n, top.unsafe_offset(j), low.unsafe_offset(j), cols)
    if broken:  # the node between is not determined: the last system is told by a NaN
        for e in range(size):  # the block
            low[unsafe_offset=e] = D64_NAN


@always_inline
def _reflect(q: _W, c: Int, t: D64, n: Int, top: _W, low: _W, stride: Int):
    """Reflection c on one column whose first n entries stand at `top`, the others at `low`, `stride` words apart."""
    var s = top[unsafe_offset=c * stride]
    for r in range(c + 1, n):  # the first rows
        s = dadd(s, dmul(q[unsafe_offset=r * n + c], top[unsafe_offset=r * stride]))
    for r in range(n):  # the others
        s = dadd(s, dmul(q[unsafe_offset=(n + r) * n + c], low[unsafe_offset=r * stride]))
    s = dmul(s, t)
    top[unsafe_offset=c * stride] = dsub(top[unsafe_offset=c * stride], s)
    for r in range(c + 1, n):  # the first rows
        top[unsafe_offset=r * stride] = dsub(top[unsafe_offset=r * stride], dmul(q[unsafe_offset=r * n + c], s))
    for r in range(n):  # the others
        low[unsafe_offset=r * stride] = dsub(low[unsafe_offset=r * stride], dmul(q[unsafe_offset=(n + r) * n + c], s))


@always_inline
def _forward(u: Int, a: QuadArgs, w: _W):
    """BV_FORWARD. i1 a level's right-hand sides (n words a block), i2 the next level's, i3 the level's count, i4 its
    pairs, i5 the pairs' own n words."""
    var n = Int(w[unsafe_offset=BVH_N])
    var first = w.unsafe_offset(a.i1 + 2 * u * n)
    var low = w.unsafe_offset(a.i2 + u * n)
    if 2 * u + 1 >= a.i3:
        for e in range(n):  # the block's
            low[unsafe_offset=e] = first[unsafe_offset=e]
        return
    var q = w.unsafe_offset(a.i4 + u * bvp_pair_words(n, Int(w[unsafe_offset=BVH_K])))
    var tau = q.unsafe_offset(2 * n * n)
    var top = w.unsafe_offset(a.i5 + u * n)
    for e in range(n):  # the two blocks'
        top[unsafe_offset=e] = first[unsafe_offset=e]
        low[unsafe_offset=e] = first[unsafe_offset=n + e]
    for c in range(n):  # the reflections
        if tau[unsafe_offset=c] != D64_ZERO:
            _reflect(q, c, tau[unsafe_offset=c], n, top, low, 1)


@always_inline
def _core(a: QuadArgs, w: _W):
    """BV_CORE. i1 the last block, i2 the boundary conditions' Jacobian (n + k rows), i3 the core. Rows scaled to a
    largest entry of 1, partial pivoting."""
    var n = Int(w[unsafe_offset=BVH_N])
    var k = Int(w[unsafe_offset=BVH_K])
    var size = 2 * n + k
    var m = w.unsafe_offset(a.i3)
    var swaps = m.unsafe_offset(size * size)
    var scales = swaps.unsafe_offset(size)
    var flag = scales.unsafe_offset(2 * size)
    flag[unsafe_offset=0] = UInt64(0)
    for r in range(size):  # the rows
        var src = w.unsafe_offset(a.i1 + r * size) if r < n else w.unsafe_offset(a.i2 + (r - n) * size)
        var most = D64_ZERO
        for c in range(size):  # the columns
            if not dlt(dabs(src[unsafe_offset=c]), most):
                most = dabs(src[unsafe_offset=c])
        var scale = ddiv(D64_ONE, most) if dgt(most, D64_ZERO) else D64_ZERO
        scales[unsafe_offset=r] = scale
        for c in range(size):  # the columns
            m[unsafe_offset=r * size + c] = dmul(src[unsafe_offset=c], scale)
    for c in range(size):  # the pivots
        var best = c
        for r in range(c + 1, size):  # the rows below
            if dgt(dabs(m[unsafe_offset=r * size + c]), dabs(m[unsafe_offset=best * size + c])):
                best = r
        swaps[unsafe_offset=c] = UInt64(best)
        if not dgt(dabs(m[unsafe_offset=best * size + c]), _TINY_PIVOT):  # (a NaN too)
            flag[unsafe_offset=0] = UInt64(1)
            return
        if best != c:
            for j in range(size):  # the row
                var held = m[unsafe_offset=c * size + j]
                m[unsafe_offset=c * size + j] = m[unsafe_offset=best * size + j]
                m[unsafe_offset=best * size + j] = held
        for r in range(c + 1, size):  # the rows below
            var l = ddiv(m[unsafe_offset=r * size + c], m[unsafe_offset=c * size + c])
            m[unsafe_offset=r * size + c] = l
            for j in range(c + 1, size):  # the row
                m[unsafe_offset=r * size + j] = trsm_term_d64(l, m[unsafe_offset=c * size + j], m[unsafe_offset=r * size + j])


@always_inline
def _core_solve(a: QuadArgs, w: _W):
    """BV_CORE_SOLVE. i1 the last block's right-hand side, i2 the boundary conditions' residual, i3 the core, i4 the
    step (a node's n words each, then p's)."""
    var n = Int(w[unsafe_offset=BVH_N])
    var k = Int(w[unsafe_offset=BVH_K])
    var size = 2 * n + k
    var m = w.unsafe_offset(a.i3)
    var swaps = m.unsafe_offset(size * size)
    var scales = swaps.unsafe_offset(size)
    var b = scales.unsafe_offset(size)
    for r in range(size):  # the rows
        b[unsafe_offset=r] = dmul(w[unsafe_offset=a.i1 + r] if r < n else w[unsafe_offset=a.i2 + r - n], scales[unsafe_offset=r])
    for c in range(size):  # the exchanges, as they were made
        var best = Int(swaps[unsafe_offset=c])
        var held = b[unsafe_offset=c]
        b[unsafe_offset=c] = b[unsafe_offset=best]
        b[unsafe_offset=best] = held
    for r in range(size):  # forward
        for j in range(r):  # the row
            b[unsafe_offset=r] = trsm_term_d64(m[unsafe_offset=r * size + j], b[unsafe_offset=j], b[unsafe_offset=r])
    var r = size - 1
    while r >= 0:  # backward
        for j in range(r + 1, size):  # the row
            b[unsafe_offset=r] = trsm_term_d64(m[unsafe_offset=r * size + j], b[unsafe_offset=j], b[unsafe_offset=r])
        b[unsafe_offset=r] = ddiv(b[unsafe_offset=r], m[unsafe_offset=r * size + r])
        r -= 1
    var nodes = Int(w[unsafe_offset=BVH_M])
    for e in range(n):  # the outer nodes
        w[unsafe_offset=a.i4 + e] = b[unsafe_offset=e]
        w[unsafe_offset=a.i4 + (nodes - 1) * n + e] = b[unsafe_offset=n + e]
    for e in range(k):  # the parameters
        w[unsafe_offset=a.i4 + nodes * n + e] = b[unsafe_offset=2 * n + e]


@always_inline
def _back(u: Int, a: QuadArgs, w: _W):
    """BV_BACK. i1 the intervals a block of the level spans, i3 the level's count, i4 its pairs, i5 their right-hand
    sides, i6 the step."""
    if 2 * u + 1 >= a.i3:
        return
    var n = Int(w[unsafe_offset=BVH_N])
    var k = Int(w[unsafe_offset=BVH_K])
    var cols = 2 * n + k
    var nodes = Int(w[unsafe_offset=BVH_M])
    var q = w.unsafe_offset(a.i4 + u * bvp_pair_words(n, k))
    var top = q.unsafe_offset(2 * n * n).unsafe_offset(n)
    var b = w.unsafe_offset(a.i5 + u * n)
    var v = w.unsafe_offset(a.i6)
    var left = v.unsafe_offset(2 * u * a.i1 * n)
    var right = v.unsafe_offset(min((2 * u + 2) * a.i1, nodes - 1) * n)
    var own = v.unsafe_offset((2 * u + 1) * a.i1 * n)
    var p = v.unsafe_offset(nodes * n)
    var r = n - 1
    while r >= 0:  # the rows, last first
        var s = b[unsafe_offset=r]
        for c in range(n):  # the outer nodes' columns
            s = trsm_term_d64(top[unsafe_offset=r * cols + c], left[unsafe_offset=c], s)
            s = trsm_term_d64(top[unsafe_offset=r * cols + n + c], right[unsafe_offset=c], s)
        for c in range(k):  # the parameters' columns
            s = trsm_term_d64(top[unsafe_offset=r * cols + 2 * n + c], p[unsafe_offset=c], s)
        for c in range(r + 1, n):  # the triangle's row
            s = trsm_term_d64(q[unsafe_offset=r * n + c], own[unsafe_offset=c], s)
        own[unsafe_offset=r] = ddiv(s, q[unsafe_offset=r * n + r])
        r -= 1


# ---------------------------------------------------------------- Newton's step


@always_inline
def _trial(u: Int, a: QuadArgs, w: _W):
    """BV_TRIAL. i1 y, i2 p, i3 the step, i4 the new y, i5 the new p. Unit m is p's."""
    var n = Int(w[unsafe_offset=BVH_N])
    var nodes = Int(w[unsafe_offset=BVH_M])
    var alpha = _at(w, BVH_NUMBERS)[unsafe_offset=BVN_ALPHA]
    if u == nodes:
        for e in range(Int(w[unsafe_offset=BVH_K])):  # the parameters
            w[unsafe_offset=a.i5 + e] = dsub(w[unsafe_offset=a.i2 + e], dmul(alpha, w[unsafe_offset=a.i3 + nodes * n + e]))
        return
    var at = u * n
    if u == 0 and w[unsafe_offset=BVH_SINGULAR] != UInt64(0):  # S y(a) = 0
        var kept = _at(w, BVH_WORK)
        for e in range(n):  # the values
            kept[unsafe_offset=e] = dsub(w[unsafe_offset=a.i1 + e], dmul(alpha, w[unsafe_offset=a.i3 + e]))
        for e in range(n):  # the values
            w[unsafe_offset=a.i4 + e] = _dot_row(_at(w, BVH_B).unsafe_offset(e * n), kept, n)
        return
    for e in range(n):  # the values
        w[unsafe_offset=a.i4 + at + e] = dsub(w[unsafe_offset=a.i1 + at + e], dmul(alpha, w[unsafe_offset=a.i3 + at + e]))


@always_inline
def _cost(u: Int, a: QuadArgs, w: _W):
    """BV_COST. i1 the step, i2 its words, i3 the runs' sums."""
    var s = D64_ZERO
    for e in range(u * QUAD_RUN, min((u + 1) * QUAD_RUN, a.i2)):  # the run, ascending
        s = dadd(s, dmul(w[unsafe_offset=a.i1 + e], w[unsafe_offset=a.i1 + e]))
    w[unsafe_offset=a.i3 + u] = s


@always_inline
def _unmet(u: Int, a: QuadArgs, w: _W):
    """BV_UNMET. i1 the residuals' count n (m - 1), i3 the runs' counts (float64). scipy's Newton test
    |r| < (2 / 3) h 0.05 tol (1 + |f|)."""
    var n = Int(w[unsafe_offset=BVH_N])
    var r = _at(w, BVH_R)
    var f = _at(w, BVH_FM)
    var h = _at(w, BVH_H)
    var part = ddiv(_at(w, BVH_NUMBERS)[unsafe_offset=BVN_TOL], dfrom_int(30))  # 2 / 3 x 0.05
    var count = 0
    for e in range(u * QUAD_RUN, min((u + 1) * QUAD_RUN, a.i1)):  # the run
        if not dlt(dabs(r[unsafe_offset=e]), dmul(dmul(part, h[unsafe_offset=e // n]), dadd(D64_ONE, dabs(f[unsafe_offset=e])))):
            count += 1
    w[unsafe_offset=a.i3 + u] = dfrom_int(count)


# ---------------------------------------------------------------- the spline and the mesh


@always_inline
def _cubic(w: _W, y: _W, i: Int, e: Int, mut c0: D64, mut c1: D64, mut c2: D64, mut c3: D64):
    """scipy's `create_spline`: the coefficients of (x - x_i)^3, ^2, ^1 and ^0 of value e on interval i, all at once: their
    slope and its divisions are made once (each coefficient made them for itself)."""
    var n = Int(w[unsafe_offset=BVH_N])
    var f = _at(w, BVH_F)
    c3 = y[unsafe_offset=i * n + e]
    c2 = f[unsafe_offset=i * n + e]
    var h = _at(w, BVH_H)[unsafe_offset=i]
    var slope = ddiv(dsub(y[unsafe_offset=(i + 1) * n + e], c3), h)
    var t = ddiv(dsub(dadd(c2, f[unsafe_offset=(i + 1) * n + e]), dmul(D64_TWO, slope)), h)
    c0 = ddiv(t, h)
    c1 = dsub(ddiv(dsub(slope, c2), h), t)


@always_inline
def _cubic_at(c0: D64, c1: D64, c2: D64, c3: D64, z: D64) -> D64:
    """The cubic at z from the interval's left end, by Horner's steps."""
    return dadd(dmul(dadd(dmul(dadd(dmul(c0, z), c1), z), c2), z), c3)


@always_inline
def _points(u: Int, a: QuadArgs, w: _W):
    """BV_POINTS. i2 y, i3 p, i4 the program's inputs, i5 the slopes. Unit 2 i + side: x_i + h (1 +- sqrt(3 / 7)) / 2."""
    var n = Int(w[unsafe_offset=BVH_N])
    var k = Int(w[unsafe_offset=BVH_K])
    var i = u // 2
    var y = w.unsafe_offset(a.i2)
    var h = dmul(D64_HALF, _at(w, BVH_H)[unsafe_offset=i])
    var part = dmul(h, _at(w, BVH_NUMBERS)[unsafe_offset=BVN_LOBATTO])
    var z = dadd(h, part) if u == 2 * i else dsub(h, part)
    var dst = w.unsafe_offset(a.i4 + u * (1 + n + k))
    var slopes = w.unsafe_offset(a.i5 + u * n)
    dst[unsafe_offset=0] = dadd(_at(w, BVH_X)[unsafe_offset=i], z)
    var c0 = D64_ZERO
    var c1 = D64_ZERO
    var c2 = D64_ZERO
    var c3 = D64_ZERO
    for e in range(n):  # the values
        _cubic(w, y, i, e, c0, c1, c2, c3)
        dst[unsafe_offset=1 + e] = _cubic_at(c0, c1, c2, c3, z)
        slopes[unsafe_offset=e] = dadd(dmul(dadd(dmul(dmul(dfrom_int(3), c0), z), dmul(D64_TWO, c1)), z), c2)
    for e in range(k):  # the parameters
        dst[unsafe_offset=1 + n + e] = w[unsafe_offset=a.i3 + e]


@always_inline
def _rms(u: Int, a: QuadArgs, w: _W):
    """BV_RMS. i1 f at the Lobatto points, i2 the spline's slopes there, i3 the answers. scipy's
    `estimate_rms_residuals`: the 5 point Lobatto rule of the squared relative residual, 0 at the nodes."""
    var n = Int(w[unsafe_offset=BVH_N])
    var h = _at(w, BVH_H)[unsafe_offset=u]
    var r = _at(w, BVH_R).unsafe_offset(u * n)
    var fm = _at(w, BVH_FM).unsafe_offset(u * n)
    var middle = D64_ZERO
    var outer = D64_ZERO
    for e in range(n):  # the values
        var v = ddiv(ddiv(dmul(dmul(dfrom_int(3), D64_HALF), r[unsafe_offset=e]), h), dadd(D64_ONE, dabs(fm[unsafe_offset=e])))
        middle = dadd(middle, dmul(v, v))
        for side in range(2):  # the two points
            var at = (2 * u + side) * n + e
            var f = w[unsafe_offset=a.i1 + at]
            var o = ddiv(dsub(w[unsafe_offset=a.i2 + at], f), dadd(D64_ONE, dabs(f)))
            outer = dadd(outer, dmul(o, o))
    var s = dadd(ddiv(dmul(dfrom_int(32), middle), dfrom_int(45)), ddiv(dmul(dfrom_int(49), outer), dfrom_int(90)))
    w[unsafe_offset=a.i3 + u] = dsqrt(dmul(D64_HALF, s))


@always_inline
def _mesh(u: Int, a: QuadArgs, w: _W):
    """BV_MESH. i1 the new nodes' intervals of the old mesh (integers), i2 their distances from its left ends, i3 y,
    i4 the answers."""
    var n = Int(w[unsafe_offset=BVH_N])
    var i = Int(w[unsafe_offset=a.i1 + u])
    var z = w[unsafe_offset=a.i2 + u]
    var c0 = D64_ZERO
    var c1 = D64_ZERO
    var c2 = D64_ZERO
    var c3 = D64_ZERO
    for e in range(n):  # the values
        _cubic(w, w.unsafe_offset(a.i3), i, e, c0, c1, c2, c3)
        w[unsafe_offset=a.i4 + u * n + e] = _cubic_at(c0, c1, c2, c3, z)


@always_inline
def _spline(u: Int, a: QuadArgs, w: _W):
    """BV_SPLINE. i2 y, i3 the coefficients, (4, m - 1, n)."""
    var n = Int(w[unsafe_offset=BVH_N])
    var count = Int(w[unsafe_offset=BVH_M]) - 1
    var c0 = D64_ZERO
    var c1 = D64_ZERO
    var c2 = D64_ZERO
    var c3 = D64_ZERO
    for e in range(n):  # the values: their powers, the third first
        _cubic(w, w.unsafe_offset(a.i2), u, e, c0, c1, c2, c3)
        w[unsafe_offset=a.i3 + u * n + e] = c0
        w[unsafe_offset=a.i3 + (count + u) * n + e] = c1
        w[unsafe_offset=a.i3 + (2 * count + u) * n + e] = c2
        w[unsafe_offset=a.i3 + (3 * count + u) * n + e] = c3


@always_inline
def bvp_cell[CELL: Int, EV: Int = EV_PLAN](u: Int, a: QuadArgs, plan: _W, w: _W, scr: _W):
    """Unit u of the launch CELL (BV_*). EV: the evaluator of BV_JAC."""
    comptime if CELL == BV_ROWS:
        _rows(u, a, w)
    elif CELL == BV_RHS:
        _rhs(u, a, w)
    elif CELL == BV_MIDDLE:
        _middle(u, a, w)
    elif CELL == BV_RESIDUAL:
        _residual(u, a, w)
    elif CELL == BV_ENDS:
        _ends(a, w)
    elif CELL == BV_JAC:
        _jacobian[EV](u, a, plan, w, scr)
    elif CELL == BV_JAC_RHS:
        _jacobian_rhs(u, a, w)
    elif CELL == BV_BLOCK:
        _block(u, a, w)
    elif CELL == BV_FACTOR:
        _factor(u, a, w)
    elif CELL == BV_FORWARD:
        _forward(u, a, w)
    elif CELL == BV_CORE:
        _core(a, w)
    elif CELL == BV_CORE_SOLVE:
        _core_solve(a, w)
    elif CELL == BV_BACK:
        _back(u, a, w)
    elif CELL == BV_TRIAL:
        _trial(u, a, w)
    elif CELL == BV_COST:
        _cost(u, a, w)
    elif CELL == BV_UNMET:
        _unmet(u, a, w)
    elif CELL == BV_POINTS:
        _points(u, a, w)
    elif CELL == BV_RMS:
        _rms(u, a, w)
    elif CELL == BV_MESH:
        _mesh(u, a, w)
    else:  # BV_SPLINE
        _spline(u, a, w)
